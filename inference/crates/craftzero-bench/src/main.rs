use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use craftzero_core::{
    Action, CrafterStats, FEATURE_DIM, NUM_ACTIONS, NUM_CONDITIONS, RecipeSpec, ScenarioOracle,
    SimContext, SimState, SolverDiskCache, action_success_rate, apply_action_outcome, encode_state,
    is_action_legal, legal_action_mask, next_condition_dist,
};
use craftzero_nn::{NeuralBackend, SafetensorsMlp};
use craftzero_search::{
    HandoffConfig, SearchConfig, StochasticMCTS, StrictHandoffController, fixed_advice,
    robust_dominated, solve_opening_certificate,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::Deserialize;

#[derive(Parser, Debug)]
#[command(name = "craftzero-bench", about = "CraftZero parity & val_7x benchmark tool")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Verify bit-level/numerical parity against Python fixtures and benchmark NN latency.
    Parity {
        #[arg(long, default_value = "scratch/parity_vectors")]
        vectors_dir: PathBuf,
        #[arg(long, default_value = "runs/v4/exit44_soup/exit44_soup.safetensors")]
        model: PathBuf,
        #[arg(long)]
        cache_dir: Option<PathBuf>,
    },
    /// Run paired Monte Carlo evaluation on val_7x scenarios across simulation budgets.
    Val7x {
        #[arg(long, default_value = "scratch/parity_vectors/val7x_cases.json")]
        cases: PathBuf,
        #[arg(long, default_value = "runs/v4/exit44_soup/exit44_soup.safetensors")]
        model: PathBuf,
        #[arg(long, default_value_t = 300)]
        seeds: usize,
        #[arg(long, default_value = "192")]
        sims: String,
        #[arg(long, default_value_t = 0)]
        threads: usize,
        /// Number of leading seeds run sequentially per (case, sims) for uncontended latency.
        #[arg(long, default_value_t = 4)]
        serial_lat_seeds: usize,
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        /// Print seed-0 deterministic finish action traces for each case.
        #[arg(long, default_value_t = false)]
        dump_finish_traces: bool,
    },
}

#[derive(Debug, Clone, Deserialize)]
struct RecipeJson {
    name: String,
    rlvl: i32,
    progress: i32,
    quality: i32,
    durability: i32,
    progress_divider: i32,
    quality_divider: i32,
    progress_modifier: i32,
    quality_modifier: i32,
    conditions_flag: u32,
    is_expert: bool,
    condition_probs: Vec<f64>,
    stellar_steady_hand_charges: u8,
    job_level: u8,
    recipe_id: Option<u32>,
    #[serde(default)]
    force_normal: bool,
    #[serde(default)]
    condition_version: String,
    #[serde(default)]
    condition_source: String,
}

#[derive(Debug, Clone, Deserialize)]
struct StatsJson {
    craftsmanship: i32,
    control: i32,
    cp: i32,
    level: u8,
    specialist: bool,
    delineations: i32,
    manipulation: bool,
    splendorous_buff: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct CtxJson {
    recipe: RecipeJson,
    stats: StatsJson,
    starting_quality: i32,
    target_quality: i32,
    max_steps: i32,
    base_progress: i32,
    base_quality: i32,
}

impl CtxJson {
    fn to_sim_context(&self) -> SimContext {
        let mut probs = [0.0_f64; NUM_CONDITIONS];
        for (i, &p) in self.recipe.condition_probs.iter().take(NUM_CONDITIONS).enumerate() {
            probs[i] = p;
        }
        let spec = RecipeSpec {
            name: self.recipe.name.clone(),
            rlvl: self.recipe.rlvl,
            progress: self.recipe.progress,
            quality: self.recipe.quality,
            durability: self.recipe.durability,
            progress_divider: self.recipe.progress_divider,
            quality_divider: self.recipe.quality_divider,
            progress_modifier: self.recipe.progress_modifier,
            quality_modifier: self.recipe.quality_modifier,
            conditions_flag: self.recipe.conditions_flag,
            is_expert: self.recipe.is_expert,
            condition_probs: probs,
            stellar_steady_hand_charges: self.recipe.stellar_steady_hand_charges,
            job_level: self.recipe.job_level,
            recipe_id: self.recipe.recipe_id,
            force_normal: self.recipe.force_normal,
            condition_version: self.recipe.condition_version.clone(),
            condition_source: self.recipe.condition_source.clone(),
            condition_samples: None,
            condition_note: String::new(),
        };
        let stats = CrafterStats {
            craftsmanship: self.stats.craftsmanship,
            control: self.stats.control,
            cp: self.stats.cp,
            level: self.stats.level,
            specialist: self.stats.specialist,
            delineations: self.stats.delineations,
            manipulation: self.stats.manipulation,
            splendorous_buff: self.stats.splendorous_buff,
        };
        let mut ctx = SimContext::create(
            spec,
            stats,
            self.starting_quality,
            Some(self.target_quality),
            self.max_steps,
        );
        ctx.base_progress = self.base_progress;
        ctx.base_quality = self.base_quality;
        ctx
    }
}

#[derive(Debug, Clone, Deserialize)]
struct StateJson {
    step: i32,
    progress: i32,
    quality: i32,
    durability: i32,
    cp: i32,
    condition: u8,
    inner_quiet: u8,
    muscle_memory: u8,
    waste_not: u8,
    veneration: u8,
    innovation: u8,
    great_strides: u8,
    manipulation: u8,
    final_appraisal: u8,
    stellar_steady_hand: u8,
    trained_perfection_active: bool,
    trained_perfection_used: bool,
    heart_and_soul_active: bool,
    heart_and_soul_used: bool,
    quick_innovation_used: bool,
    careful_obs_used: u8,
    stellar_steady_hand_charges: u8,
    expedience_active: bool,
    combo: u8,
    material_miracle_available: bool,
    #[serde(default)]
    material_miracle_remaining_us: Option<u32>,
    #[serde(default)]
    material_miracle_remaining_seconds: Option<f64>,
}

impl StateJson {
    fn to_sim_state(&self) -> SimState {
        let miracle_us = self
            .material_miracle_remaining_us
            .unwrap_or_else(|| {
                SimState::seconds_to_us(self.material_miracle_remaining_seconds.unwrap_or(0.0))
            });
        SimState {
            step: self.step,
            progress: self.progress,
            quality: self.quality,
            durability: self.durability,
            cp: self.cp,
            condition: self.condition,
            inner_quiet: self.inner_quiet,
            muscle_memory: self.muscle_memory,
            waste_not: self.waste_not,
            veneration: self.veneration,
            innovation: self.innovation,
            great_strides: self.great_strides,
            manipulation: self.manipulation,
            final_appraisal: self.final_appraisal,
            stellar_steady_hand: self.stellar_steady_hand,
            trained_perfection_active: self.trained_perfection_active,
            trained_perfection_used: self.trained_perfection_used,
            heart_and_soul_active: self.heart_and_soul_active,
            heart_and_soul_used: self.heart_and_soul_used,
            quick_innovation_used: self.quick_innovation_used,
            careful_obs_used: self.careful_obs_used,
            stellar_steady_hand_charges: self.stellar_steady_hand_charges,
            expedience_active: self.expedience_active,
            combo: self.combo,
            material_miracle_available: self.material_miracle_available,
            material_miracle_remaining_us: miracle_us,
        }
    }
}

#[derive(Deserialize)]
struct RulesFixture {
    contexts: Vec<CtxJson>,
    steps: Vec<RulesStep>,
}

#[derive(Deserialize)]
struct RulesStep {
    ctx_idx: usize,
    state: StateJson,
    action: u8,
    legal_pruned: Vec<bool>,
    legal_raw: Vec<bool>,
    success_rate: i32,
    after_ok: Option<StateJson>,
    after_fail: Option<StateJson>,
    dist_ok: Option<Vec<(u8, f64)>>,
    dist_fail: Option<Vec<(u8, f64)>>,
}

#[derive(Deserialize)]
struct RobustFixture {
    contexts: Vec<CtxJson>,
    items: Vec<RobustItem>,
}

#[derive(Deserialize)]
struct RobustItem {
    ctx_idx: usize,
    state: StateJson,
    actions: Vec<u8>,
    expected: bool,
}

#[derive(Deserialize)]
struct OracleFixture {
    contexts: Vec<CtxJson>,
    records: Vec<OracleRecord>,
}

#[derive(Deserialize)]
struct OracleRecord {
    ctx_idx: usize,
    state: StateJson,
    can_finish: bool,
    quality_ub: i32,
    step_lb: i32,
    finish_progress_ub: f64,
    hard_val: Option<f64>,
    hard_p_succ: Option<f64>,
    safe_mask: Vec<bool>,
    has_safe: bool,
    features: Vec<f32>,
    policy_logits: Vec<f32>,
    p_success: f32,
    rem_steps: f32,
    expected_quality_ratio: f32,
}

#[derive(Debug, Clone, Deserialize)]
struct Val7xCase {
    label: String,
    axis: String,
    #[allow(dead_code)]
    rid: u32,
    #[allow(dead_code)]
    ratio: f64,
    miracle: String,
    ctx: CtxJson,
    env_condition_probs: Vec<f64>,
    env_force_normal: bool,
}

fn check_state_eq(got: &SimState, exp: &SimState) -> Option<String> {
    if got != exp {
        Some(format!("got={got:?} exp={exp:?}"))
    } else {
        None
    }
}

fn check_dist_diff(got: &[(craftzero_core::Condition, f64)], exp: &[(u8, f64)]) -> f64 {
    let mut g = [0.0_f64; NUM_CONDITIONS];
    let mut e = [0.0_f64; NUM_CONDITIONS];
    for &(c, p) in got {
        g[c as usize] += p;
    }
    for &(c, p) in exp {
        e[c as usize] += p;
    }
    let mut max_d = 0.0_f64;
    for i in 0..NUM_CONDITIONS {
        max_d = max_d.max((g[i] - e[i]).abs());
    }
    max_d
}

fn run_parity(vectors_dir: &Path, model_path: &Path, cache_dir: Option<&Path>) -> Result<()> {
    let mut failed = false;

    // 1. rules_10k.json
    let rules_path = vectors_dir.join("rules_10k.json");
    let rules: RulesFixture = serde_json::from_slice(&std::fs::read(&rules_path)?)
        .with_context(|| format!("failed to parse {}", rules_path.display()))?;
    let ctxs: Vec<SimContext> = rules.contexts.iter().map(CtxJson::to_sim_context).collect();
    let mut rules_mismatch = 0usize;
    let mut max_dist_diff = 0.0_f64;
    for (idx, stp) in rules.steps.iter().enumerate() {
        let ctx = &ctxs[stp.ctx_idx];
        let s = stp.state.to_sim_state();
        let act = Action::from_u8(stp.action).unwrap();
        let lp = legal_action_mask(&s, ctx, true);
        let lr = legal_action_mask(&s, ctx, false);
        let sr = action_success_rate(&s, act);
        let lp_ok = lp.iter().zip(stp.legal_pruned.iter()).all(|(a, b)| a == b);
        let lr_ok = lr.iter().zip(stp.legal_raw.iter()).all(|(a, b)| a == b);
        if !lp_ok || !lr_ok || sr != stp.success_rate {
            if rules_mismatch < 5 {
                eprintln!(
                    "RULES[{idx}] act={act:?} cond={}: legal_p_ok={lp_ok}, legal_r_ok={lr_ok}, sr {sr} vs {}",
                    s.condition, stp.success_rate
                );
            }
            rules_mismatch += 1;
            continue;
        }
        if let Some(exp_ok) = &stp.after_ok {
            let got_ok = apply_action_outcome(&s, ctx, act, true);
            if let Some(msg) = check_state_eq(&got_ok, &exp_ok.to_sim_state()) {
                if rules_mismatch < 5 {
                    eprintln!("RULES[{idx}] after_ok act={act:?}: {msg}");
                }
                rules_mismatch += 1;
            }
            if let Some(exp_d) = &stp.dist_ok {
                let got_d = next_condition_dist(
                    s.condition,
                    &got_ok,
                    ctx,
                    act,
                    Some(s.material_miracle_remaining_us),
                );
                let dd = check_dist_diff(&got_d, exp_d);
                if dd > max_dist_diff {
                    max_dist_diff = dd;
                }
                if dd >= 1e-12 && rules_mismatch < 5 {
                    eprintln!("RULES[{idx}] dist_ok act={act:?} diff={dd:.3e}: got={got_d:?} exp={exp_d:?}");
                }
                if dd >= 1e-12 {
                    rules_mismatch += 1;
                }
            }
        }
        if let Some(exp_fail) = &stp.after_fail {
            let got_fail = apply_action_outcome(&s, ctx, act, false);
            if let Some(msg) = check_state_eq(&got_fail, &exp_fail.to_sim_state()) {
                if rules_mismatch < 5 {
                    eprintln!("RULES[{idx}] after_fail act={act:?}: {msg}");
                }
                rules_mismatch += 1;
            }
            if let Some(exp_d) = &stp.dist_fail {
                let got_d = next_condition_dist(
                    s.condition,
                    &got_fail,
                    ctx,
                    act,
                    Some(s.material_miracle_remaining_us),
                );
                let dd = check_dist_diff(&got_d, exp_d);
                if dd > max_dist_diff {
                    max_dist_diff = dd;
                }
                if dd >= 1e-12 && rules_mismatch < 5 {
                    eprintln!("RULES[{idx}] dist_fail act={act:?} diff={dd:.3e}: got={got_d:?} exp={exp_d:?}");
                }
                if dd >= 1e-12 {
                    rules_mismatch += 1;
                }
            }
        }
    }
    println!(
        "[rules_10k] total={} mismatches={} max_dist_diff={max_dist_diff:.3e}",
        rules.steps.len(),
        rules_mismatch
    );
    if rules_mismatch > 0 {
        failed = true;
    }

    // 2. robust_dominated_200.json
    let rob_path = vectors_dir.join("robust_dominated_200.json");
    let rob: RobustFixture = serde_json::from_slice(&std::fs::read(&rob_path)?)?;
    let rob_ctxs: Vec<SimContext> = rob.contexts.iter().map(CtxJson::to_sim_context).collect();
    let mut rob_mismatch = 0usize;
    for (idx, item) in rob.items.iter().enumerate() {
        let ctx = &rob_ctxs[item.ctx_idx];
        let s = item.state.to_sim_state();
        let acts: Vec<Action> = item
            .actions
            .iter()
            .map(|&a| Action::from_u8(a).unwrap())
            .collect();
        let got = robust_dominated(&s, ctx, &acts, 256, None);
        if got != item.expected {
            if rob_mismatch < 5 {
                eprintln!("ROBUST[{idx}] got={got} exp={} acts={acts:?}", item.expected);
            }
            rob_mismatch += 1;
        }
    }
    println!(
        "[robust_dominated_200] total={} mismatches={rob_mismatch}",
        rob.items.len()
    );
    if rob_mismatch > 0 {
        failed = true;
    }

    // 3. oracle_encoder_nn_1k.json
    let mlp = SafetensorsMlp::load(model_path)?;
    let ora_path = vectors_dir.join("oracle_encoder_nn_1k.json");
    let ora: OracleFixture = serde_json::from_slice(&std::fs::read(&ora_path)?)?;
    let mut oracles = Vec::with_capacity(ora.contexts.len());
    let disk_cache = cache_dir.map(|d| SolverDiskCache::new(d.to_path_buf(), 512));
    for cj in &ora.contexts {
        let ctx = cj.to_sim_context();
        oracles.push(
            ScenarioOracle::new_with_cache(
                ctx,
                mlp.model_info().step_penalty,
                0,
                disk_cache.as_ref(),
            )
            .map_err(|e| anyhow::anyhow!(e))?,
        );
    }

    let mut ora_mismatch = 0usize;
    let mut hb_mismatch = 0usize;
    let mut safe_mismatch = 0usize;
    let mut max_feat_diff = 0.0_f32;
    let mut max_logit_diff = 0.0_f32;
    let mut max_ps_diff = 0.0_f32;
    let mut max_rem_diff = 0.0_f32;
    let mut max_rem_rel = 0.0_f32;
    let mut max_eq_diff = 0.0_f32;

    for (idx, rec) in ora.records.iter().enumerate() {
        let o = &oracles[rec.ctx_idx];
        let s = rec.state.to_sim_state();
        let m = o.query_metrics(&s);
        if m.can_finish != rec.can_finish
            || m.quality_ub != rec.quality_ub
            || m.step_lb != rec.step_lb
            || (m.finish_progress_ub - rec.finish_progress_ub).abs() > 1e-9
        {
            if ora_mismatch < 5 {
                eprintln!(
                    "ORACLE[{idx}] rid={:?} got=(cf={},qub={},slb={},fub={}) exp=(cf={},qub={},slb={},fub={})",
                    o.ctx.recipe.recipe_id,
                    m.can_finish,
                    m.quality_ub,
                    m.step_lb,
                    m.finish_progress_ub,
                    rec.can_finish,
                    rec.quality_ub,
                    rec.step_lb,
                    rec.finish_progress_ub
                );
            }
            ora_mismatch += 1;
        }

        let hb = o.hard_bounds(&s);
        let hb_ok = match (hb, rec.hard_val, rec.hard_p_succ) {
            (None, None, None) => true,
            (Some((gv, gp)), Some(ev), Some(ep)) => (gv - ev).abs() < 1e-9 && (gp - ep).abs() < 1e-9,
            _ => false,
        };
        if !hb_ok {
            if hb_mismatch < 5 {
                eprintln!("HB[{idx}] got={hb:?} exp=({:?},{:?})", rec.hard_val, rec.hard_p_succ);
            }
            hb_mismatch += 1;
        }

        let raw_mask = legal_action_mask(&s, &o.ctx, true);
        let (safe_m, has_s) = o.finish_safe_mask(&s, true, Some(&raw_mask), true);
        if has_s != rec.has_safe || safe_m.iter().zip(rec.safe_mask.iter()).any(|(a, b)| a != b) {
            if safe_mismatch < 5 {
                eprintln!("SAFE[{idx}] has_safe got={has_s} exp={}", rec.has_safe);
            }
            safe_mismatch += 1;
        }

        let feat = encode_state(&s, &o.ctx, Some(m));
        for d in 0..FEATURE_DIM {
            let diff = (feat[d] - rec.features[d]).abs();
            if diff > max_feat_diff {
                max_feat_diff = diff;
            }
            if diff > 1e-6 && idx < 3 {
                eprintln!("FEAT[{idx}][{d}] got={} exp={} diff={diff:.3e}", feat[d], rec.features[d]);
            }
        }

        let out = mlp.forward_batch(&feat, 1);
        for a in 0..NUM_ACTIONS {
            let d = (out.policy_logits[a] - rec.policy_logits[a]).abs();
            if d > max_logit_diff {
                max_logit_diff = d;
            }
        }
        max_ps_diff = max_ps_diff.max((out.p_success[0] - rec.p_success).abs());
        let rem_abs = (out.rem_steps[0] - rec.rem_steps).abs();
        let rem_rel = rem_abs / rec.rem_steps.abs().max(1.0);
        max_rem_diff = max_rem_diff.max(rem_abs);
        max_rem_rel = max_rem_rel.max(rem_rel);
        max_eq_diff =
            max_eq_diff.max((out.expected_quality_ratio[0] - rec.expected_quality_ratio).abs());
    }

    println!(
        "[oracle_encoder_nn_1k] total={} ora_m={ora_mismatch} hb_m={hb_mismatch} safe_m={safe_mismatch} \
         max_feat={max_feat_diff:.3e} max_logit={max_logit_diff:.3e} max_ps={max_ps_diff:.3e} \
         max_rem={max_rem_diff:.3e} (rel={max_rem_rel:.3e}) max_eq={max_eq_diff:.3e}",
        ora.records.len()
    );
    if ora_mismatch > 0
        || hb_mismatch > 0
        || safe_mismatch > 0
        || max_feat_diff >= 1e-6
        || max_logit_diff >= 1e-5
        || max_ps_diff >= 1e-5
        || max_rem_rel >= 1e-5
        || max_eq_diff >= 1e-5
    {
        failed = true;
    }

    // 4. NN latency microbenchmark
    for bs in [1usize, 8usize] {
        let input = vec![0.25_f32; bs * FEATURE_DIM];
        for _ in 0..10 {
            let _ = mlp.forward_batch(&input, bs);
        }
        let mut times = Vec::with_capacity(200);
        for _ in 0..200 {
            let t0 = Instant::now();
            let _ = mlp.forward_batch(&input, bs);
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(f64::total_cmp);
        let p50 = times[times.len() / 2];
        let p95 = times[(times.len() as f64 * 0.95) as usize];
        println!("[nn_latency] batch={bs} p50={p50:.3}ms p95={p95:.3}ms");
        if bs == 8 && p50 >= 3.0 {
            eprintln!("WARN: batch=8 NN latency {p50:.3}ms >= 3.0ms threshold!");
            failed = true;
        }
    }

    if failed {
        bail!("parity check FAILED");
    }
    println!("ALL PARITY CHECKS PASSED!");
    Ok(())
}

fn sample_cond(rng: &mut StdRng, dist: &[(craftzero_core::Condition, f64)]) -> u8 {
    let r: f64 = rng.random();
    let mut acc = 0.0;
    for &(c, p) in dist {
        acc += p;
        if r <= acc {
            return c as u8;
        }
    }
    dist.last().map_or(0, |&(c, _)| c as u8)
}

#[derive(Default)]
struct SeedResult {
    success: bool,
    bust: bool,
    lost_guar: bool,
    steps: i32,
    searches: usize,
    sims_executed: usize,
    finish_turns: usize,
    finish_mends: usize,
    finish_buff_refreshes: usize,
    finish_trace: Vec<String>,
    latencies_ms: Vec<f64>,
}

struct CaseMetrics {
    hq: f64,
    bust: f64,
    lost_guar: usize,
    steps: f64,
    searches: usize,
    sims_executed: usize,
    finish_turns: f64,
    finish_mends: f64,
    finish_buff_refreshes: usize,
    seed0_finish_trace: Vec<String>,
    uncontended_lat_ms: Vec<f64>,
    wall_s: f64,
}

#[allow(clippy::too_many_arguments)]
fn run_single_seed(
    case: &Val7xCase,
    ctx: &SimContext,
    env_ctx: &SimContext,
    worker_oracle: &ScenarioOracle,
    mlp: &SafetensorsMlp,
    opening_route: Option<&[Action]>,
    hcfg: HandoffConfig,
    sims: usize,
    seed_idx: usize,
    record_finish_trace: bool,
) -> SeedResult {
    let had_opening = opening_route.is_some();
    let mut rng = StdRng::seed_from_u64(100_000 + seed_idx as u64);
    let mut state = SimState::initial(env_ctx);
    if case.miracle == "start" {
        state.material_miracle_available = true;
    }
    let search_cfg = SearchConfig::for_serve(sims, mlp.model_info().step_penalty);
    let mut mcts = StochasticMCTS::new(ctx.clone(), search_cfg);
    let mut handoff = StrictHandoffController::new(
        ctx.clone(),
        hcfg,
        None,
        opening_route.map(<[Action]>::to_vec),
    );
    let mut latencies = Vec::with_capacity(40);
    let mut prev_act: Option<Action> = None;
    let mut guaranteed = had_opening;
    let mut searches = 0;
    let mut sims_executed = 0;
    let mut finish_turns = 0;
    let mut finish_mends = 0;
    let mut finish_buff_refreshes = 0;
    let mut finish_trace = Vec::new();

    while !state.is_terminal(env_ctx) && state.step < env_ctx.max_steps {
        let t0 = Instant::now();
        let act = if let Some((fa, origin)) = fixed_advice(&state, ctx, worker_oracle) {
            if origin == "finish" {
                guaranteed = true;
                finish_turns += 1;
                if matches!(fa, Action::ImmaculateMend | Action::MastersMend) {
                    finish_mends += 1;
                }
                if (fa == Action::Veneration && state.veneration > 0)
                    || (matches!(fa, Action::WasteNot | Action::WasteNot2) && state.waste_not > 0)
                    || (fa == Action::Manipulation && state.manipulation > 0)
                {
                    finish_buff_refreshes += 1;
                }
                if record_finish_trace {
                    finish_trace.push(format!(
                        "{}(d={}/{},cp={})",
                        fa.name(),
                        state.durability,
                        env_ctx.recipe.durability,
                        state.cp
                    ));
                }
            }
            fa
        } else if let Some(ha) = handoff.advise(&state, worker_oracle) {
            guaranteed = true;
            mcts.reset();
            ha
        } else {
            if !mcts.advance_root_any(state, prev_act, None, true) {
                mcts.reset();
            }
            let result = mcts.search(state, worker_oracle, mlp, &mut rng, 0.0, false);
            searches += 1;
            sims_executed += result.sims_executed;
            result.action
        };
        latencies.push(t0.elapsed().as_secs_f64() * 1000.0);

        if !is_action_legal(&state, env_ctx, act, false) {
            return SeedResult {
                success: false,
                bust: true,
                lost_guar: guaranteed,
                steps: state.step,
                searches,
                sims_executed,
                finish_turns,
                finish_mends,
                finish_buff_refreshes,
                finish_trace,
                latencies_ms: latencies,
            };
        }
        let sr = action_success_rate(&state, act);
        let ok = if sr >= 100 {
            true
        } else if sr <= 0 {
            false
        } else {
            rng.random_range(0..100) < sr
        };
        let after = apply_action_outcome(&state, env_ctx, act, ok);
        let dist = next_condition_dist(
            state.condition,
            &after,
            env_ctx,
            act,
            Some(state.material_miracle_remaining_us),
        );
        let next_cond = sample_cond(&mut rng, &dist);
        state = after.with_condition(next_cond);
        prev_act = Some(act);
    }

    let completed = state.is_completed(env_ctx);
    let success = completed && state.quality >= env_ctx.target_quality;
    let bust = !completed;
    SeedResult {
        success,
        bust,
        lost_guar: guaranteed && !success,
        steps: state.step,
        searches,
        sims_executed,
        finish_turns,
        finish_mends,
        finish_buff_refreshes,
        finish_trace,
        latencies_ms: latencies,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_val7x_case_sims(
    case: &Val7xCase,
    ctx: &SimContext,
    env_ctx: &SimContext,
    oracle: &ScenarioOracle,
    opening_route: Option<&[Action]>,
    hcfg: HandoffConfig,
    mlp: &SafetensorsMlp,
    seeds: usize,
    sims: usize,
    serial_lat_seeds: usize,
    dump_finish_traces: bool,
) -> CaseMetrics {
    let t_sims = Instant::now();
    let serial_n = serial_lat_seeds.min(seeds);
    let mut results: Vec<SeedResult> = Vec::with_capacity(seeds);
    let mut uncontended_lat_ms = Vec::new();
    let mut seed0_finish_trace = Vec::new();

    // 1. Run leading seeds strictly sequentially for uncontended turn latency.
    let serial_oracle = oracle.fork_worker();
    for seed_idx in 0..serial_n {
        let mut r = run_single_seed(
            case,
            ctx,
            env_ctx,
            &serial_oracle,
            mlp,
            opening_route,
            hcfg,
            sims,
            seed_idx,
            dump_finish_traces && seed_idx == 0,
        );
        if seed_idx == 0 {
            seed0_finish_trace = std::mem::take(&mut r.finish_trace);
        }
        uncontended_lat_ms.extend_from_slice(&r.latencies_ms);
        results.push(r);
    }

    // 2. Run remaining seeds on plain OS threads (NOT Rayon workers) so calling
    //    PersistentSolver (Rayon internally) while holding RwLock::write() cannot deadlock.
    let rem_start = serial_n;
    if rem_start < seeds {
        let next_idx = AtomicUsize::new(rem_start);
        let n_workers = std::thread::available_parallelism()
            .map_or(8, std::num::NonZero::get)
            .min(seeds - rem_start);
        let chunks: Vec<Vec<SeedResult>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_workers);
            for _ in 0..n_workers {
                let next_ref = &next_idx;
                handles.push(scope.spawn(move || {
                    let worker_oracle = oracle.fork_worker();
                    let mut local = Vec::new();
                    loop {
                        let seed_idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if seed_idx >= seeds {
                            break;
                        }
                        local.push(run_single_seed(
                            case,
                            ctx,
                            env_ctx,
                            &worker_oracle,
                            mlp,
                            opening_route,
                            hcfg,
                            sims,
                            seed_idx,
                            false,
                        ));
                    }
                    local
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("val7x worker thread panicked"))
                .collect()
        });
        for c in chunks {
            results.extend(c);
        }
    }

    let n = results.len() as f64;
    let hq = results.iter().filter(|r| r.success).count() as f64 / n;
    let bust = results.iter().filter(|r| r.bust).count() as f64 / n;
    let lost_guar = results.iter().filter(|r| r.lost_guar).count();
    let steps = results.iter().map(|r| r.steps as f64).sum::<f64>() / n;
    let finish_turns = results.iter().map(|r| r.finish_turns as f64).sum::<f64>() / n;
    let finish_mends = results.iter().map(|r| r.finish_mends as f64).sum::<f64>() / n;
    let finish_buff_refreshes = results.iter().map(|r| r.finish_buff_refreshes).sum();
    CaseMetrics {
        hq,
        bust,
        lost_guar,
        steps,
        searches: results.iter().map(|r| r.searches).sum(),
        sims_executed: results.iter().map(|r| r.sims_executed).sum(),
        finish_turns,
        finish_mends,
        finish_buff_refreshes,
        seed0_finish_trace,
        uncontended_lat_ms,
        wall_s: t_sims.elapsed().as_secs_f64(),
    }
}

#[derive(Default)]
struct SimsAggregate {
    by_axis: std::collections::BTreeMap<String, Vec<f64>>,
    total_bust: f64,
    total_lost_guar: usize,
    total_steps: f64,
    total_finish_turns: f64,
    total_finish_mends: f64,
    total_finish_buff_refreshes: usize,
    searches: usize,
    sims_executed: usize,
    uncontended_lat: Vec<f64>,
    wall_s: f64,
}

#[allow(clippy::too_many_arguments)]
fn run_val7x(
    cases_path: &Path,
    model_path: &Path,
    seeds: usize,
    sims_csv: &str,
    threads: usize,
    serial_lat_seeds: usize,
    cache_dir: Option<&Path>,
    dump_finish_traces: bool,
) -> Result<()> {
    let cases: Vec<Val7xCase> = serde_json::from_slice(&std::fs::read(cases_path)?)?;
    let mlp = SafetensorsMlp::load(model_path)?;
    let sims_list: Vec<usize> = sims_csv
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse::<usize>())
        .collect::<std::result::Result<Vec<_>, _>>()?;

    let disk_cache = cache_dir.map(|d| SolverDiskCache::new(d.to_path_buf(), 512));
    let hcfg = HandoffConfig::default();
    let mut aggs: Vec<SimsAggregate> = (0..sims_list.len())
        .map(|_| SimsAggregate::default())
        .collect();
    let t_total = Instant::now();

    // Prepare each scenario and its opening certificate ONCE, reusing across all `sims` budgets.
    for (c_idx, case) in cases.iter().enumerate() {
        let ctx = case.ctx.to_sim_context();
        let mut env_ctx = ctx.clone();
        for (i, &p) in case
            .env_condition_probs
            .iter()
            .take(NUM_CONDITIONS)
            .enumerate()
        {
            env_ctx.recipe.condition_probs[i] = p;
        }
        env_ctx.recipe.force_normal = case.env_force_normal;

        let t_prep = Instant::now();
        let oracle = ScenarioOracle::new_with_cache(
            ctx.clone(),
            mlp.model_info().step_penalty,
            threads,
            disk_cache.as_ref(),
        )
        .map_err(|e| anyhow::anyhow!(e))?;
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1000.0;
        let hit_tag = if oracle.disk_cache_hit { "hit" } else { "miss" };

        let t_open = Instant::now();
        let opening_route = solve_opening_certificate(&ctx, &oracle, &hcfg);
        let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;

        let mut summary_parts = Vec::with_capacity(sims_list.len());
        let mut traces_to_dump: Vec<(usize, Vec<String>)> = Vec::new();
        for (s_idx, &sims) in sims_list.iter().enumerate() {
            let m = run_val7x_case_sims(
                case,
                &ctx,
                &env_ctx,
                &oracle,
                opening_route.as_deref(),
                hcfg,
                &mlp,
                seeds,
                sims,
                serial_lat_seeds,
                dump_finish_traces,
            );
            summary_parts.push(format!(
                "budget={sims} {:.1}%({:.1}s) steps={:.2} fin={:.2} mend={:.2} ref={} searches={} sims_executed={}",
                m.hq * 100.0,
                m.wall_s,
                m.steps,
                m.finish_turns,
                m.finish_mends,
                m.finish_buff_refreshes,
                m.searches,
                m.sims_executed
            ));
            if dump_finish_traces {
                traces_to_dump.push((sims, m.seed0_finish_trace));
            }
            let agg = &mut aggs[s_idx];
            agg.by_axis.entry(case.axis.clone()).or_default().push(m.hq);
            agg.total_bust += m.bust;
            agg.total_lost_guar += m.lost_guar;
            agg.total_steps += m.steps;
            agg.total_finish_turns += m.finish_turns;
            agg.total_finish_mends += m.finish_mends;
            agg.total_finish_buff_refreshes += m.finish_buff_refreshes;
            agg.searches += m.searches;
            agg.sims_executed += m.sims_executed;
            agg.uncontended_lat.extend(m.uncontended_lat_ms);
            agg.wall_s += m.wall_s;
        }
        eprintln!(
            "  [{:>2}/{:>2}] {:<36} prep={prep_ms:.0}ms({hit_tag}) open={open_ms:.0}ms | {}",
            c_idx + 1,
            cases.len(),
            case.label,
            summary_parts.join(" ")
        );
        for (sims, trace) in traces_to_dump {
            eprintln!(
                "         seed0 finish (budget={sims}, len={}): {}",
                trace.len(),
                if trace.is_empty() {
                    "<none>".to_string()
                } else {
                    trace.join(" -> ")
                }
            );
        }
    }

    let n_cases = cases.len() as f64;
    println!("\n=== val_7x summary ({seeds} seeds, {} cases, total wall={:.1}s) ===", cases.len(), t_total.elapsed().as_secs_f64());
    for (&sims, agg) in sims_list.iter().zip(aggs.iter_mut()) {
        let axis_avgs: Vec<(String, f64)> = agg
            .by_axis
            .iter()
            .map(|(k, v)| (k.clone(), v.iter().sum::<f64>() / v.len() as f64))
            .collect();
        let macro_hq = axis_avgs.iter().map(|(_, v)| v).sum::<f64>() / axis_avgs.len() as f64;
        agg.uncontended_lat.sort_by(f64::total_cmp);
        let pct = |p: f64| -> f64 {
            if agg.uncontended_lat.is_empty() {
                0.0
            } else {
                let idx = ((agg.uncontended_lat.len() - 1) as f64 * p).round() as usize;
                agg.uncontended_lat[idx]
            }
        };
        let axis_str: Vec<String> = axis_avgs
            .iter()
            .map(|(k, v)| format!("{k}={:.2}%", v * 100.0))
            .collect();
        println!(
            "budget={sims:>4} | searches={} | sims_executed={} | macro={:.2}% ({}) | bust={:.2}% | lost_guar={} | steps={:.2} | fin={:.2} mend={:.2} ref={} | lat_1t p50={:.2}ms p95={:.2}ms p99={:.2}ms | wall={:.1}s",
            agg.searches,
            agg.sims_executed,
            macro_hq * 100.0,
            axis_str.join(" "),
            (agg.total_bust / n_cases) * 100.0,
            agg.total_lost_guar,
            agg.total_steps / n_cases,
            agg.total_finish_turns / n_cases,
            agg.total_finish_mends / n_cases,
            agg.total_finish_buff_refreshes,
            pct(0.50),
            pct(0.95),
            pct(0.99),
            agg.wall_s
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Parity {
            vectors_dir,
            model,
            cache_dir,
        } => run_parity(&vectors_dir, &model, cache_dir.as_deref()),
        Cmd::Val7x {
            cases,
            model,
            seeds,
            sims,
            threads,
            serial_lat_seeds,
            cache_dir,
            dump_finish_traces,
        } => run_val7x(
            &cases,
            &model,
            seeds,
            &sims,
            threads,
            serial_lat_seeds,
            cache_dir.as_deref(),
            dump_finish_traces,
        ),
    }
}
