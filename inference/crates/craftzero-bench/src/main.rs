use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::Result;
use clap::{Parser, Subcommand};
use craftzero_core::{
    Action, CrafterStats, NUM_CONDITIONS, RecipeSpec, ScenarioOracle, SimContext, SimState,
    SolverDiskCache, action_success_rate, apply_action_outcome, is_action_legal,
    next_condition_dist,
};
use craftzero_nn::{NeuralBackend, SafetensorsMlp};
use craftzero_search::{
    HandoffConfig, SearchConfig, StochasticMCTS, StrictHandoffController, fixed_advice,
    solve_opening_certificate,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::Deserialize;

#[derive(Parser, Debug)]
#[command(name = "craftzero-bench", about = "CraftZero val_7x benchmark tool")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Run paired Monte Carlo evaluation on val_7x scenarios across simulation budgets.
    Val7x {
        #[arg(long, default_value = "data/val7x_cases.json")]
        cases: PathBuf,
        #[arg(long, default_value = "runs/v4/exit44_soup/exit44_soup.safetensors")]
        model: PathBuf,
        #[arg(long, default_value_t = 300)]
        seeds: usize,
        #[arg(long, default_value = "512")]
        sims: String,
        /// Emit one row per case, budget and paired seed. Budget 0 is policy-only.
        #[arg(long)]
        jsonl: Option<PathBuf>,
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
        for (i, &p) in self
            .recipe
            .condition_probs
            .iter()
            .take(NUM_CONDITIONS)
            .enumerate()
        {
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

fn sample_cond(r: f64, dist: &[(craftzero_core::Condition, f64)]) -> u8 {
    let mut acc = 0.0;
    for &(c, p) in dist {
        acc += p;
        if r < acc {
            return c as u8;
        }
    }
    dist.last().map_or(0, |&(c, _)| c as u8)
}

#[derive(Default, serde::Serialize)]
struct SeedResult {
    seed: usize,
    quality: i32,
    guaranteed: bool,
    success: bool,
    bust: bool,
    lost_guar: bool,
    steps: i32,
    searches: usize,
    sims_executed: usize,
    finish_turns: usize,
    finish_mends: usize,
    finish_buff_refreshes: usize,
    #[serde(skip)]
    finish_trace: Vec<String>,
    latencies_ms: Vec<f64>,
}

struct CaseMetrics {
    results: Vec<SeedResult>,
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
    // Consume exactly two environment uniforms per decision, regardless of action or budget.
    let mut env_rng = StdRng::seed_from_u64(200_000 + seed_idx as u64);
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
        let act = if sims == 0 {
            let mask = craftzero_core::legal_action_mask(&state, ctx, true);
            let leaves = craftzero_nn::NeuralEvaluator::new(mlp).evaluate_batch(
                worker_oracle,
                &[state],
                &[mask],
            );
            let policy = &leaves[0].priors;
            let idx = (0..policy.len())
                .filter(|&i| mask[i])
                .max_by(|&i, &j| policy[i].total_cmp(&policy[j]).then(j.cmp(&i)));
            let Some(i) = idx else { break };
            craftzero_core::ALL_ACTIONS[i]
        } else if let Some((fa, origin)) = fixed_advice(&state, ctx, worker_oracle) {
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
                seed: seed_idx,
                guaranteed,
                quality: state.quality,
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
        let ok = 100.0 * env_rng.random::<f64>() < sr as f64;
        let after = apply_action_outcome(&state, env_ctx, act, ok);
        let dist = next_condition_dist(
            state.condition,
            &after,
            env_ctx,
            act,
            Some(state.material_miracle_remaining_us),
        );
        let next_cond = sample_cond(env_rng.random::<f64>(), &dist);
        state = after.with_condition(next_cond);
        prev_act = Some(act);
    }

    let completed = state.is_completed(env_ctx);
    let success = completed && state.quality >= env_ctx.target_quality;
    let bust = !completed;
    SeedResult {
        seed: seed_idx,
        guaranteed,
        quality: state.quality,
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
    workers: usize,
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
        let n_workers = if workers > 0 {
            workers
        } else {
            std::thread::available_parallelism().map_or(8, std::num::NonZero::get)
        }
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
        results,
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
    jsonl: Option<&Path>,
    threads: usize,
    serial_lat_seeds: usize,
    cache_dir: Option<&Path>,
    dump_finish_traces: bool,
) -> Result<()> {
    let cases: Vec<Val7xCase> = serde_json::from_slice(&std::fs::read(cases_path)?)?;
    anyhow::ensure!(seeds > 0 && !cases.is_empty(), "Empty evaluation");
    let mlp = SafetensorsMlp::load(model_path)?;
    let mut file = jsonl
        .map(std::fs::File::create)
        .transpose()?
        .map(std::io::BufWriter::new);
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
                threads,
                dump_finish_traces,
            );
            if let Some(writer) = file.as_mut() {
                use std::io::Write;
                let mut rows = m.results;
                rows.sort_by_key(|r| r.seed);
                for row in rows {
                    serde_json::to_writer(
                        &mut *writer,
                        &serde_json::json!({
                            "label": case.label, "budget": sims, "result":row
                        }),
                    )?;
                    writeln!(writer)?;
                }
                writer.flush()?;
            }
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
    println!(
        "\n=== val_7x summary ({seeds} seeds, {} cases, total wall={:.1}s) ===",
        cases.len(),
        t_total.elapsed().as_secs_f64()
    );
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
        Cmd::Val7x {
            cases,
            model,
            seeds,
            sims,
            jsonl,
            threads,
            serial_lat_seeds,
            cache_dir,
            dump_finish_traces,
        } => run_val7x(
            &cases,
            &model,
            seeds,
            &sims,
            jsonl.as_deref(),
            threads,
            serial_lat_seeds,
            cache_dir.as_deref(),
            dump_finish_traces,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn benchmark_defaults_match_serving_budget() {
        let cli = Cli::try_parse_from(["craftzero-bench", "val7x"]).unwrap();
        let Cmd::Val7x { sims, seeds, .. } = cli.cmd;
        assert_eq!((sims.as_str(), seeds), ("512", 300));
    }

    #[test]
    fn skip_zero_probability_conditions() {
        use craftzero_core::Condition;
        let dist = [(Condition::Normal, 0.0), (Condition::Good, 1.0)];
        assert_eq!(sample_cond(0.0, &dist), Condition::Good as u8);
    }
}
