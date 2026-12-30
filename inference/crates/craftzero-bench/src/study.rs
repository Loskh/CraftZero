//! Paired trials share the benchmark's state transitions and random streams.
use super::*;
use anyhow::ensure;
use craftzero_core::MidstateSolver;
use craftzero_search::{
    CandidateRow, SearchResult, oracle_without_tables, solve_table_free_opening_certificate,
};
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::io::{BufWriter, Write};
use std::sync::Arc;

/// Node floor of the table-free opening search, which runs once per case.
const TABLE_FREE_OPENING_MIN_NODES: u64 = 400_000;

#[derive(Debug, Copy, Clone, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(super) enum Mode {
    Pure,
    Fixed,
    Route,
    Safe,
    Tree,
    Search,
}

impl Mode {
    pub(super) fn fixed(self) -> bool {
        !matches!(self, Self::Pure | Self::Tree)
    }
    pub(super) fn handoff(self) -> bool {
        matches!(self, Self::Route | Self::Safe | Self::Search)
    }
    pub(super) fn actor(self) -> bool {
        matches!(self, Self::Pure | Self::Fixed | Self::Route)
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Arm {
    name: String,
    pub(super) mode: Mode,
    budget: usize,
    #[serde(default)]
    pub(super) tuning: SearchTuning,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    start: usize,
    seeds: usize,
    #[serde(default)]
    trace: bool,
    arms: Vec<Arm>,
}

impl Plan {
    fn validate(&self) -> Result<()> {
        ensure!(self.seeds > 0 && !self.arms.is_empty(), "Empty study");
        ensure!(
            self.start
                .checked_add(self.seeds)
                .and_then(|s| s.checked_add(200_000))
                .is_some(),
            "Seed overflow"
        );
        let mut names = HashSet::new();
        for arm in &self.arms {
            ensure!(
                !arm.name.trim().is_empty() && names.insert(&arm.name),
                "Missing or duplicate arm name"
            );
            let search = matches!(arm.mode, Mode::Search | Mode::Tree);
            ensure!(
                search == (arm.budget > 0),
                "Only search and tree use positive budgets"
            );
            let mask_and_prior = SearchTuning {
                allow_careful_observation: arm.mode == Mode::Safe
                    && arm.tuning.allow_careful_observation,
                enforce_hs_consume: if arm.mode == Mode::Safe {
                    arm.tuning.enforce_hs_consume
                } else {
                    false
                },
                allow_hs_quick_innovation: arm.mode == Mode::Safe
                    && arm.tuning.allow_hs_quick_innovation,
                co_root_passthrough: arm.mode == Mode::Safe && arm.tuning.co_root_passthrough,
                handoff_hs_probe: arm.mode == Mode::Safe && arm.tuning.handoff_hs_probe,
                handoff_probe_nodes: arm
                    .tuning
                    .handoff_probe_nodes
                    .filter(|_| arm.mode == Mode::Safe),
                handoff_reactive_excellent: arm.mode == Mode::Safe
                    && arm.tuning.handoff_reactive_excellent,
                handoff_adv_force_normal: arm.mode == Mode::Safe
                    && arm.tuning.handoff_adv_force_normal,
                table_free: arm.mode == Mode::Safe && arm.tuning.table_free,
                table_free_handoff_nodes: arm
                    .tuning
                    .table_free_handoff_nodes
                    .filter(|_| arm.mode == Mode::Safe),
                disable_handoff: arm.mode == Mode::Safe && arm.tuning.disable_handoff,
                ..Default::default()
            };
            ensure!(
                search || arm.tuning == mask_and_prior,
                "Only action restrictions and priors can be tuned in safe mode"
            );
            arm.tuning.validate().map_err(anyhow::Error::msg)?;
            ensure!(
                arm.tuning.confident_budget.is_none_or(|n| n <= arm.budget),
                "Adaptive cap exceeds declared budget"
            );
        }
        Ok(())
    }
}

#[derive(Serialize)]
struct Move {
    id: u8,
    p: f32,
    n: u32,
    q: f64,
}

impl From<&CandidateRow> for Move {
    fn from(row: &CandidateRow) -> Self {
        Self {
            id: row.action as u8,
            p: row.prior,
            n: row.visits,
            q: row.q_value,
        }
    }
}

#[derive(Serialize)]
pub(super) struct Root {
    prior: Move,
    proposal: Move,
    p_success: f32,
    sims: usize,
    safe: bool,
    reused: bool,
}

impl From<&SearchResult> for Root {
    fn from(r: &SearchResult) -> Self {
        let prior = r
            .top_actions
            .iter()
            .max_by(|a, b| {
                a.prior
                    .total_cmp(&b.prior)
                    .then((b.action as u8).cmp(&(a.action as u8)))
            })
            .expect("root move");
        let proposal = r
            .top_actions
            .iter()
            .find(|a| a.action == r.proposed_action)
            .expect("proposed move");
        Self {
            prior: prior.into(),
            proposal: proposal.into(),
            p_success: r.aux_p_success,
            sims: r.sims_executed,
            safe: r.had_safe_actions,
            reused: r.tree_reused,
        }
    }
}

#[derive(Serialize)]
pub(super) struct Decision {
    pub(super) step: i32,
    pub(super) action: u8,
    pub(super) source: &'static str,
    pub(super) progress_left: i32,
    pub(super) quality_left: i32,
    pub(super) cp: i32,
    pub(super) durability: i32,
    pub(super) condition: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) root: Option<Root>,
}

#[derive(Copy, Clone)]
pub(super) struct Trial<'a> {
    pub(super) arm: &'a Arm,
    pub(super) start: usize,
    pub(super) trace: bool,
}

pub(super) fn run(
    cases: &Path,
    model: &Path,
    plan: &Path,
    threads: usize,
    jsonl: &Path,
    options: &batched::Options,
    cache_dir: Option<&Path>,
) -> Result<()> {
    let cases: Vec<Val7xCase> = serde_json::from_slice(&std::fs::read(cases)?)?;
    let plan: Plan = serde_json::from_slice(&std::fs::read(plan)?)?;
    plan.validate()?;
    let mut labels = HashSet::new();
    ensure!(
        !cases.is_empty()
            && cases
                .iter()
                .all(|c| !c.label.is_empty() && labels.insert(&c.label)),
        "Missing or duplicate case"
    );
    let mlp = batched::load(model, options)?;
    let cache = cache_dir.map(|d| SolverDiskCache::new(d.to_path_buf(), options.cache_mb));
    let mut file = BufWriter::new(std::fs::File::create_new(jsonl)?);
    let hcfg = HandoffConfig::default();
    let zero_tables = plan.arms.iter().all(|a| a.tuning.table_free);
    for (idx, case) in cases.iter().enumerate() {
        let ctx = case.ctx.to_sim_context();
        let env_ctx = case.environment(&ctx);
        let start = Instant::now();
        let solver_threads = options.solver_threads.unwrap_or(threads);
        let mut oracle = if zero_tables {
            oracle_without_tables(ctx.clone(), mlp.model_info().step_penalty)
        } else {
            ScenarioOracle::new_with_cache(
                ctx.clone(),
                mlp.model_info().step_penalty,
                solver_threads,
                cache.as_ref(),
            )
        }
        .map_err(|e| anyhow::anyhow!(e))?;
        if ctx.recipe.force_normal
            && oracle.handle_norm.is_some()
            && oracle.handle_adv.is_none()
            && plan.arms.iter().any(|a| a.tuning.handoff_adv_force_normal)
        {
            let (adv, _) = MidstateSolver::create_with_cache(
                ctx.clone(),
                true,
                false,
                false,
                None,
                solver_threads,
                cache.as_ref(),
            )
            .map_err(|e| anyhow::anyhow!(e))?;
            oracle.handle_adv = Some(Arc::new(adv));
        }
        let prep = start.elapsed().as_secs_f64() * 1000.;
        let start = Instant::now();
        let route = if zero_tables {
            None
        } else {
            solve_opening_certificate(&ctx, &oracle, &hcfg)
        };
        // Node-bounded arms must not inherit a route that depends on wall time.
        let deterministic_route = if !zero_tables
            && plan
                .arms
                .iter()
                .any(|a| a.tuning.handoff_probe_nodes.is_some())
        {
            let cfg = HandoffConfig {
                deterministic: true,
                ..hcfg
            };
            solve_opening_certificate(&ctx, &oracle, &cfg)
        } else {
            None
        };
        // One table-free certificate per node budget, shared by arms and seeds.
        let mut table_free_routes = HashMap::new();
        for arm in &plan.arms {
            if let Some(nodes) = opening_nodes(arm) {
                table_free_routes.entry(nodes).or_insert_with(|| {
                    solve_table_free_opening_certificate(&ctx, &oracle, nodes)
                });
            }
        }
        let opening = start.elapsed().as_secs_f64() * 1000.;
        let mut elapsed = 0.;
        for arm in &plan.arms {
            let trial = Trial {
                arm,
                start: plan.start,
                trace: plan.trace,
            };
            let table_free = arm.tuning.table_free.then(|| without_tables(&oracle));
            let arm_route = if table_free.is_some() {
                opening_nodes(arm).and_then(|nodes| table_free_routes[&nodes].as_deref())
            } else if arm.tuning.handoff_probe_nodes.is_some() {
                deterministic_route.as_deref()
            } else {
                route.as_deref()
            };
            let metrics = run_val7x_case_sims(
                case,
                &ctx,
                &env_ctx,
                table_free.as_ref().unwrap_or(&oracle),
                arm_route,
                hcfg,
                mlp.as_ref(),
                plan.seeds,
                arm.budget,
                0,
                threads,
                false,
                Some(trial),
            );
            elapsed += metrics.wall_s;
            let mut rows = metrics.results;
            rows.sort_by_key(|r| r.seed);
            for row in rows {
                serde_json::to_writer(
                    &mut file,
                    &serde_json::json!({
                        "label": case.label, "arm": arm.name, "budget": arm.budget, "result": row
                    }),
                )?;
                writeln!(file)?;
            }
            file.flush()?;
            println!(
                "{}/{} {} {:.3}s",
                idx + 1,
                cases.len(),
                arm.name,
                metrics.wall_s
            );
        }
        options.timing(idx, prep, opening, elapsed, oracle.disk_cache_hit);
    }
    Ok(())
}

/// Node budget of the table-free opening search `arm` uses, if it uses one.
fn opening_nodes(arm: &Arm) -> Option<u64> {
    (arm.tuning.table_free && arm.mode.handoff())
        .then_some(arm.tuning.table_free_handoff_nodes)
        .flatten()
        .map(|nodes| nodes.max(TABLE_FREE_OPENING_MIN_NODES))
}

/// A worker view of `oracle` with no Raphael solver tables.
fn without_tables(oracle: &ScenarioOracle) -> ScenarioOracle {
    let mut table_free = oracle.fork_worker();
    table_free.handle_norm = None;
    table_free.handle_adv = None;
    table_free
}

#[cfg(test)]
mod tests {
    use super::*;
    use craftzero_core::ALL_ACTIONS;

    #[test]
    fn zero_table_oracle_answers_like_a_stripped_oracle() {
        let case: Val7xCase =
            serde_json::from_str(include_str!("../tests/collect-38202.json")).unwrap();
        let ctx = case.ctx.to_sim_context();
        let zero = oracle_without_tables(ctx.clone(), 1e-3).unwrap();
        assert!(zero.handle_norm.is_none() && zero.handle_adv.is_none());
        assert!(!zero.adv_eligible && !zero.disk_cache_hit);
        assert_eq!(zero.ctx.recipe.progress, ctx.recipe.progress);
        assert_eq!(zero.step_penalty, 1e-3);
        let stripped = without_tables(&ScenarioOracle::new(ctx.clone(), 1e-3, 1).unwrap());

        // The initial state, then every state of several pseudo-random lines.
        let mut states = vec![SimState::initial(&ctx)];
        let mut pick = 7_usize;
        for _ in 0..12 {
            let mut state = SimState::initial(&ctx);
            for _ in 0..20 {
                let moves: Vec<SimState> = ALL_ACTIONS
                    .into_iter()
                    .filter(|&a| {
                        a != Action::MaterialMiracle && is_action_legal(&state, &ctx, a, true)
                    })
                    .map(|a| apply_action_outcome(&state, &ctx, a, true))
                    .filter(|next| !next.is_terminal(&ctx))
                    .collect();
                if moves.is_empty() {
                    break;
                }
                pick = pick.wrapping_mul(31).wrapping_add(17) % 1_000_003;
                state = moves[pick % moves.len()];
                states.push(state);
            }
        }
        let mut answers = HashSet::new();
        for state in &states {
            let can_finish = stripped.finish_can_finish(state);
            assert_eq!(zero.finish_can_finish(state), can_finish, "{state:?}");
            let (a, b) = (zero.query_metrics(state), stripped.query_metrics(state));
            assert_eq!(
                (a.can_finish, a.quality_ub, a.step_lb, a.finish_progress_ub),
                (b.can_finish, b.quality_ub, b.step_lb, b.finish_progress_ub),
                "{state:?}"
            );
            answers.insert(can_finish);
        }
        assert!(states.len() > 50 && answers.len() == 2);
    }

    #[test]
    fn table_free_controls_are_safe_mode_and_search_controls_search_only() {
        let plan = |tuning: &str| -> Plan {
            serde_json::from_str(&format!(
                r#"{{"seeds":1,"start":0,"arms":[{{"name":"new","mode":"safe","budget":0,
                "tuning":{tuning}}}]}}"#
            ))
            .unwrap()
        };
        for tuning in [
            r#"{"table_free":true}"#,
            r#"{"table_free_handoff_nodes":5000}"#,
            r#"{"disable_handoff":true}"#,
            r#"{"table_free":true,"table_free_handoff_nodes":5000,
                "handoff_reactive_excellent":true}"#,
        ] {
            let mut plan = plan(tuning);
            plan.validate().unwrap();
            for mode in [Mode::Pure, Mode::Fixed, Mode::Route] {
                plan.arms[0].mode = mode;
                assert!(plan.validate().is_err(), "{tuning} {mode:?}");
            }
            for mode in [Mode::Search, Mode::Tree] {
                plan.arms[0].mode = mode;
                plan.arms[0].budget = 8;
                plan.validate().unwrap();
            }
        }
        for tuning in [
            r#"{"leaf_cert_nodes":500}"#,
            r#"{"interior_prior_temp":2.0}"#,
            r#"{"reuse_counts_toward_budget":true}"#,
        ] {
            let mut plan = plan(tuning);
            assert!(plan.validate().is_err(), "{tuning}");
            plan.arms[0].mode = Mode::Search;
            plan.arms[0].budget = 8;
            plan.validate().unwrap();
        }
        assert!(
            plan(r#"{"disable_handoff":true,"table_free_handoff_nodes":5000}"#)
                .validate()
                .is_err()
        );
    }

    #[test]
    fn default_tuning_serialization_omits_the_new_controls() {
        let json = serde_json::to_string(&SearchTuning::default()).unwrap();
        for field in [
            "table_free",
            "disable_handoff",
            "leaf_cert_nodes",
            "interior_prior_temp",
            "reuse_counts_toward_budget",
        ] {
            assert!(!json.contains(field), "{field} in {json}");
        }
        let tuned: SearchTuning = serde_json::from_str(
            r#"{"table_free":true,"table_free_handoff_nodes":5000,
            "leaf_cert_nodes":200,"interior_prior_temp":2.0}"#,
        )
        .unwrap();
        let round_trip = serde_json::to_string(&tuned).unwrap();
        assert_eq!(
            serde_json::from_str::<SearchTuning>(&round_trip).unwrap(),
            tuned
        );
    }

    #[test]
    fn require_matched_components_and_named_arms() {
        let mut plan: Plan = serde_json::from_str(
            r#"{"seeds":2,"start":12,"arms":[
            {"name":"mask","mode":"safe","budget":0},
            {"name":"p","mode":"search","budget":64,"tuning":{"root":"puct"}}
        ]}"#,
        )
        .unwrap();
        plan.validate().unwrap();
        plan.arms[0].budget = 5;
        assert!(plan.validate().is_err());
        plan.arms[0].budget = 0;
        plan.arms[1].tuning.confident_budget = Some(65);
        assert!(plan.validate().is_err());
        plan.arms[1].tuning.confident_budget = None;
        plan.arms[1].name = "mask".into();
        assert!(plan.validate().is_err());
    }
    #[test]
    fn co_override_only_applies_where_priors_are_used() {
        let mut plan: Plan = serde_json::from_str(
            r#"{"seeds":1,"start":0,"arms":[
            {"name":"co","mode":"safe","budget":0,"tuning":{"allow_careful_observation":true}}
        ]}"#,
        )
        .unwrap();
        plan.validate().unwrap();
        plan.arms[0].mode = Mode::Pure;
        assert!(plan.validate().is_err());
        plan.arms[0].tuning = SearchTuning {
            allow_hs_quick_innovation: true,
            ..Default::default()
        };
        assert!(plan.validate().is_err());
        plan.arms[0].mode = Mode::Safe;
        plan.validate().unwrap();
        plan.arms[0].tuning = SearchTuning {
            enforce_hs_consume: true,
            allow_careful_observation: true,
            ..Default::default()
        };
        plan.validate().unwrap();
        plan.arms[0].mode = Mode::Pure;
        assert!(plan.validate().is_err());
    }

    #[test]
    fn safe_mode_accepts_co_passthrough_and_hs_probe() {
        let mut plan: Plan = serde_json::from_str(
            r#"{"seeds":1,"start":0,"arms":[{"name":"new","mode":"safe","budget":0,
            "tuning":{"co_root_passthrough":true,"handoff_hs_probe":true}}]}"#,
        )
        .unwrap();
        plan.validate().unwrap();
        plan.arms[0].mode = Mode::Pure;
        assert!(plan.validate().is_err());
        plan.arms[0].mode = Mode::Safe;
        plan.arms[0].tuning.allow_careful_observation = true;
        assert!(plan.validate().is_err());
        // Horizon controls remain search-only.
        plan.arms[0].tuning = SearchTuning {
            horizon_scale: Some(4.0),
            ..Default::default()
        };
        assert!(plan.validate().is_err());
        for mode in [Mode::Search, Mode::Tree] {
            plan.arms[0].mode = mode;
            plan.arms[0].budget = 8;
            plan.arms[0].tuning.co_root_passthrough = true;
            plan.validate().unwrap();
        }
    }

    #[test]
    fn safe_mode_accepts_handoff_controls_like_hs_probe() {
        for tuning in [
            r#"{"handoff_probe_nodes":25000}"#,
            r#"{"handoff_reactive_excellent":true}"#,
            r#"{"handoff_adv_force_normal":true}"#,
        ] {
            let mut plan: Plan = serde_json::from_str(&format!(
                r#"{{"seeds":1,"start":0,"arms":[{{"name":"new","mode":"safe","budget":0,
                "tuning":{tuning}}}]}}"#
            ))
            .unwrap();
            plan.validate().unwrap();
            for mode in [Mode::Pure, Mode::Fixed, Mode::Route] {
                plan.arms[0].mode = mode;
                assert!(plan.validate().is_err(), "{tuning} {mode:?}");
            }
            for mode in [Mode::Search, Mode::Tree] {
                plan.arms[0].mode = mode;
                plan.arms[0].budget = 8;
                plan.validate().unwrap();
            }
        }
    }

    #[test]
    fn incremental_protection_modes() {
        use Mode::*;
        for (mode, bits) in [
            (Pure, (false, false, true)),
            (Fixed, (true, false, true)),
            (Route, (true, true, true)),
            (Safe, (true, true, false)),
            (Search, (true, true, false)),
            (Tree, (false, false, false)),
        ] {
            assert_eq!((mode.fixed(), mode.handoff(), mode.actor()), bits);
        }
    }
}
