//! Training-only paired rollouts. Both paths draw from the same externally
//! supplied environment stream, so Python can independently replay each step.
use super::*;
use anyhow::{Context, ensure};
use craftzero_core::{ALL_ACTIONS, NUM_ACTIONS, legal_action_mask};
use craftzero_nn::policy::{POLICY_SCHEMA, POLICY_SCHEMA_V2, encode_policy, encode_policy_v2};
use craftzero_search::SearchTuning;
use serde_json::{Value, json};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

#[derive(Deserialize)]
struct Request {
    case: Val7xCase,
    games: Vec<Game>,
    sims: usize,
    solve_nodes: u64,
    temperature: f64,
    explore_steps: i32,
    #[serde(default)]
    observations: bool,
    #[serde(default)]
    record_top_actions: bool,
    #[serde(default)]
    tuning: SearchTuning,
}

#[derive(Deserialize)]
struct Game {
    seed: u64,
    search_seed: u64,
    uniforms: Vec<[f64; 2]>,
    opening: Option<usize>,
    defer_until: i32,
}

impl Request {
    fn validate_policy(&self, schema: &str) -> Result<()> {
        self.tuning.validate().map_err(anyhow::Error::msg)?;
        ensure!(
            !self.tuning.table_free
                && self.tuning.table_free_handoff_nodes.is_none()
                && !self.tuning.disable_handoff,
            "Collection does not support table-free or disabled handoff"
        );
        if self.observations || self.tuning != SearchTuning::default() {
            ensure!(
                (schema == POLICY_SCHEMA || schema == POLICY_SCHEMA_V2) && self.case.axis == "train",
                "Policy targets require an online policy and a Train input"
            );
            ensure!(
                self.games
                    .iter()
                    .all(|g| g.opening.is_none() && g.defer_until == 0),
                "Policy targets require unchanged simulator observations"
            );
            ensure!(
                self.temperature == 0.0
                    && self.tuning.confident_budget.is_none()
                    && self.tuning.adaptive_halving_kappa.is_none(),
                "Policy targets require deterministic fixed-budget search"
            );
        }
        Ok(())
    }
}

fn snapshot(s: SimState) -> Value {
    macro_rules! fields {
        ($($key:ident),+) => {
            {
                let mut row = serde_json::Map::new();
                $(row.insert(stringify!($key).into(), Value::from(s.$key));)+
                row.insert("material_miracle_remaining_seconds".into(), Value::from(f64::from(s.material_miracle_remaining_us) / 1e6));
                Value::Object(row)
            }
        };
    }
    fields!(
        step,
        progress,
        quality,
        durability,
        cp,
        condition,
        inner_quiet,
        muscle_memory,
        waste_not,
        veneration,
        innovation,
        great_strides,
        manipulation,
        final_appraisal,
        stellar_steady_hand,
        trained_perfection_active,
        trained_perfection_used,
        heart_and_soul_active,
        heart_and_soul_used,
        quick_innovation_used,
        careful_obs_used,
        stellar_steady_hand_charges,
        expedience_active,
        combo,
        material_miracle_available
    )
}

struct Session<'a> {
    request: &'a Request,
    ctx: SimContext,
    opening: Option<Vec<Action>>,
    cfg: HandoffConfig,
    mlp: SafetensorsMlp,
}

impl Session<'_> {
    fn play(&self, oracle: &ScenarioOracle, game: &Game, greedy: bool) -> Result<Value> {
        let ctx = &self.ctx;
        let mut s = SimState::initial(ctx);
        s.material_miracle_available = self.request.case.miracle == "start";
        let mut rng = StdRng::seed_from_u64(game.search_seed);
        let mut search_cfg =
            SearchConfig::for_serve(self.request.sims, self.mlp.model_info().step_penalty);
        search_cfg.tuning = self.request.tuning;
        let mut search = StochasticMCTS::new(ctx.clone(), search_cfg);
        let mut handoff =
            StrictHandoffController::new(ctx.clone(), self.cfg, None, self.opening.clone());
        let mut last = None;
        let mut trace = Vec::new();
        let mut route = if greedy {
            None
        } else {
            self.opening.as_deref()
        };
        while !s.is_terminal(ctx) && s.step < ctx.max_steps {
            let &[u, v] = game
                .uniforms
                .get(trace.len())
                .context("environment stream exhausted")?;
            ensure!((0.0..1.0).contains(&u) && (0.0..1.0).contains(&v));
            let metrics = oracle.query_metrics(&s);
            let mut mask = legal_action_mask(&s, ctx, true);
            let mut pi = [0.0; NUM_ACTIONS];
            let mut sims = 0;
            let mut value = None;
            let mut predicted = None;
            let mut top_actions = Vec::new();
            let (a, source) = if greedy {
                let (action, score) =
                    greedy_action(&self.mlp, oracle, &s, &mask).context("no legal action")?;
                predicted = Some(score);
                (action, "greedy")
            } else if let Some(fixed) = fixed_advice(&s, ctx, oracle) {
                route = None;
                fixed
            } else if let Some((&a, rest)) = route.and_then(|r| r.split_first()) {
                route = Some(rest);
                (a, "certificate")
            } else if let Some(i) = game.opening.filter(|_| trace.is_empty()) {
                ensure!(i < NUM_ACTIONS && mask[i], "invalid intervention");
                (ALL_ACTIONS[i], "cf_opening")
            } else if let Some(a) = handoff.advise(&s, oracle) {
                search.reset();
                (a, "mpc")
            } else {
                let mut obs = s;
                let defer = s.step < game.defer_until
                    && mask[Action::TrainedPerfection as usize]
                    && mask.iter().filter(|&&v| v).count() > 1;
                if defer {
                    obs.trained_perfection_used = true;
                }
                if !search.advance_root_any(obs, last, None, true) {
                    search.reset();
                }
                let temp = if s.step < self.request.explore_steps {
                    self.request.temperature
                } else {
                    0.0
                };
                let result = search.search(obs, oracle, &self.mlp, &mut rng, temp, temp > 0.0);
                sims = result.sims_executed;
                value = Some(result.root_value);
                pi = result.policy;
                if self.request.record_top_actions {
                    top_actions = result
                        .top_actions
                        .iter()
                        .map(|row| {
                            json!({
                                "action": row.action as usize, "prior": row.prior,
                                "visits": row.visits, "q": row.q_value
                            })
                        })
                        .collect();
                }
                (result.action, if defer { "cf_defer_tp" } else { "search" })
            };
            let idx = a as usize;
            ensure!(is_action_legal(&s, ctx, a, false), "illegal action");
            mask[idx] = true;
            if value.is_none() {
                pi[idx] = 1.0;
            }
            let policy: Vec<_> = pi.iter().enumerate().filter(|&(_, p)| *p != 0.0).collect();
            let legal: Vec<_> = (0..NUM_ACTIONS).filter(|&i| mask[i]).collect();
            let ok = 100.0 * u < f64::from(action_success_rate(&s, a));
            let after = apply_action_outcome(&s, ctx, a, ok);
            let dist = next_condition_dist(
                s.condition,
                &after,
                ctx,
                a,
                Some(s.material_miracle_remaining_us),
            );
            let next = sample_cond(v, &dist);
            let mut decision = json!({
                "state": snapshot(s),
                "metrics": {
                    "can_finish":metrics.can_finish, "quality_ub":metrics.quality_ub,
                    "step_lb":metrics.step_lb, "finish_progress_ub":metrics.finish_progress_ub
                },
                "mask":legal, "policy":policy, "source":source, "sims":sims, "value":value,
                "action":idx, "success":ok, "condition":next, "predicted":predicted
            });
            if self.request.observations {
                let obs = if self.mlp.model_info().schema == POLICY_SCHEMA_V2 {
                    encode_policy_v2(&s, ctx)
                } else {
                    encode_policy(&s, ctx)
                };
                decision["observation"] = json!(obs.as_slice());
            }
            if !top_actions.is_empty() {
                decision["top_actions"] = Value::Array(top_actions);
            }
            trace.push(decision);
            s = after.with_condition(next);
            last = Some(a);
        }
        let actions: Vec<_> = self
            .opening
            .iter()
            .flatten()
            .filter(|_| !greedy)
            .map(|a| *a as usize)
            .collect();
        let completed = s.is_completed(ctx);
        Ok(json!({
            "seed":game.seed, "timing":if self.request.case.miracle=="start" {"auto"} else {"off"},
            "proof":{"white":!actions.is_empty(),"guarantee":!actions.is_empty(),"actions":actions},
            "decisions":trace, "final":snapshot(s), "hit":completed && s.quality>=ctx.target_quality,
            "completed":completed,
            "quality":if completed {(f64::from(s.quality)/f64::from(ctx.recipe.quality)).min(1.0)} else {0.0}
        }))
    }
}

// The serving verifier merges dominated CP and durability states. Training
// records must ALSO satisfy v4.verify.robust, which only merges quality.
// Discard an unverified proposal before playing, never edit a finished game.
fn replayable_route(ctx: &SimContext, initial: SimState, route: &[Action]) -> bool {
    use std::collections::HashMap;

    let goal = |s: &SimState| s.is_completed(ctx) && s.quality >= ctx.target_quality;
    let mut states = vec![initial];
    let mut white = initial;
    for &action in route {
        if !goal(&white) {
            if white.step >= ctx.max_steps
                || !is_action_legal(&white, ctx, action, false)
                || action_success_rate(&white, action) != 100
            {
                return false;
            }
            white = apply_action_outcome(&white, ctx, action, true).with_condition(0);
        }
        let mut next = HashMap::<SimState, SimState>::new();
        for state in states {
            if goal(&state) {
                continue;
            }
            if state.step >= ctx.max_steps || !is_action_legal(&state, ctx, action, false) {
                return false;
            }
            for (_, outcome) in craftzero_core::chance_outcomes(&state, ctx, action) {
                if goal(&outcome) {
                    continue;
                }
                if outcome.is_terminal(ctx) {
                    return false;
                }
                let key = SimState {
                    quality: 0,
                    ..outcome
                };
                next.entry(key)
                    .and_modify(|saved| {
                        saved.quality = saved.quality.min(outcome.quality);
                    })
                    .or_insert(outcome);
                if next.len() > 256 {
                    return false;
                }
            }
        }
        states = next.into_values().collect();
    }
    goal(&white) && states.is_empty()
}

/// Handoff settings for collection, bounded by solver nodes rather than wall
/// time.
fn collection_handoff(tuning: SearchTuning, solve_nodes: u64) -> HandoffConfig {
    let mut cfg = HandoffConfig {
        async_cert_max_nodes: solve_nodes,
        async_cert_timeout_ms: 0,
        probe_timeout_ms: 0,
        replan_timeout_ms: 0,
        probe_verify_max_ms: 86_400_000.0,
        replan_turn_budget_ms: 86_400_000.0,
        handoff_hs_probe: tuning.handoff_hs_probe,
        reactive_excellent: tuning.handoff_reactive_excellent,
        ..HandoffConfig::default()
    };
    if let Some(nodes) = tuning.handoff_probe_nodes {
        cfg.probe_max_nodes = nodes;
    }
    cfg
}

/// Play `0..games` on `threads.min(games)` workers, each pulling the next index
/// as soon as it finishes one, and return the rows in index order. `fork` runs
/// once per worker. After the first error no worker pulls another game.
fn work_queue<W: Send, T: Send>(
    games: usize,
    threads: usize,
    fork: impl Fn() -> W,
    play: impl Fn(&W, usize) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let mut rows = std::thread::scope(|scope| -> Result<Vec<(usize, T)>> {
        let handles: Vec<_> = (0..threads.min(games))
            .map(|_| {
                let worker = fork();
                let (next, failed, play) = (&next, &failed, &play);
                scope.spawn(move || -> Result<_> {
                    let mut done = Vec::new();
                    while !failed.load(Ordering::Relaxed) {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        if idx >= games {
                            break;
                        }
                        let row = play(&worker, idx)
                            .inspect_err(|_| failed.store(true, Ordering::Relaxed))?;
                        done.push((idx, row));
                    }
                    Ok(done)
                })
            })
            .collect();
        // Join every worker before propagating, so none is left unjoined.
        let joined: Vec<_> = handles
            .into_iter()
            .map(std::thread::ScopedJoinHandle::join)
            .collect();
        let mut rows = Vec::with_capacity(games);
        for done in joined {
            rows.extend(done.map_err(|_| anyhow::anyhow!("worker failed"))??);
        }
        Ok(rows)
    })?;
    rows.sort_unstable_by_key(|&(idx, _)| idx);
    ensure!(
        rows.len() == games && rows.iter().enumerate().all(|(i, &(idx, _))| i == idx),
        "work queue lost a game"
    );
    Ok(rows.into_iter().map(|(_, row)| row).collect())
}

pub(super) fn run(model: &Path, threads: usize) -> Result<()> {
    let req: Request = serde_json::from_reader(std::io::stdin().lock())?;
    ensure!(
        req.case.axis == "train" || req.case.axis == "unseen",
        "unexpected training split"
    );
    ensure!(threads > 0 && !req.games.is_empty() && req.sims > 0 && req.solve_nodes > 0);
    ensure!(req.temperature.is_finite() && req.temperature >= 0.0 && req.explore_steps >= 0);
    let ctx = req.case.ctx.to_sim_context();
    ensure!(
        req.case.env_force_normal == ctx.recipe.force_normal
            && req.case.env_condition_probs.as_slice() == ctx.recipe.condition_probs
    );
    let mlp = SafetensorsMlp::load(model)?;
    req.validate_policy(&mlp.model_info().schema)?;
    let oracle = ScenarioOracle::new(ctx.clone(), mlp.model_info().step_penalty, threads)
        .map_err(|e| anyhow::anyhow!(e))?;
    let cfg = collection_handoff(req.tuning, req.solve_nodes);
    let mut initial = SimState::initial(&ctx);
    initial.material_miracle_available = req.case.miracle == "start";
    let opening = solve_opening_certificate(&ctx, &oracle, &cfg).filter(|route| {
        let verified = replayable_route(&ctx, initial, route);
        if !verified {
            eprintln!(
                "{}: opening exceeds replay verification limits",
                req.case.label
            );
        }
        verified
    });
    let session = Session {
        request: &req,
        ctx,
        opening,
        cfg,
        mlp,
    };
    let rows = work_queue(
        req.games.len(),
        threads,
        || oracle.fork_worker(),
        |worker, i| {
            let game = &req.games[i];
            let greedy = session.play(worker, game, true)?;
            let search = session.play(worker, game, false)?;
            Ok(json!({"greedy":greedy,"search":search}))
        },
    )?;
    let mut out = std::io::stdout().lock();
    for row in rows {
        use std::io::Write;
        serde_json::to_writer(&mut out, &row)?;
        writeln!(out)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_targets_exclude_held_out_cases_and_interventions() {
        let case: Value =
            serde_json::from_str(include_str!("../tests/collect-38202.json")).unwrap();
        let mut req: Request = serde_json::from_value(json!({
            "case":case, "sims":512, "solve_nodes":100, "temperature":0., "explore_steps":0,
            "games":[{"seed":17,"search_seed":22,"uniforms":[],"defer_until":0}]
        }))
        .unwrap();
        req.validate_policy("v4").unwrap();
        req.observations = true;
        assert!(req.validate_policy("v4").is_err());
        req.validate_policy(POLICY_SCHEMA).unwrap();
        req.case.axis = "unseen".into();
        assert!(req.validate_policy(POLICY_SCHEMA).is_err());
        req.case.axis = "train".into();
        req.games[0].defer_until = 3;
        assert!(req.validate_policy(POLICY_SCHEMA).is_err());
        req.games[0].defer_until = 0;
        req.tuning.confident_budget = Some(64);
        assert!(req.validate_policy(POLICY_SCHEMA).is_err());
    }

    #[test]
    fn collection_handoff_inherits_reactive_and_probe_nodes() {
        let off = collection_handoff(SearchTuning::default(), 100);
        assert!(!off.reactive_excellent && !off.handoff_hs_probe);
        assert_eq!(off.probe_max_nodes, HandoffConfig::default().probe_max_nodes);
        assert_eq!((off.async_cert_max_nodes, off.probe_timeout_ms), (100, 0));
        let on = collection_handoff(
            SearchTuning {
                handoff_reactive_excellent: true,
                handoff_probe_nodes: Some(50_000),
                ..Default::default()
            },
            100,
        );
        assert!(on.reactive_excellent);
        assert_eq!((on.probe_max_nodes, on.probe_timeout_ms), (50_000, 0));
    }

    #[test]
    fn collection_rejects_table_free_controls() {
        let case: Value =
            serde_json::from_str(include_str!("../tests/collect-38202.json")).unwrap();
        for tuning in [
            json!({"table_free":true}),
            json!({"table_free_handoff_nodes":5000}),
            json!({"disable_handoff":true}),
        ] {
            let req: Request = serde_json::from_value(json!({
                "case":case, "sims":512, "solve_nodes":100, "temperature":0., "explore_steps":0,
                "games":[{"seed":17,"search_seed":22,"uniforms":[],"defer_until":0}],
                "tuning":tuning
            }))
            .unwrap();
            assert!(req.validate_policy(POLICY_SCHEMA).is_err(), "{tuning}");
        }
    }

    #[test]
    fn policy_targets_reject_adaptive_halving() {
        let case: Value =
            serde_json::from_str(include_str!("../tests/collect-38202.json")).unwrap();
        let req: Request = serde_json::from_value(json!({
            "case":case, "sims":512, "solve_nodes":100, "temperature":0., "explore_steps":0,
            "games":[{"seed":17,"search_seed":22,"uniforms":[],"defer_until":0}],
            "tuning":{"adaptive_halving_kappa":1.0}
        }))
        .unwrap();
        assert!(req.validate_policy(POLICY_SCHEMA).is_err());
        assert!(req.validate_policy(POLICY_SCHEMA_V2).is_err());
    }

    #[test]
    fn strict_policy_uses_logits_without_careful_observation_suppression() {
        use craftzero_nn::{BatchOutput, ModelInfo, policy::POLICY_DIM};
        struct Actor(ModelInfo);
        impl NeuralBackend for Actor {
            fn model_info(&self) -> &ModelInfo {
                &self.0
            }
            fn forward_batch(&self, x: &[f32], n: usize) -> BatchOutput {
                assert_eq!((x.len(), n), (POLICY_DIM, 1));
                let mut scores = vec![0.; NUM_ACTIONS];
                scores[Action::BasicSynthesis as usize] = 1.;
                scores[Action::CarefulObservation as usize] = 10.;
                scores[Action::TrainedEye as usize] = 20.;
                BatchOutput {
                    policy_logits: scores,
                    p_success: vec![0.37],
                    rem_steps: vec![7.],
                    expected_quality_ratio: vec![0.5],
                }
            }
        }
        let actor = Actor(ModelInfo {
            model_name: "fixture".into(),
            schema: POLICY_SCHEMA.into(),
            encoder: "policy128".into(),
            input_dim: POLICY_DIM,
            hidden_dim: 1,
            num_blocks: 0,
            num_actions: NUM_ACTIONS,
            step_penalty: 0.001,
            max_remaining_steps_scale: 40.,
            rules_version: String::new(),
            sha256: String::new(),
            source_path: String::new(),
            backend: "test".into(),
        });
        let case: Val7xCase =
            serde_json::from_str(include_str!("../tests/collect-38202.json")).unwrap();
        // The online actor needs no solver. Use an input outside the solver's
        // 16-bit range to exercise the no-handle path without precomputing it.
        let mut ctx = case.ctx.to_sim_context();
        ctx.recipe.progress = i32::from(u16::MAX) + 1;
        let state = SimState::initial(&ctx);
        let oracle = ScenarioOracle::new(ctx, 0.001, 1).unwrap();
        assert!(oracle.handle_norm.is_none());
        let mut mask = [false; NUM_ACTIONS];
        assert!(greedy_action(&actor, &oracle, &state, &mask).is_none());
        mask[Action::BasicSynthesis as usize] = true;
        mask[Action::CarefulObservation as usize] = true;
        assert_eq!(
            greedy_action(&actor, &oracle, &state, &mask),
            Some((Action::CarefulObservation, 0.37))
        );
    }

    /// All-zero `cz-policy-v2` model, written by hand to avoid a dev-dependency.
    fn zero_policy_v2() -> SafetensorsMlp {
        use craftzero_nn::policy::POLICY_DIM;
        const D: usize = 16;
        const VH: usize = 8;
        let mut header = serde_json::Map::new();
        header.insert(
            "__metadata__".into(),
            json!({
                "schema":POLICY_SCHEMA_V2, "encoder":"policy128_v2",
                "input_dim":POLICY_DIM.to_string(), "num_actions":NUM_ACTIONS.to_string(),
                "hidden_dim":D.to_string(), "num_blocks":"1", "value_hidden":VH.to_string(),
                "rules_version":craftzero_core::RULES_VERSION,
                "step_penalty":"0.001", "max_remaining_steps_scale":"40.0"
            }),
        );
        let mut end = 0;
        let mut tensor = |name: String, shape: &[usize]| {
            let begin = end;
            end += 4 * shape.iter().product::<usize>();
            header.insert(
                name,
                json!({"dtype":"F32", "shape":shape, "data_offsets":[begin, end]}),
            );
        };
        for (prefix, out, input) in [
            ("proj", D, POLICY_DIM),
            ("blocks.0.fc.1", D, D),
            ("blocks.0.fc.3", D, D),
            ("p_head.2", NUM_ACTIONS, D),
            ("v_mlp.0", VH, D + POLICY_DIM),
            ("v_mlp.2", 4, VH),
        ] {
            tensor(format!("{prefix}.weight"), &[out, input]);
            tensor(format!("{prefix}.bias"), &[out]);
        }
        for prefix in ["blocks.0.fc.0", "p_head.0", "v_norm"] {
            tensor(format!("{prefix}.weight"), &[D]);
            tensor(format!("{prefix}.bias"), &[D]);
        }
        let header = serde_json::to_vec(&header).unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.resize(bytes.len() + end, 0);
        let path = std::env::temp_dir().join(format!(
            "craftzero-bench-collect-{}.safetensors",
            std::process::id()
        ));
        std::fs::write(&path, bytes).unwrap();
        let model = SafetensorsMlp::load(&path);
        std::fs::remove_file(&path).unwrap();
        model.unwrap()
    }

    #[test]
    fn top_actions_are_recorded_only_on_request() {
        const SIMS: usize = 32;
        let case: Value =
            serde_json::from_str(include_str!("../tests/collect-38202.json")).unwrap();
        let body = json!({
            "case":case, "sims":SIMS, "solve_nodes":1, "temperature":0., "explore_steps":0,
            "games":[{"seed":17,"search_seed":22,"uniforms":vec![[0.5, 0.5]; 12],"defer_until":0}]
        });
        let mut enabled = body.clone();
        enabled["record_top_actions"] = json!(true);
        let mut disabled = body.clone();
        disabled["record_top_actions"] = json!(false);

        let play = |body: Value| {
            let request: Request = serde_json::from_value(body).unwrap();
            // A tiny craft keeps the solver cheap; the quality target stays
            // open long enough for several search turns.
            let mut ctx = request.case.ctx.to_sim_context();
            ctx.recipe.progress = 600;
            ctx.recipe.quality = 4000;
            ctx.target_quality = 4000;
            ctx.recipe.durability = 40;
            ctx.recipe.stellar_steady_hand_charges = 0;
            ctx.stats.cp = 200;
            ctx.stats.manipulation = false;
            ctx.stats.delineations = 0;
            ctx.max_steps = 12;
            let oracle = ScenarioOracle::new(ctx.clone(), 0.001, 1).unwrap();
            let session = Session {
                request: &request,
                ctx,
                opening: None,
                cfg: HandoffConfig {
                    // Keep handoff from taking turns away from the search.
                    probe_max_slb: 0,
                    probe_max_slb_heavy: 0,
                    ..HandoffConfig::default()
                },
                mlp: zero_policy_v2(),
            };
            session.play(&oracle, &request.games[0], false).unwrap()
        };
        let omitted = play(body);
        let off = play(disabled);
        let mut on = play(enabled);

        assert_eq!(omitted.to_string(), off.to_string());
        assert!(!off.to_string().contains("top_actions"));

        let mut searched = 0;
        for decision in on["decisions"].as_array_mut().unwrap() {
            let rows = decision.as_object_mut().unwrap().remove("top_actions");
            if decision["source"] != "search" {
                assert!(rows.is_none(), "unexpected top_actions: {decision}");
                continue;
            }
            let rows = rows.expect("search decision without top_actions");
            let rows = rows.as_array().unwrap();
            let mask = decision["mask"].as_array().unwrap();
            let mut visits = 0;
            for row in rows {
                assert_eq!(row.as_object().unwrap().len(), 4);
                let action = row["action"].as_u64().unwrap() as usize;
                assert!(action < NUM_ACTIONS && mask.contains(&row["action"]));
                let prior = row["prior"].as_f64().unwrap();
                assert!(prior.is_finite() && prior >= 0.0);
                assert!(row["q"].as_f64().unwrap().is_finite());
                visits += row["visits"].as_u64().unwrap();
            }
            let sims = decision["sims"].as_u64().unwrap();
            if sims == 0 {
                // A forced move reports its single candidate without searching.
                assert_eq!((rows.len(), visits), (1, 1));
                continue;
            }
            assert_eq!(sims, SIMS as u64);
            // Tree reuse carries earlier visits; the first tree is fresh.
            if searched == 0 {
                assert_eq!(visits, sims);
            } else {
                assert!(visits >= sims);
            }
            searched += 1;
        }
        assert!(searched > 1, "expected several searched decisions");
        // Recording must not change play or any pre-existing field.
        assert_eq!(on.to_string(), off.to_string());
    }

    #[test]
    fn work_queue_returns_rows_in_input_order() {
        for (games, threads) in [(9, 3), (5, 1), (3, 8), (0, 4)] {
            let forks = AtomicUsize::new(0);
            let rows = work_queue(
                games,
                threads,
                || forks.fetch_add(1, Ordering::Relaxed),
                |_, i| {
                    // Later games finish first.
                    std::thread::sleep(std::time::Duration::from_millis(3 * (games - i) as u64));
                    Ok(i * 10)
                },
            )
            .unwrap();
            assert_eq!(rows, (0..games).map(|i| i * 10).collect::<Vec<_>>());
            assert_eq!(forks.into_inner(), threads.min(games));
        }
    }

    #[test]
    fn work_queue_propagates_errors_and_stops_pulling_games() {
        for threads in [1, 2] {
            let played = AtomicUsize::new(0);
            let err = work_queue(
                100,
                threads,
                || (),
                |_, i| {
                    played.fetch_add(1, Ordering::Relaxed);
                    ensure!(i != 0, "game {i} failed");
                    // Keep the other worker busy until the failure is recorded.
                    if i == 1 {
                        std::thread::sleep(std::time::Duration::from_millis(200));
                    }
                    Ok(())
                },
            )
            .unwrap_err();
            assert_eq!(err.to_string(), "game 0 failed");
            assert!(played.into_inner() <= threads);
        }
    }

    #[test]
    fn reject_opening_that_exceeds_replay_state_limit() {
        let case: Val7xCase =
            serde_json::from_str(include_str!("../tests/collect-38202.json")).unwrap();
        let ctx = case.ctx.to_sim_context();
        let initial = SimState::initial(&ctx);
        let route = [
            19, 22, 25, 27, 14, 14, 17, 17, 28, 27, 14, 15, 28, 11, 26, 35, 2, 2, 2,
        ]
        .map(|i| ALL_ACTIONS[i]);
        assert!(craftzero_search::robust_dominated(
            &initial,
            &ctx,
            &route,
            HandoffConfig::default().async_cert_verify_limit,
            None
        ));
        assert!(!replayable_route(&ctx, initial, &route));

        let almost_done = SimState {
            progress: ctx.recipe.progress - 1,
            quality: ctx.target_quality,
            ..initial
        };
        assert!(replayable_route(
            &ctx,
            almost_done,
            &[Action::BasicSynthesis]
        ));
    }
}
