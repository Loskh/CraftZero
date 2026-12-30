use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Instant;

use craftzero_core::{Action, ScenarioOracle, SimContext, SimContextKey, SimState, SolverDiskCache};
use craftzero_nn::{NeuralBackend, NeuralEvaluator};
use lru::LruCache;
use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::config::{SearchConfig, SearchTuning};
use crate::decision::fixed_advice;
use crate::handoff::{AsyncCertificateProbe, HandoffConfig, HandoffStats, StrictHandoffController};
use crate::mcts::{SearchResult, StochasticMCTS};
use crate::nodes::DecId;
use crate::table_free::{TableFreeBounds, TableFreeHandoffController, oracle_without_tables};

const MAX_SCENARIO_CACHE: usize = 8;
const MAX_CRAFT_SESSIONS: usize = 4;
const DEFAULT_TABLE_FREE_HANDOFF_NODES: u64 = 200_000;
/// Node floor of the table-free opening search, which runs once per scenario.
const TABLE_FREE_OPENING_MIN_NODES: u64 = 400_000;

struct ScenarioEntry {
    ctx: SimContext,
    oracle: Arc<ScenarioOracle>,
    async_probe: Arc<AsyncCertificateProbe>,
    /// Present exactly when the scenario was prepared without solver tables.
    table_free_bounds: Option<Arc<TableFreeBounds>>,
}

enum SessionHandoff {
    Strict(Box<StrictHandoffController>),
    TableFree(Box<TableFreeHandoffController>),
}

impl SessionHandoff {
    fn reset(&mut self) {
        match self {
            Self::Strict(c) => c.reset(),
            Self::TableFree(c) => c.reset(),
        }
    }

    fn advise(&mut self, state: &SimState, oracle: &ScenarioOracle) -> Option<Action> {
        match self {
            Self::Strict(c) => c.advise(state, oracle),
            Self::TableFree(c) => c.advise(state, oracle),
        }
    }

    fn stats(&self) -> HandoffStats {
        match self {
            Self::Strict(c) => c.stats,
            Self::TableFree(c) => c.stats,
        }
    }
}

struct CraftSession {
    mcts: Option<StochasticMCTS>,
    sims: usize,
    last_state: Option<SimState>,
    last_action: Option<Action>,
    rollback_root: Option<DecId>,
    rollback_action: Option<Action>,
    handoff: Option<SessionHandoff>,
}

impl CraftSession {
    fn new() -> Self {
        Self {
            mcts: None,
            sims: 0,
            last_state: None,
            last_action: None,
            rollback_root: None,
            rollback_action: None,
            handoff: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct HeadValues {
    pub value: f32,
    pub p_success: f32,
    pub rem_steps: f32,
    pub expected_quality_ratio: f32,
    pub can_finish: bool,
    pub qub: f64,
    pub slb: f64,
    pub root_value: f64,
}

#[derive(Debug, Clone)]
pub struct CandidateOutput {
    pub action: Action,
    pub prob: f32,
    pub prior: f32,
    pub q_value: f64,
    pub visits: u32,
    pub is_safe: bool,
}

#[derive(Debug, Clone)]
pub struct AdviseOutput {
    pub action: Option<Action>,
    pub terminal: bool,
    pub can_finish: bool,
    pub decision_source: &'static str,
    pub value_mode: &'static str,
    pub sims: usize,
    pub sims_executed: usize,
    pub cache_hit: bool,
    pub disk_cache_hit: bool,
    pub prepare_ms: f64,
    pub elapsed_ms: f64,
    pub heads: Option<HeadValues>,
    pub candidates: Vec<CandidateOutput>,
    pub oracle_metrics: Option<(bool, f64, f64, f64)>,
    pub search_tree_reused: Option<bool>,
    pub search_tt_hits: Option<usize>,
    pub search_distinct_leaves: Option<usize>,
    pub handoff_stats: Option<HandoffStats>,
}

/// High-level stateful inference engine wrapping LRU scenario cache (cap 8),
/// craft session cache (cap 4), preview isolation, and `prediction` rollback semantics.
pub struct InferenceEngine {
    pub backend: Arc<dyn NeuralBackend>,
    pub default_sims: usize,
    pub oracle_threads: usize,
    pub step_penalty: f64,
    pub handoff_cfg: HandoffConfig,
    pub disk_cache: Option<Arc<SolverDiskCache>>,
    /// Build no Raphael solver table (and never touch `disk_cache`); hand off
    /// with the table-free controller. Set before the first request: cached
    /// scenarios keep the mode they were prepared with.
    pub table_free: bool,
    /// Simulated-outcome budget of one table-free handoff probe.
    pub table_free_handoff_nodes: u64,
    /// Search controls of each new craft session. The handoff is configured by
    /// `handoff_cfg`, not by this.
    pub search_tuning: SearchTuning,
    scenarios: LruCache<SimContextKey, ScenarioEntry>,
    sessions: LruCache<(Option<String>, SimContextKey), CraftSession>,
    rng: StdRng,
}

type PreparedScenario = (
    SimContextKey,
    SimContext,
    Arc<ScenarioOracle>,
    Arc<AsyncCertificateProbe>,
    Option<Arc<TableFreeBounds>>,
    bool,
    bool,
    f64,
);

impl InferenceEngine {
    #[must_use]
    pub fn new(
        backend: Arc<dyn NeuralBackend>,
        default_sims: usize,
        oracle_threads: usize,
    ) -> Self {
        Self::new_with_cache(backend, default_sims, oracle_threads, None)
    }

    #[must_use]
    pub fn new_with_cache(
        backend: Arc<dyn NeuralBackend>,
        default_sims: usize,
        oracle_threads: usize,
        disk_cache: Option<Arc<SolverDiskCache>>,
    ) -> Self {
        let step_penalty = backend.model_info().step_penalty;
        Self {
            backend,
            default_sims,
            oracle_threads,
            step_penalty,
            handoff_cfg: HandoffConfig::for_serve(),
            disk_cache,
            table_free: false,
            table_free_handoff_nodes: DEFAULT_TABLE_FREE_HANDOFF_NODES,
            search_tuning: SearchTuning::for_serve(),
            scenarios: LruCache::new(NonZeroUsize::new(MAX_SCENARIO_CACHE).unwrap()),
            sessions: LruCache::new(NonZeroUsize::new(MAX_CRAFT_SESSIONS).unwrap()),
            rng: StdRng::seed_from_u64(0),
        }
    }

    /// Select table-free mode and the node budget of its handoff probes.
    #[must_use]
    pub fn with_table_free(mut self, enabled: bool, max_nodes: u64) -> Self {
        self.table_free = enabled;
        self.table_free_handoff_nodes = max_nodes;
        self
    }

    /// Replace the search controls, which default to `SearchTuning::for_serve`.
    #[must_use]
    pub fn with_search_tuning(mut self, tuning: SearchTuning) -> Self {
        self.search_tuning = tuning;
        self
    }

    /// Discard all mutable inference state after an interrupted request.
    pub fn reset(&mut self) {
        for (_, entry) in &self.scenarios {
            entry.async_probe.cancel();
        }
        self.sessions.clear();
        self.scenarios.clear();
        self.rng = StdRng::seed_from_u64(0);
    }

    fn get_or_prepare_scenario(&mut self, ctx: &SimContext) -> Result<PreparedScenario, String> {
        let key = ctx.key();
        if let Some(entry) = self.scenarios.get(&key) {
            return Ok((
                key,
                entry.ctx.clone(),
                Arc::clone(&entry.oracle),
                Arc::clone(&entry.async_probe),
                entry.table_free_bounds.clone(),
                true,
                false,
                0.0,
            ));
        }

        let t0 = Instant::now();
        let oracle = Arc::new(if self.table_free {
            oracle_without_tables(ctx.clone(), self.step_penalty)?
        } else {
            ScenarioOracle::new_with_cache(
                ctx.clone(),
                self.step_penalty,
                self.oracle_threads,
                self.disk_cache.as_deref(),
            )?
        });
        let table_free_bounds = self
            .table_free
            .then(|| Arc::new(TableFreeBounds::new(ctx.clone())));
        let disk_cache_hit = oracle.disk_cache_hit;
        let prepare_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let async_probe = Arc::new(if self.table_free {
            AsyncCertificateProbe::spawn_table_free(
                ctx.clone(),
                &oracle,
                self.table_free_handoff_nodes
                    .max(TABLE_FREE_OPENING_MIN_NODES),
            )
        } else {
            AsyncCertificateProbe::spawn(ctx.clone(), &oracle, self.handoff_cfg)
        });

        if let Some((evicted_key, evicted_entry)) = self.scenarios.push(
            key.clone(),
            ScenarioEntry {
                ctx: ctx.clone(),
                oracle: Arc::clone(&oracle),
                async_probe: Arc::clone(&async_probe),
                table_free_bounds: table_free_bounds.clone(),
            },
        ) && evicted_key != key
        {
            evicted_entry.async_probe.cancel();
            let to_remove: Vec<(Option<String>, SimContextKey)> = self
                .sessions
                .iter()
                .filter(|((_, ck), _)| ck == &evicted_key)
                .map(|(k, _)| k.clone())
                .collect();
            for sk in to_remove {
                self.sessions.pop(&sk);
            }
        }

        Ok((
            key,
            ctx.clone(),
            oracle,
            async_probe,
            table_free_bounds,
            false,
            disk_cache_hit,
            prepare_ms,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn advise(
        &mut self,
        ctx: &SimContext,
        state: SimState,
        craft_id: Option<String>,
        observed_action: Option<Action>,
        state_source: Option<&str>,
        is_preview: bool,
        sims_override: Option<usize>,
    ) -> Result<AdviseOutput, String> {
        let t0 = Instant::now();
        let (
            ctx_key,
            cached_ctx,
            oracle,
            async_probe,
            table_free_bounds,
            cache_hit,
            disk_cache_hit,
            prepare_ms,
        ) = self.get_or_prepare_scenario(ctx)?;
        let skey = (craft_id, ctx_key);

        let metrics = oracle.query_metrics(&state);
        // Without solver tables the oracle knows no quality or step bound, so
        // report the table-free ones.
        let (bound_can_finish, bound_qub, bound_slb) = table_free_bounds.as_ref().map_or(
            (metrics.can_finish, metrics.quality_ub, metrics.step_lb),
            |bounds| bounds.metrics(&state, &oracle),
        );
        let oracle_metrics = Some((
            bound_can_finish,
            f64::from(bound_qub),
            f64::from(bound_slb),
            metrics.finish_progress_ub,
        ));

        // 1. Terminal
        if state.is_search_terminal(&cached_ctx) {
            if !is_preview
                && let Some(sess) = self.sessions.get_mut(&skey)
            {
                if let Some(m) = sess.mcts.as_mut() {
                    m.reset();
                }
                if let Some(h) = sess.handoff.as_mut() {
                    h.reset();
                }
                sess.last_state = None;
                sess.last_action = None;
                sess.rollback_root = None;
                sess.rollback_action = None;
            }
            return Ok(AdviseOutput {
                action: None,
                terminal: true,
                can_finish: state.is_completed(&cached_ctx),
                decision_source: "terminal",
                value_mode: "",
                sims: 0,
                sims_executed: 0,
                cache_hit,
                disk_cache_hit,
                prepare_ms,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                heads: None,
                candidates: Vec::new(),
                oracle_metrics,
                search_tree_reused: None,
                search_tt_hits: None,
                search_distinct_leaves: None,
                handoff_stats: None,
            });
        }

        // 2. O(1) opener (TrainedEye) & deterministic post-target finish
        if let Some((act, origin)) = fixed_advice(&state, &cached_ctx, &oracle) {
            if !is_preview
                && let Some(sess) = self.sessions.get_mut(&skey)
            {
                sess.rollback_root = None;
                sess.rollback_action = None;
                sess.last_state = Some(state);
                sess.last_action = Some(act);
            }
            let can_fin = oracle.finish_can_finish(&state);
            return Ok(AdviseOutput {
                action: Some(act),
                terminal: false,
                can_finish: can_fin,
                decision_source: origin,
                value_mode: origin,
                sims: 0,
                sims_executed: 0,
                cache_hit,
                disk_cache_hit,
                prepare_ms,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                heads: None,
                candidates: Vec::new(),
                oracle_metrics,
                search_tree_reused: None,
                search_tt_hits: None,
                search_distinct_leaves: None,
                handoff_stats: None,
            });
        }

        // 3. Track 3 strict lock-win MPC handoff (live only)
        if !is_preview {
            if !self.sessions.contains(&skey) {
                self.sessions.put(skey.clone(), CraftSession::new());
            }
            let sess = self.sessions.get_mut(&skey).unwrap();
            let handoff = sess.handoff.get_or_insert_with(|| {
                if table_free_bounds.is_some() {
                    SessionHandoff::TableFree(Box::new(TableFreeHandoffController::new(
                        cached_ctx.clone(),
                        self.handoff_cfg,
                        self.table_free_handoff_nodes,
                        None,
                    )))
                } else {
                    SessionHandoff::Strict(Box::new(StrictHandoffController::new(
                        cached_ctx.clone(),
                        self.handoff_cfg,
                        Some(Arc::clone(&async_probe)),
                        None,
                    )))
                }
            });
            // The strict controller polls the probe itself.
            if let SessionHandoff::TableFree(controller) = handoff
                && !controller.has_opening_route()
                && let Some(route) = async_probe.get_route()
            {
                controller.attach_opening_route(route);
            }
            if let Some(act) = handoff.advise(&state, &oracle) {
                let h_stats = handoff.stats();
                if let Some(m) = sess.mcts.as_mut() {
                    m.reset();
                }
                sess.rollback_root = None;
                sess.rollback_action = None;
                sess.last_state = Some(state);
                sess.last_action = Some(act);
                return Ok(AdviseOutput {
                    action: Some(act),
                    terminal: false,
                    can_finish: true,
                    decision_source: "mpc_handoff",
                    value_mode: "mpc_handoff",
                    sims: 0,
                    sims_executed: 0,
                    cache_hit,
                    disk_cache_hit,
                    prepare_ms,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    heads: None,
                    candidates: Vec::new(),
                    oracle_metrics,
                    search_tree_reused: None,
                    search_tt_hits: None,
                    search_distinct_leaves: None,
                    handoff_stats: Some(h_stats),
                });
            }
        }

        // 4. Gumbel-Max DAG MCTS
        let sims = sims_override.unwrap_or(self.default_sims).max(1);
        let search_res: SearchResult = if is_preview {
            let mut cfg = SearchConfig::for_serve(sims, self.step_penalty);
            cfg.tuning = self.search_tuning;
            cfg.reuse_tree = false;
            let mut mcts = StochasticMCTS::new(cached_ctx.clone(), cfg);
            mcts.try_search(
                state,
                &oracle,
                self.backend.as_ref(),
                &mut self.rng,
                0.0,
                false,
            )?
        } else {
            if !self.sessions.contains(&skey) {
                self.sessions.put(skey.clone(), CraftSession::new());
            }
            let sess = self.sessions.get_mut(&skey).unwrap();
            if sess.mcts.is_none() || sess.sims != sims {
                let mut cfg = SearchConfig::for_serve(sims, self.step_penalty);
                cfg.tuning = self.search_tuning;
                sess.mcts = Some(StochasticMCTS::new(cached_ctx.clone(), cfg));
                sess.sims = sims;
                sess.last_state = None;
                sess.last_action = None;
                sess.rollback_root = None;
                sess.rollback_action = None;
            }
            let mcts = sess.mcts.as_mut().unwrap();
            let pref_act = observed_action.or(sess.last_action);
            let same_root = sess.last_state == Some(state)
                && mcts
                    .root
                    .is_some_and(|r| mcts.arena.decisions[r].state == state);

            if same_root {
                // keep existing root
            } else if let (Some(rb_root), Some(last_s)) = (sess.rollback_root, sess.last_state)
                && state.step == last_s.step
                && state != last_s
            {
                let rb_pref = observed_action.or(sess.rollback_action);
                if !mcts.advance_root_any(state, rb_pref, Some(rb_root), true) {
                    mcts.reset();
                }
                sess.rollback_root = None;
                sess.rollback_action = None;
            } else if state_source == Some("prediction") {
                let prev_root = mcts.root;
                let reused = mcts.advance_root_any(state, pref_act, None, false);
                if reused {
                    sess.rollback_root = prev_root;
                    sess.rollback_action = pref_act;
                    let mut keep = Vec::new();
                    if let Some(p) = prev_root {
                        keep.push(p);
                    }
                    if let Some(r) = mcts.root {
                        keep.push(r);
                    }
                    mcts.prune_node_table(&keep);
                } else {
                    mcts.reset();
                    sess.rollback_root = None;
                    sess.rollback_action = None;
                }
            } else {
                if !mcts.advance_root_any(state, pref_act, None, true) {
                    mcts.reset();
                }
                sess.rollback_root = None;
                sess.rollback_action = None;
            }

            let res = mcts.try_search(
                state,
                &oracle,
                self.backend.as_ref(),
                &mut self.rng,
                0.0,
                false,
            )?;
            sess.last_state = Some(state);
            sess.last_action = Some(res.action);
            res
        };

        let can_fin = oracle.finish_can_finish(&state);
        // Detailed root head values
        let ev = NeuralEvaluator::new(self.backend.as_ref());
        let out = ev.raw_output(&oracle, &state);
        let p_s = out.p_success[0].clamp(0.0, 1.0);
        let mut rem_s = out.rem_steps[0].max(0.0);
        let mut exp_q = out.expected_quality_ratio[0].clamp(0.0, 1.0);
        let mut val = craftzero_nn::compose_target_value(
            p_s,
            rem_s,
            state.step,
            metrics.step_lb,
            ev.step_penalty,
        );
        let mut out_ps = p_s;
        if let Some((hb_val, hb_ps)) = oracle.hard_bounds(&state) {
            val = hb_val as f32;
            out_ps = hb_ps as f32;
            exp_q = ((state.quality.max(0) as f32) / cached_ctx.target_quality.max(1) as f32)
                .min(1.0);
            if state.is_completed(&cached_ctx) {
                rem_s = 0.0;
            } else if (1..255).contains(&metrics.step_lb) && (hb_ps - 1.0).abs() < 1e-9 {
                rem_s = metrics.step_lb as f32;
            }
        }

        let heads = Some(HeadValues {
            value: val,
            p_success: out_ps,
            rem_steps: rem_s,
            expected_quality_ratio: exp_q,
            can_finish: bound_can_finish,
            qub: f64::from(bound_qub),
            slb: f64::from(bound_slb),
            root_value: search_res.root_value,
        });

        let candidates: Vec<CandidateOutput> = search_res
            .top_actions
            .iter()
            .take(8)
            .map(|r| CandidateOutput {
                action: r.action,
                prob: r.prob,
                prior: r.prior,
                q_value: r.q_value,
                visits: r.visits,
                is_safe: {
                    let mut mask_tmp = [false; craftzero_core::NUM_ACTIONS];
                    mask_tmp[r.action as usize] = true;
                    let (sm, ok) = oracle.finish_safe_mask(&state, false, Some(&mask_tmp), false);
                    ok && sm[r.action as usize]
                },
            })
            .collect();

        Ok(AdviseOutput {
            action: Some(search_res.action),
            terminal: false,
            can_finish: can_fin,
            decision_source: "search",
            value_mode: "decomposed",
            sims,
            sims_executed: search_res.sims_executed,
            cache_hit,
            disk_cache_hit,
            prepare_ms,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            heads,
            candidates,
            oracle_metrics,
            search_tree_reused: Some(search_res.tree_reused),
            search_tt_hits: Some(search_res.tt_hits),
            search_distinct_leaves: Some(search_res.distinct_leaves),
            handoff_stats: None,
        })
    }
}
