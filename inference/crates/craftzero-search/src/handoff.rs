use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::time::{Duration, Instant};

use craftzero_core::{
    Action, Condition, MidstateSolver, ScenarioOracle, SimContext, SimState, SolveOptions,
    action_success_rate, apply_action_outcome, chance_outcomes, count_game_steps,
    has_poor_condition, is_action_legal, legal_action_mask, next_condition_dist,
    supports_adversarial,
};
use rustc_hash::FxHashMap;

use crate::table_free::solve_table_free_opening_certificate;

const GOOD_COMPRESS_ACTIONS: [Action; 7] = [
    Action::ByregotsBlessing,
    Action::PreciseTouch,
    Action::IntensiveSynthesis,
    Action::PreparatoryTouch,
    Action::TricksOfTheTrade,
    Action::Groundwork,
    Action::DelicateSynthesis,
];
const EXCELLENT_COMPRESS_ACTIONS: [Action; 9] = [
    Action::ByregotsBlessing,
    Action::PreciseTouch,
    Action::PreparatoryTouch,
    Action::AdvancedTouch,
    Action::StandardTouch,
    Action::BasicTouch,
    Action::RefinedTouch,
    Action::IntensiveSynthesis,
    Action::TricksOfTheTrade,
];
const PLIANT_COMPRESS_ACTIONS: [Action; 9] = [
    Action::ImmaculateMend,
    Action::Manipulation,
    Action::WasteNot2,
    Action::MastersMend,
    Action::PreparatoryTouch,
    Action::WasteNot,
    Action::GreatStrides,
    Action::Innovation,
    Action::Veneration,
];
const STURDY_COMPRESS_ACTIONS: [Action; 9] = [
    Action::PreparatoryTouch,
    Action::Groundwork,
    Action::DelicateSynthesis,
    Action::CarefulSynthesis,
    Action::BasicSynthesis,
    Action::AdvancedTouch,
    Action::StandardTouch,
    Action::BasicTouch,
    Action::RefinedTouch,
];
const MALLEABLE_COMPRESS_ACTIONS: [Action; 6] = [
    Action::Groundwork,
    Action::CarefulSynthesis,
    Action::PrudentSynthesis,
    Action::BasicSynthesis,
    Action::DelicateSynthesis,
    Action::FinalAppraisal,
];
const PRIMED_COMPRESS_ACTIONS: [Action; 8] = [
    Action::Manipulation,
    Action::WasteNot2,
    Action::WasteNot,
    Action::Innovation,
    Action::Veneration,
    Action::GreatStrides,
    Action::QuickInnovation,
    Action::StellarSteadyHand,
];

#[inline]
fn favorable_candidates(cond: Condition) -> Option<&'static [Action]> {
    match cond {
        Condition::Good | Condition::GoodOmen => Some(&GOOD_COMPRESS_ACTIONS),
        Condition::Excellent => Some(&EXCELLENT_COMPRESS_ACTIONS),
        Condition::Pliant => Some(&PLIANT_COMPRESS_ACTIONS),
        Condition::Sturdy | Condition::Robust => Some(&STURDY_COMPRESS_ACTIONS),
        Condition::Malleable => Some(&MALLEABLE_COMPRESS_ACTIONS),
        Condition::Primed => Some(&PRIMED_COMPRESS_ACTIONS),
        _ => None,
    }
}

#[inline]
pub(crate) const fn goal(state: &SimState, ctx: &SimContext) -> bool {
    state.is_completed(ctx) && state.quality >= ctx.target_quality
}

#[inline]
fn seq_cost(actions: &[Action]) -> (i32, usize, u32) {
    let gs = count_game_steps(actions);
    let ta = actions.len();
    let dur: u32 = actions.iter().map(|a| a.duration_sec()).sum();
    (gs, ta, dur)
}

#[inline]
const fn supports_fast_adv_cert(ctx: &SimContext) -> bool {
    supports_adversarial(&ctx.recipe)
        && !ctx.recipe.force_normal
        && ctx.recipe.stellar_steady_hand_charges == 0
        && !ctx.stats.specialist
}

#[inline]
fn is_no_condition_roll(action: Action) -> bool {
    matches!(action, Action::FinalAppraisal | Action::MaterialMiracle)
}

/// Sound conservative full-branch verifier for a fixed deterministic suffix.
/// Preserves exact durability when `Action::Groundwork` still appears ahead and `durability < 20`.
#[must_use]
pub fn robust_dominated(
    state: &SimState,
    ctx: &SimContext,
    actions: &[Action],
    limit: usize,
    max_ms: Option<f64>,
) -> bool {
    if actions.is_empty() {
        return goal(state, ctx);
    }
    let deadline = max_ms.map(|ms| Instant::now() + Duration::from_secs_f64((ms / 1000.0).max(0.0)));
    let n = actions.len();
    let mut has_gw_after = vec![false; n + 1];
    for i in (0..n).rev() {
        has_gw_after[i] = has_gw_after[i + 1] || actions[i] == Action::Groundwork;
    }

    let mut states = vec![*state];
    for (i, &act) in actions.iter().enumerate() {
        if let Some(dl) = deadline
            && Instant::now() >= dl
        {
            return false;
        }
        let gw_rem = has_gw_after[i + 1];
        let mut todo: FxHashMap<(SimState, i32), SimState> = FxHashMap::default();
        for x in &states {
            if goal(x, ctx) {
                continue;
            }
            if x.step >= ctx.max_steps
                || !is_action_legal(x, ctx, act, false)
                || action_success_rate(x, act) != 100
            {
                return false;
            }
            for (_, y) in chance_outcomes(x, ctx, act) {
                if goal(&y, ctx) {
                    continue;
                }
                if y.is_terminal(ctx) {
                    return false;
                }
                let dur_key = if gw_rem && y.durability < 20 {
                    y.durability
                } else {
                    -1
                };
                let mut key_st = y;
                key_st.quality = 0;
                key_st.cp = 0;
                key_st.durability = 0;
                let key = (key_st, dur_key);
                todo.entry(key)
                    .and_modify(|prev| {
                        prev.quality = prev.quality.min(y.quality);
                        prev.cp = prev.cp.min(y.cp);
                        prev.durability = prev.durability.min(y.durability);
                    })
                    .or_insert(y);
                if todo.len() > limit {
                    return false;
                }
            }
        }
        states = todo.into_values().collect();
        if states.is_empty() {
            return true;
        }
    }
    states.is_empty()
}

#[derive(Debug, Clone, Copy)]
pub struct HandoffConfig {
    pub probe_max_slb: i32,
    pub probe_max_slb_heavy: i32,
    pub probe_timeout_ms: u64,
    pub probe_max_nodes: u64,
    pub probe_verify_limit: usize,
    pub probe_verify_max_ms: f64,
    pub probe_timeout_cooldown: u32,
    pub probe_reject_cooldown: u32,
    pub replan_turn_budget_ms: f64,
    pub replan_timeout_ms: u64,
    pub replan_max_nodes: u64,
    pub replan_verify_limit: usize,
    pub async_cert_max_nodes: u64,
    pub async_cert_timeout_ms: u64,
    pub async_cert_verify_limit: usize,
    /// Let the mid-craft probe plan through an active Heart and Soul.
    pub handoff_hs_probe: bool,
    /// Bound every solve by nodes only and ignore all wall-clock limits.
    pub deterministic: bool,
    /// On `force_normal` recipes, fall back to a re-planning certificate over
    /// Excellent branches when the fixed suffix fails verification.
    pub reactive_excellent: bool,
    /// State budget of one reactive certificate.
    pub reactive_max_states: usize,
    /// Solver call budget of one reactive certificate.
    pub reactive_max_solves: u32,
    /// Let the adversarial handle probe `force_normal` recipes.
    pub adv_force_normal: bool,
}

impl Default for HandoffConfig {
    fn default() -> Self {
        Self {
            probe_max_slb: 12,
            probe_max_slb_heavy: 8,
            probe_timeout_ms: 15,
            probe_max_nodes: 25_000,
            probe_verify_limit: 128,
            probe_verify_max_ms: 5.0,
            probe_timeout_cooldown: 4,
            probe_reject_cooldown: 2,
            replan_turn_budget_ms: 12.0,
            replan_timeout_ms: 6,
            replan_max_nodes: 12_000,
            replan_verify_limit: 128,
            async_cert_max_nodes: 1_200_000,
            async_cert_timeout_ms: 2_500,
            async_cert_verify_limit: 512,
            handoff_hs_probe: false,
            deterministic: false,
            reactive_excellent: false,
            reactive_max_states: 512,
            reactive_max_solves: 8,
            adv_force_normal: false,
        }
    }
}

impl HandoffConfig {
    #[must_use]
    pub fn for_serve() -> Self {
        #[cfg(any(feature = "v6-default", feature = "v8-tablefree-default"))]
        {
            Self {
                deterministic: true,
                probe_max_nodes: 25_000,
                reactive_excellent: true,
                ..Self::default()
            }
        }
        #[cfg(not(any(feature = "v6-default", feature = "v8-tablefree-default")))]
        {
            Self::default()
        }
    }
}

/// Non-blocking background opening certificate search using an ISOLATED single-threaded solver.
pub struct AsyncCertificateProbe {
    cancel: Arc<AtomicBool>,
    done: Arc<AtomicBool>,
    route: Arc<Mutex<Option<Vec<Action>>>>,
}

impl AsyncCertificateProbe {
    pub fn spawn(ctx: SimContext, oracle: &ScenarioOracle, cfg: HandoffConfig) -> Self {
        let cancel = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));
        let route = Arc::new(Mutex::new(None));

        if oracle.handle_norm.is_none() {
            done.store(true, Ordering::Release);
            return Self {
                cancel,
                done,
                route,
            };
        }
        let s0 = SimState::initial(&ctx);
        let (can_fin, qub, _) = oracle.query_norm_metrics(&s0);
        if !can_fin || qub < ctx.target_quality {
            done.store(true, Ordering::Release);
            return Self {
                cancel,
                done,
                route,
            };
        }

        let use_adv = supports_fast_adv_cert(&ctx);
        let cancel_c = Arc::clone(&cancel);
        let done_c = Arc::clone(&done);
        let route_c = Arc::clone(&route);
        let _ = std::thread::Builder::new()
            .name("craftzero-async-cert".to_string())
            .spawn(move || {
                if !cancel_c.load(Ordering::Acquire)
                    && let Ok(isolated) = MidstateSolver::create(
                        ctx.clone(),
                        use_adv,
                        false,
                        false,
                        None,
                        1,
                    )
                    && !cancel_c.load(Ordering::Acquire)
                {
                    let opts = SolveOptions {
                        min_quality: ctx.target_quality.clamp(0, 65535) as u16,
                        allow_non_max_quality_override: Some(false),
                        max_nodes: cfg.async_cert_max_nodes,
                        timeout_ms: cfg.async_cert_timeout_ms,
                        ..SolveOptions::default()
                    };
                    let sol = isolated.solve_from(&s0, &opts, use_adv.then_some(2), 0);
                    if !cancel_c.load(Ordering::Acquire)
                        && sol.reaches_target(ctx.target_quality)
                        && !sol.actions.is_empty()
                        && robust_dominated(
                            &s0,
                            &ctx,
                            &sol.actions,
                            cfg.async_cert_verify_limit,
                            None,
                        )
                    {
                        *route_c.lock().unwrap() = Some(sol.actions);
                    }
                }
                done_c.store(true, Ordering::Release);
            });

        Self {
            cancel,
            done,
            route,
        }
    }

    /// Background form of `solve_table_free_opening_certificate`. It builds no
    /// solver table. `cancel` discards the result; a search that has already
    /// started still runs to its node bound.
    #[must_use]
    pub fn spawn_table_free(ctx: SimContext, oracle: &ScenarioOracle, max_nodes: u64) -> Self {
        let cancel = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));
        let route = Arc::new(Mutex::new(None));

        let worker = oracle.fork_worker();
        let cancel_c = Arc::clone(&cancel);
        let done_c = Arc::clone(&done);
        let route_c = Arc::clone(&route);
        let _ = std::thread::Builder::new()
            .name("craftzero-async-cert".to_string())
            .spawn(move || {
                if !cancel_c.load(Ordering::Acquire) {
                    let found = solve_table_free_opening_certificate(&ctx, &worker, max_nodes);
                    if !cancel_c.load(Ordering::Acquire) {
                        *route_c.lock().unwrap() = found;
                    }
                }
                done_c.store(true, Ordering::Release);
            });

        Self {
            cancel,
            done,
            route,
        }
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Release);
    }

    #[must_use]
    pub fn get_route(&self) -> Option<Vec<Action>> {
        if !self.done.load(Ordering::Acquire) {
            return None;
        }
        self.route.lock().unwrap().clone()
    }
}

/// Synchronous opening certificate helper for deterministic offline evaluation.
/// Reuses the oracle's solver tables, so it builds no new solver unless the
/// adversarial certificate is eligible and the oracle has no such handle.
#[must_use]
pub fn solve_opening_certificate(
    ctx: &SimContext,
    oracle: &ScenarioOracle,
    cfg: &HandoffConfig,
) -> Option<Vec<Action>> {
    let norm = oracle.handle_norm.as_deref()?;
    let s0 = SimState::initial(ctx);
    let (can_fin, qub, _) = oracle.query_norm_metrics(&s0);
    if !can_fin || qub < ctx.target_quality {
        return None;
    }

    let timeout_ms = if cfg.deterministic {
        0
    } else {
        cfg.async_cert_timeout_ms
    };

    let opts = SolveOptions {
        min_quality: ctx.target_quality.clamp(0, 65535) as u16,
        allow_non_max_quality_override: Some(false),
        max_nodes: cfg.async_cert_max_nodes,
        timeout_ms,
        ..SolveOptions::default()
    };
    let certify = |handle: &MidstateSolver, guard: Option<u8>| {
        let sol = handle.solve_from(&s0, &opts, guard, 0);
        (sol.reaches_target(ctx.target_quality)
            && !sol.actions.is_empty()
            && robust_dominated(&s0, ctx, &sol.actions, cfg.async_cert_verify_limit, None))
        .then_some(sol.actions)
    };

    if let Some(route) = certify(norm, None) {
        return Some(route);
    }
    if !supports_fast_adv_cert(ctx) {
        return None;
    }
    if let Some(adv) = oracle.handle_adv.as_deref() {
        return certify(adv, Some(2));
    }
    let adv = MidstateSolver::create(ctx.clone(), true, false, false, None, 0).ok()?;
    certify(&adv, Some(2))
}

pub(crate) fn build_opening_attachment_map(
    ctx: &SimContext,
    route: &[Action],
    max_depth: usize,
) -> FxHashMap<SimState, Vec<Action>> {
    let mut map = FxHashMap::default();
    let mut frontier = vec![(SimState::initial(ctx), route.to_vec())];
    for _ in 0..max_depth {
        let mut next = Vec::new();
        for (s, seq) in frontier {
            if seq.is_empty() || s.is_terminal(ctx) {
                continue;
            }
            let act = seq[0];
            let rem = seq[1..].to_vec();
            map.insert(s, seq);
            if !is_action_legal(&s, ctx, act, false) {
                continue;
            }
            for (_, child) in chance_outcomes(&s, ctx, act) {
                if !child.is_terminal(ctx) && !rem.is_empty() {
                    next.push((child, rem.clone()));
                }
            }
            if map.len() > 512 {
                return map;
            }
        }
        if next.is_empty() {
            break;
        }
        frontier = next;
    }
    map
}

#[derive(Debug, Default, Clone, Copy, serde::Serialize)]
pub struct HandoffStats {
    pub handoff_turns: u32,
    pub zero_search_turns: u32,
    pub compressed_turns: u32,
    pub probe_calls: u32,
    pub probe_hits: u32,
    pub fallbacks: u32,
    /// Probe hits that needed the reactive Excellent certificate.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub reactive_hits: u32,
}

#[allow(clippy::trivially_copy_pass_by_ref)] // signature fixed by `skip_serializing_if`
fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

struct ReactiveCertifier<'a> {
    handle: &'a MidstateSolver,
    ctx: &'a SimContext,
    cfg: &'a HandoffConfig,
    out: FxHashMap<SimState, Vec<Action>>,
    states_visited: usize,
    solves_used: u32,
}

impl ReactiveCertifier<'_> {
    /// Returns `true` only if every chance branch from `x` reaches the goal by
    /// following `out`, or the fixed suffix stored for an ancestor in `out`.
    fn certify(&mut self, x: SimState, seq: &[Action]) -> bool {
        let ctx = self.ctx;
        if goal(&x, ctx) || self.out.contains_key(&x) {
            return true;
        }
        if seq.is_empty() || x.step >= ctx.max_steps {
            return false;
        }
        self.states_visited += 1;
        if self.states_visited > self.cfg.reactive_max_states {
            return false;
        }
        if robust_dominated(&x, ctx, seq, self.cfg.probe_verify_limit, None) {
            self.out.entry(x).or_insert_with(|| seq.to_vec());
            return true;
        }

        let mut candidates = if Condition::from_u8(x.condition) == Some(Condition::Excellent) {
            self.excellent_plans(&x)
        } else {
            Vec::new()
        };
        // A Normal or Good state keeps its plan and re-plans at an Excellent child.
        candidates.push(seq.to_vec());

        for cand in candidates {
            let act = cand[0];
            if !is_action_legal(&x, ctx, act, false) || action_success_rate(&x, act) != 100 {
                continue;
            }
            let all_branches = chance_outcomes(&x, ctx, act).into_iter().all(|(_, y)| {
                goal(&y, ctx) || (!y.is_terminal(ctx) && self.certify(y, &cand[1..]))
            });
            if all_branches {
                self.out.entry(x).or_insert(cand);
                return true;
            }
        }
        false
    }

    /// Plans that spend the Excellent condition at `x`, then solve from Normal.
    fn excellent_plans(&mut self, x: &SimState) -> Vec<Vec<Action>> {
        let ctx = self.ctx;
        let tq = ctx.target_quality;
        let mut plans = Vec::new();
        for &act in &EXCELLENT_COMPRESS_ACTIONS {
            if !is_action_legal(x, ctx, act, false) || action_success_rate(x, act) != 100 {
                continue;
            }
            let after = apply_action_outcome(x, ctx, act, true);
            if after.is_completed(ctx) {
                if after.quality >= tq {
                    plans.push(vec![act]);
                }
                continue;
            }
            if after.durability <= 0 || after.step >= ctx.max_steps {
                continue;
            }
            // With one delineation left for either specialist action, the
            // solver runs once for each.
            let split = ctx.stats.specialist
                && (ctx.stats.delineations - after.delineations_used()).max(0) == 1
                && !after.heart_and_soul_used
                && !after.heart_and_soul_active
                && !after.quick_innovation_used
                && ctx.stats.level >= 96;
            let cost = if split { 2 } else { 1 };
            if self.solves_used + cost > self.cfg.reactive_max_solves {
                continue;
            }
            // Solve from Normal; `certify` then checks every real condition.
            let query = after.with_condition(Condition::Normal as u8);
            if !self.handle.can_finish(&query)
                || (query.quality < tq && self.handle.quality_upper_bound(&query, None, 0) < tq)
            {
                continue;
            }
            self.solves_used += cost;
            let opts = SolveOptions {
                min_quality: tq.clamp(0, 65535) as u16,
                allow_non_max_quality_override: Some(false),
                max_nodes: self.cfg.replan_max_nodes,
                timeout_ms: 0,
                ..SolveOptions::default()
            };
            let sol = self.handle.solve_from(&query, &opts, None, 0);
            if sol.reaches_target(tq) && !sol.actions.is_empty() {
                let mut plan = Vec::with_capacity(1 + sol.actions.len());
                plan.push(act);
                plan.extend_from_slice(&sol.actions);
                plans.push(plan);
            }
        }
        plans
    }
}

/// Certify a plan that may change after an Excellent roll. On success the map
/// holds a verified plan for `state` and for every branch state that needs one.
fn certify_reactive_excellent(
    state: &SimState,
    seq: &[Action],
    handle: &MidstateSolver,
    ctx: &SimContext,
    cfg: &HandoffConfig,
) -> Option<FxHashMap<SimState, Vec<Action>>> {
    let mut certifier = ReactiveCertifier {
        handle,
        ctx,
        cfg,
        out: FxHashMap::default(),
        states_visited: 0,
        solves_used: 0,
    };
    certifier.certify(*state, seq).then_some(certifier.out)
}

/// Per-craft Track 3 strict lock-win MPC controller (zero salvage handoff).
#[cfg_attr(test, derive(Clone))]
pub struct StrictHandoffController {
    ctx: SimContext,
    pub cfg: HandoffConfig,
    async_probe: Option<Arc<AsyncCertificateProbe>>,
    opening_route: Option<Vec<Action>>,
    opening_states: Option<FxHashMap<SimState, Vec<Action>>>,
    locked_next: FxHashMap<SimState, Vec<Action>>,
    /// Reactive certificate: a verified plan for each branch state.
    reactive: FxHashMap<SimState, Vec<Action>>,
    last_decision: Option<(SimState, Vec<Action>)>,
    timeout_cooldown: u32,
    reject_cooldown: u32,
    last_probe_quality: i32,
    pub stats: HandoffStats,
}

impl StrictHandoffController {
    #[must_use]
    pub fn new(
        ctx: SimContext,
        cfg: HandoffConfig,
        async_probe: Option<Arc<AsyncCertificateProbe>>,
        opening_route: Option<Vec<Action>>,
    ) -> Self {
        let opening_states = opening_route
            .as_ref()
            .map(|r| build_opening_attachment_map(&ctx, r, 3));
        Self {
            ctx,
            cfg,
            async_probe,
            opening_route,
            opening_states,
            locked_next: FxHashMap::default(),
            reactive: FxHashMap::default(),
            last_decision: None,
            timeout_cooldown: 0,
            reject_cooldown: 0,
            last_probe_quality: -1,
            stats: HandoffStats::default(),
        }
    }

    pub fn reset(&mut self) {
        self.locked_next.clear();
        self.reactive.clear();
        self.last_decision = None;
        self.timeout_cooldown = 0;
        self.reject_cooldown = 0;
        self.last_probe_quality = -1;
    }

    fn refresh_async_route(&mut self) {
        if self.opening_route.is_none()
            && let Some(probe) = &self.async_probe
            && let Some(r) = probe.get_route()
        {
            self.opening_states = Some(build_opening_attachment_map(&self.ctx, &r, 3));
            self.opening_route = Some(r);
        }
    }

    fn commit_plan(&mut self, state: SimState, seq: Vec<Action>) -> Action {
        let chosen = seq[0];
        let rem = seq[1..].to_vec();
        self.locked_next.clear();
        if !rem.is_empty() {
            for (_, child) in chance_outcomes(&state, &self.ctx, chosen) {
                if !child.is_terminal(&self.ctx) {
                    self.locked_next.insert(child, rem.clone());
                }
            }
        }
        self.last_decision = Some((state, seq));
        self.stats.handoff_turns += 1;
        chosen
    }

    fn try_compress_step(
        &mut self,
        state: &SimState,
        oracle: &ScenarioOracle,
        current_seq: Vec<Action>,
    ) -> Vec<Action> {
        let Some(handle) = oracle.handle_norm.as_ref() else {
            return current_seq;
        };
        let Some(cond) = Condition::from_u8(state.condition) else {
            return current_seq;
        };
        let Some(cands) = favorable_candidates(cond) else {
            return current_seq;
        };

        let ctx = &self.ctx;
        let tq = ctx.target_quality;
        let mut best_seq = current_seq;
        let mut best_cost = seq_cost(&best_seq);
        let mut improved = false;
        let deadline = (!self.cfg.deterministic).then(|| {
            Instant::now()
                + Duration::from_secs_f64((self.cfg.replan_turn_budget_ms / 1000.0).max(0.0))
        });
        let replan_timeout_ms = if self.cfg.deterministic {
            0
        } else {
            self.cfg.replan_timeout_ms
        };
        let legal_m = legal_action_mask(state, ctx, true);

        for &act in cands {
            if deadline.is_some_and(|d| Instant::now() >= d) {
                break;
            }
            if !legal_m[act as usize] || action_success_rate(state, act) != 100 {
                continue;
            }
            let after = apply_action_outcome(state, ctx, act, true);
            if after.is_completed(ctx) {
                if after.quality >= tq {
                    let cand = vec![act];
                    let cc = seq_cost(&cand);
                    if cc < best_cost {
                        best_seq = cand;
                        best_cost = cc;
                        improved = true;
                    }
                }
                continue;
            }
            if after.durability <= 0 || after.step >= ctx.max_steps {
                continue;
            }
            let child_state = if is_no_condition_roll(act) {
                after.with_condition(state.condition)
            } else {
                let dist = next_condition_dist(
                    state.condition,
                    &after,
                    ctx,
                    act,
                    Some(state.material_miracle_remaining_us),
                );
                if dist.len() == 1 {
                    after.with_condition(dist[0].0 as u8)
                } else {
                    after.with_condition(Condition::Normal as u8)
                }
            };
            let query_state = child_state.with_condition(Condition::Normal as u8);
            if !handle.can_finish(&query_state) {
                continue;
            }
            if query_state.quality < tq && handle.quality_upper_bound(&query_state, None, 0) < tq {
                continue;
            }
            let slb = handle.step_lower_bound(&query_state, false, None, 0);
            let act_gs = i32::from(!act.is_zero_step());
            if act_gs + slb >= best_cost.0 && act != best_seq[0] {
                continue;
            }
            let max_steps_allowed = (best_cost.0 - act_gs).clamp(1, 255) as u8;
            let opts = SolveOptions {
                min_quality: tq.clamp(0, 65535) as u16,
                max_steps: max_steps_allowed,
                allow_non_max_quality_override: Some(false),
                max_nodes: self.cfg.replan_max_nodes,
                timeout_ms: replan_timeout_ms,
                ..SolveOptions::default()
            };
            let sol = handle.solve_from(&query_state, &opts, None, 0);
            if !sol.reaches_target(tq) || sol.actions.is_empty() {
                continue;
            }
            let mut cand = Vec::with_capacity(1 + sol.actions.len());
            cand.push(act);
            cand.extend_from_slice(&sol.actions);
            let cc = seq_cost(&cand);
            if cc >= best_cost {
                continue;
            }
            let rem_ms = deadline.map(|d| {
                (d.saturating_duration_since(Instant::now()).as_secs_f64() * 1000.0).max(1.0)
            });
            if robust_dominated(state, ctx, &cand, self.cfg.replan_verify_limit, rem_ms) {
                best_seq = cand;
                best_cost = cc;
                improved = true;
            }
        }
        if improved {
            self.stats.compressed_turns += 1;
        }
        best_seq
    }

    pub fn advise(&mut self, state: &SimState, oracle: &ScenarioOracle) -> Option<Action> {
        if state.is_terminal(&self.ctx) || state.quality >= self.ctx.target_quality {
            return None;
        }
        let handle = oracle.handle_norm.as_ref()?;

        // 1. Exact duplicate repeat
        if let Some((last_s, last_seq)) = &self.last_decision
            && last_s == state
        {
            self.stats.zero_search_turns += 1;
            return Some(last_seq[0]);
        }

        // Reactive certificate. Its plans are already verified per state, so
        // they take precedence over the open-loop suffix and are never compressed.
        if let Some(seq) = self.reactive.get(state).cloned() {
            self.stats.zero_search_turns += 1;
            return Some(self.commit_plan(*state, seq));
        }

        // 2. Locked verified suffix
        if let Some(locked_seq) = self.locked_next.get(state).cloned() {
            let cond = Condition::from_u8(state.condition);
            let seq = if !matches!(
                cond,
                Some(Condition::Normal | Condition::Centered | Condition::Poor)
            ) && count_game_steps(&locked_seq) >= 2
            {
                self.try_compress_step(state, oracle, locked_seq)
            } else {
                self.stats.zero_search_turns += 1;
                locked_seq
            };
            return Some(self.commit_plan(*state, seq));
        }

        if !self.locked_next.is_empty() || !self.reactive.is_empty() {
            self.locked_next.clear();
            self.reactive.clear();
            self.last_decision = None;
            self.stats.fallbacks += 1;
        }

        // 3. Opening certificate
        self.refresh_async_route();
        if let Some(opening) = self.opening_route.clone() {
            let s0 = SimState::initial(&self.ctx);
            if *state == s0 {
                self.stats.zero_search_turns += 1;
                return Some(self.commit_plan(*state, opening));
            }
            let mut s0_mir = s0;
            s0_mir.material_miracle_available = true;
            if *state == s0_mir
                && robust_dominated(state, &self.ctx, &opening, self.cfg.probe_verify_limit, None)
            {
                self.stats.zero_search_turns += 1;
                return Some(self.commit_plan(*state, opening));
            }
            if let Some(attached) = self
                .opening_states
                .as_ref()
                .and_then(|m| m.get(state))
                .cloned()
            {
                let cond = Condition::from_u8(state.condition);
                let seq = if !matches!(
                    cond,
                    Some(Condition::Normal | Condition::Centered | Condition::Poor)
                ) && count_game_steps(&attached) >= 2
                {
                    self.try_compress_step(state, oracle, attached)
                } else {
                    self.stats.zero_search_turns += 1;
                    attached
                };
                return Some(self.commit_plan(*state, seq));
            }
        }

        // 4. Mid-craft strict handoff probe
        let mut probe_state = *state;
        if state.heart_and_soul_active {
            if !self.cfg.handoff_hs_probe {
                return None;
            }
            // Plan as if Heart and Soul were absent. Every candidate below is
            // still verified by `robust_dominated` on the real `state`.
            probe_state.heart_and_soul_active = false;
        }
        let metrics = oracle.query_metrics(&probe_state);
        if !metrics.can_finish || metrics.quality_ub < self.ctx.target_quality {
            return None;
        }
        let max_slb = if self.ctx.recipe.stellar_steady_hand_charges >= 2 {
            self.cfg.probe_max_slb_heavy
        } else {
            self.cfg.probe_max_slb
        };
        if metrics.step_lb > max_slb {
            return None;
        }

        if self.timeout_cooldown > 0 {
            if metrics.step_lb > 5 {
                self.timeout_cooldown -= 1;
                return None;
            }
        } else if self.reject_cooldown > 0
            && metrics.step_lb > 6
            && state.quality < self.last_probe_quality + 2 * self.ctx.base_quality
        {
            self.reject_cooldown -= 1;
            return None;
        }

        let cond = Condition::from_u8(state.condition);
        self.stats.probe_calls += 1;
        self.last_probe_quality = state.quality;
        let tq = self.ctx.target_quality;
        let has_poor = (!self.ctx.recipe.is_expert)
            && has_poor_condition(self.ctx.recipe.conditions_flag)
            && (!self.ctx.recipe.force_normal || self.cfg.adv_force_normal);
        let probe_timeout_ms = if self.cfg.deterministic {
            0
        } else {
            self.cfg.probe_timeout_ms
        };
        let verify_max_ms = (!self.cfg.deterministic).then_some(self.cfg.probe_verify_max_ms);

        if has_poor && let Some(h_adv) = oracle.handle_adv.as_ref() {
            let guard = match cond {
                Some(Condition::Poor) => 0,
                Some(Condition::Excellent) => 1,
                _ => 2,
            };
            if h_adv.quality_upper_bound(&probe_state, Some(guard), 0) >= tq {
                let opts = SolveOptions {
                    min_quality: tq.clamp(0, 65535) as u16,
                    allow_non_max_quality_override: Some(false),
                    max_nodes: self.cfg.probe_max_nodes,
                    timeout_ms: probe_timeout_ms,
                    ..SolveOptions::default()
                };
                let sol_a = h_adv.solve_from(&probe_state, &opts, Some(guard), 0);
                if sol_a.reaches_target(tq)
                    && !sol_a.actions.is_empty()
                    && robust_dominated(
                        state,
                        &self.ctx,
                        &sol_a.actions,
                        self.cfg.probe_verify_limit,
                        verify_max_ms,
                    )
                {
                    self.stats.probe_hits += 1;
                    self.timeout_cooldown = 0;
                    self.reject_cooldown = 0;
                    let mut seq = sol_a.actions;
                    if !matches!(
                        cond,
                        Some(Condition::Normal | Condition::Centered | Condition::Poor)
                    ) && count_game_steps(&seq) >= 2
                    {
                        seq = self.try_compress_step(state, oracle, seq);
                    }
                    return Some(self.commit_plan(*state, seq));
                }
            }
        }

        let opts = SolveOptions {
            min_quality: tq.clamp(0, 65535) as u16,
            allow_non_max_quality_override: Some(false),
            max_nodes: self.cfg.probe_max_nodes,
            timeout_ms: probe_timeout_ms,
            ..SolveOptions::default()
        };
        let sol = handle.solve_from(&probe_state, &opts, None, 0);
        let reaches = sol.reaches_target(tq) && !sol.actions.is_empty();
        if reaches
            && robust_dominated(
                state,
                &self.ctx,
                &sol.actions,
                self.cfg.probe_verify_limit,
                verify_max_ms,
            )
        {
            self.stats.probe_hits += 1;
            self.timeout_cooldown = 0;
            self.reject_cooldown = 0;
            let mut seq = sol.actions;
            if !matches!(
                cond,
                Some(Condition::Normal | Condition::Centered | Condition::Poor)
            ) && count_game_steps(&seq) >= 2
            {
                seq = self.try_compress_step(state, oracle, seq);
            }
            return Some(self.commit_plan(*state, seq));
        }

        if reaches
            && self.cfg.reactive_excellent
            && self.ctx.recipe.force_normal
            && let Some(map) =
                certify_reactive_excellent(state, &sol.actions, handle, &self.ctx, &self.cfg)
        {
            // The root failed `robust_dominated`, but the certifier still
            // inserts it once all of its branches are covered.
            let root_seq = map.get(state).cloned().expect("certified root plan");
            self.reactive.clear();
            self.reactive = map;
            self.stats.probe_hits += 1;
            self.stats.reactive_hits += 1;
            self.timeout_cooldown = 0;
            self.reject_cooldown = 0;
            return Some(self.commit_plan(*state, root_seq));
        }

        if sol.status == craftzero_core::SolveStatus::Interrupted {
            self.timeout_cooldown = self.cfg.probe_timeout_cooldown;
        } else {
            self.reject_cooldown = self.cfg.probe_reject_cooldown;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use craftzero_core::CrafterStats;
    use craftzero_data::RaphaelCatalog;

    #[test]
    fn heart_and_soul_probe_is_opt_in_and_verified_on_the_real_state() {
        assert!(!HandoffConfig::default().handoff_hs_probe);
        let recipe = RaphaelCatalog::global_embedded()
            .to_recipe_spec(35584, 100)
            .unwrap();
        let stats = CrafterStats {
            specialist: true,
            ..Default::default()
        };
        let ctx = SimContext::create(recipe, stats, 0, Some(3000), 80);
        let oracle = ScenarioOracle::new(ctx.clone(), 0.001, 1).unwrap();
        // One touch and one synthesis short, with Heart and Soul still active.
        let state = SimState {
            step: 10,
            progress: ctx.recipe.progress - ctx.base_progress,
            quality: ctx.target_quality - ctx.base_quality,
            durability: 30,
            cp: 200,
            heart_and_soul_used: true,
            heart_and_soul_active: true,
            ..SimState::initial(&ctx)
        };
        // Node-bounded, so the result does not depend on machine speed.
        let cfg = HandoffConfig {
            probe_timeout_ms: 0,
            probe_max_nodes: 2_000_000,
            probe_verify_max_ms: 60_000.0,
            replan_turn_budget_ms: 60_000.0,
            replan_timeout_ms: 0,
            ..HandoffConfig::default()
        };

        let mut off = StrictHandoffController::new(ctx.clone(), cfg, None, None);
        assert_eq!(off.advise(&state, &oracle), None);
        assert_eq!(off.stats.probe_calls, 0);

        let probing = HandoffConfig {
            handoff_hs_probe: true,
            ..cfg
        };
        let mut on = StrictHandoffController::new(ctx.clone(), probing, None, None);
        let action = on.advise(&state, &oracle).expect("verified plan");
        assert_eq!((on.stats.probe_calls, on.stats.probe_hits), (1, 1));
        let (committed, plan) = on.last_decision.clone().unwrap();
        assert_eq!(committed, state);
        assert!(committed.heart_and_soul_active);
        assert_eq!(plan[0], action);
        assert!(robust_dominated(&state, &ctx, &plan, 4096, None));

        // An unreachable target still yields no handoff.
        let hopeless = SimState {
            quality: 0,
            cp: 0,
            durability: 5,
            ..state
        };
        let mut on = StrictHandoffController::new(ctx.clone(), probing, None, None);
        assert_eq!(on.advise(&hopeless, &oracle), None);
        assert_eq!(on.stats.probe_hits, 0);
    }

    #[test]
    fn opt_in_handoff_fields_leave_defaults_unchanged() {
        let c = HandoffConfig::default();
        assert_eq!((c.probe_max_slb, c.probe_max_slb_heavy), (12, 8));
        assert_eq!((c.probe_timeout_ms, c.probe_max_nodes), (15, 25_000));
        assert_eq!((c.probe_verify_limit, c.probe_verify_max_ms), (128, 5.0));
        assert_eq!((c.probe_timeout_cooldown, c.probe_reject_cooldown), (4, 2));
        assert_eq!((c.replan_turn_budget_ms, c.replan_timeout_ms), (12.0, 6));
        assert_eq!((c.replan_max_nodes, c.replan_verify_limit), (12_000, 128));
        assert_eq!(
            (c.async_cert_max_nodes, c.async_cert_timeout_ms),
            (1_200_000, 2_500)
        );
        assert_eq!(c.async_cert_verify_limit, 512);
        assert!(!c.handoff_hs_probe && !c.deterministic);
        assert!(!c.reactive_excellent && !c.adv_force_normal);
        assert_eq!((c.reactive_max_states, c.reactive_max_solves), (512, 8));
    }

    /// A regular 4-orb craft: Normal, Good and Excellent, with Poor only after
    /// Excellent.
    fn four_orb_ctx() -> SimContext {
        let mut recipe = RaphaelCatalog::global_embedded()
            .to_recipe_spec(35584, 100)
            .unwrap();
        recipe.force_normal = true;
        recipe.conditions_flag = 15;
        let mut probs = [0.0; craftzero_core::NUM_CONDITIONS];
        probs[..3].copy_from_slice(&[0.71, 0.25, 0.04]);
        recipe.condition_probs = probs;
        SimContext::create(recipe, CrafterStats::default(), 0, None, 60)
    }

    /// One synthesis and `quarters / 4` base-quality touches short.
    fn late_state(ctx: &SimContext, quarters: i32) -> SimState {
        SimState {
            step: 10,
            progress: ctx.recipe.progress - ctx.base_progress,
            quality: ctx.target_quality - quarters * ctx.base_quality / 4,
            durability: 30,
            cp: 120,
            inner_quiet: 4,
            ..SimState::initial(ctx)
        }
    }

    /// Its Excellent branches can only be won by changing the plan.
    fn replan_state(ctx: &SimContext) -> SimState {
        SimState {
            cp: 160,
            ..late_state(ctx, 38)
        }
    }

    /// Visit every chance branch and return the number of completed leaves.
    /// `replanned` counts turns where the certificate overrode the fixed suffix.
    fn play_all_branches(
        controller: &StrictHandoffController,
        state: SimState,
        oracle: &ScenarioOracle,
        replanned: &mut u32,
    ) -> u32 {
        let ctx = &oracle.ctx;
        if state.is_terminal(ctx) {
            assert!(goal(&state, ctx), "failed leaf: {state:?}");
            assert_eq!(controller.stats.fallbacks, 0);
            return 1;
        }
        assert!(state.step < ctx.max_steps, "out of steps: {state:?}");
        let mut next = controller.clone();
        let action = next.advise(&state, oracle).unwrap_or_else(|| {
            // The controller stops at target quality; the finisher completes.
            assert!(state.quality >= ctx.target_quality, "no plan: {state:?}");
            crate::decision::fixed_advice(&state, ctx, oracle)
                .expect("finisher")
                .0
        });
        assert_eq!(next.stats.fallbacks, 0, "fallback at {state:?}");
        assert!(is_action_legal(&state, ctx, action, false));
        if let Some(plan) = controller.reactive.get(&state)
            && controller
                .locked_next
                .get(&state)
                .is_some_and(|l| l != plan)
        {
            *replanned += 1;
        }
        chance_outcomes(&state, ctx, action)
            .into_iter()
            .map(|(_, child)| play_all_branches(&next, child, oracle, replanned))
            .sum()
    }

    #[test]
    fn reactive_excellent_certificate_wins_every_branch() {
        let ctx = four_orb_ctx();
        let oracle = ScenarioOracle::new(ctx.clone(), 0.001, 1).unwrap();
        let state = replan_state(&ctx);
        let cfg = HandoffConfig {
            deterministic: true,
            ..HandoffConfig::default()
        };

        // The fixed suffix fails only because of the Excellent -> Poor branch.
        let opts = SolveOptions {
            min_quality: ctx.target_quality as u16,
            allow_non_max_quality_override: Some(false),
            max_nodes: cfg.probe_max_nodes,
            ..SolveOptions::default()
        };
        let sol = oracle
            .handle_norm
            .as_ref()
            .unwrap()
            .solve_from(&state, &opts, None, 0);
        assert!(sol.reaches_target(ctx.target_quality));
        let limit = cfg.probe_verify_limit;
        assert!(!robust_dominated(&state, &ctx, &sol.actions, limit, None));
        let mut no_excellent = ctx.clone();
        no_excellent
            .active_conditions
            .retain(|&(c, _)| c != Condition::Excellent);
        assert!(robust_dominated(
            &state,
            &no_excellent,
            &sol.actions,
            limit,
            None
        ));

        let mut off = StrictHandoffController::new(ctx.clone(), cfg, None, None);
        assert_eq!(off.advise(&state, &oracle), None);
        assert_eq!((off.stats.probe_calls, off.stats.probe_hits), (1, 0));

        let reactive = HandoffConfig {
            reactive_excellent: true,
            ..cfg
        };
        let mut on = StrictHandoffController::new(ctx.clone(), reactive, None, None);
        assert!(on.advise(&state, &oracle).is_some());
        assert_eq!((on.stats.probe_hits, on.stats.reactive_hits), (1, 1));
        assert!(
            on.reactive
                .keys()
                .any(|s| s.condition == Condition::Excellent as u8)
        );

        let start = StrictHandoffController::new(ctx.clone(), reactive, None, None);
        let mut replanned = 0;
        let leaves = play_all_branches(&start, state, &oracle, &mut replanned);
        assert!(leaves > 1 && replanned > 0, "{leaves} leaves");

        on.reset();
        assert!(on.reactive.is_empty() && on.locked_next.is_empty());
    }

    #[test]
    fn reactive_certificate_is_dropped_on_fallback() {
        let ctx = four_orb_ctx();
        let oracle = ScenarioOracle::new(ctx.clone(), 0.001, 1).unwrap();
        let cfg = HandoffConfig {
            deterministic: true,
            reactive_excellent: true,
            ..HandoffConfig::default()
        };
        let mut controller = StrictHandoffController::new(ctx.clone(), cfg, None, None);
        assert!(controller.advise(&replan_state(&ctx), &oracle).is_some());
        assert!(!controller.reactive.is_empty());
        let unrelated = SimState {
            durability: 5,
            cp: 0,
            quality: 0,
            ..replan_state(&ctx)
        };
        assert_eq!(controller.advise(&unrelated, &oracle), None);
        assert_eq!(controller.stats.fallbacks, 1);
        assert!(controller.reactive.is_empty() && controller.locked_next.is_empty());
    }

    /// Play several seeded games and record every decision and its counters.
    fn deterministic_trace(base: HandoffConfig) -> Vec<String> {
        let ctx = four_orb_ctx();
        let mut oracle = ScenarioOracle::new(ctx.clone(), 0.001, 1).unwrap();
        let adv = MidstateSolver::create(ctx.clone(), true, false, false, None, 1).unwrap();
        oracle.handle_adv = Some(Arc::new(adv));
        let mut trace = Vec::new();
        for seed in 0..12_u64 {
            // Half the games use the adversarial handle, half the certificate.
            let cfg = HandoffConfig {
                adv_force_normal: seed >= 6,
                ..base
            };
            let mut controller = StrictHandoffController::new(ctx.clone(), cfg, None, None);
            let mut state = match seed % 3 {
                0 => replan_state(&ctx),
                1 => late_state(&ctx, 45),
                _ => SimState {
                    condition: Condition::Good as u8,
                    ..late_state(&ctx, 37)
                },
            };
            let mut rng = seed;
            while !state.is_terminal(&ctx) && state.step < ctx.max_steps {
                let action = controller.advise(&state, &oracle);
                trace.push(format!("{seed} {action:?} {:?}", controller.stats));
                let Some(action) = action else { break };
                let children = chance_outcomes(&state, &ctx, action);
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                state = children[(rng >> 33) as usize % children.len()].1;
            }
        }
        trace
    }

    #[test]
    fn deterministic_advice_ignores_wall_clock_and_load() {
        // Without `deterministic`, the infinite budgets would panic.
        let cfg = HandoffConfig {
            deterministic: true,
            probe_timeout_ms: 1,
            probe_verify_max_ms: f64::INFINITY,
            replan_timeout_ms: 1,
            replan_turn_budget_ms: f64::INFINITY,
            reactive_excellent: true,
            ..HandoffConfig::default()
        };
        let idle = deterministic_trace(cfg);

        let stop = Arc::new(AtomicBool::new(false));
        let busy: Vec<_> = (0..std::thread::available_parallelism()
            .map_or(4, std::num::NonZero::get))
            .map(|_| {
                let stop = Arc::clone(&stop);
                std::thread::spawn(move || {
                    while !stop.load(Ordering::Relaxed) {
                        std::hint::spin_loop();
                    }
                })
            })
            .collect();
        let loaded = deterministic_trace(cfg);
        stop.store(true, Ordering::Relaxed);
        for thread in busy {
            thread.join().unwrap();
        }

        for path in ["reactive_hits: 1", "compressed_turns: 1"] {
            assert!(idle.iter().any(|row| row.contains(path)), "no {path}");
        }
        assert_eq!(idle, loaded);
    }
}
