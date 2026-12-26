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
const fn goal(state: &SimState, ctx: &SimContext) -> bool {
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
#[must_use]
pub fn solve_opening_certificate(
    ctx: &SimContext,
    oracle: &ScenarioOracle,
    cfg: &HandoffConfig,
) -> Option<Vec<Action>> {
    oracle.handle_norm.as_ref()?;
    let s0 = SimState::initial(ctx);
    let (can_fin, qub, _) = oracle.query_norm_metrics(&s0);
    if !can_fin || qub < ctx.target_quality {
        return None;
    }

    if let Ok(iso) = MidstateSolver::create(ctx.clone(), false, false, false, None, 0) {
        let opts = SolveOptions {
            min_quality: ctx.target_quality.clamp(0, 65535) as u16,
            allow_non_max_quality_override: Some(false),
            max_nodes: cfg.async_cert_max_nodes,
            timeout_ms: cfg.async_cert_timeout_ms,
            ..SolveOptions::default()
        };
        let sol = iso.solve_from(&s0, &opts, None, 0);
        if sol.reaches_target(ctx.target_quality)
            && !sol.actions.is_empty()
            && robust_dominated(&s0, ctx, &sol.actions, cfg.async_cert_verify_limit, None)
        {
            return Some(sol.actions);
        }
    }

    if supports_fast_adv_cert(ctx)
        && let Ok(iso) = MidstateSolver::create(ctx.clone(), true, false, false, None, 0)
    {
        let opts = SolveOptions {
            min_quality: ctx.target_quality.clamp(0, 65535) as u16,
            allow_non_max_quality_override: Some(false),
            max_nodes: cfg.async_cert_max_nodes,
            timeout_ms: cfg.async_cert_timeout_ms,
            ..SolveOptions::default()
        };
        let sol = iso.solve_from(&s0, &opts, Some(2), 0);
        if sol.reaches_target(ctx.target_quality)
            && !sol.actions.is_empty()
            && robust_dominated(&s0, ctx, &sol.actions, cfg.async_cert_verify_limit, None)
        {
            return Some(sol.actions);
        }
    }
    None
}

fn build_opening_attachment_map(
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
}

/// Per-craft Track 3 strict lock-win MPC controller (zero salvage handoff).
pub struct StrictHandoffController {
    ctx: SimContext,
    pub cfg: HandoffConfig,
    async_probe: Option<Arc<AsyncCertificateProbe>>,
    opening_route: Option<Vec<Action>>,
    opening_states: Option<FxHashMap<SimState, Vec<Action>>>,
    locked_next: FxHashMap<SimState, Vec<Action>>,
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
            last_decision: None,
            timeout_cooldown: 0,
            reject_cooldown: 0,
            last_probe_quality: -1,
            stats: HandoffStats::default(),
        }
    }

    pub fn reset(&mut self) {
        self.locked_next.clear();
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
        let deadline =
            Instant::now() + Duration::from_secs_f64((self.cfg.replan_turn_budget_ms / 1000.0).max(0.0));
        let legal_m = legal_action_mask(state, ctx, true);

        for &act in cands {
            if Instant::now() >= deadline {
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
                timeout_ms: self.cfg.replan_timeout_ms,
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
            let rem_ms = deadline
                .saturating_duration_since(Instant::now())
                .as_secs_f64()
                * 1000.0;
            if robust_dominated(
                state,
                ctx,
                &cand,
                self.cfg.replan_verify_limit,
                Some(rem_ms.max(1.0)),
            ) {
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

        if !self.locked_next.is_empty() {
            self.locked_next.clear();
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
        if state.heart_and_soul_active {
            return None;
        }
        let metrics = oracle.query_metrics(state);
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
            && !self.ctx.recipe.force_normal;

        if has_poor && let Some(h_adv) = oracle.handle_adv.as_ref() {
            let guard = match cond {
                Some(Condition::Poor) => 0,
                Some(Condition::Excellent) => 1,
                _ => 2,
            };
            if h_adv.quality_upper_bound(state, Some(guard), 0) >= tq {
                let opts = SolveOptions {
                    min_quality: tq.clamp(0, 65535) as u16,
                    allow_non_max_quality_override: Some(false),
                    max_nodes: self.cfg.probe_max_nodes,
                    timeout_ms: self.cfg.probe_timeout_ms,
                    ..SolveOptions::default()
                };
                let sol_a = h_adv.solve_from(state, &opts, Some(guard), 0);
                if sol_a.reaches_target(tq)
                    && !sol_a.actions.is_empty()
                    && robust_dominated(
                        state,
                        &self.ctx,
                        &sol_a.actions,
                        self.cfg.probe_verify_limit,
                        Some(self.cfg.probe_verify_max_ms),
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
            timeout_ms: self.cfg.probe_timeout_ms,
            ..SolveOptions::default()
        };
        let sol = handle.solve_from(state, &opts, None, 0);
        if sol.reaches_target(tq)
            && !sol.actions.is_empty()
            && robust_dominated(
                state,
                &self.ctx,
                &sol.actions,
                self.cfg.probe_verify_limit,
                Some(self.cfg.probe_verify_max_ms),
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

        if sol.status == craftzero_core::SolveStatus::Interrupted {
            self.timeout_cooldown = self.cfg.probe_timeout_cooldown;
        } else {
            self.reject_cooldown = self.cfg.probe_reject_cooldown;
        }
        None
    }
}
