//! Table-free bounds, a node-bounded deterministic finisher and a handoff
//! controller. Nothing here builds or reads a Raphael DP table, takes a lock or
//! reads a clock. Every plan returned is verified against all chance branches.

use std::hash::{Hash, Hasher};
use std::sync::{Mutex, PoisonError};

use craftzero_core::{
    Action, Condition, FinishSolver, NUM_ACTIONS, ScenarioOracle, SimContext, SimState,
    action_success_rate, chance_outcomes, is_action_legal, preview_progress_gain,
};
use rustc_hash::{FxHashMap, FxHashSet, FxHasher};

use crate::handoff::{
    HandoffConfig, HandoffStats, build_opening_attachment_map, goal, robust_dominated,
};

/// Actions the leaf certificate expands. All of them succeed with certainty.
/// Opening moves, probabilistic moves and condition rerolls are left out.
const LEAF_ACTIONS: [Action; 27] = [
    Action::BasicSynthesis,
    Action::CarefulSynthesis,
    Action::Groundwork,
    Action::PrudentSynthesis,
    Action::IntensiveSynthesis,
    Action::DelicateSynthesis,
    Action::BasicTouch,
    Action::StandardTouch,
    Action::AdvancedTouch,
    Action::PrudentTouch,
    Action::PreparatoryTouch,
    Action::TrainedFinesse,
    Action::RefinedTouch,
    Action::ByregotsBlessing,
    Action::PreciseTouch,
    Action::MastersMend,
    Action::ImmaculateMend,
    Action::Manipulation,
    Action::WasteNot,
    Action::WasteNot2,
    Action::Veneration,
    Action::Innovation,
    Action::GreatStrides,
    Action::TrainedPerfection,
    Action::QuickInnovation,
    Action::TricksOfTheTrade,
    Action::TrainedEye,
];

/// Actions the handoff finisher expands. `expand` uses the probabilistic ones
/// only where Stellar Steady Hand makes them certain.
const PLAN_ACTIONS: [Action; 33] = concat_actions(
    LEAF_ACTIONS,
    [
        Action::HastyTouch,
        Action::DaringTouch,
        Action::RapidSynthesis,
        Action::StellarSteadyHand,
        Action::HeartAndSoul,
        Action::FinalAppraisal,
    ],
);

/// The handoff actions and the two first-step openers.
const OPENING_ACTIONS: [Action; 35] =
    concat_actions(PLAN_ACTIONS, [Action::MuscleMemory, Action::Reflect]);

const fn concat_actions<const A: usize, const B: usize, const N: usize>(
    a: [Action; A],
    b: [Action; B],
) -> [Action; N] {
    assert!(A + B == N);
    let mut out = [Action::BasicSynthesis; N];
    let mut i = 0;
    while i < N {
        out[i] = if i < A { a[i] } else { b[i - A] };
        i += 1;
    }
    out
}

const VERIFY_LIMIT: usize = 128;
const SMALL_BUDGET: u64 = 4_000;

/// Shape of one beam search.
struct Beam {
    actions: &'static [Action],
    /// Width for budgets up to `SMALL_BUDGET`.
    small_width: usize,
    width: usize,
    max_depth: i32,
}

const LEAF_BEAM: Beam = Beam {
    actions: &LEAF_ACTIONS,
    small_width: 12,
    width: 48,
    max_depth: 14,
};
const PROBE_BEAM: Beam = Beam {
    actions: &PLAN_ACTIONS,
    ..LEAF_BEAM
};
const OPENING_BEAM: Beam = Beam {
    actions: &OPENING_ACTIONS,
    small_width: 128,
    width: 128,
    max_depth: 32,
};
const OPENING_VERIFY_LIMIT: usize = 512;
/// Route steps whose branch states can rejoin the opening certificate.
const OPENING_ATTACH_DEPTH: usize = 3;

/// An oracle for `ctx` that never allocates a Raphael solver table.
pub fn oracle_without_tables(ctx: SimContext, step_penalty: f64) -> Result<ScenarioOracle, String> {
    // `ScenarioOracle::new` builds no table for progress beyond `u16::MAX`.
    let mut dummy_ctx = ctx.clone();
    dummy_ctx.recipe.progress = 70_000;
    let mut dummy = ScenarioOracle::new(dummy_ctx, step_penalty, 1)?;
    if dummy.handle_norm.is_some() || dummy.handle_adv.is_some() {
        return Err("Placeholder oracle built a solver table".into());
    }
    dummy.ctx = ctx;
    dummy.adv_eligible = false;
    // The fork rebuilds the finisher from the real context.
    Ok(dummy.fork_worker())
}

/// Quality bounds and progress feasibility without any precomputed table.
pub struct TableFreeBounds {
    ctx: SimContext,
    fs: FinishSolver,
    /// Memoizing worker behind `metrics`, which takes `&self`. Built on first use.
    shared: Mutex<Option<Box<TableFreeBounds>>>,
}

impl TableFreeBounds {
    #[must_use]
    pub fn new(ctx: SimContext) -> Self {
        Self {
            fs: FinishSolver::new(ctx.clone()),
            ctx,
            shared: Mutex::new(None),
        }
    }

    /// `(can_finish, qub_fast, slb_fast)` at `state`, for reporting through a
    /// shared reference. `oracle` must belong to the same craft. `slb_fast` is
    /// 255 when progress cannot be completed.
    #[must_use]
    pub fn metrics(&self, state: &SimState, oracle: &ScenarioOracle) -> (bool, i32, i32) {
        let can_finish = oracle.finish_can_finish(state);
        // The memos only cache pure results, so a poisoned lock is still usable.
        let mut shared = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
        let worker = shared.get_or_insert_with(|| Box::new(Self::new(self.ctx.clone())));
        (can_finish, worker.qub_fast(state), worker.slb_fast(state))
    }

    /// Can progress still be completed under Normal conditions?
    pub fn can_finish(&mut self, s: &SimState) -> bool {
        self.fs.can_finish(s)
    }

    /// Fewest steps in which the Normal-condition finisher completes progress.
    pub fn progress_lb(&mut self, s: &SimState) -> Option<i32> {
        if s.is_completed(&self.ctx) {
            return Some(0);
        }
        if !self.fs.can_finish(s) {
            return None;
        }
        let mut hi = (self.ctx.max_steps - s.step).min(32);
        if hi < 1 || !self.fs.can_finish_within(s, hi) {
            return Some(1);
        }
        let mut lo = 1;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.fs.can_finish_within(s, mid) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        Some(lo)
    }

    /// Do the finisher's answers bound every deterministic line from `s`?
    ///
    /// Not with a favorable current condition or a usable Heart and Soul, which
    /// open moves it ignores. Not with Final Appraisal or Manipulation either:
    /// then a touch can stand in for a turn the finisher spends only waiting.
    fn finisher_is_exact(&self, s: &SimState) -> bool {
        let stats = &self.ctx.stats;
        let manipulation_possible = s.manipulation > 0
            || (stats.manipulation
                && stats.level >= Action::Manipulation.level_req()
                && s.cp >= 96);
        matches!(
            Condition::from_u8(s.condition),
            Some(Condition::Normal | Condition::Poor | Condition::Centered)
        ) && s.final_appraisal == 0
            && !manipulation_possible
            && !self.heart_and_soul_usable(s)
    }

    fn heart_and_soul_usable(&self, s: &SimState) -> bool {
        s.heart_and_soul_active || is_action_legal(s, &self.ctx, Action::HeartAndSoul, false)
    }

    /// Quality multiplier of the one touch that can use the current condition,
    /// or the Good that a Good Omen guarantees on the next step.
    fn condition_multiplier(&self, s: &SimState) -> f64 {
        let good = if self.ctx.stats.splendorous_buff {
            1.75
        } else {
            1.5
        };
        match Condition::from_u8(s.condition) {
            Some(Condition::Excellent) => 4.0,
            Some(Condition::Good | Condition::GoodOmen) => good,
            _ => 1.0,
        }
    }

    /// Admissible upper bound on the final quality of any line from `s` that
    /// succeeds on every step, with Normal conditions after the current one.
    ///
    /// Every step is assumed to be the strongest touch under Great Strides and
    /// Innovation. CP and durability only cap the number of such touches.
    pub fn qub_fast(&mut self, s: &SimState) -> i32 {
        let ctx = &self.ctx;
        if s.quality >= ctx.target_quality || s.is_terminal(ctx) {
            return s.quality;
        }
        let rem_steps = (ctx.max_steps - s.step).max(0);
        if rem_steps == 0 {
            return s.quality;
        }
        if is_action_legal(s, ctx, Action::TrainedEye, false) {
            return s.quality.max(ctx.recipe.quality);
        }
        let level = ctx.stats.level;
        let delicate = level >= Action::DelicateSynthesis.level_req();
        let exact = self.finisher_is_exact(s);
        // Steps left for full touches. One step must still complete progress;
        // only Delicate Synthesis adds quality while doing so.
        let touch_steps = if delicate {
            if exact && !self.fs.can_finish(s) {
                return s.quality;
            }
            rem_steps - 1
        } else {
            let progress_steps = if exact {
                match self.progress_lb(s) {
                    Some(n) if n <= rem_steps => n.max(1),
                    _ => return s.quality,
                }
            } else {
                1
            };
            rem_steps - progress_steps
        };

        let condition = Condition::from_u8(s.condition);
        let pliant = condition == Some(Condition::Pliant);
        let mut count = touch_steps.max(0);
        // Hasty and Daring Touch are certain and free under Stellar Steady Hand.
        if s.stellar_steady_hand == 0 && s.stellar_steady_hand_charges == 0 {
            let mut cp = s.cp.max(0);
            if matches!(
                condition,
                Some(Condition::Good | Condition::Excellent | Condition::GoodOmen)
            ) {
                cp += 20;
            }
            if self.heart_and_soul_usable(s) {
                cp += 20;
            }
            if pliant {
                cp += 23;
            }
            if s.step == 0 {
                cp += 12;
            }
            // No quality action costs less than 18 CP.
            count = count.min(cp / 18);
        }
        count = count.min(self.durability_cap(s, rem_steps, pliant));
        let total = count + i32::from(delicate);
        if total == 0 {
            return s.quality;
        }

        let strongest = self.strongest_potency();
        let iq0 = i32::from(s.inner_quiet);
        // Inner Quiet grows by at most two per touch.
        let iq_at = |i: i32| (iq0 + 2 * i).min(10);
        let gain = |potency: i32, iq: i32| self.touch_gain_ub(potency, iq);
        let mut sum = 0_i64;
        let mut best = 0_i64;
        for i in 0..count {
            let g = gain(strongest, iq_at(i));
            sum += g;
            best = best.max(g);
        }
        if delicate {
            let g = gain(100, iq_at(count));
            sum += g;
            best = best.max(g);
        }
        // One Byregot's Blessing. A second one never pays back the Inner Quiet
        // that the first one spent.
        if level >= Action::ByregotsBlessing.level_req() {
            let iq = iq_at(total - 1);
            let byregot = gain((100 + 20 * iq).min(300), iq);
            sum += (byregot - gain(strongest, iq)).max(0);
            best = best.max(byregot);
        }
        if s.step == 0 && level >= Action::Reflect.level_req() {
            let reflect = gain(300, iq0);
            sum += (reflect - gain(strongest, iq0)).max(0);
            best = best.max(reflect);
        }
        let bonus = ((self.condition_multiplier(s) - 1.0) * best as f64).ceil() as i64;
        i64::from(s.quality)
            .saturating_add(sum)
            .saturating_add(bonus)
            .min(i64::from(i32::MAX)) as i32
    }

    /// Potency of the strongest repeatable touch.
    fn strongest_potency(&self) -> i32 {
        match self.ctx.stats.level {
            71.. => 200,
            53.. => 150,
            18.. => 125,
            _ => 100,
        }
    }

    /// Upper bound on one touch under Great Strides and Innovation, before the
    /// condition multiplier.
    fn touch_gain_ub(&self, potency: i32, iq: i32) -> i64 {
        let raw = f64::from(self.ctx.base_quality)
            * f64::from(potency)
            * 2.5
            * (1.0 + 0.1 * f64::from(iq))
            / 100.0;
        raw.ceil() as i64 + 1
    }

    /// Admissible lower bound on the game steps of any line from `s` that
    /// succeeds on every step and ends complete at target quality. `None` means
    /// there is no such line.
    ///
    /// Progress steps and pure touch steps are counted separately. Delicate
    /// Synthesis may serve as both, so every progress step is allowed to add a
    /// Delicate Synthesis worth of quality.
    pub fn handoff_slb(&mut self, s: &SimState) -> Option<i32> {
        let rem_steps = self.ctx.max_steps - s.step;
        let dq = i64::from(self.ctx.target_quality) - i64::from(s.quality);
        if dq > 0 && is_action_legal(s, &self.ctx, Action::TrainedEye, false) {
            return Some(1);
        }
        let progress_steps = if s.is_completed(&self.ctx) {
            0
        } else if self.finisher_is_exact(s) {
            self.progress_lb(s)?
        } else {
            self.progress_potency_lb(s)
        };
        if progress_steps > rem_steps {
            return None;
        }
        if dq <= 0 {
            return Some(progress_steps);
        }
        let delicates = if self.ctx.stats.level >= Action::DelicateSynthesis.level_req() {
            progress_steps
        } else {
            0
        };
        let touches = self.touch_lb(s, dq, delicates, rem_steps - progress_steps)?;
        Some(progress_steps + touches)
    }

    /// Progress steps if every step were the strongest synthesis under all buffs.
    /// It holds even where the finisher's step count does not (see
    /// `finisher_is_exact`). `s` must be incomplete.
    fn progress_potency_lb(&self, s: &SimState) -> i32 {
        let potency = if s.stellar_steady_hand > 0 || s.stellar_steady_hand_charges > 0 {
            500.0
        } else {
            400.0
        };
        let base = f64::from(self.ctx.base_progress.max(1)) * potency / 100.0;
        // Muscle Memory and Malleable boost one step only.
        let muscle = if s.muscle_memory > 0 || s.step == 0 {
            1.0
        } else {
            0.0
        };
        let malleable = if s.condition == Condition::Malleable as u8 {
            1.5
        } else {
            1.0
        };
        let first = (base * (1.5 + muscle) * malleable).ceil();
        let rest = (base * 1.5).ceil();
        let remaining = f64::from(self.ctx.recipe.progress - s.progress);
        1 + ((remaining - first).max(0.0) / rest).ceil() as i32
    }

    /// Fewest pure touches, at most `max_touches`, that could add `dq` quality on
    /// top of `delicates` Delicate Syntheses. Gains are bounded as in `qub_fast`.
    fn touch_lb(&self, s: &SimState, dq: i64, delicates: i32, max_touches: i32) -> Option<i32> {
        let level = self.ctx.stats.level;
        let strongest = self.strongest_potency();
        let iq0 = i32::from(s.inner_quiet);
        let iq_at = |i: i32| (iq0 + 2 * i).min(10);
        let multiplier = self.condition_multiplier(s) - 1.0;
        // The weak Delicate Syntheses go first, where Inner Quiet is lowest.
        let mut sum = 0_i64;
        let mut best = 0_i64;
        for i in 0..delicates {
            let g = self.touch_gain_ub(100, iq_at(i));
            sum += g;
            best = best.max(g);
        }
        for touches in 0..=max_touches {
            let mut extra = 0;
            let mut top = best;
            if touches > 0 {
                let iq = iq_at(delicates + touches - 1);
                let g = self.touch_gain_ub(strongest, iq);
                sum += g;
                best = best.max(g);
                top = best;
                if level >= Action::ByregotsBlessing.level_req() {
                    let byregot = self.touch_gain_ub((100 + 20 * iq).min(300), iq);
                    extra += (byregot - g).max(0);
                    top = top.max(byregot);
                }
                if s.step == 0 && level >= Action::Reflect.level_req() {
                    let reflect = self.touch_gain_ub(300, iq0);
                    extra += (reflect - self.touch_gain_ub(strongest, iq0)).max(0);
                    top = top.max(reflect);
                }
            }
            let bonus = (multiplier * top as f64).ceil() as i64;
            if sum + extra + bonus >= dq {
                return Some(touches);
            }
        }
        None
    }

    /// Generous count of touches that durability allows.
    fn durability_cap(&self, s: &SimState, rem_steps: i32, pliant: bool) -> i32 {
        let ctx = &self.ctx;
        let level = ctx.stats.level;
        let max_dur = ctx.recipe.durability;
        let cp = s.cp.max(0);
        let mut supply = s.durability.max(0);
        if s.manipulation > 0 || (ctx.stats.manipulation && level >= 65 && cp >= 48) {
            supply += 5 * rem_steps;
        }
        let mend_rate = (30.0_f64 / 88.0).max(f64::from(max_dur) / 112.0);
        supply += (f64::from(cp) * mend_rate).ceil() as i32;
        if pliant {
            supply += max_dur.max(30);
        }
        // Five durability is the cheapest paid touch. Two more cover a halved
        // first step and a last touch that overdraws.
        let mut cap = supply / 5 + 2;
        if s.trained_perfection_active || (!s.trained_perfection_used && level >= 100) {
            cap += 1;
        }
        if level >= Action::TrainedFinesse.level_req() {
            cap += (cp + 16) / 32;
        }
        cap
    }

    /// Cheap estimate of the steps still needed: the finisher's progress steps or
    /// a generous count of quality turns, whichever is larger. It only gates work.
    pub fn slb_fast(&mut self, s: &SimState) -> i32 {
        let p_lb = self.progress_lb(s).unwrap_or(255);
        let dq = (self.ctx.target_quality - s.quality).max(0);
        if dq == 0 {
            return p_lb;
        }
        if is_action_legal(s, &self.ctx, Action::TrainedEye, false) {
            return p_lb.max(1);
        }
        let condition = self.condition_multiplier(s).max(1.5);
        let q_step_max = (f64::from(self.ctx.base_quality) * 3.0 * 2.0 * 2.5 * condition).max(1.0);
        p_lb.max((f64::from(dq) / q_step_max).ceil() as i32)
    }
}

struct BeamNode {
    seq: Vec<Action>,
    /// Worst-case non-goal states after `seq`, merged by dominance.
    frontier: Vec<SimState>,
    value: i64,
    steps: i32,
    resource: i32,
    root_prior: f32,
}

/// Heuristic closeness of one state to a finished, full-quality craft.
fn state_value(s: &SimState, ctx: &SimContext) -> i64 {
    let tq = i64::from(ctx.target_quality.max(1));
    let total = i64::from(ctx.recipe.progress.max(1));
    let quality = i64::from(s.quality).min(tq) * 1000 / tq;
    let progress = i64::from(s.progress).min(total) * 500 / total;
    let mut value = quality + progress;
    // Credit setup moves so that they survive until they pay off.
    if i64::from(s.quality) < tq {
        value += 15 * i64::from(s.inner_quiet)
            + 12 * i64::from(s.innovation.min(4))
            + if s.great_strides > 0 { 40 } else { 0 };
    }
    value + i64::from(s.cp) / 4 + i64::from(s.durability)
}

/// Order-independent fingerprint used to drop equivalent beam nodes.
fn signature(frontier: &[SimState]) -> (usize, u64) {
    let sum = frontier.iter().fold(0_u64, |acc, state| {
        let mut h = FxHasher::default();
        state.hash(&mut h);
        acc.wrapping_add(h.finish())
    });
    (frontier.len(), sum)
}

enum Expansion {
    Pruned,
    Open(Vec<SimState>),
    Won,
    OutOfNodes,
}

/// Drop setup moves that would change nothing. Without this their children tie
/// with their parents and crowd real moves out of the beam.
fn can_matter(x: &SimState, ctx: &SimContext, action: Action) -> bool {
    match action {
        Action::HeartAndSoul | Action::StellarSteadyHand => is_action_legal(x, ctx, action, true),
        // It takes no step, so it can wait for the synthesis that would finish.
        Action::FinalAppraisal => {
            x.final_appraisal == 0
                && [
                    Action::BasicSynthesis,
                    Action::CarefulSynthesis,
                    Action::Groundwork,
                    Action::PrudentSynthesis,
                    Action::IntensiveSynthesis,
                    Action::DelicateSynthesis,
                    Action::RapidSynthesis,
                ]
                .into_iter()
                .any(|a| {
                    a.level_req() <= ctx.stats.level
                        && x.progress + preview_progress_gain(x, ctx, a) >= ctx.recipe.progress
                })
        }
        _ => true,
    }
}

/// Apply `action` to every state of the frontier and merge the non-goal results
/// with the dominance rule of `robust_dominated`.
fn expand(
    frontier: &[SimState],
    action: Action,
    ctx: &SimContext,
    bounds: &mut TableFreeBounds,
    nodes_used: &mut u64,
    max_nodes: u64,
) -> Expansion {
    if !frontier.iter().all(|x| {
        x.step < ctx.max_steps
            && is_action_legal(x, ctx, action, false)
            && action_success_rate(x, action) == 100
    }) || !frontier.iter().any(|x| can_matter(x, ctx, action))
    {
        return Expansion::Pruned;
    }
    let mut merged: FxHashMap<(SimState, i32), SimState> = FxHashMap::default();
    for x in frontier {
        for (_, y) in chance_outcomes(x, ctx, action) {
            if *nodes_used >= max_nodes {
                return Expansion::OutOfNodes;
            }
            *nodes_used += 1;
            if goal(&y, ctx) {
                continue;
            }
            if y.is_terminal(ctx)
                || !bounds.can_finish(&y)
                || bounds.qub_fast(&y) < ctx.target_quality
            {
                return Expansion::Pruned;
            }
            // Groundwork may come later, so low durability stays exact.
            let dur_key = if y.durability < 20 { y.durability } else { -1 };
            let mut key_state = y;
            key_state.quality = 0;
            key_state.cp = 0;
            key_state.durability = 0;
            merged
                .entry((key_state, dur_key))
                .and_modify(|prev| {
                    prev.quality = prev.quality.min(y.quality);
                    prev.cp = prev.cp.min(y.cp);
                    prev.durability = prev.durability.min(y.durability);
                })
                .or_insert(y);
            if merged.len() > VERIFY_LIMIT {
                return Expansion::Pruned;
            }
        }
    }
    if merged.is_empty() {
        Expansion::Won
    } else {
        Expansion::Open(merged.into_values().collect())
    }
}

/// Result of one bounded search.
struct Search {
    plan: Option<Vec<Action>>,
    out_of_nodes: bool,
}

fn search(
    state: &SimState,
    ctx: &SimContext,
    bounds: &mut TableFreeBounds,
    prior: Option<&[f32; NUM_ACTIONS]>,
    max_nodes: u64,
    shape: &Beam,
) -> Search {
    let none = |out_of_nodes| Search {
        plan: None,
        out_of_nodes,
    };
    if state.is_terminal(ctx)
        || state.step >= ctx.max_steps
        || bounds.qub_fast(state) < ctx.target_quality
    {
        return none(false);
    }
    let width = if max_nodes <= SMALL_BUDGET {
        shape.small_width
    } else {
        shape.width
    };
    // A move that takes no step may add one action to the line.
    let zero_step = shape
        .actions
        .iter()
        .filter(|&&a| a.is_zero_step() && is_action_legal(state, ctx, a, false))
        .count() as i32;
    let max_depth = (ctx.max_steps - state.step + zero_step).min(shape.max_depth);
    let mut root_actions = shape.actions.to_vec();
    if let Some(p) = prior {
        root_actions.sort_by(|&a, &b| p[b as usize].total_cmp(&p[a as usize]));
    }

    let mut nodes_used = 0_u64;
    let mut beam = vec![BeamNode {
        seq: Vec::new(),
        frontier: vec![*state],
        value: 0,
        steps: 0,
        resource: 0,
        root_prior: 0.0,
    }];
    for depth in 0..max_depth {
        let actions: &[Action] = if depth == 0 {
            &root_actions
        } else {
            shape.actions
        };
        let mut next = Vec::new();
        for node in &beam {
            for &action in actions {
                let expansion = expand(
                    &node.frontier,
                    action,
                    ctx,
                    bounds,
                    &mut nodes_used,
                    max_nodes,
                );
                let frontier = match expansion {
                    Expansion::Pruned => continue,
                    Expansion::OutOfNodes => return none(true),
                    Expansion::Won => {
                        let mut seq = node.seq.clone();
                        seq.push(action);
                        if robust_dominated(state, ctx, &seq, VERIFY_LIMIT, None) {
                            return Search {
                                plan: Some(seq),
                                out_of_nodes: false,
                            };
                        }
                        continue;
                    }
                    Expansion::Open(frontier) => frontier,
                };
                let mut seq = node.seq.clone();
                seq.push(action);
                let value = frontier
                    .iter()
                    .map(|x| state_value(x, ctx))
                    .min()
                    .unwrap_or(0);
                let min_cp = frontier.iter().map(|x| x.cp).min().unwrap_or(0);
                let min_dur = frontier.iter().map(|x| x.durability).min().unwrap_or(0);
                let root_prior = if depth == 0 {
                    prior.map_or(0.0, |p| p[action as usize])
                } else {
                    node.root_prior
                };
                next.push(BeamNode {
                    steps: node.steps + i32::from(!action.is_zero_step()),
                    seq,
                    frontier,
                    value,
                    resource: min_cp + 4 * min_dur,
                    root_prior,
                });
            }
        }
        next.sort_by(|a, b| {
            b.value
                .cmp(&a.value)
                .then(a.steps.cmp(&b.steps))
                .then(b.resource.cmp(&a.resource))
                .then(b.root_prior.total_cmp(&a.root_prior))
        });
        let mut seen = FxHashSet::default();
        next.retain(|n| seen.len() < width && seen.insert(signature(&n.frontier)));
        if next.is_empty() {
            break;
        }
        beam = next;
    }
    none(false)
}

/// Beam search for a fixed suffix that reaches the goal on every chance branch
/// from `state`. It stops after `max_nodes` simulated outcomes. `prior`, when
/// given, orders the root actions and breaks ties between them.
#[must_use]
pub fn plan_robust(
    state: &SimState,
    ctx: &SimContext,
    bounds: &mut TableFreeBounds,
    prior: Option<&[f32; NUM_ACTIONS]>,
    max_nodes: u64,
) -> Option<Vec<Action>> {
    search(state, ctx, bounds, prior, max_nodes, &PROBE_BEAM).plan
}

/// `plan_robust` over the narrower action set of the MCTS leaf certificate.
pub(crate) fn plan_leaf(
    state: &SimState,
    ctx: &SimContext,
    bounds: &mut TableFreeBounds,
    max_nodes: u64,
) -> Option<Vec<Action>> {
    search(state, ctx, bounds, None, max_nodes, &LEAF_BEAM).plan
}

/// Table-free counterpart of `solve_opening_certificate`: a node-bounded beam
/// from the initial state, openers included. A returned route reaches the goal
/// on every chance branch. `oracle` only rejects crafts that cannot finish.
#[must_use]
pub fn solve_table_free_opening_certificate(
    ctx: &SimContext,
    oracle: &ScenarioOracle,
    max_nodes: u64,
) -> Option<Vec<Action>> {
    let s0 = SimState::initial(ctx);
    if !oracle.finish_can_finish(&s0) {
        return None;
    }
    let mut bounds = TableFreeBounds::new(ctx.clone());
    let route = search(&s0, ctx, &mut bounds, None, max_nodes, &OPENING_BEAM).plan?;
    robust_dominated(&s0, ctx, &route, OPENING_VERIFY_LIMIT, None).then_some(route)
}

/// Re-planning certificate for `force_normal` recipes, where an Excellent roll
/// (followed by Poor) may break a suffix that every other branch satisfies.
struct Replanner<'a> {
    ctx: &'a SimContext,
    /// The same craft without Excellent rolls from Normal.
    calm: &'a SimContext,
    bounds: &'a mut TableFreeBounds,
    cfg: &'a HandoffConfig,
    nodes: u64,
    out: FxHashMap<SimState, Vec<Action>>,
    states_visited: usize,
    solves_used: u32,
}

impl Replanner<'_> {
    /// `true` only if every chance branch from `x` reaches the goal by following
    /// `out`, or the fixed suffix stored for an ancestor in `out`.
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
        if robust_dominated(&x, ctx, seq, VERIFY_LIMIT, None) {
            self.out.insert(x, seq.to_vec());
            return true;
        }

        let mut candidates = Vec::with_capacity(2);
        if matches!(
            Condition::from_u8(x.condition),
            Some(Condition::Excellent | Condition::Poor)
        ) && self.solves_used < self.cfg.reactive_max_solves
        {
            self.solves_used += 1;
            candidates.extend(plan_robust(&x, self.calm, self.bounds, None, self.nodes));
        }
        candidates.push(seq.to_vec());

        for cand in candidates {
            let Some((&act, rest)) = cand.split_first() else {
                continue;
            };
            if !is_action_legal(&x, ctx, act, false) || action_success_rate(&x, act) != 100 {
                continue;
            }
            let all_branches = chance_outcomes(&x, ctx, act)
                .into_iter()
                .all(|(_, y)| goal(&y, ctx) || (!y.is_terminal(ctx) && self.certify(y, rest)));
            if all_branches {
                self.out.entry(x).or_insert(cand);
                return true;
            }
        }
        false
    }
}

/// Table-free counterpart of `StrictHandoffController`: it commits only plans
/// verified on every chance branch and follows them until the craft ends.
pub struct TableFreeHandoffController {
    ctx: SimContext,
    pub cfg: HandoffConfig,
    /// Simulated-outcome budget of one probe.
    pub max_nodes: u64,
    bounds: TableFreeBounds,
    opening_route: Option<Vec<Action>>,
    /// Suffixes of the opening route, by the branch states near its start.
    opening_states: FxHashMap<SimState, Vec<Action>>,
    locked_next: FxHashMap<SimState, Vec<Action>>,
    /// Re-planning certificate: a verified plan for each branch state.
    reactive: FxHashMap<SimState, Vec<Action>>,
    last_decision: Option<(SimState, Vec<Action>)>,
    exhausted_cooldown: u32,
    reject_cooldown: u32,
    last_probe_quality: i32,
    pub stats: HandoffStats,
}

impl TableFreeHandoffController {
    /// `opening_route` must come from `solve_table_free_opening_certificate` (or
    /// an equally strict verifier) for the same `ctx`.
    #[must_use]
    pub fn new(
        ctx: SimContext,
        cfg: HandoffConfig,
        max_nodes: u64,
        opening_route: Option<Vec<Action>>,
    ) -> Self {
        let opening_states = opening_route
            .as_deref()
            .map(|r| build_opening_attachment_map(&ctx, r, OPENING_ATTACH_DEPTH))
            .unwrap_or_default();
        Self {
            bounds: TableFreeBounds::new(ctx.clone()),
            ctx,
            cfg,
            max_nodes,
            opening_route,
            opening_states,
            locked_next: FxHashMap::default(),
            reactive: FxHashMap::default(),
            last_decision: None,
            exhausted_cooldown: 0,
            reject_cooldown: 0,
            last_probe_quality: -1,
            stats: HandoffStats::default(),
        }
    }

    #[must_use]
    pub fn has_opening_route(&self) -> bool {
        self.opening_route.is_some()
    }

    /// Adopt an opening route that arrived after construction. The route must
    /// meet the requirement of `new`. The first attached route is kept.
    pub fn attach_opening_route(&mut self, route: Vec<Action>) {
        if self.opening_route.is_none() {
            self.opening_states =
                build_opening_attachment_map(&self.ctx, &route, OPENING_ATTACH_DEPTH);
            self.opening_route = Some(route);
        }
    }

    /// The part of the opening route that applies at `state`.
    fn opening_suffix(&self, state: &SimState) -> Option<Vec<Action>> {
        let route = self.opening_route.as_ref()?;
        if let Some(seq) = self.opening_states.get(state) {
            return Some(seq.clone());
        }
        let mut with_miracle = SimState::initial(&self.ctx);
        with_miracle.material_miracle_available = true;
        (*state == with_miracle
            && robust_dominated(state, &self.ctx, route, self.cfg.probe_verify_limit, None))
        .then(|| route.clone())
    }

    pub fn reset(&mut self) {
        self.locked_next.clear();
        self.reactive.clear();
        self.last_decision = None;
        self.exhausted_cooldown = 0;
        self.reject_cooldown = 0;
        self.last_probe_quality = -1;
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

    /// The oracle keeps the signature of `StrictHandoffController::advise`; its
    /// solver handles are never used.
    pub fn advise(&mut self, state: &SimState, _oracle: &ScenarioOracle) -> Option<Action> {
        if state.is_terminal(&self.ctx) || state.quality >= self.ctx.target_quality {
            return None;
        }
        if let Some((last_state, last_seq)) = &self.last_decision
            && last_state == state
        {
            self.stats.zero_search_turns += 1;
            return Some(last_seq[0]);
        }
        let stored = self
            .reactive
            .get(state)
            .or_else(|| self.locked_next.get(state))
            .cloned();
        if let Some(seq) = stored {
            self.stats.zero_search_turns += 1;
            return Some(self.commit_plan(*state, seq));
        }
        if !self.locked_next.is_empty() || !self.reactive.is_empty() {
            self.locked_next.clear();
            self.reactive.clear();
            self.last_decision = None;
            self.stats.fallbacks += 1;
        }
        if let Some(seq) = self.opening_suffix(state) {
            self.stats.zero_search_turns += 1;
            return Some(self.commit_plan(*state, seq));
        }
        self.probe(state)
    }

    fn probe(&mut self, state: &SimState) -> Option<Action> {
        let tq = self.ctx.target_quality;
        if state.step >= self.ctx.max_steps || self.bounds.qub_fast(state) < tq {
            return None;
        }
        // A lower bound, so no state with a short enough line is turned away.
        // The cooldowns below limit how often probes run.
        let turns = self.bounds.handoff_slb(state)?;
        let max_turns = if self.ctx.recipe.stellar_steady_hand_charges >= 2 {
            self.cfg.probe_max_slb_heavy
        } else {
            self.cfg.probe_max_slb
        };
        if turns > max_turns {
            return None;
        }
        if self.exhausted_cooldown > 0 {
            if turns > 5 {
                self.exhausted_cooldown -= 1;
                return None;
            }
        } else if self.reject_cooldown > 0
            && turns > 6
            && state.quality < self.last_probe_quality + 2 * self.ctx.base_quality
        {
            self.reject_cooldown -= 1;
            return None;
        }

        self.stats.probe_calls += 1;
        self.last_probe_quality = state.quality;
        let found = search(
            state,
            &self.ctx,
            &mut self.bounds,
            None,
            self.max_nodes,
            &PROBE_BEAM,
        );
        if let Some(seq) = found.plan {
            self.stats.probe_hits += 1;
            self.exhausted_cooldown = 0;
            self.reject_cooldown = 0;
            return Some(self.commit_plan(*state, seq));
        }
        if let Some(map) = self.replan_certificate(state) {
            let root = map.get(state).cloned().expect("certified root plan");
            self.reactive = map;
            self.stats.probe_hits += 1;
            self.stats.reactive_hits += 1;
            self.exhausted_cooldown = 0;
            self.reject_cooldown = 0;
            return Some(self.commit_plan(*state, root));
        }
        if found.out_of_nodes {
            self.exhausted_cooldown = self.cfg.probe_timeout_cooldown;
        } else {
            self.reject_cooldown = self.cfg.probe_reject_cooldown;
        }
        None
    }

    fn replan_certificate(&mut self, state: &SimState) -> Option<FxHashMap<SimState, Vec<Action>>> {
        let has_excellent = |ctx: &SimContext| {
            ctx.active_conditions
                .iter()
                .any(|&(c, _)| c == Condition::Excellent)
        };
        if !self.cfg.reactive_excellent
            || !self.ctx.recipe.force_normal
            || !has_excellent(&self.ctx)
        {
            return None;
        }
        let mut calm = self.ctx.clone();
        calm.active_conditions
            .retain(|&(c, _)| c != Condition::Excellent);
        let seq = plan_robust(state, &calm, &mut self.bounds, None, self.max_nodes)?;
        let mut replanner = Replanner {
            ctx: &self.ctx,
            calm: &calm,
            bounds: &mut self.bounds,
            cfg: &self.cfg,
            nodes: (self.max_nodes / 8).max(1_000),
            out: FxHashMap::default(),
            states_visited: 0,
            solves_used: 0,
        };
        replanner.certify(*state, &seq).then_some(replanner.out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use craftzero_core::{
        CrafterStats, MidstateSolver, NUM_CONDITIONS, SolveOptions, apply_action_outcome,
        next_condition_dist,
    };
    use craftzero_data::RaphaelCatalog;

    fn context(rid: u32, stats: CrafterStats, ssh_charges: u8) -> SimContext {
        let mut recipe = RaphaelCatalog::global_embedded()
            .to_recipe_spec(rid, stats.level)
            .unwrap();
        recipe.stellar_steady_hand_charges = ssh_charges;
        SimContext::create(recipe, stats, 0, None, 60)
    }

    /// A regular 4-orb craft: Normal, Good and Excellent, with Poor only after
    /// Excellent.
    fn four_orb_ctx() -> SimContext {
        let mut ctx = context(35584, CrafterStats::default(), 0);
        let mut recipe = ctx.recipe.clone();
        recipe.force_normal = true;
        recipe.conditions_flag = 15;
        let mut probs = [0.0; NUM_CONDITIONS];
        probs[..3].copy_from_slice(&[0.71, 0.25, 0.04]);
        recipe.condition_probs = probs;
        ctx = SimContext::create(recipe, ctx.stats, 0, None, 60);
        ctx
    }

    /// An oracle with no Raphael solver at all.
    fn table_free_oracle(ctx: &SimContext) -> ScenarioOracle {
        let mut oracle = ScenarioOracle::new(ctx.clone(), 0.001, 1).unwrap();
        oracle.handle_norm = None;
        oracle.handle_adv = None;
        oracle
    }

    fn next_random(seed: &mut u64) -> usize {
        *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (*seed >> 33) as usize
    }

    /// The deterministic-planner successor: forced transitions are kept, any
    /// rolled condition becomes Normal.
    fn planner_step(state: &SimState, ctx: &SimContext, action: Action) -> SimState {
        let after = apply_action_outcome(state, ctx, action, true);
        let dist = next_condition_dist(state.condition, &after, ctx, action, None);
        let condition = if dist.len() == 1 {
            dist[0].0
        } else {
            Condition::Normal
        };
        after.with_condition(condition as u8)
    }

    /// Every state of a completed line must bound the quality it ended with.
    fn assert_line_is_covered(
        bounds: &mut TableFreeBounds,
        ctx: &SimContext,
        line: &[SimState],
    ) -> bool {
        let last = line.last().unwrap();
        if !last.is_completed(ctx) {
            return false;
        }
        let reached = last.quality.min(ctx.target_quality);
        for state in line {
            let qub = bounds.qub_fast(state);
            assert!(qub >= reached, "qub {qub} < {reached} at {state:?}");
            // The step bound holds for lines that end at target quality.
            if last.quality >= ctx.target_quality && !state.is_terminal(ctx) {
                let left = last.step - state.step;
                let slb = bounds.handoff_slb(state);
                assert!(
                    slb.is_some_and(|n| n <= left),
                    "slb {slb:?} > {left} at {state:?}"
                );
            }
        }
        true
    }

    fn mid_craft_states(ctx: &SimContext, seed: &mut u64, count: usize) -> Vec<SimState> {
        let conditions = [
            Condition::Normal,
            Condition::Good,
            Condition::Excellent,
            Condition::Sturdy,
            Condition::Pliant,
            Condition::Malleable,
            Condition::Primed,
            Condition::GoodOmen,
        ];
        let mut states = vec![SimState::initial(ctx)];
        for i in 0..count {
            let max_steps_left = [1, 2, 3, 4, 6, 10, 20, 50][i % 8];
            let step = (ctx.max_steps - max_steps_left).max(1);
            let gain = ctx.base_progress * (next_random(seed) % 5) as i32 + 1;
            states.push(SimState {
                step,
                progress: (ctx.recipe.progress - gain).max(0),
                quality: ctx.target_quality * (next_random(seed) % 10) as i32 / 10,
                durability: 5 + 5 * (next_random(seed) % (ctx.recipe.durability as usize / 5)) as i32,
                cp: (next_random(seed) % (ctx.stats.cp as usize + 1)) as i32,
                inner_quiet: (next_random(seed) % 11) as u8,
                condition: conditions[next_random(seed) % conditions.len()] as u8,
                ..SimState::initial(ctx)
            });
        }
        states
    }

    #[test]
    fn qub_fast_covers_solver_plans_and_random_lines() {
        let specialist = CrafterStats {
            specialist: true,
            ..Default::default()
        };
        let level_70 = CrafterStats {
            level: 70,
            craftsmanship: 1500,
            control: 1400,
            cp: 400,
            manipulation: false,
            ..Default::default()
        };
        let contexts = [
            four_orb_ctx(),
            context(36208, CrafterStats::default(), 0),
            context(37002, specialist, 2),
            context(37391, CrafterStats::default(), 0),
            context(35584, level_70, 0),
        ];
        for ctx in contexts {
            let mut seed = 1000;
            let mut bounds = TableFreeBounds::new(ctx.clone());
            let solver = MidstateSolver::create(ctx.clone(), false, false, true, None, 0).unwrap();
            let mut finisher = FinishSolver::new(ctx.clone());
            let (mut solved, mut walked) = (0, 0);
            for (state_idx, state) in mid_craft_states(&ctx, &mut seed, 40).into_iter().enumerate() {
                // Best-quality solver plan, replayed from the real condition.
                let opts = SolveOptions {
                    max_nodes: 50_000,
                    ..SolveOptions::default()
                };
                if state_idx < 15 {
                    let sol = solver.solve_from(&state.with_condition(0), &opts, None, 0);
                    let mut line = vec![state];
                    for &action in &sol.actions {
                        let cur = *line.last().unwrap();
                        if cur.step >= ctx.max_steps || !is_action_legal(&cur, &ctx, action, false) {
                            break;
                        }
                        line.push(planner_step(&cur, &ctx, action));
                    }
                    solved += usize::from(assert_line_is_covered(&mut bounds, &ctx, &line));
                }

                // Random certain moves, then the progress finisher.
                for _ in 0..10 {
                    let mut line = vec![state];
                    let turns = 1 + next_random(&mut seed) % 30;
                    for _ in 0..turns {
                        let cur = *line.last().unwrap();
                        let moves: Vec<SimState> = craftzero_core::ALL_ACTIONS
                            .into_iter()
                            .filter(|&a| {
                                a != Action::MaterialMiracle
                                    && a != Action::CarefulObservation
                                    && cur.step < ctx.max_steps
                                    && is_action_legal(&cur, &ctx, a, true)
                                    && action_success_rate(&cur, a) == 100
                            })
                            .map(|a| planner_step(&cur, &ctx, a))
                            .filter(|y| !y.is_terminal(&ctx) && finisher.can_finish(y))
                            .collect();
                        if moves.is_empty() {
                            break;
                        }
                        // Prefer moves that add quality.
                        let richer: Vec<SimState> = moves
                            .iter()
                            .copied()
                            .filter(|y| y.quality > cur.quality)
                            .collect();
                        let pool = if richer.is_empty() || next_random(&mut seed) % 4 == 0 {
                            &moves
                        } else {
                            &richer
                        };
                        line.push(pool[next_random(&mut seed) % pool.len()]);
                    }
                    let cur = *line.last().unwrap();
                    let Some(suffix) = finisher.find_finish_sequence(&cur) else {
                        continue;
                    };
                    for action in suffix {
                        let cur = *line.last().unwrap();
                        if cur.is_terminal(&ctx) || !is_action_legal(&cur, &ctx, action, false) {
                            break;
                        }
                        line.push(planner_step(&cur, &ctx, action));
                    }
                    walked += usize::from(assert_line_is_covered(&mut bounds, &ctx, &line));
                }
            }
            assert!(solved > 0 && walked > 0);
        }
    }

    #[test]
    fn qub_fast_and_step_bounds_on_edge_states() {
        let ctx = four_orb_ctx();
        let mut bounds = TableFreeBounds::new(ctx.clone());
        let start = SimState::initial(&ctx);
        let full = SimState {
            quality: ctx.target_quality + 5,
            ..start
        };
        assert_eq!(bounds.qub_fast(&full), full.quality);
        assert_eq!(bounds.slb_fast(&full), bounds.progress_lb(&full).unwrap());
        let out_of_steps = SimState {
            step: ctx.max_steps,
            quality: 17,
            ..start
        };
        assert_eq!(bounds.qub_fast(&out_of_steps), 17);
        let hopeless = SimState {
            step: 10,
            quality: 17,
            durability: 5,
            cp: 0,
            trained_perfection_used: true,
            ..start
        };
        assert_eq!(bounds.progress_lb(&hopeless), None);
        assert_eq!(bounds.qub_fast(&hopeless), 17);
        let done = SimState {
            progress: ctx.recipe.progress,
            ..hopeless
        };
        assert_eq!(bounds.progress_lb(&done), Some(0));
        assert_eq!(bounds.qub_fast(&done), 17);

        let mut finisher = FinishSolver::new(ctx.clone());
        let mut seed = 3;
        for state in mid_craft_states(&ctx, &mut seed, 64) {
            if let Some(k) = bounds.progress_lb(&state) {
                assert!(finisher.can_finish_within(&state, k), "{k} at {state:?}");
                assert!(!finisher.can_finish_within(&state, k - 1), "{k} at {state:?}");
                assert!(bounds.slb_fast(&state) >= k);
            }
        }
    }

    fn fork(c: &TableFreeHandoffController) -> TableFreeHandoffController {
        TableFreeHandoffController {
            locked_next: c.locked_next.clone(),
            reactive: c.reactive.clone(),
            last_decision: c.last_decision.clone(),
            exhausted_cooldown: c.exhausted_cooldown,
            reject_cooldown: c.reject_cooldown,
            last_probe_quality: c.last_probe_quality,
            stats: c.stats,
            ..TableFreeHandoffController::new(
                c.ctx.clone(),
                c.cfg,
                c.max_nodes,
                c.opening_route.clone(),
            )
        }
    }

    /// Visit every chance branch and return the number of winning leaves. Any
    /// lost leaf or fallback fails the test. `replanned` counts turns where the
    /// certificate overrode the fixed suffix.
    fn play_all_branches(
        controller: &TableFreeHandoffController,
        state: SimState,
        oracle: &ScenarioOracle,
        replanned: &mut u32,
    ) -> u32 {
        let ctx = &oracle.ctx;
        if state.is_terminal(ctx) {
            assert!(goal(&state, ctx), "lost a guaranteed craft: {state:?}");
            return 1;
        }
        assert!(state.step < ctx.max_steps, "out of steps: {state:?}");
        if let Some(plan) = controller.reactive.get(&state)
            && controller
                .locked_next
                .get(&state)
                .is_some_and(|locked| locked != plan)
        {
            *replanned += 1;
        }
        let mut next = fork(controller);
        let action = next.advise(&state, oracle).unwrap_or_else(|| {
            // The controller stops at target quality; the finisher completes.
            assert!(state.quality >= ctx.target_quality, "no plan: {state:?}");
            crate::decision::fixed_advice(&state, ctx, oracle)
                .expect("finisher")
                .0
        });
        assert_eq!(next.stats.fallbacks, 0, "fallback at {state:?}");
        assert!(is_action_legal(&state, ctx, action, false));
        chance_outcomes(&state, ctx, action)
            .into_iter()
            .map(|(_, child)| play_all_branches(&next, child, oracle, replanned))
            .sum()
    }

    /// One synthesis and `quarters / 4` base-quality touches short.
    fn late_state(ctx: &SimContext, quarters: i32, durability: i32, cp: i32) -> SimState {
        SimState {
            step: 10,
            progress: ctx.recipe.progress - ctx.base_progress,
            quality: ctx.target_quality - quarters * ctx.base_quality / 4,
            durability,
            cp,
            inner_quiet: 4,
            ..SimState::initial(ctx)
        }
    }

    #[test]
    fn verified_suffixes_win_every_branch_without_tables() {
        let four_orb = four_orb_ctx();
        let expert = context(36208, CrafterStats::default(), 0);
        assert!(expert.recipe.is_expert && !four_orb.recipe.is_expert);
        let cases = [
            (&four_orb, late_state(&four_orb, 24, 40, 240)),
            (&four_orb, late_state(&four_orb, 16, 30, 120)),
            (
                &expert,
                SimState {
                    condition: Condition::Malleable as u8,
                    ..late_state(&expert, 16, 45, 214)
                },
            ),
            (&expert, late_state(&expert, 20, 55, 245)),
        ];
        for (ctx, state) in cases {
            let oracle = table_free_oracle(ctx);
            let cfg = HandoffConfig::default();
            let mut probe = TableFreeHandoffController::new(ctx.clone(), cfg, 200_000, None);
            let first = probe.advise(&state, &oracle).expect("verified plan");
            assert_eq!((probe.stats.probe_calls, probe.stats.probe_hits), (1, 1));
            let (_, plan) = probe.last_decision.clone().unwrap();
            assert_eq!(plan[0], first);
            assert!(plan.len() > 1, "{plan:?}");
            assert!(robust_dominated(&state, ctx, &plan, 4096, None));
            let mut bounds = TableFreeBounds::new(ctx.clone());
            let direct = plan_robust(&state, ctx, &mut bounds, None, 200_000);
            assert_eq!(direct.as_ref(), Some(&plan));

            // A repeat costs nothing and returns the same move.
            assert_eq!(probe.advise(&state, &oracle), Some(first));
            assert_eq!(probe.stats.zero_search_turns, 1);

            let start = TableFreeHandoffController::new(ctx.clone(), cfg, 200_000, None);
            let leaves = play_all_branches(&start, state, &oracle, &mut 0);
            assert!(leaves > 1, "{leaves} leaves");
        }
    }

    #[test]
    fn replanning_certificate_wins_every_branch() {
        let ctx = four_orb_ctx();
        let oracle = table_free_oracle(&ctx);
        // Only its Excellent branches need a different plan.
        let state = late_state(&ctx, 40, 20, 100);
        let off_cfg = HandoffConfig::default();
        let mut off = TableFreeHandoffController::new(ctx.clone(), off_cfg, 100_000, None);
        assert_eq!(off.advise(&state, &oracle), None);
        assert_eq!((off.stats.probe_calls, off.stats.probe_hits), (1, 0));

        let cfg = HandoffConfig {
            reactive_excellent: true,
            ..off_cfg
        };
        let mut on = TableFreeHandoffController::new(ctx.clone(), cfg, 100_000, None);
        assert!(on.advise(&state, &oracle).is_some());
        assert_eq!((on.stats.probe_hits, on.stats.reactive_hits), (1, 1));
        assert!(
            on.reactive
                .keys()
                .any(|s| s.condition == Condition::Excellent as u8)
        );

        let start = TableFreeHandoffController::new(ctx.clone(), cfg, 100_000, None);
        let mut replanned = 0;
        let leaves = play_all_branches(&start, state, &oracle, &mut replanned);
        assert!(leaves > 1 && replanned > 0, "{leaves} leaves, {replanned}");

        // An unrelated state drops the certificate and counts one fallback.
        let unrelated = SimState {
            durability: 5,
            cp: 0,
            quality: 0,
            ..state
        };
        assert_eq!(on.advise(&unrelated, &oracle), None);
        assert_eq!(on.stats.fallbacks, 1);
        assert!(on.reactive.is_empty() && on.locked_next.is_empty());
        on.reset();
        assert!(on.last_decision.is_none());
    }

    #[test]
    fn plan_search_is_node_bounded_and_deterministic() {
        let ctx = four_orb_ctx();
        let state = late_state(&ctx, 24, 40, 240);
        let mut bounds = TableFreeBounds::new(ctx.clone());
        assert_eq!(plan_robust(&state, &ctx, &mut bounds, None, 1), None);
        assert!(search(&state, &ctx, &mut bounds, None, 1, &PROBE_BEAM).out_of_nodes);
        let plan = plan_robust(&state, &ctx, &mut bounds, None, 4_000).expect("plan");
        let mut fresh = TableFreeBounds::new(ctx.clone());
        assert_eq!(
            plan_robust(&state, &ctx, &mut fresh, None, 4_000),
            Some(plan)
        );

        // A prior reorders the root but the result is verified all the same.
        let mut prior = [0.0; NUM_ACTIONS];
        prior[Action::Innovation as usize] = 1.0;
        let guided = plan_robust(&state, &ctx, &mut bounds, Some(&prior), 200_000).expect("plan");
        assert!(robust_dominated(&state, &ctx, &guided, 4096, None));
    }
}
