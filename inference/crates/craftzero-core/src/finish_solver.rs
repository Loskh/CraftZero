use raphael_sim::{
    Action as RAction, ActionMask, Combo, Condition as RCondition, Effects, Settings,
    SimulationState,
};
use rustc_hash::FxHashMap;

use crate::constants::{Action, Condition, NUM_ACTIONS};
use crate::recipe::SimContext;
use crate::rules::{
    action_success_rate, apply_action_outcome, is_action_legal, legal_action_mask,
};
use crate::state::SimState;

const ORDERED_NORMAL_ACTIONS: [RAction; 11] = [
    RAction::Groundwork,
    RAction::CarefulSynthesis,
    RAction::Veneration,
    RAction::Manipulation,
    RAction::ImmaculateMend,
    RAction::WasteNot2,
    RAction::PrudentSynthesis,
    RAction::BasicSynthesis,
    RAction::MasterMend,
    RAction::WasteNot,
    RAction::TrainedPerfection,
];

const ORDERED_LOW_DUR_ACTIONS: [RAction; 11] = [
    RAction::TrainedPerfection,
    RAction::ImmaculateMend,
    RAction::MasterMend,
    RAction::Manipulation,
    RAction::PrudentSynthesis,
    RAction::CarefulSynthesis,
    RAction::BasicSynthesis,
    RAction::Groundwork,
    RAction::Veneration,
    RAction::WasteNot2,
    RAction::WasteNot,
];

const FINISH_BASE_ACTIONS: [Action; 11] = [
    Action::Veneration,
    Action::Groundwork,
    Action::CarefulSynthesis,
    Action::BasicSynthesis,
    Action::PrudentSynthesis,
    Action::TrainedPerfection,
    Action::WasteNot,
    Action::WasteNot2,
    Action::Manipulation,
    Action::ImmaculateMend,
    Action::MastersMend,
];

const HIGH_RES_ACTIONS: [Action; 9] = [
    Action::WasteNot,
    Action::MastersMend,
    Action::Manipulation,
    Action::WasteNot2,
    Action::ImmaculateMend,
    Action::TrainedEye,
    Action::FinalAppraisal,
    Action::Groundwork,
    Action::PreparatoryTouch,
];

const GT_18CP_OR_20DUR_ACTIONS: [Action; 17] = [
    Action::WasteNot,
    Action::MastersMend,
    Action::Manipulation,
    Action::WasteNot2,
    Action::ImmaculateMend,
    Action::TrainedEye,
    Action::FinalAppraisal,
    Action::Groundwork,
    Action::PreparatoryTouch,
    Action::StandardTouch,
    Action::AdvancedTouch,
    Action::ByregotsBlessing,
    Action::PrudentTouch,
    Action::TrainedFinesse,
    Action::RefinedTouch,
    Action::DelicateSynthesis,
    Action::GreatStrides,
];

const MAX_CP_ACTIONS: [Action; 2] = [Action::TrainedEye, Action::FinalAppraisal];

const BOUNDED_CACHE_CAP: usize = 262_144;
const FA_CACHE_CAP: usize = 65_536;
const CAN_FINISH_MEMO_CAP: usize = 65_536;
const SAFE_MASK_CACHE_CAP: usize = 32_768;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FinishKey {
    pub dur: i32,
    pub cp: i32,
    pub muscle_memory: u8,
    pub waste_not: u8,
    pub veneration: u8,
    pub manipulation: u8,
    pub stellar_steady_hand: u8,
    pub tp_active: bool,
    pub tp_used: bool,
    pub ssh_charges: u8,
    pub step0: bool,
}

impl FinishKey {
    #[inline]
    #[must_use]
    pub const fn from_state(state: &SimState) -> Self {
        Self {
            dur: state.durability,
            cp: state.cp,
            muscle_memory: state.muscle_memory,
            waste_not: state.waste_not,
            veneration: state.veneration,
            manipulation: state.manipulation,
            stellar_steady_hand: state.stellar_steady_hand,
            tp_active: state.trained_perfection_active,
            tp_used: state.trained_perfection_used,
            ssh_charges: state.stellar_steady_hand_charges,
            step0: state.step == 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CanFinishMemoKey {
    needed: u16,
    dur: u16,
    cp: u16,
    mume: u8,
    wn: u8,
    ven: u8,
    manip: u8,
    ssh: u8,
    tp_active: bool,
    tp_used: bool,
    ssh_charges: u8,
    step0: bool,
    s_cap: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct FaCacheKey {
    needed: i32,
    fk: FinishKey,
    fa: u8,
    steps_capped: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SafeMaskCacheKey {
    progress: i32,
    dur: i32,
    cp: i32,
    cond: u8,
    mume: u8,
    wn: u8,
    ven: u8,
    manip: u8,
    fa: u8,
    ssh: u8,
    tp_active: bool,
    tp_used: bool,
    ssh_charges: u8,
    expedience: bool,
    combo: u8,
    step0: bool,
    sleft_capped: i32,
    miracle_us: u32,
    mask_bits: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SeenBranchKey {
    progress: i32,
    dur: i32,
    cp: i32,
    mume: u8,
    wn: u8,
    ven: u8,
    manip: u8,
    fa: u8,
    ssh: u8,
    tp_active: bool,
    tp_used: bool,
    ssh_charges: u8,
    step0: bool,
    sleft_capped: i32,
}

#[inline]
fn mask_to_u64(mask: &[bool; NUM_ACTIONS]) -> u64 {
    let mut bits = 0u64;
    for (i, &b) in mask.iter().enumerate() {
        if b {
            bits |= 1u64 << i;
        }
    }
    bits
}

fn hit_progress(settings: &Settings, action: RAction, ven: bool) -> u32 {
    let mut eff = Effects::new()
        .with_veneration(if ven { 4 } else { 0 })
        .with_stellar_steady_hand(if action == RAction::RapidSynthesis {
            3
        } else {
            0
        })
        .with_stellar_steady_hand_charges(settings.stellar_steady_hand_charges)
        .with_combo(if action == RAction::MuscleMemory {
            Combo::SynthesisBegin
        } else {
            Combo::None
        });
    eff = eff.strip_quality_effects();
    let st = SimulationState {
        cp: 500,
        durability: settings.max_durability.max(20),
        progress: 0,
        quality: 0,
        unreliable_quality: 0,
        effects: eff,
    };
    match st.use_action(action, RCondition::Normal, settings) {
        Ok(ns) => u32::from(ns.progress),
        Err(_) => 0,
    }
}

fn hit_progress_ctx(ctx: &SimContext, act: Action, ven: bool) -> i32 {
    let st = SimState {
        step: i32::from(act != Action::MuscleMemory),
        durability: ctx.recipe.durability.max(20),
        cp: 500,
        veneration: if ven { 4 } else { 0 },
        stellar_steady_hand: if act == Action::RapidSynthesis { 3 } else { 0 },
        ..SimState::default()
    };
    if !is_action_legal(&st, ctx, act, false) {
        return 0;
    }
    apply_action_outcome(&st, ctx, act, true).progress
}

/// Core fast progress-only completion solver ported verbatim from `rust/craftzero_finish`.
pub struct CoreFinishSolver {
    settings: Settings,
    max_durability: u16,
    p_mume: u32,
    lambdas: [f64; 4],
    rates_no_ssh: [f64; 4],
    rates_ssh: [f64; 4],
    vb_no_ssh: u32,
    vb_ssh: u32,
    mb_no_ssh: u32,
    mb_ssh: u32,
    lb_pts: FxHashMap<(u16, u64), Vec<(u16, u32)>>,
    ub_pts: FxHashMap<(u16, u64), Vec<(u16, u32)>>,
    bounded_cache: FxHashMap<(u16, u64, u16, u32, u8), bool>,
}

impl CoreFinishSolver {
    #[must_use]
    pub fn new(
        max_cp: u16,
        max_durability: u16,
        _max_progress: u16,
        base_progress: u16,
        job_level: u8,
        ssh_charges: u8,
    ) -> Self {
        let mut allowed = ActionMask::regular();
        if job_level < 65 {
            allowed = allowed.remove(RAction::Manipulation);
        }
        let settings = Settings {
            max_cp,
            max_durability,
            max_progress: u16::MAX,
            max_quality: 0,
            base_progress,
            base_quality: 0,
            job_level,
            allowed_actions: allowed,
            adversarial: false,
            backload_progress: false,
            stellar_steady_hand_charges: ssh_charges,
        };

        let p_basic = hit_progress(&settings, RAction::BasicSynthesis, false);
        let p_basic_ven = hit_progress(&settings, RAction::BasicSynthesis, true);
        let p_careful = hit_progress(&settings, RAction::CarefulSynthesis, false);
        let p_careful_ven = hit_progress(&settings, RAction::CarefulSynthesis, true);
        let p_gw = hit_progress(&settings, RAction::Groundwork, false);
        let p_gw_ven = hit_progress(&settings, RAction::Groundwork, true);
        let p_prud = hit_progress(&settings, RAction::PrudentSynthesis, false);
        let p_prud_ven = hit_progress(&settings, RAction::PrudentSynthesis, true);

        let mut ssh_settings = settings;
        ssh_settings.stellar_steady_hand_charges = ssh_charges.max(1);
        let p_rapid = hit_progress(&ssh_settings, RAction::RapidSynthesis, false);
        let p_rapid_ven = hit_progress(&ssh_settings, RAction::RapidSynthesis, true);
        let p_mume = hit_progress(&settings, RAction::MuscleMemory, false);

        let mend_rate = f64::from(max_durability.saturating_sub(1)) / 112.0;
        let wn2_rate = 80.0 / 98.0;
        let manip_rate = 40.0 / 96.0;
        let lam_min = mend_rate.max(wn2_rate).max(manip_rate);
        let lambdas = [lam_min, lam_min * 1.35, lam_min * 2.0, lam_min * 4.0];

        let max_rate = |lam: f64, allow_rapid: bool| -> f64 {
            let cands = [
                (p_basic, 10.0_f64, 0.0_f64),
                (p_basic_ven, 10.0, 4.5),
                (p_careful, 10.0, 7.0),
                (p_careful_ven, 10.0, 11.5),
                (p_gw, 20.0, 18.0),
                (p_gw_ven, 20.0, 22.5),
                (p_prud, 5.0, 18.0),
                (p_prud_ven, 5.0, 22.5),
                (p_rapid, 10.0, 0.0),
                (p_rapid_ven, 10.0, 4.5),
            ];
            let limit = if allow_rapid { 10 } else { 8 };
            let mut best = 0.0_f64;
            for &(p, d, c) in &cands[..limit] {
                if p > 0 {
                    let r = f64::from(p) / (d + lam * c);
                    if r > best {
                        best = r;
                    }
                }
            }
            best
        };

        let rates_no_ssh = [
            max_rate(lambdas[0], false),
            max_rate(lambdas[1], false),
            max_rate(lambdas[2], false),
            max_rate(lambdas[3], false),
        ];
        let rates_ssh = [
            max_rate(lambdas[0], true),
            max_rate(lambdas[1], true),
            max_rate(lambdas[2], true),
            max_rate(lambdas[3], true),
        ];

        let vb_no_ssh = p_gw_ven
            .saturating_sub(p_gw)
            .max(p_careful_ven.saturating_sub(p_careful))
            .max(p_prud_ven.saturating_sub(p_prud))
            .max(p_basic_ven.saturating_sub(p_basic))
            + 1;
        let vb_ssh = vb_no_ssh.max(p_rapid_ven.saturating_sub(p_rapid) + 1);
        let mb_no_ssh = p_gw.max(p_careful).max(p_prud).max(p_basic) + 2;
        let mb_ssh = mb_no_ssh.max(p_rapid + 2);

        Self {
            settings,
            max_durability,
            p_mume,
            lambdas,
            rates_no_ssh,
            rates_ssh,
            vb_no_ssh,
            vb_ssh,
            mb_no_ssh,
            mb_ssh,
            lb_pts: FxHashMap::default(),
            ub_pts: FxHashMap::default(),
            bounded_cache: FxHashMap::default(),
        }
    }

    #[inline]
    fn upper_bound_core(&self, dur: u16, cp: u16, eff: Effects) -> u32 {
        let ssh = eff.stellar_steady_hand();
        let ssh_ch = eff.stellar_steady_hand_charges();
        let allow_ssh = ssh > 0 || ssh_ch > 0;
        let tp_avail = eff.trained_perfection_active() || eff.trained_perfection_available();
        let d0 = f64::from(dur)
            + 5.0 * f64::from(eff.manipulation())
            + 10.0 * f64::from(eff.waste_not())
            + if tp_avail { 20.0 } else { 0.0 }
            + 10.0;
        let vb = if allow_ssh {
            self.vb_ssh
        } else {
            self.vb_no_ssh
        };
        let mb = if allow_ssh {
            self.mb_ssh
        } else {
            self.mb_no_ssh
        };
        let mut extra = u32::from(eff.veneration()) * vb;
        if eff.combo() == Combo::SynthesisBegin {
            extra += self.p_mume + mb;
        } else if eff.muscle_memory() > 0 {
            extra += mb;
        }
        let rates = if allow_ssh {
            &self.rates_ssh
        } else {
            &self.rates_no_ssh
        };
        let cp_f = f64::from(cp);
        let mut best_ub = u32::MAX;
        for i in 0..4 {
            let val = ((d0 + self.lambdas[i] * cp_f) * rates[i]).ceil() as u32;
            if val < best_ub {
                best_ub = val;
            }
        }
        best_ub.saturating_add(extra)
    }

    #[inline]
    fn check_lb(&self, key: (u16, u64), cp: u16, needed: u32) -> bool {
        if let Some(pts) = self.lb_pts.get(&key) {
            for &(c, v) in pts.iter().rev() {
                if c <= cp && v >= needed {
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    fn check_ub(&self, key: (u16, u64), cp: u16, needed: u32) -> bool {
        if let Some(pts) = self.ub_pts.get(&key) {
            for &(c, v) in pts {
                if c >= cp && v < needed {
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    fn add_lb(&mut self, key: (u16, u64), cp: u16, val: u32) {
        let pts = self.lb_pts.entry(key).or_default();
        pts.retain(|&(c, v)| !(c >= cp && v <= val));
        pts.push((cp, val));
    }

    #[inline]
    fn add_ub(&mut self, key: (u16, u64), cp: u16, val: u32) {
        let pts = self.ub_pts.entry(key).or_default();
        if pts.iter().any(|&(c, v)| c >= cp && v <= val) {
            return;
        }
        pts.retain(|&(c, v)| !(c <= cp && v >= val));
        pts.push((cp, val));
    }

    #[inline]
    fn should_prune_noop(&self, dur: u16, eff: Effects, action: RAction) -> bool {
        match action {
            RAction::MasterMend => dur >= self.max_durability,
            RAction::ImmaculateMend => dur.saturating_add(30) >= self.max_durability,
            RAction::WasteNot => eff.waste_not() >= 4,
            RAction::WasteNot2 => eff.waste_not() >= 8,
            RAction::Veneration => eff.veneration() >= 4,
            RAction::Manipulation => eff.manipulation() >= 8,
            RAction::StellarSteadyHand => eff.stellar_steady_hand() >= 3,
            _ => false,
        }
    }

    pub fn can_reach(&mut self, dur: u16, cp: u16, eff: Effects, needed: u32) -> bool {
        if needed == 0 {
            return true;
        }
        if dur == 0 {
            return false;
        }
        let clean_eff = eff.strip_quality_effects();
        let key = (dur, clean_eff.into_bits());
        if self.check_lb(key, cp, needed) {
            return true;
        }
        if self.check_ub(key, cp, needed) {
            return false;
        }
        if self.upper_bound_core(dur, cp, clean_eff) < needed {
            return false;
        }

        let st = SimulationState {
            cp,
            durability: dur,
            progress: 0,
            quality: 0,
            unreliable_quality: 0,
            effects: clean_eff,
        };

        let try_action = |solver: &mut Self, action: RAction| -> Option<bool> {
            if solver.should_prune_noop(dur, clean_eff, action) {
                return None;
            }
            let Ok(ns) = st.use_action(action, RCondition::Normal, &solver.settings) else {
                return None;
            };
            let g = u32::from(ns.progress);
            if g >= needed {
                solver.add_lb(key, cp, g);
                return Some(true);
            }
            if ns.durability == 0 {
                return None;
            }
            let next_eff = if ns.effects.combo() == Combo::SynthesisBegin {
                ns.effects
            } else {
                ns.effects.with_combo(Combo::None)
            };
            if solver.can_reach(ns.durability, ns.cp, next_eff, needed - g) {
                solver.add_lb(key, cp, needed);
                return Some(true);
            }
            None
        };

        if clean_eff.combo() == Combo::SynthesisBegin
            && let Some(true) = try_action(self, RAction::MuscleMemory)
        {
            return true;
        }
        if clean_eff.stellar_steady_hand() > 0
            && let Some(true) = try_action(self, RAction::RapidSynthesis)
        {
            return true;
        }
        if clean_eff.stellar_steady_hand_charges() > 0
            && clean_eff.stellar_steady_hand() == 0
            && dur <= 10
            && let Some(true) = try_action(self, RAction::StellarSteadyHand)
        {
            return true;
        }

        let base_list = if dur <= 10 {
            &ORDERED_LOW_DUR_ACTIONS
        } else {
            &ORDERED_NORMAL_ACTIONS
        };
        for &action in base_list {
            if let Some(true) = try_action(self, action) {
                return true;
            }
        }

        if clean_eff.stellar_steady_hand_charges() > 0
            && clean_eff.stellar_steady_hand() == 0
            && dur > 10
            && let Some(true) = try_action(self, RAction::StellarSteadyHand)
        {
            return true;
        }

        self.add_ub(key, cp, needed - 1);
        false
    }

    pub fn can_reach_bounded(
        &mut self,
        dur: u16,
        cp: u16,
        eff: Effects,
        needed: u32,
        steps_left: u8,
    ) -> bool {
        if needed == 0 {
            return true;
        }
        if dur == 0 || steps_left == 0 {
            return false;
        }
        if steps_left >= 20 {
            return self.can_reach(dur, cp, eff, needed);
        }
        let clean_eff = eff.strip_quality_effects();
        if self.upper_bound_core(dur, cp, clean_eff) < needed {
            return false;
        }
        let key = (dur, clean_eff.into_bits());
        if self.check_ub(key, cp, needed) {
            return false;
        }
        let bkey = (dur, clean_eff.into_bits(), cp, needed, steps_left);
        if let Some(&cached) = self.bounded_cache.get(&bkey) {
            return cached;
        }

        let st = SimulationState {
            cp,
            durability: dur,
            progress: 0,
            quality: 0,
            unreliable_quality: 0,
            effects: clean_eff,
        };

        let try_action = |solver: &mut Self, action: RAction| -> Option<bool> {
            if solver.should_prune_noop(dur, clean_eff, action) {
                return None;
            }
            let Ok(ns) = st.use_action(action, RCondition::Normal, &solver.settings) else {
                return None;
            };
            let g = u32::from(ns.progress);
            if g >= needed {
                return Some(true);
            }
            if ns.durability == 0 {
                return None;
            }
            let next_eff = if ns.effects.combo() == Combo::SynthesisBegin {
                ns.effects
            } else {
                ns.effects.with_combo(Combo::None)
            };
            if solver.can_reach_bounded(ns.durability, ns.cp, next_eff, needed - g, steps_left - 1)
            {
                return Some(true);
            }
            None
        };

        let mut ans = false;
        if clean_eff.combo() == Combo::SynthesisBegin
            && let Some(true) = try_action(self, RAction::MuscleMemory)
        {
            ans = true;
        }
        if !ans
            && clean_eff.stellar_steady_hand() > 0
            && let Some(true) = try_action(self, RAction::RapidSynthesis)
        {
            ans = true;
        }
        if !ans
            && clean_eff.stellar_steady_hand_charges() > 0
            && clean_eff.stellar_steady_hand() == 0
            && dur <= 10
            && let Some(true) = try_action(self, RAction::StellarSteadyHand)
        {
            ans = true;
        }
        if !ans {
            let base_list = if dur <= 10 {
                &ORDERED_LOW_DUR_ACTIONS
            } else {
                &ORDERED_NORMAL_ACTIONS
            };
            for &action in base_list {
                if let Some(true) = try_action(self, action) {
                    ans = true;
                    break;
                }
            }
        }
        if !ans
            && clean_eff.stellar_steady_hand_charges() > 0
            && clean_eff.stellar_steady_hand() == 0
            && dur > 10
            && let Some(true) = try_action(self, RAction::StellarSteadyHand)
        {
            ans = true;
        }

        if self.bounded_cache.len() < BOUNDED_CACHE_CAP {
            self.bounded_cache.insert(bkey, ans);
        }
        ans
    }

    #[allow(clippy::too_many_arguments)]
    pub fn can_reach_raw(
        &mut self,
        durability: u16,
        cp: u16,
        needed_progress: u16,
        muscle_memory: u8,
        waste_not: u8,
        veneration: u8,
        manipulation: u8,
        stellar_steady_hand: u8,
        tp_active: bool,
        tp_used: bool,
        ssh_charges: u8,
        is_step_zero: bool,
        steps_left: u8,
    ) -> bool {
        let eff = Effects::new()
            .with_muscle_memory(muscle_memory.min(7))
            .with_waste_not(waste_not.min(15))
            .with_veneration(veneration.min(7))
            .with_manipulation(manipulation.min(15))
            .with_stellar_steady_hand(stellar_steady_hand.min(3))
            .with_stellar_steady_hand_charges(ssh_charges)
            .with_trained_perfection_active(tp_active)
            .with_trained_perfection_available(!tp_used)
            .with_combo(if is_step_zero {
                Combo::SynthesisBegin
            } else {
                Combo::None
            })
            .strip_quality_effects();
        if steps_left < 20 {
            self.can_reach_bounded(durability, cp, eff, u32::from(needed_progress), steps_left)
        } else {
            self.can_reach(durability, cp, eff, u32::from(needed_progress))
        }
    }
}

/// High-level FinishSolver matching Python `craftzero.search.finish_solver.FinishSolver` verbatim,
/// including `FinalAppraisal > 0`, `upper_bound` for encoder feature `[119]`, `safe_action_mask`,
/// and deterministic `find_finish_sequence`.
pub struct FinishSolver {
    ctx: SimContext,
    target: i32,
    max_dur: i32,
    p_basic: i32,
    p_mume: i32,
    lambdas: [f64; 4],
    rates_no_ssh: [f64; 4],
    rates_ssh: [f64; 4],
    vb_no_ssh: i32,
    vb_ssh: i32,
    mb_no_ssh: i32,
    mb_ssh: i32,
    core: Option<CoreFinishSolver>,
    lb_py: FxHashMap<FinishKey, i32>,
    ub_py: FxHashMap<FinishKey, i32>,
    bounded_py: FxHashMap<(FinishKey, i32, i32), bool>,
    fa_cache: FxHashMap<FaCacheKey, bool>,
    can_finish_memo: FxHashMap<CanFinishMemoKey, bool>,
    safe_mask_cache: FxHashMap<SafeMaskCacheKey, ([bool; NUM_ACTIONS], bool)>,
}

impl FinishSolver {
    #[must_use]
    pub fn new(ctx: SimContext) -> Self {
        let target = ctx.recipe.progress;
        let max_dur = ctx.recipe.durability;

        let p_basic = hit_progress_ctx(&ctx, Action::BasicSynthesis, false);
        let p_basic_ven = hit_progress_ctx(&ctx, Action::BasicSynthesis, true);
        let p_careful = hit_progress_ctx(&ctx, Action::CarefulSynthesis, false);
        let p_careful_ven = hit_progress_ctx(&ctx, Action::CarefulSynthesis, true);
        let p_gw = hit_progress_ctx(&ctx, Action::Groundwork, false);
        let p_gw_ven = hit_progress_ctx(&ctx, Action::Groundwork, true);
        let p_prud = hit_progress_ctx(&ctx, Action::PrudentSynthesis, false);
        let p_prud_ven = hit_progress_ctx(&ctx, Action::PrudentSynthesis, true);
        let p_rapid = hit_progress_ctx(&ctx, Action::RapidSynthesis, false);
        let p_rapid_ven = hit_progress_ctx(&ctx, Action::RapidSynthesis, true);
        let p_mume = hit_progress_ctx(&ctx, Action::MuscleMemory, false);

        let lam_min = ((max_dur - 1) as f64 / 112.0)
            .max(80.0 / 98.0)
            .max(40.0 / 96.0);
        let lambdas = [lam_min, lam_min * 1.35, lam_min * 2.0, lam_min * 4.0];

        let max_rate = |lam: f64, allow_rapid: bool| -> f64 {
            let cands = [
                (p_basic, 10.0, 0.0),
                (p_basic_ven, 10.0, 4.5),
                (p_careful, 10.0, 7.0),
                (p_careful_ven, 10.0, 11.5),
                (p_gw, 20.0, 18.0),
                (p_gw_ven, 20.0, 22.5),
                (p_prud, 5.0, 18.0),
                (p_prud_ven, 5.0, 22.5),
                (p_rapid, 10.0, 0.0),
                (p_rapid_ven, 10.0, 4.5),
            ];
            let limit = if allow_rapid { 10 } else { 8 };
            let mut best = 0.0_f64;
            for &(p, d, c) in &cands[..limit] {
                if p > 0 {
                    let r = (p as f64) / (d + lam * c);
                    if r > best {
                        best = r;
                    }
                }
            }
            best
        };

        let rates_no_ssh = [
            max_rate(lambdas[0], false),
            max_rate(lambdas[1], false),
            max_rate(lambdas[2], false),
            max_rate(lambdas[3], false),
        ];
        let rates_ssh = [
            max_rate(lambdas[0], true),
            max_rate(lambdas[1], true),
            max_rate(lambdas[2], true),
            max_rate(lambdas[3], true),
        ];

        let vb_no_ssh = (p_gw_ven - p_gw)
            .max(p_careful_ven - p_careful)
            .max(p_prud_ven - p_prud)
            .max(p_basic_ven - p_basic)
            .max(0)
            + 1;
        let vb_ssh = vb_no_ssh.max(p_rapid_ven - p_rapid + 1);
        let mb_no_ssh = p_gw.max(p_careful).max(p_prud).max(p_basic).max(0) + 2;
        let mb_ssh = mb_no_ssh.max(p_rapid + 2);

        let core = if target <= 65535 && ctx.recipe.durability >= 0 {
            Some(CoreFinishSolver::new(
                ctx.stats.cp.clamp(0, 65535) as u16,
                ctx.recipe.durability.clamp(0, 65535) as u16,
                target.clamp(0, 65535) as u16,
                ctx.base_progress.clamp(0, 65535) as u16,
                ctx.stats.level,
                ctx.recipe.stellar_steady_hand_charges,
            ))
        } else {
            None
        };

        Self {
            ctx,
            target,
            max_dur,
            p_basic,
            p_mume,
            lambdas,
            rates_no_ssh,
            rates_ssh,
            vb_no_ssh,
            vb_ssh,
            mb_no_ssh,
            mb_ssh,
            core,
            lb_py: FxHashMap::default(),
            ub_py: FxHashMap::default(),
            bounded_py: FxHashMap::default(),
            fa_cache: FxHashMap::default(),
            can_finish_memo: FxHashMap::default(),
            safe_mask_cache: FxHashMap::default(),
        }
    }

    /// Exact progress upper bound matching Python `FinishSolver.upper_bound(FinishSolver._key(state))`.
    #[inline]
    #[must_use]
    pub fn upper_bound(&self, state: &SimState) -> i32 {
        self.upper_bound_key(FinishKey::from_state(state))
    }

    #[inline]
    #[must_use]
    pub fn upper_bound_key(&self, key: FinishKey) -> i32 {
        let allow_ssh = key.stellar_steady_hand > 0 || key.ssh_charges > 0;
        let tp_avail = key.tp_active || !key.tp_used;
        let d0 = (key.dur
            + 5 * i32::from(key.manipulation)
            + 10 * i32::from(key.waste_not)
            + if tp_avail { 20 } else { 0 }
            + 10) as f64;
        let vb = if allow_ssh {
            self.vb_ssh
        } else {
            self.vb_no_ssh
        };
        let mb = if allow_ssh {
            self.mb_ssh
        } else {
            self.mb_no_ssh
        };
        let mut extra = i32::from(key.veneration) * vb;
        if key.step0 {
            extra += self.p_mume + mb;
        } else if key.muscle_memory > 0 {
            extra += mb;
        }
        let rates = if allow_ssh {
            &self.rates_ssh
        } else {
            &self.rates_no_ssh
        };
        let cp_f = key.cp as f64;
        let mut min_term = i32::MAX;
        for i in 0..4 {
            let v = ((d0 + self.lambdas[i] * cp_f) * rates[i]).ceil() as i32;
            if v < min_term {
                min_term = v;
            }
        }
        min_term + extra
    }

    fn candidate_actions(key: FinishKey, fa: u8) -> Vec<Action> {
        let mut acts = Vec::with_capacity(15);
        if key.step0 {
            acts.push(Action::MuscleMemory);
        }
        if key.stellar_steady_hand > 0 {
            acts.push(Action::RapidSynthesis);
        }
        if key.ssh_charges > 0 && key.stellar_steady_hand == 0 {
            acts.push(Action::StellarSteadyHand);
        }
        acts.extend_from_slice(&FINISH_BASE_ACTIONS);
        if fa > 0 {
            acts.push(Action::Observe);
        }
        acts
    }

    #[inline]
    fn norm_state(key: FinishKey, progress: i32, step: i32, fa: u8) -> SimState {
        SimState {
            step,
            progress,
            quality: 0,
            durability: key.dur,
            cp: key.cp,
            condition: Condition::Normal as u8,
            muscle_memory: key.muscle_memory,
            waste_not: key.waste_not,
            veneration: key.veneration,
            manipulation: key.manipulation,
            final_appraisal: fa,
            stellar_steady_hand: key.stellar_steady_hand,
            trained_perfection_active: key.tp_active,
            trained_perfection_used: key.tp_used,
            stellar_steady_hand_charges: key.ssh_charges,
            combo: 0,
            ..SimState::default()
        }
    }

    #[inline]
    fn can_use_core(&self, state: &SimState, needed: i32, steps_left: i32) -> bool {
        self.core.is_some()
            && state.final_appraisal == 0
            && steps_left >= 1
            && needed >= 0
            && needed <= 65535
            && state.stellar_steady_hand <= 3
            && state.muscle_memory <= 7
            && state.waste_not <= 15
            && state.veneration <= 7
            && state.manipulation <= 15
    }

    #[inline]
    fn can_use_core_key(&self, key: FinishKey, needed: i32) -> bool {
        self.core.is_some()
            && needed >= 0
            && needed <= 65535
            && key.stellar_steady_hand <= 3
            && key.muscle_memory <= 7
            && key.waste_not <= 15
            && key.veneration <= 7
            && key.manipulation <= 15
    }

    pub fn can_finish(&mut self, state: &SimState) -> bool {
        if state.progress >= self.target {
            return true;
        }
        if state.durability <= 0 || state.step >= self.ctx.max_steps {
            return false;
        }

        let needed = self.target - state.progress;
        let steps_left = self.ctx.max_steps - state.step;
        if state.final_appraisal == 0 && self.p_basic > 0 {
            let basic_hits = steps_left.min((state.durability + 9) / 10);
            if basic_hits * self.p_basic >= needed {
                return true;
            }
        }

        if self.can_use_core(state, needed, steps_left) {
            let s_cap = if steps_left < 20 {
                steps_left as u8
            } else {
                255
            };
            let mkey = CanFinishMemoKey {
                needed: needed as u16,
                dur: state.durability.clamp(0, 65535) as u16,
                cp: state.cp.clamp(0, 65535) as u16,
                mume: state.muscle_memory,
                wn: state.waste_not,
                ven: state.veneration,
                manip: state.manipulation,
                ssh: state.stellar_steady_hand,
                tp_active: state.trained_perfection_active,
                tp_used: state.trained_perfection_used,
                ssh_charges: state.stellar_steady_hand_charges,
                step0: state.step == 0,
                s_cap,
            };
            if let Some(&cached) = self.can_finish_memo.get(&mkey) {
                return cached;
            }
            let ans = self.core.as_mut().unwrap().can_reach_raw(
                mkey.dur,
                mkey.cp,
                mkey.needed,
                mkey.mume,
                mkey.wn,
                mkey.ven,
                mkey.manip,
                mkey.ssh,
                mkey.tp_active,
                mkey.tp_used,
                mkey.ssh_charges,
                mkey.step0,
                s_cap,
            );
            if self.can_finish_memo.len() < CAN_FINISH_MEMO_CAP {
                self.can_finish_memo.insert(mkey, ans);
            }
            return ans;
        }

        let key = FinishKey::from_state(state);
        if state.final_appraisal > 0 {
            return self.can_reach_fa(key, state.final_appraisal, needed, steps_left);
        }
        if steps_left < 20 {
            return self.can_reach_bounded_py(key, needed, steps_left);
        }
        self.can_reach_unbounded_py(key, needed)
    }

    fn can_reach_unbounded_py(&mut self, key: FinishKey, needed: i32) -> bool {
        if needed <= 0 {
            return true;
        }
        if key.dur <= 0 {
            return false;
        }
        if self.lb_py.get(&key).copied().unwrap_or(-1) >= needed {
            return true;
        }
        if self.ub_py.get(&key).copied().unwrap_or(i32::MAX) < needed {
            return false;
        }
        if self.upper_bound_key(key) < needed {
            return false;
        }

        let st = Self::norm_state(key, 0, i32::from(!key.step0), 0);
        for act in Self::candidate_actions(key, 0) {
            if act == Action::ImmaculateMend && st.durability + 30 >= self.max_dur {
                continue;
            }
            if !is_action_legal(&st, &self.ctx, act, true) {
                continue;
            }
            let ns = apply_action_outcome(&st, &self.ctx, act, true);
            let gain = ns.progress;
            if gain >= needed {
                let entry = self.lb_py.entry(key).or_insert(0);
                *entry = (*entry).max(gain);
                return true;
            }
            if ns.durability <= 0 {
                continue;
            }
            if self.can_reach_unbounded_py(FinishKey::from_state(&ns), needed - gain) {
                let entry = self.lb_py.entry(key).or_insert(0);
                *entry = (*entry).max(needed);
                return true;
            }
        }
        let prev_ub = self.ub_py.get(&key).copied().unwrap_or(i32::MAX);
        if needed - 1 < prev_ub {
            self.ub_py.insert(key, needed - 1);
        }
        false
    }

    fn can_reach_bounded_py(&mut self, key: FinishKey, needed: i32, steps_left: i32) -> bool {
        if needed <= 0 {
            return true;
        }
        if key.dur <= 0 || steps_left <= 0 {
            return false;
        }
        if steps_left >= 20 {
            if self.can_use_core_key(key, needed) {
                return self.core.as_mut().unwrap().can_reach_raw(
                    key.dur.clamp(0, 65535) as u16,
                    key.cp.clamp(0, 65535) as u16,
                    needed as u16,
                    key.muscle_memory,
                    key.waste_not,
                    key.veneration,
                    key.manipulation,
                    key.stellar_steady_hand,
                    key.tp_active,
                    key.tp_used,
                    key.ssh_charges,
                    key.step0,
                    255,
                );
            }
            return self.can_reach_unbounded_py(key, needed);
        }
        if self.can_use_core_key(key, needed) {
            return self.core.as_mut().unwrap().can_reach_raw(
                key.dur.clamp(0, 65535) as u16,
                key.cp.clamp(0, 65535) as u16,
                needed as u16,
                key.muscle_memory,
                key.waste_not,
                key.veneration,
                key.manipulation,
                key.stellar_steady_hand,
                key.tp_active,
                key.tp_used,
                key.ssh_charges,
                key.step0,
                steps_left as u8,
            );
        }
        if self.upper_bound_key(key) < needed {
            return false;
        }
        if self.ub_py.get(&key).copied().unwrap_or(i32::MAX) < needed {
            return false;
        }
        let bkey = (key, needed, steps_left);
        if let Some(&cached) = self.bounded_py.get(&bkey) {
            return cached;
        }
        let st = Self::norm_state(key, 0, i32::from(!key.step0), 0);
        for act in Self::candidate_actions(key, 0) {
            if act == Action::ImmaculateMend && st.durability + 30 >= self.max_dur {
                continue;
            }
            if !is_action_legal(&st, &self.ctx, act, true) {
                continue;
            }
            let ns = apply_action_outcome(&st, &self.ctx, act, true);
            let gain = ns.progress;
            if gain >= needed {
                self.bounded_py.insert(bkey, true);
                return true;
            }
            if ns.durability <= 0 {
                continue;
            }
            if self.can_reach_bounded_py(FinishKey::from_state(&ns), needed - gain, steps_left - 1)
            {
                self.bounded_py.insert(bkey, true);
                return true;
            }
        }
        self.bounded_py.insert(bkey, false);
        false
    }

    fn can_reach_fa(&mut self, key: FinishKey, fa: u8, needed: i32, steps_left: i32) -> bool {
        if needed <= 0 {
            return true;
        }
        if key.dur <= 0 || steps_left <= 0 {
            return false;
        }
        if fa == 0 {
            return self.can_reach_bounded_py(key, needed, steps_left);
        }
        if self.upper_bound_key(key) < needed {
            return false;
        }
        if steps_left >= 20 && self.can_use_core_key(key, needed) {
            let ok = self.core.as_mut().unwrap().can_reach_raw(
                key.dur.clamp(0, 65535) as u16,
                key.cp.clamp(0, 65535) as u16,
                needed as u16,
                key.muscle_memory,
                key.waste_not,
                key.veneration,
                key.manipulation,
                key.stellar_steady_hand,
                key.tp_active,
                key.tp_used,
                key.ssh_charges,
                key.step0,
                255,
            );
            if !ok {
                return false;
            }
        }

        let steps_capped = steps_left.min(20) as u8;
        let fkey = FaCacheKey {
            needed,
            fk: key,
            fa,
            steps_capped,
        };
        if let Some(&cached) = self.fa_cache.get(&fkey) {
            return cached;
        }

        let step = if key.step0 {
            0
        } else {
            (self.ctx.max_steps - steps_left).max(0)
        };
        let st = Self::norm_state(key, self.target - needed, step, fa);

        for act in Self::candidate_actions(key, fa) {
            if act == Action::ImmaculateMend && st.durability + 30 >= self.max_dur {
                continue;
            }
            if !is_action_legal(&st, &self.ctx, act, true) {
                continue;
            }
            let ns = apply_action_outcome(&st, &self.ctx, act, true);
            if ns.progress >= self.target {
                if self.fa_cache.len() < FA_CACHE_CAP {
                    self.fa_cache.insert(fkey, true);
                }
                return true;
            }
            if ns.durability <= 0 {
                continue;
            }
            let rem = self.target - ns.progress;
            if self.can_reach_fa(
                FinishKey::from_state(&ns),
                ns.final_appraisal,
                rem,
                steps_left - 1,
            ) {
                if self.fa_cache.len() < FA_CACHE_CAP {
                    self.fa_cache.insert(fkey, true);
                }
                return true;
            }
        }
        if self.fa_cache.len() < FA_CACHE_CAP {
            self.fa_cache.insert(fkey, false);
        }
        false
    }

    pub fn is_action_safe(&mut self, state: &SimState, action: Action) -> bool {
        let succ_rate = action_success_rate(state, action);
        let outcomes: &[bool] = if succ_rate >= 100 {
            &[true]
        } else if succ_rate <= 0 {
            &[false]
        } else {
            &[true, false]
        };
        for &succeeded in outcomes {
            let nxt = apply_action_outcome(state, &self.ctx, action, succeeded);
            if nxt.is_completed(&self.ctx) {
                continue;
            }
            if nxt.durability <= 0 || nxt.step >= self.ctx.max_steps {
                return false;
            }
            if !self.can_finish(&nxt) {
                return false;
            }
        }
        true
    }

    /// Filter legal actions to safe actions; falls back to full legal mask if none are safe.
    pub fn safe_action_mask(
        &mut self,
        state: &SimState,
        prune_noop: bool,
        legal_mask: Option<&[bool; NUM_ACTIONS]>,
        use_fast_paths: bool,
    ) -> ([bool; NUM_ACTIONS], bool) {
        let base_mask = match legal_mask {
            Some(m) => *m,
            None => legal_action_mask(state, &self.ctx, prune_noop),
        };
        if !base_mask.iter().any(|&b| b) {
            return (base_mask, false);
        }

        let sleft = self.ctx.max_steps - state.step;
        let skey = SafeMaskCacheKey {
            progress: state.progress,
            dur: state.durability,
            cp: state.cp,
            cond: state.condition,
            mume: state.muscle_memory,
            wn: state.waste_not,
            ven: state.veneration,
            manip: state.manipulation,
            fa: state.final_appraisal,
            ssh: state.stellar_steady_hand,
            tp_active: state.trained_perfection_active,
            tp_used: state.trained_perfection_used,
            ssh_charges: state.stellar_steady_hand_charges,
            expedience: state.expedience_active,
            combo: state.combo,
            step0: state.step == 0,
            sleft_capped: sleft.min(23),
            miracle_us: state.material_miracle_remaining_us,
            mask_bits: mask_to_u64(&base_mask),
        };
        if use_fast_paths && let Some(&cached) = self.safe_mask_cache.get(&skey) {
            return cached;
        }

        let finish_ret =
            |cache: &mut FxHashMap<SafeMaskCacheKey, ([bool; NUM_ACTIONS], bool)>,
             m: [bool; NUM_ACTIONS],
             has_s: bool|
             -> ([bool; NUM_ACTIONS], bool) {
                if use_fast_paths && cache.len() < SAFE_MASK_CACHE_CAP {
                    cache.insert(skey, (m, has_s));
                }
                (m, has_s)
            };

        if use_fast_paths && state.final_appraisal == 0 {
            if state.condition == Condition::Normal as u8
                && state.manipulation == 0
                && !state.heart_and_soul_active
                && !self.can_finish(state)
            {
                return finish_ret(&mut self.safe_mask_cache, base_mask, false);
            }

            if sleft > 21 {
                let wn_next = state.waste_not.saturating_sub(1);
                let ven_next = state.veneration.saturating_sub(1);
                let manip_next = state.manipulation.saturating_sub(1);
                let ssh_next = state.stellar_steady_hand.saturating_sub(1);

                let try_margin = |solver: &mut Self,
                                  dur_sub: i32,
                                  cp_sub: i32,
                                  check_actions: &[Action]|
                 -> Option<([bool; NUM_ACTIONS], bool)> {
                    let margin = SimState {
                        step: 1,
                        progress: state.progress,
                        quality: 0,
                        durability: state.durability - dur_sub,
                        cp: state.cp - cp_sub,
                        condition: Condition::Normal as u8,
                        waste_not: wn_next,
                        veneration: ven_next,
                        manipulation: manip_next,
                        stellar_steady_hand: ssh_next,
                        trained_perfection_used: true,
                        stellar_steady_hand_charges: 0,
                        ..SimState::default()
                    };
                    if solver.can_finish(&margin) {
                        let mut safe_mask = base_mask;
                        for &act in check_actions {
                            let idx = act as usize;
                            if safe_mask[idx] && !solver.is_action_safe(state, act) {
                                safe_mask[idx] = false;
                            }
                        }
                        if safe_mask.iter().any(|&b| b) {
                            return Some((safe_mask, true));
                        }
                        return Some((base_mask, false));
                    }
                    None
                };

                if state.durability > 20
                    && state.cp >= 112
                    && let Some((m, ok)) = try_margin(self, 20, 112, &MAX_CP_ACTIONS)
                {
                    return finish_ret(&mut self.safe_mask_cache, m, ok);
                }
                if state.durability > 10
                    && state.cp >= 46
                    && let Some((m, ok)) = try_margin(self, 10, 46, &HIGH_RES_ACTIONS)
                {
                    return finish_ret(&mut self.safe_mask_cache, m, ok);
                }
                if state.durability > 10
                    && state.cp >= 18
                    && let Some((m, ok)) = try_margin(self, 10, 18, &GT_18CP_OR_20DUR_ACTIONS)
                {
                    return finish_ret(&mut self.safe_mask_cache, m, ok);
                }
            }
        }

        let mut safe_mask = [false; NUM_ACTIONS];
        if use_fast_paths {
            let mut seen_branch: FxHashMap<SeenBranchKey, bool> = FxHashMap::default();
            for (idx, &legal) in base_mask.iter().enumerate() {
                if !legal {
                    continue;
                }
                let act = Action::from_u8(idx as u8).unwrap();
                let succ_rate = action_success_rate(state, act);
                let outcomes: &[bool] = if succ_rate >= 100 {
                    &[true]
                } else if succ_rate <= 0 {
                    &[false]
                } else {
                    &[true, false]
                };
                let mut ok = true;
                for &succeeded in outcomes {
                    let nxt = apply_action_outcome(state, &self.ctx, act, succeeded);
                    if nxt.is_completed(&self.ctx) {
                        continue;
                    }
                    if nxt.durability <= 0 || nxt.step >= self.ctx.max_steps {
                        ok = false;
                        break;
                    }
                    let sleft_n = self.ctx.max_steps - nxt.step;
                    let bkey = SeenBranchKey {
                        progress: nxt.progress,
                        dur: nxt.durability,
                        cp: nxt.cp,
                        mume: nxt.muscle_memory,
                        wn: nxt.waste_not,
                        ven: nxt.veneration,
                        manip: nxt.manipulation,
                        fa: nxt.final_appraisal,
                        ssh: nxt.stellar_steady_hand,
                        tp_active: nxt.trained_perfection_active,
                        tp_used: nxt.trained_perfection_used,
                        ssh_charges: nxt.stellar_steady_hand_charges,
                        step0: nxt.step == 0,
                        sleft_capped: sleft_n.min(20),
                    };
                    let branch_ok = match seen_branch.get(&bkey) {
                        Some(&v) => v,
                        None => {
                            let v = self.can_finish(&nxt);
                            seen_branch.insert(bkey, v);
                            v
                        }
                    };
                    if !branch_ok {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    safe_mask[idx] = true;
                }
            }
        } else {
            for (idx, &legal) in base_mask.iter().enumerate() {
                if legal && self.is_action_safe(state, Action::from_u8(idx as u8).unwrap()) {
                    safe_mask[idx] = true;
                }
            }
        }

        if safe_mask.iter().any(|&b| b) {
            finish_ret(&mut self.safe_mask_cache, safe_mask, true)
        } else {
            finish_ret(&mut self.safe_mask_cache, base_mask, false)
        }
    }

    /// Construct a deterministic Normal-condition finish sequence if `can_finish(state)` is true.
    pub fn find_finish_sequence(&mut self, state: &SimState) -> Option<Vec<Action>> {
        if state.progress >= self.target {
            return Some(Vec::new());
        }
        if !self.can_finish(state) {
            return None;
        }
        let mut seq = Vec::new();
        let mut cur = SimState {
            condition: Condition::Normal as u8,
            material_miracle_available: false,
            material_miracle_remaining_us: 0,
            ..*state
        };

        while cur.progress < self.target {
            let steps_left = self.ctx.max_steps - cur.step;
            if cur.durability <= 0 || steps_left <= 0 {
                return None;
            }
            let key = FinishKey::from_state(&cur);
            let mut chosen: Option<(Action, SimState)> = None;
            for act in Self::candidate_actions(key, cur.final_appraisal) {
                if act == Action::ImmaculateMend && cur.durability + 30 >= self.max_dur {
                    continue;
                }
                if !is_action_legal(&cur, &self.ctx, act, true) {
                    continue;
                }
                let ns = apply_action_outcome(&cur, &self.ctx, act, true);
                if ns.progress >= self.target {
                    chosen = Some((act, ns));
                    break;
                }
                if ns.durability <= 0 || steps_left - 1 <= 0 {
                    continue;
                }
                if self.can_finish(&ns) {
                    chosen = Some((act, ns));
                    break;
                }
            }
            let (act, nxt) = chosen?;
            seq.push(act);
            cur = nxt;
        }
        Some(seq)
    }
}
