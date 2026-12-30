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
    Action::Groundwork,
    Action::CarefulSynthesis,
    Action::BasicSynthesis,
    Action::PrudentSynthesis,
    Action::TrainedPerfection,
    Action::ImmaculateMend,
    Action::MastersMend,
    Action::Veneration,
    Action::WasteNot,
    Action::WasteNot2,
    Action::Manipulation,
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
    state: FinishKey,
    needed: i32,
    steps_left: i32,
    final_appraisal: u8,
    intensive: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SafeMaskCacheKey {
    state: CanFinishMemoKey,
    cond: u8,
    hs_active: bool,
    hs_used: bool,
    delineations_left: i32,
    expedience: bool,
    combo: u8,
    miracle_us: u32,
    mask_bits: u64,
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

struct ReachBound {
    cp: u16,
    progress: u32,
    steps: u32,
}

/// Normal-condition progress solver with step-aware reachability bounds.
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
    lb_pts: FxHashMap<(u16, u64), Vec<ReachBound>>,
    ub_pts: FxHashMap<(u16, u64), Vec<ReachBound>>,
}

impl CoreFinishSolver {
    #[must_use]
    pub fn new(
        max_cp: u16,
        max_durability: u16,
        max_progress: u16,
        base_progress: u16,
        job_level: u8,
        ssh_charges: u8,
    ) -> Self {
        Self::new_with_manipulation(
            max_cp,
            max_durability,
            max_progress,
            base_progress,
            job_level,
            ssh_charges,
            true,
        )
    }

    #[must_use]
    pub fn new_with_manipulation(
        max_cp: u16,
        max_durability: u16,
        _max_progress: u16,
        base_progress: u16,
        job_level: u8,
        ssh_charges: u8,
        allow_manipulation: bool,
    ) -> Self {
        let mut allowed = ActionMask::regular();
        if job_level < 65 || !allow_manipulation {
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
        if eff.heart_and_soul_active() {
            // One Intensive Synthesis at 400% with both progress buffs.
            extra += 10 * u32::from(self.settings.base_progress);
        }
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

    fn add_lb(&mut self, key: (u16, u64), cp: u16, progress: u32, steps: u32) {
        let pts = self.lb_pts.entry(key).or_default();
        pts.retain(|p| !(p.cp >= cp && p.progress <= progress && p.steps >= steps));
        pts.push(ReachBound {
            cp,
            progress,
            steps,
        });
    }

    fn add_ub(&mut self, key: (u16, u64), cp: u16, progress: u32, steps: u32) {
        let pts = self.ub_pts.entry(key).or_default();
        pts.retain(|p| !(p.cp <= cp && p.progress >= progress && p.steps <= steps));
        pts.push(ReachBound {
            cp,
            progress,
            steps,
        });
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
        self.reach_steps(dur, cp, eff, needed, u32::MAX).is_some()
    }

    pub fn can_reach_bounded(
        &mut self,
        dur: u16,
        cp: u16,
        eff: Effects,
        needed: u32,
        steps_left: u8,
    ) -> bool {
        self.reach_steps(dur, cp, eff, needed, u32::from(steps_left))
            .is_some()
    }

    // A successful line transfers to larger budgets. A failed search only rules out
    // states with at most the same CP and remaining steps.
    fn reach_steps(
        &mut self,
        dur: u16,
        cp: u16,
        eff: Effects,
        needed: u32,
        steps_left: u32,
    ) -> Option<u32> {
        if needed == 0 {
            return Some(0);
        }
        if dur == 0 || steps_left == 0 {
            return None;
        }
        let clean_eff = eff.strip_quality_effects();
        let key = (dur, clean_eff.into_bits());
        if let Some(hit) = self.lb_pts.get(&key).and_then(|pts| {
            pts.iter()
                .rev()
                .find(|p| p.cp <= cp && p.progress >= needed && p.steps <= steps_left)
        }) {
            return Some(hit.steps);
        }
        if self.ub_pts.get(&key).is_some_and(|pts| {
            pts.iter()
                .any(|p| p.cp >= cp && p.progress < needed && p.steps >= steps_left)
        }) || self.upper_bound_core(dur, cp, clean_eff) < needed
        {
            return None;
        }

        let st = SimulationState {
            cp,
            durability: dur,
            progress: 0,
            quality: 0,
            unreliable_quality: 0,
            effects: clean_eff,
        };
        let try_action = |solver: &mut Self, action: RAction| -> Option<u32> {
            if solver.should_prune_noop(dur, clean_eff, action) {
                return None;
            }
            let ns = st
                .use_action(action, RCondition::Normal, &solver.settings)
                .ok()?;
            let gain = u32::from(ns.progress);
            if gain >= needed {
                solver.add_lb(key, cp, gain, 1);
                return Some(1);
            }
            let next_eff = ns.effects.with_combo(Combo::None);
            let steps = 1 + solver.reach_steps(
                ns.durability,
                ns.cp,
                next_eff,
                needed - gain,
                steps_left - 1,
            )?;
            solver.add_lb(key, cp, needed, steps);
            Some(steps)
        };

        if clean_eff.combo() == Combo::SynthesisBegin
            && let Some(steps) = try_action(self, RAction::MuscleMemory)
        {
            return Some(steps);
        }
        if clean_eff.stellar_steady_hand() > 0
            && let Some(steps) = try_action(self, RAction::RapidSynthesis)
        {
            return Some(steps);
        }
        if clean_eff.heart_and_soul_active()
            && let Some(steps) = try_action(self, RAction::IntensiveSynthesis)
        {
            return Some(steps);
        }
        let can_ssh =
            clean_eff.stellar_steady_hand_charges() > 0 && clean_eff.stellar_steady_hand() == 0;
        if can_ssh
            && dur <= 10
            && let Some(steps) = try_action(self, RAction::StellarSteadyHand)
        {
            return Some(steps);
        }

        let base_list = if dur <= 10 {
            &ORDERED_LOW_DUR_ACTIONS
        } else {
            &ORDERED_NORMAL_ACTIONS
        };
        for &action in base_list {
            if let Some(steps) = try_action(self, action) {
                return Some(steps);
            }
        }
        if can_ssh
            && dur > 10
            && let Some(steps) = try_action(self, RAction::StellarSteadyHand)
        {
            return Some(steps);
        }
        self.add_ub(key, cp, needed - 1, steps_left);
        None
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
        let key = FinishKey {
            dur: i32::from(durability),
            cp: i32::from(cp),
            muscle_memory,
            waste_not,
            veneration,
            manipulation,
            stellar_steady_hand,
            tp_active,
            tp_used,
            ssh_charges,
            step0: is_step_zero,
        };
        self.can_reach_key(key, needed_progress, u32::from(steps_left), false)
    }

    pub fn reach_steps_key(
        &mut self,
        key: FinishKey,
        needed: u16,
        steps_left: u32,
        intensive: bool,
    ) -> Option<u32> {
        let eff = Effects::new()
            .with_muscle_memory(key.muscle_memory.min(7))
            .with_waste_not(key.waste_not.min(15))
            .with_veneration(key.veneration.min(7))
            .with_manipulation(key.manipulation.min(15))
            .with_stellar_steady_hand(key.stellar_steady_hand.min(3))
            .with_stellar_steady_hand_charges(key.ssh_charges)
            .with_trained_perfection_active(key.tp_active)
            .with_trained_perfection_available(!key.tp_used)
            .with_heart_and_soul_active(intensive)
            .with_combo(if key.step0 {
                Combo::SynthesisBegin
            } else {
                Combo::None
            });
        self.reach_steps(
            key.dur.clamp(0, 65535) as u16,
            key.cp.clamp(0, 65535) as u16,
            eff,
            u32::from(needed),
            steps_left,
        )
    }

    pub fn can_reach_key(
        &mut self,
        key: FinishKey,
        needed: u16,
        steps_left: u32,
        intensive: bool,
    ) -> bool {
        self.reach_steps_key(key, needed, steps_left, intensive)
            .is_some()
    }
}

/// Progress feasibility, safe actions and deterministic Normal-condition finish sequences.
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
            Some(CoreFinishSolver::new_with_manipulation(
                ctx.stats.cp.clamp(0, 65535) as u16,
                ctx.recipe.durability.clamp(0, 65535) as u16,
                target.clamp(0, 65535) as u16,
                ctx.base_progress.clamp(0, 65535) as u16,
                ctx.stats.level,
                ctx.recipe.stellar_steady_hand_charges,
                ctx.stats.manipulation,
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

    fn candidate_actions(state: &SimState) -> Vec<Action> {
        let mut acts = Vec::with_capacity(16);
        if state.step == 0 {
            acts.push(Action::MuscleMemory);
        }
        if state.stellar_steady_hand > 0 {
            acts.push(Action::RapidSynthesis);
        }
        if state.stellar_steady_hand_charges > 0 && state.stellar_steady_hand == 0 {
            acts.push(Action::StellarSteadyHand);
        }
        if state.heart_and_soul_active {
            acts.push(Action::IntensiveSynthesis);
        }
        acts.extend_from_slice(&FINISH_BASE_ACTIONS);
        if state.final_appraisal > 0 {
            acts.push(Action::Observe);
        }
        if !state.heart_and_soul_active && !state.heart_and_soul_used {
            acts.push(Action::HeartAndSoul);
        }
        acts
    }

    #[inline]
    fn memo_key_with_steps(&self, state: &SimState, steps_left: i32) -> CanFinishMemoKey {
        // Heart and Soul costs no step or CP and only Intensive Synthesis consumes
        // it in the reduced Normal-condition action set.
        let intensive = state.cp >= 6
            && (state.heart_and_soul_active
                || is_action_legal(state, &self.ctx, Action::HeartAndSoul, false));
        CanFinishMemoKey {
            state: FinishKey::from_state(state),
            needed: self.target - state.progress,
            steps_left,
            final_appraisal: state.final_appraisal,
            intensive,
        }
    }

    #[inline]
    fn memo_key(&self, state: &SimState) -> CanFinishMemoKey {
        self.memo_key_with_steps(state, self.ctx.max_steps - state.step)
    }

    #[inline]
    fn can_use_core(&self, state: &SimState, needed: i32) -> bool {
        self.core.is_some()
            && state.final_appraisal == 0
            && (0..=65535).contains(&needed)
            && state.stellar_steady_hand <= 3
            && state.muscle_memory <= 7
            && state.waste_not <= 15
            && state.veneration <= 7
            && state.manipulation <= 15
    }

    pub fn can_finish_within(&mut self, state: &SimState, max_steps_left: i32) -> bool {
        if state.progress >= self.target {
            return true;
        }
        let steps_left = max_steps_left.min(self.ctx.max_steps - state.step);
        if state.durability <= 0 || steps_left <= 0 {
            return false;
        }
        let key = self.memo_key_with_steps(state, steps_left);
        if state.final_appraisal == 0 && self.p_basic > 0 {
            let basic_hits = key.steps_left.min((state.durability + 9) / 10);
            if basic_hits * self.p_basic >= key.needed {
                return true;
            }
        }
        if let Some(&cached) = self.can_finish_memo.get(&key) {
            return cached;
        }

        let answer = if self.can_use_core(state, key.needed) {
            self.core.as_mut().unwrap().can_reach_key(
                key.state,
                key.needed as u16,
                key.steps_left as u32,
                key.intensive,
            )
        } else if !key.intensive && self.upper_bound_key(key.state) < key.needed {
            false
        } else {
            let normal = state.with_condition(Condition::Normal as u8);
            Self::candidate_actions(&normal).into_iter().any(|act| {
                if act == Action::ImmaculateMend && normal.durability + 30 >= self.max_dur {
                    return false;
                }
                if !is_action_legal(&normal, &self.ctx, act, true) {
                    return false;
                }
                let next = apply_action_outcome(&normal, &self.ctx, act, true);
                let step_cost = i32::from(!act.is_zero_step());
                self.can_finish_within(&next, key.steps_left - step_cost)
            })
        };
        if self.can_finish_memo.len() < CAN_FINISH_MEMO_CAP {
            self.can_finish_memo.insert(key, answer);
        }
        answer
    }

    pub fn can_finish(&mut self, state: &SimState) -> bool {
        self.can_finish_within(state, self.ctx.max_steps - state.step)
    }

    fn min_finish_steps(&mut self, state: &SimState) -> Option<i32> {
        if state.progress >= self.target {
            return Some(0);
        }
        let steps_left = self.ctx.max_steps - state.step;
        if state.durability <= 0 || steps_left <= 0 {
            return None;
        }
        let key = self.memo_key_with_steps(state, steps_left);
        if self.can_use_core(state, key.needed) {
            let core = self.core.as_mut().unwrap();
            let mut hi = core.reach_steps_key(
                key.state,
                key.needed as u16,
                steps_left as u32,
                key.intensive,
            )? as i32;
            let mut lo = 1;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if let Some(s) = core.reach_steps_key(
                    key.state,
                    key.needed as u16,
                    mid as u32,
                    key.intensive,
                ) {
                    hi = (s as i32).min(mid);
                } else {
                    lo = mid + 1;
                }
            }
            return Some(hi);
        }
        if !self.can_finish(state) {
            return None;
        }
        (1..=steps_left).find(|&b| self.can_finish_within(state, b))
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
            state: self.memo_key(state),
            cond: state.condition,
            hs_active: state.heart_and_soul_active,
            hs_used: state.heart_and_soul_used,
            delineations_left: self.ctx.stats.delineations - state.delineations_used(),
            expedience: state.expedience_active,
            combo: state.combo,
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
                        step: state.step + 1,
                        heart_and_soul_used: true,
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
            let mut seen_branch: FxHashMap<CanFinishMemoKey, bool> = FxHashMap::default();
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
                    let bkey = self.memo_key(&nxt);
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

    /// Construct a minimum-step deterministic Normal-condition finish sequence if reachable.
    pub fn find_finish_sequence(&mut self, state: &SimState) -> Option<Vec<Action>> {
        if state.progress >= self.target {
            return Some(Vec::new());
        }
        let mut cur = SimState {
            condition: Condition::Normal as u8,
            material_miracle_available: false,
            material_miracle_remaining_us: 0,
            ..*state
        };
        if !cur.heart_and_soul_active && !cur.heart_and_soul_used {
            let no_hs = SimState {
                heart_and_soul_used: true,
                ..cur
            };
            if self.can_finish(&no_hs) {
                cur = no_hs;
            }
        }
        // Stellar Steady Hand charges last the whole mission, not one craft, while
        // CP comes back. Spend a charge only when no line without one finishes.
        if cur.stellar_steady_hand_charges > 0 {
            let no_ssh = SimState {
                stellar_steady_hand_charges: 0,
                ..cur
            };
            if self.can_finish(&no_ssh) {
                cur = no_ssh;
            }
        }
        let mut remaining = self.min_finish_steps(&cur)?;
        let mut seq = Vec::with_capacity(remaining as usize + 1);

        while cur.progress < self.target {
            if cur.durability <= 0 || cur.step >= self.ctx.max_steps || remaining <= 0 {
                return None;
            }
            let mut chosen: Option<(Action, SimState, i32)> = None;
            for act in Self::candidate_actions(&cur) {
                if act == Action::ImmaculateMend && cur.durability + 30 >= self.max_dur {
                    continue;
                }
                if !is_action_legal(&cur, &self.ctx, act, true) {
                    continue;
                }
                let ns = apply_action_outcome(&cur, &self.ctx, act, true);
                let step_cost = i32::from(!act.is_zero_step());
                if ns.progress >= self.target {
                    chosen = Some((act, ns, 0));
                    break;
                }
                if ns.durability <= 0 || ns.step >= self.ctx.max_steps || remaining <= step_cost {
                    continue;
                }
                let next_remaining = remaining - step_cost;
                if self.can_finish_within(&ns, next_remaining) {
                    chosen = Some((act, ns, next_remaining));
                    break;
                }
            }
            let (act, nxt, next_remaining) = chosen?;
            seq.push(act);
            cur = nxt;
            remaining = next_remaining;
        }
        Some(seq)
    }
}
