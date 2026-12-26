use raphael_sim::*;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::{
    SolverException, SolverSettings,
    actions::{ActionCombo, FULL_SEARCH_ACTIONS, PROGRESS_ONLY_SEARCH_ACTIONS, use_action_combo},
    macros::internal_error,
};

#[derive(Debug, Default, Clone, Copy)]
struct Breakpoint {
    cp: u16,
    progress: u16,
}

#[derive(Default)]
struct CpProgressBreakpoints {
    /// List of CP breakpoints and the associated achievable Progress.
    /// Sorted in order of ascending CP.
    breakpoints: Vec<Breakpoint>,
    /// The maximum CP at which the state was solved.
    /// Querying the solution at a CP higher than this may give incorrect results.
    max_solved_cp: Option<u16>,
}

impl CpProgressBreakpoints {
    fn get_progress(&self, cp: u16) -> Option<u16> {
        if Some(cp) > self.max_solved_cp {
            return None;
        }
        let partition_idx = self.breakpoints.partition_point(|&v| v.cp <= cp);
        partition_idx
            .checked_sub(1)
            .map(|idx| self.breakpoints[idx].progress)
            .or(Some(0))
    }

    /// Add a new (CP, Progress) breakpoint.
    /// Breakpoints must be added with strictly increasing CP, otherwise `get_progress` may return wrong results.
    /// If the new breakpoint does not have strictly better Progress than the previous breakpoint, it is ignored.
    fn add_breakpoint(&mut self, cp: u16, progress: u16) {
        self.max_solved_cp = Some(cp);
        if self
            .breakpoints
            .last()
            .is_none_or(|last| last.progress < progress)
        {
            self.breakpoints.push(Breakpoint { cp, progress });
        }
    }
}

#[derive(Default, Debug, Clone, Copy)]
pub struct FinishSolverStats {
    pub states: usize,
    pub values: usize,
}

#[inline]
pub fn normalize_finish_effects(effects: Effects) -> Effects {
    let mut clean = effects.strip_quality_effects();
    if clean.combo() != Combo::SynthesisBegin {
        clean.set_combo(Combo::None);
    }
    clean
}

#[inline]
fn is_normal_precomputed_domain(state: &SimulationState, max_durability: u16) -> bool {
    state.durability >= 5
        && state.durability <= max_durability
        && state.durability % 5 == 0
        && state.effects.waste_not() <= 8
        && state.effects.manipulation() <= 8
        && state.effects.veneration() <= 4
        && state.effects.stellar_steady_hand() <= 3
        && !state.effects.heart_and_soul_active()
}

fn hit_progress(settings: &Settings, action: Action, ven: bool, hs_active: bool) -> u32 {
    let mut eff = Effects::new()
        .with_veneration(if ven { 4 } else { 0 })
        .with_stellar_steady_hand(if action == Action::RapidSynthesis { 3 } else { 0 })
        .with_stellar_steady_hand_charges(settings.stellar_steady_hand_charges)
        .with_heart_and_soul_active(hs_active)
        .with_heart_and_soul_available(hs_active)
        .with_combo(if action == Action::MuscleMemory {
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
    match st.use_action(action, Condition::Normal, settings) {
        Ok(ns) => u32::from(ns.progress),
        Err(_) => 0,
    }
}

#[derive(Default, Clone)]
pub struct LazyFinishCache {
    pub lb_pts: FxHashMap<(u16, u64), Vec<(u16, u32)>>,
    pub ub_pts: FxHashMap<(u16, u64), Vec<(u16, u32)>>,
}

impl LazyFinishCache {
    const MAX_KEYS: usize = 262_144;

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
            for &(c, v) in pts.iter() {
                if c >= cp && v < needed {
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    fn add_lb(&mut self, key: (u16, u64), cp: u16, val: u32) {
        if self.lb_pts.len() >= Self::MAX_KEYS && !self.lb_pts.contains_key(&key) {
            return;
        }
        let pts = self.lb_pts.entry(key).or_default();
        pts.retain(|&(c, v)| !(c >= cp && v <= val));
        pts.push((cp, val));
    }

    #[inline]
    fn add_ub(&mut self, key: (u16, u64), cp: u16, val: u32) {
        if self.ub_pts.len() >= Self::MAX_KEYS && !self.ub_pts.contains_key(&key) {
            return;
        }
        let pts = self.ub_pts.entry(key).or_default();
        if pts.iter().any(|&(c, v)| c >= cp && v <= val) {
            return;
        }
        pts.retain(|&(c, v)| !(c <= cp && v >= val));
        pts.push((cp, val));
    }

    fn merge_from(&mut self, other: LazyFinishCache) {
        for (key, pts) in other.lb_pts {
            for (cp, val) in pts {
                self.add_lb(key, cp, val);
            }
        }
        for (key, pts) in other.ub_pts {
            for (cp, val) in pts {
                self.add_ub(key, cp, val);
            }
        }
    }
}

struct LazyFinishModel {
    sim_settings: Settings,
    solver_settings: SolverSettings,
    max_durability: u16,
    p_mume: u32,
    lambdas: [f64; 4],
    rates_base: [f64; 4],
    rates_ssh: [f64; 4],
    rates_hs: [f64; 4],
    rates_ssh_hs: [f64; 4],
    vb_base: u32,
    vb_ssh: u32,
    vb_hs: u32,
    vb_ssh_hs: u32,
    mb_base: u32,
    mb_ssh: u32,
    mb_hs: u32,
    mb_ssh_hs: u32,
    hs_allowed: bool,
    tp_allowed: bool,
    master_mend_allowed: bool,
}

impl LazyFinishModel {
    fn new(settings: SolverSettings) -> Self {
        let mut sim_settings = settings.simulator_settings;
        sim_settings.max_progress = u16::MAX;
        sim_settings.max_quality = 0;
        sim_settings.adversarial = false;
        sim_settings.backload_progress = false;
        let solver_settings = SolverSettings {
            simulator_settings: sim_settings,
            ..settings
        };

        let p_basic = hit_progress(&sim_settings, Action::BasicSynthesis, false, false);
        let p_basic_ven = hit_progress(&sim_settings, Action::BasicSynthesis, true, false);
        let p_careful = hit_progress(&sim_settings, Action::CarefulSynthesis, false, false);
        let p_careful_ven = hit_progress(&sim_settings, Action::CarefulSynthesis, true, false);
        let p_gw = hit_progress(&sim_settings, Action::Groundwork, false, false);
        let p_gw_ven = hit_progress(&sim_settings, Action::Groundwork, true, false);
        let p_prud = hit_progress(&sim_settings, Action::PrudentSynthesis, false, false);
        let p_prud_ven = hit_progress(&sim_settings, Action::PrudentSynthesis, true, false);
        let p_delicate = hit_progress(&sim_settings, Action::DelicateSynthesis, false, false);
        let p_delicate_ven = hit_progress(&sim_settings, Action::DelicateSynthesis, true, false);
        let p_intensive = hit_progress(&sim_settings, Action::IntensiveSynthesis, false, true);
        let p_intensive_ven = hit_progress(&sim_settings, Action::IntensiveSynthesis, true, true);

        let mut ssh_settings = sim_settings;
        ssh_settings.stellar_steady_hand_charges = sim_settings.stellar_steady_hand_charges.max(1);
        let p_rapid = hit_progress(&ssh_settings, Action::RapidSynthesis, false, false);
        let p_rapid_ven = hit_progress(&ssh_settings, Action::RapidSynthesis, true, false);
        let p_mume = hit_progress(&sim_settings, Action::MuscleMemory, false, false);

        let max_durability = sim_settings.max_durability;
        let mend_rate = f64::from(max_durability.saturating_sub(1)) / 112.0;
        let master_mend_rate = 30.0 / 88.0;
        let wn2_rate = 80.0 / 98.0;
        let manip_rate = 40.0 / 96.0;
        let lam_min = mend_rate
            .max(master_mend_rate)
            .max(wn2_rate)
            .max(manip_rate);
        let lambdas = [lam_min, lam_min * 1.35, lam_min * 2.0, lam_min * 4.0];

        let max_rate = |lam: f64, allow_ssh: bool, allow_hs: bool| -> f64 {
            let mut cands = [
                (p_basic, 10.0_f64, 0.0_f64),
                (p_basic_ven, 10.0, 4.5),
                (p_careful, 10.0, 7.0),
                (p_careful_ven, 10.0, 11.5),
                (p_gw, 20.0, 18.0),
                (p_gw_ven, 20.0, 22.5),
                (p_prud, 5.0, 18.0),
                (p_prud_ven, 5.0, 22.5),
                (p_delicate, 10.0, 32.0),
                (p_delicate_ven, 10.0, 36.5),
                (0, 10.0, 0.0),
                (0, 10.0, 4.5),
                (0, 10.0, 6.0),
                (0, 10.0, 10.5),
            ];
            if allow_ssh {
                cands[10] = (p_rapid, 10.0, 0.0);
                cands[11] = (p_rapid_ven, 10.0, 4.5);
            }
            if allow_hs {
                cands[12] = (p_intensive, 10.0, 6.0);
                cands[13] = (p_intensive_ven, 10.0, 10.5);
            }
            let mut best = 0.0_f64;
            for &(p, d, c) in &cands {
                if p > 0 {
                    let r = (p as f64) / (d + lam * c);
                    if r > best {
                        best = r;
                    }
                }
            }
            best
        };

        let rates_base = [
            max_rate(lambdas[0], false, false),
            max_rate(lambdas[1], false, false),
            max_rate(lambdas[2], false, false),
            max_rate(lambdas[3], false, false),
        ];
        let rates_ssh = [
            max_rate(lambdas[0], true, false),
            max_rate(lambdas[1], true, false),
            max_rate(lambdas[2], true, false),
            max_rate(lambdas[3], true, false),
        ];
        let rates_hs = [
            max_rate(lambdas[0], false, true),
            max_rate(lambdas[1], false, true),
            max_rate(lambdas[2], false, true),
            max_rate(lambdas[3], false, true),
        ];
        let rates_ssh_hs = [
            max_rate(lambdas[0], true, true),
            max_rate(lambdas[1], true, true),
            max_rate(lambdas[2], true, true),
            max_rate(lambdas[3], true, true),
        ];

        let vb_base = p_gw_ven
            .saturating_sub(p_gw)
            .max(p_careful_ven.saturating_sub(p_careful))
            .max(p_prud_ven.saturating_sub(p_prud))
            .max(p_basic_ven.saturating_sub(p_basic))
            .max(p_delicate_ven.saturating_sub(p_delicate))
            + 1;
        let vb_ssh = vb_base.max(p_rapid_ven.saturating_sub(p_rapid) + 1);
        let vb_hs = vb_base.max(p_intensive_ven.saturating_sub(p_intensive) + 1);
        let vb_ssh_hs = vb_ssh.max(vb_hs);

        let mb_base = p_gw.max(p_careful).max(p_prud).max(p_basic).max(p_delicate) + 2;
        let mb_ssh = mb_base.max(p_rapid + 2);
        let mb_hs = mb_base.max(p_intensive + 2);
        let mb_ssh_hs = mb_ssh.max(mb_hs);

        Self {
            sim_settings,
            solver_settings,
            max_durability,
            p_mume,
            lambdas,
            rates_base,
            rates_ssh,
            rates_hs,
            rates_ssh_hs,
            vb_base,
            vb_ssh,
            vb_hs,
            vb_ssh_hs,
            mb_base,
            mb_ssh,
            mb_hs,
            mb_ssh_hs,
            hs_allowed: sim_settings.is_action_allowed::<HeartAndSoul>(),
            tp_allowed: sim_settings.is_action_allowed::<TrainedPerfection>(),
            master_mend_allowed: sim_settings.is_action_allowed::<MasterMend>(),
        }
    }

    #[inline]
    fn upper_bound(&self, dur: u16, cp: u16, eff: Effects) -> u32 {
        let allow_ssh = (eff.stellar_steady_hand() > 0 || eff.stellar_steady_hand_charges() > 0)
            && self.sim_settings.is_action_allowed::<StellarSteadyHand>()
            && self.sim_settings.is_action_allowed::<RapidSynthesis>();
        let allow_hs = eff.heart_and_soul_active()
            || (eff.heart_and_soul_available() && self.hs_allowed);
        let tp_avail = eff.trained_perfection_active()
            || (eff.trained_perfection_available() && self.tp_allowed);

        let d0 = f64::from(dur)
            + 5.0 * f64::from(eff.manipulation())
            + 10.0 * f64::from(eff.waste_not())
            + if tp_avail { 20.0 } else { 0.0 }
            + 10.0;
        let (vb, mb, rates) = match (allow_ssh, allow_hs) {
            (false, false) => (self.vb_base, self.mb_base, &self.rates_base),
            (true, false) => (self.vb_ssh, self.mb_ssh, &self.rates_ssh),
            (false, true) => (self.vb_hs, self.mb_hs, &self.rates_hs),
            (true, true) => (self.vb_ssh_hs, self.mb_ssh_hs, &self.rates_ssh_hs),
        };
        let mut extra = u32::from(eff.veneration()) * vb;
        if eff.combo() == Combo::SynthesisBegin {
            extra += self.p_mume + mb;
        } else if eff.muscle_memory() > 0 {
            extra += mb;
        }
        // Account for TricksOfTheTrade (+20 CP) via Heart and Soul.
        let cp_f = f64::from(cp) + if allow_hs { 20.0 } else { 0.0 };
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
    fn should_prune_noop(&self, dur: u16, eff: Effects, action: Action) -> bool {
        match action {
            Action::MasterMend => dur >= self.max_durability,
            Action::ImmaculateMend => {
                dur >= self.max_durability
                    || (self.master_mend_allowed && dur.saturating_add(30) >= self.max_durability)
            }
            Action::WasteNot => eff.waste_not() >= 4,
            Action::WasteNot2 => eff.waste_not() >= 8,
            Action::Veneration => eff.veneration() >= 4,
            Action::Manipulation => eff.manipulation() >= 8,
            Action::StellarSteadyHand => eff.stellar_steady_hand() >= 3,
            _ => false,
        }
    }

    fn can_reach(
        &self,
        precomputed: &FxHashMap<(u16, Effects), CpProgressBreakpoints>,
        primary_cache: Option<&LazyFinishCache>,
        local_cache: &mut LazyFinishCache,
        dur: u16,
        cp: u16,
        eff: Effects,
        needed: u32,
    ) -> bool {
        if needed == 0 {
            return true;
        }
        if dur == 0 {
            return false;
        }
        let clean_eff = normalize_finish_effects(eff);
        if let Some(breakpoints) = precomputed.get(&(dur, clean_eff))
            && let Some(max_add) = breakpoints.get_progress(cp)
        {
            return u32::from(max_add) >= needed;
        }

        let key = (dur, clean_eff.into_bits());
        if primary_cache.is_some_and(|c| c.check_lb(key, cp, needed))
            || local_cache.check_lb(key, cp, needed)
        {
            return true;
        }
        if primary_cache.is_some_and(|c| c.check_ub(key, cp, needed))
            || local_cache.check_ub(key, cp, needed)
        {
            return false;
        }
        if self.upper_bound(dur, cp, clean_eff) < needed {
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

        let try_combo = |local_cache: &mut LazyFinishCache, combo: ActionCombo| -> Option<bool> {
            if let ActionCombo::Single(act) = combo
                && self.should_prune_noop(dur, clean_eff, act)
            {
                return None;
            }
            let Ok(ns) = use_action_combo(&self.solver_settings, st, combo) else {
                return None;
            };
            let g = u32::from(ns.progress);
            if g >= needed {
                local_cache.add_lb(key, cp, g);
                return Some(true);
            }
            if ns.durability == 0 {
                return None;
            }
            if self.can_reach(
                precomputed,
                primary_cache,
                local_cache,
                ns.durability,
                ns.cp,
                ns.effects,
                needed - g,
            ) {
                local_cache.add_lb(key, cp, needed);
                return Some(true);
            }
            None
        };

        if clean_eff.combo() == Combo::SynthesisBegin
            && let Some(true) = try_combo(local_cache, ActionCombo::Single(Action::MuscleMemory))
        {
            return true;
        }
        if clean_eff.heart_and_soul_active()
            && let Some(true) =
                try_combo(local_cache, ActionCombo::Single(Action::IntensiveSynthesis))
        {
            return true;
        }
        if clean_eff.stellar_steady_hand() > 0
            && let Some(true) = try_combo(local_cache, ActionCombo::Single(Action::RapidSynthesis))
        {
            return true;
        }
        if clean_eff.stellar_steady_hand_charges() > 0
            && clean_eff.stellar_steady_hand() == 0
            && dur <= 10
            && let Some(true) =
                try_combo(local_cache, ActionCombo::Single(Action::StellarSteadyHand))
        {
            return true;
        }

        const ORDERED_NORMAL_ACTIONS: [Action; 11] = [
            Action::Groundwork,
            Action::CarefulSynthesis,
            Action::Veneration,
            Action::Manipulation,
            Action::ImmaculateMend,
            Action::WasteNot2,
            Action::PrudentSynthesis,
            Action::BasicSynthesis,
            Action::MasterMend,
            Action::WasteNot,
            Action::TrainedPerfection,
        ];
        const ORDERED_LOW_DUR_ACTIONS: [Action; 11] = [
            Action::TrainedPerfection,
            Action::ImmaculateMend,
            Action::MasterMend,
            Action::Manipulation,
            Action::PrudentSynthesis,
            Action::CarefulSynthesis,
            Action::BasicSynthesis,
            Action::Groundwork,
            Action::Veneration,
            Action::WasteNot2,
            Action::WasteNot,
        ];

        let base_list = if dur <= 10 {
            &ORDERED_LOW_DUR_ACTIONS
        } else {
            &ORDERED_NORMAL_ACTIONS
        };
        for &action in base_list {
            if let Some(true) = try_combo(local_cache, ActionCombo::Single(action)) {
                return true;
            }
        }

        if clean_eff.stellar_steady_hand_charges() > 0
            && clean_eff.stellar_steady_hand() == 0
            && dur > 10
            && let Some(true) =
                try_combo(local_cache, ActionCombo::Single(Action::StellarSteadyHand))
        {
            return true;
        }

        if !clean_eff.heart_and_soul_active()
            && clean_eff.heart_and_soul_available()
            && self.hs_allowed
        {
            if let Some(true) = try_combo(local_cache, ActionCombo::IntensiveSynthesis) {
                return true;
            }
            if cp < self.sim_settings.max_cp
                && let Some(true) = try_combo(local_cache, ActionCombo::TricksOfTheTrade)
            {
                return true;
            }
        }
        if clean_eff.heart_and_soul_active()
            && cp < self.sim_settings.max_cp
            && let Some(true) = try_combo(local_cache, ActionCombo::Single(Action::TricksOfTheTrade))
        {
            return true;
        }

        local_cache.add_ub(key, cp, needed - 1);
        false
    }
}

pub struct FinishSolver {
    settings: SolverSettings,
    solved_states: FxHashMap<(u16, Effects), CpProgressBreakpoints>,
    /// The amount of CP required to guarantee being able to get Progress to 100% from any Normal 5-multiple state.
    /// `None` if no such CP value exists.
    cp_for_guaranteed_finish: Option<u16>,
    lazy_model: LazyFinishModel,
    lazy_cache: LazyFinishCache,
}

pub struct FinishSolverShard<'main> {
    parent: &'main FinishSolver,
    local_cache: LazyFinishCache,
}

impl<'main> FinishSolverShard<'main> {
    pub fn can_finish(&mut self, state: &SimulationState) -> Result<bool, SolverException> {
        self.parent
            .can_finish_with_cache(state, Some(&self.parent.lazy_cache), &mut self.local_cache)
    }

    pub fn into_lazy_cache(self) -> LazyFinishCache {
        self.local_cache
    }
}

impl FinishSolver {
    pub fn new(settings: SolverSettings) -> Self {
        let lazy_model = LazyFinishModel::new(settings);
        Self {
            settings,
            solved_states: FxHashMap::default(),
            cp_for_guaranteed_finish: None,
            lazy_model,
            lazy_cache: LazyFinishCache::default(),
        }
    }

    pub fn create_shard(&self) -> FinishSolverShard<'_> {
        FinishSolverShard {
            parent: self,
            local_cache: LazyFinishCache::default(),
        }
    }

    pub fn extend_lazy_cache(&mut self, shard_cache: LazyFinishCache) {
        self.lazy_cache.merge_from(shard_cache);
    }

    pub fn can_finish_readonly(&self, state: &SimulationState) -> Option<bool> {
        if state.progress >= self.settings.max_progress() {
            return Some(true);
        }
        if state.durability == 0 {
            return Some(false);
        }
        if is_normal_precomputed_domain(state, self.settings.max_durability())
            && let Some(required_cp) = self.cp_for_guaranteed_finish
            && required_cp <= state.cp
        {
            return Some(true);
        }
        let clean_eff = normalize_finish_effects(state.effects);
        let key = (state.durability, clean_eff);
        if let Some(breakpoints) = self.solved_states.get(&key)
            && let Some(max_additional_progress) = breakpoints.get_progress(state.cp)
        {
            return Some(
                state.progress.saturating_add(max_additional_progress)
                    >= self.settings.max_progress(),
            );
        }
        let needed = u32::from(self.settings.max_progress() - state.progress);
        let lkey = (state.durability, clean_eff.into_bits());
        if self.lazy_cache.check_lb(lkey, state.cp, needed) {
            return Some(true);
        }
        if self.lazy_cache.check_ub(lkey, state.cp, needed) {
            return Some(false);
        }
        if self.lazy_model.upper_bound(state.durability, state.cp, clean_eff) < needed {
            return Some(false);
        }
        None
    }

    pub fn can_finish_mut(&mut self, state: &SimulationState) -> Result<bool, SolverException> {
        let mut cache = std::mem::take(&mut self.lazy_cache);
        let res = self.can_finish_with_cache(state, None, &mut cache);
        self.lazy_cache = cache;
        res
    }

    /// Calling this method before calling `FinishSolver::precompute` falls back cleanly to lazy solve.
    #[allow(dead_code)]
    pub fn can_finish(&self, state: &SimulationState) -> Result<bool, SolverException> {
        let mut temp_cache = LazyFinishCache::default();
        self.can_finish_with_cache(state, Some(&self.lazy_cache), &mut temp_cache)
    }

    fn can_finish_with_cache(
        &self,
        state: &SimulationState,
        primary_cache: Option<&LazyFinishCache>,
        local_cache: &mut LazyFinishCache,
    ) -> Result<bool, SolverException> {
        if state.progress >= self.settings.max_progress() {
            return Ok(true);
        }
        if state.durability == 0 {
            return Ok(false);
        }
        if is_normal_precomputed_domain(state, self.settings.max_durability())
            && let Some(required_cp) = self.cp_for_guaranteed_finish
            && required_cp <= state.cp
        {
            return Ok(true);
        }
        let clean_eff = normalize_finish_effects(state.effects);
        let key = (state.durability, clean_eff);
        if let Some(breakpoints) = self.solved_states.get(&key)
            && let Some(max_additional_progress) = breakpoints.get_progress(state.cp)
        {
            return Ok(
                state.progress.saturating_add(max_additional_progress)
                    >= self.settings.max_progress(),
            );
        }

        let needed = u32::from(self.settings.max_progress() - state.progress);
        Ok(self.lazy_model.can_reach(
            &self.solved_states,
            primary_cache,
            local_cache,
            state.durability,
            state.cp,
            clean_eff,
            needed,
        ))
    }

    pub fn precompute(&mut self) -> Result<(), SolverException> {
        let mut templates = generate_templates(&self.settings);
        while !templates.is_empty() {
            templates
                .par_iter_mut()
                .for_each(|template| self.solve_template(template));
            if !templates.iter().any(|t| t.current_max_progress.is_some()) {
                return Err(internal_error!(
                    "Infinite loop detected in FinishSolver precompute.",
                    self.settings
                ));
            }
            for template in &mut templates {
                if let Some(progress) = template.current_max_progress {
                    let key = (template.durability, template.effects);
                    let breakpoints = self.solved_states.entry(key).or_default();
                    breakpoints.add_breakpoint(template.current_cp, progress);
                    if progress >= self.settings.max_progress() {
                        breakpoints.max_solved_cp = Some(u16::MAX);
                    }
                    template.current_cp += 1;
                }
            }
            templates.retain(|template| {
                template.current_cp <= self.settings.max_cp()
                    && template.current_max_progress < Some(self.settings.max_progress())
            });
        }
        self.set_cp_for_guaranteed_finish();
        Ok(())
    }

    fn set_cp_for_guaranteed_finish(&mut self) {
        let mut required_cp = 0;
        for breakpoints in self.solved_states.values() {
            if let Some(breakpoint) = breakpoints.breakpoints.last()
                && breakpoint.progress >= self.settings.max_progress()
            {
                required_cp = required_cp.max(breakpoint.cp);
            } else {
                return;
            }
        }
        self.cp_for_guaranteed_finish = Some(required_cp);
    }

    fn solve_template(&self, template: &mut Template) {
        let state = SimulationState {
            cp: template.current_cp,
            durability: template.durability,
            progress: 0,
            quality: 0,
            unreliable_quality: 0,
            effects: template.effects,
        };
        let mut result = 0;
        for action in PROGRESS_ONLY_SEARCH_ACTIONS {
            if let Ok(child_state) = use_action_combo(&self.settings, state, action) {
                let key = (child_state.durability, child_state.effects);
                if child_state.is_final(&self.settings.simulator_settings) {
                    result = std::cmp::max(result, child_state.progress);
                } else if let Some(child_breakpoints) = self.solved_states.get(&key)
                    && let Some(child_progress) = child_breakpoints.get_progress(child_state.cp)
                {
                    result = result.max(child_state.progress.saturating_add(child_progress));
                } else {
                    return;
                }
            }
        }
        template.current_max_progress = Some(result);
    }

    pub fn save_cache<W: std::io::Write>(&self, w: &mut W) -> std::io::Result<()> {
        use crate::cache_io::*;
        let mut raw = Vec::with_capacity(self.solved_states.len() * 32 + 16);
        match self.cp_for_guaranteed_finish {
            None => raw.push(0),
            Some(v) => {
                raw.push(1);
                raw.extend_from_slice(&v.to_le_bytes());
            }
        }
        let len = u32::try_from(self.solved_states.len())
            .map_err(|_| invalid_data("finish states overflow"))?;
        put_varint(&mut raw, len);
        let mut entries: Vec<(&(u16, Effects), &CpProgressBreakpoints)> =
            self.solved_states.iter().collect();
        entries.sort_unstable_by_key(|&(&(dur, eff), _)| (dur, eff.into_bits()));
        for (&(dur, eff), entry) in entries {
            raw.extend_from_slice(&dur.to_le_bytes());
            raw.extend_from_slice(&eff.into_bits().to_le_bytes());
            match entry.max_solved_cp {
                None => raw.push(0),
                Some(v) => {
                    raw.push(1);
                    raw.extend_from_slice(&v.to_le_bytes());
                }
            }
            let blen = u32::try_from(entry.breakpoints.len())
                .map_err(|_| invalid_data("breakpoints overflow"))?;
            put_varint(&mut raw, blen);
            let mut last_cp = 0u16;
            let mut last_prog = 0u16;
            for bp in &entry.breakpoints {
                put_u16_fast(&mut raw, bp.cp.wrapping_sub(last_cp));
                put_u16_fast(&mut raw, bp.progress.wrapping_sub(last_prog));
                last_cp = bp.cp;
                last_prog = bp.progress;
            }
        }
        write_zstd_block(w, &raw)
    }

    pub fn load_cache<R: std::io::Read>(&mut self, r: &mut R) -> std::io::Result<()> {
        use crate::cache_io::*;
        let raw = read_zstd_block(r)?;
        let mut pos = 0usize;
        self.cp_for_guaranteed_finish = match get_u8_slice(&raw, &mut pos)? {
            0 => None,
            1 => Some(get_u16_slice(&raw, &mut pos)?),
            _ => return Err(invalid_data("invalid opt_u16 tag in finish cache")),
        };
        let len = get_varint(&raw, &mut pos)? as usize;
        if len > 5_000_000 {
            return Err(invalid_data("implausible finish states len"));
        }
        self.solved_states.clear();
        self.solved_states.reserve(len);
        for _ in 0..len {
            let dur = get_u16_slice(&raw, &mut pos)?;
            let eff = Effects::from_bits(get_u64_slice(&raw, &mut pos)?);
            let max_solved_cp = match get_u8_slice(&raw, &mut pos)? {
                0 => None,
                1 => Some(get_u16_slice(&raw, &mut pos)?),
                _ => return Err(invalid_data("invalid max_solved_cp tag in finish cache")),
            };
            let blen = get_varint(&raw, &mut pos)? as usize;
            if blen > 100_000 {
                return Err(invalid_data("implausible breakpoints len"));
            }
            let mut breakpoints = Vec::with_capacity(blen);
            let mut last_cp = 0u16;
            let mut last_prog = 0u16;
            for _ in 0..blen {
                last_cp = last_cp.wrapping_add(get_u16_fast(&raw, &mut pos)?);
                last_prog = last_prog.wrapping_add(get_u16_fast(&raw, &mut pos)?);
                breakpoints.push(Breakpoint {
                    cp: last_cp,
                    progress: last_prog,
                });
            }
            self.solved_states.insert(
                (dur, eff),
                CpProgressBreakpoints {
                    breakpoints,
                    max_solved_cp,
                },
            );
        }
        Ok(())
    }

    pub fn runtime_stats(&self) -> FinishSolverStats {
        FinishSolverStats {
            states: self.solved_states.len()
                + self
                    .lazy_cache
                    .lb_pts
                    .len()
                    .max(self.lazy_cache.ub_pts.len()),
            values: self
                .solved_states
                .values()
                .map(|breakpoints| breakpoints.breakpoints.len())
                .sum::<usize>()
                + self.lazy_cache.lb_pts.values().map(Vec::len).sum::<usize>()
                + self.lazy_cache.ub_pts.values().map(Vec::len).sum::<usize>(),
        }
    }
}

#[derive(Debug)]
struct Template {
    durability: u16,
    effects: Effects,
    current_cp: u16,
    current_max_progress: Option<u16>,
}

fn generate_templates(settings: &SolverSettings) -> Vec<Template> {
    let mut initial_state = SimulationState::new(&settings.simulator_settings);
    initial_state.cp = 1000;
    initial_state.effects = initial_state.effects.strip_quality_effects();
    let mut templates = FxHashSet::default();
    templates.insert((initial_state.durability, initial_state.effects));
    let mut stack = vec![initial_state];
    while let Some(mut state) = stack.pop() {
        state
            .effects
            .set_special_quality_state(SpecialQualityState::Normal);
        for action in FULL_SEARCH_ACTIONS {
            if let Ok(mut new_state) = use_action_combo(settings, state, action)
                && new_state.durability > 0
            {
                new_state.progress = 0;
                new_state.cp = 1000;
                new_state.effects = new_state.effects.strip_quality_effects();
                if templates.insert((new_state.durability, new_state.effects)) {
                    stack.push(new_state);
                }
            }
        }
    }
    templates
        .into_iter()
        .map(|(durability, effects)| Template {
            durability,
            effects,
            current_cp: 0,
            current_max_progress: None,
        })
        .collect()
}
