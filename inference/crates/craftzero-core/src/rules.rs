use crate::conditions::MIRACLE_DIST;
use crate::constants::{ALL_ACTIONS, Action, ComboState, Condition, NUM_ACTIONS};
use crate::recipe::{SimContext, fround};
use crate::state::SimState;

#[inline]
#[must_use]
pub const fn action_base_cp_cost(state: &SimState, action: Action) -> i32 {
    if matches!(action, Action::StandardTouch) && state.combo == ComboState::BasicTouch as u8 {
        return 18;
    }
    if matches!(action, Action::AdvancedTouch)
        && (state.combo == ComboState::StandardTouch as u8
            || state.combo == ComboState::Observe as u8)
    {
        return 18;
    }
    match action {
        Action::BasicSynthesis
        | Action::RapidSynthesis
        | Action::HastyTouch
        | Action::DaringTouch
        | Action::TricksOfTheTrade
        | Action::TrainedPerfection
        | Action::HeartAndSoul
        | Action::CarefulObservation
        | Action::QuickInnovation
        | Action::StellarSteadyHand
        | Action::MaterialMiracle => 0,
        Action::FinalAppraisal => 1,
        Action::IntensiveSynthesis | Action::MuscleMemory | Action::Reflect => 6,
        Action::CarefulSynthesis | Action::Observe => 7,
        Action::Groundwork
        | Action::PrudentSynthesis
        | Action::BasicTouch
        | Action::PreciseTouch
        | Action::Veneration
        | Action::Innovation => 18,
        Action::ByregotsBlessing | Action::RefinedTouch => 24,
        Action::PrudentTouch => 25,
        Action::StandardTouch | Action::TrainedFinesse | Action::DelicateSynthesis | Action::GreatStrides => 32,
        Action::PreparatoryTouch => 40,
        Action::AdvancedTouch => 46,
        Action::WasteNot => 56,
        Action::MastersMend => 88,
        Action::Manipulation => 96,
        Action::WasteNot2 => 98,
        Action::ImmaculateMend => 112,
        Action::TrainedEye => 250,
    }
}

#[inline]
#[must_use]
pub const fn action_cp_cost(state: &SimState, action: Action) -> i32 {
    let base = action_base_cp_cost(state, action);
    if state.condition == Condition::Pliant as u8 {
        (base + 1) / 2
    } else {
        base
    }
}

#[inline]
#[must_use]
pub const fn action_base_durability_cost(action: Action) -> i32 {
    match action {
        Action::Groundwork | Action::PreparatoryTouch => 20,
        Action::PrudentSynthesis | Action::PrudentTouch => 5,
        Action::BasicSynthesis
        | Action::CarefulSynthesis
        | Action::RapidSynthesis
        | Action::IntensiveSynthesis
        | Action::BasicTouch
        | Action::StandardTouch
        | Action::AdvancedTouch
        | Action::HastyTouch
        | Action::DaringTouch
        | Action::ByregotsBlessing
        | Action::PreciseTouch
        | Action::RefinedTouch
        | Action::DelicateSynthesis
        | Action::MuscleMemory
        | Action::Reflect => 10,
        _ => 0,
    }
}

#[inline]
#[must_use]
pub const fn action_durability_cost(state: &SimState, action: Action) -> i32 {
    let base = action_base_durability_cost(action);
    if base == 0 || state.trained_perfection_active {
        return 0;
    }
    let mut div = 1i32;
    if state.waste_not > 0 {
        div *= 2;
    }
    if state.condition == Condition::Sturdy as u8 || state.condition == Condition::Robust as u8 {
        div *= 2;
    }
    (base + div - 1) / div
}

#[inline]
#[must_use]
pub const fn action_success_rate(state: &SimState, action: Action) -> i32 {
    if matches!(
        action,
        Action::RapidSynthesis | Action::HastyTouch | Action::DaringTouch
    ) {
        if state.stellar_steady_hand > 0 {
            return 100;
        }
        let base = if matches!(action, Action::RapidSynthesis) {
            50
        } else {
            60
        };
        if state.condition == Condition::Centered as u8 {
            let boosted = base + 25;
            if boosted > 100 { 100 } else { boosted }
        } else {
            base
        }
    } else {
        100
    }
}

#[must_use]
pub const fn is_action_legal(
    state: &SimState,
    ctx: &SimContext,
    action: Action,
    prune_noop: bool,
) -> bool {
    if state.is_terminal(ctx) {
        return false;
    }
    if prune_noop && state.step >= ctx.max_steps {
        return false;
    }
    if ctx.stats.level < action.level_req() {
        return false;
    }
    if matches!(action, Action::MaterialMiracle) {
        return state.material_miracle_available;
    }
    if matches!(action, Action::Manipulation) && !ctx.stats.manipulation {
        return false;
    }
    if action_cp_cost(state, action) > state.cp {
        return false;
    }

    match action {
        Action::MuscleMemory | Action::Reflect => return state.step == 0,
        Action::TrainedEye => {
            if ctx.recipe.is_expert || state.step != 0 {
                return false;
            }
            if (ctx.stats.level as i32 - ctx.recipe.job_level as i32) < 10 {
                return false;
            }
            if prune_noop && state.quality >= ctx.recipe.quality {
                return false;
            }
            return true;
        }
        Action::PrudentSynthesis | Action::PrudentTouch => {
            if state.waste_not > 0 {
                return false;
            }
        }
        Action::IntensiveSynthesis | Action::PreciseTouch | Action::TricksOfTheTrade => {
            let ok = state.heart_and_soul_active
                || state.condition == Condition::Good as u8
                || state.condition == Condition::Excellent as u8;
            if !ok {
                return false;
            }
            if prune_noop
                && matches!(action, Action::TricksOfTheTrade)
                && state.cp >= ctx.stats.cp
            {
                return false;
            }
        }
        Action::DaringTouch => return state.expedience_active,
        Action::HastyTouch => {
            if state.expedience_active {
                return false;
            }
        }
        Action::ByregotsBlessing => {
            if state.inner_quiet < 1 {
                return false;
            }
            if prune_noop && state.quality >= ctx.recipe.quality {
                return false;
            }
        }
        Action::TrainedFinesse => {
            if state.inner_quiet != 10 {
                return false;
            }
            if prune_noop && state.quality >= ctx.recipe.quality {
                return false;
            }
        }
        Action::TrainedPerfection => return !state.trained_perfection_used,
        Action::HeartAndSoul => {
            if !ctx.stats.specialist || state.heart_and_soul_used {
                return false;
            }
            if state.delineations_used() >= ctx.stats.delineations {
                return false;
            }
            if prune_noop
                && (state.condition == Condition::Good as u8
                    || state.condition == Condition::Excellent as u8)
            {
                return false;
            }
        }
        Action::CarefulObservation => {
            if !ctx.stats.specialist
                || state.careful_obs_used >= 3
                || state.delineations_used() >= ctx.stats.delineations
            {
                return false;
            }
        }
        Action::QuickInnovation => {
            if !ctx.stats.specialist
                || state.quick_innovation_used
                || state.innovation > 0
                || state.delineations_used() >= ctx.stats.delineations
            {
                return false;
            }
        }
        Action::StellarSteadyHand => {
            if state.stellar_steady_hand_charges == 0 {
                return false;
            }
            if prune_noop && state.stellar_steady_hand >= 3 {
                return false;
            }
        }
        _ => {}
    }

    if prune_noop {
        match action {
            Action::MastersMend | Action::ImmaculateMend => {
                if state.durability >= ctx.recipe.durability {
                    return false;
                }
            }
            Action::FinalAppraisal => {
                if state.final_appraisal > 0 || state.progress == 0 {
                    return false;
                }
            }
            Action::WasteNot => {
                if state.waste_not >= 4 {
                    return false;
                }
            }
            Action::WasteNot2 => {
                if state.waste_not >= 8 {
                    return false;
                }
            }
            Action::Veneration => {
                if state.veneration >= 4 {
                    return false;
                }
            }
            Action::Innovation => {
                if state.innovation >= 4 {
                    return false;
                }
            }
            Action::GreatStrides => {
                if state.great_strides >= 3 {
                    return false;
                }
            }
            Action::Manipulation => {
                if state.manipulation >= 8 {
                    return false;
                }
            }
            Action::Observe => {
                if state.step >= ctx.max_steps - 1 {
                    return false;
                }
            }
            _ => {}
        }
    }

    true
}

#[inline]
#[must_use]
pub fn legal_action_mask(state: &SimState, ctx: &SimContext, prune_noop: bool) -> [bool; NUM_ACTIONS] {
    let mut mask = [false; NUM_ACTIONS];
    if state.is_terminal(ctx) || (prune_noop && state.step >= ctx.max_steps) {
        return mask;
    }
    for action in ALL_ACTIONS {
        if is_action_legal(state, ctx, action, prune_noop) {
            mask[action as usize] = true;
        }
    }
    mask
}

#[inline]
#[must_use]
const fn progress_potency(state: &SimState, ctx: &SimContext, action: Action) -> i32 {
    let lv = ctx.stats.level;
    match action {
        Action::BasicSynthesis => {
            if lv >= 31 {
                120
            } else {
                100
            }
        }
        Action::CarefulSynthesis => {
            if lv >= 82 {
                180
            } else {
                150
            }
        }
        Action::RapidSynthesis => {
            if lv >= 63 {
                500
            } else {
                250
            }
        }
        Action::Groundwork => {
            let base = if lv >= 86 { 360 } else { 300 };
            let dur_cost = action_durability_cost(state, action);
            if state.trained_perfection_active || state.durability >= dur_cost {
                base
            } else {
                base / 2
            }
        }
        Action::PrudentSynthesis => 180,
        Action::IntensiveSynthesis => 400,
        Action::MuscleMemory => 300,
        Action::DelicateSynthesis => {
            if lv >= 94 {
                150
            } else {
                100
            }
        }
        _ => 0,
    }
}

#[inline]
#[must_use]
const fn quality_potency(state: &SimState, action: Action) -> i32 {
    match action {
        Action::BasicTouch
        | Action::HastyTouch
        | Action::PrudentTouch
        | Action::TrainedFinesse
        | Action::RefinedTouch
        | Action::DelicateSynthesis => 100,
        Action::StandardTouch => 125,
        Action::AdvancedTouch | Action::DaringTouch | Action::PreciseTouch => 150,
        Action::ByregotsBlessing => {
            let p = 100 + (state.inner_quiet as i32) * 20;
            if p > 300 { 300 } else { p }
        }
        Action::PreparatoryTouch => 200,
        Action::Reflect => 300,
        _ => 0,
    }
}

#[inline]
#[must_use]
pub fn preview_progress_gain(state: &SimState, ctx: &SimContext, action: Action) -> i32 {
    let potency = progress_potency(state, ctx, action);
    if potency == 0 {
        return 0;
    }
    let mut buff_mod = 1.0_f64;
    if state.muscle_memory > 0 {
        buff_mod += 1.0;
    }
    if state.veneration > 0 {
        buff_mod += 0.5;
    }
    let cond_mod = if state.condition == Condition::Malleable as u8 {
        1.5
    } else {
        1.0
    };
    let efficiency = potency as f64 * buff_mod;
    ((ctx.base_progress as f64 * cond_mod * efficiency) / 100.0).floor() as i32
}

#[inline]
#[must_use]
pub fn preview_quality_gain(state: &SimState, ctx: &SimContext, action: Action) -> i32 {
    if matches!(action, Action::TrainedEye) {
        return (ctx.recipe.quality - state.quality).max(0);
    }
    let potency = quality_potency(state, action);
    if potency == 0 {
        return 0;
    }
    let cond_mod = match Condition::from_u8(state.condition) {
        Some(Condition::Excellent) => 4.0,
        Some(Condition::Poor) => 0.5,
        Some(Condition::Good) => {
            if ctx.stats.splendorous_buff {
                1.75
            } else {
                1.5
            }
        }
        _ => 1.0,
    };
    let mut buff_mult = 1.0_f64;
    if state.great_strides > 0 {
        buff_mult += 1.0;
    }
    if state.innovation > 0 {
        buff_mult += 0.5;
    }
    let buff_mod = (buff_mult * (100.0 + (state.inner_quiet as f64) * 10.0)) / 100.0;
    let efficiency = fround(potency as f64 * buff_mod);
    ((ctx.base_quality as f64 * cond_mod * efficiency) / 100.0).floor() as i32
}

#[must_use]
pub fn apply_action_outcome(
    state: &SimState,
    ctx: &SimContext,
    action: Action,
    succeeded: bool,
) -> SimState {
    if matches!(action, Action::MaterialMiracle) {
        if !succeeded {
            return *state;
        }
        debug_assert!(state.material_miracle_available);
        let mut next = *state;
        next.material_miracle_available = false;
        next.material_miracle_remaining_us = 45_000_000;
        return next;
    }

    let mut prog = state.progress;
    let mut qual = state.quality;
    let mut dur = state.durability;
    let mut cp = state.cp;
    let cond = state.condition;

    let mut iq = state.inner_quiet;
    let mut mume = state.muscle_memory;
    let mut wn = state.waste_not;
    let mut ven = state.veneration;
    let mut inno = state.innovation;
    let mut gs = state.great_strides;
    let mut manip = state.manipulation;
    let mut fa = state.final_appraisal;
    let mut ssh = state.stellar_steady_hand;

    let mut tp_active = state.trained_perfection_active;
    let mut tp_used = state.trained_perfection_used;
    let mut hs_active = state.heart_and_soul_active;
    let mut hs_used = state.heart_and_soul_used;
    let mut qi_used = state.quick_innovation_used;
    let mut co_used = state.careful_obs_used;
    let mut ssh_charges = state.stellar_steady_hand_charges;
    let mut expedience = state.expedience_active;
    let mut combo = ComboState::None as u8;

    let mut mume_applied = false;
    let mut wn_applied = false;
    let mut ven_applied = false;
    let mut inno_applied = false;
    let mut gs_applied = false;
    let mut manip_applied = false;
    let mut fa_applied = false;
    let mut ssh_applied = false;
    let mut expedience_applied = false;

    let primed_bonus = if cond == Condition::Primed as u8 { 2u8 } else { 0u8 };

    if succeeded {
        if action.is_progress() || matches!(action, Action::DelicateSynthesis) {
            prog += preview_progress_gain(state, ctx, action);
            if mume > 0 {
                mume = 0;
            }
            if fa > 0 && prog >= ctx.recipe.progress {
                prog = prog.min(ctx.recipe.progress - 1);
                fa = 0;
            }
        }

        if matches!(action, Action::TrainedEye) {
            qual = qual.max(ctx.recipe.quality);
        } else if action.is_quality() || matches!(action, Action::DelicateSynthesis) {
            qual += preview_quality_gain(state, ctx, action);
            if gs > 0 {
                gs = 0;
            }
            match action {
                Action::ByregotsBlessing => iq = 0,
                Action::Reflect | Action::PreciseTouch | Action::PreparatoryTouch => {
                    iq = (iq + 2).min(10);
                }
                Action::RefinedTouch => {
                    let extra = u8::from(state.combo == ComboState::BasicTouch as u8);
                    iq = (iq + 1 + extra).min(10);
                }
                _ if ctx.stats.level >= 11 => {
                    iq = (iq + 1).min(10);
                }
                _ => {}
            }
            if matches!(action, Action::HastyTouch) && ctx.stats.level >= 96 {
                expedience = true;
                expedience_applied = true;
            }
        }

        match action {
            Action::MuscleMemory => {
                mume = 5 + primed_bonus;
                mume_applied = true;
            }
            Action::MastersMend => {
                dur = (dur + 30).min(ctx.recipe.durability);
            }
            Action::ImmaculateMend => {
                dur = ctx.recipe.durability;
            }
            Action::Manipulation => {
                manip = 8 + primed_bonus;
                manip_applied = true;
            }
            Action::TricksOfTheTrade => {
                cp = (cp + 20).min(ctx.stats.cp);
            }
            Action::WasteNot => {
                wn = 4 + primed_bonus;
                wn_applied = true;
            }
            Action::WasteNot2 => {
                wn = 8 + primed_bonus;
                wn_applied = true;
            }
            Action::Veneration => {
                ven = 4 + primed_bonus;
                ven_applied = true;
            }
            Action::Innovation => {
                inno = 4 + primed_bonus;
                inno_applied = true;
            }
            Action::GreatStrides => {
                gs = 3 + primed_bonus;
                gs_applied = true;
            }
            Action::FinalAppraisal => {
                fa = 5 + primed_bonus;
                fa_applied = true;
            }
            Action::TrainedPerfection => {
                tp_active = true;
                tp_used = true;
            }
            Action::HeartAndSoul => {
                hs_active = true;
                hs_used = true;
            }
            Action::CarefulObservation => {
                co_used = co_used.saturating_add(1);
            }
            Action::QuickInnovation => {
                inno = 1 + primed_bonus;
                qi_used = true;
                inno_applied = true;
            }
            Action::StellarSteadyHand => {
                ssh = 3 + primed_bonus;
                ssh_applied = true;
                ssh_charges = ssh_charges.saturating_sub(1);
            }
            Action::BasicTouch => combo = ComboState::BasicTouch as u8,
            Action::StandardTouch if state.combo == ComboState::BasicTouch as u8 => {
                combo = ComboState::StandardTouch as u8;
            }
            Action::Observe => combo = ComboState::Observe as u8,
            _ => {}
        }
    }

    let raw_dur_cost = action_durability_cost(state, action);
    if state.trained_perfection_active && action_base_durability_cost(action) > 0 {
        tp_active = false;
    } else {
        dur -= raw_dur_cost;
    }

    cp -= action_cp_cost(state, action);

    let reached_terminal = prog >= ctx.recipe.progress || dur <= 0;
    let skips_ticks = action.skips_buff_ticks();
    let skip_on_fail = !succeeded && action.skips_on_fail();

    if !reached_terminal && !skips_ticks && !skip_on_fail {
        if hs_active
            && cond != Condition::Good as u8
            && cond != Condition::Excellent as u8
            && matches!(
                action,
                Action::IntensiveSynthesis | Action::PreciseTouch | Action::TricksOfTheTrade
            )
        {
            hs_active = false;
        }

        if manip > 0 && !manip_applied {
            dur = (dur + 5).min(ctx.recipe.durability);
        }
        if mume > 0 && !mume_applied {
            mume -= 1;
        }
        if wn > 0 && !wn_applied {
            wn -= 1;
        }
        if ven > 0 && !ven_applied {
            ven -= 1;
        }
        if inno > 0 && !inno_applied {
            inno -= 1;
        }
        if gs > 0 && !gs_applied {
            gs -= 1;
        }
        if manip > 0 && !manip_applied {
            manip -= 1;
        }
        if fa > 0 && !fa_applied {
            fa -= 1;
        }
        if ssh > 0 && !ssh_applied {
            ssh -= 1;
        }
        if expedience && !expedience_applied {
            expedience = false;
        }
    }

    let new_step = if action.is_zero_step() {
        state.step
    } else {
        state.step + 1
    };

    let next_miracle_us = if state.material_miracle_remaining_us > 0 {
        let dec = action.duration_sec() * 1_000_000 + ctx.decision_delay_us;
        state.material_miracle_remaining_us.saturating_sub(dec)
    } else {
        0
    };

    SimState {
        step: new_step,
        progress: prog,
        quality: qual,
        durability: dur,
        cp,
        condition: state.condition,
        inner_quiet: iq,
        muscle_memory: mume,
        waste_not: wn,
        veneration: ven,
        innovation: inno,
        great_strides: gs,
        manipulation: manip,
        final_appraisal: fa,
        stellar_steady_hand: ssh,
        trained_perfection_active: tp_active,
        trained_perfection_used: tp_used,
        heart_and_soul_active: hs_active,
        heart_and_soul_used: hs_used,
        quick_innovation_used: qi_used,
        careful_obs_used: co_used,
        stellar_steady_hand_charges: ssh_charges,
        expedience_active: expedience,
        combo,
        material_miracle_available: state.material_miracle_available,
        material_miracle_remaining_us: next_miracle_us,
    }
}

/// Returns next condition distribution as `(Condition, probability)` pairs.
#[must_use]
pub fn next_condition_dist(
    prev_condition: u8,
    next_state: &SimState,
    ctx: &SimContext,
    action: Action,
    prev_miracle_us: Option<u32>,
) -> Vec<(Condition, f64)> {
    let prev = Condition::from_u8(prev_condition).unwrap_or(Condition::Normal);
    if next_state.is_terminal(ctx) || action.no_condition_roll() {
        return vec![(prev, 1.0)];
    }
    if matches!(action, Action::MaterialMiracle) {
        return if next_state.material_miracle_remaining_us > 0 {
            MIRACLE_DIST.to_vec()
        } else {
            vec![(prev, 1.0)]
        };
    }
    if let Some(rem) = prev_miracle_us {
        if rem > ctx.decision_delay_us {
            return MIRACLE_DIST.to_vec();
        }
    } else if next_state.material_miracle_remaining_us > 0 {
        return MIRACLE_DIST.to_vec();
    }

    match prev {
        Condition::Excellent => return vec![(Condition::Poor, 1.0)],
        Condition::GoodOmen => return vec![(Condition::Good, 1.0)],
        Condition::Robust => return vec![(Condition::Sturdy, 1.0)],
        Condition::Good | Condition::Poor if ctx.recipe.force_normal => {
            return vec![(Condition::Normal, 1.0)];
        }
        _ => {}
    }
    ctx.active_conditions.clone()
}

/// Compute merged stochastic outcome transitions `(probability, SimState)`.
#[must_use]
pub fn chance_outcomes(state: &SimState, ctx: &SimContext, action: Action) -> Vec<(f64, SimState)> {
    let succ_rate = action_success_rate(state, action);
    let branches: Vec<(f64, SimState)> = if succ_rate >= 100 {
        vec![(1.0, apply_action_outcome(state, ctx, action, true))]
    } else if succ_rate <= 0 {
        vec![(1.0, apply_action_outcome(state, ctx, action, false))]
    } else {
        let p = succ_rate as f64 / 100.0;
        vec![
            (p, apply_action_outcome(state, ctx, action, true)),
            (1.0 - p, apply_action_outcome(state, ctx, action, false)),
        ]
    };

    let mut merged: Vec<(SimState, f64)> = Vec::with_capacity(branches.len() * 8);
    for (p_branch, mid) in branches {
        let dist = next_condition_dist(
            state.condition,
            &mid,
            ctx,
            action,
            Some(state.material_miracle_remaining_us),
        );
        for (cond, p_cond) in dist {
            let ns = mid.with_condition(cond as u8);
            let prob = p_branch * p_cond;
            if let Some(entry) = merged.iter_mut().find(|(s, _)| *s == ns) {
                entry.1 += prob;
            } else {
                merged.push((ns, prob));
            }
        }
    }
    merged.into_iter().map(|(s, p)| (p, s)).collect()
}
