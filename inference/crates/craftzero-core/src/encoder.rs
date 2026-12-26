use crate::constants::{Action, ComboState, Condition, FEATURE_DIM, NUM_CONDITIONS};
use crate::recipe::SimContext;
use crate::rules::{is_action_legal, next_condition_dist, preview_progress_gain, preview_quality_gain};
use crate::state::SimState;

/// Strictly O(1) precomputed Raphael table lookup metrics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct O1LookupMetrics {
    pub can_finish: bool,
    pub quality_ub: i32,
    pub step_lb: i32,
    pub finish_progress_ub: f64,
}

#[inline]
const fn clamp(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

/// Canonical 131-dim (`cz-v4.1`, `kind=C`) feature encoder aligned bit-for-bit with Python.
#[must_use]
pub fn encode_state(
    state: &SimState,
    ctx: &SimContext,
    metrics: Option<O1LookupMetrics>,
) -> [f32; FEATURE_DIM] {
    let mut out = [0.0_f32; FEATURE_DIM];

    let max_prog = (ctx.recipe.progress as f64).max(1.0);
    let max_qual = (ctx.recipe.quality as f64).max(1.0);
    let max_dur = (ctx.recipe.durability as f64).max(1.0);
    let max_cp = (ctx.stats.cp as f64).max(1.0);
    let base_prog = (ctx.base_progress as f64).max(1.0);
    let base_qual = (ctx.base_quality as f64).max(1.0);

    let rem_prog = (max_prog - state.progress as f64).max(0.0);
    let rem_qual = (max_qual - state.quality as f64).max(0.0);

    // [0..14] Progress, quality, durability, CP & remaining-action scales
    out[0] = clamp(state.progress as f64 / max_prog, 0.0, 1.5) as f32;
    out[1] = clamp(rem_prog / max_prog, 0.0, 1.0) as f32;
    out[2] = clamp(rem_prog / (10.0 * base_prog), 0.0, 2.0) as f32;
    out[3] = clamp(state.quality as f64 / max_qual, 0.0, 1.5) as f32;
    out[4] = clamp(rem_qual / max_qual, 0.0, 1.0) as f32;
    out[5] = clamp(rem_qual / (10.0 * base_qual), 0.0, 3.0) as f32;
    out[6] = clamp(state.durability as f64 / max_dur, 0.0, 1.0) as f32;
    out[7] = clamp(state.durability as f64 / 80.0, 0.0, 1.2) as f32;
    out[8] = clamp(state.cp as f64 / max_cp, 0.0, 1.0) as f32;
    out[9] = clamp(state.cp as f64 / 800.0, 0.0, 1.2) as f32;
    out[10] = clamp(state.step as f64 / 60.0, 0.0, 1.5) as f32;
    out[11] = if state.step == 0 { 1.0 } else { 0.0 };
    out[12] = clamp(base_prog / max_prog, 0.0, 1.0) as f32;
    out[13] = clamp(base_qual / max_qual, 0.0, 1.0) as f32;

    // [14..22] Recipe, crafter & Material Miracle conditioning
    out[14] = clamp(max_dur / 80.0, 0.0, 1.5) as f32;
    out[15] = clamp(max_cp / 800.0, 0.0, 1.5) as f32;
    out[16] = (max_prog.ln_1p() / 10.0) as f32;
    out[17] = (max_qual.ln_1p() / 11.0) as f32;
    out[18] = if state.material_miracle_available { 1.0 } else { 0.0 };
    out[19] = if ctx.stats.specialist { 1.0 } else { 0.0 };
    out[20] = (state.remaining_seconds() / 45.0) as f32;
    out[21] = clamp(ctx.recipe.stellar_steady_hand_charges as f64 / 3.0, 0.0, 1.0) as f32;

    // [22..33] Current condition one-hot (11 dims)
    let cond_idx = state.condition as usize;
    if cond_idx < NUM_CONDITIONS {
        out[22 + cond_idx] = 1.0;
    }

    // [33..44] Base recipe condition probability distribution (11 dims)
    for (i, &p) in ctx.recipe.condition_probs.iter().enumerate() {
        out[33 + i] = p as f32;
    }

    // [44..70] Buff durations & flags (26 dims)
    out[44] = (state.inner_quiet as f64 / 10.0) as f32;
    out[45] = if state.inner_quiet == 10 { 1.0 } else { 0.0 };

    let timed_buffs = [
        (state.muscle_memory as f64, 7.0),
        (state.waste_not as f64, 10.0),
        (state.veneration as f64, 6.0),
        (state.innovation as f64, 6.0),
        (state.great_strides as f64, 5.0),
        (state.manipulation as f64, 10.0),
        (state.final_appraisal as f64, 7.0),
        (state.stellar_steady_hand as f64, 5.0),
    ];
    for (idx, (val, denom)) in timed_buffs.into_iter().enumerate() {
        out[46 + idx] = clamp(val / denom, 0.0, 1.2) as f32;
        out[54 + idx] = if val > 0.0 { 1.0 } else { 0.0 };
    }

    let delin_left = (ctx.stats.delineations - state.delineations_used()).max(0);
    let obs_left = (3 - state.careful_obs_used as i32).min(delin_left);
    out[62] = if state.trained_perfection_active { 1.0 } else { 0.0 };
    out[63] = if state.trained_perfection_used { 1.0 } else { 0.0 };
    out[64] = if state.heart_and_soul_active { 1.0 } else { 0.0 };
    out[65] = if state.heart_and_soul_used { 1.0 } else { 0.0 };
    out[66] = if state.quick_innovation_used { 1.0 } else { 0.0 };
    out[67] = clamp(obs_left as f64 / 3.0, 0.0, 1.0) as f32;
    out[68] = clamp(state.stellar_steady_hand_charges as f64 / 3.0, 0.0, 1.0) as f32;
    out[69] = if state.expedience_active { 1.0 } else { 0.0 };

    // [70..74] Combo state one-hot (4 dims)
    let combo_idx = ComboState::from_u8(state.combo) as usize;
    if combo_idx < 4 {
        out[70 + combo_idx] = 1.0;
    }

    // [74..88] Tactical derived features (14 dims)
    let eff_dur = state.durability as f64
        + state.manipulation as f64 * 5.0
        + if state.trained_perfection_active { 10.0 } else { 0.0 };
    out[74] = clamp(eff_dur / max_dur, 0.0, 2.0) as f32;
    out[75] = clamp(eff_dur / 80.0, 0.0, 2.0) as f32;

    let prog_mult = (1.0
        + if state.muscle_memory > 0 { 1.0 } else { 0.0 }
        + if state.veneration > 0 { 0.5 } else { 0.0 })
        * if state.condition == Condition::Malleable as u8 {
            1.5
        } else {
            1.0
        };
    let cond_q = match Condition::from_u8(state.condition) {
        Some(Condition::Good) => {
            if ctx.stats.splendorous_buff {
                1.75
            } else {
                1.5
            }
        }
        Some(Condition::Excellent) => 4.0,
        Some(Condition::Poor) => 0.5,
        _ => 1.0,
    };
    let qual_mult = (1.0
        + if state.great_strides > 0 { 1.0 } else { 0.0 }
        + if state.innovation > 0 { 0.5 } else { 0.0 })
        * (1.0 + 0.1 * state.inner_quiet as f64)
        * cond_q;
    out[76] = clamp(prog_mult / 3.75, 0.0, 1.5) as f32;
    out[77] = clamp(qual_mult / 10.0, 0.0, 2.0) as f32;

    let lv = ctx.stats.level;
    let safe_prog_pot = if lv >= 82 {
        1.8
    } else if lv >= 62 {
        1.5
    } else {
        1.2
    };
    let safe_cp_per_step = if lv >= 62 { 7.0 } else { 0.0 };
    let steps_safe_needed = if rem_prog > 0.0 {
        (rem_prog / (base_prog * safe_prog_pot).max(1.0)).ceil()
    } else {
        0.0
    };
    let est_dur_needed = steps_safe_needed * 10.0;
    let est_cp_needed = steps_safe_needed * safe_cp_per_step;
    out[78] = clamp((eff_dur - est_dur_needed) / max_dur, -1.0, 1.5) as f32;
    out[79] = clamp((state.cp as f64 - est_cp_needed) / max_cp, -1.0, 1.5) as f32;
    let one_shot_pot = if lv >= 86 {
        3.6
    } else if lv >= 72 {
        3.0
    } else {
        safe_prog_pot
    };
    let one_shot_prog = base_prog * one_shot_pot * prog_mult;
    out[80] = if rem_prog <= one_shot_prog { 1.0 } else { 0.0 };

    let c = Condition::from_u8(state.condition);
    out[81] = if matches!(c, Some(Condition::Pliant)) { 1.0 } else { 0.0 };
    out[82] = if matches!(c, Some(Condition::Sturdy | Condition::Robust)) { 1.0 } else { 0.0 };
    out[83] = if matches!(c, Some(Condition::Malleable)) { 1.0 } else { 0.0 };
    out[84] = if matches!(c, Some(Condition::Good | Condition::Excellent)) { 1.0 } else { 0.0 };
    out[85] = if matches!(c, Some(Condition::Centered)) { 1.0 } else { 0.0 };
    out[86] = if matches!(c, Some(Condition::Primed)) { 1.0 } else { 0.0 };
    out[87] = if matches!(c, Some(Condition::GoodOmen | Condition::Robust)) { 1.0 } else { 0.0 };

    // [88..92] Level, over-level & starting quality features (4 dims)
    out[88] = clamp(lv as f64 / 100.0, 0.0, 1.0) as f32;
    out[89] = clamp((lv as f64 - ctx.recipe.job_level as f64) / 50.0, -1.0, 1.0) as f32;
    out[90] = if is_action_legal(state, ctx, Action::TrainedEye, true) { 1.0 } else { 0.0 };
    out[91] = clamp(ctx.starting_quality as f64 / max_qual, 0.0, 1.0) as f32;

    // [92..99] Fixed constant slots matching exit44_soup weights (former MAX_HQ + collectable tiers)
    out[92] = 0.0;
    out[93] = 1.0;
    out[94] = 0.0;
    out[95] = 0.0;
    out[96] = 0.50;
    out[97] = 0.75;
    out[98] = 1.00;

    // [99..108] Exact single-step action preview gains relative to remaining max targets
    let rem_prog_denom = rem_prog.max(1.0);
    let rem_qual_denom = rem_qual.max(1.0);
    out[99] = clamp(preview_progress_gain(state, ctx, Action::BasicSynthesis) as f64 / rem_prog_denom, 0.0, 1.5) as f32;
    out[100] = clamp(preview_progress_gain(state, ctx, Action::CarefulSynthesis) as f64 / rem_prog_denom, 0.0, 1.5) as f32;
    out[101] = clamp(preview_progress_gain(state, ctx, Action::Groundwork) as f64 / rem_prog_denom, 0.0, 1.5) as f32;
    out[102] = clamp(preview_progress_gain(state, ctx, Action::RapidSynthesis) as f64 / rem_prog_denom, 0.0, 1.5) as f32;
    out[103] = clamp(preview_quality_gain(state, ctx, Action::BasicTouch) as f64 / rem_qual_denom, 0.0, 1.5) as f32;
    out[104] = clamp(preview_quality_gain(state, ctx, Action::PreparatoryTouch) as f64 / rem_qual_denom, 0.0, 1.5) as f32;
    out[105] = clamp(preview_quality_gain(state, ctx, Action::ByregotsBlessing) as f64 / rem_qual_denom, 0.0, 1.5) as f32;
    out[106] = clamp(preview_progress_gain(state, ctx, Action::DelicateSynthesis) as f64 / rem_prog_denom, 0.0, 1.5) as f32;
    out[107] = clamp(preview_quality_gain(state, ctx, Action::DelicateSynthesis) as f64 / rem_qual_denom, 0.0, 1.5) as f32;

    // [108..120] Target-quality & O(1) Raphael lookup features (12 dims)
    let tq = (ctx.target_quality as f64).max(1.0);
    out[108] = if metrics.is_some() { 1.0 } else { 0.0 };
    out[109] = if metrics.is_some_and(|m| m.can_finish) { 1.0 } else { 0.0 };
    out[110] = clamp(tq / max_qual, 0.0, 1.0) as f32;
    out[111] = clamp(state.quality as f64 / tq, 0.0, 1.5) as f32;
    out[112] = clamp((tq - state.quality as f64).max(0.0) / tq, 0.0, 1.0) as f32;
    if let Some(m) = metrics {
        let qub = m.quality_ub as f64;
        let slb = m.step_lb;
        let slb_valid = (0..255).contains(&slb);
        out[113] = clamp(qub / tq, 0.0, 1.5) as f32;
        out[114] = clamp((tq - qub) / tq, -0.5, 1.5) as f32;
        out[115] = clamp((tq - qub) / (10.0 * base_qual), -2.0, 3.0) as f32;
        out[116] = if m.can_finish && qub >= tq { 1.0 } else { 0.0 };
        out[117] = if slb_valid {
            clamp(slb as f64 / 40.0, 0.0, 1.5) as f32
        } else {
            1.5
        };
        out[118] = if slb_valid { 1.0 } else { 0.0 };
        out[119] = if rem_prog <= 0.0 {
            3.0
        } else {
            clamp(m.finish_progress_ub / rem_prog, 0.0, 3.0) as f32
        };
    } else {
        out[117] = 1.5;
    }

    // [120..131] Next-condition distribution after a reference normal rolling action
    for (k, p) in next_condition_dist(
        state.condition,
        state,
        ctx,
        Action::BasicTouch,
        Some(state.material_miracle_remaining_us),
    ) {
        out[120 + k as usize] = p as f32;
    }

    out
}
