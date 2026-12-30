//! Observable crafting state shared by online training and inference.
//! No oracle, route, search statistic, recipe ID or future condition is an input.
use craftzero_core::{
    Action, SimContext, SimState, action_durability_cost, action_success_rate,
    preview_progress_gain, preview_quality_gain,
};

pub const POLICY_DIM: usize = 128;
pub const POLICY_SCHEMA: &str = "cz-policy-v1";
pub const POLICY_SCHEMA_V2: &str = "cz-policy-v2";

const PROGRESS: [Action; 8] = [
    Action::BasicSynthesis,
    Action::CarefulSynthesis,
    Action::RapidSynthesis,
    Action::Groundwork,
    Action::PrudentSynthesis,
    Action::IntensiveSynthesis,
    Action::DelicateSynthesis,
    Action::MuscleMemory,
];
const TOUCH: [Action; 13] = [
    Action::BasicTouch,
    Action::StandardTouch,
    Action::AdvancedTouch,
    Action::HastyTouch,
    Action::DaringTouch,
    Action::ByregotsBlessing,
    Action::PreciseTouch,
    Action::PrudentTouch,
    Action::PreparatoryTouch,
    Action::TrainedFinesse,
    Action::RefinedTouch,
    Action::DelicateSynthesis,
    Action::Reflect,
];

#[inline]
const fn bit(b: bool) -> f32 {
    b as u8 as f32
}

/// All threshold features are previews of a *successful* action. They are
/// evaluated even when the action is unavailable and never change legality.
#[must_use]
pub fn encode_policy(s: &SimState, c: &SimContext) -> [f32; POLICY_DIM] {
    let mut x = [0.; POLICY_DIM];
    let dp = c.recipe.progress - s.progress;
    let dq = (c.target_quality - s.quality).max(0);
    let p = dp as f32 / c.base_progress.max(1) as f32;
    let q = dq as f32 / c.base_quality.max(1) as f32;
    let cp = s.cp as f32;
    let dur = s.durability as f32;
    x[0] = (p / 25.).min(4.);
    x[1] = (q / 50.).min(4.);
    x[2] = dur / 80.;
    x[3] = cp / 700.;
    x[4] = (c.recipe.durability - s.durability) as f32 / 80.;
    x[5] = (c.stats.cp - s.cp) as f32 / 700.;
    x[6] = (p / 6.).min(1.);
    x[7] = (q / 12.).min(1.);
    x[8] = (cp / 120.).min(1.);
    x[9] = (dur / 20.).min(1.);
    x[10] = bit(dq == 0);
    x[11] = bit(s.step == 0);
    x[12] = s.inner_quiet as f32 / 10.;
    x[13] = bit(s.inner_quiet == 10);
    x[14] = bit(s.inner_quiet == 0);
    // The deployment limit and the frozen benchmark can differ. Preserve
    // the exact old input at 80 and keep longer horizons in the same range.
    x[15] = (c.max_steps - s.step).max(0) as f32 / c.max_steps.max(1) as f32;
    for (i, (turns, scale)) in [
        (s.muscle_memory, 5.),
        (s.veneration, 4.),
        (s.innovation, 4.),
        (s.great_strides, 3.),
        (s.waste_not, 8.),
        (s.manipulation, 8.),
        (s.stellar_steady_hand, 3.),
        (s.final_appraisal, 5.),
    ]
    .into_iter()
    .enumerate()
    {
        x[16 + i * 3] = bit(turns > 0);
        x[17 + i * 3] = turns as f32 / scale;
        x[18 + i * 3] = bit(turns == 1);
    }
    x[40] = bit(s.trained_perfection_active);
    x[41] =
        bit(!s.trained_perfection_used && c.stats.level >= Action::TrainedPerfection.level_req());
    x[42] = bit(s.heart_and_soul_active);
    let charges = if c.stats.specialist {
        (c.stats.delineations - s.delineations_used()).max(0)
    } else {
        0
    };
    x[43] = bit(!s.heart_and_soul_used && charges > 0);
    x[44] = bit(!s.quick_innovation_used && charges > 0);
    x[45] = charges.min(3 - i32::from(s.careful_obs_used)) as f32 / 3.;
    x[46] = s.stellar_steady_hand_charges as f32 / 3.;
    x[47] = bit(s.expedience_active);
    x[48] = bit(s.combo == 1);
    x[49] = bit(s.combo == 2 || s.combo == 3);
    x[50] = bit(s.material_miracle_available);
    x[51] = s.material_miracle_remaining_us as f32 / 45_000_000.;
    x[52] = bit(c.stats.manipulation && c.stats.level >= Action::Manipulation.level_req());
    x[53] = bit(c.stats.splendorous_buff);
    x[54] = bit(!c.recipe.is_expert
        && i32::from(c.stats.level) - i32::from(c.recipe.job_level) >= 10
        && c.stats.level >= Action::TrainedEye.level_req());
    x[55] = (100 - i32::from(c.stats.level)) as f32 / 50.;
    x[56] = bit(c.recipe.force_normal);
    x[57] = bit(c.recipe.is_expert);
    x[58] = action_success_rate(s, Action::RapidSynthesis) as f32 / 100.;
    x[59] = action_success_rate(s, Action::HastyTouch) as f32 / 100.;
    x[60 + s.condition as usize] = 1.;
    for (i, &prob) in c.recipe.condition_probs.iter().enumerate() {
        x[71 + i] = prob as f32 * 2.;
    }
    for (i, a) in PROGRESS.iter().enumerate() {
        let gain = preview_progress_gain(s, c, *a);
        x[82 + i] = bit(gain >= dp && s.final_appraisal == 0);
        x[90 + i] = ((dp - gain) as f32 / c.base_progress.max(1) as f32 / 4.).clamp(-1., 1.);
    }
    for (i, a) in TOUCH.iter().enumerate() {
        let gain = preview_quality_gain(s, c, *a);
        x[98 + i] = bit(gain >= dq && dq > 0);
    }
    for (i, a) in [
        Action::PrudentTouch,
        Action::BasicTouch,
        Action::PreparatoryTouch,
    ]
    .into_iter()
    .enumerate()
    {
        let cost = action_durability_cost(s, a);
        x[111 + i] = bit(cost >= s.durability);
        x[114 + i] = cost as f32 / 20.;
    }
    x[117] = bit(s.cp >= 7);
    x[118] = bit(s.cp >= 18);
    x[119] = bit(s.cp >= 32);
    x[120] = bit(s.cp >= 88);
    x[121] = bit(s.cp >= 112);
    x[122] = (cp / 35.).min(1.);
    x[123] = (s.durability - 10).clamp(-10, 10) as f32 / 10.;
    x[124] = bit(s.durability <= 5);
    x[125] = bit(s.durability <= 10);
    x[126] = bit(s.durability <= 20);
    x[127] = bit(s.durability == c.recipe.durability);
    x
}

/// Pure-MDP, strictly time-homogeneous state encoding for `cz-policy-v2`:
/// identical to `encode_policy` except:
/// - `x[15]` (`(max_steps - step) / max_steps`) is strictly zeroed (no artificial
///   horizon denominator; only rule-governing `x[11] = bit(step == 0)` remains);
/// - `x[57]` (`recipe.is_expert`) is strictly zeroed (no non-dynamics metadata;
///   `TrainedEye` legality at `x[54]`, `force_normal` at `x[56]`, and the
///   11-condition transition distribution at `x[71..82]` remain intact).
#[must_use]
pub fn encode_policy_v2(s: &SimState, c: &SimContext) -> [f32; POLICY_DIM] {
    let mut x = encode_policy(s, c);
    x[15] = 0.0;
    x[57] = 0.0;
    x
}

#[cfg(test)]
mod tests {
    use super::*;
    use craftzero_core::{CrafterStats, RecipeSpec};

    #[test]
    fn v2_is_time_homogeneous_and_zeroes_is_expert() {
        let mut condition_probs = [0.0; craftzero_core::NUM_CONDITIONS];
        condition_probs[0] = 0.75;
        condition_probs[4] = 0.25;
        let recipe = RecipeSpec {
            name: "test".into(),
            rlvl: 710,
            progress: 7000,
            quality: 12000,
            durability: 70,
            progress_divider: 170,
            quality_divider: 150,
            progress_modifier: 90,
            quality_modifier: 75,
            conditions_flag: 0b1111111,
            is_expert: true,
            condition_probs,
            stellar_steady_hand_charges: 0,
            job_level: 100,
            recipe_id: Some(1),
            force_normal: false,
            condition_version: String::new(),
            condition_source: String::new(),
            condition_samples: None,
            condition_note: String::new(),
        };
        let ctx80 = SimContext::create(recipe.clone(), CrafterStats::default(), 0, Some(5000), 80);
        let ctx128 = SimContext::create(recipe, CrafterStats::default(), 0, Some(5000), 128);
        let st0 = SimState::initial(&ctx128);
        let mut st5 = st0;
        st5.step = 5;
        let v1 = encode_policy(&st0, &ctx128);
        let v2_0 = encode_policy_v2(&st0, &ctx128);
        let v2_5_80 = encode_policy_v2(&st5, &ctx80);
        let v2_5_128 = encode_policy_v2(&st5, &ctx128);
        assert_eq!(v1[15], 1.0);
        assert_eq!(v1[57], 1.0);
        assert_eq!(v2_0[15], 0.0);
        assert_eq!(v2_0[57], 0.0);
        assert_eq!(v2_0[11], 1.0);
        assert_eq!(v2_5_128[11], 0.0);
        assert_eq!(v2_5_80, v2_5_128);
        assert_eq!(v2_0[75], v1[75]);
        assert_eq!(v2_0[54], v1[54]);
        assert_eq!(v2_0[56], v1[56]);
        for i in 0..POLICY_DIM {
            if i != 15 && i != 57 {
                assert_eq!(v1[i], v2_0[i], "unexpected diff at dim {i}");
            }
        }
    }
}
