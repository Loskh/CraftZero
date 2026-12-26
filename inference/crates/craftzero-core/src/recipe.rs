use crate::constants::{Condition, HQ_TABLE, NUM_CONDITIONS, level_table};

/// Emulate JavaScript `Math.fround` (IEEE-754 single-precision rounding).
#[inline]
#[must_use]
pub const fn fround(x: f64) -> f64 {
    (x as f32) as f64
}

#[inline]
#[must_use]
pub fn hq_percent_from_quality(quality: i32, max_quality: i32) -> u8 {
    if max_quality <= 0 {
        return 100;
    }
    let q_pct = (quality.max(0) as f64 / max_quality as f64).min(1.0) * 100.0;
    if q_pct <= 0.0 {
        return 1;
    }
    if q_pct >= 100.0 {
        return 100;
    }
    HQ_TABLE[q_pct.floor() as usize]
}

#[inline]
#[must_use]
pub fn compute_base_progress(
    craftsmanship: i32,
    crafter_level: u8,
    rlvl: i32,
    progress_divider: i32,
    progress_modifier: i32,
) -> i32 {
    let base_value = (craftsmanship as f64 * 10.0) / progress_divider as f64 + 2.0;
    if (level_table(u32::from(crafter_level)) as i32) <= rlvl {
        let mod_v = if progress_modifier == 0 {
            100
        } else {
            progress_modifier
        };
        fround(base_value * mod_v as f64 * fround(0.01)).floor() as i32
    } else {
        base_value.floor() as i32
    }
}

#[inline]
#[must_use]
pub fn compute_base_quality(
    control: i32,
    crafter_level: u8,
    rlvl: i32,
    quality_divider: i32,
    quality_modifier: i32,
) -> i32 {
    let base_value = (control as f64 * 10.0) / quality_divider as f64 + 35.0;
    if (level_table(u32::from(crafter_level)) as i32) <= rlvl {
        let mod_v = if quality_modifier == 0 {
            100
        } else {
            quality_modifier
        };
        fround(base_value * mod_v as f64 * fround(0.01)).floor() as i32
    } else {
        base_value.floor() as i32
    }
}

#[must_use]
pub fn default_condition_probs(
    conditions_flag: u32,
    is_expert: bool,
    crafter_level: u8,
) -> [f64; NUM_CONDITIONS] {
    let good_chance = if crafter_level >= 63 { 0.25 } else { 0.20 };
    let mut weights = [0.0_f64; NUM_CONDITIONS];
    let mut non_normal_sum = 0.0_f64;

    for i in 1..NUM_CONDITIONS {
        if (conditions_flag & (1u32 << i)) == 0 {
            continue;
        }
        let rate = match Condition::from_u8(i as u8) {
            Some(Condition::Good) => {
                if is_expert {
                    0.12
                } else {
                    good_chance
                }
            }
            Some(Condition::Excellent) => {
                if is_expert {
                    0.0
                } else {
                    0.04
                }
            }
            Some(Condition::Poor) => 0.0,
            Some(Condition::Centered | Condition::Sturdy) => 0.15,
            Some(Condition::Pliant | Condition::Malleable | Condition::Primed) => 0.12,
            Some(Condition::GoodOmen | Condition::Robust) => 0.10,
            _ => 0.0,
        };
        weights[i] = rate;
        non_normal_sum += rate;
    }

    weights[0] = (1.0 - non_normal_sum).max(0.0);
    let mut total: f64 = weights.iter().sum();
    if total <= 0.0 {
        weights[0] = 1.0;
        total = 1.0;
    }
    for w in &mut weights {
        *w /= total;
    }
    weights
}

#[derive(Debug, Clone, PartialEq)]
pub struct RecipeSpec {
    pub name: String,
    pub rlvl: i32,
    pub progress: i32,
    pub quality: i32,
    pub durability: i32,
    pub progress_divider: i32,
    pub quality_divider: i32,
    pub progress_modifier: i32,
    pub quality_modifier: i32,
    pub conditions_flag: u32,
    pub is_expert: bool,
    pub condition_probs: [f64; NUM_CONDITIONS],
    pub stellar_steady_hand_charges: u8,
    pub job_level: u8,
    pub recipe_id: Option<u32>,
    pub force_normal: bool,
    pub condition_version: String,
    pub condition_source: String,
    pub condition_samples: Option<u32>,
    pub condition_note: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CrafterStats {
    pub craftsmanship: i32,
    pub control: i32,
    pub cp: i32,
    pub level: u8,
    pub specialist: bool,
    pub delineations: i32,
    pub manipulation: bool,
    pub splendorous_buff: bool,
}

impl Default for CrafterStats {
    fn default() -> Self {
        Self {
            craftsmanship: 5000,
            control: 4500,
            cp: 600,
            level: 100,
            specialist: false,
            delineations: 3,
            manipulation: true,
            splendorous_buff: false,
        }
    }
}

/// Hashable/Eq scenario cache key matching Python `SimContext` identity.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SimContextKey {
    pub craftsmanship: i32,
    pub control: i32,
    pub cp: i32,
    pub level: u8,
    pub specialist: bool,
    pub delineations: i32,
    pub recipe_id: Option<u32>,
    pub progress: i32,
    pub quality: i32,
    pub durability: i32,
    pub base_progress: i32,
    pub base_quality: i32,
    pub job_level: u8,
    pub is_expert: bool,
    pub conditions_flag: u32,
    pub condition_version: String,
    pub condition_probs_bits: [u64; NUM_CONDITIONS],
    pub force_normal: bool,
    pub decision_delay_us: u32,
    pub manipulation: bool,
    pub splendorous_buff: bool,
    pub stellar_steady_hand_charges: u8,
    pub starting_quality: i32,
    pub target_quality: i32,
    pub max_steps: i32,
}

#[derive(Debug, Clone)]
pub struct SimContext {
    pub recipe: RecipeSpec,
    pub stats: CrafterStats,
    pub base_progress: i32,
    pub base_quality: i32,
    pub active_conditions: Vec<(Condition, f64)>,
    pub max_steps: i32,
    pub starting_quality: i32,
    pub target_quality: i32,
    pub decision_delay_us: u32,
}

impl SimContext {
    #[must_use]
    pub fn create(
        mut recipe: RecipeSpec,
        stats: CrafterStats,
        starting_quality: i32,
        target_quality: Option<i32>,
        max_steps: i32,
    ) -> Self {
        let base_progress = compute_base_progress(
            stats.craftsmanship,
            stats.level,
            recipe.rlvl,
            recipe.progress_divider,
            recipe.progress_modifier,
        );
        let base_quality = compute_base_quality(
            stats.control,
            stats.level,
            recipe.rlvl,
            recipe.quality_divider,
            recipe.quality_modifier,
        );

        if !recipe.is_expert && stats.level < 63 {
            let def100 = default_condition_probs(recipe.conditions_flag, false, 100);
            if recipe.condition_probs == def100 {
                recipe.condition_probs =
                    default_condition_probs(recipe.conditions_flag, false, stats.level);
            }
        }

        let active_conditions: Vec<(Condition, f64)> = recipe
            .condition_probs
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| {
                if p > 1e-9 {
                    Condition::from_u8(i as u8).map(|c| (c, p))
                } else {
                    None
                }
            })
            .collect();

        let sq = starting_quality.clamp(0, recipe.quality);
        let tq = target_quality
            .map_or(recipe.quality, |t| t.clamp(0, recipe.quality));

        Self {
            recipe,
            stats,
            base_progress,
            base_quality,
            active_conditions,
            max_steps,
            starting_quality: sq,
            target_quality: tq,
            decision_delay_us: 400_000,
        }
    }

    #[must_use]
    pub fn key(&self) -> SimContextKey {
        let mut bits = [0u64; NUM_CONDITIONS];
        for (i, &p) in self.recipe.condition_probs.iter().enumerate() {
            bits[i] = p.to_bits();
        }
        SimContextKey {
            craftsmanship: self.stats.craftsmanship,
            control: self.stats.control,
            cp: self.stats.cp,
            level: self.stats.level,
            specialist: self.stats.specialist,
            delineations: self.stats.delineations,
            recipe_id: self.recipe.recipe_id,
            progress: self.recipe.progress,
            quality: self.recipe.quality,
            durability: self.recipe.durability,
            base_progress: self.base_progress,
            base_quality: self.base_quality,
            job_level: self.recipe.job_level,
            is_expert: self.recipe.is_expert,
            conditions_flag: self.recipe.conditions_flag,
            condition_version: self.recipe.condition_version.clone(),
            condition_probs_bits: bits,
            force_normal: self.recipe.force_normal,
            decision_delay_us: self.decision_delay_us,
            manipulation: self.stats.manipulation,
            splendorous_buff: self.stats.splendorous_buff,
            stellar_steady_hand_charges: self.recipe.stellar_steady_hand_charges,
            starting_quality: self.starting_quality,
            target_quality: self.target_quality,
            max_steps: self.max_steps,
        }
    }

    #[inline]
    #[must_use]
    pub fn target_reward(&self, state: &crate::state::SimState, step_penalty: f64) -> f64 {
        if !state.is_completed(self) || state.quality < self.target_quality {
            return 0.0;
        }
        (1.0 - step_penalty * state.step as f64).max(0.0)
    }
}
