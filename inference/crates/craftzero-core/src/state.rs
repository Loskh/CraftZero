use crate::constants::Condition;
use crate::recipe::SimContext;

/// Flat, Copy, hashable simulation state (~48 bytes).
/// `material_miracle_remaining_us` stores remaining seconds as exact integer microseconds
/// (`0..=45_000_000`), matching Python `round(seconds, 6)` without float hashing hazards.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SimState {
    pub step: i32,
    pub progress: i32,
    pub quality: i32,
    pub durability: i32,
    pub cp: i32,
    pub condition: u8,

    pub inner_quiet: u8,
    pub muscle_memory: u8,
    pub waste_not: u8,
    pub veneration: u8,
    pub innovation: u8,
    pub great_strides: u8,
    pub manipulation: u8,
    pub final_appraisal: u8,
    pub stellar_steady_hand: u8,

    pub trained_perfection_active: bool,
    pub trained_perfection_used: bool,
    pub heart_and_soul_active: bool,
    pub heart_and_soul_used: bool,
    pub quick_innovation_used: bool,
    pub careful_obs_used: u8,
    pub stellar_steady_hand_charges: u8,
    pub expedience_active: bool,
    pub combo: u8,
    pub material_miracle_available: bool,
    pub material_miracle_remaining_us: u32,
}

impl Default for SimState {
    fn default() -> Self {
        Self {
            step: 0,
            progress: 0,
            quality: 0,
            durability: 70,
            cp: 600,
            condition: Condition::Normal as u8,
            inner_quiet: 0,
            muscle_memory: 0,
            waste_not: 0,
            veneration: 0,
            innovation: 0,
            great_strides: 0,
            manipulation: 0,
            final_appraisal: 0,
            stellar_steady_hand: 0,
            trained_perfection_active: false,
            trained_perfection_used: false,
            heart_and_soul_active: false,
            heart_and_soul_used: false,
            quick_innovation_used: false,
            careful_obs_used: 0,
            stellar_steady_hand_charges: 0,
            expedience_active: false,
            combo: 0,
            material_miracle_available: false,
            material_miracle_remaining_us: 0,
        }
    }
}

impl SimState {
    #[inline]
    #[must_use]
    pub fn initial(ctx: &SimContext) -> Self {
        Self {
            step: 0,
            progress: 0,
            quality: ctx.starting_quality,
            durability: ctx.recipe.durability,
            cp: ctx.stats.cp,
            condition: Condition::Normal as u8,
            stellar_steady_hand_charges: ctx.recipe.stellar_steady_hand_charges,
            ..Self::default()
        }
    }

    #[inline]
    #[must_use]
    pub const fn remaining_seconds(self) -> f64 {
        (self.material_miracle_remaining_us as f64) * 1e-6
    }

    #[inline]
    #[must_use]
    pub const fn is_completed(&self, ctx: &SimContext) -> bool {
        self.progress >= ctx.recipe.progress
    }

    #[inline]
    #[must_use]
    pub const fn is_failed(&self, ctx: &SimContext) -> bool {
        self.durability <= 0 && self.progress < ctx.recipe.progress
    }

    #[inline]
    #[must_use]
    pub const fn is_terminal(&self, ctx: &SimContext) -> bool {
        self.progress >= ctx.recipe.progress || self.durability <= 0
    }

    #[inline]
    #[must_use]
    pub const fn is_search_terminal(&self, ctx: &SimContext) -> bool {
        self.is_terminal(ctx) || self.step >= ctx.max_steps
    }

    #[inline]
    #[must_use]
    pub const fn delineations_used(&self) -> i32 {
        (self.heart_and_soul_used as i32)
            + (self.quick_innovation_used as i32)
            + (self.careful_obs_used as i32)
    }

    #[inline]
    #[must_use]
    pub const fn with_condition(mut self, cond: u8) -> Self {
        self.condition = cond;
        self
    }

    #[inline]
    #[must_use]
    pub fn seconds_to_us(seconds: f64) -> u32 {
        if seconds <= 0.0 || !seconds.is_finite() {
            0
        } else {
            (seconds * 1_000_000.0).round().clamp(0.0, 45_000_000.0) as u32
        }
    }
}
