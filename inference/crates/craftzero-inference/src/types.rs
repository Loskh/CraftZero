use craftzero_engine::protocol::{
    AdviseRequest, AdviseResponse, ObservedActionInput, RecipePayload, StatePayload, StatsPayload,
};

#[repr(C)]
pub struct CzRecipe {
    pub recipe_id: u32,
    pub recipe_level: i32,
    pub conditions_flag: u32,
    pub max_progress: i32,
    pub max_quality: i32,
    pub max_durability: i32,
    pub progress_divider: i32,
    pub progress_modifier: i32,
    pub quality_divider: i32,
    pub quality_modifier: i32,
    pub job_level: u8,
    pub is_expert: u8,
    pub is_cosmic: u8,
    pub stellar_steady_hand_charges: u8,
}

#[repr(C)]
pub struct CzStats {
    pub craftsmanship: i32,
    pub control: i32,
    pub max_cp: i32,
    pub level: u8,
    pub manipulation: u8,
    pub splendorous_buff: u8,
    pub specialist: u8,
}

#[repr(C)]
pub struct CzState {
    pub step: i32,
    pub progress: i32,
    pub quality: i32,
    pub durability: i32,
    pub cp: i32,
    pub material_miracle_remaining_us: u32,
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
    pub trained_perfection_active: u8,
    pub trained_perfection_used: u8,
    pub heart_and_soul_active: u8,
    pub heart_and_soul_used: u8,
    pub quick_innovation_used: u8,
    pub careful_obs_used: u8,
    pub stellar_steady_hand_charges: u8,
    pub expedience_active: u8,
    pub combo: u8,
    pub material_miracle_available: u8,
}

#[repr(C)]
pub struct CzRequest {
    pub craft_id: u64,
    pub recipe: CzRecipe,
    pub stats: CzStats,
    pub state: CzState,
    pub starting_quality: i32,
    pub target_quality: i32,
    pub sims: u32,
    pub observed_action: i32,
    pub source: u32,
}

#[repr(C)]
pub struct CzAdvice {
    pub elapsed_ms: f64,
    pub action: i32,
    pub sims_executed: u32,
    pub terminal: u8,
    pub can_finish: u8,
    pub cache_hit: u8,
    pub reserved: [u8; 5],
}

impl From<AdviseResponse> for CzAdvice {
    fn from(r: AdviseResponse) -> Self {
        Self {
            elapsed_ms: r.elapsed_ms,
            action: r.action.map_or(-1, i32::from),
            sims_executed: r.sims_executed as u32,
            terminal: r.terminal.into(),
            can_finish: r.can_finish.into(),
            cache_hit: r.meta.is_some_and(|m| m.cache_hit).into(),
            reserved: [0; 5],
        }
    }
}

impl CzRequest {
    pub fn to_request(&self) -> Result<AdviseRequest, String> {
        let r = &self.recipe;
        let p = &self.stats;
        let s = &self.state;
        let source = match self.source {
            0 => "live",
            1 => "preview",
            2 => "prediction",
            _ => return Err("invalid state source".into()),
        };
        if self.target_quality < -1 {
            return Err("invalid target_quality".into());
        }
        let observed_action = match self.observed_action {
            -1 => None,
            0..=37 => Some(ObservedActionInput::Id(self.observed_action as u8)),
            _ => return Err("invalid observed_action".into()),
        };
        Ok(AdviseRequest {
            schema_version: Some(4),
            craft_id: Some(self.craft_id.to_string()),
            state_source: Some(source.into()),
            observed_action,
            action_count: None,
            observed_at: None,
            confirmed_at: None,
            starting_quality: self.starting_quality,
            target_quality: (self.target_quality != -1).then_some(self.target_quality),
            sims: (self.sims != 0).then_some(self.sims as usize),
            recipe: RecipePayload {
                recipe_id: (r.recipe_id != 0).then_some(r.recipe_id),
                rlvl: Some(r.recipe_level),
                conditions_flag: r.conditions_flag,
                progress: r.max_progress,
                quality: r.max_quality,
                durability: r.max_durability,
                progress_divider: r.progress_divider,
                progress_modifier: r.progress_modifier,
                quality_divider: r.quality_divider,
                quality_modifier: r.quality_modifier,
                job_level: r.job_level,
                is_expert: r.is_expert != 0,
                is_cosmic: Some(r.is_cosmic != 0),
                stellar_steady_hand_charges: r.stellar_steady_hand_charges,
            },
            stats: StatsPayload {
                craftsmanship: p.craftsmanship,
                control: p.control,
                cp: p.max_cp,
                level: p.level,
                specialist: p.specialist != 0,
                manipulation: p.manipulation != 0,
                splendorous_buff: p.splendorous_buff != 0,
            },
            state: StatePayload {
                step: s.step,
                progress: s.progress,
                quality: s.quality,
                durability: s.durability,
                cp: s.cp,
                condition: s.condition,
                inner_quiet: s.inner_quiet,
                muscle_memory: s.muscle_memory,
                waste_not: s.waste_not,
                veneration: s.veneration,
                innovation: s.innovation,
                great_strides: s.great_strides,
                manipulation: s.manipulation,
                final_appraisal: s.final_appraisal,
                stellar_steady_hand: s.stellar_steady_hand,
                trained_perfection_active: s.trained_perfection_active != 0,
                trained_perfection_used: s.trained_perfection_used != 0,
                heart_and_soul_active: s.heart_and_soul_active != 0,
                heart_and_soul_used: s.heart_and_soul_used != 0,
                quick_innovation_used: s.quick_innovation_used != 0,
                careful_obs_used: s.careful_obs_used,
                stellar_steady_hand_charges: s.stellar_steady_hand_charges,
                expedience_active: s.expedience_active != 0,
                combo: s.combo,
                material_miracle_available: s.material_miracle_available != 0,
                material_miracle_remaining_seconds: f64::from(s.material_miracle_remaining_us)
                    / 1_000_000.0,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_v1_layout() {
        assert_eq!(size_of::<CzRecipe>(), 44);
        assert_eq!(size_of::<CzStats>(), 16);
        assert_eq!(size_of::<CzState>(), 44);
        assert_eq!(size_of::<CzRequest>(), 136);
        assert_eq!(size_of::<CzAdvice>(), 24);
        assert_eq!(std::mem::offset_of!(CzRequest, starting_quality), 112);
    }
}
