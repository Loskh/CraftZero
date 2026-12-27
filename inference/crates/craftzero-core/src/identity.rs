use crate::conditions::calibrated;
use crate::recipe::{CrafterStats, RecipeSpec, SimContext, default_condition_probs};

#[derive(Debug, Clone)]
pub struct RecipeInput {
    pub recipe_id: Option<u32>,
    pub is_expert: bool,
    pub is_cosmic: Option<bool>,
    pub job_level: u8,
    pub rlvl: Option<i32>,
    pub conditions_flag: u32,
    pub durability: i32,
    pub quality: i32,
    pub progress: i32,
    pub quality_modifier: i32,
    pub quality_divider: i32,
    pub progress_modifier: i32,
    pub progress_divider: i32,
    pub stellar_steady_hand_charges: u8,
}

#[derive(Debug, Clone)]
pub struct RecipeMatch {
    pub recipe_id: Option<u32>,
    pub rlvl: i32,
    pub source: &'static str,
    pub candidates: Vec<u32>,
    pub cosmic: bool,
}

impl RecipeInput {
    /// An explicit identity from the game takes precedence over a local snapshot.
    #[must_use]
    pub fn provided_identity(&self) -> Option<RecipeMatch> {
        Some(RecipeMatch {
            recipe_id: self.recipe_id,
            rlvl: self.rlvl.filter(|v| *v > 0)?,
            cosmic: self.is_cosmic?,
            source: "provided",
            candidates: vec![],
        })
    }
}

#[must_use]
pub fn build_resolved_context(
    m: &RecipeMatch,
    recipe: &RecipeInput,
    stats: CrafterStats,
    starting_quality: i32,
    target_quality: Option<i32>,
) -> SimContext {
    let raw_spec = RecipeSpec {
        name: match m.recipe_id {
            Some(rid) => format!("craftimizer_{rid}"),
            None => "craftimizer_None".to_string(),
        },
        rlvl: m.rlvl,
        progress: recipe.progress,
        quality: recipe.quality,
        durability: recipe.durability,
        progress_divider: recipe.progress_divider,
        quality_divider: recipe.quality_divider,
        progress_modifier: recipe.progress_modifier,
        quality_modifier: recipe.quality_modifier,
        conditions_flag: recipe.conditions_flag,
        is_expert: recipe.is_expert,
        condition_probs: default_condition_probs(recipe.conditions_flag, recipe.is_expert, 100),
        stellar_steady_hand_charges: recipe.stellar_steady_hand_charges,
        job_level: recipe.job_level,
        recipe_id: m.recipe_id,
        force_normal: false,
        condition_version: "legacy".to_string(),
        condition_source: "default".to_string(),
        condition_samples: None,
        condition_note: String::new(),
    };
    let cal_spec = calibrated(raw_spec, m.cosmic, stats.level);
    SimContext::create(cal_spec, stats, starting_quality, target_quality, 80)
}
