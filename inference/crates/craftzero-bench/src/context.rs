use craftzero_core::{CrafterStats, NUM_CONDITIONS, RecipeSpec, SimContext};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
struct RecipeJson {
    name: String,
    rlvl: i32,
    progress: i32,
    quality: i32,
    durability: i32,
    progress_divider: i32,
    quality_divider: i32,
    progress_modifier: i32,
    quality_modifier: i32,
    conditions_flag: u32,
    is_expert: bool,
    condition_probs: Vec<f64>,
    stellar_steady_hand_charges: u8,
    job_level: u8,
    recipe_id: Option<u32>,
    #[serde(default)]
    force_normal: bool,
    #[serde(default)]
    condition_version: String,
    #[serde(default)]
    condition_source: String,
}

#[derive(Debug, Clone, Deserialize)]
struct StatsJson {
    craftsmanship: i32,
    control: i32,
    cp: i32,
    level: u8,
    specialist: bool,
    delineations: i32,
    manipulation: bool,
    splendorous_buff: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct CtxJson {
    recipe: RecipeJson,
    stats: StatsJson,
    starting_quality: i32,
    target_quality: i32,
    max_steps: i32,
    base_progress: i32,
    base_quality: i32,
}

impl CtxJson {
    pub(crate) fn to_sim_context(&self) -> SimContext {
        let mut probs = [0.0_f64; NUM_CONDITIONS];
        for (i, &p) in self
            .recipe
            .condition_probs
            .iter()
            .take(NUM_CONDITIONS)
            .enumerate()
        {
            probs[i] = p;
        }
        let spec = RecipeSpec {
            name: self.recipe.name.clone(),
            rlvl: self.recipe.rlvl,
            progress: self.recipe.progress,
            quality: self.recipe.quality,
            durability: self.recipe.durability,
            progress_divider: self.recipe.progress_divider,
            quality_divider: self.recipe.quality_divider,
            progress_modifier: self.recipe.progress_modifier,
            quality_modifier: self.recipe.quality_modifier,
            conditions_flag: self.recipe.conditions_flag,
            is_expert: self.recipe.is_expert,
            condition_probs: probs,
            stellar_steady_hand_charges: self.recipe.stellar_steady_hand_charges,
            job_level: self.recipe.job_level,
            recipe_id: self.recipe.recipe_id,
            force_normal: self.recipe.force_normal,
            condition_version: self.recipe.condition_version.clone(),
            condition_source: self.recipe.condition_source.clone(),
            condition_samples: None,
            condition_note: String::new(),
        };
        let stats = CrafterStats {
            craftsmanship: self.stats.craftsmanship,
            control: self.stats.control,
            cp: self.stats.cp,
            level: self.stats.level,
            specialist: self.stats.specialist,
            delineations: self.stats.delineations,
            manipulation: self.stats.manipulation,
            splendorous_buff: self.stats.splendorous_buff,
        };
        let mut ctx = SimContext::create(
            spec,
            stats,
            self.starting_quality,
            Some(self.target_quality),
            self.max_steps,
        );
        ctx.base_progress = self.base_progress;
        ctx.base_quality = self.base_quality;
        ctx
    }
}

pub(crate) fn sample_cond(r: f64, dist: &[(craftzero_core::Condition, f64)]) -> u8 {
    let mut acc = 0.0;
    for &(c, p) in dist {
        acc += p;
        if r < acc {
            return c as u8;
        }
    }
    dist.last().map_or(0, |&(c, _)| c as u8)
}
