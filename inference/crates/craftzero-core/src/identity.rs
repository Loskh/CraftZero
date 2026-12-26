use std::collections::BTreeSet;

use crate::catalog::{RaphaelCatalog, RecipeSignature};
use crate::conditions::calibrated;
use crate::constants::level_table;
use crate::recipe::{CrafterStats, RecipeSpec, SimContext, default_condition_probs};

#[derive(Debug, Clone)]
pub struct RecipeInput {
    pub recipe_id: Option<u32>,
    pub is_expert: bool,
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

impl RecipeInput {
    #[must_use]
    pub const fn signature(&self) -> RecipeSignature {
        RecipeSignature {
            job_level: self.job_level,
            is_expert: self.is_expert,
            conditions_flag: self.conditions_flag,
            durability: self.durability,
            progress: self.progress,
            quality: self.quality,
            progress_modifier: self.progress_modifier,
            quality_modifier: self.quality_modifier,
            progress_divider: self.progress_divider,
            quality_divider: self.quality_divider,
            stellar_steady_hand_charges: self.stellar_steady_hand_charges,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RecipeMatch {
    pub recipe_id: Option<u32>,
    pub rlvl: i32,
    pub source: &'static str,
    pub candidates: Vec<u32>,
    pub cosmic: bool,
}

#[must_use]
pub fn identify(catalog: &RaphaelCatalog, recipe: &RecipeInput, crafter_level: u8) -> RecipeMatch {
    let key = recipe.signature();
    if let Some(rid) = recipe.recipe_id
        && let Some(entry) = catalog.recipes.get(&rid)
        && let Some(spec) = catalog.to_recipe_spec(rid, crafter_level)
        && RecipeSignature::from_spec(&spec) == key
    {
        return RecipeMatch {
            recipe_id: Some(rid),
            rlvl: spec.rlvl,
            source: "id",
            candidates: vec![rid],
            cosmic: entry.is_cosmic,
        };
    }

    let matches: Vec<(u32, i32)> = catalog
        .lookup_sig(key, crafter_level)
        .into_iter()
        .filter(|&(_, r)| recipe.rlvl.is_none_or(|rep| rep == r))
        .collect();
    let ids: Vec<u32> = matches.iter().map(|&(i, _)| i).collect();
    let levels: BTreeSet<i32> = matches.iter().map(|&(_, r)| r).collect();
    let known_cosmic = recipe
        .recipe_id
        .and_then(|rid| catalog.recipes.get(&rid))
        .is_some_and(|e| e.is_cosmic);
    let all_cosmic = if ids.is_empty() {
        known_cosmic
    } else {
        ids.iter()
            .all(|rid| catalog.recipes.get(rid).is_some_and(|e| e.is_cosmic))
    };

    if let Some(rep_rlvl) = recipe.rlvl {
        let rid = recipe
            .recipe_id
            .or_else(|| if ids.len() == 1 { Some(ids[0]) } else { None });
        return RecipeMatch {
            recipe_id: rid,
            rlvl: rep_rlvl,
            source: "reported",
            candidates: ids,
            cosmic: all_cosmic,
        };
    }

    if levels.len() == 1 {
        let rlvl = *levels.iter().next().unwrap_or(&0);
        let is_unique = ids.len() == 1;
        return RecipeMatch {
            recipe_id: if is_unique { Some(ids[0]) } else { None },
            rlvl,
            source: if is_unique { "unique" } else { "equivalent" },
            candidates: ids,
            cosmic: all_cosmic,
        };
    }

    let guess = level_table(u32::from(recipe.job_level)) as i32;
    let rid = recipe
        .recipe_id
        .filter(|r| catalog.recipes.contains_key(r));
    RecipeMatch {
        recipe_id: rid,
        rlvl: guess,
        source: "unresolved",
        candidates: ids,
        cosmic: all_cosmic,
    }
}

#[must_use]
pub fn build_context(
    catalog: &RaphaelCatalog,
    recipe: &RecipeInput,
    stats: CrafterStats,
    starting_quality: i32,
    target_quality: Option<i32>,
) -> (SimContext, RecipeMatch) {
    let m = identify(catalog, recipe, stats.level);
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
    let ctx = SimContext::create(cal_spec, stats, starting_quality, target_quality, 80);
    (ctx, m)
}
