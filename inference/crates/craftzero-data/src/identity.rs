use crate::{RaphaelCatalog, RecipeSignature};
use craftzero_core::{
    CrafterStats, RecipeInput, RecipeMatch, SimContext, build_resolved_context,
    constants::level_table,
};
use std::collections::BTreeSet;

impl From<&RecipeInput> for RecipeSignature {
    fn from(recipe: &RecipeInput) -> Self {
        RecipeSignature {
            job_level: recipe.job_level,
            is_expert: recipe.is_expert,
            conditions_flag: recipe.conditions_flag,
            durability: recipe.durability,
            progress: recipe.progress,
            quality: recipe.quality,
            progress_modifier: recipe.progress_modifier,
            quality_modifier: recipe.quality_modifier,
            progress_divider: recipe.progress_divider,
            quality_divider: recipe.quality_divider,
            stellar_steady_hand_charges: recipe.stellar_steady_hand_charges,
        }
    }
}

#[must_use]
pub fn identify(catalog: &RaphaelCatalog, recipe: &RecipeInput, crafter_level: u8) -> RecipeMatch {
    if let Some(info) = recipe.provided_identity() {
        return info;
    }
    let key = RecipeSignature::from(recipe);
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
    let rid = recipe.recipe_id.filter(|r| catalog.recipes.contains_key(r));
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
    (
        build_resolved_context(&m, recipe, stats, starting_quality, target_quality),
        m,
    )
}
