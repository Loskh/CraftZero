mod catalog;
mod identity;
pub use catalog::{CatalogRecipe, CatalogRlvl, RaphaelCatalog, RecipeSignature};
pub use identity::{build_context, identify};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize)]
pub struct RecipeLookupQuery {
    #[serde(default)]
    pub recipe_id: Option<u32>,
    #[serde(default)]
    pub item_id: Option<u32>,
    #[serde(default)]
    pub job_id: Option<u32>,
    #[serde(default)]
    pub durability: Option<i32>,
    #[serde(default)]
    pub progress: Option<i32>,
    #[serde(default)]
    pub quality: Option<i32>,
    #[serde(default)]
    pub level: Option<u8>,
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RecipeLookupItem {
    pub recipe_id: u32,
    pub job_id: u32,
    pub class_job_id: u32,
    pub item_id: u32,
    pub is_expert: bool,
    pub is_cosmic: bool,
    pub job_level: u8,
    pub rlvl: i32,
    pub conditions_flag: u32,
    pub durability: i32,
    pub progress: i32,
    pub quality: i32,
    pub progress_divider: i32,
    pub progress_modifier: i32,
    pub quality_divider: i32,
    pub quality_modifier: i32,
    pub stellar_steady_hand_charges: u8,
}

#[derive(Debug, Clone, Serialize)]
pub struct RecipeLookupResponse {
    pub matches: Vec<RecipeLookupItem>,
    pub total: usize,
}

pub fn lookup_recipes(
    catalog: &RaphaelCatalog,
    q: &RecipeLookupQuery,
) -> Result<RecipeLookupResponse, String> {
    if q.recipe_id.is_none()
        && q.item_id.is_none()
        && q.job_id.is_none()
        && q.durability.is_none()
        && q.progress.is_none()
        && q.quality.is_none()
    {
        return Err("at least one lookup filter is required".to_string());
    }

    let level = q.level.unwrap_or(100);
    let limit = q.limit.unwrap_or(20).clamp(1, 100);
    let norm_job = q
        .job_id
        .map(|j| if (8..=15).contains(&j) { j - 8 } else { j });

    let mut matches = Vec::new();
    let mut push_if_match = |entry: &CatalogRecipe| {
        if let Some(iid) = q.item_id
            && entry.item_id != iid
        {
            return;
        }
        if let Some(jid) = norm_job
            && entry.job_id != jid
        {
            return;
        }
        let Some(spec) = catalog.to_recipe_spec(entry.recipe_id, level) else {
            return;
        };
        if let Some(dur) = q.durability
            && spec.durability != dur
        {
            return;
        }
        if let Some(prog) = q.progress
            && spec.progress != prog
        {
            return;
        }
        if let Some(qual) = q.quality
            && spec.quality != qual
        {
            return;
        }
        matches.push(RecipeLookupItem {
            recipe_id: entry.recipe_id,
            job_id: entry.job_id,
            class_job_id: entry.job_id + 8,
            item_id: entry.item_id,
            is_expert: entry.is_expert,
            is_cosmic: entry.is_cosmic,
            job_level: spec.job_level,
            rlvl: spec.rlvl,
            conditions_flag: spec.conditions_flag,
            durability: spec.durability,
            progress: spec.progress,
            quality: spec.quality,
            progress_divider: spec.progress_divider,
            progress_modifier: spec.progress_modifier,
            quality_divider: spec.quality_divider,
            quality_modifier: spec.quality_modifier,
            stellar_steady_hand_charges: entry.stellar_steady_hand_charges,
        });
    };

    if let Some(rid) = q.recipe_id {
        if let Some(entry) = catalog.recipes.get(&rid) {
            push_if_match(entry);
        }
    } else {
        for entry in catalog.recipes.values() {
            push_if_match(entry);
        }
    }

    matches.sort_unstable_by(|a, b| {
        b.rlvl
            .cmp(&a.rlvl)
            .then_with(|| b.recipe_id.cmp(&a.recipe_id))
    });
    let total = matches.len();
    matches.truncate(limit);
    Ok(RecipeLookupResponse { matches, total })
}
