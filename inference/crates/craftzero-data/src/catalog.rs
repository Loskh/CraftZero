use std::collections::HashMap;
#[cfg(feature = "embedded")]
use std::io::Read;
use std::path::Path;
#[cfg(feature = "embedded")]
use std::sync::OnceLock;

#[cfg(feature = "embedded")]
use flate2::read::GzDecoder;
use rustc_hash::FxHashMap;
use serde::Deserialize;

use craftzero_core::recipe::RecipeSpec;

#[cfg(feature = "embedded")]
const EMBEDDED_CATALOG_GZ: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/catalog.gz"));

#[derive(Debug, Clone, Deserialize)]
pub struct CatalogRlvl {
    pub job_level: u8,
    pub max_progress: i32,
    pub max_quality: i32,
    pub max_durability: i32,
    pub progress_div: i32,
    pub quality_div: i32,
    pub progress_mod: i32,
    pub quality_mod: i32,
    #[serde(default = "default_conditions_flag")]
    pub conditions_flag: u32,
}

const fn default_conditions_flag() -> u32 {
    15
}

#[derive(Debug, Clone, Deserialize)]
pub struct CatalogRecipe {
    pub recipe_id: u32,
    pub job_id: u32,
    pub item_id: u32,
    pub max_level_scaling: u8,
    pub recipe_level: usize,
    pub progress_factor: i32,
    pub quality_factor: i32,
    pub durability_factor: i32,
    pub is_expert: bool,
    pub req_craftsmanship: i32,
    pub req_control: i32,
    #[serde(default)]
    pub stellar_steady_hand_charges: u8,
    #[serde(default)]
    pub is_cosmic: bool,
}

#[derive(Debug, Deserialize)]
struct RawCatalog {
    rlvls: Vec<CatalogRlvl>,
    level_adjust_table: Vec<usize>,
    recipes: Vec<CatalogRecipe>,
}

/// 11-field signature matching Python `identity.FIELDS`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RecipeSignature {
    pub job_level: u8,
    pub is_expert: bool,
    pub conditions_flag: u32,
    pub durability: i32,
    pub progress: i32,
    pub quality: i32,
    pub progress_modifier: i32,
    pub quality_modifier: i32,
    pub progress_divider: i32,
    pub quality_divider: i32,
    pub stellar_steady_hand_charges: u8,
}

impl RecipeSignature {
    #[must_use]
    pub const fn from_spec(r: &RecipeSpec) -> Self {
        Self {
            job_level: r.job_level,
            is_expert: r.is_expert,
            conditions_flag: r.conditions_flag,
            durability: r.durability,
            progress: r.progress,
            quality: r.quality,
            progress_modifier: r.progress_modifier,
            quality_modifier: r.quality_modifier,
            progress_divider: r.progress_divider,
            quality_divider: r.quality_divider,
            stellar_steady_hand_charges: r.stellar_steady_hand_charges,
        }
    }
}

pub struct RaphaelCatalog {
    pub rlvls: Vec<CatalogRlvl>,
    pub level_adjust_table: Vec<usize>,
    pub recipes: FxHashMap<u32, CatalogRecipe>,
    recipe_ids_sorted: Vec<u32>,
    sig_index_lv100: FxHashMap<RecipeSignature, Vec<(u32, i32)>>,
}

impl RaphaelCatalog {
    #[cfg(feature = "embedded")]
    pub fn load_embedded() -> Result<Self, String> {
        let mut dec = GzDecoder::new(EMBEDDED_CATALOG_GZ);
        let mut raw = String::with_capacity(4 * 1024 * 1024);
        dec.read_to_string(&mut raw)
            .map_err(|e| format!("Failed to decompress embedded catalog: {e}"))?;
        Self::from_json_str(&raw)
    }

    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read catalog at {}: {e}", path.display()))?;
        Self::from_json_str(&raw)
    }

    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let parsed: RawCatalog =
            serde_json::from_str(raw).map_err(|e| format!("Invalid catalog JSON: {e}"))?;
        let mut recipes =
            FxHashMap::with_capacity_and_hasher(parsed.recipes.len(), Default::default());
        let mut recipe_ids_sorted = Vec::with_capacity(parsed.recipes.len());
        for entry in parsed.recipes {
            recipe_ids_sorted.push(entry.recipe_id);
            recipes.insert(entry.recipe_id, entry);
        }
        recipe_ids_sorted.sort_unstable();

        let mut cat = Self {
            rlvls: parsed.rlvls,
            level_adjust_table: parsed.level_adjust_table,
            recipes,
            recipe_ids_sorted,
            sig_index_lv100: FxHashMap::default(),
        };
        cat.sig_index_lv100 = cat.build_sig_index(100);
        Ok(cat)
    }

    #[cfg(feature = "embedded")]
    #[must_use]
    pub fn global_embedded() -> &'static Self {
        static CAT: OnceLock<RaphaelCatalog> = OnceLock::new();
        CAT.get_or_init(|| Self::load_embedded().expect("embedded catalog must be valid"))
    }

    #[must_use]
    pub fn build_sig_index(&self, level: u8) -> FxHashMap<RecipeSignature, Vec<(u32, i32)>> {
        let mut groups: HashMap<RecipeSignature, Vec<(u32, i32)>> = HashMap::new();
        for &rid in &self.recipe_ids_sorted {
            if let Some(spec) = self.to_recipe_spec(rid, level) {
                groups
                    .entry(RecipeSignature::from_spec(&spec))
                    .or_default()
                    .push((rid, spec.rlvl));
            }
        }
        groups.into_iter().collect()
    }

    #[must_use]
    pub fn lookup_sig(&self, sig: RecipeSignature, level: u8) -> Vec<(u32, i32)> {
        if level == 100 {
            return self.sig_index_lv100.get(&sig).cloned().unwrap_or_default();
        }
        let mut out = Vec::new();
        for &rid in &self.recipe_ids_sorted {
            if let Some(spec) = self.to_recipe_spec(rid, level)
                && RecipeSignature::from_spec(&spec) == sig
            {
                out.push((rid, spec.rlvl));
            }
        }
        out
    }

    #[must_use]
    pub fn to_recipe_spec(&self, recipe_id: u32, crafter_level: u8) -> Option<RecipeSpec> {
        let entry = self.recipes.get(&recipe_id)?;
        let (rlvl_idx, max_dur) = if entry.max_level_scaling != 0 {
            let eff_lv = usize::from(entry.max_level_scaling.min(crafter_level));
            let rlvl_idx = *self.level_adjust_table.get(eff_lv)?;
            (rlvl_idx, 80)
        } else {
            let rlvl_idx = entry.recipe_level;
            let rec_rlvl = self.rlvls.get(rlvl_idx)?;
            (rlvl_idx, rec_rlvl.max_durability)
        };
        let rec_rlvl = self.rlvls.get(rlvl_idx)?;
        let progress = ((rec_rlvl.max_progress * entry.progress_factor) / 100).max(1);
        let quality = ((rec_rlvl.max_quality * entry.quality_factor) / 100).max(0);
        let durability = ((max_dur * entry.durability_factor) / 100).max(10);
        let probs = craftzero_core::recipe::default_condition_probs(
            rec_rlvl.conditions_flag,
            entry.is_expert,
            100,
        );
        Some(RecipeSpec {
            name: format!("raphael_{recipe_id}"),
            rlvl: rlvl_idx as i32,
            progress,
            quality,
            durability,
            progress_divider: rec_rlvl.progress_div,
            quality_divider: rec_rlvl.quality_div,
            progress_modifier: rec_rlvl.progress_mod,
            quality_modifier: rec_rlvl.quality_mod,
            conditions_flag: rec_rlvl.conditions_flag,
            is_expert: entry.is_expert,
            condition_probs: probs,
            stellar_steady_hand_charges: entry.stellar_steady_hand_charges,
            job_level: rec_rlvl.job_level,
            recipe_id: Some(recipe_id),
            force_normal: false,
            condition_version: "legacy".to_string(),
            condition_source: "default".to_string(),
            condition_samples: None,
            condition_note: String::new(),
        })
    }
}
