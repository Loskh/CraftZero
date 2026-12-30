use craftzero_search::SearchTuning;
use serde::{Deserialize, Serialize};

/// `cz_create_json` options. Only `model` is required.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CreateOptions {
    /// Model weights (`.safetensors`).
    pub model: String,
    /// External `raphael_catalog.json` for `cz_lookup_json`. Needs the `catalog` feature.
    #[serde(default)]
    pub catalog: Option<String>,
    /// Raphael DP table cache. Ignored in table-free mode.
    #[serde(default)]
    pub cache_dir: Option<String>,
    #[serde(default = "default_cache_max_mb")]
    pub cache_max_mb: u64,
    /// Solver worker threads, 0 = all cores.
    #[serde(default = "default_threads")]
    pub threads: u32,
    /// Default simulation budget when a request leaves `sims` unset.
    #[serde(default = "default_sims")]
    pub sims: usize,
    /// Drop the Raphael DP tables. Unset follows the build's search preset.
    #[serde(default)]
    pub table_free: Option<bool>,
    /// Deterministic outcome budget per table-free probe.
    #[serde(default = "default_table_free_nodes")]
    pub table_free_nodes: u64,
    /// Per-decision simulation cap when the root prior is >= 0.85 and value >= 0.96.
    #[serde(default)]
    pub confident_budget: Option<usize>,
    /// Also apply `confident_budget` when the root p_success is at most this value.
    #[serde(default)]
    pub low_value_threshold: Option<f32>,
    /// Prior-collapse escape on uncertain roots (p_success < 0.75).
    #[serde(default)]
    pub uncertain_escape: bool,
    /// Count the visits of a reused search tree toward the simulation budget.
    #[serde(default)]
    pub reuse_counts_toward_budget: bool,
}

const fn default_cache_max_mb() -> u64 {
    2048
}
const fn default_threads() -> u32 {
    1
}
const fn default_sims() -> usize {
    512
}
const fn default_table_free_nodes() -> u64 {
    200_000
}

impl CreateOptions {
    #[must_use]
    pub const fn new(model: String) -> Self {
        Self {
            model,
            catalog: None,
            cache_dir: None,
            cache_max_mb: default_cache_max_mb(),
            threads: default_threads(),
            sims: default_sims(),
            table_free: None,
            table_free_nodes: default_table_free_nodes(),
            confident_budget: None,
            low_value_threshold: None,
            uncertain_escape: false,
            reuse_counts_toward_budget: false,
        }
    }

    /// Validate the options and return the build's search preset with the overrides applied.
    pub fn tuning(&self) -> Result<SearchTuning, String> {
        if self.threads > 256 {
            return Err("threads must be in 0..=256".into());
        }
        if !(1..=2048).contains(&self.sims) {
            return Err("sims must be in 1..=2048".into());
        }
        if !(1_000..=2_000_000).contains(&self.table_free_nodes) {
            return Err("table_free_nodes must be in 1000..=2000000".into());
        }
        if self.cache_max_mb == 0 {
            return Err("cache_max_mb must be positive".into());
        }
        let mut tuning = SearchTuning::for_serve();
        if let Some(cap) = self.confident_budget {
            tuning.confident_budget = Some(cap);
            tuning.confident_prior = 0.85;
            tuning.confident_value = 0.96;
        }
        if let Some(lo) = self.low_value_threshold {
            tuning.low_value_threshold = Some(lo);
        }
        if self.uncertain_escape {
            tuning.uncertain_root_threshold = Some(0.75);
            tuning.interior_prior_temp = Some(1.6);
            tuning.fpu_reduction = Some(0.05);
            tuning.gumbel_max_considered = Some(24);
        }
        tuning.reuse_counts_toward_budget = self.reuse_counts_toward_budget;
        tuning.validate().map_err(str::to_owned)?;
        Ok(tuning)
    }
}
