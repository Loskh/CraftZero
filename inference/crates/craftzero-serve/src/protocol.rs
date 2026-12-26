use std::collections::BTreeMap;

use craftzero_core::{ALL_ACTIONS, Action, Condition, CrafterStats, RecipeInput, SimState};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RecipePayload {
    #[serde(default)]
    pub recipe_id: Option<u32>,
    #[serde(default)]
    pub is_expert: bool,
    #[serde(default = "default_job_level")]
    pub job_level: u8,
    #[serde(default)]
    pub rlvl: Option<i32>,
    #[serde(default = "default_conditions_flag")]
    pub conditions_flag: u32,
    pub durability: i32,
    pub quality: i32,
    pub progress: i32,
    pub quality_modifier: i32,
    pub quality_divider: i32,
    pub progress_modifier: i32,
    pub progress_divider: i32,
    #[serde(default)]
    pub stellar_steady_hand_charges: u8,
}

const fn default_job_level() -> u8 {
    100
}
const fn default_conditions_flag() -> u32 {
    15
}
const fn default_true() -> bool {
    true
}
const fn default_durability() -> i32 {
    70
}
const fn default_cp() -> i32 {
    600
}

impl RecipePayload {
    #[must_use]
    pub fn to_input(&self) -> RecipeInput {
        RecipeInput {
            recipe_id: self.recipe_id,
            is_expert: self.is_expert,
            job_level: self.job_level,
            rlvl: self.rlvl,
            conditions_flag: self.conditions_flag,
            durability: self.durability,
            quality: self.quality,
            progress: self.progress,
            quality_modifier: self.quality_modifier,
            quality_divider: self.quality_divider,
            progress_modifier: self.progress_modifier,
            progress_divider: self.progress_divider,
            stellar_steady_hand_charges: self.stellar_steady_hand_charges,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct StatsPayload {
    pub craftsmanship: i32,
    pub control: i32,
    pub cp: i32,
    #[serde(default = "default_job_level")]
    pub level: u8,
    #[serde(default = "default_true")]
    pub manipulation: bool,
    #[serde(default)]
    pub splendorous_buff: bool,
    #[serde(default)]
    pub specialist: bool,
}

impl From<&StatsPayload> for CrafterStats {
    fn from(stats: &StatsPayload) -> Self {
        Self {
            craftsmanship: stats.craftsmanship,
            control: stats.control,
            cp: stats.cp,
            level: stats.level,
            specialist: stats.specialist,
            manipulation: stats.manipulation,
            splendorous_buff: stats.splendorous_buff,
            // Feature 67 uses the training default of three delineations for all crafters.
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct StatePayload {
    #[serde(default)]
    pub material_miracle_available: bool,
    #[serde(default)]
    pub material_miracle_remaining_seconds: f64,
    #[serde(default)]
    pub step: i32,
    #[serde(default)]
    pub progress: i32,
    #[serde(default)]
    pub quality: i32,
    #[serde(default = "default_durability")]
    pub durability: i32,
    #[serde(default = "default_cp")]
    pub cp: i32,
    #[serde(default)]
    pub condition: u8,
    #[serde(default)]
    pub inner_quiet: u8,
    #[serde(default)]
    pub muscle_memory: u8,
    #[serde(default)]
    pub waste_not: u8,
    #[serde(default)]
    pub veneration: u8,
    #[serde(default)]
    pub innovation: u8,
    #[serde(default)]
    pub great_strides: u8,
    #[serde(default)]
    pub manipulation: u8,
    #[serde(default)]
    pub final_appraisal: u8,
    #[serde(default)]
    pub stellar_steady_hand: u8,
    #[serde(default)]
    pub trained_perfection_active: bool,
    #[serde(default)]
    pub trained_perfection_used: bool,
    #[serde(default)]
    pub heart_and_soul_active: bool,
    #[serde(default)]
    pub heart_and_soul_used: bool,
    #[serde(default)]
    pub quick_innovation_used: bool,
    #[serde(default)]
    pub careful_obs_used: u8,
    #[serde(default)]
    pub stellar_steady_hand_charges: u8,
    #[serde(default)]
    pub expedience_active: bool,
    #[serde(default)]
    pub combo: u8,
}

impl StatePayload {
    #[must_use]
    pub fn to_sim_state(&self) -> SimState {
        SimState {
            step: self.step,
            progress: self.progress,
            quality: self.quality,
            durability: self.durability,
            cp: self.cp,
            condition: self.condition,
            inner_quiet: self.inner_quiet,
            muscle_memory: self.muscle_memory,
            waste_not: self.waste_not,
            veneration: self.veneration,
            innovation: self.innovation,
            great_strides: self.great_strides,
            manipulation: self.manipulation,
            final_appraisal: self.final_appraisal,
            stellar_steady_hand: self.stellar_steady_hand,
            trained_perfection_active: self.trained_perfection_active,
            trained_perfection_used: self.trained_perfection_used,
            heart_and_soul_active: self.heart_and_soul_active,
            heart_and_soul_used: self.heart_and_soul_used,
            quick_innovation_used: self.quick_innovation_used,
            careful_obs_used: self.careful_obs_used,
            stellar_steady_hand_charges: self.stellar_steady_hand_charges,
            expedience_active: self.expedience_active,
            combo: self.combo,
            material_miracle_available: self.material_miracle_available,
            material_miracle_remaining_us: SimState::seconds_to_us(
                self.material_miracle_remaining_seconds,
            ),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum ObservedActionInput {
    Id(u8),
    Name(String),
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AdviseRequest {
    #[serde(default)]
    pub schema_version: Option<i32>,
    #[serde(default)]
    pub craft_id: Option<String>,
    #[serde(default)]
    pub state_source: Option<String>,
    #[serde(default)]
    pub action_count: Option<i32>,
    #[serde(default)]
    pub observed_action: Option<ObservedActionInput>,
    #[serde(default)]
    pub observed_at: Option<String>,
    #[serde(default)]
    pub confirmed_at: Option<String>,
    pub recipe: RecipePayload,
    pub stats: StatsPayload,
    #[serde(default)]
    pub starting_quality: i32,
    #[serde(default)]
    pub target_quality: Option<i32>,
    pub state: StatePayload,
    #[serde(default)]
    pub sims: Option<usize>,
}

impl AdviseRequest {
    pub fn validate(&self) -> Result<(), String> {
        if let Some(sv) = self.schema_version
            && !(1..=4).contains(&sv)
        {
            return Err("schema_version must be in 1..=4".to_string());
        }
        if let Some(sv) = self.schema_version
            && sv != 1
            && sv != 4
        {
            return Err("Unsupported request schema".to_string());
        }
        if self.schema_version != Some(4) && self.state.material_miracle_available {
            return Err("Material Miracle requires v4 client action support".to_string());
        }
        if self.state.material_miracle_remaining_seconds < 0.0
            || self.state.material_miracle_remaining_seconds > 45.0
            || !self.state.material_miracle_remaining_seconds.is_finite()
        {
            return Err("material_miracle_remaining_seconds must be in [0, 45]".to_string());
        }
        if self.state.material_miracle_available
            && self.state.material_miracle_remaining_seconds > 0.0
        {
            return Err("An active Material Miracle cannot be activated again".to_string());
        }
        if let Some(ObservedActionInput::Id(id)) = &self.observed_action
            && Action::from_u8(*id).is_none()
        {
            return Err(format!("observed_action id must be in 0..38, got {id}"));
        }
        if Condition::from_u8(self.state.condition).is_none() {
            return Err(format!("invalid condition: {}", self.state.condition));
        }
        if self.stats.level == 0 {
            return Err("stats.level must be >= 1".to_string());
        }
        if self.state.cp < 0 {
            return Err("state.cp must be >= 0".to_string());
        }
        if let Some(tq) = self.target_quality
            && tq < 0
        {
            return Err("target_quality must be >= 0".to_string());
        }
        if let Some(s) = self.sims
            && !(1..=2048).contains(&s)
        {
            return Err("sims must be in 1..=2048".to_string());
        }
        if self.recipe.durability <= 0 || self.recipe.progress <= 0 {
            return Err("recipe durability and progress must be positive".to_string());
        }
        if self.recipe.progress_divider <= 0 || self.recipe.quality_divider <= 0 {
            return Err("recipe dividers must be positive".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct HeadValuesResp {
    pub value: f32,
    pub p_success: f32,
    pub rem_steps: f32,
    pub expected_quality_ratio: f32,
    pub can_finish: bool,
    pub qub: f64,
    pub slb: f64,
    pub root_value: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct CandidateInfoResp {
    pub action: u8,
    pub prob: f32,
    pub prior: f32,
    pub q_value: f64,
    pub visits: u32,
    pub is_safe: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ServeMetaResp {
    pub model_name: String,
    pub encoder: String,
    pub num_actions: usize,
    pub rules_version: String,
    pub decision_source: String,
    pub recipe_id: Option<u32>,
    pub rlvl: i32,
    pub match_source: String,
    pub cosmic: bool,
    pub base_progress: i32,
    pub base_quality: i32,
    pub target_quality: i32,
    pub condition_source: String,
    pub cache_hit: bool,
    pub prepare_ms: f64,
    pub miracle_available_effective: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdviseResponse {
    pub action: Option<u8>,
    pub terminal: bool,
    pub elapsed_ms: f64,
    pub can_finish: bool,
    pub sims: usize,
    pub sims_executed: usize,
    pub value_mode: String,
    pub heads: Option<HeadValuesResp>,
    pub candidates: Vec<CandidateInfoResp>,
    pub meta: Option<ServeMetaResp>,
}

#[derive(Debug, Clone, Serialize)]
pub struct HealthResponse {
    pub status: &'static str,
    pub checkpoint: String,
    pub model: HealthModelInfo,
    pub server: HealthServerInfo,
}

#[derive(Debug, Clone, Serialize)]
pub struct HealthModelInfo {
    pub name: String,
    pub epoch: Option<i32>,
    pub sha256: String,
    pub encoder: String,
    pub input_dim: usize,
    pub num_actions: usize,
    pub value_mode: &'static str,
    pub schema_version: String,
    pub backend: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct HealthServerInfo {
    pub rules_version: String,
    pub default_sims: usize,
    pub oracle_threads: usize,
    pub target_step_penalty: f64,
    pub catalog_recipes: usize,
    pub catalog_source: String,
    pub disk_cache_enabled: bool,
    pub cache_dir: Option<String>,
}

pub fn is_preview_source(source: Option<&str>) -> bool {
    matches!(
        source,
        Some("editor" | "recipe_note" | "rollout" | "preview" | "simulation")
    )
}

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

pub fn resolve_observed_action(obs: Option<&ObservedActionInput>) -> Option<Action> {
    match obs? {
        ObservedActionInput::Id(id) => Action::from_u8(*id),
        ObservedActionInput::Name(name) => resolve_action_name(Some(name)),
    }
}

pub fn resolve_action_name(name: Option<&str>) -> Option<Action> {
    let raw = name?.trim();
    if raw.is_empty() {
        return None;
    }
    match raw {
        "WasteNot2" => return Some(Action::WasteNot2),
        "MasterMend" => return Some(Action::MastersMend),
        _ => {}
    }
    for act in ALL_ACTIONS {
        if act.name() == raw {
            return Some(act);
        }
    }
    let norm: String = raw
        .chars()
        .filter(|c| *c != '_' && *c != ' ')
        .flat_map(char::to_lowercase)
        .collect();
    match norm.as_str() {
        "wastenot2" => return Some(Action::WasteNot2),
        "mastermend" => return Some(Action::MastersMend),
        _ => {}
    }
    for act in ALL_ACTIONS {
        let a_norm: String = act
            .name()
            .chars()
            .filter(|c| *c != '_' && *c != ' ')
            .flat_map(char::to_lowercase)
            .collect();
        if a_norm == norm {
            return Some(act);
        }
    }
    None
}

pub fn round_probs_map(dist: &[(Condition, f64)]) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    for &(cond, p) in dist {
        if p > 0.0 {
            out.insert(cond.name().to_string(), (p * 1_000_000.0).round() / 1_000_000.0);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use craftzero_core::{
        RaphaelCatalog, ScenarioOracle, build_context, encode_state, is_action_legal,
    };

    #[test]
    fn non_specialist_request_matches_training_features() {
        #[derive(Deserialize)]
        struct Fixture {
            request: AdviseRequest,
            features: Vec<f32>,
        }
        let fixture: Fixture = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/non_specialist.json"
        ))
        .unwrap();
        let mut req = fixture.request;
        req.validate().unwrap();
        let (ctx, _) = build_context(
            RaphaelCatalog::global_embedded(),
            &req.recipe.to_input(),
            CrafterStats::from(&req.stats),
            req.starting_quality,
            req.target_quality,
        );
        let mut state = req.state.to_sim_state();
        let oracle = ScenarioOracle::new(ctx.clone(), 0.001, 1).unwrap();
        let features = encode_state(&state, &ctx, Some(oracle.query_metrics(&state)));
        assert_eq!(features.as_slice(), fixture.features);
        assert_eq!(features[67], 1.0);
        req.stats.specialist = true;
        let mut specialist = ctx.clone();
        specialist.stats = CrafterStats::from(&req.stats);
        for action in [
            Action::HeartAndSoul,
            Action::CarefulObservation,
            Action::QuickInnovation,
        ] {
            assert!(!is_action_legal(&state, &ctx, action, false));
            assert!(is_action_legal(&state, &specialist, action, false));
        }
        state.careful_obs_used = 1;
        assert_eq!(encode_state(&state, &specialist, None)[67], 2.0 / 3.0);
    }
}
