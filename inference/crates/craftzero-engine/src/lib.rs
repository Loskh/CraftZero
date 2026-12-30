//! Transport-independent entry point. The caller resolves recipe identity.
pub mod protocol;
use craftzero_core::{RULES_VERSION, RecipeMatch, SimContext};
use craftzero_nn::ModelInfo;
use craftzero_search::{AdviseOutput, InferenceEngine};
use protocol::{
    AdviseRequest, AdviseResponse, CandidateInfoResp, HeadValuesResp, ServeMetaResp,
    is_preview_source, resolve_observed_action,
};
use std::sync::Mutex;

/// Fixed per build for both models and transports. Benchmarks always read
/// their own frozen context, independent of the deployment build.
pub const SERVE_MAX_STEPS: i32 = if cfg!(feature = "long-crafts") {
    128
} else {
    80
};

/// Run a validated request, preserving preview isolation and live session reuse.
pub fn advise(
    engine: &Mutex<InferenceEngine>,
    ctx: &SimContext,
    req: &AdviseRequest,
) -> Result<AdviseOutput, String> {
    let is_preview = is_preview_source(req.state_source.as_deref());
    let obs_act = resolve_observed_action(req.observed_action.as_ref());
    let mut engine = engine.lock().unwrap_or_else(|err| {
        let mut guard = err.into_inner();
        guard.reset();
        engine.clear_poison();
        guard
    });
    engine.advise(
        ctx,
        req.state.to_sim_state(),
        req.craft_id.clone(),
        obs_act,
        req.state_source.as_deref(),
        is_preview,
        req.sims,
    )
}

#[must_use]
pub fn response(
    ctx: &SimContext,
    match_info: &RecipeMatch,
    out: &AdviseOutput,
    model_info: &ModelInfo,
    miracle_available: bool,
) -> AdviseResponse {
    AdviseResponse {
        action: out.action.map(|a| a as u8),
        terminal: out.terminal,
        elapsed_ms: out.elapsed_ms,
        can_finish: out.can_finish,
        sims: out.sims,
        sims_executed: out.sims_executed,
        value_mode: out.value_mode.to_string(),
        heads: out.heads.as_ref().map(|h| HeadValuesResp {
            value: h.value,
            p_success: h.p_success,
            rem_steps: h.rem_steps,
            expected_quality_ratio: h.expected_quality_ratio,
            can_finish: h.can_finish,
            qub: h.qub,
            slb: h.slb,
            root_value: h.root_value,
        }),
        candidates: out
            .candidates
            .iter()
            .map(|c| CandidateInfoResp {
                action: c.action as u8,
                prob: c.prob,
                prior: c.prior,
                q_value: c.q_value,
                visits: c.visits,
                is_safe: c.is_safe,
            })
            .collect(),
        meta: Some(ServeMetaResp {
            model_name: model_info.model_name.clone(),
            encoder: model_info.encoder.clone(),
            num_actions: model_info.num_actions,
            rules_version: RULES_VERSION.to_string(),
            decision_source: out.decision_source.to_string(),
            recipe_id: match_info.recipe_id,
            rlvl: match_info.rlvl,
            match_source: match_info.source.to_string(),
            cosmic: match_info.cosmic,
            base_progress: ctx.base_progress,
            base_quality: ctx.base_quality,
            target_quality: ctx.target_quality,
            max_steps: ctx.max_steps,
            condition_source: ctx.recipe.condition_source.clone(),
            cache_hit: out.cache_hit,
            prepare_ms: (out.prepare_ms * 1000.0).round() / 1000.0,
            miracle_available_effective: miracle_available,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use craftzero_core::{CrafterStats, build_resolved_context};
    use craftzero_data::{RaphaelCatalog, build_context};
    use protocol::RecipePayload;

    #[test]
    fn provided_identity_preserves_cosmic_calibration_without_charges() {
        let catalog = RaphaelCatalog::global_embedded();
        let row = catalog.to_recipe_spec(37391, 100).unwrap();
        let mut input = RecipePayload {
            recipe_id: row.recipe_id,
            job_level: row.job_level,
            rlvl: Some(row.rlvl),
            conditions_flag: row.conditions_flag,
            progress: row.progress,
            quality: row.quality,
            durability: row.durability,
            progress_modifier: row.progress_modifier,
            progress_divider: row.progress_divider,
            quality_modifier: row.quality_modifier,
            quality_divider: row.quality_divider,
            is_expert: row.is_expert,
            is_cosmic: None,
            stellar_steady_hand_charges: 0,
        }
        .to_input();
        let stats = CrafterStats::default();
        let (expected, matched) = build_context(catalog, &input, stats, 0, None);
        assert!(matched.cosmic);
        assert!(input.provided_identity().is_none());
        input.is_cosmic = Some(true);
        let direct =
            build_resolved_context(&input.provided_identity().unwrap(), &input, stats, 0, None);
        assert_eq!(direct.key(), expected.key());
        input.is_cosmic = Some(false);
        let (normal, info) = build_context(catalog, &input, stats, 0, None);
        assert_eq!(info.source, "provided");
        assert_ne!(normal.key(), expected.key());
    }
}
