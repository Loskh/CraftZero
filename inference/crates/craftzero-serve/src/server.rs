use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use axum::{
    Json, Router,
    extract::{Query, Request, State},
    http::{HeaderValue, Method, StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use chrono::Local;
use craftzero_core::{
    CrafterStats, RULES_VERSION, RaphaelCatalog, apply_action_outcome, build_context,
    next_condition_dist,
};
use craftzero_nn::NeuralBackend;
use craftzero_search::InferenceEngine;
use serde_json::{Value, json};

use crate::logger::JsonlLogger;
use crate::overlay;
use crate::protocol::{
    AdviseRequest, AdviseResponse, CandidateInfoResp, HeadValuesResp, HealthModelInfo,
    HealthResponse, HealthServerInfo, RecipeLookupItem, RecipeLookupQuery, RecipeLookupResponse,
    ServeMetaResp, is_preview_source, resolve_observed_action, round_probs_map,
};

#[cfg(test)]
mod tests;

pub struct AppState {
    pub engine: Mutex<InferenceEngine>,
    pub backend: Arc<dyn NeuralBackend>,
    pub catalog: Arc<RaphaelCatalog>,
    pub logger: JsonlLogger,
    pub health_model: HealthModelInfo,
    pub health_server: HealthServerInfo,
    pub overlay_dir: Option<PathBuf>,
}

fn attach_cors_headers(headers: &mut axum::http::HeaderMap) {
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_ORIGIN,
        HeaderValue::from_static("*"),
    );
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static("GET, POST, OPTIONS"),
    );
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_HEADERS,
        HeaderValue::from_static("Content-Type"),
    );
}

async fn cors_middleware(req: Request, next: Next) -> Response {
    if req.method() == Method::OPTIONS {
        let mut resp = StatusCode::NO_CONTENT.into_response();
        attach_cors_headers(resp.headers_mut());
        return resp;
    }
    let mut resp = next.run(req).await;
    attach_cors_headers(resp.headers_mut());
    resp
}

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/advise", post(advise_handler))
        .route("/recipes/lookup", get(recipe_lookup_handler))
        .route("/overlay", get(overlay::redirect_to_slash))
        .route("/overlay/", get(overlay::index_handler))
        .route("/overlay/index.html", get(overlay::index_handler))
        .route("/overlay/style.css", get(overlay::style_handler))
        .route("/overlay/actions.js", get(overlay::actions_handler))
        .route("/overlay/overlay_bridge.js", get(overlay::bridge_handler))
        .route("/overlay/app.js", get(overlay::app_handler))
        .layer(middleware::from_fn(cors_middleware))
        .with_state(state)
}

pub(crate) fn lookup_recipes(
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
    let mut push_if_match = |entry: &craftzero_core::CatalogRecipe| {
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

async fn recipe_lookup_handler(
    State(state): State<Arc<AppState>>,
    Query(query): Query<RecipeLookupQuery>,
) -> Response {
    match lookup_recipes(&state.catalog, &query) {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(msg) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({ "detail": msg })),
        )
            .into_response(),
    }
}

async fn health_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let (code, status) = if state.engine.is_poisoned() {
        (StatusCode::SERVICE_UNAVAILABLE, "unavailable")
    } else {
        (StatusCode::OK, "ok")
    };
    let health = HealthResponse {
        status,
        checkpoint: state.backend.model_info().source_path.clone(),
        model: state.health_model.clone(),
        server: state.health_server.clone(),
    };
    (code, Json(health))
}

async fn advise_handler(
    State(state): State<Arc<AppState>>,
    raw: Result<Json<AdviseRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let received_at = Local::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, false);
    let t0 = Instant::now();

    let Json(req) = match raw {
        Ok(v) => v,
        Err(rej) => {
            if state.logger.enabled() {
                state.logger.write(&json!({
                    "timestamp": received_at,
                    "checkpoint": state.backend.model_info().source_path,
                    "model": state.health_model,
                    "server": state.health_server,
                    "status": 422,
                    "received_at": received_at,
                    "errors": [{ "msg": rej.body_text() }],
                }));
            }
            return (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(json!({ "detail": rej.body_text() })),
            )
                .into_response();
        }
    };

    if let Err(msg) = req.validate() {
        if state.logger.enabled() {
            state.logger.write(&json!({
                "timestamp": received_at,
                "checkpoint": state.backend.model_info().source_path,
                "model": state.health_model,
                "server": state.health_server,
                "status": 422,
                "received_at": received_at,
                "error_type": "ValidationError",
                "error": msg,
                "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
            }));
        }
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({ "detail": msg })),
        )
            .into_response();
    }

    let r_in = req.recipe.to_input();
    let (ctx, match_info) = build_context(
        &state.catalog,
        &r_in,
        CrafterStats::from(&req.stats),
        req.starting_quality,
        req.target_quality,
    );
    let sim_state = req.state.to_sim_state();
    let is_preview = is_preview_source(req.state_source.as_deref());
    let obs_act = resolve_observed_action(req.observed_action.as_ref());
    let req_for_log: Option<Value> = state
        .logger
        .enabled()
        .then(|| serde_json::to_value(&req).ok())
        .flatten();
    let sims_budget = req.sims.unwrap_or(state.health_server.default_sims);
    let target_q = req
        .target_quality
        .map_or(req.recipe.quality, |t| t.min(req.recipe.quality));

    let state_clone = Arc::clone(&state);
    let ctx_clone = ctx.clone();
    let craft_id = req.craft_id.clone();
    let state_source = req.state_source.clone();
    let sims_opt = req.sims;

    let res = tokio::task::spawn_blocking(move || {
        let mut engine = state_clone.engine.lock().unwrap_or_else(|err| {
            let mut engine = err.into_inner();
            engine.reset();
            state_clone.engine.clear_poison();
            engine
        });
        engine.advise(
            &ctx_clone,
            sim_state,
            craft_id,
            obs_act,
            state_source.as_deref(),
            is_preview,
            sims_opt,
        )
    })
    .await;

    let out = match res {
        Ok(Ok(v)) => v,
        Ok(Err(err)) => {
            if state.logger.enabled() {
                state.logger.write(&json!({
                    "timestamp": received_at,
                    "checkpoint": state.backend.model_info().source_path,
                    "model": state.health_model,
                    "server": state.health_server,
                    "status": 500,
                    "error": err,
                    "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
                }));
            }
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "detail": err })),
            )
                .into_response();
        }
        Err(join_err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "detail": format!("worker panic: {join_err}") })),
            )
                .into_response();
        }
    };

    let model_info = state.backend.model_info();
    let resp = AdviseResponse {
        action: out.action.map(|a| a as u8),
        terminal: out.terminal,
        elapsed_ms: out.elapsed_ms,
        can_finish: out.can_finish,
        sims: out.sims,
        sims_executed: out.sims_executed,
        value_mode: out.value_mode.to_string(),
        heads: out.heads.map(|h| HeadValuesResp {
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
            .into_iter()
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
            condition_source: ctx.recipe.condition_source.clone(),
            cache_hit: out.cache_hit,
            prepare_ms: (out.prepare_ms * 1000.0).round() / 1000.0,
            miracle_available_effective: sim_state.material_miracle_available,
        }),
    };

    if state.logger.enabled() {
        let next_probs = out.action.and_then(|act| {
            if sim_state.is_terminal(&ctx) {
                return None;
            }
            let after = apply_action_outcome(&sim_state, &ctx, act, true);
            let dist = next_condition_dist(
                sim_state.condition,
                &after,
                &ctx,
                act,
                Some(sim_state.material_miracle_remaining_us),
            );
            Some(round_probs_map(&dist))
        });
        let base_probs: Vec<(craftzero_core::Condition, f64)> = ctx
            .active_conditions
            .iter()
            .map(|&(c, p)| (c, p))
            .collect();
        let oracle_json = out.oracle_metrics.map(|(cf, qub, slb, fub)| {
            json!({
                "can_finish": cf,
                "quality_ub": qub,
                "step_lb": slb,
                "finish_progress_ub": fub,
            })
        });
        let search_json = if let Some(hs) = out.handoff_stats {
            Some(json!({ "handoff": hs }))
        } else {
            out.search_tree_reused.map(|reused| {
                json!({
                    "tree_reused": reused,
                    "tt_hits": out.search_tt_hits.unwrap_or(0),
                    "distinct_leaves": out.search_distinct_leaves.unwrap_or(0),
                })
            })
        };
        let mut record = json!({
            "timestamp": Local::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, false),
            "checkpoint": model_info.source_path,
            "model": state.health_model,
            "server": state.health_server,
            "status": 200,
            "received_at": received_at,
            "request": req_for_log,
            "target_quality": target_q,
            "sims_budget": sims_budget,
            "decision_source": out.decision_source,
            "resolved": {
                "recipe_id": match_info.recipe_id,
                "rlvl": match_info.rlvl,
                "match_source": match_info.source,
                "candidate_count": match_info.candidates.len(),
                "cosmic": match_info.cosmic,
                "base_progress": ctx.base_progress,
                "base_quality": ctx.base_quality,
                "starting_quality": ctx.starting_quality,
                "target_quality": ctx.target_quality,
                "full_quality": ctx.recipe.quality,
                "target_ratio": ((ctx.target_quality as f64 / ctx.recipe.quality.max(1) as f64) * 1_000_000.0).round() / 1_000_000.0,
                "condition_version": ctx.recipe.condition_version,
                "condition_source": ctx.recipe.condition_source,
                "force_normal": ctx.recipe.force_normal,
                "miracle_available_effective": sim_state.material_miracle_available,
                "base_condition_probs": round_probs_map(&base_probs),
                "next_condition_probs": next_probs,
            },
            "oracle": oracle_json,
            "timing": {
                "cache_hit": out.cache_hit,
                "disk_cache_hit": out.disk_cache_hit,
                "prepare_ms": (out.prepare_ms * 1000.0).round() / 1000.0,
                "solve_ms": ((out.elapsed_ms - out.prepare_ms).max(0.0) * 1000.0).round() / 1000.0,
                "total_ms": (out.elapsed_ms * 1000.0).round() / 1000.0,
            },
            "response": resp,
        });
        if let Some(sj) = search_json
            && let Some(obj) = record.as_object_mut()
        {
            obj.insert("search".to_string(), sj);
        }
        state.logger.write(&record);
    }

    (StatusCode::OK, Json(resp)).into_response()
}
