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
use craftzero_core::{CrafterStats, apply_action_outcome, next_condition_dist};
use craftzero_data::{RaphaelCatalog, RecipeLookupQuery, build_context, lookup_recipes};
use craftzero_engine::{advise, response};
use craftzero_nn::NeuralBackend;
use craftzero_search::InferenceEngine;
use serde_json::{Value, json};

use crate::logger::JsonlLogger;
use crate::overlay;
use crate::protocol::{
    AdviseRequest, HealthModelInfo, HealthResponse, HealthServerInfo, round_probs_map,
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
    let res =
        tokio::task::spawn_blocking(move || advise(&state_clone.engine, &ctx_clone, &req)).await;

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
    let resp = response(
        &ctx,
        &match_info,
        &out,
        model_info,
        sim_state.material_miracle_available,
    );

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
        let base_probs: Vec<(craftzero_core::Condition, f64)> =
            ctx.active_conditions.iter().map(|&(c, p)| (c, p)).collect();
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
