use super::*;
use crate::protocol::{ObservedActionInput, resolve_observed_action};
use craftzero_core::{Action, FEATURE_DIM, NUM_ACTIONS, RULES_VERSION, legal_action_mask};
use craftzero_nn::{BatchOutput, ModelInfo, SafetensorsMlp, policy::POLICY_DIM};
use craftzero_search::SearchConfig;
use std::io::{Read, Write};

struct TestBackend(ModelInfo);

impl NeuralBackend for TestBackend {
    fn model_info(&self) -> &ModelInfo {
        &self.0
    }

    fn forward_batch(&self, features: &[f32], batch_size: usize) -> BatchOutput {
        // Expose the starting-quality feature through the normal response path.
        BatchOutput {
            policy_logits: vec![0.0; batch_size * NUM_ACTIONS],
            p_success: features
                .as_chunks::<FEATURE_DIM>()
                .0
                .iter()
                .map(|row| row[91])
                .collect(),
            rem_steps: vec![1.0; batch_size],
            expected_quality_ratio: vec![0.5; batch_size],
        }
    }
}

fn app_state() -> Arc<AppState> {
    let backend: Arc<dyn NeuralBackend> = Arc::new(TestBackend(ModelInfo {
        model_name: "test".into(),
        schema: "cz-v4.1".into(),
        encoder: "C".into(),
        input_dim: FEATURE_DIM,
        hidden_dim: 1,
        num_blocks: 0,
        num_actions: NUM_ACTIONS,
        step_penalty: 0.001,
        max_remaining_steps_scale: 60.0,
        rules_version: RULES_VERSION.into(),
        sha256: String::new(),
        source_path: String::new(),
        backend: "test".into(),
    }));
    app_state_for(backend)
}

/// Assemble server state around a backend, deriving health fields as `main` does.
fn app_state_for(backend: Arc<dyn NeuralBackend>) -> Arc<AppState> {
    let info = backend.model_info().clone();
    let catalog = RaphaelCatalog::load_embedded().unwrap();
    Arc::new(AppState {
        engine: Mutex::new(InferenceEngine::new(Arc::clone(&backend), 16, 1)),
        backend,
        health_model: HealthModelInfo {
            name: info.model_name,
            epoch: None,
            sha256: info.sha256,
            encoder: info.encoder,
            input_dim: info.input_dim,
            num_actions: info.num_actions,
            value_mode: "decomposed",
            schema_version: info.schema,
            backend: info.backend,
        },
        health_server: HealthServerInfo {
            rules_version: RULES_VERSION.into(),
            default_sims: 16,
            oracle_threads: 1,
            target_step_penalty: 0.001,
            catalog_recipes: catalog.recipes.len(),
            catalog_source: "embedded:gzip".into(),
            disk_cache_enabled: false,
            cache_dir: None,
        },
        catalog: Arc::new(catalog),
        logger: JsonlLogger::new(None),
    })
}

fn request() -> AdviseRequest {
    serde_json::from_value(json!({
        "craft_id": "a", "state_source": "preview",
        "recipe": {
            "is_expert": true, "durability": 40, "quality": 4000, "progress": 5000,
            "quality_modifier": 100, "quality_divider": 180,
            "progress_modifier": 100, "progress_divider": 180
        },
        "stats": { "craftsmanship": 5000, "control": 4500, "cp": 60 },
        "state": { "step": 1, "durability": 40, "cp": 60 }
    }))
    .unwrap()
}

async fn advise(app: &Arc<AppState>, req: &AdviseRequest) -> Value {
    let response = advise_handler(State(Arc::clone(app)), Ok(Json(req.clone()))).await;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 65536)
        .await
        .unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn step_limit_returns_terminal_and_preserves_service() {
    let app = app_state();
    let mut req = request();
    let limit = craftzero_engine::SERVE_MAX_STEPS;
    for step in [79, limit - 1] {
        req.state.step = step;
        let body = advise(&app, &req).await;
        assert!(body["action"].is_u64());
        assert_eq!(body["meta"]["max_steps"], limit);
    }
    for (step, source) in [(limit, "preview"), (limit + 1, "live")] {
        req.state.step = step;
        req.state_source = Some(source.into());
        let body = advise(&app, &req).await;
        assert_eq!(body["terminal"], true);
        assert_eq!(body["can_finish"], false);
        assert!(body["action"].is_null());
        assert_eq!(body["sims"], 0);
        assert_eq!(body["meta"]["decision_source"], "terminal");
    }
    req.state.step = limit;
    req.state.progress = req.recipe.progress;
    let completed = advise(&app, &req).await;
    assert_eq!(completed["terminal"], true);
    assert_eq!(completed["can_finish"], true);
    let mut next = request();
    next.state.step = 0;
    assert!(advise(&app, &next).await["action"].is_u64());
}

#[tokio::test]
async fn invalid_action_inputs_are_rejected_before_search() {
    let app = app_state();
    let mut no_level = request();
    no_level.stats.level = 0;
    let mut negative_cp = request();
    negative_cp.state.cp = -1;
    for req in [no_level, negative_cp] {
        let response = advise_handler(State(Arc::clone(&app)), Ok(Json(req))).await;
        assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    }
    let mut valid = request();
    valid.state.cp = 0;
    let body = advise(&app, &valid).await;
    assert!(body["action"].is_u64());
    assert_eq!(body["meta"]["cache_hit"], false);
}

#[test]
fn empty_action_mask_is_recoverable_without_http_validation() {
    let app = app_state();
    let req = request();
    let stats = CrafterStats {
        cp: req.stats.cp,
        ..CrafterStats::default()
    };
    let (ctx, _) = build_context(&app.catalog, &req.recipe.to_input(), stats, 0, None);
    let mut engine = app.engine.lock().unwrap();
    let mut state = req.state.to_sim_state();
    for preview in [true, false] {
        state.cp = -1;
        assert!(
            engine
                .advise(&ctx, state, None, None, None, preview, None)
                .is_err()
        );
        state.cp = 0;
        let out = engine
            .advise(&ctx, state, None, None, None, preview, None)
            .unwrap();
        assert!(out.action.is_some());
    }
}

#[tokio::test]
async fn starting_quality_isolated_across_previews_and_live_sessions() {
    for (first, second) in [(0, 2000), (2000, 0)] {
        let app = app_state();
        let mut req = request();
        req.state.quality = 2000;
        for (quality, source, id, hit) in [
            (first, "live", "a", false),
            (second, "preview", "b", false),
            (second, "live", "a", true),
            (first, "preview", "b", true),
        ] {
            req.starting_quality = quality;
            req.state_source = Some(source.into());
            req.craft_id = Some(id.into());
            let body = advise(&app, &req).await;
            assert_eq!(body["heads"]["p_success"], f64::from(quality) / 4000.0);
            assert_eq!(body["meta"]["cache_hit"], hit);
        }
    }
}

#[tokio::test]
async fn poisoned_engine_reports_unavailable_then_rebuilds_on_advice() {
    let app = app_state();
    let req = request();
    advise(&app, &req).await;
    let worker = Arc::clone(&app);
    let failure = std::thread::spawn(move || {
        let _guard = worker.engine.lock().unwrap();
        panic!("simulated worker failure");
    });
    assert!(failure.join().is_err());
    let health = || health_handler(State(Arc::clone(&app)));
    assert_eq!(
        health().await.into_response().status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    let body = advise(&app, &req).await;
    assert!(body["action"].is_u64());
    assert_eq!(body["meta"]["cache_hit"], false);
    assert_eq!(health().await.into_response().status(), StatusCode::OK);
}

async fn send_http(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> (u16, String, String) {
    let req = match body {
        Some(b) => format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
            b.len()
        ),
        None => format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
        ),
    };
    tokio::task::spawn_blocking(move || {
        let mut stream = std::net::TcpStream::connect(addr).unwrap();
        stream.write_all(req.as_bytes()).unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).unwrap();
        let text = String::from_utf8(raw).unwrap();
        let (head, body_part) = text.split_once("\r\n\r\n").unwrap();
        let status: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        (status, head.to_lowercase(), body_part.to_string())
    })
    .await
    .unwrap()
}

#[test]
fn resolve_observed_action_accepts_id_and_name() {
    assert_eq!(
        resolve_observed_action(Some(&ObservedActionInput::Id(18))),
        Some(Action::MuscleMemory)
    );
    assert_eq!(
        resolve_observed_action(Some(&ObservedActionInput::Id(37))),
        Some(Action::MaterialMiracle)
    );
    assert_eq!(
        resolve_observed_action(Some(&ObservedActionInput::Id(38))),
        None
    );
    assert_eq!(
        resolve_observed_action(Some(&ObservedActionInput::Name("WasteNot2".to_string()))),
        Some(Action::WasteNot2)
    );
}

#[test]
fn recipe_lookup_normalizes_job_id_and_validates_filters() {
    let catalog = RaphaelCatalog::load_embedded().expect("embedded catalog");
    assert!(
        lookup_recipes(
            &catalog,
            &RecipeLookupQuery {
                recipe_id: None,
                item_id: None,
                job_id: None,
                durability: None,
                progress: None,
                quality: None,
                level: None,
                limit: None,
            }
        )
        .is_err()
    );

    let by_id = lookup_recipes(
        &catalog,
        &RecipeLookupQuery {
            recipe_id: Some(33753),
            item_id: None,
            job_id: None,
            durability: None,
            progress: None,
            quality: None,
            level: Some(100),
            limit: Some(5),
        },
    )
    .unwrap();
    assert_eq!(by_id.total, 1);
    let r = &by_id.matches[0];
    assert_eq!(r.job_id, 0);
    assert_eq!(r.class_job_id, 8);

    let by_class_job = lookup_recipes(
        &catalog,
        &RecipeLookupQuery {
            recipe_id: None,
            item_id: Some(r.item_id),
            job_id: Some(8),
            durability: Some(r.durability),
            progress: Some(r.progress),
            quality: Some(r.quality),
            level: Some(100),
            limit: Some(5),
        },
    )
    .unwrap();
    assert!(by_class_job.matches.iter().any(|m| m.recipe_id == 33753));
}

#[tokio::test]
async fn http_endpoints_cors_lookup_and_numeric_actions() {
    let state = app_state();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    // OPTIONS preflight returns 204 with CORS headers.
    let (st, head, _) = send_http(addr, "OPTIONS", "/advise", None).await;
    assert_eq!(st, 204);
    assert!(head.contains("access-control-allow-origin: *"));

    // /recipes/lookup rejects empty filter and matches valid query.
    let (st, _, _) = send_http(addr, "GET", "/recipes/lookup", None).await;
    assert_eq!(st, 422);
    let (st, _, body) = send_http(addr, "GET", "/recipes/lookup?recipe_id=33753", None).await;
    assert_eq!(st, 200);
    let lookup_val: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(lookup_val["matches"][0]["class_job_id"], 8);

    // /advise returns numeric action IDs and validates observed_action bounds.
    let req_json = json!({
        "schema_version": 4,
        "observed_action": 31,
        "sims": 8,
        "recipe": {
            "is_expert": true,
            "durability": 70,
            "quality": 12000,
            "progress": 5000,
            "quality_modifier": 100,
            "quality_divider": 180,
            "progress_modifier": 100,
            "progress_divider": 170
        },
        "stats": {
            "craftsmanship": 5000,
            "control": 4900,
            "cp": 600,
            "level": 100,
            "manipulation": true,
            "specialist": false
        },
        "state": {
            "step": 0,
            "progress": 0,
            "quality": 0,
            "durability": 70,
            "cp": 600,
            "condition": 0
        }
    });
    let (st, head, body) = send_http(addr, "POST", "/advise", Some(&req_json.to_string())).await;
    assert_eq!(st, 200, "body={body}");
    assert!(head.contains("access-control-allow-origin: *"));
    let val: Value = serde_json::from_str(&body).unwrap();
    let action_id = val["action"].as_u64().expect("action must be numeric u8");
    assert!(action_id < NUM_ACTIONS as u64);
    if let Some(cands) = val["candidates"].as_array() {
        for c in cands {
            assert!(c["action"].is_u64(), "candidate action must be numeric");
        }
    }

    // String observed_action still accepted for backward compatibility.
    let mut req_str = req_json.clone();
    req_str["observed_action"] = json!("Observe");
    let (st, _, _) = send_http(addr, "POST", "/advise", Some(&req_str.to_string())).await;
    assert_eq!(st, 200);

    // target_quality=0 and intermediate collectable tier values are accepted.
    for tq in [0, 2900] {
        let mut req_tq = req_json.clone();
        req_tq["target_quality"] = json!(tq);
        let (st, _, body) = send_http(addr, "POST", "/advise", Some(&req_tq.to_string())).await;
        assert_eq!(st, 200, "tq={tq} body={body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["meta"]["target_quality"], tq);
    }

    // Out-of-range numeric observed_action returns 422.
    let mut req_bad = req_json;
    req_bad["observed_action"] = json!(99);
    let (st, _, _) = send_http(addr, "POST", "/advise", Some(&req_bad.to_string())).await;
    assert_eq!(st, 422);

    server_task.abort();
}

/// Hand-encode the `.safetensors` layout: u64 header length, JSON header, data.
/// All weights are zero except the value head bias, which pins the heads to
/// `p_success = sigmoid(0)` and `rem_steps = 40 * 0.5`.
fn write_policy_v2(path: &std::path::Path) {
    const D: usize = 16;
    const VH: usize = 8;
    let mut shapes: Vec<(String, Vec<usize>)> = Vec::new();
    for (prefix, out, input) in [
        ("proj", D, POLICY_DIM),
        ("blocks.0.fc.1", D, D),
        ("blocks.0.fc.3", D, D),
        ("p_head.2", NUM_ACTIONS, D),
        ("v_mlp.0", VH, D + POLICY_DIM),
        ("v_mlp.2", 4, VH),
    ] {
        shapes.push((format!("{prefix}.weight"), vec![out, input]));
        shapes.push((format!("{prefix}.bias"), vec![out]));
    }
    for prefix in ["blocks.0.fc.0", "p_head.0", "v_norm"] {
        shapes.push((format!("{prefix}.weight"), vec![D]));
        shapes.push((format!("{prefix}.bias"), vec![D]));
    }

    let mut header = serde_json::Map::new();
    header.insert(
        "__metadata__".into(),
        json!({
            "schema": "cz-policy-v2",
            "encoder": "policy128_v2",
            "model_name": "tiny-policy-v2",
            "input_dim": "128",
            "num_actions": "38",
            "hidden_dim": "16",
            "num_blocks": "1",
            "value_hidden": "8",
            "rules_version": "7.x-20261226.1",
            "step_penalty": "0.001",
            "max_remaining_steps_scale": "40.0",
        }),
    );
    let mut data = Vec::new();
    for (name, shape) in shapes {
        let start = data.len();
        let mut values = vec![0.0_f32; shape.iter().product()];
        if name == "v_mlp.2.bias" {
            values[3] = 0.5;
        }
        data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        header.insert(
            name,
            json!({ "dtype": "F32", "shape": shape, "data_offsets": [start, data.len()] }),
        );
    }
    let header = Value::Object(header).to_string();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&data);
    std::fs::write(path, bytes).unwrap();
}

#[tokio::test]
async fn http_serves_policy_v2_safetensors() {
    let dir = std::env::temp_dir().join(format!("craftzero-serve-v2-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny-policy-v2.safetensors");
    write_policy_v2(&path);
    let loaded = SafetensorsMlp::load(&path);
    std::fs::remove_dir_all(&dir).unwrap();
    let state = app_state_for(Arc::new(loaded.unwrap()));

    // The engine builds every serve search from `SearchConfig::for_serve`.
    let cfg = SearchConfig::for_serve(
        state.health_server.default_sims,
        state.engine.lock().unwrap().step_penalty,
    );
    assert!(!cfg.enforce_hs_consume);
    assert!(!cfg.tuning.enforce_hs_consume);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let router = build_router(Arc::clone(&state));
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let (st, _, body) = send_http(addr, "GET", "/health", None).await;
    assert_eq!(st, 200, "body={body}");
    let health: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(health["model"]["schema_version"], "cz-policy-v2");
    assert_eq!(health["model"]["encoder"], "policy128_v2");
    assert_eq!(health["model"]["input_dim"], 128);

    let fixture: Value = serde_json::from_str(include_str!(
        "../../../../../tests/fixtures/non_specialist.json"
    ))
    .unwrap();
    let request = fixture["request"].to_string();
    let (st, _, body) = send_http(addr, "POST", "/advise", Some(&request)).await;
    server_task.abort();
    assert_eq!(st, 200, "body={body}");
    let advice: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(advice["meta"]["decision_source"], "search");

    let req: AdviseRequest = serde_json::from_str(&request).unwrap();
    let (ctx, _) = build_context(
        &state.catalog,
        &req.recipe.to_input(),
        CrafterStats::from(&req.stats),
        req.starting_quality,
        req.target_quality,
    );
    let legal = legal_action_mask(&req.state.to_sim_state(), &ctx, false);
    let action = usize::try_from(advice["action"].as_u64().expect("numeric action")).unwrap();
    assert!(legal.get(action) == Some(&true), "illegal action {action}");

    let p_success = advice["heads"]["p_success"].as_f64().unwrap();
    let rem_steps = advice["heads"]["rem_steps"].as_f64().unwrap();
    assert!(p_success.is_finite() && (0.0..=1.0).contains(&p_success));
    assert!(rem_steps.is_finite() && rem_steps >= 0.0);
    // Both heads come from the weights written above.
    assert_eq!((p_success, rem_steps), (0.5, 20.0));
}
