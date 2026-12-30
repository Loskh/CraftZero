//! Engine behaviour shared by every caller of the core library.
use std::sync::{Arc, Mutex};

use craftzero_core::{Action, CrafterStats, FEATURE_DIM, NUM_ACTIONS, RULES_VERSION};
use craftzero_data::{RaphaelCatalog, RecipeLookupQuery, build_context, lookup_recipes};
use craftzero_engine::protocol::{AdviseRequest, ObservedActionInput, resolve_observed_action};
use craftzero_engine::{SERVE_MAX_STEPS, advise, response};
use craftzero_nn::{BatchOutput, ModelInfo, NeuralBackend};
use craftzero_search::InferenceEngine;
use serde_json::{Value, json};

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

struct Fixture {
    engine: Mutex<InferenceEngine>,
    backend: Arc<dyn NeuralBackend>,
}

fn fixture() -> Fixture {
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
    Fixture {
        engine: Mutex::new(InferenceEngine::new(Arc::clone(&backend), 16, 1)),
        backend,
    }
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

/// Validate, resolve against the embedded catalog and advise, as library callers do.
fn run(f: &Fixture, req: &AdviseRequest) -> Result<Value, String> {
    req.validate()?;
    let (mut ctx, info) = build_context(
        RaphaelCatalog::global_embedded(),
        &req.recipe.to_input(),
        CrafterStats::from(&req.stats),
        req.starting_quality,
        req.target_quality,
    );
    ctx.max_steps = SERVE_MAX_STEPS;
    let out = advise(&f.engine, &ctx, req)?;
    let resp = response(
        &ctx,
        &info,
        &out,
        f.backend.model_info(),
        req.state.material_miracle_available,
    );
    Ok(serde_json::to_value(resp).unwrap())
}

#[test]
fn step_limit_returns_terminal_and_preserves_engine() {
    let f = fixture();
    let mut req = request();
    for step in [79, SERVE_MAX_STEPS - 1] {
        req.state.step = step;
        let body = run(&f, &req).unwrap();
        assert!(body["action"].is_u64());
        assert_eq!(body["meta"]["max_steps"], SERVE_MAX_STEPS);
    }
    for (step, source) in [(SERVE_MAX_STEPS, "preview"), (SERVE_MAX_STEPS + 1, "live")] {
        req.state.step = step;
        req.state_source = Some(source.into());
        let body = run(&f, &req).unwrap();
        assert_eq!(body["terminal"], true);
        assert_eq!(body["can_finish"], false);
        assert!(body["action"].is_null());
        assert_eq!(body["sims"], 0);
        assert_eq!(body["meta"]["decision_source"], "terminal");
    }
    req.state.step = SERVE_MAX_STEPS;
    req.state.progress = req.recipe.progress;
    let completed = run(&f, &req).unwrap();
    assert_eq!(completed["terminal"], true);
    assert_eq!(completed["can_finish"], true);
    let mut next = request();
    next.state.step = 0;
    assert!(run(&f, &next).unwrap()["action"].is_u64());
}

#[test]
fn invalid_inputs_are_rejected_before_search() {
    let f = fixture();
    let mut no_level = request();
    no_level.stats.level = 0;
    let mut negative_cp = request();
    negative_cp.state.cp = -1;
    let mut bad_action = request();
    bad_action.observed_action = Some(ObservedActionInput::Id(99));
    for req in [no_level, negative_cp, bad_action] {
        assert!(run(&f, &req).is_err());
    }
    let mut valid = request();
    valid.state.cp = 0;
    let body = run(&f, &valid).unwrap();
    assert!(body["action"].is_u64());
    assert_eq!(body["meta"]["cache_hit"], false);
}

#[test]
fn empty_action_mask_is_recoverable() {
    let f = fixture();
    let req = request();
    let stats = CrafterStats {
        cp: req.stats.cp,
        ..CrafterStats::default()
    };
    let (ctx, _) = build_context(
        RaphaelCatalog::global_embedded(),
        &req.recipe.to_input(),
        stats,
        0,
        None,
    );
    let mut engine = f.engine.lock().unwrap();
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

#[test]
fn starting_quality_isolated_across_previews_and_live_sessions() {
    for (first, second) in [(0, 2000), (2000, 0)] {
        let f = fixture();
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
            let body = run(&f, &req).unwrap();
            assert_eq!(body["heads"]["p_success"], f64::from(quality) / 4000.0);
            assert_eq!(body["meta"]["cache_hit"], hit);
        }
    }
}

#[test]
fn poisoned_engine_rebuilds_on_advice() {
    let f = Arc::new(fixture());
    let req = request();
    run(&f, &req).unwrap();
    let worker = Arc::clone(&f);
    let failure = std::thread::spawn(move || {
        let _guard = worker.engine.lock().unwrap();
        panic!("simulated worker failure");
    });
    assert!(failure.join().is_err());
    assert!(f.engine.is_poisoned());
    let body = run(&f, &req).unwrap();
    assert!(body["action"].is_u64());
    assert_eq!(body["meta"]["cache_hit"], false);
    assert!(!f.engine.is_poisoned());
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
    let empty = RecipeLookupQuery {
        recipe_id: None,
        item_id: None,
        job_id: None,
        durability: None,
        progress: None,
        quality: None,
        level: None,
        limit: None,
    };
    assert!(lookup_recipes(&catalog, &empty).is_err());

    let by_id = lookup_recipes(
        &catalog,
        &RecipeLookupQuery {
            recipe_id: Some(33753),
            level: Some(100),
            limit: Some(5),
            ..empty.clone()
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
            item_id: Some(r.item_id),
            job_id: Some(8),
            durability: Some(r.durability),
            progress: Some(r.progress),
            quality: Some(r.quality),
            level: Some(100),
            limit: Some(5),
            ..empty
        },
    )
    .unwrap();
    assert!(by_class_job.matches.iter().any(|m| m.recipe_id == 33753));
}
