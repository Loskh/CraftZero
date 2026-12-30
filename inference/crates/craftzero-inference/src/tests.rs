use super::*;
use craftzero_core::{CrafterStats, NUM_ACTIONS, legal_action_mask};
use craftzero_nn::policy::POLICY_DIM;

/// Hand-encode the `.safetensors` layout: u64 header length, JSON header, data.
/// All weights are zero except the value head bias, which pins the heads to
/// `p_success = sigmoid(0)` and `rem_steps = 40 * 0.5`.
fn write_policy_v2(path: &Path) {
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

fn c(text: &str) -> CString {
    CString::new(text).unwrap()
}

/// Take ownership of a returned string, as callers do with `cz_string_free`.
fn take(text: *mut c_char) -> String {
    assert!(!text.is_null());
    let owned = unsafe { CStr::from_ptr(text) }.to_str().unwrap().to_owned();
    unsafe { cz_string_free(text) };
    owned
}

fn create(options: &Value) -> Result<*mut Handle, String> {
    let mut handle = ptr::null_mut();
    let err = unsafe { cz_create_json(c(&options.to_string()).as_ptr(), &raw mut handle) };
    if err.is_null() {
        Ok(handle)
    } else {
        assert!(handle.is_null());
        Err(take(err))
    }
}

fn call_json(
    f: unsafe extern "C" fn(*const Handle, *const c_char, *mut *mut c_char) -> *mut c_char,
    handle: *const Handle,
    body: &str,
) -> Result<Value, String> {
    let mut out = ptr::null_mut();
    let err = unsafe { f(handle, c(body).as_ptr(), &raw mut out) };
    if err.is_null() {
        Ok(serde_json::from_str(&take(out)).unwrap())
    } else {
        Err(take(err))
    }
}

fn info(handle: *const Handle) -> Value {
    let mut out = ptr::null_mut();
    assert!(unsafe { cz_info_json(handle, &raw mut out) }.is_null());
    serde_json::from_str(&take(out)).unwrap()
}

/// The shared fixture with the identity the C ABI requires.
fn fixture_request() -> Value {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/non_specialist.json"
    ))
    .unwrap();
    let mut request = fixture["request"].clone();
    request["recipe"]["is_cosmic"] = json!(false);
    request["sims"] = json!(16);
    request
}

struct TempModel(std::path::PathBuf);

impl TempModel {
    fn new(tag: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("craftzero-inference-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny-policy-v2.safetensors");
        write_policy_v2(&path);
        Self(dir)
    }

    fn model(&self) -> String {
        self.0
            .join("tiny-policy-v2.safetensors")
            .to_string_lossy()
            .into_owned()
    }
}

impl Drop for TempModel {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn abi_version_and_option_validation() {
    assert_eq!(cz_abi_version(), 3);
    let model = TempModel::new("options");
    for bad in [
        json!({}),
        json!({ "model": model.model(), "unknown": 1 }),
        json!({ "model": model.model(), "sims": 0 }),
        json!({ "model": model.model(), "threads": 257 }),
        json!({ "model": model.model(), "table_free_nodes": 10 }),
        json!({ "model": "missing.safetensors" }),
    ] {
        assert!(create(&bad).is_err(), "{bad}");
    }
    let mut handle = ptr::null_mut();
    let err = unsafe { cz_create_json(ptr::null(), &raw mut handle) };
    assert_eq!(take(err), "null input");
    assert!(handle.is_null());
}

#[test]
fn policy_v2_advice_and_info_through_c_abi() {
    let model = TempModel::new("search");
    let handle = create(&json!({ "model": model.model(), "table_free": false })).unwrap();

    let info = info(handle);
    assert_eq!(info["status"], "ok");
    assert_eq!(info["abi_version"], 3);
    assert_eq!(info["max_steps"], SERVE_MAX_STEPS);
    assert_eq!(info["model"]["schema"], "cz-policy-v2");
    assert_eq!(info["model"]["encoder"], "policy128_v2");
    assert_eq!(info["model"]["input_dim"], 128);
    assert_eq!(info["options"]["table_free"], false);
    assert_eq!(info["options"]["sims"], 512);

    let request = fixture_request();
    let advice = call_json(cz_advise_json, handle, &request.to_string()).unwrap();
    assert_eq!(advice["meta"]["decision_source"], "search");
    assert_eq!(advice["meta"]["max_steps"], SERVE_MAX_STEPS);

    let req: AdviseRequest = serde_json::from_value(request).unwrap();
    let recipe = req.recipe.to_input();
    let ctx = build_resolved_context(
        &recipe.provided_identity().unwrap(),
        &recipe,
        CrafterStats::from(&req.stats),
        req.starting_quality,
        req.target_quality,
    );
    let legal = legal_action_mask(&req.state.to_sim_state(), &ctx, false);
    let action = usize::try_from(advice["action"].as_u64().expect("numeric action")).unwrap();
    assert!(legal.get(action) == Some(&true), "illegal action {action}");
    // Both heads come from the weights written above.
    let heads = &advice["heads"];
    assert_eq!(
        (heads["p_success"].as_f64(), heads["rem_steps"].as_f64()),
        (Some(0.5), Some(20.0))
    );

    assert!(call_json(cz_advise_json, handle, "{").is_err());
    unsafe { cz_destroy(handle) };
}

#[test]
fn table_free_mode_skips_the_solver_cache() {
    let model = TempModel::new("table-free");
    let cache = model.0.join("cache");
    let handle = create(&json!({
        "model": model.model(),
        "table_free": true,
        "table_free_nodes": 50_000,
        "cache_dir": cache.to_string_lossy(),
    }))
    .unwrap();
    let info = info(handle);
    assert_eq!(info["options"]["table_free"], true);
    assert_eq!(info["options"]["table_free_nodes"], 50_000);
    assert!(info["options"]["cache_dir"].is_null());

    let advice = call_json(cz_advise_json, handle, &fixture_request().to_string()).unwrap();
    assert!(
        advice["action"]
            .as_u64()
            .is_some_and(|a| a < NUM_ACTIONS as u64)
    );
    assert!(!cache.exists());
    unsafe { cz_destroy(handle) };
}

#[test]
fn legacy_create_matches_json_defaults() {
    let model = TempModel::new("legacy");
    let path = c(&model.model());
    let mut handle = ptr::null_mut();
    let err = unsafe { cz_create(path.as_ptr(), ptr::null(), ptr::null(), 1, &raw mut handle) };
    assert!(err.is_null());
    let legacy = info(handle);
    unsafe { cz_destroy(handle) };
    let handle = create(&json!({ "model": model.model() })).unwrap();
    assert_eq!(info(handle)["options"], legacy["options"]);
    unsafe { cz_destroy(handle) };
}

#[test]
fn reset_answers_like_a_new_handle() {
    let model = TempModel::new("reset");
    let options = json!({ "model": model.model(), "table_free": true, "table_free_nodes": 50_000 });
    let request = fixture_request().to_string();
    let decision = |v: &Value| {
        (
            v["action"].clone(),
            v["candidates"].clone(),
            v["meta"]["cache_hit"].clone(),
        )
    };

    let fresh = create(&options).unwrap();
    let expected = decision(&call_json(cz_advise_json, fresh, &request).unwrap());
    unsafe { cz_destroy(fresh) };
    assert_eq!(expected.2, false);

    let handle = create(&options).unwrap();
    let first = decision(&call_json(cz_advise_json, handle, &request).unwrap());
    assert_eq!(first, expected);
    // The prepared scenario is reused until a reset discards it.
    let again = call_json(cz_advise_json, handle, &request).unwrap();
    assert_eq!(again["meta"]["cache_hit"], true);

    assert_eq!(unsafe { cz_reset(handle) }, ptr::null_mut());
    assert_eq!(
        decision(&call_json(cz_advise_json, handle, &request).unwrap()),
        expected
    );
    assert_eq!(info(handle)["status"], "ok");
    unsafe { cz_destroy(handle) };

    assert_eq!(take(unsafe { cz_reset(ptr::null()) }), "null handle");
}

fn trace_lines(path: &Path) -> Vec<Value> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn merge(prev: Option<&Value>, delta: &Value) -> Value {
    match (prev, delta) {
        (Some(Value::Object(before)), Value::Object(change)) => {
            let mut out = before.clone();
            for (k, v) in change {
                let merged = merge(before.get(k), v);
                out.insert(k.clone(), merged);
            }
            Value::Object(out)
        }
        (_, v) => v.clone(),
    }
}

#[test]
fn trace_writes_one_replayable_file_per_craft() {
    let model = TempModel::new("trace");
    let dir = model.0.join("traces");
    std::fs::create_dir_all(&dir).unwrap();
    for i in 0..4 {
        std::fs::write(dir.join(format!("20000101-000000-00{i}Z-1.jsonl")), "").unwrap();
    }
    std::fs::write(dir.join("notes.txt"), "").unwrap();
    let handle =
        create(&json!({ "model": model.model(), "table_free": true, "table_free_nodes": 50_000 }))
            .unwrap();
    let dir_c = c(&dir.to_string_lossy());
    let client = c("test-host");
    assert_eq!(
        unsafe { cz_trace(handle, dir_c.as_ptr(), 3, client.as_ptr()) },
        ptr::null_mut()
    );

    let mut first = fixture_request();
    first["craft_id"] = json!("craft-a");
    let mut second = first.clone();
    second["state"]["step"] = json!(2);
    let a = call_json(cz_advise_json, handle, &first.to_string()).unwrap();
    let b = call_json(cz_advise_json, handle, &second.to_string()).unwrap();
    assert_eq!(b["meta"]["cache_hit"], true);
    assert!(call_json(cz_advise_json, handle, "{").is_err());
    let mut other = first.clone();
    other["craft_id"] = json!("craft-b");
    // A new craft resets the handle: the prepared scenario is gone.
    let c_answer = call_json(cz_advise_json, handle, &other.to_string()).unwrap();
    assert_eq!(c_answer["meta"]["cache_hit"], false);
    assert_eq!(
        unsafe { cz_trace(handle, ptr::null(), 0, ptr::null()) },
        ptr::null_mut()
    );
    call_json(cz_advise_json, handle, &other.to_string()).unwrap();
    unsafe { cz_destroy(handle) };

    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "jsonl"))
        .collect();
    files.sort();
    // keep = 3: two old files went when the first craft started, one more for the second.
    assert_eq!(files.len(), 3);
    assert!(dir.join("notes.txt").exists());
    let ours: Vec<_> = files
        .iter()
        .filter(|p| !p.to_string_lossy().contains("20000101"))
        .collect();
    assert_eq!(ours.len(), 2);
    let recipe = first["recipe"]["recipe_id"].as_u64().unwrap();
    assert!(
        ours[0]
            .to_string_lossy()
            .ends_with(&format!("Z-{recipe}.jsonl"))
    );

    let lines = trace_lines(ours[0]);
    assert_eq!(lines.len(), 4);
    let head = &lines[0];
    assert_eq!(head["v"], 1);
    assert_eq!(head["client"], "test-host");
    assert_eq!(head["model"], "tiny-policy-v2.safetensors");
    assert_eq!(head["abi"], ABI_VERSION);
    assert_eq!(head["options"]["table_free"], true);
    assert_eq!(head["options"]["table_free_nodes"], 50_000);
    assert!(head["options"].get("model").is_none());
    assert!(head["sha256"].as_str().is_some_and(|s| s.len() == 64));
    assert!(head["time"].as_str().is_some_and(|s| s.ends_with('Z')));

    assert_eq!(lines[1]["req"], first);
    assert_eq!(lines[1]["res"], a);
    assert_eq!(lines[2]["req"], json!({ "state": { "step": 2 } }));
    assert_eq!(merge(Some(&lines[1]["req"]), &lines[2]["req"]), second);
    assert_eq!(merge(Some(&a), &lines[2]["res"]), b);
    assert_eq!(lines[3]["req"], json!("{"));
    assert!(lines[3]["err"].is_string());
    assert!(lines[3].get("res").is_none());

    let other_lines = trace_lines(ours[1]);
    assert_eq!(
        other_lines.len(),
        2,
        "calls after cz_trace(NULL) are not traced"
    );
    assert_eq!(other_lines[1]["req"], other);
    assert_eq!(other_lines[1]["res"], c_answer);
}
