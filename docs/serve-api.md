# CraftZero HTTP Serve API (`craftzero-serve`)

`craftzero-serve` exposes a Craftimizer-compatible local HTTP JSON API on `http://127.0.0.1:8765` by default.

## CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `--host` | `127.0.0.1` | Listen host address |
| `--port` | `8765` | Listen TCP port |
| `--model` | auto-discover | Path to `.safetensors` weights (`<exe_dir>/exit44_soup.safetensors` → `./exit44_soup.safetensors` → `./runs/v4/exit44_soup/exit44_soup.safetensors`) |
| `--catalog` | embedded gzip | Optional override path to `raphael_catalog.json` (also checks `<exe_dir>/raphael_catalog.json`) |
| `--sims` | `512` | Default MCTS simulation budget per turn (overridable per request in `1..=2048`) |
| `--threads` | `0` | Worker threads for Raphael `PersistentSolver` precomputation (`0` = all logical cores) |
| `--cache-dir` | `<exe_dir>/cache/solver` | Persistent `CZSC0003` disk cache directory |
| `--cache-max-mb` | `2048` | Max disk cache size in MB (LRU eviction) |
| `--no-cache` | `false` | Disable persistent solver disk cache |
| `--log-dir` | `logs/serve` | Directory for daily JSONL advice logs |
| `--no-log` | `false` | Disable JSONL logging |

---

## `GET /health`

Returns server readiness, active model metadata, rules version, catalog source, and cache configuration.

After a worker panic, `/health` returns `503` with `status: "unavailable"` until the next valid advice request resets the affected in-memory state.

Example response (`200 OK`):

```json
{
  "status": "ok",
  "checkpoint": "exit44_soup.safetensors",
  "model": {
    "name": "exit44_soup",
    "epoch": null,
    "sha256": "<sha256>",
    "encoder": "C",
    "input_dim": 131,
    "num_actions": 38,
    "value_mode": "decomposed",
    "schema_version": "cz-v4.1",
    "backend": "safetensors-rust-gemm"
  },
  "server": {
    "rules_version": "7.x-20261226.1",
    "default_sims": 512,
    "oracle_threads": 0,
    "target_step_penalty": 0.001,
    "catalog_recipes": 13892,
    "catalog_source": "embedded:gzip",
    "disk_cache_enabled": true,
    "cache_dir": "C:\\path\\to\\cache\\solver"
  }
}
```

---

## `POST /advise`

Computes the recommended next crafting action for a given recipe, crafter stats, and current simulation state.

### Request Body

```json
{
  "schema_version": 4,
  "craft_id": "optional-session-id",
  "state_source": "live",
  "observed_action": null,
  "starting_quality": 0,
  "target_quality": null,
  "sims": 512,
  "recipe": {
    "recipe_id": 36208,
    "is_expert": true,
    "job_level": 100,
    "rlvl": 740,
    "conditions_flag": 15,
    "durability": 70,
    "quality": 18000,
    "progress": 6600,
    "quality_modifier": 100,
    "quality_divider": 165,
    "progress_modifier": 100,
    "progress_divider": 270,
    "stellar_steady_hand_charges": 0
  },
  "stats": {
    "craftsmanship": 5000,
    "control": 4500,
    "cp": 640,
    "level": 100,
    "manipulation": true,
    "splendorous_buff": false,
    "specialist": false
  },
  "state": {
    "step": 0,
    "progress": 0,
    "quality": 0,
    "durability": 70,
    "cp": 640,
    "condition": 0,
    "inner_quiet": 0,
    "muscle_memory": 0,
    "waste_not": 0,
    "veneration": 0,
    "innovation": 0,
    "great_strides": 0,
    "manipulation": 0,
    "final_appraisal": 0,
    "stellar_steady_hand": 0,
    "trained_perfection_active": false,
    "trained_perfection_used": false,
    "heart_and_soul_active": false,
    "heart_and_soul_used": false,
    "quick_innovation_used": false,
    "careful_obs_used": 0,
    "stellar_steady_hand_charges": 0,
    "expedience_active": false,
    "combo": 0,
    "material_miracle_available": false,
    "material_miracle_remaining_seconds": 0.0
  }
}
```

#### Action Name Aliases & Preview Sources

- `observed_action` accepts both canonical action names and aliases `WasteNot2` and `MasterMend` (case/underscore/space insensitive).
- `state_source` values `"editor"`, `"recipe_note"`, `"rollout"`, `"preview"`, and `"simulation"` are isolated from the live craft session state.

### Validation Rules (`422 Unprocessable Entity`)

- Malformed JSON or missing required fields (`recipe`, `stats`, `state`).
- `schema_version` must be `1` or `4` (when provided).
- `material_miracle_available: true` requires `schema_version: 4`.
- `material_miracle_remaining_seconds` must be finite and within `[0, 45]`.
- `material_miracle_available: true` and `material_miracle_remaining_seconds > 0` cannot both be set.
- `state.condition` must be a valid condition enum ID.
- `stats.level` must be at least 1 and `state.cp` must be nonnegative.
- `target_quality` (when set) must be `>= 0`.
- `sims` (when set) must be in `1..=2048`.
- `recipe.durability`, `recipe.progress`, `recipe.progress_divider`, and `recipe.quality_divider` must be positive.

### Response Body (`200 OK`)

Completed crafts, depleted durability, and `state.step >= 80` return `terminal: true`, `action: null`, and `sims: 0`. For terminal states, `can_finish` indicates whether progress reached the recipe requirement.

```json
{
  "action": "MuscleMemory",
  "terminal": false,
  "elapsed_ms": 31.6,
  "can_finish": true,
  "sims": 512,
  "sims_executed": 512,
  "value_mode": "decomposed",
  "heads": {
    "value": 0.85,
    "p_success": 0.92,
    "rem_steps": 28.4,
    "expected_quality_ratio": 0.98,
    "can_finish": true,
    "qub": 18000.0,
    "slb": 22.0,
    "root_value": 0.85
  },
  "candidates": [
    {
      "action": "MuscleMemory",
      "prob": 0.94,
      "prior": 0.81,
      "q_value": 0.85,
      "visits": 480,
      "is_safe": true
    }
  ],
  "meta": {
    "model_name": "exit44_soup",
    "encoder": "C",
    "num_actions": 38,
    "rules_version": "7.x-20261226.1",
    "decision_source": "search",
    "recipe_id": 36208,
    "rlvl": 740,
    "match_source": "recipe_id",
    "cosmic": false,
    "base_progress": 210,
    "base_quality": 290,
    "target_quality": 18000,
    "condition_source": "expert_7x",
    "cache_hit": false,
    "prepare_ms": 56.7,
    "miracle_available_effective": false
  }
}
```

`sims` is the budget for this search, or zero when the server skips search.
`sims_executed` counts new simulations only. A single legal action needs zero
simulations. Candidate `visits` can include earlier turns.
