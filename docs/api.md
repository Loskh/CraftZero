# CraftZero core library JSON API

CraftZero ships as an in-process native library (`craftzero_inference.dll`, `libcraftzero_inference.so`). It has no HTTP server. The [C header](../inference/include/craftzero.h) and [C# binding](../inference/bindings/CraftZero.cs) wrap the functions below; see [native inference](native-inference.md) for building and ownership rules.

## Build the champion library

```bash
cargo build --locked --release --manifest-path inference/Cargo.toml -p craftzero-inference --features "catalog,long-crafts,v8-tablefree-default"
```

- `long-crafts` sets the step limit to 128. Without it the limit is 80. The limit is fixed at build time; read `max_steps` from `cz_info_json` or `meta.max_steps` from advice.
- `v8-tablefree-default` sets the search preset (table-free handoff, horizon gate, `esc_soft`) and makes `table_free` default to `true`.
- `catalog` enables `cz_lookup_json` with an external `raphael_catalog.json`.

## `cz_create_json` options

`cz_create_json(options, &handle)` takes one JSON object. Only `model` is required, and unknown keys are errors.

```json
{"model": "v2r_xp04_nj025_750.safetensors", "catalog": "raphael_catalog.json", "threads": 0}
```

| Key | Default | Description |
| --- | --- | --- |
| `model` | required | Path to `.safetensors` weights |
| `catalog` | `null` | `raphael_catalog.json` for `cz_lookup_json` (needs the `catalog` feature) |
| `sims` | `512` | Default simulation budget when a request omits `sims` (`1..=2048`) |
| `threads` | `1` | Raphael solver threads (`0` = all logical cores, at most 256) |
| `table_free` | build preset | Build no Raphael DP tables and use the table-free handoff. `true` in `v8-tablefree-default` builds |
| `table_free_nodes` | `200000` | Simulated outcomes per handoff probe (`1000..=2000000`) |
| `uncertain_escape` | `false` | Enable `esc_soft` (roots with raw `p_success < 0.75`: temperature 1.6, FPU 0.05, width 24). Already on in `v8-tablefree-default` builds |
| `confident_budget` | `null` | Cap simulations at this value when the root prior is at least 0.85 and the value at least 0.96 |
| `low_value_threshold` | `null` | Also apply `confident_budget` when root `p_success <= P` (`0..=0.5`). No effect without `confident_budget` |
| `reuse_counts_toward_budget` | `false` | Count visits of a reused tree toward the budget |
| `cache_dir` | `null` | Solver table cache directory (ignored when `table_free` is on) |
| `cache_max_mb` | `2048` | Cache size limit (LRU) |

The lower-cost preset adds `"confident_budget": 64, "low_value_threshold": 0.03`. `cz_create(model, catalog, cache_dir, threads)` is the same as passing those four keys.

The library writes no logs. Callers that want a decision log record the request and response JSON themselves.

---

## `cz_info_json`

Returns model metadata, the resolved options and `status`. After a worker panic `status` is `"recovering"` until the next valid advice request resets the affected state.

```json
{
  "status": "ok",
  "abi_version": 2,
  "rules_version": "7.x-20261226.1",
  "max_steps": 128,
  "model": {
    "model_name": "<model_name from the weights>",
    "schema": "cz-policy-v2",
    "encoder": "policy128_v2",
    "input_dim": 128,
    "num_actions": 38,
    "step_penalty": 0.001,
    "sha256": "85d39c1248aabb06b3ed2070ac28c2e38992fde944228744ec11b7f2340b602d",
    "source_path": "v2r_xp04_nj025_750.safetensors",
    "backend": "safetensors-rust-gemm"
  },
  "options": {
    "sims": 512,
    "threads": 0,
    "table_free": true,
    "table_free_nodes": 200000,
    "cache_dir": null,
    "catalog": "raphael_catalog.json",
    "tuning": {}
  }
}
```

`model` also carries `hidden_dim`, `num_blocks`, `max_remaining_steps_scale` and `rules_version`. `options.tuning` is the full resolved search preset.

---
## `cz_advise_json`

Returns the recommended next action for a recipe, crafter stats and current state.

### Request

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
    "is_cosmic": true,
    "job_level": 100,
    "rlvl": 744,
    "conditions_flag": 995,
    "durability": 60,
    "quality": 22500,
    "progress": 9300,
    "quality_modifier": 100,
    "quality_divider": 180,
    "progress_modifier": 100,
    "progress_divider": 180,
    "stellar_steady_hand_charges": 0
  },
  "stats": {
    "craftsmanship": 5200,
    "control": 5000,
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
    "durability": 60,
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

`stats` holds the crafter's final attributes, including the specialist soul crystal (专家之证) bonus. The protocol has no delineation count: a `specialist` is assumed to carry three delineations.

- `observed_action` accepts action IDs `0..=37`, canonical names, and the aliases `WasteNot2` and `MasterMend` (case, underscore and space insensitive).
- `state_source` values `editor`, `recipe_note`, `rollout`, `preview` and `simulation` are isolated from the live craft session.

### Validation (returned as an error string)

- Malformed JSON or missing `recipe`, `stats` or `state`.
- `recipe.rlvl` and `recipe.is_cosmic` are required. The library does not resolve recipe identity; use `cz_lookup_json` to fill them.
- Recipe, stats and state values must fit the native ranges (for example `cp <= 2048`, `durability <= 255`, progress and quality `<= 65535`).
- `schema_version` must be `1` or `4` when provided.
- A numeric `observed_action` must be in `0..=37`.
- `material_miracle_available: true` requires `schema_version: 4` and excludes `material_miracle_remaining_seconds > 0`, which must be in `[0, 45]`.
- `state.condition` must be a valid condition ID.
- `stats.level >= 1`; `state.cp`, `stats.cp`, `recipe.quality` and `target_quality` must be nonnegative.
- `sims` must be in `1..=2048` when set.
- `recipe.durability`, `recipe.progress`, `recipe.progress_divider` and `recipe.quality_divider` must be positive.

### Response

Completed crafts, depleted durability and `state.step >= meta.max_steps` return `terminal: true`, `action: null` and `sims: 0`. For terminal states `can_finish` says whether progress reached the requirement.

```json
{
  "action": 18,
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
    "qub": 22500.0,
    "slb": 22.0,
    "root_value": 0.85
  },
  "candidates": [
    {"action": 18, "prob": 0.94, "prior": 0.81, "q_value": 0.85, "visits": 480, "is_safe": true}
  ],
  "meta": {
    "model_name": "<model_name>",
    "encoder": "policy128_v2",
    "num_actions": 38,
    "rules_version": "7.x-20261226.1",
    "decision_source": "search",
    "recipe_id": 36208,
    "rlvl": 744,
    "match_source": "provided",
    "cosmic": true,
    "base_progress": 290,
    "base_quality": 312,
    "target_quality": 22500,
    "max_steps": 128,
    "condition_source": "community:49",
    "cache_hit": false,
    "prepare_ms": 0.03,
    "miracle_available_effective": false
  }
}
```

The values above show the shape of a response, not a recorded solve. `sims` is the budget for this search, or zero when search is skipped. `sims_executed` counts new simulations only; a single legal action needs none. Candidate `visits` can include earlier turns. In table-free mode `qub` and `slb` come from the on-demand table-free bounds.

### Action ID reference (`0..=37`)

| ID | Canonical Name | CN Name | ID | Canonical Name | CN Name |
| --- | --- | --- | --- | --- | --- |
| `0` | `BasicSynthesis` | 制作 | `19` | `Reflect` | 闲静 |
| `1` | `CarefulSynthesis` | 模范制作 | `20` | `MastersMend` | 精修 |
| `2` | `RapidSynthesis` | 高速制作 | `21` | `ImmaculateMend` | 巧夺天工 |
| `3` | `Groundwork` | 坯料制作 | `22` | `Manipulation` | 掌握 |
| `4` | `PrudentSynthesis` | 俭约制作 | `23` | `TricksOfTheTrade` | 秘诀 |
| `5` | `IntensiveSynthesis` | 集中制作 | `24` | `WasteNot` | 俭约 |
| `6` | `BasicTouch` | 加工 | `25` | `WasteNotII` | 长期俭约 |
| `7` | `StandardTouch` | 中级加工 | `26` | `Veneration` | 崇敬 |
| `8` | `AdvancedTouch` | 上级加工 | `27` | `Innovation` | 改革 |
| `9` | `HastyTouch` | 仓促 | `28` | `GreatStrides` | 阔步 |
| `10` | `DaringTouch` | 冒进 | `29` | `FinalAppraisal` | 最终确认 |
| `11` | `ByregotsBlessing` | 比尔格的祝福 | `30` | `TrainedPerfection` | 工匠的绝技 |
| `12` | `PreciseTouch` | 集中加工 | `31` | `Observe` | 观察 |
| `13` | `PrudentTouch` | 俭约加工 | `32` | `HeartAndSoul` | 专心致志 |
| `14` | `PreparatoryTouch` | 坯料加工 | `33` | `CarefulObservation` | 设计变动 |
| `15` | `TrainedFinesse` | 工匠的神技 | `34` | `QuickInnovation` | 快速改革 |
| `16` | `RefinedTouch` | 精炼加工 | `35` | `StellarSteadyHand` | 宇宙稳手 |
| `17` | `DelicateSynthesis` | 精密制作 | `36` | `TrainedEye` | 工匠的神速技巧 |
| `18` | `MuscleMemory` | 坚信 | `37` | `MaterialMiracle` | 奇迹之材 |

---

## `cz_lookup_json`

Searches the catalog loaded at creation and returns parameters compatible with the request's `recipe` object. The query is a JSON object such as `{"recipe_id":37391,"level":100}`. At least one filter is required.

| Key | Description |
| --- | --- |
| `recipe_id` | Exact recipe ID |
| `item_id` | Target item ID |
| `job_id` | Catalog job index `0..=7` or FFXIV `ClassJob` ID `8..=15` |
| `durability` | Durability at `level` |
| `progress` | Max progress at `level` |
| `quality` | Max quality at `level` |
| `level` | Crafter level for level-adjusted recipes (default `100`) |
| `limit` | Maximum matches (`1..=100`, default `20`) |

```json
{
  "matches": [
    {
      "recipe_id": 36208,
      "job_id": 0,
      "class_job_id": 8,
      "item_id": 48311,
      "is_expert": true,
      "is_cosmic": true,
      "job_level": 100,
      "rlvl": 744,
      "conditions_flag": 995,
      "durability": 60,
      "progress": 9300,
      "quality": 22500,
      "progress_divider": 180,
      "progress_modifier": 100,
      "quality_divider": 180,
      "quality_modifier": 100,
      "stellar_steady_hand_charges": 0
    }
  ],
  "total": 1
}
```
