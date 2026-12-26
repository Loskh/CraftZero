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
| `--overlay-dir` | auto-detect / embedded | Optional directory override for `/overlay` static assets (checks `<exe_dir>/overlay`, then `./overlay`, else embedded) |

All HTTP endpoints include permissive CORS headers (`Access-Control-Allow-Origin: *`, `Access-Control-Allow-Methods: GET, POST, OPTIONS`, `Access-Control-Allow-Headers: Content-Type`) and handle `OPTIONS` preflight with `204 No Content`.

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

- `observed_action` accepts CraftZero numeric action IDs (`0..=37`), canonical action names, and aliases `WasteNot2` and `MasterMend` (case/underscore/space insensitive).
- `state_source` values `"editor"`, `"recipe_note"`, `"rollout"`, `"preview"`, and `"simulation"` are isolated from the live craft session state.

### Validation Rules (`422 Unprocessable Entity`)

- Malformed JSON or missing required fields (`recipe`, `stats`, `state`).
- `schema_version` must be `1` or `4` (when provided).
- `observed_action` (when numeric) must be in `0..=37`.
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

`action` and `candidates[*].action` return the job-independent CraftZero action enum ID (`0..=37`, or `null` when `terminal` is `true`).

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
    "qub": 18000.0,
    "slb": 22.0,
    "root_value": 0.85
  },
  "candidates": [
    {
      "action": 18,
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

### Action ID Reference (`0..=37`)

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

## `GET /recipes/lookup`

Searches the embedded/loaded `RaphaelCatalog` and returns full `RecipePayload`-compatible parameters.

Query parameters (at least one filter is required):

| Param | Description |
| --- | --- |
| `recipe_id` | Exact recipe ID |
| `item_id` | Target item ID |
| `job_id` | Crafter job ID: accepts either catalog index `0..=7` or FFXIV `ClassJob` ID `8..=15` (auto-normalized) |
| `durability` | Recipe durability at `level` |
| `progress` | Recipe max progress at `level` |
| `quality` | Recipe max quality at `level` |
| `level` | Crafter level for level-adjusted recipes (default `100`) |
| `limit` | Maximum matches returned (`1..=100`, default `20`) |

Example response (`200 OK`):

```json
{
  "matches": [
    {
      "recipe_id": 36208,
      "job_id": 0,
      "class_job_id": 8,
      "item_id": 44000,
      "is_expert": true,
      "is_cosmic": false,
      "job_level": 100,
      "rlvl": 740,
      "conditions_flag": 15,
      "durability": 70,
      "progress": 6600,
      "quality": 18000,
      "progress_divider": 270,
      "progress_modifier": 100,
      "quality_divider": 165,
      "quality_modifier": 100,
      "stellar_steady_hand_charges": 0
    }
  ],
  "total": 1
}
```

---

## `GET /overlay`

Serves the zero-build ACT OverlayPlugin web overlay (`overlay/`), embedded directly in `craftzero-serve` (with optional disk override via `--overlay-dir`, `<exe_dir>/overlay`, or `./overlay`).

ACT OverlayPlugin setup:
1. Start `craftzero-serve`.
2. In ACT -> **OverlayPlugin** -> **New** -> Type: `Custom` / Preset: `MiniParse`.
3. Set the URL to `http://127.0.0.1:8765/overlay/` (`/overlay` redirects here automatically while preserving query parameters such as `?OVERLAY_WS=...`).
4. By default the overlay displays only the recommended action icon (loaded via `xivapi-v2.xivcdn.com` with fallbacks to `v2.xivapi.com` and `cafemaker.wakingsands.com`), Chinese action name, a target quality tier dropdown (`0 品质` / `满品质` for regular recipes, plus the three collectability tiers for collectables mapped to `target_quality`), and three toggle checkboxes: **专家技能** (`specialist`), **宇宙稳手** (`stellar_steady_hand`), and **奇迹之材** (`material_miracle`).
5. Hover the top-right corner and click `⚙` to configure player stats (craftsmanship/control/Manipulation/Splendorous), run `Synthesis` / `CraftZeroExtension` probes, or trigger a preview test call.

### ACT Extension (`act-extension/CraftZeroExtension.dll`)

Because CN OverlayPlugin's bundled `FFXIVClientStructs` (6.4 offsets) returns `null` for `getFFXIVCSAddonSlow('Synthesis')`, `act-extension/` provides a zero-opcode-maintenance ACT plugin adapted from `CactbotExtension` (with `MapEffect` / `OpcodeManager` removed):

- Matches crafting IPC packets by constant `EventId == 0x000A0001` and `ActorID` (no opcode updates required across patches).
- Dispatches `onCraftZeroEvent` (`start` / `step` / `end` / `cancel`) and exposes `getCraftZeroState` for probe diagnostics.
- Build with `dotnet build act-extension/CraftZeroExtension.csproj -c Release` (pass `-p:ActDir=<ACT_DIR>` if installed elsewhere), then load `act-extension/bin/Release/net48/CraftZeroExtension.dll` in ACT's plugin list.
