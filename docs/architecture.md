# CraftZero Architecture

This document describes the V2 champion stack (`cz-policy-v2`). Training commands are in the [reproduction guide](reproduce-en.md), and acceptance rules are in the [evaluation protocol](evaluation-en.md).

## Module layout

```text
CraftZero/
├── inference/          # Rust workspace (11 crates)
│   └── crates/
│       ├── raphael-sim/          # FFXIV crafting simulator core (Raphael)
│       ├── raphael-solver/       # Finish / quality upper bound / step lower bound solvers, cache I/O
│       ├── craftzero-core/       # Rules 7.x, oracle, disk cache
│       ├── craftzero-nn/         # Policy encoders and pure-Rust SIMD safetensors backends
│       ├── craftzero-search/     # Gumbel Sequential Halving MCTS, handoff, table-free oracle, sessions
│       ├── craftzero-data/       # Recipe catalog loading, matching and lookup
│       ├── craftzero-engine/     # Shared request protocol and advice execution
│       ├── craftzero-inference/  # C ABI for in-process use
│       ├── craftzero-serve/      # HTTP server (/health, /advise, /recipes/lookup), JSONL logger
│       ├── craftzero-bench/      # Paired evaluation, trajectory collection, native vector environment
│       └── craftzero-ffi/        # cdylib `craftzero_solver` for Python
├── datagen/            # Python: simulator, scenarios, PPO trainer and `craftzero` CLI
├── training/           # Python: earlier V1 training loop and safetensors export
├── scripts/            # Opening fit, search collection and compile, paired evaluation
├── configs/            # champion_v2.yaml, champion_v2_smoke.yaml and dataset configs
├── data/               # Recipe, equipment and frozen benchmark tables
└── tests/              # Python test suite
```

## State encoding: `cz-policy-v2`

The encoder (`policy128_v2`) produces 128 inputs and the policy covers 38 actions. It describes a time-homogeneous pure MDP:

- `x[15]`, the fraction of the step budget left, is always 0. Only `x[11]` (first step), which governs rules, remains.
- `x[57]`, the `recipe.is_expert` flag, is always 0. Trained Eye eligibility, `force_normal` and the condition transition distribution stay in the input because they change the dynamics.

The step limit (128) belongs to the environment and the search, not to the network. Training reads these features from the native Rust vector environment (`craftzero_env`).

## Network

| Part | Shape |
| --- | --- |
| Input projection | Linear 128 → 512 |
| Trunk | 4 residual blocks: LayerNorm, Linear, SiLU, Linear |
| Policy head `p_head` | LayerNorm, SiLU, Linear 512 → 38 |
| Value network `v_mlp` | `SiLU(LayerNorm(h))` concatenated with the raw input, then Linear 640 → 256, SiLU, Linear 256 → 4 |

That is 2,358,058 parameters. The value network is a separate nonlinear MLP with a skip connection from the raw state. Its outputs are the return estimate, the success logit, the quality ratio and the remaining steps (scaled by 40).

## Search

- **Safety mask.** The progress-only `FinishSolver` removes actions after which progress could no longer be completed.
- **Gumbel Sequential Halving chance-node MCTS.** Decision nodes and chance nodes (action success or failure × next condition) are explicit, with a transposition table and tree reuse between turns.
- **Horizon gate.** Because the network has no step input, the search discounts leaves and root priors that approach the step limit (`horizon_scale = 4`, `horizon_prior_min = 0.3`).
- **Careful Observation passthrough.** When it is the raw policy argmax over the safe mask, it is played immediately.
- **Gated uncertain-root prior escape (`esc_soft`).** When the root's raw `p_success` is below 0.75, interior priors are softened (temperature 1.6), FPU reduction drops to 0.05 and root candidate width grows to 24.
- **Budget controls (optional).** `confident_budget` caps simulations on confident roots. With `low_value_threshold`, it also caps them on roots that are already nearly lost.

## Table-free mode

`--table-free` builds no Raphael quality-upper-bound or step-lower-bound DP table.

- The **zero-table oracle** (`oracle_without_tables`) provides the rules and a progress-only finisher.
- `TableFreeBounds` computes quality and step bounds on demand. Without tables, these replace the solver's values in responses and leaf checks.
- `TableFreeHandoffController` runs a node-bounded beam search for a fixed finishing suffix. It commits a plan only after verifying it on every chance branch (200,000 simulated outcomes per probe). On `force_normal` recipes it re-plans on Excellent branches. A background probe looks for an opening route from the initial state.

Plans are bounded by node counts rather than wall-clock time, so handoff decisions do not depend on machine load. See the [evaluation protocol](evaluation-en.md) for measured parity and cost.

## Build presets

| Features | Search preset | Used by |
| --- | --- | --- |
| none | Library defaults | Trajectory collection (it passes tuning explicitly) |
| `v6-default` | Raphael tables, 25,000-node handoff probe, horizon gate | Previous-generation reference |
| `v8-tablefree-default` | Table-free handoff, horizon gate, `esc_soft` | Champion serving and evaluation |

`long-crafts` raises the server and C ABI step limit from 80 to 128. The server's table-free oracle is a runtime switch: pass `--table-free` as well as building with the preset.

## Inference pipeline

1. **Recipe and stats resolution.** `craftzero-serve` embeds the recipe catalog. `--catalog <path>` or `<exe_dir>/raphael_catalog.json` override it. The [native API](native-inference.md) takes resolved recipe values.
2. **Weights.** Pass `--model <path>`. `craftzero-nn` loads `cz-policy-v2` fp32 safetensors, validates the metadata and rejects unexpected tensors.
3. **Oracle and search.** As above.
4. **Sessions.** An LRU cache keeps per-craft trees, isolates preview requests (`editor`, `recipe_note`, `rollout`, `preview`, `simulation`) and supports prediction rollback.

## Persistent solver cache (table mode only)

Without `--table-free`, `craftzero-serve` stores solver tables on disk in the block-compressed `CZSC0004` format (Zstd, parallel encode and decode), written atomically and evicted by LRU above `--cache-max-mb`. Table-free mode does not use the cache.

## Concurrency note

`PersistentSolver` uses Rayon internally. Never call it from inside an outer Rayon `into_par_iter()` while holding a `RwLock::write()` guard, which can deadlock. Use OS threads with `ScenarioOracle::fork_worker()` (as `craftzero-bench` does) or serialize access behind a `Mutex` (as `craftzero-serve` does).
