# CraftZero Architecture

## Module Layout

CraftZero splits data generation, training, and user-facing inference into three decoupled components:

```text
CraftZero/
├── inference/          # Rust workspace (11 crates) — v1 standalone release
│   ├── crates/
│   │   ├── raphael-sim/        # FFXIV crafting simulator core (Raphael)
│   │   ├── raphael-solver/     # Finish/QualityUB/StepLB solvers + CZSC0003 cache I/O
│   │   ├── craftzero-core/     # Rules 7.x, encoder C (131-dim), oracle, disk cache
│   │   ├── craftzero-nn/       # NeuralBackend trait + pure-Rust SIMD SafetensorsMlp (gemm)
│   │   ├── craftzero-search/   # Gumbel SH MCTS, handoff controller, session & LRU caches
│   │   ├── craftzero-data/     # Optional snapshot loader, recipe matching and lookup
│   │   ├── craftzero-engine/   # Shared request protocol and advice execution
│   │   ├── craftzero-inference/ # C ABI for direct input, optional external catalog
│   │   ├── craftzero-serve/    # Axum HTTP server (/health, /advise), JSONL logger, CLI
│   │   ├── craftzero-bench/    # Paired evaluation of frozen and generated panels
│   │   └── craftzero-ffi/      # cdylib (`craftzero_solver`) for Python interop
│   └── scripts/build_release.ps1
├── datagen/            # Python package (PEP 420 namespace `craftzero`)
├── training/           # Python package (PEP 420 namespace `craftzero`, `export_weights.py`)
├── configs/            # Training/evaluation configuration files
├── data/               # Recipe, equipment, quality and historical benchmark tables
└── tests/              # Python test suite
```

## Training pipeline

The [training guide](training-en.md) covers the public CLI, the weight-free Raphael teacher, ExIt, data splits and paired evaluation. Training and in-game deployment share the simulation rules, encoder and action order.

## Inference Pipeline

1. **Recipe & Stats Resolution**:
   - The [native API](native-inference.md) accepts resolved recipe values including the level row and cosmic flag. Its default build has no catalog dependency.
   - `craftzero-serve` embeds the gzipped FFXIV recipe catalog (`106.8 KB`, 13,892 recipes) inside the executable.
   - Override precedence: `--catalog <path>` → `<exe_dir>/raphael_catalog.json` → embedded gzip.
   - Model weights resolution: `--model <path>` → `<exe_dir>/exit44_soup.safetensors` → `./exit44_soup.safetensors` → `./runs/v4/exit44_soup/exit44_soup.safetensors`.
2. **Oracle & Certificate Layer (`craftzero-core` + `raphael-solver`)**:
   - In-process `MidstateSolver` + `ScenarioOracle` computes `can_finish`, `quality_ub`, `step_lb`, and `finish_progress_ub`.
   - `FinishSolver` handles progress-only completion proofs and safe action masking.
   - `StrictHandoffController` detects `robust_dominated` states and can fall back to deterministic Raphael macro execution once guaranteed.
   - `AsyncCertificateProbe` runs on an isolated single-thread worker to avoid contention.
3. **Neural Backend (`craftzero-nn`)**:
   - Defines the `NeuralBackend` trait so future versions can plug in alternative backends (e.g., ONNX Runtime / GPU) without altering search logic.
   - v1 uses `SafetensorsMlp`: loads `cz-v4.1` fp32 weights via `safetensors` + `sha2`, uses `gemm` and iterator-zipped FMA loops with thread-local scratch buffers for LLVM AVX2/AVX-512 auto-vectorization.
   - Computes masked softmax with co-suppression and decomposed value composition (`p_success`, `rem_steps`, `expected_quality_ratio`).
4. **Search (`craftzero-search`)**:
   - Arena-indexed Gumbel Sequential Halving MCTS with transposition table and tree reuse (`advance_root_any`).
   - Session manager maintains LRU caches, isolates preview requests (`editor`, `recipe_note`, `rollout`, `preview`, `simulation`), and supports prediction rollback.

## Model Format (`cz-v4.1` / `exit44_soup`)

| Field | Value |
| --- | --- |
| Format | `.safetensors` (fp32, 15.06 MB, 3,763,754 parameters) |
| Schema | `cz-v4.1` |
| Encoder | `C` (`input_dim = 131`) |
| Hidden / Blocks | `512` / `6` residual blocks |
| Actions | `38` |
| Value Mode | `decomposed` (`step_penalty = 0.001`, `max_remaining_steps_scale = 60.0`) |
| Rules Version | `7.x-20261226.1` |

## Persistent Solver Disk Cache (`CZSC0003`)

Large expert and cosmic recipes require solving expensive `QualityUpperBound`, `StepLowerBound`, and `Finish` tables. To avoid recomputing them across restarts while keeping disk usage ~4× smaller than raw flat dumps, `raphael-solver` serializes them into a parallel block-compressed binary format:

- **Magic Header**: `b"CZSC0003"` followed by `SolverSettings`, `extra_cp_headroom`, and `disable_iq_quality_lut`.
- **Cache Key**: `SHA-256("CZSC0003" || SolverSettings || headroom || disable_iq_lut)`.
- **Slot-Diff + Progress Dictionary + Parallel Zstd**: `QualityUbSolver` templates are grouped into 128-template blocks, encoded via adjacent-CP merge-diff (`KEEP`/`DROP`/`UPDATE_Q`/`INSERT_NEW` 2-bit ops + sorted progress dictionary + fast prefix-coded `u16` deltas), and compressed/decompressed in parallel with Rayon + Zstd (level 1). `StepLbSolver` and `FinishSolver` use delta-encoded Zstd blocks.
- **Per-Block Arena Load**: Each block decodes in parallel directly into a single contiguous `BumpPool::alloc_slice_fill` slab (zero per-slot heap allocations; identical adjacent CP slots share slice pointers).
- **Atomic & Async Persistence**: Writes go to a `.tmp` file and atomically rename into place. `craftzero-serve` enables `with_async_write(true)` so HTTP responses return immediately after cold solve while caching finishes in the background.
- **Eviction**: LRU eviction by file modification time when total directory size exceeds `--cache-max-mb` (default `2048` MB).

## Multi-Target PGO Builds

`inference/scripts/build_release.ps1` builds three fat-LTO release variants using `llvm-tools-preview`:

| Target Flag | Rust `target-cpu` | Output Binary |
| --- | --- | --- |
| `generic` | default (`x86-64`) | `craftzero-serve-win-x64.exe` |
| `avx2` | `x86-64-v3` | `craftzero-serve-win-x64-avx2.exe` |
| `avx512` | `x86-64-v4` | `craftzero-serve-win-x64-avx512.exe` |

Reuse an existing merged profile (`inference/target/pgo-data/merged.profdata`) with `-SkipProfileCollect`.

## Concurrency Note

`PersistentSolver` uses Rayon internally. Never invoke it from inside an outer Rayon `into_par_iter()` while holding a `RwLock::write()` guard, as that can deadlock. Use `std::thread::scope` OS threads with `ScenarioOracle::fork_worker()` (as in `craftzero-bench`) or serialize access behind a `Mutex` (as in `craftzero-serve`).
