# CraftZero

Neural-guided MCTS crafting solver for Final Fantasy XIV (7.x), combining **Raphael** deterministic lower/upper-bound certificates with a decomposed-value policy/value network and Gumbel Sequential Halving search.

This repository is organized into three modules:

| Module | Language | Purpose |
| --- | --- | --- |
| [`inference/`](inference/) | **Rust** | Zero-dependency standalone inference server (`craftzero-serve`), search engine, persistent disk cache (`CZSC0003`), parity/benchmark CLI (`craftzero-bench`), and Python FFI (`craftzero-ffi`) |
| [`datagen/`](datagen/) | **Python** | Self-play / episode generation and replay dataset pipeline |
| [`training/`](training/) | **Python** | Network training, model souping, evaluation, and `.pt` → `.safetensors` export |

> **v1 Release Status**: The standalone Windows Rust inference engine (`craftzero-serve`) is the primary v1 deliverable. It ships with the embedded FFXIV recipe catalog (13,892 recipes, gzip-compressed inside the binary) and runs pure-Rust SIMD MLP inference with no Python, PyTorch, or CUDA runtime required.

---

## Quick Start (Windows v1 Inference Server)

Download or unpack the release bundle (`craftzero-serve-win-x64/`) containing:

- `craftzero-serve.exe` — Generic `x86-64` + PGO + fat LTO (safe default for any 64-bit CPU)
- `craftzero-serve-avx2.exe` — `x86-64-v3` (AVX2/FMA) + PGO + fat LTO (recommended for most modern CPUs)
- `craftzero-serve-avx512.exe` — `x86-64-v4` (AVX-512) + PGO + fat LTO (Zen 4/5 & AVX-512 Intel CPUs)
- `exit44_soup.safetensors` — Model weights (`cz-v4.1`, fp32, 15.06 MB)

Start the server:

```powershell
.\craftzero-serve-avx2.exe
```

Default settings:
- Listens on `http://127.0.0.1:8765`
- Auto-discovers `exit44_soup.safetensors` beside the executable
- Uses the embedded gzip recipe catalog (override with `--catalog` or placing `raphael_catalog.json` beside the `.exe`)
- Uses `--sims 512` by default
- Persists Raphael solver precomputation tables in `<exe_dir>\cache\solver` (`--cache-max-mb 2048`, disable with `--no-cache`)
- Writes daily JSONL logs to `logs/serve` (disable with `--no-log`)

Health check:

```powershell
curl http://127.0.0.1:8765/health
```

ACT OverlayPlugin URL (minimal icon + skill name + specialist / stellar / miracle toggles):

```text
http://127.0.0.1:8765/overlay/
```

For CN clients where OverlayPlugin's `getFFXIVCSAddonSlow('Synthesis')` returns `null`, build and load `act-extension/CraftZeroExtension.dll` (zero-opcode crafting packet extension adapted from `CactbotExtension`, with `MapEffect` removed). See [docs/serve-api.md](docs/serve-api.md) for the full HTTP wire protocol, recipe lookup API, overlay/extension setup, and CLI reference.

---

## Model: `exit44_soup` (`cz-v4.1`)

| Property | Value |
| --- | --- |
| Schema | `cz-v4.1` |
| Encoder | `C` (`input_dim = 131`) |
| Architecture | Residual MLP (`hidden_dim = 512`, `num_blocks = 6`, `3,763,754` params) |
| Action Space | `38` actions |
| Value Mode | `decomposed` (`p_success`, `rem_steps`, `expected_quality_ratio`) |
| Step Penalty | `0.001` (`max_remaining_steps_scale = 60.0`) |
| Rules Version | `7.x-20261226.1` |
| Weights Format | `safetensors` (fp32, 15.06 MB) |

---

## Verified Benchmarks (AMD Ryzen 5 9600X)

### Parity vs Python Reference

All three PGO builds (`generic`, `avx2`, `avx512`) pass parity checks against the Python reference:

| Suite | Samples | Result |
| --- | --- | --- |
| `rules_10k` | 10,000 | `mismatches=0`, `max_dist_diff=0.000e0` |
| `robust_dominated_200` | 200 | `mismatches=0` |
| `oracle_encoder_nn_1k` | 999 | `ora_m=0`, `hb_m=0`, `safe_m=0`, `max_feat=0.000e0`, `max_logit=6.199e-6`, `max_ps=7.004e-7`, `max_rem=4.578e-5 (rel=2.658e-6)`, `max_eq=5.364e-7` |

### `val_7x` Simulation Budget Scaling (128 seeds, 18 cases, 6,912 crafts)

Measured with `craftzero-serve` / `craftzero-bench` (`avx512 + PGO`, single-thread uncontended turn latency):

| `sims` | Macro HQ | Recipe | Gear | Distribution | Bust | Lost Guar. | Avg Steps | `lat_1t` p50 | `lat_1t` p95 | `lat_1t` p99 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 192 | 91.90% | 90.23% | 97.66% | 87.81% | 0.00% | 0 | 30.63 | 12.18 ms | 38.85 ms | 117.30 ms |
| **512 (default)** | **93.42%** | **92.77%** | **98.12%** | **89.38%** | **0.00%** | **0** | **30.66** | **31.62 ms** | **38.50 ms** | **51.78 ms** |
| 1024 | 93.95% | 94.04% | 98.44% | 89.38% | 0.00% | 0 | 30.22 | 63.46 ms | 77.88 ms | 91.03 ms |

### PGO + Multi-Target SIMD Comparison (Ryzen 5 9600X)

| Binary | `batch=1` p50 | `batch=1` p95 | `batch=8` p50 | `batch=8` p95 | 1T Turn p50 | Size |
| --- | --- | --- | --- | --- | --- | --- |
| `generic` (`x86-64`) + PGO | 3.546 ms | 4.942 ms | 0.662 ms | 0.792 ms | 12.09 ms | ~3.63 MB |
| `avx2` (`x86-64-v3`) + PGO | **0.139 ms** | **0.217 ms** | **0.615 ms** | **0.866 ms** | **11.87 ms** | ~3.63 MB |
| `avx512` (`x86-64-v4`) + PGO | 0.155 ms | 0.258 ms | 0.650 ms | 1.027 ms | 12.02 ms | ~3.63 MB |

### Persistent Solver Disk Cache (`CZSC0003`, Async Write)

Parallel block-level slot-diff + progress-dictionary + Zstd (level 1) binary cache cuts cache size by **~4×** vs. raw flat dumps while preserving parallel zero-per-slot-alloc warm loads directly into `BumpPool`:

| Recipe ID | Type | Cache Size | Cold Build | Warm Load | Speedup |
| --- | --- | --- | --- | --- | --- |
| `37391` | Cosmic | 39.5 MB | 756.1 ms | 64.6 ms | **11.7×** |
| `36208` | Expert | 60.1 MB | 1090.0 ms | 92.3 ms | **11.8×** |
| `37002` | Heavy Expert | 262.9 MB | 5172.6 ms | 355.3 ms | **14.6×** |

---

## Building from Source

```powershell
# Standard release build
cargo build --manifest-path inference/Cargo.toml --release -p craftzero-serve -p craftzero-ffi

# Multi-target PGO + fat LTO (requires llvm-tools-preview via rustup)
powershell -NoProfile -ExecutionPolicy Bypass -File inference/scripts/build_release.ps1 -Targets generic,avx2,avx512
```

For Python development (`datagen/` and `training/`):

```powershell
ruff check datagen/ training/ tests/
pytest -q tests/
```

See [docs/architecture.md](docs/architecture.md) for crate boundaries, cache layout, and export details.

---

## Licenses

- CraftZero code: [MIT License](LICENSE)
- Vendored/adapted Raphael solver crates (`raphael-sim`, `raphael-solver`): [MIT License](LICENSE-RAPHAEL)
