# Reproducing `v2r_xp04_nj025_750`

[简体中文](reproduce.md) · [Evaluation protocol](evaluation-en.md) · [Training config](../configs/v2r_xp04_nj025_750.yaml) · [Training record](v2r_xp04_nj025_750/lineage.json)

Path A evaluates and serves the weights from the release bundle. Path B trains from random weights. Run every command from the repository root.

## Requirements

- Rust 1.85 or newer (edition 2024).
- Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). Run `uv sync` first.
- Training needs a CUDA or ROCm GPU. `uv.lock` pins CPU wheels of PyTorch, so install a matching GPU build (2.5 or newer) into the virtual environment and always use `uv run --no-sync` afterwards, which keeps it.
- On Windows, executables end in `.exe`, including in paths passed to scripts. The environment library is `craftzero_env.dll` on Windows and `libcraftzero_env.so` on Linux. Multi-line commands use the bash `\` continuation; in PowerShell use a backtick.

## Path A: evaluate and serve from the release bundle

### 1. Verify the weights

Put `v2r_xp04_nj025_750.safetensors` from the release bundle in any directory, called `<model>` below.

```powershell
(Get-FileHash <model> -Algorithm SHA256).Hash.ToLower()   # Linux: sha256sum <model>
```

It must equal `model.safetensors_sha256` in [lineage.json](v2r_xp04_nj025_750/lineage.json):

```text
85d39c1248aabb06b3ed2070ac28c2e38992fde944228744ec11b7f2340b602d
```

### 2. Build the core library

```bash
cargo build --locked --release --manifest-path inference/Cargo.toml -p craftzero-inference --features "catalog,long-crafts,v8-tablefree-default"
```

Create an instance with `cz_create_json` and `{"model": "<model>"}` (`Inference.FromOptionsJson` in C#). This build turns `table_free` on by default; `cz_info_json` should report `"table_free": true`.

### 3. Four-panel paired benchmark

Build the FFI library (scenario generation needs it) and a benchmark with the table-free preset. The benchmark gets its own target directory so it does not overwrite the default build.

```bash
cargo build --locked --release --manifest-path inference/Cargo.toml -p craftzero-ffi
cargo build --locked --release --manifest-path inference/Cargo.toml -p craftzero-bench --features v8-tablefree-default --target-dir inference/target-tf
uv run --no-sync craftzero scenarios --dataset v2 --out runs/coverage-v2/cases
uv run --no-sync python scripts/policy_paired_benchmark.py --model <model> --bench inference/target-tf/release/craftzero-bench --scenarios runs/coverage-v2/cases --out runs/accept/v2r_xp04_nj025_750
uv run --no-sync python scripts/policy_paired_benchmark.py --model <model> --bench inference/target-tf/release/craftzero-bench --scenarios runs/coverage-v2/cases --out runs/accept/v2r_xp04_nj025_750 --verify
uv run --no-sync python scripts/compare_paired_runs.py --runs runs/accept/v2r_xp04_nj025_750 --labels v2r_xp04_nj025_750 --scenarios runs/coverage-v2/cases --out runs/accept/report
```

Rerun the same command to resume an interrupted run. `--verify` is read-only and fails on any missing shard. To compare with a reference model, run it into its own directory with its own benchmark build, then pass both directories to `compare_paired_runs.py` with the candidate last: `--runs runs/accept/reference runs/accept/v2r_xp04_nj025_750 --labels reference v2r_xp04_nj025_750`. See the [evaluation protocol](evaluation-en.md) for the pass criteria.

## Path B: train from scratch

> **Hardware determinism boundary.** A different GPU, driver or PyTorch version will not give bit-identical weights. The weight SHA-256 values in `lineage.json` only check released files. A model you train must pass its own independent four-panel acceptance.

Before you start:

- `learn-policy` and `policy_opening.py` require that `--out` does not exist.
- A parent checkpoint needs its `manifest.json` beside it. Do not move a `.pt` file on its own.
- Stage 1a fixes the network. Stages with `--init` keep the parent's 512×4 / 256.
- `learn-policy` loads the `craftzero_env` library from `inference/target/release/` by default; `--env-lib` overrides it. `exit_collect_v2.py screen` requires `--env-lib`.
- Do not run the collection scripts with `python -O`. Strict replay relies on assertions.

### Stage 0: build and generate cases

```bash
cargo build --locked --release --manifest-path inference/Cargo.toml -p craftzero-ffi -p craftzero-bench
uv run --no-sync craftzero scenarios --dataset v2 --out runs/coverage-v2/cases
```

The `freeze` field of `runs/coverage-v2/cases/manifest.json` should be `ec30f6dbb033b7b42ed842cb56f04bfbf0ec8fc67c13fb56512129f2e00927a0`.

### Stages 1a–1e: PPO

```bash
uv run --no-sync craftzero learn-policy \
  --scenarios runs/coverage-v2/cases --schema cz-policy-v2 --max-steps 128 \
  --out runs/v2b-512x4-s1 \
  --width 512 --blocks 4 --value-hidden 256 \
  --device cuda --precision fp32 --seed 20270321 \
  --envs 4096 --horizon 32 --batch 8192 --epochs 3 \
  --updates 1280 --anneal 1280 --save-every 160 \
  --lr 0.00038 --max-lr 0.0008 --min-lr 4e-05 --kl 0.012 --clip 0.2 \
  --entropy 0.016 --end-entropy 0.004 --gae 0.95 \
  --difficulty 0.15 --ramp 500 --synthetic 0.75 --leveling 0.22 --long-progress 0.14 --quality-ceiling 1.18 \
  --step-cost 0.0015 --bust-penalty 0.0 --miss-penalty 0.0 --win-bce-weight 0.6 \
  --eval-seeds 16 --eval-base 400000
```

```bash
uv run --no-sync craftzero learn-policy \
  --scenarios runs/coverage-v2/cases --schema cz-policy-v2 --max-steps 128 \
  --init runs/v2b-512x4-s1/policy-001280.pt \
  --out runs/v2b-512x4-s2 \
  --device cuda --precision bf16 --seed 20270322 \
  --envs 2048 --horizon 64 --batch 8192 --epochs 3 \
  --updates 2400 --anneal 2400 --save-every 200 \
  --lr 0.00016 --max-lr 0.00028 --min-lr 2.5e-05 --kl 0.0045 --clip 0.2 \
  --entropy 0.004 --end-entropy 0.001 --gae 0.96 \
  --difficulty 1.0 --ramp 500 --synthetic 0.72 --leveling 0.22 --long-progress 0.14 --quality-ceiling 1.18 \
  --step-cost 0.0035 --bust-penalty 0.25 --miss-penalty 0.6 --win-bce-weight 0.6 \
  --eval-seeds 24 --eval-base 400000
```

```bash
uv run --no-sync craftzero learn-policy \
  --scenarios runs/coverage-v2/cases --schema cz-policy-v2 --max-steps 128 \
  --init runs/v2b-512x4-s2/policy-002400.pt \
  --out runs/v2b-512x4-s3 \
  --device cuda --precision bf16 --seed 20270323 \
  --envs 2048 --horizon 64 --batch 8192 --epochs 3 \
  --updates 2800 --anneal 2800 --save-every 200 \
  --lr 7e-05 --max-lr 0.00012 --min-lr 1.5e-05 --kl 0.002 --clip 0.2 \
  --entropy 0.0014 --end-entropy 0.0004 --gae 0.96 \
  --difficulty 1.0 --ramp 500 --synthetic 0.72 --leveling 0.22 --long-progress 0.14 --quality-ceiling 1.18 \
  --step-cost 0.0028 --bust-penalty 0.15 --miss-penalty 1.0 --win-bce-weight 0.6 \
  --eval-seeds 24 --eval-base 400000
```

```bash
uv run --no-sync craftzero learn-policy \
  --scenarios runs/coverage-v2/cases --schema cz-policy-v2 --max-steps 128 \
  --init runs/v2b-512x4-s3/policy-002800.pt \
  --out runs/v2b-512x4-s4 \
  --device cuda --precision bf16 --seed 20270324 \
  --envs 2048 --horizon 64 --batch 8192 --epochs 3 \
  --updates 2800 --anneal 2800 --save-every 200 \
  --lr 5.5e-05 --max-lr 9.5e-05 --min-lr 1e-05 --kl 0.002 --clip 0.2 \
  --entropy 0.001 --end-entropy 0.00025 --gae 0.96 \
  --difficulty 1.0 --ramp 500 --synthetic 0.7 --leveling 0.2 --long-progress 0.12 --quality-ceiling 1.18 \
  --step-cost 0.0025 --bust-penalty 0.2 --miss-penalty 1.15 --win-bce-weight 0.6 \
  --condition-dropout 0.3 \
  --eval-seeds 24 --eval-base 400000
```

```bash
uv run --no-sync craftzero learn-policy \
  --scenarios runs/coverage-v2/cases --schema cz-policy-v2 --max-steps 128 \
  --init runs/v2b-512x4-s4/policy-002800.pt \
  --out runs/v2b-512x4-s5 \
  --device cuda --precision bf16 --seed 20270325 \
  --envs 2048 --horizon 64 --batch 8192 --epochs 3 \
  --updates 2400 --anneal 2400 --save-every 200 \
  --lr 4e-05 --max-lr 6e-05 --min-lr 8e-06 --kl 0.0014 --clip 0.2 \
  --entropy 0.0009 --end-entropy 0.0002 --gae 0.96 \
  --difficulty 1.0 --ramp 500 --synthetic 0.72 --leveling 0.2 --long-progress 0.12 --quality-ceiling 1.18 \
  --step-cost 0.0036 --bust-penalty 0.3 --miss-penalty 1.0 --win-bce-weight 0.6 \
  --condition-dropout 0.45 \
  --eval-seeds 24 --eval-base 400000
```

Stage 1e runs all 2,400 updates; later stages use the save at update 1,200, `runs/v2b-512x4-s5/policy-001200.pt`.

### Stage 1f: Trained Eye opening

```bash
uv run --no-sync python scripts/policy_opening.py \
  --scenarios runs/coverage-v2/cases --init runs/v2b-512x4-s5/policy-001200.pt --out runs/v2b-512x4-h5 --max-steps 128 \
  --seed 20270103 --synthetic 2048 --base 710000 --seeds 16 --chunk 4 --steps 600 --lr 0.04 --risk-weight 25.0
uv run --no-sync craftzero export-policy --model runs/v2b-512x4-h5/policy.pt --out runs/v2b-512x4-h5/policy.safetensors
```

`cases` in `runs/v2b-512x4-h5/manifest.json` should be `2b07913a415bfe347c0a6edf66046e34b07a551803246becfad48d3a5441f2f8`.

### Stage 2: collect and compile xp02

Collection has three steps: `screen` picks Train cases, `collect` plays paired search games and replays every step, and `report` summarizes them. xp02 has two batches with base seeds 3100000 and 3500000. The second excludes the first with `--exclude-selection`.

> **Gap in the record.** `lineage.json` does not record the `screen` settings of either batch. The compiled result had 575 cases, 13,800 pairs and 115 recipe groups. Use `--per-group` and `--max-cases` so that the two batches total 575 cases. A different selection gives a different dataset SHA-256.

```bash
uv run --no-sync python scripts/exit_collect_v2.py screen --scenarios runs/coverage-v2/cases --model runs/v2b-512x4-h5/policy.safetensors --env-lib inference/target/release/craftzero_env.dll --out runs/xp02-v2b/screen1
uv run --no-sync python scripts/exit_collect_v2.py collect --selection runs/xp02-v2b/screen1/selection.json --scenarios runs/coverage-v2/cases --model runs/v2b-512x4-h5/policy.safetensors --bench inference/target/release/craftzero-bench --out runs/xp02-v2b/batch1 --games 24 --sims 512 --nodes 25000 --base 3100000

uv run --no-sync python scripts/exit_collect_v2.py screen --scenarios runs/coverage-v2/cases --model runs/v2b-512x4-h5/policy.safetensors --env-lib inference/target/release/craftzero_env.dll --exclude-selection runs/xp02-v2b/screen1/selection.json --out runs/xp02-v2b/screen2
uv run --no-sync python scripts/exit_collect_v2.py collect --selection runs/xp02-v2b/screen2/selection.json --scenarios runs/coverage-v2/cases --model runs/v2b-512x4-h5/policy.safetensors --bench inference/target/release/craftzero-bench --out runs/xp02-v2b/batch2 --games 24 --sims 512 --nodes 25000 --base 3500000

uv run --no-sync python scripts/exit_train_v2.py compile --folders runs/xp02-v2b/batch1 runs/xp02-v2b/batch2 --out runs/xp02-v2b/xp02_575.npz
```

`--shard i --num-shards N` collects in parallel. **After all shards finish, run `collect` once more without those two flags.** That unsharded pass checks every shard and writes `replay-<count>.json`. You can then report:

```bash
uv run --no-sync python scripts/exit_collect_v2.py report --folder runs/xp02-v2b/batch1 --selection runs/xp02-v2b/screen1/selection.json --count <count>
```

### Stage 3: PPO with search distillation (`v2h_ppg_750`)

```bash
uv run --no-sync craftzero learn-policy \
  --scenarios runs/coverage-v2/cases --schema cz-policy-v2 --max-steps 128 \
  --init runs/v2b-512x4-h5/policy.pt \
  --out runs/v2h-ppg-clean/v2h_ppg_v2b \
  --device cuda --precision bf16 --seed 20270901 \
  --envs 2048 --horizon 64 --batch 8192 --epochs 3 \
  --updates 1000 --anneal 1000 --save-every 250 \
  --lr 2.5e-05 --max-lr 4e-05 --min-lr 6e-06 --kl 0.0014 --clip 0.2 \
  --entropy 0.0005 --end-entropy 0.00015 --gae 0.96 \
  --difficulty 1.0 --ramp 1 --synthetic 0.72 --leveling 0.2 --long-progress 0.12 --quality-ceiling 1.18 \
  --step-cost 0.0036 --bust-penalty 0.3 --miss-penalty 1.0 --win-bce-weight 0.6 \
  --condition-dropout 0.45 \
  --eval-seeds 8 --eval-base 400000 \
  --exit-dataset runs/xp02-v2b/xp02_575.npz \
  --exit-pi-weight 0.06 --exit-val-weight 0.0 --exit-batch 1024 --exit-steps 16 \
  --exit-rescued-weight 3.0 --exit-anchor-kl 0.35
```

The save at update 750, `runs/v2h-ppg-clean/v2h_ppg_v2b/policy-000750.pt`, is `v2h_ppg_750`. Export it for stage 4:

```bash
uv run --no-sync craftzero export-policy --model runs/v2h-ppg-clean/v2h_ppg_v2b/policy-000750.pt --out runs/v2h-ppg-clean/v2h_ppg_750.safetensors
```

### Stage 4: collect and compile xp04

Screen and collect again with `v2h_ppg_750`. `--tuning` must be exactly the JSON below, with `--record-top-actions`. The xp04 `screen` settings are not recorded either; the compiled result had 575 cases, 13,800 pairs and 82 recipe groups.

```bash
uv run --no-sync python scripts/exit_collect_v2.py screen --scenarios runs/coverage-v2/cases --model runs/v2h-ppg-clean/v2h_ppg_750.safetensors --env-lib inference/target/release/craftzero_env.dll --out runs/xp04-v6/screen
uv run --no-sync python scripts/exit_collect_v2.py collect --selection runs/xp04-v6/screen/selection.json --scenarios runs/coverage-v2/cases --model runs/v2h-ppg-clean/v2h_ppg_750.safetensors --bench inference/target/release/craftzero-bench --out runs/xp04-v6/batch1 --games 24 --sims 512 --nodes 25000 --base 3300000 --record-top-actions \
  --tuning '{"co_root_passthrough": true, "handoff_probe_nodes": 25000, "handoff_reactive_excellent": true, "horizon_prior_min": 0.3, "horizon_scale": 4.0}'
uv run --no-sync python scripts/exit_train_v2.py compile --folders runs/xp04-v6/batch1 --out runs/xp04-v6/xp04_575.npz
```

Windows PowerShell 5.1 drops double quotes passed to native programs; write `\"` for `"` in the JSON there.

### Stage 5: `v2r_xp04_nj025_750`

```bash
uv run --no-sync craftzero learn-policy \
  --scenarios runs/coverage-v2/cases --schema cz-policy-v2 --max-steps 128 \
  --init runs/v2h-ppg-clean/v2h_ppg_v2b/policy-000750.pt \
  --out runs/v2r-xp04-nj025 \
  --device cuda --precision bf16 --seed 20271241 \
  --envs 2048 --horizon 64 --batch 8192 --epochs 3 \
  --updates 750 --anneal 750 --save-every 250 \
  --lr 2.5e-05 --max-lr 4e-05 --min-lr 6e-06 --kl 0.0014 --clip 0.2 \
  --entropy 0.0005 --end-entropy 0.00015 --gae 0.96 \
  --difficulty 1.0 --ramp 1 --synthetic 0.72 --leveling 0.2 --long-progress 0.12 --quality-ceiling 1.18 \
  --step-cost 0.0036 --bust-penalty 0.3 --miss-penalty 1.0 --win-bce-weight 0.6 \
  --condition-dropout 0.45 --normal-jitter 0.25 \
  --eval-seeds 8 --eval-base 400000 \
  --exit-dataset runs/xp04-v6/xp04_575.npz \
  --exit-pi-weight 0.06 --exit-val-weight 0.0 --exit-batch 1024 --exit-steps 16 \
  --exit-rescued-weight 3.0 --exit-anchor-kl 0.35 --exit-target-temp 1.0
```

```bash
uv run --no-sync craftzero export-policy --model runs/v2r-xp04-nj025/policy-000750.pt --out runs/v2r-xp04-nj025/v2r_xp04_nj025_750.safetensors
```

### Stage 6: build and accept

Follow steps 2 and 3 of path A: build the server and benchmark with the exact `--features`, and run the four-panel paired benchmark with `runs/v2r-xp04-nj025/v2r_xp04_nj025_750.safetensors` as `<model>`.
