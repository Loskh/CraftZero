# CraftZero `training/`

Python PyTorch training, iterative cycle orchestration, and pure-Python `safetensors` weight export module.

Shares the `craftzero` / `craftzero.v4` PEP 420 namespace package with `../datagen/`.

Key files:
- `craftzero.model`: Canonical 131-dim `cz-v4.1` (`kind=C`) encoder, `CraftResNetMLP` (decomposed value heads), and `masked_softmax`.
- `craftzero.v4.losses`: Decomposed policy/completion/remaining-steps/quality-ratio training losses.
- `craftzero.v4.train`: PyTorch training loop with checkpoint fingerprinting.
- `craftzero.v4.cycle`: End-to-end self-play → mix → train → eval iteration driver.
- `export_weights.py`: Validates the checkpoint schema and model dimensions, then exports fp32 weights and checks the round trip.

## CPU smoke test

Follow the [Python setup](../README.md#building-from-source). Run from the repository root.

```powershell
.venv/Scripts/python.exe -m pytest -q tests/test_v4_export.py::test_scratch_train_and_export
```

This test generates two temporary synthetic rows, trains one CPU epoch from scratch and checks the exported weights. It requires no previous checkpoint. The separate checkpoint compatibility test skips when `runs/v4/exit44_soup/best.pt` is absent.

For a local dataset, place `train-mix.npz` under `runs/v4/sample/`. Supply at least two distinct recipe IDs (`rid`), 131 input features (`C`), a 38-action boolean `mask`, policy targets (`pi`) and three value targets (`y`) per row. Smoke mode holds out the last recipe ID.

```powershell
.venv/Scripts/python.exe -m craftzero.v4.train smoke --data sample --scratch --smoke --device cpu --epochs 1
.venv/Scripts/python.exe training/export_weights.py runs/v4/smoke/best.pt runs/v4/smoke/model.safetensors
```

Scratch training defaults to zero anchor and terminal loss weights. Warm starts retain the configured checkpoint and regularization defaults.

## Full training cycle

The [default configuration](../configs/train_v4.yaml) uses CUDA for training and the Rust FFI for simulation. Install a CUDA-enabled PyTorch build and supply the following historical inputs under `runs/v4/`.

| Path | Input |
| --- | --- |
| `exit44_soup/best.pt` | Initial PyTorch checkpoint |
| `broad24/coverage.json`, `broad24/train-mix.npz`, `broad24/dev-mix.npz` | Teacher replay and split metadata |
| `cert_val7x_r26/checks.json` | Frozen validation certificates |
| `val300_7x_exit44_soup/*.json.gz` | Initial model's paired validation results for all 300 seeds |

The source checkout and published inference weights do not include this training history. Use `-m craftzero.v4.cycle --dry-run` to inspect the plan without these files. A live run checks for missing inputs before self-play.

Screening and confirmation validate checkpoint SHA-256, rules, cases, search budgets and seed ranges. Replacing a checkpoint requires fresh results for that model. The arena reruns affected jobs on retry. Regenerate any externally supplied baseline results with the matching checkpoint before resuming.

To test Rust loading with the [v1.0.0 release weights](https://github.com/Loskh/CraftZero/releases/tag/v1.0.0), set `CRAFTZERO_RELEASE_MODEL` to the downloaded `exit44_soup.safetensors` path and run `cargo test --manifest-path inference/Cargo.toml -p craftzero-nn -- --include-ignored`.
