# CraftZero `training/`

Python PyTorch training, iterative cycle orchestration, and pure-Python `safetensors` weight export module.

Shares the `craftzero` / `craftzero.v4` PEP 420 namespace package with `../datagen/`.

Start from the public repository root by following the [minimal reproduction guide](../docs/reproduce-en.md) and [`configs/v2r_xp04_nj025_750.yaml`](../configs/v2r_xp04_nj025_750.yaml) (or [`configs/v2r_xp04_nj025_750_smoke.yaml`](../configs/v2r_xp04_nj025_750_smoke.yaml) for a quick smoke check).

- `craftzero.rl` (in `../datagen/`): Primary `cz-policy-v2` 128-step online PPO + PPG ExIt trainer and exporter (`learn-policy`, `export-policy`).
- `craftzero.model`: Legacy `cz-v4.1` (`kind=C`) encoder, `CraftResNetMLP`, and `masked_softmax` (retained for compatibility tests and historical V1 baseline loading).
- `craftzero.v4.losses`, `craftzero.v4.train`, `craftzero.v4.cycle`: Legacy V1 supervised/cycle training modules and `prepare`/`scenarios` orchestration.
- `craftzero.v4.export_weights`: Standalone `.pt` → `.safetensors` fp32 exporter (strips optimizer state, embeds SHA-256 & metadata, verifies bit-for-bit parity).
