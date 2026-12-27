# CraftZero `training/`

Python PyTorch training, iterative cycle orchestration, and pure-Python `safetensors` weight export module.

Shares the `craftzero` / `craftzero.v4` PEP 420 namespace package with `../datagen/`.

Start from the public repository root with `uv run craftzero run --config configs/smoke.yaml`. See the [training guide](../docs/training-en.md) for configuration and resuming an interrupted run.

- `craftzero.model`: Canonical 131-dim `cz-v4.1` (`kind=C`) encoder, `CraftResNetMLP` (decomposed value heads), and `masked_softmax`.
- `craftzero.v4.losses`: Decomposed policy/completion/remaining-steps/quality-ratio training losses.
- `craftzero.v4.train`: PyTorch training loop with checkpoint fingerprinting.
- `craftzero.v4.cycle`: Runs explicitly configured stages and waits for external checkpoint decisions.
- `export_weights.py`: Standalone `.pt` → `.safetensors` fp32 exporter (strips optimizer state, embeds SHA-256 & metadata, verifies bit-for-bit parity).
