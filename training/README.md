# CraftZero `training/`

Python PyTorch training, iterative cycle orchestration, and pure-Python `safetensors` weight export module.

Shares the `craftzero` / `craftzero.v4` PEP 420 namespace package with `../datagen/`.

Key files:
- `craftzero.model`: Canonical 131-dim `cz-v4.1` (`kind=C`) encoder, `CraftResNetMLP` (decomposed value heads), and `masked_softmax`.
- `craftzero.v4.losses`: Decomposed policy/completion/remaining-steps/quality-ratio training losses.
- `craftzero.v4.train`: PyTorch training loop with checkpoint fingerprinting.
- `craftzero.v4.cycle`: End-to-end self-play → mix → train → eval iteration driver.
- `export_weights.py`: Zero-dependency `.pt` → `.safetensors` fp32 exporter (strips optimizer state, embeds SHA-256 & metadata, verifies bit-for-bit parity).
