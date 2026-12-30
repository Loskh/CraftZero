---
license: cc-by-nc-sa-4.0
library_name: craftzero
tags:
  - reinforcement-learning
  - game-ai
  - decision-making
  - monte-carlo-tree-search
  - expert-iteration
  - rust
  - safetensors
---

# CraftZero

CraftZero predicts crafting actions and outcomes for Final Fantasy XIV. The model is a residual MLP trained by PPO with search distillation on simulated crafting. The [CraftZero inference engine](https://github.com/Loskh/CraftZero/tree/main/inference) combines its predictions with stochastic tree search and a deterministic finisher.

## Current weights

| Property | Value |
| --- | --- |
| File | `craftzero-v2-1230.safetensors` |
| Training run | `v2r_xp04_nj025_750` (embedded `model_name`: `v2r-xp04-nj025-policy-000750`) |
| Architecture | 512 wide, 4 residual blocks, `value_hidden` 256, 2.36M parameters, FP32 |
| Schema | `cz-policy-v2`, encoder `policy128_v2`, 128 inputs, 38 actions |
| Step limit | 128 |
| Outputs | Policy logits, return estimate, success probability, quality ratio and remaining steps |
| Rules | `7.x-20261226.1` |
| SHA-256 | `85d39c1248aabb06b3ed2070ac28c2e38992fde944228744ec11b7f2340b602d` |

The weights are distributed with the release bundle. Training ancestry and arguments are in [lineage.json](https://github.com/Loskh/CraftZero/blob/main/docs/champion/lineage.json).

## Local use

Build the `craftzero-inference` core library with `--features "catalog,long-crafts,v8-tablefree-default"`, then create an instance:

```csharp
using var engine = CraftZero.Inference.FromOptionsJson("{\"model\":\"craftzero-v2-1230.safetensors\"}");
```

This build uses table-free mode by default. See the [JSON API](https://github.com/Loskh/CraftZero/blob/main/docs/api.md) and the [reproduction guide](https://github.com/Loskh/CraftZero/blob/main/docs/reproduce-en.md). The model requires CraftZero's feature encoder and action mapping. Changes to game rules, unseen recipes or incorrect state inputs may affect recommendation quality.

## Historical V1 reference

`exit44_soup.safetensors` (`cz-v4.1`, 6 blocks × 512, SHA-256 `98a499591031e8ea509fdd6dde1a6556e2fc12c9879144ad5c4a2ec7b8c7a918`, [v1.1.1](https://github.com/Loskh/CraftZero/releases/tag/v1.1.1)) is kept only as the baseline in evaluation tables.

## Manifest

`manifest.json` describes the current weights. The `craftzero-v2-1230` entry has no `size` and no `signature` yet, so update clients that verify signatures will reject it. The publisher signs it with `inference/scripts/sign_model.py` before an online release. Clients should verify the release signature and the downloaded file's size and SHA-256 before loading.

## License

CraftZero model weights are distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The source code has a separate license in the [project repository](https://github.com/Loskh/CraftZero).
