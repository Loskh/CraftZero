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

CraftZero predicts crafting actions and outcomes for Final Fantasy XIV. The model is a residual MLP trained by expert iteration on simulated crafting trajectories. The [CraftZero inference engine](https://github.com/Loskh/CraftZero/tree/main/inference) combines its predictions with stochastic tree search and a deterministic solver.

## Current weights

| Property | Value |
| --- | --- |
| File | `exit44_soup.safetensors` |
| Source | [CraftZero v1.1.1](https://github.com/Loskh/CraftZero/releases/tag/v1.1.1) |
| Architecture | 6 residual blocks, hidden dimension 512, FP32 |
| Inputs | 131 features, encoder C, schema cz-v4.1 |
| Outputs | Policy logits over 38 actions, success probability, remaining steps and expected quality ratio |
| Rules | `7.x-20261226.1` |
| SHA-256 | `98a499591031e8ea509fdd6dde1a6556e2fc12c9879144ad5c4a2ec7b8c7a918` |

## Local use

Download the weights and pass the local path to `craftzero-serve --model exit44_soup.safetensors`. See the [request format](https://github.com/Loskh/CraftZero/blob/main/docs/serve-api.md). The model requires CraftZero's feature encoder and action mapping. Changes to game rules, unseen recipes or incorrect state inputs may affect recommendation quality.

The signed `manifest.json` identifies the current release. Clients should verify the release signature and the downloaded file's size and SHA-256 before loading. Inference runs locally. This repository contains model artifacts only.

## License

CraftZero model weights are distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See LICENSE. The source code has a separate license in the [project repository](https://github.com/Loskh/CraftZero).
