# CraftZero

[简体中文](README.md) | **English**

CraftZero is a research project on sequential decision-making for **Final Fantasy XIV** crafting: a discrete stochastic simulator, a learned policy/value network and chance-node tree search (MCTS).

Weights: https://huggingface.co/Loskh/CraftZero

## Quick start: build the core library

CraftZero ships as an in-process core library (C ABI plus a C# binding). There is no HTTP server. You need a Rust toolchain with edition 2024 support (1.85 or newer). Build from the repository root:

```powershell
cargo build --locked --release --manifest-path inference/Cargo.toml -p craftzero-inference --features "catalog,long-crafts,v8-tablefree-default"
```

The output is `inference/target/release/craftzero_inference.dll` (`libcraftzero_inference.so` on Linux). Builds with `v8-tablefree-default` use table-free mode by default, so an instance needs only the weights path:

```csharp
using var engine = CraftZero.Inference.FromOptionsJson("{\"model\":\"model.safetensors\"}");
Console.WriteLine(engine.InfoJson());
```

`InfoJson()` should report `"schema": "cz-policy-v2"`, the SHA-256 listed on the model page, `"table_free": true` and `"max_steps": 128`. See the [JSON API](docs/api.md) for options and the request format, and [in-process inference](docs/native-inference.md) for C and C# integration. The library writes no logs.

## How it works

1. The encoder turns the board, equipment and condition transition distribution into 128 inputs. It omits the remaining step budget and whether the recipe is an Expert recipe.
2. A policy head gives priors over 38 actions. A separate nonlinear value network estimates target attainment, remaining steps and quality ratio.
3. Gumbel Sequential Halving MCTS expands action outcomes and condition branches explicitly, and softens the priors at uncertain roots (`esc_soft`).
4. The table-free handoff searches for a finishing route verified against every chance branch, and plays it once found.

## Known limitations

- **Required-quality recipes are not modeled.** Some Expert recipes set a minimum quality, and finishing below it fails the craft just like running out of durability. Examples are Smaller Water Otter Fountain Lumber and Aetherial Arbor Lumber. The input has no flag for this, so the model cannot tell these recipes apart. The training reward punishes "finished below quality" much less than running out of durability, and the search's safety mask keeps only actions that are certain to finish. As a result these crafts never fail on durability but often fail on quality.
- **Search adds little.** On Expert recipes, 512 simulations improve only slightly on the network alone. During training the value head does not learn from search games (`exit_val_weight` is 0).
- **At most 128 steps.** Training and inference both stop at 128 steps (80 without `long-crafts`). Regular recipes never need that many, but long crafts with low gear in Cosmic Exploration get cut off.

## Documentation

- [Reproduction guide](docs/reproduce-en.md): evaluate the release bundle or train from scratch
- [Evaluation protocol](docs/evaluation-en.md)
- [Architecture](docs/architecture.md)
- [JSON API](docs/api.md)
- [In-process inference (C / C#)](docs/native-inference.md) (Chinese)
- [V2 dataset](docs/dataset-v2-en.md)
- [Model card](models/README.md)
- [v2r_xp04_nj025_750 config](configs/v2r_xp04_nj025_750.yaml) · [Smoke config](configs/v2r_xp04_nj025_750_smoke.yaml)

---

## Acknowledgements

CraftZero builds upon open-source software and empirical research from the FFXIV crafting community:

- **[Raphael-rs](https://github.com/KonaeAkira/raphael-rs)** (KonaeAkira): High-performance deterministic FFXIV crafting simulator and Pareto-front solver. CraftZero's `raphael-sim` and `raphael-solver` crates are adapted and extended from Raphael to provide exact `FinishSolver` / `QualityUpperBound` / `StepLowerBound` certificates and deterministic handoff.
- **[FFXIV Teamcraft](https://github.com/ffxiv-teamcraft/ffxiv-teamcraft)** (`@ffxiv-teamcraft/simulator`): Authoritative crafting formula reference, condition transition fallback logic, and simulation cross-validation oracle.
- **[The precise odds of expert recipe conditions](https://www.reddit.com/r/ffxiv/comments/1sfzcwn/the_precise_odds_of_expert_recipe_conditions/)** (`r/ffxiv` community research & dataset): Special thanks to the author for systematically measuring and publishing exact per-recipe condition probability distributions across Expert and Cosmic Exploration recipes, enabling faithful stochastic environment calibration.

---

## Licenses

- **CraftZero Source Code**: Licensed under the [MIT License](LICENSE).
- **Pretrained Model Weights & Artifacts (e.g., `.safetensors`)**: Licensed under [CC BY-NC-SA 4.0 (Attribution-NonCommercial-ShareAlike 4.0 International)](https://creativecommons.org/licenses/by-nc-sa/4.0/).
- **Vendored/Adapted Raphael Solver Crates (`raphael-sim`, `raphael-solver`)**: Retain upstream [Apache License 2.0](LICENSE-RAPHAEL) notices.
