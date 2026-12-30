# CraftZero

[简体中文](README.md) | **English**

CraftZero is a research project on sequential decision-making for **Final Fantasy XIV** crafting: a discrete stochastic simulator, a learned policy/value network and chance-node tree search (MCTS).

## V2 champion: `v2r_xp04_nj025_750`

| Property | Value |
| --- | --- |
| Schema | `cz-policy-v2`: strictly time-homogeneous pure-MDP encoding (`x[15] = 0`, `x[57] = 0`) |
| Network | Fixed 512×4, `value_hidden = 256`, 2.36M parameters |
| Step limit | 128 |
| Finishing | Table-free deterministic handoff (`table_free`), no Raphael DP table |
| Weights SHA-256 | `85d39c1248aabb06b3ed2070ac28c2e38992fde944228744ec11b7f2340b602d` |

The weights file `v2r_xp04_nj025_750.safetensors` is distributed with the release bundle and is not stored in git. See [lineage.json](docs/champion/lineage.json) for its ancestry and training arguments.

## Quick start: build the core library

CraftZero ships as an in-process core library (C ABI plus a C# binding). There is no HTTP server. You need a Rust toolchain with edition 2024 support (1.85 or newer). Build from the repository root:

```powershell
cargo build --locked --release --manifest-path inference/Cargo.toml -p craftzero-inference --features "catalog,long-crafts,v8-tablefree-default"
```

The output is `inference/target/release/craftzero_inference.dll` (`libcraftzero_inference.so` on Linux). Builds with `v8-tablefree-default` use table-free mode by default, so an instance needs only the weights path:

```csharp
using var engine = CraftZero.Inference.FromOptionsJson("{\"model\":\"v2r_xp04_nj025_750.safetensors\"}");
Console.WriteLine(engine.InfoJson());
```

`InfoJson()` should report `"schema": "cz-policy-v2"`, the SHA-256 above, `"table_free": true` and `"max_steps": 128`. See the [JSON API](docs/api.md) for options and the request format, and [in-process inference](docs/native-inference.md) for C and C# integration. The library writes no logs.
## Results

### Table-free deployment (619 Val scenarios, 16 seeds each, 9,904 games)

| Configuration | Target hits | Rate | Unfinished | Lost guarantees |
| --- | ---: | ---: | ---: | ---: |
| Raphael parity record ([S23](docs/champion/val619_s23_raphael_parity.json)) | 9,690 | 97.839% | 21 | 0 |
| Table-free `esc_soft` ([S21](docs/champion/val619_s21_zero_table.json)) | 9,690 | 97.839% | 21 | 0 |
| Table-free `esc_soft_fast` | 9,686 | 97.799% | 20 | 0 |

- The net win difference between the table-free run and the parity record is 0.
- `esc_soft_fast` runs 32.9% fewer simulations than the earlier v2h table-based serving preset.
- Cold start ([record](docs/champion/cold5_zero_table_bench.json)): 4.09 s versus 31.79 s (7.8× faster), with 112.5 MiB versus 1,433.5 MiB peak memory (12.7× less).
- A live library instance uses about 25 MiB of RAM. With Raphael DP tables, processes reach 3–5 GiB on the large evaluation panels.

### Four-panel acceptance (B07: table-free champion)

The champion `v2r_xp04_nj025_750` passed all four paired acceptance panels with the table-free preset (`v8-tablefree-default`, zero Raphael DP tables; 300 paired seeds per scenario, 512 simulations, 128 steps; full record in [b07_summary_all4.json](docs/champion/b07_summary_all4.json)):

| Panel | Scenarios | Pure / 512 macro | B07 target hits (pooled) | vs V1 `exit44_soup` | vs table-based `B06` | Bust / Lost | Wall / Peak RAM (vs `B06`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `val_7x` (3-axis equal) | 18 | 96.61% / **97.31%** | 5,259 / 5,400 (97.39%) | **+4.13 pp** (+234w) | −0.08 pp (+1w) | **0 / 0** | 895 s / 708 MB (−57% wall, 4.6× less RAM) |
| `test_eye` | 10 | 100.00% / **100.00%** | 3,000 / 3,000 (100.00%) | +0.00 pp (+0w) | +0.00 pp (+0w) | **0 / 0** | 0.1 s / 24 MB |
| `test_hard` (18 tiers) | 54 | **18/18 tier sweep** | **12,052 / 16,200** (74.40%) | **+2,317w** (0 regressed tiers) | **+99w** | **0 / 0** | 4,201 s / 1,144 MB (2.4× less RAM) |
| `test` (all 682) | 682 | 96.98% / **97.52%** | **199,622 / 204,600** (97.57%) | **+2.41 pp** (+4,734w) | **+0.04 pp** (+82w) | **0 / 0** | 12,196 s / 1,026 MB (−33% wall, 4.6× less RAM) |

- Across all 229,200 served games: **0 unfinished crafts (`bust`), 0 lost guarantees (`lost_guar`)**. Removing Raphael DP tables cut total 4-panel wall time from 7h 04m (`B06`) to **4h 48m** and peak RAM from 4,720 MB to **1,144 MB (4.1× reduction)** while scoring **+182 more net wins** than table-based `B06`.
- Full 18-tier `test_hard`, canonical slices (`expert_recipe`, `use_delineations`, `GoodOmen`), and 95% confidence intervals are in the [evaluation protocol](docs/evaluation-en.md).

## How it works

1. The encoder turns the board, equipment and condition transition distribution into 128 inputs. It omits the remaining step budget and whether the recipe is an Expert recipe.
2. A policy head gives priors over 38 actions. A separate nonlinear value network estimates target attainment, remaining steps and quality ratio.
3. Gumbel Sequential Halving MCTS expands action outcomes and condition branches explicitly, and softens the priors at uncertain roots (`esc_soft`).
4. The table-free handoff searches for a finishing route verified against every chance branch, and plays it once found.

## Documentation

- [Reproduction guide](docs/reproduce-en.md): evaluate the release bundle or train from scratch
- [Evaluation protocol](docs/evaluation-en.md)
- [Architecture](docs/architecture.md)
- [JSON API](docs/api.md)
- [In-process inference (C / C#)](docs/native-inference.md) (Chinese)
- [V2 dataset](docs/dataset-v2-en.md)
- [Model card](models/README.md)
- [Champion config](configs/champion_v2.yaml) · [Smoke config](configs/champion_v2_smoke.yaml)

---

## Acknowledgements

CraftZero builds upon open-source software and empirical research from the FFXIV crafting community:

- **[Raphael-rs](https://github.com/KonaeAkira/raphael-rs)** (KonaeAkira): High-performance deterministic FFXIV crafting simulator and Pareto-front solver. CraftZero's `raphael-sim` and `raphael-solver` crates are adapted and extended from Raphael to provide exact `FinishSolver` / `QualityUpperBound` / `StepLowerBound` certificates and deterministic handoff.
- **[FFXIV Teamcraft](https://github.com/ffxiv-teamcraft/ffxiv-teamcraft)** (`@ffxiv-teamcraft/simulator`): Authoritative crafting formula reference, condition transition fallback logic, and simulation cross-validation oracle.
- **[The precise odds of expert recipe conditions](https://www.reddit.com/r/ffxiv/comments/1sfzcwn/the_precise_odds_of_expert_recipe_conditions/)** (`r/ffxiv` community research & dataset): Special thanks to the author for systematically measuring and publishing exact per-recipe condition probability distributions across Expert and Cosmic Exploration recipes, enabling faithful stochastic environment calibration.

---

## Licenses

- **CraftZero Source Code**: Licensed under the [GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE).
- **Pretrained Model Weights & Artifacts (e.g., `.safetensors`)**: Licensed under [CC BY-NC-SA 4.0 (Attribution-NonCommercial-ShareAlike 4.0 International)](https://creativecommons.org/licenses/by-nc-sa/4.0/).
- **Vendored/Adapted Raphael Solver Crates (`raphael-sim`, `raphael-solver`)**: Retain upstream [Apache License 2.0](LICENSE-RAPHAEL) notices (one-way compatible when combined under AGPL-3.0).
