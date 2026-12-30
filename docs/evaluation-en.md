# Evaluation protocol

[简体中文](evaluation.md) · [Reproduction guide](reproduce-en.md) · [V2 dataset](dataset-v2-en.md)

## Four-panel acceptance

Freeze the candidate, then run it on all four panels. Seed 2026 fixes the V2 scenarios.

| Panel | Scenarios | Content |
| --- | ---: | --- |
| `val_7x` | 18 | Historical benchmark reserved for acceptance |
| `test_eye` | 10 | Trained Eye openings |
| `test_hard` | 54 | 18 gear tiers |
| `test` | 682 | Full V2 test set |

- Each scenario uses 300 paired environment seeds at two budgets: 0 (policy only, argmax over legal actions) and 512 simulations. That is 764 scenarios and 458,400 games per model.
- The step limit is 128.
- Served results (512 simulations) must have **0 unfinished crafts (`bust`) and 0 lost guarantees (`lost_guar`)**. A lost guarantee is a game in which the handoff certified the target and the craft then missed it.
- `h128` also counts games that missed the target after reaching step 128.
- Intervals are 95% paired bootstrap intervals with 2,000 draws and seed 2026.
- Panels share some inputs. Do not add their game counts into one score.
- Both sides use the same scenarios and seeds. Each model has its own output directory, and `frozen.json` there fixes its configuration.

### Canonical slices

| Slice | Definition |
| --- | --- |
| `expert_recipe` | Expert or regular recipe, from `recipe.is_expert`. It is not a synonym for hard |
| `use_delineations` | Specialist actions backed by delineations: `stats.specialist && stats.delineations > 0` |

The stat bonus of the specialist soul crystal (专家之证) is already part of `stats` and has no slice of its own.

## Commands

For builds and scenario generation see path A of the [reproduction guide](reproduce-en.md).

```bash
uv run --no-sync python scripts/policy_paired_benchmark.py --model <model.safetensors> --bench <craftzero-bench> --scenarios runs/coverage-v2/cases --out runs/accept/<label>
uv run --no-sync python scripts/policy_paired_benchmark.py --model <model.safetensors> --bench <craftzero-bench> --scenarios runs/coverage-v2/cases --out runs/accept/<label> --verify
uv run --no-sync python scripts/compare_paired_runs.py --runs runs/accept/reference runs/accept/candidate --labels reference candidate --scenarios runs/coverage-v2/cases --out runs/accept/report
```

- `--only val_7x test_eye` runs a subset of panels. `--expect <frozen.json>` requires the model, inputs, executable and scripts to match that record exactly.
- `compare_paired_runs.py` treats the last directory as the candidate and writes one JSON per panel plus `summary_all4.json`.
- The benchmark's build features select the search preset. `v2r_xp04_nj025_750` uses `v8-tablefree-default`.

## Table-free comparison (619 Val)

Val is selection data, so these results are not the four-panel acceptance. Each scenario uses 16 seeds, 9,904 games in total. Records: [S21](v2r_xp04_nj025_750/val619_s21_zero_table.json), [S23](v2r_xp04_nj025_750/val619_s23_raphael_parity.json).

| Configuration | Hits | Rate | Games vs v2h table preset | 95% interval (points) | Unfinished | Lost guarantees | Simulations per game |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Raphael parity record (S23) | 9,690 | 97.839% | +18 | [0.000, +0.374] | 21 | 0 | 4,289.0 |
| Table-free `esc_soft` (S21) | 9,690 | 97.839% | +18 | [0.000, +0.374] | 21 | 0 | 4,582.9 |
| Table-free `esc_soft_fast` (S21) | 9,686 | 97.799% | +14 | [−0.020, +0.323] | 20 | 0 | 2,899.2 |

`esc_soft_fast` runs 67.1% of the simulations of the v2h table preset (32.9% fewer). The net win difference between S23 and table-free `esc_soft` is 0.

By slice (hits / games):

| Slice | `esc_soft` | `esc_soft_fast` |
| --- | ---: | ---: |
| `expert_recipe=0` | 8,063 / 8,192 | 8,060 / 8,192 |
| `expert_recipe=1` | 1,627 / 1,712 | 1,626 / 1,712 |
| `use_delineations=1` | 2,374 / 2,384 | 2,374 / 2,384 |
| Recipes with Good Omen | 972 / 1,056 | 971 / 1,056 |

## B07 `v2r_xp04_nj025_750` four-panel acceptance results (table-free)

Full paired four-way record in [b07_summary_all4.json](v2r_xp04_nj025_750/b07_summary_all4.json) (same machine, frozen panels, 300 paired seeds per case, 128 steps, `[0, 512]` budgets). Compares historical V1 baseline `exit44_soup` (`R04`), Gen-1 pure-MDP baseline `V2B-H5` (`B05`), previous-generation table-based checkpoint `v2h_ppg_750` (`B06`, `v6-default` with Raphael DP tables), and the **final table-free model `v2r_xp04_nj025_750` (`B07`, `v8-tablefree-default`)**.

### Main panels & canonical `test` slices (512 simulations, recipe-group macro average)

| Panel or slice | Scenarios | `exit44_soup` (`R04`) | `V2B-H5` (`B05`) | `v2h_ppg_750` (`B06` table) | **`v2r_xp04_nj025_750` (`B07` table-free)** | `B07 vs R04` [95% CI] | `B07 vs B06` [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `val_7x` (3-axis equal) | 18 | 93.183% | 97.250% | 97.386% | **97.308%** (5,259 / 5,400) | **+4.125 pp** `[+3.511, +4.758]` (+234w) | −0.078 pp `[-0.492, +0.333]` (+1w) |
| `test_eye` | 10 | 100.000% | 100.000% | 100.000% | **100.000%** (3,000 / 3,000) | +0.000 pp | +0.000 pp |
| `test_hard` (18 tiers total) | 54 | 9,735 / 16,200 | 11,809 / 16,200 | 11,953 / 16,200 | **12,052 / 16,200** (18/18 vs R04) | **+2,317w** (0 regressed tiers) | **+99w** |
| **`test` (`test_all`)** | 682 | 95.111% | 97.351% | 97.485% | **97.520%** (199,622 / 204,600) | **+2.409 pp** `[+2.304, +2.519]` (+4,734w) | +0.035 pp `[-0.022, +0.092]` (+82w) |
| `test` · `v1_core` (orig 501) | 501 | 96.030% | 97.783% | 97.894% | **97.905%** | **+1.875 pp** (+3,297w) | +0.011 pp (+36w) |
| `test` · `era` (added 181) | 181 | 91.378% | 95.093% | 95.292% | **95.432%** | **+4.053 pp** (+1,437w) | +0.140 pp (+46w) |
| `test` · `primary` | 214 | 92.081% | 95.362% | 95.555% | **95.590%** (61,788 / 64,200) | **+3.509 pp** (+2,229w) | +0.035 pp (+25w) |
| `test` · `unseen` | 321 | 94.591% | 96.832% | 96.974% | **97.010%** | **+2.419 pp** (+2,343w) | +0.035 pp (+38w) |
| `test` · `expert_recipe=0` | 525 | 96.538% | 98.042% | 98.135% | **98.143%** (154,197 / 157,500) | **+1.605 pp** (+2,617w) | +0.008 pp (+9w) |
| `test` · `expert_recipe=1` | 157 | 84.767% | 92.343% | 92.770% | **92.999%** (45,425 / 47,100) | **+8.233 pp** (+2,117w) | **+0.229 pp** (+73w; pooled **+0.155 pp** sig.) |
| `test` · `use_delineations=0` | 506 | 93.781% | 96.788% | 96.946% | **96.964%** (147,045 / 151,800) | **+3.183 pp** (+4,341w) | +0.018 pp (+51w) |
| `test` · `use_delineations=1` | 176 | 99.332% | 99.657% | 99.713% | **99.756%** (52,577 / 52,800) | **+0.424 pp** (+393w) | +0.043 pp (+31w; pooled **+0.059 pp** sig., `h128=0`) |
| `test` · `GoodOmen` | 51 | 85.139% | 91.716% | 92.227% | **92.618%** | **+7.480 pp** (+265w) | +0.391 pp (+2w) |
| `test` · `same_level_expert` | 55 | 83.703% | 91.946% | 92.415% | **92.563%** | **+8.860 pp** (+998w) | +0.148 pp (+25w) |
| `test` · `same_level_regular` | 126 | 94.448% | 96.352% | 96.443% | **96.579%** | **+2.131 pp** (+439w) | +0.136 pp (+21w) |

- **Safety & resources**: `B07` recorded **0 unfinished crafts (`bust`) and 0 lost guarantees (`lost_guar`)** across all 229,200 served games. `h128` counts were 1 (`val_7x`), 0 (`test_eye`), 75 (`test_hard`), and 55 (`test`, 0 on `use_delineations=1`). Total 4-panel wall time dropped from 25,431 s (`B06`, 7h 04m) to **17,292 s (4h 48m, −32%)**, and peak process memory dropped from 4,720 MB to **1,144 MB (4.13× reduction)**.

### `test_hard` 18 actual gear tiers (512 simulations, 0 bust, 0 lost_guar)

| Gear tier | Scenarios | `R04` | `B06` (table) | **`B07` (pure / 512 table-free)** | `B07 vs R04` [95% CI] | `B07 vs B06` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `i690` | 5 | 37.33% | 55.07% | 51.93% / **55.40%** | +18.07 pp `[+16.07, +19.93]` | +0.33 pp (+5w) |
| `i720_690` | 5 | 45.53% | 61.53% | 58.47% / **62.00%** | +16.47 pp `[+14.53, +18.40]` | +0.47 pp (+7w) |
| `i720_750_unmelded` | 5 | 35.53% | 53.33% | 52.13% / **54.40%** | +18.87 pp `[+16.87, +20.87]` | +1.07 pp (+16w) |
| `i720_750` | 5 | 50.47% | 63.80% | 60.73% / **64.80%** | +14.33 pp `[+12.40, +16.27]` | +1.00 pp (+15w) |
| `i750` | 5 | 53.67% | 68.60% | 65.93% / **68.60%** | +14.93 pp `[+13.00, +16.93]` | +0.00 pp (+0w) |
| `i750_bis_plus` | 5 | 98.60% | 99.33% | 98.80% / **99.47%** | **+0.87 pp** `[+0.20, +1.53]` | +0.13 pp (+2w) |
| `lv80_budget_meal` | 2 | 74.00% | 88.33% | 84.50% / **89.00%** | +15.00 pp `[+11.33, +18.83]` | +0.67 pp (+4w) |
| `lv80_budget_both` | 2 | 80.83% | 92.50% | 88.50% / **91.00%** | +10.17 pp `[+6.67, +13.50]` | −1.50 pp (−9w) |
| `lv80_overmeld_none` | 2 | 61.83% | 80.33% | 78.17% / **82.67%** | +20.83 pp `[+16.33, +25.33]` | +2.33 pp (+14w) |
| `lv80_overmeld_both` | 2 | 92.17% | 96.67% | 93.17% / **95.67%** | +3.50 pp `[+0.83, +6.17]` | −1.00 pp (−6w) |
| `era_bis_5_3_both` | 2 | 96.00% | 98.67% | 97.00% / **98.50%** | +2.50 pp `[+0.83, +4.33]` | −0.17 pp (−1w) |
| `era_bis_5_3_both_specialist` | 2 | 98.00% | 99.00% | 98.00% / **99.17%** | +1.17 pp `[-0.33, +2.83]` | +0.17 pp (+1w) |
| `lv90_budget_none` | 2 | 12.83% | 33.17% | 33.67% / **36.50%** | +23.67 pp `[+20.00, +27.67]` | **+3.33 pp** (+20w sig.) |
| `lv90_budget_both` | 2 | 47.50% | 74.50% | 70.00% / **77.50%** | +30.00 pp `[+26.00, +33.83]` | **+3.00 pp** (+18w sig.) |
| `lv90_overmeld_none` | 2 | 27.67% | 54.67% | 50.83% / **55.00%** | +27.33 pp `[+23.33, +31.33]` | +0.33 pp (+2w) |
| `lv90_overmeld_both` | 2 | 68.67% | 85.83% | 84.67% / **87.83%** | +19.17 pp `[+15.83, +22.50]` | +2.00 pp (+12w) |
| `era_bis_6_4_both` | 2 | 74.50% | 88.67% | 85.17% / **89.17%** | +14.67 pp `[+11.33, +18.17]` | +0.50 pp (+3w) |
| `era_bis_6_4_both_specialist` | 2 | 85.67% | 95.67% | 92.67% / **95.00%** | +9.33 pp `[+6.67, +12.00]` | −0.67 pp (−4w) |
