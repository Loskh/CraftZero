# V2 scenarios and evaluation panels

[简体中文](dataset-v2.md) · [Pinned inputs and license](../data/benchmarks/eras/README.md) · [Recipe and outfit audit](../data/benchmarks/eras/coverage.csv) · [Evaluation protocol](evaluation-en.md) · [Reproduction guide](reproduce-en.md)

V2 adds historical level-cap recipes, gear, consumables and same-level Expert crafting to Train, Val, Test and Test Hard.

## Generate and check

Run from the repository root. No model or GPU is needed. The first command builds the Rust simulator and FFI.

```bash
uv run --no-sync craftzero prepare --out runs/check-v2
uv run --no-sync craftzero scenarios --dataset v2 --out runs/check-v2/cases
uv run --no-sync python scripts/freeze_v2.py --out runs/check-v2/recomputed.json
uv run --no-sync python scripts/era_coverage.py --out runs/check-v2/coverage.csv
cmp runs/check-v2/recomputed.json data/benchmarks/v2_manifest.json
cmp runs/check-v2/coverage.csv data/benchmarks/eras/coverage.csv
```

Both `cmp` commands should print nothing (in PowerShell compare with `Get-FileHash`). The [locked manifest](../data/benchmarks/v2_manifest.json) has file SHA-256 `d0300413aedec5dd4ea8dfa3aff537c1e6ff9b856a59157992f766096a4edbdb`. The `freeze` field of the generated `cases/manifest.json` is `ec30f6dbb033b7b42ed842cb56f04bfbf0ec8fc67c13fb56512129f2e00927a0`, the canonical digest of the manifest's content.

## Freeze and split invariants

- `scenarios` and `split` default to V2. V2 fixes seed 2026; a smaller `count` cannot produce a reduced official split. Any difference in split, target or input stops generation.
- Some recipes used for V1 training are held out in V2. Official V2 training starts from random weights, and continued training uses parents from the same split only. A parent model or replay set from another split is rejected even if the two samples share no recipe.
- The frozen V1 panels stay separate. Older configs select `dataset: v1` explicitly; `--dataset v1 --count 4000 --seed 2026` rebuilds the V1 scenarios.
- Each V1 evaluation array is an exact prefix of its V2 counterpart.

| Set | V1 | V2 | Change |
|---|---:|---:|---|
| Train | 4,000 | 6,000 | Resample the first 4,000 slots under new group assignments and add 2,000 same-level templates |
| Val | 429 | 619 | 190 historical and level-cap outfit and target cases |
| Test | 501 | 682 | 181 historical and level-cap outfit and target cases |
| Test Hard | 30 | 54 | Two Expert groups at each of levels 80 and 90, six outfits each |
| Val Eye / Test Eye | 8 / 10 | 8 / 10 | Unchanged |
| val_7x | 18 | 18 | Unchanged, reserved for acceptance |

Each quality target gets its own decisions. Test Hard shares 14 simulator inputs with Test and is reported separately. Test includes 18 new settings from four historical holdout groups, none identical to a val_7x input. Do not add scores across panels.

## Coverage and isolation

- Recipes with matching numeric signatures stay together across jobs, targets and initial qualities. All V1 holdouts are kept. Nine former training groups move out, stratified by level and Expert status: three to Val and six to Test. This leaves 478 training, 68 validation, 71 testing and 20 historical groups. The 6,000 templates use 336 training groups and 4,982 distinct inputs. Gear generalization on known recipes is tested separately; all 96 reserved outfits are excluded from training.
- The 56 reference configurations of `icexiv/craft-solver-bench` form 55 numeric groups. Train, Val and Test contain 27, 13 and 16 of them ([audit](../data/benchmarks/eras/coverage.csv)). The groups of 23 new Test settings and 18 new Test Hard settings appeared in V1 training, so a V1 checkpoint cannot show unseen-group generalization on them.
- Only recipe settings, level-cap stats, consumables and targets are imported, with no external policies, trajectories or rankings. Quality thresholds come from the game tables. Seven cosmic challenges that upstream requires at full quality keep a separate `benchmark_full` target. CraftZero uses its own rules, conditions and seeds. Recipes 36992 and 38200 list two and four Material Miracle charges upstream; the simulator allows one opening use and keeps the original counts in `reference_duty`. Do not compare rates directly with third-party rankings.
- Level 50–90 outfits cover 12 slots on each of eight jobs, checking job, level, unique rings, materia grade, per-item caps, overmeld slots and both final stat gates. `items` marks replayable gear and `reported` marks published aggregate stats. All 36 lower-level references have a legal itemized alternative, 28 with at least the requested CP. Published configurations are kept at their original values. [The remaining eight](../data/benchmarks/eras/limits.json) cannot reach the requested CP and both gates with the current equipment catalog and reference consumables without the specialist soul crystal, even allowing duplicate rings and skipped sockets.
- The [extra sampling plan](../configs/sampling_v2.yaml) adds 140, 180, 180, 525, 575 and 400 slots at levels 50 to 100, including 350, 400 and 300 same-level Expert settings at 80, 90 and 100. The 2,000 templates hold 826 reported and 1,174 itemized builds. Weights are design proportions redistributed over legal choices. The cheapest level-80 Test Hard tier needs a meal to clear the control gate.

## Report groups

On `test`, `primary` is the equal-weight macro average of the original low and normal outfits on unseen groups. `v1_core` keeps the original 501 cases, `era` holds the new ones and `test_all` is all 682. `icexiv` is the 16 original configurations on Test, `same_level_expert` the new same-level Expert settings and `all_same_level_expert` every same-level Expert case on Test. Test Hard is reported by its 18 actual outfits. See the [evaluation protocol](evaluation-en.md) for acceptance.
