# Reproducing training and evaluating checkpoints

[简体中文](training.md) · [Configurations](../configs/) · [Architecture](architecture.md)

Start at the root of the public repository with uv, Python 3.11 or later, stable Rust with 2024 edition support, and a native build toolchain. The first run needs network access for dependencies. The recipe tables, game inputs and solver sources are included.

```bash
uv sync --locked
uv run craftzero run --config configs/smoke.yaml
```

Open `runs/smoke/report/report.md`. This CPU example uses two workers, a weight-free teacher, checked trajectory replay, one epoch from scratch, one Raphael-assisted ExIt round, mixed replay, another epoch and a verified fp32 export. It names the two checkpoints explicitly. It evaluates both on three validation cases plus one historical search case with two paired seeds. These samples exercise the pipeline and cannot establish playing strength.

The lockfile uses CPU PyTorch on Linux and Windows. For CUDA, install a compatible PyTorch build into the synced environment and use `uv run --no-sync craftzero ...` to keep that build. Training and network-guided collection can use `device: auto` and `infer_device: auto` respectively. GPU workers share a batched inference server. Reduce `workers` if the solver tables for large recipes exhaust memory.

## Training stages

1. Run `uv run craftzero run --config configs/bootstrap.yaml`. The first teacher uses the simulator, Raphael certificates, heuristic priors and MCTS with a budget of 96. The default run samples four games per training scenario, with 4,000 scenarios and 65 separate development groups. It trains a randomly initialized network for 16 epochs. Review `runs/bootstrap/report/` and `runs/bootstrap/checkpoints/epoch-*.pt`.
2. In a copy of [teacher.yaml](../configs/teacher.yaml), set both model paths to current training checkpoints you choose. Run the new configuration to regenerate teacher trajectories using the network and Raphael at budget 128, compile them and continue training.
3. Configure [train_v4.yaml](../configs/train_v4.yaml) for each ExIt round. Specify both parent paths, a new output directory and seed, a fixed teacher dataset and one or more fresh datasets ordered oldest first. The ExIt search budget is 512. The default mix samples 30% teacher rows without replacement and applies an age factor of 0.75 per round to the other rows. The teacher development set is copied unchanged.
4. Select your candidate externally. Export or evaluate any explicitly chosen checkpoint. The earlier champion is only a reference for paired evaluation. Old teacher records, their derived checkpoints, automatic promotion and weight averaging are outside this workflow.

Every path is relative to the repository root. An unset model in a configuration stops execution at that stage. A single subcommand can take arguments directly or override the corresponding unique step in a YAML file.

```bash
uv run craftzero prepare --out runs/bootstrap
uv run craftzero split --out runs/bootstrap/cases
uv run craftzero scenarios --config configs/bootstrap.yaml
uv run craftzero generate --config configs/bootstrap.yaml
uv run craftzero dataset --config configs/bootstrap.yaml
uv run craftzero train --config configs/bootstrap.yaml
uv run craftzero report --config configs/bootstrap.yaml
uv run craftzero export --model runs/bootstrap/checkpoints/epoch-001.pt --out runs/bootstrap/candidate.safetensors
```

When running without a configuration, use `train --scratch` or supply a current training checkpoint via `--model`. Rerun identical commands to verify and reuse completed shards, compiled datasets, epochs and completed evaluation cases. Every epoch retains optimizer and schedule state. Use a new directory after changing the rules, generator, training code, frozen inputs or settings. Record hardware and toolchains too. Timing limits and floating-point implementations can affect exact replay across machines.

## Frozen data

[The input builder](../scripts/freeze_data.py) accepts the English CSV directory from [the pinned ffxiv-datamining revision](https://github.com/xivapi/ffxiv-datamining/tree/5d45773d35a859bf2ea25c20616554cb508bc5ae/csv/en). To rebuild, preserve the original line endings and run `uv run python scripts/freeze_data.py /path/to/ffxiv-datamining/csv/en`. It verifies source hashes and recipe output IDs.

- Each ordinary HQ target requires maximum quality. Explicit quality requirements take priority. Collectability thresholds use ten quality units per rating point. Cosmic mission percentages round up against the current maximum. Training samples available tiers with weights 15/25/60. Evaluation makes independent decisions for each available tier. The split lists 132 recipes missing at least one tier, including 12 with none. The 2,241 completion-only recipes are reserved for rule tests.
- A fixed split seed of 2026 keeps numerical clones, scaled templates, initial qualities and targets together. The 637 groups comprise 487 training groups (370 with usable targets), 65 validation, 65 test and 20 historical. The scenario seed can vary independently.
- [Sampling weights](../configs/sampling.yaml) are design choices. Every full cycle covers 2,600 level-100 recipes, 600 level 90–99, 400 level 50–89, 120 level 1–49, 200 synced and 80 safe Trained Eye starts. Use attainable material quality only, with 70% zero starts and zero on expert recipes. A quarter of scenarios perturb legal condition probabilities.
- Level-100 builds favor bare scrip gear, mixed sets and guaranteed slots. Item combinations and [melded profiles](../configs/player_gear_profiles.yaml) are filtered by final craftsmanship, control and specialization. The manifest reports missing gear categories and achieved frequencies. Trained Eye requires a guaranteed finish. Repeated cleanup actions after that opener receive no demonstration weight.
- Each panel has 303 base settings across unseen groups with low, typical and high gear, unseen builds on training recipes, condition shifts and special mechanics. Expanding known targets gives 429 validation and 501 test cases. Trained Eye has separate panels. Small training runs can leave some intended known groups unused, listed in `unseen_gear_groups`.

## Paired evaluation

```bash
uv run craftzero evaluate --panel val --scenarios runs/bootstrap/cases --models runs/bootstrap/candidate.safetensors --threads 0 --out runs/bootstrap/validation
uv run craftzero evaluate --panel val_7x --models exit44_soup.safetensors runs/bootstrap/candidate.safetensors --sims 512 --seeds 300 --threads 0 --out runs/bootstrap/paired
```

The first model is the reference. For a complete acceptance run, put the chosen model list in place of `null` in [acceptance.yaml](../configs/acceptance.yaml) and run the configuration. Validation defaults to 64 seeds, test and history to 300. Use 512 simulations per search. Set threads to 0 for all available cores or 1 for sequential games.

Both methods run in the same Rust benchmark binary. The policy-only method chooses the highest legal prior with the network's usual Raphael features. The serving method adds deterministic routes, handoff, finishing and MCTS. Search randomness is isolated from the paired environment stream. Compare `historical` on the 18 frozen `val_7x` cases with equal weight per axis. The desired serving macro success rate matches or exceeds the champion with zero failures to complete and zero lost guarantees. The eight `history` regressions are independent.

For the general `val` and `test` panels, `primary` equally weights available targets and low/typical builds within each unseen group, then averages groups. High gear and Trained Eye are separate. See `summary.csv`, `cases.csv`, `report.md` and `report.json` for success, full quality, tier downgrades, failures, lost guarantees, separate mean steps for completed and successful games, and paired differences with 95% intervals from 2,000 bootstrap resamples of paired seeds. Keep the per-seed JSONL for inspection. Limited evaluations are marked in the report.

### Level-100 stress test

Run [the 30 frozen `test_hard` cases](../data/benchmarks/test_hard_v1.json) separately after choosing a candidate. They reuse five held-out recipe groups from `test`. Keep their scores separate to avoid counting groups twice. No `--scenarios` directory is needed.

```bash
uv run craftzero evaluate --panel test_hard --models exit44_soup.safetensors runs/bootstrap/candidate.safetensors --sims 512 --seeds 300 --threads 0 --out runs/bootstrap/test_hard
```

Each group uses the same level-100 unsynced carpenter recipe across builds. The player starts at level 100 with zero quality and no Material Miracle. Targets are maximum quality for HQ, tier three for collectables or an explicit mission requirement. Items must be at least i690 and each build must pass both stat gates.

The report groups results only by outfit. Each outfit weights the five recipes equally and reports policy-only and serving outcomes separately. The measured `exit44_soup` baseline below uses 1,500 games per outfit per method, environment seeds 0–299 and 512 simulations per search. Serving had zero failures to complete and zero lost guarantees on every outfit.

| Section | Equipment | Craftsmanship / control / CP | Policy success | Serving success |
| --- | --- | --- | ---: | ---: |
| `i690` | Full i690, guaranteed slots | 4760 / 4405 / 580 | 21.07% | 36.20% |
| `i720_690` | i720 tools and armor, i690 accessories, guaranteed slots | 5210 / 4705 / 581 | 24.07% | 43.40% |
| `i720_750_unmelded` | i720 tools and armor, i750 accessories, no materia | 5120 / 4565 / 550 | 21.13% | 35.13% |
| `i720_750` | i720 tools and armor, i750 accessories, guaranteed slots | 5252 / 4749 / 599 | 23.40% | 47.53% |
| `i750` | Full i750, guaranteed slots | 5536 / 4992 / 599 | 24.87% | 52.40% |
| `i750_bis_plus` | i750 full BiS overmelds, HQ consumables and specialization | 5981 / 5481 / 787 | 58.27% | 98.47% |

The first five outfits use no consumables or specialization. The sixth uses the general test panel's `p73_bis_tc` build with `ceviche_hq`, `cunning_hq` and specialization. Its difference from the i750 guaranteed-slot build includes all of these bonuses.

At i690, workload (`required progress / base progress + remaining target quality / base quality`) must reach the `val_7x` median of 82.58. Durability cannot exceed the upper quartile of 70. The lower quartile CP ceiling of 610.25 applies to the first five builds. BiS uses the same recipes, targets and environment seeds. Rebuild the frozen file with `uv run python -m craftzero.benchmarks`. Use a new output directory when moving from the 25-case panel.

## Checks

Run `uv run pytest -q` after preparing the solver. Rust coverage runs with `cargo test --release --locked --manifest-path inference/Cargo.toml -p craftzero-bench -p craftzero-core -p craftzero-search`.
