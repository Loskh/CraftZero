# CraftZero data generation

Run `uv run craftzero prepare --out runs/bootstrap` from the repository root to compile the Rust FFI solver and benchmark. The uv workspace installs both halves of the shared Python namespace. See the [minimal reproduction guide](../docs/reproduce-en.md) and [V2 dataset guide](../docs/dataset-v2-en.md) for offline inputs, scenario generation, online PPO+ExIt training, and replay verification.

- `craftzero.pipeline` builds real equipment combinations, verifies artifact provenance and produces paired Rust reports.
- `craftzero.sim`: FFXIV 7.x crafting simulator, rules (`7.x-20261226.1`), condition distributions, and player gear profiles.
- `craftzero.raphael`: Recipe catalog, splits, and unified `craftzero_solver` FFI wrapper.
- `craftzero.search`: Gumbel-Max DAG MCTS (`SearchConfig`, `StochasticMCTS`), `FinishSolver`, and `O1OracleMetricsCache`.
- `craftzero.v4`: `arena`, `teacher`, `dataset`, `replay_mix`, `handoff`, `decision`, `identity`, `materials`, `panels`, `sampling`, `report`, `contrast`, `verify`, `inference_server`.
