# CraftZero `datagen/`

Python self-play, dataset generation, replay mixing, and `val_7x` evaluation module.

Shares the `craftzero` / `craftzero.v4` PEP 420 namespace package with `../training/`.
Make sure both `datagen/src` and `training/src` are on `PYTHONPATH` (already configured in root `pyproject.toml` for `pytest`), and build the Rust FFI solver library first:

```bash
cargo build --manifest-path ../inference/Cargo.toml --release -p craftzero-ffi
```

Key modules:
- `craftzero.sim`: FFXIV 7.x crafting simulator, rules (`7.x-20261226.1`), condition distributions, and player gear profiles.
- `craftzero.raphael`: Recipe catalog, splits, and unified `craftzero_solver` FFI wrapper.
- `craftzero.search`: Gumbel-Max DAG MCTS (`SearchConfig`, `StochasticMCTS`), `FinishSolver`, and `O1OracleMetricsCache`.
- `craftzero.v4`: `arena`, `teacher`, `dataset`, `replay_mix`, `handoff`, `decision`, `identity`, `materials`, `panels`, `sampling`, `report`, `contrast`, `verify`, `inference_server`.
