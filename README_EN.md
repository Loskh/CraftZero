# CraftZero

[简体中文](README.md) | **English**

CraftZero is a research project on sequential decision-making for **Final Fantasy XIV** crafting. It integrates a **calibrated discrete stochastic simulator**, **exact Raphael lower/upper-bound certificates**, a **multi-recipe conditioned decomposed-value ResNet-MLP**, and **Gumbel Sequential Halving chance-node MCTS**, trained via Expert Iteration (ExIt).

> [!NOTE]
> **Repository Status**: This repository is currently undergoing cleanup and refactoring. At present, the standalone Rust inference engine (`inference/`) has been organized and released; the self-play data generation, model training, and benchmarking modules along with their documentation will be completed progressively.

---

## Algorithmic Architecture & How It Works

FFXIV crafting forms a constrained finite-horizon stochastic MDP featuring non-stationary condition transitions, probabilistic actions, and time-windowed mechanics. Static macro solvers cannot react to live branching outcomes, while pure neural policies lack hard completion guarantees. CraftZero bridges both with a **hybrid symbolic-certificate + neural chance-node MCTS** architecture:

```mermaid
flowchart TD
    State["Current State s_t<br/>(Recipe · Crafter Stats · Progress/Quality/Durability/CP/Buffs/Condition)"] --> Cert["Exact Symbolic Certificates & O(1) Lookup<br/>FinishSolver · QualityUpperBound · StepLowerBound"]
    Cert --> Mask["Safety Action Masking<br/>Prune actions whose continuations cannot guarantee progress → A_safe(s_t)"]
    Mask --> Handoff{"Strict Deterministic Handoff<br/>Provably guaranteed target quality<br/>or |A_safe(s_t)| = 1?"}

    Handoff -- "Yes (Deterministic Regime)" --> Det["Deterministic Optimal Continuation<br/>Zero-risk guarantee preservation"]
    Handoff -- "No (Stochastic Regime)" --> MCTS["Gumbel Sequential Halving MCTS<br/>Explicit Decision & Chance Nodes"]

    subgraph SearchLoop["Stochastic Tree Search & Neuro-Symbolic Leaf Evaluation"]
        MCTS --> Trans["Calibrated Discrete Stochastic Transition Model<br/>Action success/failure × condition transitions + DAG TT / Tree Reuse"]
        Trans --> Enc["Neuro-Symbolic Feature Encoder<br/>Board state + condition priors + leaf O(1) symbolic bounds"]
        Enc --> Net["Conditioned Residual Network (ResNet-MLP)<br/>Legal action prior π_θ + decomposed heads (p_success, rem_steps, E[Q])"]
        Net --> MCTS
    end

    Det --> Act["Selected Optimal Action a_t*"]
    MCTS --> Act
```

### Core Algorithmic Design

1. **Calibrated Discrete Stochastic Environment**
   Faithfully models in-game integer-truncated progress/quality formulas, unified cross-job crafting actions, deterministic and forced condition transitions (such as `Excellent → Poor`, `Good Omen → Good`, and 4-condition `Good/Poor → Normal`), and temporary condition distribution overrides, calibrated with empirical per-recipe-group condition priors.
2. **$O(1)$ Symbolic Certificates & Strict Handoff**
   Adapts and extends Raphael's exact dynamic-programming tables (`FinishSolver`, `QualityUpperBound`, `StepLowerBound`) to serve three algorithmic roles in the decision loop:
   - **Safety Masking**: One-step lookahead verification against `can_finish` eliminates progress-depletion failures ("busts") by construction;
   - **Neuro-Symbolic Conditioning**: Injects exact $O(1)$ quality upper bounds and step lower bounds into the neural encoder, improving value generalization across unseen recipes and gear tiers;
   - **Strict Handoff**: Immediately hands control to a deterministic optimal sequence once target quality becomes provably reachable under all future condition realizations.
3. **Multi-Recipe Conditioned Decomposed-Value Network**
   Uses a lightweight residual MLP conditioned on board state, condition priors, and symbolic bounds. Instead of regressing a single opaque scalar, the network outputs a co-suppressed masked action prior $\pi_\theta$ alongside three **decomposed value heads**—target attainment probability `p_success`, expected remaining steps `rem_steps`, and `expected_quality_ratio`—composed with a step penalty into the search utility.
4. **Chance-Node Gumbel Sequential Halving Search**
   Allocates tight simulation budgets via without-replacement Gumbel-Top-$k$ sampling and Sequential Halving at the root while explicitly expanding decision nodes and environment chance nodes (action success/failure × condition transitions). A directed acyclic graph (DAG) transposition table merges equivalent states reached via transpositions, and explored subtrees are reused across consecutive turns.

For engineering details on the pure-Rust SIMD neural backend, workspace crate layout, and compressed persistent solver cache, see [docs/architecture.md](docs/architecture.md).

---

## In-process inference

The [model repository](https://huggingface.co/Loskh/CraftZero) publishes weights and a signed manifest. The host application downloads and verifies the weights, then passes the local file path to the engine.

Build `craftzero-inference` and pass the recipe, crafter stats and current state through the [C API](inference/include/craftzero.h) or [C# bindings](inference/bindings/CraftZero.cs). Enable the `catalog` feature to query an external recipe snapshot. See the [integration guide](docs/native-inference.md).

## Inference Server & Building from Source (`inference/`)

### Running the Standalone Windows Binary

Download `craftzero-serve-win-x64.zip` from [Releases](https://github.com/Loskh/CraftZero/releases) (ships with an embedded compressed recipe catalog; no Python, PyTorch, or CUDA required) and keep the chosen executable alongside the `.safetensors` model weights file:

- `craftzero-serve-avx2.exe` — `x86-64-v3` (AVX2/FMA) + PGO + fat LTO (recommended for modern Intel / AMD CPUs)
- `craftzero-serve-avx512.exe` — `x86-64-v4` (AVX-512) + PGO + fat LTO (for AMD Zen 4/5 and AVX-512 Intel CPUs)
- `craftzero-serve.exe` — Generic `x86-64` + PGO + fat LTO (compatible with any 64-bit CPU)

Start the server (listens on `http://127.0.0.1:8765` by default, with persistent solver cache in `<exe_dir>\cache\solver`):

```powershell
.\craftzero-serve-avx2.exe
```

Health check & embedded catalog lookup:

```powershell
curl http://127.0.0.1:8765/health
curl "http://127.0.0.1:8765/recipes/lookup?recipe_id=36208"
```

See [docs/serve-api.md](docs/serve-api.md) for the complete `POST /advise` wire protocol, action ID reference, and CLI options.

### Building the Rust Inference Engine from Source

```powershell
# Standard release build
cargo build --manifest-path inference/Cargo.toml --release -p craftzero-serve

# Multi-target PGO + fat LTO release build (requires llvm-tools-preview via rustup)
powershell -NoProfile -ExecutionPolicy Bypass -File inference/scripts/build_release.ps1 -Targets generic,avx2,avx512
```

---

## Solve Logs

By default, `craftzero-serve` appends structured solve records by local date to `logs/serve/YYYY-MM-DD.jsonl` (relative to the working directory). Use `--log-dir <path>` to change the directory or `--no-log` to disable file logging.

- **Standard Solve Records**: Each line corresponds to one `POST /advise` call, recording the receive timestamp, model metadata (name, SHA-256, encoder, and schema version), server runtime parameters and rules version, request payload, recipe identification and calibration details (match source, `rlvl`, base progress/quality, condition profile source, and next-step condition distribution), $O(1)$ solver bounds, cache hit status and prepare/solve timing breakdown, decision source, effective target quality, and search budget. The `response` object records the recommended action, elapsed latency, decomposed value heads, candidate action statistics, and `meta` summary; deterministic direct-finish or already-terminal states omit search scores.
- **Errors & Preview Caveats**: Validation failures and solver errors (HTTP `422` / `500`) log the actual HTTP status code, error type/message, and elapsed time. Logs may include preview or simulation requests and therefore cannot be treated on their own as ground-truth confirmation of actions executed in-game. Log files are not rotated or purged automatically.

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
