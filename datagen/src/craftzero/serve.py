"""Canonical serve-preset search shared by paired Monte Carlo and self-play.

The deployable inference engine is the Rust core library (`inference/`); this
module only keeps the Python reference search used by evaluation and data generation.
"""

from __future__ import annotations

from craftzero.search.config import SearchConfig
from craftzero.search.mcts import StochasticMCTS
from craftzero.sim.env import TargetRewardFn


def make_search_mcts(
    ctx,
    oracle,
    evaluator,
    sims: int,
    target_step_penalty: float = 1e-3,
    *,
    gumbel_max_considered: int | None = None,
    reuse_tree: bool = True,
    use_transposition_table: bool = True,
) -> StochasticMCTS:
    """Create a configured StochasticMCTS matching canonical V4.1+ Serve settings."""
    max_considered = (12 if sims >= 128 else 8) if gumbel_max_considered is None else gumbel_max_considered
    search_cfg = SearchConfig(
        num_simulations=sims,
        gumbel_max_considered=max_considered,
        eval_batch_size=8,
        reuse_tree=reuse_tree,
        use_transposition_table=use_transposition_table,
    )
    reward_fn = TargetRewardFn(step_penalty=target_step_penalty)
    return StochasticMCTS(
        ctx,
        evaluator,
        config=search_cfg,
        reward_fn=reward_fn,
        finish_solver=oracle.finish_solver,
        hard_bounds_fn=getattr(evaluator, "hard_bounds", None),
        enforce_hs_consume=True,
        prune_irrelevant_fa=True,
    )


def search_advice(
    sim_state,
    ctx,
    oracle,
    evaluator,
    sims: int,
    rng,
    target_step_penalty: float = 1e-3,
    *,
    temperature: float = 0.0,
    add_noise: bool = False,
    gumbel_max_considered: int | None = None,
    reuse_tree: bool = True,
    use_transposition_table: bool = True,
    mcts: StochasticMCTS | None = None,
):
    """Single canonical Serve search implementation for paired MC and self-play."""
    if mcts is None:
        mcts = make_search_mcts(
            ctx,
            oracle,
            evaluator,
            sims,
            target_step_penalty,
            gumbel_max_considered=gumbel_max_considered,
            reuse_tree=reuse_tree,
            use_transposition_table=use_transposition_table,
        )
    return mcts.search(sim_state, rng, temperature=temperature, add_noise=add_noise)
