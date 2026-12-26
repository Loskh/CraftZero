"""Focused tests for canonical Gumbel-Max DAG MCTS (Track 1 + Track 2) & hard_bounds."""

from dataclasses import replace

import numpy as np

from craftzero.model.evaluator import masked_softmax
from craftzero.raphael.midstate_solver import MidstateSolverPool
from craftzero.search.config import SearchConfig
from craftzero.search.low_gear import O1OracleMetricsCache
from craftzero.search.mcts import StochasticMCTS, _halving_rounds
from craftzero.search.mpc import MidstateContinuationOracle, MPCConfig
from craftzero.sim.constants import NUM_ACTIONS, Action, Condition
from craftzero.sim.recipe import CrafterStats, RecipeSpec, SimContext
from craftzero.sim.state import SimState
from craftzero.v4.identity import catalog


class _DummyEvaluator:
    def evaluate_batch(self, states, ctxs, masks):
        n = len(states)
        logits = np.zeros((n, NUM_ACTIONS), dtype=np.float32)
        priors = masked_softmax(logits, masks)
        values = np.full(n, 0.5, dtype=np.float32)
        aux = np.full((n, 2), 0.5, dtype=np.float32)
        return priors, values, aux


def _ctx():
    r = RecipeSpec("t", 690, 2000, 4000, 70, 170, 150, 90, 75, conditions_flag=15)
    return SimContext.create(r, CrafterStats(5000, 4500, 600, 100, False))


def test_halving_rounds_spend_exactly_the_requested_budget():
    assert list(_halving_rounds(12, 192)) == [(12, 64), (6, 64), (3, 64)]
    assert list(_halving_rounds(8, 9)) == [(8, 8), (4, 1)]
    for limit in range(1, NUM_ACTIONS + 1):
        for budget in range(1, 2049):
            width = min(limit, budget)
            remaining = budget
            for count, size in _halving_rounds(limit, budget):
                assert count == width and 0 < size <= remaining
                width //= 2
                remaining -= size
            assert remaining == 0


def test_simulations_count_only_new_root_visits():
    ctx = _ctx()
    state = SimState.initial(ctx)
    rng = np.random.default_rng(42)
    for budget, limit in ((1, 8), (9, 8), (13, 7), (192, 12), (512, 12), (2048, 12)):
        cfg = SearchConfig(num_simulations=budget, gumbel_max_considered=limit, eval_batch_size=7)
        mcts = StochasticMCTS(ctx, _DummyEvaluator(), cfg)
        visits = 0
        for _ in range(2):
            result = mcts.search(state, rng, temperature=0.0, add_noise=False)
            current = sum(child.visit_count for child in mcts.root.children.values())
            assert current - visits == result.sims_executed == budget
            visits = current

    forced = StochasticMCTS(ctx, _DummyEvaluator(), allowed_actions=(Action.BASIC_SYNTHESIS,))
    assert forced.search(state, rng).sims_executed == 0


def test_track1_low_q_scaling_and_high_q_guard():
    mcts = StochasticMCTS(_ctx(), _DummyEvaluator(), SearchConfig(num_simulations=16))
    low_q = np.array([0.0152, 0.0095], dtype=np.float64)
    high_q = np.array([0.970, 0.968], dtype=np.float64)
    assert mcts._sigma_q_gain(low_q) > 5.0
    assert mcts._sigma_q_gain(high_q) == 1.0
    # Low-Q relative difference must overcome a mild prior disadvantage.
    sig_low = mcts._sigma_q(low_q, 28, ref_q=low_q)
    assert (sig_low[0] - sig_low[1]) > 1.5


def test_track2_dag_tt_and_tree_reuse():
    ctx = _ctx()
    s0 = SimState.initial(ctx)
    cfg = SearchConfig(num_simulations=32, eval_batch_size=4, reuse_tree=True, use_transposition_table=True)
    mcts = StochasticMCTS(ctx, _DummyEvaluator(), cfg)
    rng = np.random.default_rng(42)
    r0 = mcts.search(s0, rng, temperature=0.0, add_noise=False)
    assert r0.tree_reused is False
    assert r0.sims_executed > 0

    ch = mcts.root.children[r0.action]
    nxt = ch.outcomes[0][1]
    reused = mcts.advance_root(r0.action, nxt)
    assert reused is True
    r1 = mcts.search(nxt, rng, temperature=0.0, add_noise=False)
    assert r1.tree_reused is True


def test_hard_bounds_no_false_zero_on_unfinishable_normal():
    ctx = _ctx()
    # Normal FinishSolver might report can_finish=False with low CP, yet Material Miracle/gamble exist.
    s_low = replace(SimState.initial(ctx), cp=0, durability=10, progress=0, quality=0, condition=int(Condition.NORMAL))
    with MidstateContinuationOracle(MPCConfig(threads=1, use_adversarial=False)) as oracle:
        oracle.prepare_scenario(ctx)
        cache = O1OracleMetricsCache(oracle)
        assert cache.hard_bounds(s_low, ctx) == (None, None)
        s_dead = replace(s_low, durability=0)
        assert cache.hard_bounds(s_dead, ctx) == (0.0, 0.0)
        s_hopeless = replace(ctx.recipe and s_low, step=ctx.max_steps - 1, quality=0)
        assert cache.hard_bounds(s_hopeless, ctx) == (0.0, 0.0)
        assert Action.BASIC_SYNTHESIS.value == 0


def test_heart_and_soul_metrics_are_independent_of_condition_order():
    stats = CrafterStats(5000, 4500, 120, specialist=True, manipulation=False)
    ctx = SimContext.create(catalog().to_recipe_spec(36208), stats)
    normal = SimState(
        step=30, progress=8000, quality=21000, durability=5, cp=6,
        trained_perfection_used=True, heart_and_soul_active=True, heart_and_soul_used=True,
    )
    malleable = replace(normal, condition=int(Condition.MALLEABLE))
    with MidstateContinuationOracle(MPCConfig(threads=1)) as oracle:
        oracle.prepare_scenario(ctx)
        cache = O1OracleMetricsCache(oracle)
        for first, second in ((normal, malleable), (malleable, normal)):
            cache.reset_cache()
            for state in (first, second, first):
                expected = (False, 0, 255) if state == normal else (True, 21000, 1)
                assert cache.query_norm_metrics(state, ctx) == expected
        cache.reset_cache()
        good = replace(normal, condition=int(Condition.GOOD))
        assert cache.query_norm_metrics(good, ctx) == (False, 0, 255)


def test_solver_pool_respects_context_limits_in_both_orders():
    stats = CrafterStats(5000, 4500, 60, specialist=True)
    ctx = SimContext.create(replace(_ctx().recipe, durability=20), stats)
    variants = (
        ctx,
        replace(ctx, stats=replace(stats, manipulation=False)),
        replace(ctx, stats=replace(stats, delineations=0)),
        replace(ctx, max_steps=10),
    )
    state = replace(SimState.initial(ctx), step=10, progress=ctx.recipe.progress - 1)
    for order in (variants, variants[::-1]):
        with MidstateSolverPool(threads_per_handle=1) as pool:
            for scenario in order:
                handle = pool.get_or_create(scenario)
                assert handle.ctx == scenario
                assert handle.can_finish(state) == (state.step < scenario.max_steps)
                assert pool.get_or_create(scenario) is handle
