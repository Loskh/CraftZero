from dataclasses import replace

import pytest

from craftzero.raphael.midstate_solver import MidstateSolverHandle
from craftzero.search.mpc import MidstateContinuationOracle, MPCConfig
from craftzero.sim.constants import Action
from craftzero.sim.recipe import CrafterStats, RecipeSpec, SimContext
from craftzero.sim.rules import apply_action_outcome, is_action_legal
from craftzero.sim.state import SimState


def _context(specialist=False):
    recipe = RecipeSpec("test", 690, 3000, 20000, 60, 170, 150, 90, 75)
    ctx = SimContext.create(recipe, CrafterStats(5000, 4500, 120, specialist=specialist))
    return replace(ctx, base_progress=100, base_quality=133)


def test_interrupted_delineation_branch_does_not_poison_continuations():
    ctx = _context(specialist=True)
    state = SimState(
        step=29,
        progress=2840,
        quality=19750,
        cp=67,
        durability=5,
        trained_perfection_used=True,
        careful_obs_used=2,
    )
    with MidstateContinuationOracle(MPCConfig(threads=1, use_adversarial=False)) as oracle:
        oracle.prepare_scenario(ctx)
        limited, _, _ = oracle.solve_continuation(state, max_nodes=9)
        assert limited.solved and limited.final_quality == 19949
        assert not limited.optimal
        retry, ran, hit = oracle.solve_continuation(state, min_quality=ctx.target_quality)
        assert ran and not hit
        assert retry.solved and retry.optimal and retry.final_quality == 20016
        cached, ran, hit = oracle.solve_continuation(state, min_quality=ctx.target_quality)
        assert hit and not ran and cached == retry
    with MidstateSolverHandle.create(ctx, threads=1) as fresh:
        cold = fresh.solve_from(state, min_quality=ctx.target_quality)
        assert cold.solved and cold.optimal
        assert (cold.final_quality, cold.actions) == (retry.final_quality, retry.actions)


def test_truncated_final_appraisal_does_not_prove_impossibility():
    ctx = _context()
    state = SimState(
        step=29,
        progress=2950,
        quality=ctx.target_quality,
        cp=35,
        durability=5,
        trained_perfection_used=True,
        final_appraisal=5,
    )
    cur = state
    for action in (Action.OBSERVE,) * 5 + (Action.BASIC_SYNTHESIS,):
        assert is_action_legal(cur, ctx, action)
        cur = apply_action_outcome(cur, ctx, action, True)
    assert cur.is_completed(ctx)
    with MidstateSolverHandle.create(ctx, threads=1) as solver:
        result = solver.solve_from(state)
        assert result.solved and not result.optimal
        assert result.actions == (Action.OBSERVE,) * 5 + (Action.BASIC_SYNTHESIS,)
        incomplete = solver.solve_from(replace(state, cp=28))
        assert not incomplete.optimal and incomplete.status == "interrupted"


@pytest.mark.parametrize("max_nodes", [0, 100])
def test_final_appraisal_can_retry_with_a_looser_duration(max_nodes):
    ctx = _context()
    state = SimState(
        step=29,
        progress=2950,
        quality=ctx.target_quality,
        cp=18,
        durability=5,
        trained_perfection_used=True,
        final_appraisal=1,
    )
    with MidstateContinuationOracle(MPCConfig(threads=1)) as oracle:
        oracle.prepare_scenario(ctx)
        bounds = dict(
            min_quality=ctx.target_quality, max_steps=2, max_duration=5, max_nodes=max_nodes
        )
        limited, _, _ = oracle.solve_continuation(state, strict_better=True, **bounds)
        assert limited.status == "interrupted" and not limited.optimal
        retry, ran, hit = oracle.solve_continuation(state, **bounds)
        assert ran and not hit and retry.solved and not retry.optimal
        assert retry.actions == (Action.VENERATION, Action.BASIC_SYNTHESIS)
        assert (retry.steps, retry.duration) == (2, 5)


@pytest.mark.parametrize(
    "steps,duration,strict,accepted",
    [
        (2, 5, True, False),
        (2, 6, True, False),
        (2, 6, False, True),
        (2, 7, True, True),
        (3, 1, True, True),
        (1, 10, False, False),
    ],
)
def test_final_appraisal_applies_the_full_score(steps, duration, strict, accepted):
    ctx = _context()
    state = SimState(
        step=29,
        progress=2950,
        quality=ctx.target_quality,
        cp=0,
        durability=15,
        trained_perfection_used=True,
        final_appraisal=1,
    )
    with MidstateSolverHandle.create(ctx, threads=1) as solver:
        result = solver.solve_from(
            state,
            min_quality=ctx.target_quality,
            max_steps=steps,
            max_duration=duration,
            strict_better=strict,
        )
        assert result.solved is accepted
        if accepted:
            assert (result.steps, result.duration) == (2, 6)
