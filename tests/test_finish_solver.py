from dataclasses import replace
from types import SimpleNamespace

import pytest

from craftzero.search.finish_solver import FinishSolver
from craftzero.search.low_gear import _is_one_step_endgame_hopeless
from craftzero.sim.constants import Action, Condition
from craftzero.sim.recipe import CrafterStats, SimContext
from craftzero.sim.rules import apply_action_outcome, chance_outcomes, is_action_legal
from craftzero.sim.state import SimState
from craftzero.v4.decision import fixed_advice
from craftzero.v4.identity import catalog


def _expert(**stats):
    return SimContext.create(
        catalog().to_recipe_spec(36208), CrafterStats(5000, 4500, 640, **stats)
    )


@pytest.fixture(params=[False, True], ids=["python", "ffi"])
def make_solver(request):
    def create(ctx):
        solver = FinishSolver(ctx, use_rust=request.param)
        if request.param:
            assert solver._rust_ptr is not None
        return solver

    return create


def test_sturdy_allows_a_touch_before_finishing():
    ctx = _expert(specialist=False)
    state = SimState(
        step=30,
        progress=9200,
        quality=22400,
        durability=5,
        cp=25,
        condition=Condition.STURDY,
        trained_perfection_used=True,
    )
    assert not _is_one_step_endgame_hopeless(state, ctx)
    assert _is_one_step_endgame_hopeless(replace(state, step=ctx.max_steps - 1), ctx)
    outcomes = chance_outcomes(state, ctx, Action.PRUDENT_TOUCH)
    assert len(outcomes) == 7
    for _, nxt in outcomes:
        assert nxt.durability == 2
        end = apply_action_outcome(nxt, ctx, Action.BASIC_SYNTHESIS, True)
        assert end.is_completed(ctx) and end.quality >= ctx.target_quality


def test_finish_requires_unlocked_manipulation(make_solver):
    state = SimState(
        step=10,
        progress=6294,
        quality=22500,
        durability=15,
        cp=96,
        waste_not=8,
        trained_perfection_used=True,
    )
    for unlocked in (False, True):
        ctx = _expert(specialist=False, manipulation=unlocked)
        solver = make_solver(ctx)
        assert solver.can_finish(state) is unlocked
        assert (solver.find_finish_sequence(state) is not None) is unlocked
        for fast in (False, True):
            _, safe = solver.safe_action_mask(state, use_fast_paths=fast)
            assert safe is unlocked


def test_trained_eye_must_leave_a_finish(make_solver):
    ctx = SimContext.create(
        catalog().to_recipe_spec(35584),
        CrafterStats(3950, 3660, 300, specialist=False),
        target_quality=1000,
    )
    state = SimState.initial(ctx)
    solver = make_solver(ctx)
    assert solver.can_finish(state)
    assert is_action_legal(state, ctx, Action.TRAINED_EYE)
    assert not solver.is_action_safe(state, Action.TRAINED_EYE)
    assert fixed_advice(state, ctx, SimpleNamespace(finish_solver=solver)) == (None, None)
    easy = replace(ctx, recipe=replace(ctx.recipe, progress=1))
    assert fixed_advice(state, easy, SimpleNamespace(finish_solver=make_solver(easy))) == (
        Action.TRAINED_EYE,
        "opener",
    )


def test_remaining_steps_match_level_seven_reference(make_solver):
    ctx = _expert(specialist=False, level=7)
    ctx = replace(
        ctx,
        recipe=replace(ctx.recipe, progress=180, durability=80),
        base_progress=10,
        stats=replace(ctx.stats, cp=352),
    )
    solver = make_solver(ctx)
    state = SimState(step=1, durability=80, cp=352)
    frontier = {state}
    steps = 0
    while steps < 22 and not any(s.is_completed(ctx) for s in frontier):
        steps += 1
        frontier = {
            apply_action_outcome(s, ctx, act, True)
            for s in frontier
            for act in (Action.BASIC_SYNTHESIS, Action.MASTERS_MEND)
            if is_action_legal(s, ctx, act)
        }
    assert steps == 22 and any(s.is_completed(ctx) for s in frontier)
    for appraisal in (0, 5):
        for left in (22, 20, 19, 21, 23, 20, 22):
            s = replace(state, step=ctx.max_steps - left, final_appraisal=appraisal)
            assert solver.can_finish(s) == (left >= steps)


def test_specialist_finish_respects_delineations_and_zero_step_actions(make_solver):
    ctx = _expert(specialist=True)
    solver = make_solver(ctx)
    state = SimState(
        step=30,
        progress=8400,
        quality=22400,
        durability=15,
        cp=24,
        trained_perfection_used=True,
    )
    outcomes = chance_outcomes(state, ctx, Action.BASIC_TOUCH)
    assert len(outcomes) == 7
    for _, nxt in outcomes:
        if nxt.condition != Condition.GOOD:
            assert is_action_legal(nxt, ctx, Action.HEART_AND_SOUL)
            nxt = apply_action_outcome(nxt, ctx, Action.HEART_AND_SOUL, True)
        assert is_action_legal(nxt, ctx, Action.INTENSIVE_SYNTHESIS)
        end = apply_action_outcome(nxt, ctx, Action.INTENSIVE_SYNTHESIS, True)
        assert end.is_completed(ctx) and end.quality >= ctx.target_quality
    for fast in (False, True):
        for used in (0, 3, 0):
            s = replace(state, careful_obs_used=used)
            mask, safe = solver.safe_action_mask(s, use_fast_paths=fast)
            assert safe and bool(mask[Action.BASIC_TOUCH]) == (used == 0)
    last = replace(state, step=ctx.max_steps - 1, durability=5, cp=6)
    assert solver.find_finish_sequence(last) == (Action.HEART_AND_SOUL, Action.INTENSIVE_SYNTHESIS)
    spent = replace(last, heart_and_soul_used=True)
    assert not solver.can_finish(spent)
    assert solver.can_finish(replace(spent, heart_and_soul_active=True))
