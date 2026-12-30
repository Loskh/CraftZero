from dataclasses import asdict, replace

import numpy as np
import pytest

from craftzero.cli.paired_exit import plan, select_cases, validate_pair
from craftzero.sim.constants import Action
from craftzero.sim.recipe import CrafterStats, SimContext
from craftzero.sim.rules import legal_action_mask
from craftzero.sim.state import SimState
from craftzero.v4.arena import draw
from craftzero.v4.identity import catalog


def paired():
    recipe = replace(catalog().to_recipe_spec(1), progress=1)
    c = SimContext.create(recipe, CrafterStats(5000, 4500, 640))
    cfg = dict(cf_opening_prob=1, cf_defer_tp_prob=1, defer_tp_until=10)
    game = plan({"miracle": "off"}, c, cfg, 12345)
    return c, game


def test_environment_stream_is_independent_of_interventions():
    c, game = paired()
    expected = np.random.default_rng(12345).random((len(game["uniforms"]), 2))
    np.testing.assert_array_equal(game["uniforms"], expected)
    assert game["defer_until"] == 10
    assert legal_action_mask(SimState.initial(c), c)[game["opening"]]


def test_only_paired_verified_trajectories_contribute_to_diagnostics():
    c, game = paired()
    s = replace(SimState.initial(c), material_miracle_available=False)
    mask = np.flatnonzero(legal_action_mask(s, c)).tolist()
    row = {}
    for mode, action in [("greedy", Action.BASIC_SYNTHESIS), ("search", Action.CAREFUL_SYNTHESIS)]:
        assert action in mask
        end, ok = draw(s, c, action, *game["uniforms"][0])
        assert end.is_completed(c)
        row[mode] = dict(
            seed=game["seed"],
            timing="off",
            proof=dict(white=False, guarantee=False),
            decisions=[
                dict(
                    action=action,
                    mask=mask,
                    policy=[[action, 1.0]],
                    condition=end.condition,
                    success=ok,
                    source=mode,
                    metrics={},
                    state=asdict(s),
                    predicted=0.5,
                    value=0.1,
                )
            ],
            final=asdict(end),
            completed=True,
            quality=0.0,
            hit=False,
        )
    result = validate_pair(row, c, game)
    assert result["first"]["at"] == 0
    assert result["first"]["net_action"] == Action.BASIC_SYNTHESIS
    assert result["premature"] and not result["net_bust"]
    row["search"]["seed"] += 1
    with pytest.raises(AssertionError):
        validate_pair(row, c, game)
    row["search"]["seed"] -= 1
    row["greedy"]["decisions"][0]["condition"] += 1
    with pytest.raises(AssertionError):
        validate_pair(row, c, game)


def test_selection_cannot_overlap_auxiliary_dev():
    cases = ["a", "b", "c", "dev"]
    assert select_cases(cases, 1, "2,0") == ["c", "a", "dev"]
    for bad in [[3], [-1], [1, 1], [], [True]]:
        with pytest.raises(ValueError):
            select_cases(cases, 1, bad)
