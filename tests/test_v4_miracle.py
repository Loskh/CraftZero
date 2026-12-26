from dataclasses import replace

import numpy as np
import pytest

from craftzero.sim.conditions import calibrated
from craftzero.sim.constants import Action, Condition
from craftzero.sim.recipe import CrafterStats, SimContext
from craftzero.sim.rules import (
    MIRACLE_DIST,
    apply_action_outcome,
    chance_outcomes,
    is_action_legal,
    next_condition_dist,
    sample_step,
)
from craftzero.sim.state import SimState
from craftzero.v4.identity import catalog

MM = Action.MATERIAL_MIRACLE


def test_material_miracle_confirmed_mechanics():
    c = SimContext.create(
        calibrated(catalog().to_recipe_spec(37391), True), CrafterStats(5140, 4585, 565)
    )
    s = SimState.initial(c)
    assert MM.value == 37 and not is_action_legal(s, c, MM)
    offered = replace(s, material_miracle_available=True)
    assert is_action_legal(offered, c, MM)
    assert apply_action_outcome(offered, c, MM, False) == offered

    # Activation refreshes immediately into MIRACLE_DIST (even from POOR) with no step/CP/dur cost.
    act_outcomes = chance_outcomes(offered, c, MM)
    assert [(Condition(st.condition), p) for p, st in act_outcomes] == list(MIRACLE_DIST)
    assert all(
        st.step == offered.step
        and st.cp == offered.cp
        and st.durability == offered.durability
        and st.material_miracle_remaining_seconds == 45.0
        for _, st in act_outcomes
    )
    poor_outcomes = chance_outcomes(replace(offered, condition=int(Condition.POOR)), c, MM)
    assert [(Condition(st.condition), p) for p, st in poor_outcomes] == list(MIRACLE_DIST)

    # Cast-time expiry boundary: prev_rem > ctx.decision_delay (0.4s)
    for rem in [0.39, 0.40, 0.41, 1.50, 3.40]:
        timed = replace(s, material_miracle_remaining_seconds=rem)
        after, _ = sample_step(timed, c, Action.BASIC_TOUCH, np.random.default_rng(0))
        expected_rem = max(0.0, round(rem - 3.4, 6))
        assert after.material_miracle_remaining_seconds == pytest.approx(expected_rem)
        dist = next_condition_dist(0, after, c, Action.BASIC_TOUCH, prev_miracle_seconds=rem)
        assert dist == (MIRACLE_DIST if rem > c.decision_delay else c.active_conditions)

    # Final Appraisal preserves condition even during Miracle.
    fa_state = replace(
        s, condition=int(Condition.MALLEABLE), progress=100, material_miracle_remaining_seconds=1.5
    )
    assert chance_outcomes(fa_state, c, Action.FINAL_APPRAISAL)[0][1].condition == int(
        Condition.MALLEABLE
    )

    with pytest.raises(ValueError):
        replace(act_outcomes[0][1], material_miracle_available=True)


def test_served_miracle_is_single_use():
    from pydantic import ValidationError

    from craftzero.serve import StatePayload

    StatePayload(material_miracle_available=True)
    StatePayload(material_miracle_remaining_seconds=12.5)
    with pytest.raises(ValidationError, match="activated again"):
        StatePayload(material_miracle_available=True, material_miracle_remaining_seconds=1)
