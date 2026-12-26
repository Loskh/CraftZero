from dataclasses import replace

import pytest

from craftzero.raphael.conditions_data import supports_adversarial
from craftzero.sim.conditions import COMMUNITY_GROUPS, VERSION, calibrated, reweight
from craftzero.sim.constants import Action, Condition
from craftzero.sim.recipe import CrafterStats, SimContext
from craftzero.sim.rules import chance_outcomes, next_condition_dist
from craftzero.sim.state import SimState
from craftzero.v4.identity import catalog
from craftzero.v4.panels import panel


def scenario(rid, kind="base"):
    c = catalog()
    r = calibrated(c.to_recipe_spec(rid), c.recipes[rid].is_cosmic, kind)
    return SimContext.create(r, CrafterStats(5140, 4585, 565))


@pytest.mark.parametrize("rid", [37384, 37385, 37386, 37389, 37391, 37394])
def test_rows(rid):
    ctx = scenario(rid)
    for color in Condition:
        s = replace(SimState.initial(ctx), condition=int(color))
        dist = next_condition_dist(color, s, ctx, Action.OBSERVE)
        assert sum(p for _, p in dist) == pytest.approx(1) and min(p for _, p in dist) > 0
        assert dist == tuple((n.condition, p) for p, n in chance_outcomes(s, ctx, Action.OBSERVE))
        assert next_condition_dist(color, s, ctx, Action.FINAL_APPRAISAL) == ((color, 1),)
        assert next_condition_dist(color, replace(s, durability=0), ctx, Action.OBSERVE) == (
            (color, 1),
        )
        if color in (2, 9, 10):
            assert dist == (({2: 3, 9: 1, 10: 5}[color], 1),)
        if color == 1 and rid in (37394, 37391):
            assert dist == ((0, 1),)
        if color == 1 and rid == 37389:
            assert dict(dist)[1] == 0.04


def test_alternatives():
    jelly_base = scenario(37384).recipe
    assert jelly_base.condition_source == "community:31"
    assert jelly_base.condition_probs[Condition.NORMAL] == pytest.approx(0.68)
    assert jelly_base.condition_probs[Condition.GOOD] == pytest.approx(0.02)
    assert jelly_base.condition_probs[Condition.GOOD_OMEN] == pytest.approx(0.30)

    assert scenario(37385).recipe.condition_samples is None
    with pytest.raises(ValueError):
        reweight(scenario(37394).recipe, [0] * 10 + [1])


def test_full_community_table_coverage():
    cat = catalog()
    assert VERSION == "7.x-20261226.1"
    assert len(COMMUNITY_GROUPS) == 63

    # Every community group key must hit at least one expert recipe and have valid probs.
    hit_keys = set()
    expert_total = 0
    expert_community = 0
    for rid, entry in cat.recipes.items():
        spec = cat.to_recipe_spec(rid)
        if not spec.is_expert:
            continue
        expert_total += 1
        cal = calibrated(spec, entry.is_cosmic)
        assert not supports_adversarial(cal)
        assert sum(cal.condition_probs) == pytest.approx(1.0)
        if cal.condition_source.startswith("community:"):
            expert_community += 1
            hit_keys.add((spec.durability, spec.progress, spec.quality, spec.conditions_flag))

    assert hit_keys == set(COMMUNITY_GROUPS)
    assert expert_total == 544
    assert expert_community == 536

    # All expert recipes in val and test panels must be backed by the community table.
    for side in ("val", "test"):
        for case in panel(side):
            spec = cat.to_recipe_spec(case.rid)
            if not spec.is_expert:
                continue
            cal = calibrated(spec, cat.recipes[case.rid].is_cosmic)
            assert cal.condition_source.startswith("community:"), f"{side} {case.rid} fell back"

    # Spot-check key val/test/history recipes against community sheet rows.
    assert scenario(36196).recipe.condition_probs[Condition.CENTERED] == pytest.approx(0.40)
    assert scenario(37323).recipe.condition_probs[Condition.CENTERED] == pytest.approx(0.40)
    assert scenario(36202).recipe.condition_probs[Condition.GOOD] == pytest.approx(0.02)
    assert scenario(36202).recipe.condition_probs[Condition.GOOD_OMEN] == pytest.approx(0.30)
    assert scenario(37986).recipe.condition_probs[Condition.ROBUST] == pytest.approx(0.05)
    assert scenario(37527).recipe.condition_probs[Condition.ROBUST] == pytest.approx(0.05)


def test_rlvl751_non_expert_four_color_and_adversarial():
    cat = catalog()
    r751_ids = [rid for rid in cat.recipes if cat.to_recipe_spec(rid).rlvl == 751]
    assert len(r751_ids) == 40
    for rid in r751_ids:
        raw = cat.to_recipe_spec(rid)
        assert not raw.is_expert and raw.conditions_flag == 995
        # Uncalibrated legacy spec keeps supports_adversarial=False.
        assert not supports_adversarial(raw)
        cal = calibrated(raw, cat.recipes[rid].is_cosmic)
        assert cal.force_normal
        assert cal.condition_probs[:4] == pytest.approx((0.86, 0.12, 0.02, 0.0))
        assert sum(cal.condition_probs[4:]) == 0.0
        assert supports_adversarial(cal)
        if rid == 37391:
            assert cal.condition_source == "serve:inferred-off"
        elif (raw.durability, raw.progress, raw.quality) != (80, 7200, 24100):
            assert cal.condition_source == "serve:rlvl751-non-expert"
