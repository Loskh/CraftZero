"""Rebuild the frozen level-100 stress panel without loading a policy or running search."""

import json
from dataclasses import asdict
from pathlib import Path
from statistics import median, quantiles

from craftzero.pipeline.evaluation import benchmark_case, cases_for
from craftzero.pipeline.gear import INPUT, eligible
from craftzero.sim.recipe import CrafterStats
from craftzero.v4.panels import catalog, gear_7x
from craftzero.v4.sampling import context, split, targets

# Use the carpenter clone of each signature so exactly the same HQ items are equipped.
# Main hand, off hand, head, body, hands, legs, feet, ears, neck, wrists and two rings.
TOOLS_ARMOR_720 = (44411, 44422, 44432, 44433, 44434, 44435, 44436)
ACCESSORIES_690 = (43340, 43341, 43342, 43343, 43343)
ACCESSORIES_750 = (47194, 47195, 47196, 47197, 47197)
NON_OVERMELDED = (
    (
        "low",
        "i690",
        "p70_safe_slots",
        (43263, 43274, 43314, 43315, 43316, 43317, 43318) + ACCESSORIES_690,
    ),
    ("normal", "i720_690", "p71_safe_slots", TOOLS_ARMOR_720 + ACCESSORIES_690),
    ("unmelded", "i720_750_unmelded", "p71_p73_unmelded", TOOLS_ARMOR_720 + ACCESSORIES_750),
    ("accessories", "i720_750", "p71_p73_safe_slots", TOOLS_ARMOR_720 + ACCESSORIES_750),
    (
        "high",
        "i750",
        "p73_safe_slots",
        (47163, 47174, 47184, 47185, 47186, 47187, 47188) + ACCESSORIES_750,
    ),
)


def outfit_stats(ids, *, melded):
    """Compute benchmark builds directly from items, including the mixed accessory set."""
    items = [INPUT["gear"][str(k)] for k in ids]
    if (
        [i["slot"] for i in items] != [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 12]
        or any(i["ilvl"] < 690 or not i["hq"] or 0 not in i["jobs"] for i in items)
        or (ids[-1] == ids[-2] and items[-1]["unique"])
    ):
        raise ValueError(f"Invalid level-100 benchmark items: {ids}")
    cms, ctrl, cp = (sum(i["stats"][j] for i in items) for j in range(3))
    if not melded:
        return CrafterStats(cms, ctrl, 180 + cp, 100, False)
    # Same 17 guaranteed melds as the safe-slot profiles. Ring CP caps follow the rings.
    ring_cp = sum({690: 7, 750: 8}[i["ilvl"]] for i in items[-2:])
    return CrafterStats(cms + 4 * 33, ctrl + 8 * 23, 180 + cp + 3 * 11 + ring_cp, 100, False)


def workload(ctx):
    """Combined progress and remaining quality in units of 100% efficiency."""
    return (
        ctx["recipe"]["progress"] / ctx["base_progress"]
        + (ctx["target_quality"] - ctx["starting_quality"]) / ctx["base_quality"]
    )


def hard_outfits(max_cp):
    """Keep the original labels so the two frozen runs can be compared by seed."""
    for grade, outfit, profile, ids in NON_OVERMELDED:
        gear_type = "unmelded" if grade == "unmelded" else "safe_slots"
        stats = outfit_stats(ids, melded=gear_type == "safe_slots")
        if stats.cp > max_cp:
            raise ValueError(f"Invalid level-100 benchmark gear: {profile}")
        yield (
            "hard",
            stats,
            dict(
                grade=grade,
                outfit=outfit,
                items=ids,
                gear=profile,
                gear_type=gear_type,
                stats=asdict(stats),
                food="none",
                meal=None,
                potion=None,
            ),
        )

    # The high build from the regular test panel is an additional matched control.
    stats = gear_7x("p73_bis_tc", "ceviche_cunning", specialist=True)
    yield (
        "bis",
        stats,
        dict(
            grade="high",
            outfit="i750_bis_plus",
            gear="p73_bis_tc",
            gear_type="high",
            stats=asdict(stats),
            food="both",
            meal="ceviche_hq",
            potion="cunning_hq",
        ),
    )


def hard_panel():
    reference = [x["ctx"] for x in cases_for("val_7x", None)]
    min_work = median(map(workload, reference))
    max_durability = quantiles(x["recipe"]["durability"] for x in reference)[2]
    max_cp = quantiles(x["stats"]["cp"] for x in reference)[0]
    builds = list(hard_outfits(max_cp))

    cases = []
    c = catalog()
    for gid, group in split()["groups"].items():
        if group["side"] != "test":
            continue
        rid = next((i for i in group["usable"] if c.recipes[i].job_id == 0), None)
        if rid is None or c.recipes[rid].max_level_scaling:
            continue
        recipe = c.to_recipe_spec(rid, 100)
        if recipe.job_level != 100 or recipe.durability > max_durability:
            continue
        tiers = targets(rid, recipe.quality)
        goal = next((k for k in ("hq", "required", "tier3") if k in tiers), None)
        if goal is None or not all(eligible(rid, stats) for _, stats, _ in builds):
            continue
        rows = []
        for prefix, _, build in builds:
            row = dict(
                label=f"{prefix}-{gid}-{build['outfit']}",
                axis="unseen",
                group=gid,
                rid=rid,
                band=group["band"],
                expert=recipe.is_expert,
                cosmic=c.recipes[rid].is_cosmic,
                **build,
                initial=0,
                shift=0,
                miracle="off",
                goal=goal,
                tiers=tiers,
                target_quality=tiers[goal],
            )
            rows.append(benchmark_case(row, context(row)))
        # Select at the equipment floor once, then keep all matched comparisons.
        if workload(rows[0]["ctx"]) >= min_work:
            cases.extend(rows)
    return cases


if __name__ == "__main__":
    path = Path("data/benchmarks/test_hard_v1.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(hard_panel(), indent=2) + "\n", encoding="utf-8", newline="\n")
