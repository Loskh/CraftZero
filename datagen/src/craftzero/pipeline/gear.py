"""Enumerate equipment before sampling. Never change a stat to satisfy a gate."""

from collections import defaultdict
from functools import cache, lru_cache
from pathlib import Path

import yaml

from craftzero.sim.player_profiles import apply_consumables
from craftzero.sim.recipe import CrafterStats
from craftzero.v4.panels import catalog, gear_profiles_7x

from .artifacts import load

RULES = yaml.safe_load(Path("configs/sampling.yaml").read_text())
INPUT = load("data/crafting_inputs.json")
RECIPES = {int(k): v for k, v in INPUT["recipes"].items()}


@cache
def pieces(job, level, cap, ticket=False):
    """One item per slot, with two distinct rings when the first is unique."""
    by_slot = defaultdict(list)
    for k, r in INPUT["gear"].items():
        if job not in r["jobs"] or r["level"] > level or r["ilvl"] > cap:
            continue
        if ticket and (r["ilvl"] != 750 or r["rarity"] != 3):
            continue
        by_slot[r["slot"]].append((r["ilvl"], sum(r["stats"]), k))
    result = {}
    for slot, items in by_slot.items():
        ranked = sorted(items, reverse=True)
        k = ranked[0][-1]
        result[slot] = k
        if slot == 12:
            if not INPUT["gear"][k]["unique"]:
                result[13] = k
            elif len(ranked) > 1:
                result[13] = ranked[1][-1]
    return result


def outfits(job, level):
    if level == 100:
        by_id = {p.id: p for p in gear_profiles_7x().base_profiles}
        for kind, ids in RULES["profiles"].items():
            for key in ids:
                p = by_id[key]
                yield kind, key, (p.cms, p.ctrl, p.cp)
        current = pieces(job, level, 750, True)
        if len(current) != 12:
            raise ValueError(f"Incomplete scrip gear for job {job}")
        previous = pieces(job, level, 720)
        variants = [("scrip", current)]
        for slots in [(1, 2), (3, 4, 5, 7, 8), (9, 10, 11, 12, 13), (1, 2, 3, 4, 5, 7, 8)]:
            variants.append(("mixed", {**current, **{s: previous[s] for s in slots}}))
    else:
        variants = [
            ("leveling", pieces(job, max(1, level - d), 999)) for d in [0, 1, 2, 3, 5, 8, 10]
        ]
    for kind, items in variants:
        if 1 not in items:
            continue
        stats = [0, 0, 180]
        for k in items.values():
            for i, value in enumerate(INPUT["gear"][k]["stats"]):
                stats[i] += value
        yield kind, "+".join(items.values()), tuple(stats)


@cache
def recipe_level(rid, level):
    return catalog().to_recipe_spec(rid, level).job_level


def eligible(rid, stats):
    entry = catalog().recipes[rid]
    return (
        1 <= stats.level <= 100
        and recipe_level(rid, stats.level) <= stats.level
        and stats.craftsmanship >= entry.req_craftsmanship
        and stats.control >= entry.req_control
        and (not RECIPES[rid]["specialist"] or stats.specialist)
        and (not stats.specialist or stats.level >= 55)
    )


@cache
def combinations(job, level):
    p = gear_profiles_7x()
    food = [("none", None, None)]
    if level == 100:
        food += [("meal", m, None) for m in p.meals]
        food += [("both", m, d) for m in p.meals for d in p.potions]
    result = {}
    for kind, key, base in outfits(job, level):
        for spec in [False, True] if level >= 55 else [False]:
            for mode, m, d in food:
                stats = CrafterStats(
                    *apply_consumables(
                        *base,
                        p.meals.get(m),
                        p.potions.get(d),
                        specialist=spec,
                        specialist_bonus=p.specialist_bonus,
                    ),
                    level,
                    spec,
                    manipulation=level >= 65,
                )
                result.setdefault((stats, kind, mode), (stats, kind, key, mode, m, d))
    return tuple(result.values())


@lru_cache(maxsize=256)
def options(rid, level, dataset="v2"):
    """All eligible options. V1 sampling explicitly retains its original gear pool."""
    if dataset not in ("v1", "v2"):
        raise ValueError(f"Unknown equipment dataset {dataset}")
    original = tuple(
        x for x in combinations(catalog().recipes[rid].job_id, level) if eligible(rid, x[0])
    )
    if dataset == "v1":
        return original
    from .era_gear import options as era_options

    return original + era_options(rid, level)


def pick(rng, choices, weights):
    if not choices:
        raise ValueError("No legal alternatives")
    return rng.choices(choices, weights=[weights[x] for x in choices], k=1)[0]


def sample(rng, choices):
    gear_weights = {**RULES["gear"], "leveling": 1, "era_bis": 5, "overmeld": 5, "unmelded": 10}
    for field, weights in [(1, gear_weights), (3, RULES["food"])]:
        value = pick(rng, sorted({x[field] for x in choices}), weights)
        choices = [x for x in choices if x[field] == value]
    spec = rng.random() < RULES["specialist"]
    return rng.choice([x for x in choices if x[0].specialist == spec] or choices)


def comparison_gear(ranked):
    """Avoid a median biased toward builds with many possible food and potion pairs."""
    if ranked[0][0].level < 100:
        return [ranked[0], ranked[len(ranked) // 2], ranked[-1]]
    low = next((i for i, x in enumerate(ranked[:-2]) if x[1] == "mixed" and x[3] == "none"), 0)

    def priority(x):
        stats, kind, _, food, _, _ = x
        return (
            kind not in {"scrip", "mixed", "safe_slots"},
            ("none", "meal", "both").index(food),
            stats.specialist,
            ("scrip", "safe_slots", "mixed", "budget", "high", "era_bis").index(kind),
        )

    return [ranked[low], min(ranked[low + 1 : -1], key=priority), ranked[-1]]
