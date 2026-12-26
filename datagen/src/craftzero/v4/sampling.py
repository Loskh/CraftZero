"""Deterministic 7.x scenario design (`design=5`) for paired self-play trajectories."""

from dataclasses import replace
from functools import lru_cache

import numpy as np

from craftzero.sim.conditions import reweight
from craftzero.sim.player_profiles import apply_consumables
from craftzero.sim.recipe import CrafterStats, SimContext
from craftzero.v4.materials import nearest
from craftzero.v4.panels import SEED, Case, catalog, gear, gear_profiles_7x, mechanism, panel, pool

TARGETS = (0.5, 0.6, 0.7, 0.75, 0.85, 0.95, 1.0)
TARGETS_7X = (0.75, 0.85, 0.90, 0.95, 1.0)
TARGETS_7X_PROBS = (0.10, 0.20, 0.25, 0.25, 0.20)
MECHANISMS = ("production", "cosmic", "cosmic_hard", "cosmic_plus", "expert")
FOUR = ["white"] * 5 + ["scarce"] * 4 + ["base"] * 9 + ["rich"] * 2

DESIGN5_PROFILES = (
    ("p73_bis_tc", 0.14),
    ("p73_bis_cosmic", 0.10),
    ("p73_mid_nga", 0.14),
    ("p73_mid_tc", 0.14),
    ("p73_budget_74", 0.14),
    ("p74_extreme_cms", 0.06),
    ("p73_safe_slots", 0.12),
    ("p72_mid", 0.06),
    ("p72_budget", 0.04),
    ("p73_scrip", 0.03),
    ("p71_safe_slots", 0.03),
)
DESIGN5_CONSUMABLES = (
    ("none", 0.20),
    ("allipebre_only", 0.22),
    ("rroneek_only", 0.12),
    ("allipebre_cunning", 0.22),
    ("ceviche_cunning", 0.14),
    ("rroneek_cunning", 0.10),
)


@lru_cache
def reserved():
    panels = panel("val") + panel("test") + panel("history")
    return {x.stats for x in panels if x.axis == "gear"}, {x.rid for x in panels}


@lru_cache
def _reserved_gear_7x():
    return reserved()[0] | {x.stats for x in panel("val_7x") if x.axis == "gear"}


@lru_cache
def _design5_pools():
    c = catalog()
    out = {}
    for (mech, valid), ids in partitions().items():
        lv100 = tuple(i for i in ids if c.to_recipe_spec(i).job_level == 100)
        older = tuple(i for i in ids if c.to_recipe_spec(i).job_level < 100)
        out[mech, valid] = (lv100, older)
    return out


def _sample_stats_7x(rid, rng):
    profs = gear_profiles_7x()
    pmap = {p.id: p for p in profs.base_profiles}
    cmap = {c.id: c for c in profs.consumable_combos}
    e = catalog().recipes[rid]

    p_ids, p_w = zip(*DESIGN5_PROFILES, strict=True)
    c_ids, c_w = zip(*DESIGN5_CONSUMABLES, strict=True)
    prof = pmap[p_ids[int(rng.choice(len(p_ids), p=p_w))]]
    combo = cmap[c_ids[int(rng.choice(len(c_ids), p=c_w))]]
    specialist = bool(rng.random() < 0.50)

    raw_cms = max(100, round(prof.cms * float(rng.uniform(0.97, 1.03))))
    raw_ctrl = max(100, round(prof.ctrl * float(rng.uniform(0.97, 1.03))))
    raw_cp = max(180, prof.cp + int(rng.integers(-12, 13)))
    meal = profs.meals.get(combo.meal) if combo.meal else None
    potion = profs.potions.get(combo.potion) if combo.potion else None
    cms, ctrl, cp = apply_consumables(
        raw_cms,
        raw_ctrl,
        raw_cp,
        meal,
        potion,
        specialist=specialist,
        specialist_bonus=profs.specialist_bonus,
    )
    stats = CrafterStats(
        max(e.req_craftsmanship, cms),
        max(e.req_control, ctrl),
        max(180, cp),
        100,
        specialist,
    )
    held_out = _reserved_gear_7x()
    while stats in held_out:
        stats = replace(stats, cp=stats.cp + 1)
    return stats


@lru_cache
def partitions():
    rng = np.random.default_rng(SEED + 72)
    out = {}
    for mech in MECHANISMS:
        ids = [i for i in pool("train") if mechanism(i) == mech and i not in reserved()[1]]
        rng.shuffle(ids)
        pivot = max(1, len(ids) // 10)
        out[mech, True] = ids[:pivot]
        out[mech, False] = ids[pivot:]
    return out


def scenario(index, seed=SEED):
    valid = (index // 5) % 10 == 9
    mech = MECHANISMS[index % 5]
    rng = np.random.default_rng(seed + 100000 + index)
    choices = partitions()[mech, valid]
    offset = index // 50 if valid else index // 5 - index // 50
    lv100, older = _design5_pools()[mech, valid]
    if lv100 and older:
        lv100_prob = 0.75 if mech == "production" else 0.40
        sub = lv100 if rng.random() < lv100_prob else older
        rid = sub[offset % len(sub)]
    else:
        rid = choices[offset % len(choices)]
    if catalog().to_recipe_spec(rid).job_level == 100:
        stats = _sample_stats_7x(rid, rng)
        target = float(rng.choice(TARGETS_7X, p=TARGETS_7X_PROBS))
        return Case(rid, stats, target, axis="dev" if valid else "train")
    e = catalog().recipes[rid]
    tier = int(rng.choice(3, p=(0.15, 0.35, 0.50)))
    specialist = bool(rng.random() < 0.35)
    base = gear(rid, tier, specialist)
    if base.level < 55:
        base = replace(base, specialist=False)
    stats = replace(
        base,
        craftsmanship=max(e.req_craftsmanship, round(base.craftsmanship * rng.uniform(0.94, 1.07))),
        control=max(e.req_control, round(base.control * rng.uniform(0.94, 1.07))),
        cp=round(base.cp * rng.uniform(0.95, 1.07)),
    )
    held_out = _reserved_gear_7x()
    while stats in held_out:
        stats = replace(stats, cp=stats.cp + 1)
    target = float(rng.choice(TARGETS))
    return Case(rid, stats, target, axis="dev" if valid else "train")


def variant(case, index, j, seed=SEED):
    rng = np.random.default_rng(seed + index * 65536 + j + 200000)
    c, _ = case.contexts()
    study = catalog().recipes[case.rid].is_cosmic and index // 5 % 4 == 1
    skill = study and j % 4 != 0
    timing = ("off", "early", "late", "auto")[j % 4] if skill else "off"
    if study:
        band = "base"
    elif c.recipe.force_normal and not skill:
        band = FOUR[int(rng.integers(20))]
    else:
        band = str(rng.choice(["base", "small", "large"], p=[0.75, 0.2, 0.05]))
    slot = j // 4 * 4 if study else j
    trial = seed + 1000000 + index * 100 + slot
    init = np.random.default_rng(trial)
    start = 0 if slot % 3 == 0 else int(init.uniform(0, 0.4) * c.recipe.quality)
    start = nearest(case.rid, c.recipe.quality, start)
    return replace(c, starting_quality=start), band, timing, trial


def environment(c, band, trial):
    p = np.array(c.recipe.condition_probs)
    if band in ("white", "scarce", "rich"):
        if not c.recipe.force_normal:
            raise ValueError("non-four-color pool")
        p[1:3] *= {"white": (0, 0), "scarce": (5 / 12, 0.5), "rich": (17 / 12, 1.5)}[band]
        p[0] = 1 - p[1:].sum()
    elif band in ("small", "large"):
        delta = 0.1 if band == "small" else 0.25
        p *= np.random.default_rng(trial + 42).uniform(1 - delta, 1 + delta, len(p))
    elif band != "base":
        raise ValueError(band)
    return SimContext.create(
        reweight(c.recipe, tuple(float(x) for x in p)),
        c.stats,
        starting_quality=c.starting_quality,
        target_quality=c.target_quality,
    )


def generation_indices(generation, count=48):
    if generation < 1 or count < 1:
        raise ValueError("Generation numbers and counts start at one")
    start = (generation - 1) * count
    return tuple(1000 + i + 5 * (i // 45) for i in range(start, start + count))


def adaptive_generation_indices(generation, count=48, mech_weights=None):
    if not mech_weights:
        return generation_indices(generation, count=count)
    if generation < 1 or count < 1:
        raise ValueError("Generation numbers and counts start at one")
    weights = np.array([max(0.0, float(mech_weights.get(m, 1.0))) for m in MECHANISMS], float)
    if weights.sum() <= 0:
        raise ValueError("Mechanism weights must have positive sum")
    probs = 0.5 * (weights / weights.sum()) + 0.5 * (1.0 / len(MECHANISMS))
    raw = probs * count
    quotas = np.floor(raw).astype(int)
    rem = int(count - quotas.sum())
    if rem > 0:
        for idx in np.argsort(-(raw - quotas))[:rem]:
            quotas[idx] += 1
    base_rank = (generation - 1) * count
    chosen = []
    for m_idx, q in enumerate(quotas):
        for k in range(int(q)):
            rank = base_rank + k
            slot = rank + rank // 9
            chosen.append(100000 + slot * 5 + m_idx)
    return tuple(chosen)
