"""V2: stratify historical content by numerical signature before drawing any trajectories."""

from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from random import Random

import yaml

from craftzero.pipeline import era_gear as gear
from craftzero.pipeline.artifacts import digest, load
from craftzero.pipeline.gear import RULES, pick
from craftzero.sim.recipe import CrafterStats
from craftzero.v4 import sampling as v1
from craftzero.v4.panels import catalog

PLAN = yaml.safe_load(Path("configs/sampling_v2.yaml").read_text())
V1_MANIFEST = Path("data/benchmarks/v1_manifest.json")
SEED = PLAN["seed"]
SUPPLEMENT = {
    (lv, kind == "expert"): n
    for lv, items in PLAN["same_level"].items()
    for kind, n in items.items()
}
COUNT = PLAN["base"] + sum(SUPPLEMENT.values())


def stratum(rid):
    spec = catalog().to_recipe_spec(rid)
    return spec.job_level, spec.is_expert


def statkey(row):
    return v1.statkey(CrafterStats(**row["stats"]))


def reserved(rows):
    blocked = defaultdict(set)
    for group in rows.values():
        for x in group:
            if x["axis"] == "gear":
                blocked[x["group"]].add(statkey(x))
    return blocked


def v1_panels():
    split = v1.split()
    sets, blocked = v1.panels(split["groups"])
    frozen = load(V1_MANIFEST)
    for name, data in sets.items():
        if digest(data) != frozen["manifests"][name]:
            raise ValueError(f"V1 {name} changed before stratification")
    return split, sets, blocked


def repartition(split, blocked):
    """Only promote Train groups. Never demote a V1 holdout or move a gear control."""
    groups = split["groups"]
    by_id = {r: k for k, g in groups.items() for r in g["usable"]}
    strata = defaultdict(set)
    for rid in gear.RECIPES:
        strata[stratum(rid)].add(by_id[rid])
    if set(strata) != set(SUPPLEMENT):
        raise ValueError("Historical level or expert stratum is missing")
    moves = {}
    for (level, expert), names in sorted(strata.items()):
        available = sorted(
            (k for k in names if groups[k]["side"] == "train" and not blocked.get(k)),
            key=lambda k: digest([SEED, k]),
        )
        # Alternate sides, filling Test first. Reserve two expert recipes
        # per old expert era for the matched Hard outfit comparisons.
        quotas = PLAN["holdout"].copy()
        if expert and level in (80, 90):
            quotas["test"] = PLAN["historical_expert_test"]
        for n in range(1, max(quotas.values()) + 1):
            for side in ("test", "val"):
                have = sum(groups[k]["side"] == side for k in names)
                if have >= min(n, quotas[side]):
                    continue
                if not available:
                    raise ValueError(f"Cannot fill {side} for level {level}, expert={expert}")
                k = available.pop(0)
                groups[k]["side"] = moves[k] = side
        if not any(groups[k]["side"] == "train" for k in names):
            raise ValueError(f"No independent Train group for {level}, expert={expert}")
    split.update(dataset="v2", promoted=moves, counts=Counter(g["side"] for g in groups.values()))
    return split


def split():
    data, _, blocked = v1_panels()
    return repartition(data, blocked)


def era_row(gid, group, rid, option, *, axis, grade, goal, source=None, shift=0):
    stats, kind, key, food, meal, potion = option
    spec = catalog().to_recipe_spec(rid, stats.level)
    rec = gear.RECIPES.get(rid, {})
    tiers = v1.targets(rid, spec.quality)
    row = dict(
        group=gid,
        rid=rid,
        band=group["band"],
        axis=axis,
        grade=grade,
        era=stats.level,
        gear_type=kind,
        gear=key,
        food=food,
        meal=meal,
        potion=potion,
        stats=asdict(stats),
        initial=0,
        shift=shift,
        tiers=tiers,
        goal=goal,
        target_quality=spec.quality if goal == "benchmark_full" else tiers[goal],
        expert=spec.is_expert,
        cosmic=catalog().recipes[rid].is_cosmic,
        miracle="start" if "41269" in rec.get("duty", {}) else "off",
        equipment=gear.evidence(rid, stats.level, key),
    )
    if axis == "train":
        row["bucket"] = "era_expert" if spec.is_expert else "era_regular"
    if source is not None:
        row["reference_id"] = source["key"]
        row["reference_patch"] = source["patch"]
        row["reference_duty"] = source["duty"]
    return row


def exact_goal(rid):
    source = gear.RECIPES[rid]
    spec = catalog().to_recipe_spec(rid)
    for goal, q in v1.targets(rid, spec.quality).items():
        if source["target"] == q:
            return goal
    if (
        source["objective"] == "cosmic_collectable"
        and source["target"] == spec.quality
        and catalog().recipes[rid].is_cosmic
    ):
        return "benchmark_full"
    raise ValueError(f"Conflicting quality requirement for {rid}")


def reference_rows(gid, group, rid, axis):
    """Use all real tiers on evaluation. Keep a separate upstream full-quality challenge."""
    source = gear.RECIPES[rid]
    option = gear.reference(rid)
    key = exact_goal(rid)
    goals = [] if axis == "train" else list(v1.targets(rid, catalog().to_recipe_spec(rid).quality))
    if key not in goals:
        goals.append(key)
    for name in goals:
        yield era_row(
            gid,
            group,
            rid,
            option,
            axis=axis,
            grade="era_bis",
            goal=name,
            source=source if name == key else None,
        )


def verify_era(x):
    """Validate item replay or a declared profile, gates, task target and duty metadata."""
    rid, lv = x["rid"], x["era"]
    if lv not in gear.LEVELS or stratum(rid) != (lv, x["expert"]) or x["stats"]["level"] != lv:
        raise ValueError(f"Wrong level or expert flag for {rid}")
    option = (
        CrafterStats(**x["stats"]),
        x["gear_type"],
        x["gear"],
        x["food"],
        x["meal"],
        x["potion"],
    )
    if option not in gear.options(rid, lv) or x["equipment"] != gear.evidence(rid, lv, x["gear"]):
        raise ValueError(f"Unknown or invalid outfit for {rid}")
    rec = gear.RECIPES.get(rid, {})
    ref = "reference_id" in x
    if ref and (
        not rec
        or x["reference_id"] != rec["key"]
        or x["reference_patch"] != rec["patch"]
        or x["reference_duty"] != rec["duty"]
        or x["goal"] != exact_goal(rid)
        or option != gear.reference(rid)
        or x["shift"]
        or x["grade"] != "era_bis"
    ):
        raise ValueError(f"Changed reference configuration {rid}")
    if x["goal"] == "benchmark_full" and not ref:
        raise ValueError("Only a declared challenge may use a non-tier full quality goal")
    spec = catalog().to_recipe_spec(rid)
    tiers = v1.targets(rid, spec.quality)
    target = spec.quality if x["goal"] == "benchmark_full" else tiers.get(x["goal"])
    if (
        not target
        or x["target_quality"] != target
        or x["initial"] != 0
        or x["tiers"] != tiers
        or x["cosmic"] != catalog().recipes[rid].is_cosmic
        or x["miracle"] != ("start" if "41269" in rec.get("duty", {}) else "off")
    ):
        raise ValueError(f"Invalid target or starting state for {rid}")


def choices(rid, blocked=()):
    return [o for o in gear.options(rid, stratum(rid)[0]) if v1.statkey(o[0]) not in blocked]


def strength(option):
    s = option[0]
    return s.craftsmanship + s.control + 5 * s.cp


def comparison(rid):
    """Sample the same side of the gate at three resource levels without stat injection."""
    source = gear.RECIPES.get(rid)
    reference = gear.reference(rid) if source else None
    candidates = choices(rid)
    if not candidates:
        return
    specialist = all(x[0].specialist for x in candidates)
    candidates = [x for x in candidates if x[0].specialist == specialist]
    if reference is None:
        reported = [x for x in candidates if x[1] == "era_bis"]
        if reported:
            reference = max(reported, key=strength)
    candidates = [x for x in candidates if not reference or x[0] != reference[0]]
    # Keep the numerically weaker outfits even when the benchmark build predates them.
    candidates = sorted(candidates, key=lambda x: (strength(x), x[2], x[3]))
    picked = set()
    for grade, kinds, mode in [
        ("entry", {"unmelded", "scrip", "mixed"}, "none"),
        ("safe", {"safe_slots"}, "none"),
        ("budget", {"budget"}, "meal"),
        ("overmeld", {"overmeld"}, "both"),
    ]:
        pool = [x for x in candidates if x[1] in kinds and x[0] not in picked]
        if not pool:
            continue
        preferred = [x for x in pool if x[3] == mode] or pool
        option = preferred[0] if grade in ("entry", "safe") else preferred[-1]
        yield grade, option
        picked.add(option[0])
    if not picked and candidates:
        yield "entry", candidates[0]
    if reference and not source:
        yield "era_bis", reference


def controls(gid, group, rid):
    if rid in gear.RECIPES:
        yield from reference_rows(gid, group, rid, "era")
    for grade, option in comparison(rid):
        for goal in v1.targets(rid, catalog().to_recipe_spec(rid).quality):
            yield era_row(gid, group, rid, option, axis="era", grade=grade, goal=goal)


def representative_ids(group):
    selected = [i for i in group["usable"] if i in gear.RECIPES]
    if selected or group["side"] == "history":
        return selected
    return [
        i
        for i in group["usable"]
        if not catalog().recipes[i].max_level_scaling
        and stratum(i)[0] in gear.LEVELS
        and choices(i)
    ][:1]


def input_key(row):
    return (
        row["group"],
        statkey(row),
        row["target_quality"],
        row["initial"],
        row["shift"],
        row["miracle"],
    )


def append_panels(groups, sets, seen_v1):
    for side in ("val", "test"):
        rows = sets[side]
        used = {input_key(x) for x in rows}
        for k, group in groups.items():
            if group["side"] != side and not (side == "test" and group["side"] == "history"):
                continue
            for rid in representative_ids(group):
                for x in controls(k, group, rid):
                    marker = input_key(x)
                    if marker in used:
                        if "reference_id" in x:
                            raise ValueError(f"Duplicate benchmark input {rid}")
                        continue
                    used.add(marker)
                    rows.append(
                        dict(x, label=f"{side}-{len(rows):04}", v1_train_group=k in seen_v1)
                    )


def hard_panel(groups, seen_v1):
    """V1 remains a byte-identical prefix. Compare identical outfits within each old era."""
    rows = load("data/benchmarks/test_hard_v1.json")
    for level, profile in [(80, "era_bis_5_3"), (90, "era_bis_6_4")]:
        jobs = []
        for k, g in groups.items():
            if g["side"] != "test" or stratum(int(k)) != (level, True):
                continue
            rid = next((i for i in g["usable"] if catalog().recipes[i].job_id == 0), None)
            if rid is None:
                raise ValueError(f"No common job in {k}")
            jobs.append((k, g, rid))
        if len(jobs) < PLAN["historical_expert_test"]:
            raise ValueError(f"Insufficient Test Hard coverage at {level}")
        for key, mode, specialist in [
            (f"lv{level}_budget", "meal" if level == 80 else "none", False),
            (f"lv{level}_budget", "both", False),
            (f"lv{level}_overmeld", "none", False),
            (f"lv{level}_overmeld", "both", False),
            (profile, "both", False),
            (profile, "both", True),
        ]:
            name = f"{key}_{mode}" + ("_specialist" if specialist else "")
            meal = gear.consumables(gear.PROFILES[profile])
            if mode != "both":
                meal = (meal[0] if mode == "meal" else None, None)
            block = []
            for gid, g, rid in jobs:
                pool = [
                    o
                    for o in choices(rid)
                    if o[2] == key and o[4:] == meal and o[0].specialist == specialist
                ]
                if len(pool) != 1:
                    raise ValueError(f"Outfit {name} unavailable for {rid}")
                tiers = v1.targets(rid, catalog().to_recipe_spec(rid).quality)
                row = era_row(
                    gid, g, rid, pool[0], axis="unseen", grade=key, goal=max(tiers, key=tiers.get)
                )
                block.append(
                    dict(
                        row, label=f"hard-{gid}-{name}", outfit=name, v1_train_group=gid in seen_v1
                    )
                )
            if len(block) == len(jobs):
                rows.extend(block)
    return rows


def supplement(groups, blocked, offset, seed, quotas=SUPPLEMENT):
    """Cover all Train anchors once. Remaining starts sample legal same-level equipment."""
    pools = defaultdict(dict)
    anchors = defaultdict(list)
    for gid, group in groups.items():
        if group["side"] != "train" or group["band"] == "sync":
            continue
        valid = defaultdict(list)
        for rid in group["usable"]:
            bucket = stratum(rid)
            if bucket not in quotas:
                continue
            if rid in gear.RECIPES:
                (anchor,) = reference_rows(gid, group, rid, "train")
                if statkey(anchor) in blocked.get(gid, ()):
                    raise ValueError(f"Holdout conflicts with benchmark {rid}")
                anchors[bucket].append(anchor)
            # Filter only the selected clone below, including its own recipe gates.
            valid[bucket].append(rid)
        for bucket, ids in valid.items():
            pools[bucket][gid] = ids
    rng = Random(seed + 771)
    rows = []
    for bucket, n in quotas.items():
        names = list(pools[bucket])
        if not names or len(anchors[bucket]) > n:
            raise ValueError(f"Insufficient space or coverage for stratum {bucket}")
        rows.extend(anchors[bucket])
        for _ in range(n - len(anchors[bucket])):
            for _retry in range(200):
                gid = rng.choice(names)
                rid = rng.choice(pools[bucket][gid])
                available = choices(rid, blocked.get(gid, ()))
                if not available:
                    continue
                for field, weights in [(1, PLAN["gear"]), (3, PLAN["food"])]:
                    key = pick(rng, sorted({x[field] for x in available}), weights)
                    available = [x for x in available if x[field] == key]
                spec = rng.random() < PLAN["specialist"]
                option = rng.choice([x for x in available if x[0].specialist == spec] or available)
                goals = list(v1.targets(rid, catalog().to_recipe_spec(rid).quality))
                goal = (
                    rng.choices(goals, [RULES["tier_weights"][int(k[-1]) - 1] for k in goals])[0]
                    if len(goals) > 1
                    else goals[0]
                )
                shift = rng.randrange(1, 2**31) if rng.random() < RULES["perturb"] else 0
                rows.append(
                    era_row(
                        gid,
                        groups[gid],
                        rid,
                        option,
                        axis="train",
                        grade=option[1],
                        goal=goal,
                        shift=shift,
                    )
                )
                break
            else:
                raise ValueError(f"No eligible same-level outfit in {bucket}")
    rng.shuffle(rows)
    return [dict(row, label=f"train-{offset + j:06}") for j, row in enumerate(rows)]


def build():
    """Reconstruct immutable V1 panels, freeze V2 sides and panels, then build Train templates."""
    split, sets, blocked = v1_panels()
    original = list(v1.training(split["groups"], blocked, PLAN["base"], SEED))
    if digest(original) != load(V1_MANIFEST)["manifests"]["train"]:
        raise ValueError("Unexpected V1 Train templates")
    seen = {r["group"] for r in original}
    split = repartition(split, blocked)
    groups = split["groups"]
    append_panels(groups, sets, seen)
    sets["test_hard"] = hard_panel(groups, seen)
    # Keep the V1 cycle sizes but draw from the revised Train membership.
    train = list(v1.training(groups, blocked, PLAN["base"], SEED))
    sets["train"] = train + supplement(groups, blocked, len(train), SEED)
    return split, sets, seen
