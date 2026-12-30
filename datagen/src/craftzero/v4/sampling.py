"""Freeze split identities first, then instantiate legal gear and exact quality goals."""

from collections import Counter, defaultdict
from dataclasses import asdict
from random import Random

import numpy as np

from craftzero.pipeline.artifacts import digest, load, save, sources, version
from craftzero.pipeline.gear import RECIPES, RULES, comparison_gear, eligible, options, sample
from craftzero.search.finish_solver import FinishSolver
from craftzero.sim.conditions import calibrated
from craftzero.sim.constants import Action
from craftzero.sim.player_profiles import perturb_condition_probs
from craftzero.sim.recipe import CrafterStats, SimContext
from craftzero.sim.rules import is_action_legal
from craftzero.sim.state import SimState
from craftzero.v4.materials import qualities
from craftzero.v4.panels import CONTROL, HISTORY, catalog, group

# Total held out per side. All clones of a template move together.
QUOTA = {
    "novice": 18,
    "leveling": 26,
    "endgame": 6,
    "regular": 2,
    "expert": 0,
    "cosmic": 4,
    "cosmic_expert": 4,
    "sync": 5,
}


def targets(rid, maximum):
    kind, *values = RECIPES[rid]["goal"]
    if kind == "hq":
        return {"hq": maximum} if maximum else {}
    if kind == "required":
        return {"required": values[0]} if 0 < values[0] <= maximum else {}
    if kind == "percent":
        values = [(n * maximum + 99) // 100 for n in values]
    return {f"tier{j}": n for j, n in enumerate(values, 1) if 0 < n <= maximum}


def category(rid):
    e = catalog().recipes[rid]
    if e.max_level_scaling:
        return "sync"
    level = catalog().to_recipe_spec(rid).job_level
    if level < 100:
        return "novice" if level < 50 else "leveling" if level < 90 else "endgame"
    if e.is_cosmic:
        return "cosmic_expert" if e.is_expert else "cosmic"
    return "expert" if e.is_expert else "regular"


def split():
    c = catalog()
    historical = set(HISTORY + CONTROL) | {x["rid"] for x in load("data/val7x_cases.json")}
    groups = defaultdict(list)
    missing = {}
    completion = []
    for i, e in sorted(c.recipes.items()):
        template = (
            e.max_level_scaling,
            e.progress_factor,
            e.quality_factor,
            e.durability_factor,
            e.is_expert,
            e.is_cosmic,
            e.stellar_steady_hand_charges,
        )
        groups[("sync", template) if e.max_level_scaling else ("normal", group(i))].append(i)
        kind = RECIPES[i]["goal"][0]
        if kind == "completion":
            completion.append(i)
        if kind in ("percent", "tiers"):
            known = targets(i, c.to_recipe_spec(i).quality)
            if len(known) != 3:
                missing[str(i)] = [j for j in range(1, 4) if f"tier{j}" not in known]
    strata = defaultdict(list)
    rows = {}
    for ids in groups.values():
        name = str(ids[0])
        band = category(ids[0])
        usable = [i for i in ids if targets(i, c.to_recipe_spec(i).quality)]
        row = rows[name] = dict(band=band, ids=ids, usable=usable, side="train")
        if historical.intersection(ids):
            row["side"] = "history"
        elif usable:
            strata[band].append(name)
    rng = Random(RULES["seed"])
    for band, n in QUOTA.items():
        names = strata[band]
        rng.shuffle(names)
        for j, name in enumerate(names[: 2 * n]):
            rows[name]["side"] = "val" if j % 2 == 0 else "test"
    return dict(
        version=version(),
        seed=RULES["seed"],
        groups=rows,
        missing_tiers=missing,
        completion_only=completion,
        counts=Counter(row["side"] for row in rows.values()),
    )


def context(case):
    stats = CrafterStats(**case["stats"])
    rid = case["rid"]
    c = catalog()
    r = calibrated(c.to_recipe_spec(rid, stats.level), c.recipes[rid].is_cosmic, level=stats.level)
    if case["shift"]:
        r = perturb_condition_probs(r, np.random.default_rng(case["shift"]))
    return SimContext.create(
        r, stats, starting_quality=case["initial"], target_quality=case["target_quality"]
    )


def safe_eye(ctx):
    s = SimState.initial(ctx)
    return (
        s.quality < ctx.target_quality
        and is_action_legal(s, ctx, Action.TRAINED_EYE)
        and FinishSolver(ctx).is_action_safe(s, Action.TRAINED_EYE)
    )


def statkey(stats):
    return (stats.level, stats.craftsmanship, stats.control, stats.cp, stats.specialist)


def scenario(
    rng, gid, row, axis, *, gear_count=1, excluded=(), eye=False, shift=False, miracle=False
):
    """A single base setting. Expand each gear/target pair with common initial quality and RNG."""
    c = catalog()
    ids = row["usable"].copy()
    rng.shuffle(ids)
    for rid in ids:
        entry = c.recipes[rid]
        level = c.to_recipe_spec(rid).job_level
        if eye:
            if level > 90 or entry.is_expert or entry.max_level_scaling:
                continue
            levels = [100]
        elif entry.max_level_scaling:
            levels = [rng.randint(10, 100), 100]
        elif level == 100:
            levels = [100]
        else:
            levels = [min(100, level + rng.randrange(4)), min(100, level + 4), min(100, level + 7)]
            if level >= 90 or entry.is_expert:
                if rng.random() < 0.25:
                    levels.insert(0, 100)
                else:
                    levels.append(100)
        for lv in dict.fromkeys(levels):
            r = c.to_recipe_spec(rid, lv)
            goals = targets(rid, r.quality)
            if not goals:
                continue
            candidates = {
                statkey(x[0]): x for x in options(rid, lv, "v1") if statkey(x[0]) not in excluded
            }
            if len(candidates) < gear_count:
                continue
            if gear_count > 1:
                ranked = sorted(
                    candidates.values(),
                    key=lambda x: (x[0].craftsmanship + x[0].control + 5 * x[0].cp, x[2]),
                )
                take = comparison_gear(ranked) if gear_count == 3 else rng.sample(ranked, 2)
            else:
                take = [sample(rng, list(candidates.values()))]
            if axis == "train" and len(goals) > 1:
                key = rng.choices(
                    list(goals), [RULES["tier_weights"][int(k[-1]) - 1] for k in goals]
                )[0]
                goals = {key: goals[key]}
            initial = 0
            if not r.is_expert and rng.random() >= RULES["initial_zero"]:
                legal = [q for q in qualities(rid, r.quality) if 0 < q < min(goals.values())]
                if legal:
                    initial = rng.choice(legal)
            shift_seed = rng.randrange(1, 2**31) if shift else 0
            result = []
            for j, (stats, kind, gear, food, meal, potion) in enumerate(take):
                for k, q in goals.items():
                    item = dict(
                        group=gid,
                        rid=rid,
                        band=row["band"],
                        axis=axis,
                        gear=gear,
                        gear_type=kind,
                        food=food,
                        meal=meal,
                        potion=potion,
                        grade=("low", "normal", "high")[j] if gear_count == 3 else "other",
                        stats=asdict(stats),
                        initial=initial,
                        goal=k,
                        target_quality=q,
                        shift=shift_seed,
                        tiers=targets(rid, r.quality),
                        expert=r.is_expert,
                        cosmic=entry.is_cosmic,
                        miracle="start" if miracle and entry.is_cosmic else "off",
                    )
                    if safe_eye(context(item)) != eye:
                        break
                    result.append(item)
            if len(result) == gear_count * len(goals):
                return result
    return []


def panels(groups):
    blocked = defaultdict(set)
    out = {}
    for side in ("val", "test"):
        rng = Random(RULES["seed"] + int(side == "test"))
        cases = []
        unseen = [k for k, v in groups.items() if v["side"] == side]

        def append(rows, side=side, cases=cases):
            for x in rows:
                x["label"] = f"{side}-{len(cases):04}"
                cases.append(x)

        for k in unseen:
            append(scenario(rng, k, groups[k], "unseen", gear_count=3))
        known = [k for k, v in groups.items() if v["side"] == "train" and v["usable"]]
        rng.shuffle(known)
        n = 0
        for k in known:
            if n == 24:
                break
            rows = scenario(rng, k, groups[k], "gear", gear_count=2, excluded=blocked[k])
            if rows:
                blocked[k].update(statkey(CrafterStats(**x["stats"])) for x in rows)
                append(rows)
                n += 1
        for axis, count in [("distribution", 36), ("mechanism", 24), ("eye", 8)]:
            pool = [
                k for k in unseen if axis != "mechanism" or groups[k]["band"].startswith("cosmic")
            ]
            rng.shuffle(pool)
            seen = set()
            for i in range(count * 20):
                if not pool or len(seen) >= count:
                    break
                k = pool[i % len(pool)]
                rows = scenario(
                    rng,
                    k,
                    groups[k],
                    axis,
                    shift=axis == "distribution",
                    miracle=axis == "mechanism",
                    eye=axis == "eye",
                )
                if rows and digest(rows) not in seen:
                    seen.add(digest(rows))
                    append(rows)
        out[side] = [x for x in cases if x["axis"] != "eye"]
        out[side + "_eye"] = [x for x in cases if x["axis"] == "eye"]
    return out, blocked


def training(groups, blocked, count, seed):
    rng = Random(seed)
    pools = defaultdict(list)
    for k, r in groups.items():
        if r["side"] != "train" or not r["usable"]:
            continue
        band = r["band"]
        pools[band if band in ("novice", "leveling", "endgame", "sync") else "cap"].append(k)
        if band in ("novice", "leveling"):
            pools["eye"].append(k)
    cycle = [k for k, n in RULES["cycle"].items() for _ in range(n)]
    if not cycle or count < 1:
        raise ValueError("Need a nonempty training cycle")
    # A full cycle must actually train on all groups used for the new-gear panel.
    pending = defaultdict(list)
    if count >= len(cycle):
        for bucket, keys in pools.items():
            if bucket != "eye":
                pending[bucket] = [k for k in keys if blocked.get(k)]
    for i in range(count):
        if i % len(cycle) == 0:
            rng.shuffle(cycle)
        bucket = cycle[i % len(cycle)]
        for _ in range(200):
            k = pending[bucket][-1] if pending[bucket] else rng.choice(pools[bucket])
            row = scenario(
                rng,
                k,
                groups[k],
                "train",
                excluded=blocked[k],
                eye=bucket == "eye",
                shift=rng.random() < RULES["perturb"],
                miracle=rng.random() < 0.25,
            )
            if row:
                if pending[bucket]:
                    pending[bucket].pop()
                yield dict(row[0], bucket=bucket, label=f"train-{i:06}")
                break
        else:
            raise ValueError(f"No legal gear for {bucket}")


def verify_case(x):
    if "era" in x:
        from craftzero.v4.coverage import verify_era

        return verify_era(x)
    c = context(x)
    if (
        not eligible(x["rid"], c.stats)
        or x["target_quality"] != targets(x["rid"], c.recipe.quality).get(x["goal"])
        or x["initial"] not in qualities(x["rid"], c.recipe.quality)
        or (c.stats, x["gear_type"], x["gear"], x["food"], x["meal"], x["potion"])
        not in options(x["rid"], c.stats.level, "v1")
    ):
        raise ValueError(f"Illegal scenario {x['label']}")


def generate_cases(folder, count, seed):
    data = split()
    groups = data["groups"]
    tests, blocked = panels(groups)
    train = list(training(groups, blocked, count, seed))
    sets = {"train": train, **tests}
    save(folder / "split.json", data, frozen=True)
    for name, rows in sets.items():
        for x in rows:
            verify_case(x)
        save(folder / (name + ".json"), rows, frozen=True)
    counts = {
        k: Counter(x["axis"] for x in v if x["goal"] == next(iter(x["tiers"])))
        for k, v in tests.items()
    }
    expected = {"unseen": 3 * sum(QUOTA.values()), "gear": 48, "distribution": 36, "mechanism": 24}
    missing = {
        side: dict(Counter({"eye": 8} if side.endswith("_eye") else expected) - actual)
        for side, actual in counts.items()
    }
    unavailable = Counter()
    for x in train:
        if x["stats"]["level"] == 100:
            candidates = options(x["rid"], 100, "v1")
            unavailable.update(set(RULES["gear"]) - {candidate[1] for candidate in candidates})
    used = {x["group"] for x in train}
    summary = dict(
        unseen_gear_groups=sorted(k for k, v in blocked.items() if v and k not in used),
        missing_bases=missing,
        missing_tiers=len(data["missing_tiers"]),
        completion_only=len(data["completion_only"]),
        unavailable_gear=unavailable,
        version=version(),
        sources=sources(),
        seed=seed,
        split=digest(data),
        manifests={k: digest(v) for k, v in sets.items()},
        sizes={k: len(v) for k, v in sets.items()},
        base=counts,
        training={
            k: Counter(str(x[k]) for x in train)
            for k in ("gear_type", "bucket", "food", "goal", "band", "meal")
        },
        specialist=sum(x["stats"]["specialist"] for x in train),
        shifted=sum(bool(x["shift"]) for x in train),
    )
    save(folder / "manifest.json", summary, frozen=True)
    return summary


def frozen_v1(meta):
    """Accept exactly the published V1 inputs, even after adding V2 generator code."""
    return _published(meta, "c9f334f07e3c9d279699afb39c9838efac0003b657f943f94e78e270a3081829")


def frozen_v2(meta):
    """Read the first V2 suite, created before ExIt tracked the recipe partition."""
    return _published(meta, "ff1e7613c33cdfe46f768f32cefe83dfe1a0d15d79fcba0a7cfe9c9a59e767e0")


# dbd2b73 changed the cache key in craftzero-core and separated the solver's
# inference table. The immutable recipe templates, game rules and split didn't
# change. Only allow the audited pair together, and only for the two exact
# manifests above. Training archives and checkpoints still require version().
# Removing the HTTP server only dropped its packages (axum, tokio, chrono) from
# inference/Cargo.lock. The solver sources and their dependency versions didn't change.
_FIXED_BOUNDS = (
    (
        "db50425b5cb27d9125592710514bf3d406deb102656b9ebf071a7c6d9324740c",
        "d8a63f8c26ac84b44eb45d4bf6c30530c7a5d5a83581c074c4dea22fb8f4971c",
    ),
    (
        "db50425b5cb27d9125592710514bf3d406deb102656b9ebf071a7c6d9324740c",
        "bafc990d43fe534ee4121407b9912d8529af76c0d753d425c428922c3e9f0db0",
    ),
)


def _published(meta, expected):
    if digest(meta) != expected:
        return False
    current = sources()
    old = meta["sources"]
    engine = current["simulator"], current["solver"]
    return (
        engine in ((old["simulator"], old["solver"]), *_FIXED_BOUNDS)
        and all(current[k] == old[k] for k in ("format", "rules", "encoding"))
        and all(current["tables"].get(k) == v for k, v in old["tables"].items())
    )


def read_cases(folder, *names):
    """Check manifests and signature membership before collecting or evaluating."""
    meta = load(folder / "manifest.json")
    partitions = load(folder / "split.json")
    v2 = partitions.get("dataset") == "v2"
    if v2 != (meta.get("dataset") == "v2"):
        raise ValueError("Wrong dataset version")
    if v2:
        from craftzero.v4.freeze import check_lock

        check_lock(meta, partitions)
    frozen = frozen_v2 if v2 else frozen_v1
    if (
        (meta["version"] != version() and not frozen(meta))
        or meta["split"] != digest(partitions)
        or partitions["version"] != meta["version"]
    ):
        raise ValueError("Stale or changed split")
    output = []
    for name in names:
        rows = load(folder / f"{name}.json")
        if not rows or digest(rows) != meta["manifests"][name]:
            raise ValueError(f"Stale or changed scenarios in {name}")
        for x in rows:
            group = partitions["groups"][x["group"]]
            side = (
                "train" if x["axis"] == "gear" else name.removesuffix("_eye").removesuffix("_hard")
            )
            if v2 and name == "test" and x["axis"] == "era" and group["side"] == "history":
                side = "history"
            if (
                group["side"] != side
                or x["rid"] not in group["usable"]
                or (name == "train") != (x["axis"] == "train")
                or ("era" in x and not v2)
            ):
                raise ValueError(f"Recipe outside its partition in {x['label']}")
        output.append(rows)
    return output
