"""Level-cap outfits for V2. Keep reference totals distinct from itemized builds."""

from dataclasses import dataclass
from functools import cache

from craftzero.pipeline.artifacts import load
from craftzero.pipeline.gear import INPUT, eligible
from craftzero.sim.player_profiles import StatBuffSpec, apply_consumables
from craftzero.sim.recipe import CrafterStats
from craftzero.v4.panels import catalog

TABLE = load("data/benchmarks/eras/inputs.json")
LEVELS = (50, 60, 70, 80, 90, 100)
SLOTS = (1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 12)
PROFILES = TABLE["profiles"]
RECIPES = {int(k): v for k, v in TABLE["recipes"].items()}


@dataclass(frozen=True)
class Outfit:
    key: str
    kind: str
    base: tuple[int, int, int]
    items: tuple[int, ...] = ()
    melds: tuple[tuple[int, ...], ...] = ()

    def evidence(self):
        if not self.items:
            return {"basis": "reported"}
        return {
            "basis": "items",
            "items": list(self.items),
            "melds": [list(row) for row in self.melds],
        }


def item_stats(job, level, items, melds):
    """Replay each materia in socket order, clipping only at the true item cap."""
    if len(items) != len(SLOTS) or len(melds) != len(SLOTS):
        raise ValueError("A historical outfit needs all twelve slots")
    totals = [0, 0, 180]
    seen = set()
    for slot, iid, gems in zip(SLOTS, items, melds, strict=True):
        gear = INPUT["gear"][str(iid)]
        info = TABLE["items"][str(iid)]
        if (
            gear["slot"] != slot
            or job not in gear["jobs"]
            or level != gear["level"]
            or (iid in seen and gear["unique"])
            or len(gems) > 5
        ):
            raise ValueError(f"Invalid equipment {iid} on job {job} level {level}")
        seen.add(iid)
        stats = gear["stats"].copy()
        for j, mid in enumerate(gems):
            gem = TABLE["materia"][str(mid)]
            extra = j - info["slots"]
            if (
                gem["ilvl"] > gear["ilvl"]
                or extra >= 0
                and (not info["slots"] or not info["advanced"] or not gem["extra"][extra])
            ):
                raise ValueError(f"Invalid materia {mid} at socket {j + 1} of {iid}")
            s = gem["stat"]
            gain = min(gem["value"], info["caps"][s] - stats[s])
            if gain <= 0:
                raise ValueError(f"No benefit from materia {mid} on {iid}")
            stats[s] += gain
        for j, n in enumerate(stats):
            totals[j] += n
    return tuple(totals)


@cache
def socket_plan(iid, style):
    """Fixed priorities per slot. No recipe gates, target CP or success rates as inputs."""
    item = INPUT["gear"][str(iid)]
    info = TABLE["items"][str(iid)]
    if not info["slots"] or style in ("scrip", "mixed", "unmelded"):
        return ()
    n = info["slots"]
    if info["advanced"]:
        n = {"safe_slots": n, "budget": min(5, n + 1), "overmeld": 5}[style]
    slot = item["slot"]
    # 0 craftsmanship, 1 control, 2 CP. Use cheaper grades on small caps.
    if slot in (1, 2, 4):
        priority = (0, 0, 1, 1, 2)
    elif slot in (3, 5):
        priority = (1, 1, 0, 1, 2)
    elif slot in (7, 8):
        priority = (1, 1, 2, 2, 0)
    elif slot == 12:
        priority = (2, 0, 1, 0, 1)
    else:
        priority = (2, 1, 2, 1, 0)
    stats = item["stats"].copy()
    selected = []
    for j in range(n):
        extra = j - info["slots"]
        choices = []
        for mid, gem in TABLE["materia"].items():
            if gem["ilvl"] > item["ilvl"] or extra >= 0 and not gem["extra"][extra]:
                continue
            s = gem["stat"]
            gain = min(gem["value"], info["caps"][s] - stats[s])
            if gain > 0:
                choices.append((s == priority[j], gain, -gem["grade"], int(mid), s))
        if not choices:
            break
        _, gain, _, mid, stat = max(choices)
        selected.append(mid)
        stats[stat] += gain
    return tuple(selected)


@cache
def outfits(job, level):
    if level not in LEVELS:
        return ()
    builds = []
    if level < 100:
        crafted = TABLE["outfits"][f"{level}-{job}-crafted"]
        choices = {k: crafted for k in ("unmelded", "safe_slots", "budget", "overmeld")}
        if level > 50:
            token = TABLE["outfits"][f"{level}-{job}-scrip"]
            choices.update(scrip=token, mixed=token[:7] + crafted[7:])
        for kind, items in choices.items():
            melds = tuple(socket_plan(k, kind) for k in items)
            base = item_stats(job, level, items, melds)
            builds.append(Outfit(f"lv{level}_{kind}", kind, base, tuple(items), melds))
    for key, profile in PROFILES.items():
        if profile["level"] == level:
            builds.append(Outfit(key, "era_bis", tuple(profile["bare"])))
    return tuple(builds)


def consumables(profile):
    return tuple(profile[k] for k in ("meal", "potion"))


def buffs(iid):
    return StatBuffSpec(**TABLE["buffs"][iid]["buff"]) if iid else None


@cache
def combinations(job, level):
    """An aggregate profile may only use its own recorded meal and potion."""
    result = []
    for build in outfits(job, level):
        profiles = (
            [PROFILES[build.key]]
            if not build.items
            else [p for p in PROFILES.values() if p["level"] == level]
        )
        food = [("none", None, None)]
        for profile in profiles:
            meal, potion = consumables(profile)
            food.append(("meal", meal, None))
            if potion:
                food.append(("both", meal, potion))
        for spec in (False, True) if level >= 55 else (False,):
            for mode, m, d in dict.fromkeys(food):
                stats = CrafterStats(
                    *apply_consumables(*build.base, buffs(m), buffs(d), specialist=spec),
                    level,
                    spec,
                    manipulation=level >= 65,
                )
                result.append((stats, build.kind, build.key, mode, m, d))
    return tuple(result)


def options(rid, level):
    job = catalog().recipes[rid].job_id
    return tuple(row for row in combinations(job, level) if eligible(rid, row[0]))


def evidence(rid, level, key):
    job = catalog().recipes[rid].job_id
    build = next((b for b in outfits(job, level) if b.key == key), None)
    if build is None:
        raise ValueError(f"Unknown outfit {key} at level {level}")
    return build.evidence()


def reference(rid):
    key = RECIPES[rid]["profile"]
    p = PROFILES[key]
    candidates = [
        r
        for r in options(rid, p["level"])
        if r[2] == key and not r[0].specialist and r[4:] == consumables(p)
    ]
    if len(candidates) != 1 or candidates[0][0] != CrafterStats(
        *p["final"], p["level"], False, manipulation=p["level"] >= 65
    ):
        raise ValueError(f"Cannot reproduce {rid} with {key}")
    return candidates[0]
