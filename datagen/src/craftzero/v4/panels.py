"""Freeze disjoint validation/acceptance objects before any model selection."""

import json
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from craftzero.raphael.splits import recipe_signature
from craftzero.sim.conditions import calibrated, reweight
from craftzero.sim.player_profiles import PlayerGearProfiles, apply_consumables
from craftzero.sim.recipe import CrafterStats, SimContext
from craftzero.v4.identity import catalog
from craftzero.v4.materials import nearest, tables

ROOT = Path("runs/v4")
HISTORY = (37391, 37389, 37394, 37384, 37385, 37386)
CONTROL = (37323, 37326)
SEED = 20261225


@lru_cache(maxsize=1)
def gear_profiles_7x() -> PlayerGearProfiles:
    """Load real 7.x player gear profiles & consumables from configs/player_gear_profiles.yaml."""
    from craftzero.paths import find_repo_root

    pkg_cfg = find_repo_root(Path(__file__).resolve()) / "configs" / "player_gear_profiles.yaml"
    path = pkg_cfg if pkg_cfg.is_file() else Path("configs/player_gear_profiles.yaml")
    return PlayerGearProfiles.load(path)


def gear_7x(
    profile_id: str,
    consumable_id: str = "none",
    specialist: bool = False,
    *,
    req_craftsmanship: int = 0,
    req_control: int = 0,
) -> CrafterStats:
    """Build exact Lv100 CrafterStats from a named 7.x gear profile + consumable combo."""
    profs = gear_profiles_7x()
    prof = next((p for p in profs.base_profiles if p.id == profile_id), None)
    if prof is None:
        raise KeyError(f"Unknown 7.x gear profile: {profile_id}")
    combo = next((c for c in profs.consumable_combos if c.id == consumable_id), None)
    if combo is None:
        raise KeyError(f"Unknown 7.x consumable combo: {consumable_id}")
    meal = profs.meals.get(combo.meal) if combo.meal else None
    potion = profs.potions.get(combo.potion) if combo.potion else None
    cms, ctrl, cp = apply_consumables(
        prof.cms,
        prof.ctrl,
        prof.cp,
        meal,
        potion,
        specialist=bool(specialist),
        specialist_bonus=profs.specialist_bonus,
    )
    if cms < req_craftsmanship or ctrl < req_control:
        raise ValueError("Gear does not meet recipe requirements")
    return CrafterStats(
        cms,
        ctrl,
        cp,
        100,
        bool(specialist),
    )


def group(i):
    return recipe_signature(catalog(), i)


def mechanism(i):
    e = catalog().recipes[i]
    if not e.is_cosmic:
        return "expert" if e.is_expert else "production"
    if e.recipe_level >= 742:
        return "cosmic_plus"
    return "cosmic_hard" if e.is_expert else "cosmic"


@lru_cache(maxsize=3)
def pool(side):
    c = catalog()
    reserved = {group(i) for i in HISTORY + CONTROL}
    keys = {}
    for i in c.get_split().ids_for(side):
        r = c.to_recipe_spec(i)
        if (
            r.job_level < 50
            or not r.quality
            or c.recipes[i].max_level_scaling
            or group(i) in reserved
        ):
            continue
        keys.setdefault(group(i), i)
    return tuple(keys.values())


def gear(i, tier, specialist):
    from craftzero.pipeline.gear import options

    candidates = [x[0] for x in options(i, 100, "v1")]
    matching = [x for x in candidates if x.specialist == specialist]
    ranked = sorted(matching or candidates, key=lambda x: x.craftsmanship + x.control + 5 * x.cp)
    if not ranked:
        raise ValueError(f"No eligible equipment for recipe {i}")
    return ranked[(0, len(ranked) // 2, -1)[tier]]


@dataclass(frozen=True)
class Case:
    rid: int
    stats: CrafterStats
    ratio: float
    initial: float = 0.0
    axis: str = "recipe"
    actual: str = "base"
    known: bool = True
    miracle: str = "off"
    search: str = "base"

    @property
    def label(self):
        return (
            f"{self.axis}-{self.rid}-{self.actual}-{int(self.known)}-{self.miracle}-{self.search}"
        )

    def contexts(self):
        c = catalog()
        r = c.to_recipe_spec(self.rid, self.stats.level)

        def make(variant):
            p = calibrated(
                r,
                c.recipes[self.rid].is_cosmic,
                "fallback" if variant == "fallback" else "base",
                self.stats.level,
            )
            if variant in ("val", "test", "low", "drought", "white"):
                if variant == "white" and (not p.force_normal or self.miracle != "off"):
                    raise ValueError("white test is not applicable")
                w = list(p.condition_probs)
                for j in range(1, len(w)):
                    w[j] *= {
                        "low": 0.4,
                        "drought": 0.5,
                        "white": 0.0,
                        "val": 0.637,
                        "test": 0.481,
                    }[variant]
                w[0] = 1 - sum(w[1:])
                p = reweight(p, w)
            return SimContext.create(
                p,
                self.stats,
                starting_quality=round(r.quality * self.initial),
                target_quality=round(r.quality * self.ratio),
            )

        return make(self.actual if self.known and self.search == "base" else self.search), make(
            self.actual
        )


def panel(side):
    if side == "history":
        return [
            Case(i, CrafterStats(5140, 4585, 565, 100, False), 0.7, axis="history")
            for i in HISTORY + CONTROL
        ]
    if side == "val_7x":
        # Preserve the original benchmark inputs, including its historical targets.
        return [
            Case(
                x["rid"],
                CrafterStats(**x["ctx"]["stats"]),
                x["ratio"],
                axis=x["axis"],
                actual="val" if x["axis"] == "distribution" else "base",
            )
            for x in json.loads(Path("data/val7x_cases.json").read_text())
        ]
    if side not in ("val", "test"):
        raise ValueError(side)
    cases = []
    rng = np.random.default_rng(SEED + int(side == "test"))
    for mech in ("production", "cosmic", "cosmic_hard", "cosmic_plus", "expert"):

        def choose(split, mech=mech):
            ids = [
                i
                for i in pool(split)
                if mechanism(i) == mech and catalog().to_recipe_spec(i).job_level >= 90
            ]
            rng.shuffle(ids)
            return ids

        for j, i in enumerate(choose(side)[:2]):
            t = (len(cases) + j * 2) % 3
            cases.append(Case(i, gear(i, t, j == 1), (0.6, 0.75, 0.85)[t], 0.1 * j))
        other = choose("train")
        for k, i in enumerate(other[:2]):
            t = (len(cases) + k) % 3
            if k == 0:
                cases.append(
                    Case(
                        i,
                        gear(i, t, t == 1),
                        (0.5, 0.7, 0.95)[t],
                        0.05,
                        "gear",
                    )
                )
            else:
                cases.append(
                    Case(i, gear(i, t, t != 1), (0.6, 0.7, 1.0)[t], 0.0, "distribution", side)
                )
    if side == "test":
        # The two independent draws from the train pool can collide. Preserve the
        # validation set and replace collisions only from unused test groups.
        validation = {group(x.rid) for x in panel("val")}
        taken = {group(x.rid) for x in cases} | validation
        for j, x in enumerate(cases):
            if group(x.rid) not in validation:
                continue
            candidates = [
                i
                for i in pool("test")
                if group(i) not in taken and mechanism(i) == mechanism(x.rid)
            ]
            if not candidates or x.axis != "distribution":
                raise ValueError(f"No disjoint holdout for {x.label}")
            i = max(candidates, key=lambda i: catalog().to_recipe_spec(i).job_level)
            cases[j] = replace(x, rid=i, stats=gear(i, 1, x.stats.specialist))
            taken.add(group(i))
    for j, x in enumerate(cases):
        maximum = catalog().to_recipe_spec(x.rid, x.stats.level).quality
        q = nearest(x.rid, maximum, round(maximum * x.initial))
        cases[j] = replace(x, initial=q / maximum)
    return cases


def stress(side):
    result = []
    for x in panel(side):
        if x.axis != "recipe":
            continue
        c, _ = x.contexts()
        if c.recipe.force_normal:
            result.extend(replace(x, actual="white", known=k) for k in (False, True))
        result.append(replace(x, actual="low", known=False))
    return result


def freeze(path):
    path.mkdir(parents=True, exist_ok=False)
    payload = {
        s: [asdict(x) | {"group": group(x.rid), "mechanism": mechanism(x.rid)} for x in panel(s)]
        for s in ("val", "test", "history")
    }
    payload.update(materials=tables()[1], train=pool("train"), seed=SEED, split_seed=2026)
    (path / "panels.json").write_text(json.dumps(payload, indent=2))
    for s in ("val", "test", "history"):
        print(s, [(x.axis, x.rid, mechanism(x.rid), x.stats.cp, x.ratio) for x in panel(s)])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("name", nargs="?", default="frozen02")
    freeze(ROOT / parser.parse_args().name)
