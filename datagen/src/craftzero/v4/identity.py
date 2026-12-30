"""Resolve old anonymous requests without guessing a job from recipe stats."""

import logging
import sys
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from craftzero.raphael.catalog import RaphaelCatalog
from craftzero.sim.conditions import calibrated
from craftzero.sim.constants import LEVEL_TABLE
from craftzero.sim.recipe import CrafterStats, RecipeSpec, SimContext

FIELDS = (
    "job_level",
    "is_expert",
    "conditions_flag",
    "durability",
    "progress",
    "quality",
    "progress_modifier",
    "quality_modifier",
    "progress_divider",
    "quality_divider",
    "stellar_steady_hand_charges",
)


@lru_cache(maxsize=1)
def catalog():
    if hasattr(sys, "_MEIPASS"):
        return RaphaelCatalog.load(Path(sys._MEIPASS) / "data/raphael_catalog.json")
    from craftzero.paths import find_repo_root

    packaged = find_repo_root(Path(__file__).resolve()) / "data/raphael_catalog.json"
    path = packaged if packaged.exists() else Path("data/raphael_catalog.json")
    return RaphaelCatalog.load(path)


def signature(recipe):
    return tuple(getattr(recipe, k) for k in FIELDS)


@lru_cache(maxsize=4)
def index(level):
    groups = defaultdict(list)
    for rid in catalog().recipes:
        spec = catalog().to_recipe_spec(rid, level)
        groups[signature(spec)].append((rid, spec.rlvl))
    return groups


@dataclass(frozen=True)
class Match:
    recipe_id: int | None
    rlvl: int
    source: str
    candidates: tuple[int, ...]
    cosmic: bool


@lru_cache(maxsize=4096)
def resolve(key, level, rid, rlvl):
    c = catalog()
    if rid in c.recipes:
        spec = c.to_recipe_spec(rid, level)
        if key == signature(spec):
            if rlvl is not None and rlvl != spec.rlvl:
                logging.warning("rlvl mismatch for %s (%s vs %s)", rid, rlvl, spec.rlvl)
            return Match(rid, spec.rlvl, "id", (rid,), c.recipes[rid].is_cosmic)
        logging.warning("Catalog fields disagree for %s, retaining observed parameters", rid)
    matches = [(i, r) for i, r in index(level).get(key, ()) if rlvl is None or r == rlvl]
    ids = tuple(i for i, _ in matches)
    levels = {r for _, r in matches}
    if len(ids) > 1:
        logging.warning("Ambiguous recipe, %d candidates, rlvl=%s", len(ids), sorted(levels))
    known_cosmic = c.recipes[rid].is_cosmic if rid in c.recipes else False
    if rlvl is not None:
        return Match(
            rid or (ids[0] if len(ids) == 1 else None),
            rlvl,
            "reported",
            ids,
            all(c.recipes[i].is_cosmic for i in ids) if ids else known_cosmic,
        )
    if len(levels) == 1:
        return Match(
            ids[0] if len(ids) == 1 else None,
            levels.pop(),
            "unique" if len(ids) == 1 else "equivalent",
            ids,
            all(c.recipes[i].is_cosmic for i in ids),
        )
    # No job-level-as-rlvl substitution. Approximate only the modifier threshold.
    guess = LEVEL_TABLE.get(key[0], 0)
    logging.warning("Unresolved rlvl, explicit recipe level required for calibration (%s)", key)
    return Match(
        rid if rid in c.recipes else None,
        guess,
        "unresolved",
        ids,
        all(c.recipes[i].is_cosmic for i in ids) if ids else known_cosmic,
    )


def identify(req):
    r = req.recipe
    return resolve(signature(r), req.stats.level, r.recipe_id, r.rlvl)


def context(req):
    m = identify(req)
    recipe = RecipeSpec(
        name=f"craftimizer_{m.recipe_id}",
        rlvl=m.rlvl,
        recipe_id=m.recipe_id,
        **{k: getattr(req.recipe, k) for k in FIELDS},
    )
    stats = CrafterStats(
        **{
            k: getattr(req.stats, k)
            for k in (
                "craftsmanship",
                "control",
                "cp",
                "level",
                "specialist",
                "manipulation",
                "splendorous_buff",
            )
            if hasattr(req.stats, k)
        }
    )
    recipe = calibrated(recipe, m.cosmic, level=stats.level)
    return SimContext.create(
        recipe, stats, starting_quality=req.starting_quality, target_quality=req.target_quality
    )
