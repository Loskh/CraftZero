"""Starting qualities from pre-exported recipe material table (`data/recipe_materials.json`)."""

import json
import sys
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _materials_path() -> Path:
    if hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS) / "data" / "recipe_materials.json"
    from craftzero.paths import find_repo_root

    packaged = find_repo_root(Path(__file__).resolve()) / "data" / "recipe_materials.json"
    return packaged if packaged.is_file() else Path("data/recipe_materials.json")


@lru_cache(maxsize=1)
def tables() -> tuple[dict[int, tuple[int, tuple[tuple[int, int], ...]]], str]:
    raw = json.loads(_materials_path().read_text(encoding="utf-8"))
    entries = {
        int(rid): (int(factor), tuple((int(lv), int(amt)) for lv, amt in slots))
        for rid, (factor, slots) in raw["entries"].items()
    }
    return entries, str(raw["digest"])


@lru_cache(maxsize=4096)
def qualities(rid: int, maximum: int) -> tuple[int, ...]:
    """Enumerate possible HQ material contributions using Raphael get_initial_quality."""
    factor, slots = tables()[0][rid]
    total = sum(level * n for level, n in slots)
    if not total or not factor:
        return (0,)
    possible = {0}
    for level, n in slots:
        possible = {prev + count * level for prev in possible for count in range(n + 1)}
    return tuple(sorted({maximum * factor * x // (total * 100) for x in possible}))


def nearest(rid: int, maximum: int, requested: int) -> int:
    return min(qualities(rid, maximum), key=lambda q: (abs(q - requested), q))
