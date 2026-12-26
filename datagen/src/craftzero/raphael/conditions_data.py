from __future__ import annotations

import json
import time
import urllib.request
from typing import TYPE_CHECKING

from craftzero.sim.constants import Condition

if TYPE_CHECKING:
    from craftzero.sim.recipe import RecipeSpec

XIVAPI_RLVL_MAX_ID = 799
DEFAULT_CONDITIONS_FLAG = 15  # NORMAL | GOOD | EXCELLENT | POOR

# Verified against https://v2.xivapi.com/api/sheet/RecipeLevelTable (rows 1..799).
RLVL_NON_DEFAULT_CONDITIONS_FLAG: dict[int, int] = {
    481: 115,
    511: 115,
    512: 115,
    513: 483,
    514: 115,
    515: 483,
    516: 499,
    611: 435,
    621: 499,
    641: 995,
    642: 627,
    643: 995,
    644: 1011,
    702: 115,
    703: 115,
    704: 19,
    705: 67,
    706: 35,
    722: 627,
    723: 627,
    724: 515,
    725: 259,
    726: 131,
    727: 1363,
    728: 499,
    729: 1491,
    742: 995,
    743: 995,
    744: 995,
    745: 1011,
    746: 243,
    747: 435,
    748: 1011,
    751: 995,
    752: 499,
    753: 243,
    754: 435,
    755: 1011,
    756: 1491,
    757: 1459,
    758: 1011,
    759: 1523,
    769: 1523,
    772: 1491,
    773: 1523,
    774: 995,
    775: 515,
    776: 1523,
}


def rlvl_conditions_flag(rlvl: int) -> int:
    """Return authoritative FFXIV RecipeLevelTable ConditionsFlag for an rlvl index."""
    if rlvl < 0:
        raise ValueError(f"rlvl must be non-negative, got {rlvl}")
    if rlvl == 0:
        return 0
    return RLVL_NON_DEFAULT_CONDITIONS_FLAG.get(rlvl, DEFAULT_CONDITIONS_FLAG)


def conditions_from_flag(conditions_flag: int) -> tuple[Condition, ...]:
    """Decode a ConditionsFlag bitmask into ordered Condition enum members."""
    return tuple(c for c in Condition if conditions_flag & (1 << int(c)))


def has_poor_condition(conditions_flag: int) -> bool:
    """Return True if the condition bitmask includes Condition.POOR."""
    return bool(conditions_flag & (1 << int(Condition.POOR)))


def supports_adversarial(recipe: RecipeSpec) -> bool:
    """Return True only when raphael --adversarial is valid (non-expert and Poor can occur)."""
    return (not recipe.is_expert) and (
        recipe.force_normal or has_poor_condition(recipe.conditions_flag)
    )


def fetch_rlvl_conditions_from_xivapi(
    timeout_s: float = 20.0,
    max_retries: int = 4,
) -> dict[int, int]:
    """Fetch authoritative row_id -> ConditionsFlag from XIVAPI v2 RecipeLevelTable."""
    flags: dict[int, int] = {}
    after = 0
    while True:
        url = (
            f"https://v2.xivapi.com/api/sheet/RecipeLevelTable"
            f"?limit=500&after={after}&fields=ConditionsFlag"
        )
        data: dict | None = None
        for attempt in range(max_retries):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "CraftZero/1.0"})
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except Exception:
                if attempt + 1 >= max_retries:
                    raise
                time.sleep(0.5 * (attempt + 1))
        assert data is not None
        batch = data.get("rows", [])
        if not batch:
            break
        for row in batch:
            flags[int(row["row_id"])] = int(row["fields"]["ConditionsFlag"])
        after = int(batch[-1]["row_id"])
    return flags
