"""Versioned condition priors. Sources, confidence and caveats in docs/step5-v4/02-conditions.md."""

from dataclasses import dataclass, replace
from math import isfinite

from craftzero.sim.constants import NUM_CONDITIONS
from craftzero.sim.recipe import RecipeSpec, default_condition_probs

VERSION = "7.x-20261226.1"


@dataclass(frozen=True, slots=True)
class Profile:
    source: str
    samples: int | None
    probs: tuple[float, ...]
    four: bool = False
    note: str = ""


def vector(
    good,
    excellent=0.0,
    centered=0.0,
    sturdy=0.0,
    pliant=0.0,
    malleable=0.0,
    primed=0.0,
    omen=0.0,
    robust=0.0,
):
    other = (good, excellent, 0.0, centered, sturdy, pliant, malleable, primed, omen, robust)
    return (max(0.0, 1 - sum(other)), *other)


# Match mechanics across professions, never an objective or a search budget.
COSMIC = Profile("serve:normal", 896, vector(0.12, 0.02), True, "two unexplained GOOD transitions")
CABBAGE_DPQ = (80, 7200, 24100)
JELLY = (55, 9700, 11600, 515)

# Full FFXIV Expert Recipe Conditions community table (gid=1704064263, rows 4..75).
# Keyed by (durability, progress, quality, conditions_flag); applied only when is_expert=True.
COMMUNITY_GROUPS: dict[tuple[int, int, int, int], Profile] = {
    # Auxesia (Level 100)
    (50, 7700, 26000, 1491): Profile(
        "community:4",
        None,
        vector(0.12, centered=0.15, pliant=0.10, malleable=0.12, primed=0.14, robust=0.05),
        note="Auxesia EX+ Weather",
    ),
    (70, 2300, 24700, 1363): Profile(
        "community:5,18",
        None,
        vector(0.12, centered=0.13, pliant=0.10, primed=0.12, robust=0.08),
        note="Auxesia EX A (Miracle); Oizys EX A (Miracle)",
    ),
    (70, 9700, 17300, 499): Profile(
        "community:6,19",
        None,
        vector(0.12, centered=0.13, sturdy=0.10, pliant=0.10, malleable=0.10, primed=0.15),
        note="Auxesia EX A (Steady Hand); Oizys EX A (Steady Hand)",
    ),
    (60, 7800, 25100, 1523): Profile(
        "community:7",
        None,
        vector(
            0.12,
            centered=0.08,
            sturdy=0.03,
            pliant=0.07,
            malleable=0.05,
            primed=0.05,
            robust=0.09,
        ),
        note="Auxesia Mastery I (Miracle)",
    ),
    (45, 6900, 22100, 995): Profile(
        "community:8",
        None,
        vector(0.12, sturdy=0.15, pliant=0.10, malleable=0.15, primed=0.10, omen=0.10),
        note="Auxesia Mastery II (Steady Hand)",
    ),
    (80, 7400, 26300, 515): Profile(
        "community:9",
        None,
        vector(0.25, omen=0.25),
        note="Auxesia Mastery III (Miracle)",
    ),
    # Oizys (Level 100)
    (35, 7500, 21000, 1459): Profile(
        "community:11",
        None,
        vector(0.12, centered=0.15, sturdy=0.10, malleable=0.12, primed=0.14, robust=0.05),
        note="Oizys EX+ I Pre",
    ),
    (50, 9800, 27900, 1459): Profile(
        "community:12",
        None,
        vector(0.12, centered=0.15, sturdy=0.10, malleable=0.12, primed=0.14, robust=0.05),
        note="Oizys EX+ I Main",
    ),
    (35, 8000, 22000, 1011): Profile(
        "community:13",
        None,
        vector(
            0.12,
            centered=0.12,
            sturdy=0.12,
            pliant=0.10,
            malleable=0.10,
            primed=0.12,
            omen=0.10,
        ),
        note="Oizys EX+ II Pre",
    ),
    (60, 11000, 29100, 1011): Profile(
        "community:14",
        None,
        vector(
            0.12,
            centered=0.12,
            sturdy=0.12,
            pliant=0.10,
            malleable=0.10,
            primed=0.12,
            omen=0.10,
        ),
        note="Oizys EX+ II Main",
    ),
    (50, 9000, 23000, 1523): Profile(
        "community:15",
        None,
        vector(
            0.12,
            centered=0.15,
            sturdy=0.08,
            pliant=0.15,
            malleable=0.10,
            primed=0.10,
            robust=0.10,
        ),
        note="Oizys EX+ III Pre",
    ),
    (70, 12500, 33500, 1523): Profile(
        "community:16",
        None,
        vector(
            0.12,
            centered=0.15,
            sturdy=0.08,
            pliant=0.15,
            malleable=0.10,
            primed=0.10,
            robust=0.10,
        ),
        note="Oizys EX+ III Main",
    ),
    (70, 8200, 28300, 1491): Profile(
        "community:17",
        None,
        vector(0.12, centered=0.15, pliant=0.10, malleable=0.12, primed=0.14, robust=0.05),
        note="Oizys EX+ Timed (Main)",
    ),
    (60, 8500, 19500, 1491): Profile(
        "community:20",
        None,
        vector(0.17, centered=0.12, pliant=0.11, malleable=0.15, primed=0.10, robust=0.10),
        note="Oizys EX A (no action)",
    ),
    # Phaenna (Level 100)
    (30, 7000, 19500, 243): Profile(
        "community:22",
        None,
        vector(0.12, centered=0.19, sturdy=0.12, pliant=0.15, malleable=0.12),
        note="Phaenna EX+ I Pre",
    ),
    (55, 10200, 27900, 243): Profile(
        "community:23",
        None,
        vector(0.12, centered=0.19, sturdy=0.12, pliant=0.15, malleable=0.12),
        note="Phaenna EX+ I Main",
    ),
    (35, 6500, 19200, 435): Profile(
        "community:24",
        None,
        vector(0.12, centered=0.12, sturdy=0.12, malleable=0.12, primed=0.12),
        note="Phaenna EX+ II Pre",
    ),
    (60, 9500, 27600, 435): Profile(
        "community:25",
        None,
        vector(0.12, centered=0.12, sturdy=0.12, malleable=0.12, primed=0.12),
        note="Phaenna EX+ II Main",
    ),
    (40, 8900, 23000, 1011): Profile(
        "community:26",
        None,
        vector(
            0.12,
            centered=0.12,
            sturdy=0.12,
            pliant=0.10,
            malleable=0.10,
            primed=0.12,
            omen=0.10,
        ),
        note="Phaenna EX+ III Pre",
    ),
    (65, 12000, 32300, 1011): Profile(
        "community:27",
        None,
        vector(
            0.12,
            centered=0.12,
            sturdy=0.12,
            pliant=0.10,
            malleable=0.10,
            primed=0.12,
            omen=0.10,
        ),
        note="Phaenna EX+ III Main",
    ),
    (60, 1700, 29700, 995): Profile(
        "community:28",
        None,
        vector(0.04, sturdy=0.15, pliant=0.10, malleable=0.12, primed=0.15, omen=0.12),
        note="Phaenna EX+ Timed (Pre); 10/265 natural GOOD in logs",
    ),
    (60, 600, 21100, 627): Profile(
        "community:29",
        None,
        vector(0.04, centered=0.15, sturdy=0.15, pliant=0.12, omen=0.12),
        note="Phaenna EX A III",
    ),
    (65, 4200, 14600, 627): Profile(
        "community:30",
        None,
        vector(0.04, centered=0.15, sturdy=0.15, pliant=0.12, omen=0.12),
        note="Phaenna EX Timed II",
    ),
    JELLY: Profile(
        "community:31",
        None,
        vector(0.02, omen=0.30),
        note="Phaenna EX A (55 dura, 1/3); conflict: 5/51 GOOD_OMEN, 0/51 natural GOOD in logs",
    ),
    (55, 9700, 11600, 259): Profile(
        "community:32",
        None,
        vector(0.12, primed=0.40),
        note="Phaenna EX A (55 dura, 2/3); no logs",
    ),
    (55, 9700, 11600, 131): Profile(
        "community:33",
        None,
        vector(0.12, malleable=0.40),
        note="Phaenna EX A (55 dura, 3/3); 52/109 MALLEABLE, 12/109 GOOD in logs",
    ),
    (70, 4000, 11200, 19): Profile(
        "community:34",
        None,
        vector(0.12, centered=0.40),
        note="Phaenna A (70 dura, 1/3)",
    ),
    (70, 4000, 11200, 67): Profile(
        "community:35",
        None,
        vector(0.12, pliant=0.40),
        note="Phaenna A (70 dura, 2/3)",
    ),
    (70, 4000, 11200, 35): Profile(
        "community:36",
        None,
        vector(0.12, sturdy=0.40),
        note="Phaenna A (70 dura, 3/3)",
    ),
    (80, 5200, 13700, 115): Profile(
        "community:37",
        None,
        vector(0.12, centered=0.15, sturdy=0.15, pliant=0.12),
        note="Phaenna A (80 dura)",
    ),
    (60, 500, 15100, 115): Profile(
        "community:38",
        None,
        vector(0.12, centered=0.15, sturdy=0.15, pliant=0.12),
        note="Phaenna A (Miracle)",
    ),
    # Sinus Ardorum / Moon (Level 100)
    (30, 7300, 18900, 243): Profile(
        "community:40",
        None,
        vector(0.12, centered=0.19, sturdy=0.12, pliant=0.15, malleable=0.12),
        note="Moon EX+ I Pre",
    ),
    (55, 10000, 27400, 243): Profile(
        "community:41",
        None,
        vector(0.12, centered=0.19, sturdy=0.12, pliant=0.15, malleable=0.12),
        note="Moon EX+ I Main",
    ),
    (35, 6500, 18000, 435): Profile(
        "community:42",
        None,
        vector(0.12, centered=0.12, sturdy=0.12, malleable=0.12, primed=0.12),
        note="Moon EX+ II Pre",
    ),
    (60, 9500, 26800, 435): Profile(
        "community:43",
        None,
        vector(0.12, centered=0.12, sturdy=0.12, malleable=0.12, primed=0.12),
        note="Moon EX+ II Main",
    ),
    (40, 8500, 19500, 1011): Profile(
        "community:44",
        None,
        vector(
            0.12,
            centered=0.12,
            sturdy=0.12,
            pliant=0.10,
            malleable=0.10,
            primed=0.12,
            omen=0.10,
        ),
        note="Moon EX+ III Pre",
    ),
    (70, 11400, 29800, 1011): Profile(
        "community:45",
        None,
        vector(
            0.12,
            centered=0.12,
            sturdy=0.12,
            pliant=0.10,
            malleable=0.10,
            primed=0.12,
            omen=0.10,
        ),
        note="Moon EX+ III Main",
    ),
    (20, 4700, 14900, 995): Profile(
        "community:46,48",
        None,
        vector(0.04, sturdy=0.15, pliant=0.10, malleable=0.12, primed=0.15, omen=0.12),
        note="Moon EX+ Weather (Mira.) Pre; Moon EX+ Weather (none) Pre",
    ),
    (60, 9500, 24000, 995): Profile(
        "community:47",
        None,
        vector(0.04, sturdy=0.15, pliant=0.10, malleable=0.12, primed=0.15, omen=0.12),
        note="Moon EX+ Weather (Mira.) Main",
    ),
    (60, 9300, 22500, 995): Profile(
        "community:49",
        None,
        vector(0.04, sturdy=0.15, pliant=0.10, malleable=0.12, primed=0.15, omen=0.12),
        note="Moon EX+ Weather (none) Main",
    ),
    (70, 8700, 22000, 627): Profile(
        "community:50",
        None,
        vector(0.04, centered=0.15, sturdy=0.15, pliant=0.12, omen=0.12),
        note="Moon EX A (70 dura)",
    ),
    (80, 9000, 23000, 627): Profile(
        "community:51",
        None,
        vector(0.04, centered=0.15, sturdy=0.15, pliant=0.12, omen=0.12),
        note="Moon EX A (80 dura)",
    ),
    (55, 10000, 12000, 515): Profile(
        "community:52",
        None,
        vector(0.02, omen=0.30),
        note="Moon EX Weather (1/3)",
    ),
    (55, 10000, 12000, 259): Profile(
        "community:53",
        None,
        vector(0.12, primed=0.40),
        note="Moon EX Weather (2/3)",
    ),
    (55, 10000, 12000, 131): Profile(
        "community:54",
        None,
        vector(0.12, malleable=0.40),
        note="Moon EX Weather (3/3)",
    ),
    (70, 7500, 15000, 19): Profile(
        "community:55",
        None,
        vector(0.12, centered=0.40),
        note="Moon A (70 dura, 1/3)",
    ),
    (70, 7500, 15000, 67): Profile(
        "community:56",
        None,
        vector(0.12, pliant=0.40),
        note="Moon A (70 dura, 2/3)",
    ),
    (70, 7500, 15000, 35): Profile(
        "community:57",
        None,
        vector(0.12, sturdy=0.40),
        note="Moon A (70 dura, 3/3)",
    ),
    (60, 400, 21000, 115): Profile(
        "community:58",
        None,
        vector(0.12, centered=0.15, sturdy=0.15, pliant=0.12),
        note="Moon A (60 dura)",
    ),
    (80, 9900, 20300, 115): Profile(
        "community:59",
        None,
        vector(0.12, centered=0.15, sturdy=0.15, pliant=0.12),
        note="Moon A (80 dura)",
    ),
    # Island Sanctuary / etc. (Level 90)
    (70, 9240, 20066, 1011): Profile(
        "community:61",
        None,
        vector(
            0.04,
            centered=0.12,
            sturdy=0.12,
            pliant=0.10,
            malleable=0.10,
            primed=0.12,
            omen=0.12,
        ),
        note="Aetherial Arbor",
    ),
    (60, 8800, 18040, 995): Profile(
        "community:62",
        None,
        vector(0.04, sturdy=0.15, pliant=0.10, malleable=0.12, primed=0.15, omen=0.12),
        note="Uncharted Course",
    ),
    (60, 7920, 17240, 499): Profile(
        "community:63",
        None,
        vector(0.12, centered=0.15, sturdy=0.12, pliant=0.12, malleable=0.12, primed=0.12),
        note="Smaller Otter Fountain Comp.",
    ),
    (60, 7480, 13620, 435): Profile(
        "community:64",
        None,
        vector(0.12, centered=0.12, sturdy=0.12, malleable=0.12, primed=0.12),
        note="Water Otter Fountain Comp.",
    ),
    # Relic Tools (Level 80-90)
    (60, 7040, 16308, 995): Profile(
        "community:66",
        None,
        vector(0.04, sturdy=0.15, pliant=0.10, malleable=0.12, primed=0.15, omen=0.12),
        note="Connoisseur's VI",
    ),
    (60, 6600, 15368, 627): Profile(
        "community:67",
        None,
        vector(0.04, centered=0.15, sturdy=0.15, pliant=0.12, omen=0.12),
        note="Connoisseur's V",
    ),
    (60, 5470, 16156, 499): Profile(
        "community:68",
        None,
        vector(0.12, centered=0.15, sturdy=0.15, pliant=0.12, malleable=0.12, primed=0.12),
        note="Resplendent C",
    ),
    (55, 5095, 14854, 483): Profile(
        "community:69",
        None,
        vector(0.12, sturdy=0.15, pliant=0.12, malleable=0.12, primed=0.12),
        note="Resplendent B",
    ),
    (55, 5077, 14321, 115): Profile(
        "community:70",
        None,
        vector(0.12, centered=0.15, sturdy=0.15, pliant=0.12),
        note="Resplendent A",
    ),
    (60, 4220, 14618, 115): Profile(
        "community:71",
        None,
        vector(0.12, centered=0.15, sturdy=0.15, pliant=0.12),
        note="Oddly Delicate V",
    ),
    # Ishgardian Restoration (Level 80)
    (55, 5059, 15474, 483): Profile(
        "community:73",
        None,
        vector(0.12, sturdy=0.15, pliant=0.12, malleable=0.12, primed=0.12),
        note="Grade 4 Artisanal",
    ),
    (50, 4672, 15656, 115): Profile(
        "community:74",
        None,
        vector(0.12, centered=0.15, sturdy=0.15, pliant=0.12),
        note="Grade 3 Artisanal",
    ),
    (60, 3856, 12323, 115): Profile(
        "community:75",
        None,
        vector(0.12, centered=0.15, sturdy=0.15, pliant=0.12),
        note="Grade 2 Artisanal",
    ),
}

def calibrated(r: RecipeSpec, cosmic: bool, variant="base", level=100):
    dpqf = (r.durability, r.progress, r.quality, r.conditions_flag)
    p = Profile(
        "teamcraft",
        None,
        default_condition_probs(r.conditions_flag, r.is_expert, level),
        r.conditions_flag == 15,
        "no matched group",
    )
    if variant not in ("base", "fallback"):
        raise ValueError(variant)
    if variant == "base":
        if not r.is_expert:
            if cosmic and r.conditions_flag == 15:
                p = COSMIC
            elif cosmic and r.rlvl == 751 and r.conditions_flag == 995:
                if (r.durability, r.progress, r.quality) == CABBAGE_DPQ:
                    p = Profile(
                        "serve:inferred-off",
                        241,
                        COSMIC.probs,
                        True,
                        "unconfirmed activation window, effective pool overrides flag",
                    )
                else:
                    p = Profile(
                        "serve:rlvl751-non-expert",
                        None,
                        COSMIC.probs,
                        True,
                        "non-expert cosmic rlvl=751; four-color base pool inferred from 37391",
                    )
        else:
            p = COMMUNITY_GROUPS.get(dpqf, p)
    result = replace(
        r,
        condition_probs=p.probs,
        force_normal=p.four,
        condition_version=VERSION + "/" + variant,
        condition_source=p.source,
        condition_samples=p.samples,
        condition_note=p.note,
    )
    return reweight(result, p.probs)


def reweight(recipe, weights):
    if (
        len(weights) != NUM_CONDITIONS
        or not all(isfinite(x) and x >= 0 for x in weights)
        or sum(weights) <= 0
    ):
        raise ValueError("Invalid condition weights")
    mask = 15 if recipe.force_normal else recipe.conditions_flag
    if any(x and (i == 3 or not mask & (1 << i)) for i, x in enumerate(weights)):
        raise ValueError("Random draw outside effective pool")
    total = sum(weights)
    return replace(recipe, condition_probs=tuple(x / total for x in weights))
