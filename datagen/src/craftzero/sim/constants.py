from collections.abc import Iterable
from enum import IntEnum


class Condition(IntEnum):
    """Crafting step condition ordered consistently with FFXIV bitmasks."""

    NORMAL = 0
    GOOD = 1
    EXCELLENT = 2
    POOR = 3
    CENTERED = 4
    STURDY = 5
    PLIANT = 6
    MALLEABLE = 7
    PRIMED = 8
    GOOD_OMEN = 9
    ROBUST = 10


NUM_CONDITIONS = 11

CONDITION_SHORT_CODES: dict[str, Condition] = {
    "n": Condition.NORMAL,
    "normal": Condition.NORMAL,
    "白": Condition.NORMAL,
    "g": Condition.GOOD,
    "good": Condition.GOOD,
    "红": Condition.GOOD,
    "ex": Condition.EXCELLENT,
    "excellent": Condition.EXCELLENT,
    "彩": Condition.EXCELLENT,
    "po": Condition.POOR,
    "poor": Condition.POOR,
    "黑": Condition.POOR,
    "c": Condition.CENTERED,
    "centered": Condition.CENTERED,
    "黄": Condition.CENTERED,
    "st": Condition.STURDY,
    "sturdy": Condition.STURDY,
    "蓝": Condition.STURDY,
    "pl": Condition.PLIANT,
    "pliant": Condition.PLIANT,
    "绿": Condition.PLIANT,
    "ma": Condition.MALLEABLE,
    "malleable": Condition.MALLEABLE,
    "深蓝": Condition.MALLEABLE,
    "pr": Condition.PRIMED,
    "primed": Condition.PRIMED,
    "紫": Condition.PRIMED,
    "go": Condition.GOOD_OMEN,
    "good_omen": Condition.GOOD_OMEN,
    "良兆": Condition.GOOD_OMEN,
    "ro": Condition.ROBUST,
    "robust": Condition.ROBUST,
    "稳固": Condition.ROBUST,
}

CONDITION_DISPLAY_NAMES: dict[Condition, tuple[str, str]] = {
    Condition.NORMAL: ("Normal", "普通(白)"),
    Condition.GOOD: ("Good", "高品质(红)"),
    Condition.EXCELLENT: ("Excellent", "最高品质(彩)"),
    Condition.POOR: ("Poor", "低品质(黑)"),
    Condition.CENTERED: ("Centered", "安定(黄)"),
    Condition.STURDY: ("Sturdy", "结实(蓝)"),
    Condition.PLIANT: ("Pliant", "高效(绿)"),
    Condition.MALLEABLE: ("Malleable", "大进展(深蓝)"),
    Condition.PRIMED: ("Primed", "长持续(紫)"),
    Condition.GOOD_OMEN: ("Good Omen", "良兆(粉)"),
    Condition.ROBUST: ("Robust", "稳固(双蓝)"),
}


class Action(IntEnum):
    """Full 38-action space covering Lv50-100, Expert, Specialist & Cosmic Exploration."""

    # Progress (6)
    BASIC_SYNTHESIS = 0
    CAREFUL_SYNTHESIS = 1
    RAPID_SYNTHESIS = 2
    GROUNDWORK = 3
    PRUDENT_SYNTHESIS = 4
    INTENSIVE_SYNTHESIS = 5

    # Quality (11)
    BASIC_TOUCH = 6
    STANDARD_TOUCH = 7
    ADVANCED_TOUCH = 8
    HASTY_TOUCH = 9
    DARING_TOUCH = 10
    BYREGOTS_BLESSING = 11
    PRECISE_TOUCH = 12
    PRUDENT_TOUCH = 13
    PREPARATORY_TOUCH = 14
    TRAINED_FINESSE = 15
    REFINED_TOUCH = 16

    # Hybrid (1)
    DELICATE_SYNTHESIS = 17

    # Openers (2)
    MUSCLE_MEMORY = 18
    REFLECT = 19

    # Recovery (4)
    MASTERS_MEND = 20
    IMMACULATE_MEND = 21
    MANIPULATION = 22
    TRICKS_OF_THE_TRADE = 23

    # Buffs (7)
    WASTE_NOT = 24
    WASTE_NOT_2 = 25
    VENERATION = 26
    INNOVATION = 27
    GREAT_STRIDES = 28
    FINAL_APPRAISAL = 29
    TRAINED_PERFECTION = 30

    # Utility (1)
    OBSERVE = 31

    # Specialist (3)
    HEART_AND_SOUL = 32
    CAREFUL_OBSERVATION = 33
    QUICK_INNOVATION = 34

    # Cosmic Exploration Mission Action (1)
    STELLAR_STEADY_HAND = 35

    # Over-leveled Opener (1)
    TRAINED_EYE = 36
    MATERIAL_MIRACLE = 37


NUM_ACTIONS = len(Action)


class ComboState(IntEnum):
    NONE = 0
    BASIC_TOUCH = 1
    STANDARD_TOUCH = 2
    OBSERVE = 3


ACTION_NAMES: dict[Action, tuple[str, str]] = {
    Action.BASIC_SYNTHESIS: ("BasicSynthesis", "制作"),
    Action.CAREFUL_SYNTHESIS: ("CarefulSynthesis", "模范制作"),
    Action.RAPID_SYNTHESIS: ("RapidSynthesis", "高速制作"),
    Action.GROUNDWORK: ("Groundwork", "坯料制作"),
    Action.PRUDENT_SYNTHESIS: ("PrudentSynthesis", "俭约制作"),
    Action.INTENSIVE_SYNTHESIS: ("IntensiveSynthesis", "集中制作"),
    Action.BASIC_TOUCH: ("BasicTouch", "加工"),
    Action.STANDARD_TOUCH: ("StandardTouch", "中级加工"),
    Action.ADVANCED_TOUCH: ("AdvancedTouch", "上级加工"),
    Action.HASTY_TOUCH: ("HastyTouch", "仓促"),
    Action.DARING_TOUCH: ("DaringTouch", "跃动"),
    Action.BYREGOTS_BLESSING: ("ByregotsBlessing", "比尔格的祝福"),
    Action.PRECISE_TOUCH: ("PreciseTouch", "集中加工"),
    Action.PRUDENT_TOUCH: ("PrudentTouch", "俭约加工"),
    Action.PREPARATORY_TOUCH: ("PreparatoryTouch", "坯料加工"),
    Action.TRAINED_FINESSE: ("TrainedFinesse", "工匠的神技"),
    Action.REFINED_TOUCH: ("RefinedTouch", "精炼加工"),
    Action.DELICATE_SYNTHESIS: ("DelicateSynthesis", "精密制作"),
    Action.MUSCLE_MEMORY: ("MuscleMemory", "坚信"),
    Action.REFLECT: ("Reflect", "闲静"),
    Action.MASTERS_MEND: ("MastersMend", "精修"),
    Action.IMMACULATE_MEND: ("ImmaculateMend", "大修"),
    Action.MANIPULATION: ("Manipulation", "掌握"),
    Action.TRICKS_OF_THE_TRADE: ("TricksOfTheTrade", "秘诀"),
    Action.WASTE_NOT: ("WasteNot", "俭约"),
    Action.WASTE_NOT_2: ("WasteNotII", "长期俭约"),
    Action.VENERATION: ("Veneration", "崇敬"),
    Action.INNOVATION: ("Innovation", "改革"),
    Action.GREAT_STRIDES: ("GreatStrides", "阔步"),
    Action.FINAL_APPRAISAL: ("FinalAppraisal", "最终确认"),
    Action.TRAINED_PERFECTION: ("TrainedPerfection", "工匠的绝技"),
    Action.OBSERVE: ("Observe", "观察"),
    Action.HEART_AND_SOUL: ("HeartAndSoul", "专心致志"),
    Action.CAREFUL_OBSERVATION: ("CarefulObservation", "设计变动"),
    Action.QUICK_INNOVATION: ("QuickInnovation", "快速改革"),
    Action.STELLAR_STEADY_HAND: ("StellarSteadyHand", "宇宙稳手"),
    Action.MATERIAL_MIRACLE: ("MaterialMiracle", "Material Miracle"),
    Action.TRAINED_EYE: ("TrainedEye", "工匠的神速技巧"),
}

ACTION_LEVEL_REQ: dict[Action, int] = {
    Action.BASIC_SYNTHESIS: 1,
    Action.CAREFUL_SYNTHESIS: 62,
    Action.RAPID_SYNTHESIS: 9,
    Action.GROUNDWORK: 72,
    Action.PRUDENT_SYNTHESIS: 88,
    Action.INTENSIVE_SYNTHESIS: 78,
    Action.BASIC_TOUCH: 5,
    Action.STANDARD_TOUCH: 18,
    Action.ADVANCED_TOUCH: 68,
    Action.HASTY_TOUCH: 9,
    Action.DARING_TOUCH: 96,
    Action.BYREGOTS_BLESSING: 50,
    Action.PRECISE_TOUCH: 53,
    Action.PRUDENT_TOUCH: 66,
    Action.PREPARATORY_TOUCH: 71,
    Action.TRAINED_FINESSE: 90,
    Action.REFINED_TOUCH: 92,
    Action.DELICATE_SYNTHESIS: 76,
    Action.MUSCLE_MEMORY: 54,
    Action.REFLECT: 69,
    Action.MASTERS_MEND: 7,
    Action.IMMACULATE_MEND: 98,
    Action.MANIPULATION: 65,
    Action.TRICKS_OF_THE_TRADE: 13,
    Action.WASTE_NOT: 15,
    Action.WASTE_NOT_2: 47,
    Action.VENERATION: 15,
    Action.INNOVATION: 26,
    Action.GREAT_STRIDES: 21,
    Action.FINAL_APPRAISAL: 42,
    Action.TRAINED_PERFECTION: 100,
    Action.OBSERVE: 13,
    Action.HEART_AND_SOUL: 86,
    Action.CAREFUL_OBSERVATION: 55,
    Action.QUICK_INNOVATION: 96,
    Action.STELLAR_STEADY_HAND: 90,
    Action.TRAINED_EYE: 80,
    Action.MATERIAL_MIRACLE: 1,
}

# FFXIV macro animation durations (seconds): 2s for buffs/recovery/utility, 3s for synth/touch/openers.
ACTION_DURATION_SEC: dict[Action, int] = {
    # Progress (3s)
    Action.BASIC_SYNTHESIS: 3,
    Action.CAREFUL_SYNTHESIS: 3,
    Action.RAPID_SYNTHESIS: 3,
    Action.GROUNDWORK: 3,
    Action.PRUDENT_SYNTHESIS: 3,
    Action.INTENSIVE_SYNTHESIS: 3,
    # Quality (3s)
    Action.BASIC_TOUCH: 3,
    Action.STANDARD_TOUCH: 3,
    Action.ADVANCED_TOUCH: 3,
    Action.HASTY_TOUCH: 3,
    Action.DARING_TOUCH: 3,
    Action.BYREGOTS_BLESSING: 3,
    Action.PRECISE_TOUCH: 3,
    Action.PRUDENT_TOUCH: 3,
    Action.PREPARATORY_TOUCH: 3,
    Action.TRAINED_FINESSE: 3,
    Action.REFINED_TOUCH: 3,
    # Hybrid (3s)
    Action.DELICATE_SYNTHESIS: 3,
    # Openers (3s)
    Action.MUSCLE_MEMORY: 3,
    Action.REFLECT: 3,
    # Recovery (2s)
    Action.MASTERS_MEND: 2,
    Action.IMMACULATE_MEND: 2,
    Action.MANIPULATION: 2,
    Action.TRICKS_OF_THE_TRADE: 2,
    # Buffs (2s)
    Action.WASTE_NOT: 2,
    Action.WASTE_NOT_2: 2,
    Action.VENERATION: 2,
    Action.INNOVATION: 2,
    Action.GREAT_STRIDES: 2,
    Action.FINAL_APPRAISAL: 2,
    Action.TRAINED_PERFECTION: 2,
    # Utility (2s)
    Action.OBSERVE: 2,
    # Specialist (2s)
    Action.HEART_AND_SOUL: 2,
    Action.CAREFUL_OBSERVATION: 2,
    Action.QUICK_INNOVATION: 2,
    # Cosmic Exploration Mission Action (2s)
    Action.STELLAR_STEADY_HAND: 2,
    # Over-leveled Opener (3s)
    Action.TRAINED_EYE: 3,
    Action.MATERIAL_MIRACLE: 2,
}


def rotation_duration_sec(actions: Iterable[Action]) -> int:
    """Total FFXIV in-game execution duration (seconds) for an action sequence."""
    return sum(ACTION_DURATION_SEC[a] for a in actions)

# Teamcraft / FFXIV Level -> RecipeLevel mapping for levels 51..100 (and linear fallback below 51).
LEVEL_TABLE: dict[int, int] = {
    **{lv: lv for lv in range(1, 51)},
    51: 120,
    52: 125,
    53: 130,
    54: 133,
    55: 136,
    56: 139,
    57: 142,
    58: 145,
    59: 148,
    60: 150,
    61: 260,
    62: 265,
    63: 270,
    64: 273,
    65: 276,
    66: 279,
    67: 282,
    68: 285,
    69: 288,
    70: 290,
    71: 390,
    72: 395,
    73: 400,
    74: 403,
    75: 406,
    76: 409,
    77: 412,
    78: 415,
    79: 418,
    80: 420,
    81: 517,
    82: 520,
    83: 525,
    84: 530,
    85: 535,
    86: 540,
    87: 545,
    88: 550,
    89: 555,
    90: 560,
    91: 650,
    92: 653,
    93: 656,
    94: 660,
    95: 665,
    96: 670,
    97: 675,
    98: 680,
    99: 685,
    100: 690,
}

# Exact 0..100% quality ratio -> HQ probability (%) table from FFXIV.
HQ_TABLE: tuple[int, ...] = (
    1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8,
    9, 9, 9, 10, 10, 10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15, 16, 16, 17, 17,
    17, 18, 18, 18, 19, 19, 20, 20, 21, 22, 23, 24, 26, 28, 31, 34, 38, 42, 47, 52, 58, 64, 68, 71,
    74, 76, 78, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 94, 96, 98, 100,
)
