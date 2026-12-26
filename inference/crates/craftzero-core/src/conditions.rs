use crate::constants::{Condition, NUM_CONDITIONS};
use crate::recipe::{RecipeSpec, default_condition_probs};

pub const RULES_VERSION: &str = "7.x-20261226.1";

#[derive(Debug, Clone, Copy)]
pub struct ConditionProfile {
    pub source: &'static str,
    pub samples: Option<u32>,
    pub probs: [f64; NUM_CONDITIONS],
    pub four: bool,
    pub note: &'static str,
}

#[must_use]
const fn vec_probs(
    good: f64,
    excellent: f64,
    centered: f64,
    sturdy: f64,
    pliant: f64,
    malleable: f64,
    primed: f64,
    omen: f64,
    robust: f64,
) -> [f64; NUM_CONDITIONS] {
    let other = good + excellent + centered + sturdy + pliant + malleable + primed + omen + robust;
    let normal = if other < 1.0 { 1.0 - other } else { 0.0 };
    [
        normal, good, excellent, 0.0, centered, sturdy, pliant, malleable, primed, omen, robust,
    ]
}

pub const COSMIC_PROFILE: ConditionProfile = ConditionProfile {
    source: "serve:normal",
    samples: Some(896),
    probs: vec_probs(0.12, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    four: true,
    note: "two unexplained GOOD transitions",
};

pub const CABBAGE_DPQ: (i32, i32, i32) = (80, 7200, 24100);

/// Confirmed Material Miracle condition distribution (activation refreshes immediately).
pub const MIRACLE_DIST: [(Condition, f64); 6] = [
    (Condition::Good, 0.15),
    (Condition::Centered, 0.20),
    (Condition::Sturdy, 0.20),
    (Condition::Pliant, 0.15),
    (Condition::Malleable, 0.15),
    (Condition::Primed, 0.15),
];

/// Verified FFXIV Expert Recipe Conditions community table (63 groups, gid=1704064263).
#[must_use]
pub const fn lookup_community_group(dpqf: (i32, i32, i32, u32)) -> Option<ConditionProfile> {
    let prof = match dpqf {
        // Auxesia (Level 100)
        (50, 7700, 26000, 1491) => ConditionProfile {
            source: "community:4",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.15, 0.0, 0.10, 0.12, 0.14, 0.0, 0.05),
            four: false,
            note: "Auxesia EX+ Weather",
        },
        (70, 2300, 24700, 1363) => ConditionProfile {
            source: "community:5,18",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.13, 0.0, 0.10, 0.0, 0.12, 0.0, 0.08),
            four: false,
            note: "Auxesia EX A (Miracle); Oizys EX A (Miracle)",
        },
        (70, 9700, 17300, 499) => ConditionProfile {
            source: "community:6,19",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.13, 0.10, 0.10, 0.10, 0.15, 0.0, 0.0),
            four: false,
            note: "Auxesia EX A (Steady Hand); Oizys EX A (Steady Hand)",
        },
        (60, 7800, 25100, 1523) => ConditionProfile {
            source: "community:7",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.08, 0.03, 0.07, 0.05, 0.05, 0.0, 0.09),
            four: false,
            note: "Auxesia Mastery I (Miracle)",
        },
        (45, 6900, 22100, 995) => ConditionProfile {
            source: "community:8",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.0, 0.15, 0.10, 0.15, 0.10, 0.10, 0.0),
            four: false,
            note: "Auxesia Mastery II (Steady Hand)",
        },
        (80, 7400, 26300, 515) => ConditionProfile {
            source: "community:9",
            samples: None,
            probs: vec_probs(0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0),
            four: false,
            note: "Auxesia Mastery III (Miracle)",
        },
        // Oizys (Level 100)
        (35, 7500, 21000, 1459) => ConditionProfile {
            source: "community:11",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.15, 0.10, 0.0, 0.12, 0.14, 0.0, 0.05),
            four: false,
            note: "Oizys EX+ I Pre",
        },
        (50, 9800, 27900, 1459) => ConditionProfile {
            source: "community:12",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.15, 0.10, 0.0, 0.12, 0.14, 0.0, 0.05),
            four: false,
            note: "Oizys EX+ I Main",
        },
        (35, 8000, 22000, 1011) => ConditionProfile {
            source: "community:13",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.12, 0.12, 0.10, 0.10, 0.12, 0.10, 0.0),
            four: false,
            note: "Oizys EX+ II Pre",
        },
        (60, 11000, 29100, 1011) => ConditionProfile {
            source: "community:14",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.12, 0.12, 0.10, 0.10, 0.12, 0.10, 0.0),
            four: false,
            note: "Oizys EX+ II Main",
        },
        (50, 9000, 23000, 1523) => ConditionProfile {
            source: "community:15",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.15, 0.08, 0.15, 0.10, 0.10, 0.0, 0.10),
            four: false,
            note: "Oizys EX+ III Pre",
        },
        (70, 12500, 33500, 1523) => ConditionProfile {
            source: "community:16",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.15, 0.08, 0.15, 0.10, 0.10, 0.0, 0.10),
            four: false,
            note: "Oizys EX+ III Main",
        },
        (70, 8200, 28300, 1491) => ConditionProfile {
            source: "community:17",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.15, 0.0, 0.10, 0.12, 0.14, 0.0, 0.05),
            four: false,
            note: "Oizys EX+ Timed (Main)",
        },
        (60, 8500, 19500, 1491) => ConditionProfile {
            source: "community:20",
            samples: None,
            probs: vec_probs(0.17, 0.0, 0.12, 0.0, 0.11, 0.15, 0.10, 0.0, 0.10),
            four: false,
            note: "Oizys EX A (no action)",
        },
        // Phaenna (Level 100)
        (30, 7000, 19500, 243) => ConditionProfile {
            source: "community:22",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.19, 0.12, 0.15, 0.12, 0.0, 0.0, 0.0),
            four: false,
            note: "Phaenna EX+ I Pre",
        },
        (55, 10200, 27900, 243) => ConditionProfile {
            source: "community:23",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.19, 0.12, 0.15, 0.12, 0.0, 0.0, 0.0),
            four: false,
            note: "Phaenna EX+ I Main",
        },
        (35, 6500, 19200, 435) => ConditionProfile {
            source: "community:24",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.12, 0.12, 0.0, 0.12, 0.12, 0.0, 0.0),
            four: false,
            note: "Phaenna EX+ II Pre",
        },
        (60, 9500, 27600, 435) => ConditionProfile {
            source: "community:25",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.12, 0.12, 0.0, 0.12, 0.12, 0.0, 0.0),
            four: false,
            note: "Phaenna EX+ II Main",
        },
        (40, 8900, 23000, 1011) => ConditionProfile {
            source: "community:26",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.12, 0.12, 0.10, 0.10, 0.12, 0.10, 0.0),
            four: false,
            note: "Phaenna EX+ III Pre",
        },
        (65, 12000, 32300, 1011) => ConditionProfile {
            source: "community:27",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.12, 0.12, 0.10, 0.10, 0.12, 0.10, 0.0),
            four: false,
            note: "Phaenna EX+ III Main",
        },
        (60, 1700, 29700, 995) => ConditionProfile {
            source: "community:28",
            samples: None,
            probs: vec_probs(0.04, 0.0, 0.0, 0.15, 0.10, 0.12, 0.15, 0.12, 0.0),
            four: false,
            note: "Phaenna EX+ Timed (Pre)",
        },
        (60, 600, 21100, 627) => ConditionProfile {
            source: "community:29",
            samples: None,
            probs: vec_probs(0.04, 0.0, 0.15, 0.15, 0.12, 0.0, 0.0, 0.12, 0.0),
            four: false,
            note: "Phaenna EX A III",
        },
        (65, 4200, 14600, 627) => ConditionProfile {
            source: "community:30",
            samples: None,
            probs: vec_probs(0.04, 0.0, 0.15, 0.15, 0.12, 0.0, 0.0, 0.12, 0.0),
            four: false,
            note: "Phaenna EX Timed II",
        },
        (55, 9700, 11600, 515) => ConditionProfile {
            source: "community:31",
            samples: None,
            probs: vec_probs(0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.30, 0.0),
            four: false,
            note: "Phaenna EX A (55 dura, 1/3)",
        },
        (55, 9700, 11600, 259) => ConditionProfile {
            source: "community:32",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.0, 0.0, 0.0, 0.0, 0.40, 0.0, 0.0),
            four: false,
            note: "Phaenna EX A (55 dura, 2/3)",
        },
        (55, 9700, 11600, 131) => ConditionProfile {
            source: "community:33",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.0, 0.0, 0.0, 0.40, 0.0, 0.0, 0.0),
            four: false,
            note: "Phaenna EX A (55 dura, 3/3)",
        },
        (70, 4000, 11200, 19) => ConditionProfile {
            source: "community:34",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.40, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            four: false,
            note: "Phaenna A (70 dura, 1/3)",
        },
        (70, 4000, 11200, 67) => ConditionProfile {
            source: "community:35",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.0, 0.0, 0.40, 0.0, 0.0, 0.0, 0.0),
            four: false,
            note: "Phaenna A (70 dura, 2/3)",
        },
        (70, 4000, 11200, 35) => ConditionProfile {
            source: "community:36",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.0, 0.40, 0.0, 0.0, 0.0, 0.0, 0.0),
            four: false,
            note: "Phaenna A (70 dura, 3/3)",
        },
        (80, 5200, 13700, 115) => ConditionProfile {
            source: "community:37",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.15, 0.15, 0.12, 0.0, 0.0, 0.0, 0.0),
            four: false,
            note: "Phaenna A (80 dura)",
        },
        (60, 500, 15100, 115) => ConditionProfile {
            source: "community:38",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.15, 0.15, 0.12, 0.0, 0.0, 0.0, 0.0),
            four: false,
            note: "Phaenna A (Miracle)",
        },
        // Sinus Ardorum / Moon (Level 100)
        (30, 7300, 18900, 243) => ConditionProfile {
            source: "community:40",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.19, 0.12, 0.15, 0.12, 0.0, 0.0, 0.0),
            four: false,
            note: "Moon EX+ I Pre",
        },
        (55, 10000, 27400, 243) => ConditionProfile {
            source: "community:41",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.19, 0.12, 0.15, 0.12, 0.0, 0.0, 0.0),
            four: false,
            note: "Moon EX+ I Main",
        },
        (35, 6500, 18000, 435) => ConditionProfile {
            source: "community:42",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.12, 0.12, 0.0, 0.12, 0.12, 0.0, 0.0),
            four: false,
            note: "Moon EX+ II Pre",
        },
        (60, 9500, 26800, 435) => ConditionProfile {
            source: "community:43",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.12, 0.12, 0.0, 0.12, 0.12, 0.0, 0.0),
            four: false,
            note: "Moon EX+ II Main",
        },
        (40, 8500, 19500, 1011) => ConditionProfile {
            source: "community:44",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.12, 0.12, 0.10, 0.10, 0.12, 0.10, 0.0),
            four: false,
            note: "Moon EX+ III Pre",
        },
        (70, 11400, 29800, 1011) => ConditionProfile {
            source: "community:45",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.12, 0.12, 0.10, 0.10, 0.12, 0.10, 0.0),
            four: false,
            note: "Moon EX+ III Main",
        },
        (20, 4700, 14900, 995) => ConditionProfile {
            source: "community:46,48",
            samples: None,
            probs: vec_probs(0.04, 0.0, 0.0, 0.15, 0.10, 0.12, 0.15, 0.12, 0.0),
            four: false,
            note: "Moon EX+ Weather Pre",
        },
        (60, 9500, 24000, 995) => ConditionProfile {
            source: "community:47",
            samples: None,
            probs: vec_probs(0.04, 0.0, 0.0, 0.15, 0.10, 0.12, 0.15, 0.12, 0.0),
            four: false,
            note: "Moon EX+ Weather (Mira.) Main",
        },
        (60, 9300, 22500, 995) => ConditionProfile {
            source: "community:49",
            samples: None,
            probs: vec_probs(0.04, 0.0, 0.0, 0.15, 0.10, 0.12, 0.15, 0.12, 0.0),
            four: false,
            note: "Moon EX+ Weather (none) Main",
        },
        (70, 8700, 22000, 627) => ConditionProfile {
            source: "community:50",
            samples: None,
            probs: vec_probs(0.04, 0.0, 0.15, 0.15, 0.12, 0.0, 0.0, 0.12, 0.0),
            four: false,
            note: "Moon EX A (70 dura)",
        },
        (80, 9000, 23000, 627) => ConditionProfile {
            source: "community:51",
            samples: None,
            probs: vec_probs(0.04, 0.0, 0.15, 0.15, 0.12, 0.0, 0.0, 0.12, 0.0),
            four: false,
            note: "Moon EX A (80 dura)",
        },
        (55, 10000, 12000, 515) => ConditionProfile {
            source: "community:52",
            samples: None,
            probs: vec_probs(0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.30, 0.0),
            four: false,
            note: "Moon EX Weather (1/3)",
        },
        (55, 10000, 12000, 259) => ConditionProfile {
            source: "community:53",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.0, 0.0, 0.0, 0.0, 0.40, 0.0, 0.0),
            four: false,
            note: "Moon EX Weather (2/3)",
        },
        (55, 10000, 12000, 131) => ConditionProfile {
            source: "community:54",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.0, 0.0, 0.0, 0.40, 0.0, 0.0, 0.0),
            four: false,
            note: "Moon EX Weather (3/3)",
        },
        (70, 7500, 15000, 19) => ConditionProfile {
            source: "community:55",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.40, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            four: false,
            note: "Moon A (70 dura, 1/3)",
        },
        (70, 7500, 15000, 67) => ConditionProfile {
            source: "community:56",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.0, 0.0, 0.40, 0.0, 0.0, 0.0, 0.0),
            four: false,
            note: "Moon A (70 dura, 2/3)",
        },
        (70, 7500, 15000, 35) => ConditionProfile {
            source: "community:57",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.0, 0.40, 0.0, 0.0, 0.0, 0.0, 0.0),
            four: false,
            note: "Moon A (70 dura, 3/3)",
        },
        (60, 400, 21000, 115) => ConditionProfile {
            source: "community:58",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.15, 0.15, 0.12, 0.0, 0.0, 0.0, 0.0),
            four: false,
            note: "Moon A (60 dura)",
        },
        (80, 9900, 20300, 115) => ConditionProfile {
            source: "community:59",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.15, 0.15, 0.12, 0.0, 0.0, 0.0, 0.0),
            four: false,
            note: "Moon A (80 dura)",
        },
        // Island Sanctuary / etc. (Level 90)
        (70, 9240, 20066, 1011) => ConditionProfile {
            source: "community:61",
            samples: None,
            probs: vec_probs(0.04, 0.0, 0.12, 0.12, 0.10, 0.10, 0.12, 0.12, 0.0),
            four: false,
            note: "Aetherial Arbor",
        },
        (60, 8800, 18040, 995) => ConditionProfile {
            source: "community:62",
            samples: None,
            probs: vec_probs(0.04, 0.0, 0.0, 0.15, 0.10, 0.12, 0.15, 0.12, 0.0),
            four: false,
            note: "Uncharted Course",
        },
        (60, 7920, 17240, 499) => ConditionProfile {
            source: "community:63",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.15, 0.12, 0.12, 0.12, 0.12, 0.0, 0.0),
            four: false,
            note: "Smaller Otter Fountain Comp.",
        },
        (60, 7480, 13620, 435) => ConditionProfile {
            source: "community:64",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.12, 0.12, 0.0, 0.12, 0.12, 0.0, 0.0),
            four: false,
            note: "Water Otter Fountain Comp.",
        },
        // Relic Tools (Level 80-90)
        (60, 7040, 16308, 995) => ConditionProfile {
            source: "community:66",
            samples: None,
            probs: vec_probs(0.04, 0.0, 0.0, 0.15, 0.10, 0.12, 0.15, 0.12, 0.0),
            four: false,
            note: "Connoisseur's VI",
        },
        (60, 6600, 15368, 627) => ConditionProfile {
            source: "community:67",
            samples: None,
            probs: vec_probs(0.04, 0.0, 0.15, 0.15, 0.12, 0.0, 0.0, 0.12, 0.0),
            four: false,
            note: "Connoisseur's V",
        },
        (60, 5470, 16156, 499) => ConditionProfile {
            source: "community:68",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.15, 0.15, 0.12, 0.12, 0.12, 0.0, 0.0),
            four: false,
            note: "Resplendent C",
        },
        (55, 5095, 14854, 483) => ConditionProfile {
            source: "community:69",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.0, 0.15, 0.12, 0.12, 0.12, 0.0, 0.0),
            four: false,
            note: "Resplendent B",
        },
        (55, 5077, 14321, 115) => ConditionProfile {
            source: "community:70",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.15, 0.15, 0.12, 0.0, 0.0, 0.0, 0.0),
            four: false,
            note: "Resplendent A",
        },
        (60, 4220, 14618, 115) => ConditionProfile {
            source: "community:71",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.15, 0.15, 0.12, 0.0, 0.0, 0.0, 0.0),
            four: false,
            note: "Oddly Delicate V",
        },
        // Ishgardian Restoration (Level 80)
        (55, 5059, 15474, 483) => ConditionProfile {
            source: "community:73",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.0, 0.15, 0.12, 0.12, 0.12, 0.0, 0.0),
            four: false,
            note: "Grade 4 Artisanal",
        },
        (50, 4672, 15656, 115) => ConditionProfile {
            source: "community:74",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.15, 0.15, 0.12, 0.0, 0.0, 0.0, 0.0),
            four: false,
            note: "Grade 3 Artisanal",
        },
        (60, 3856, 12323, 115) => ConditionProfile {
            source: "community:75",
            samples: None,
            probs: vec_probs(0.12, 0.0, 0.15, 0.15, 0.12, 0.0, 0.0, 0.0, 0.0),
            four: false,
            note: "Grade 2 Artisanal",
        },
        _ => return None,
    };
    Some(prof)
}

#[inline]
#[must_use]
pub const fn has_poor_condition(conditions_flag: u32) -> bool {
    (conditions_flag & (1u32 << (Condition::Poor as u32))) != 0
}

#[inline]
#[must_use]
pub const fn supports_adversarial(recipe: &RecipeSpec) -> bool {
    !recipe.is_expert && (recipe.force_normal || has_poor_condition(recipe.conditions_flag))
}

#[must_use]
pub fn calibrated(mut recipe: RecipeSpec, cosmic: bool, level: u8) -> RecipeSpec {
    let dpqf = (
        recipe.durability,
        recipe.progress,
        recipe.quality,
        recipe.conditions_flag,
    );
    let mut p = ConditionProfile {
        source: "teamcraft",
        samples: None,
        probs: default_condition_probs(recipe.conditions_flag, recipe.is_expert, level),
        four: recipe.conditions_flag == 15,
        note: "no matched group",
    };
    if !recipe.is_expert {
        if cosmic && recipe.conditions_flag == 15 {
            p = COSMIC_PROFILE;
        } else if cosmic && recipe.rlvl == 751 && recipe.conditions_flag == 995 {
            if (recipe.durability, recipe.progress, recipe.quality) == CABBAGE_DPQ {
                p = ConditionProfile {
                    source: "serve:inferred-off",
                    samples: Some(241),
                    probs: COSMIC_PROFILE.probs,
                    four: true,
                    note: "unconfirmed activation window, effective pool overrides flag",
                };
            } else {
                p = ConditionProfile {
                    source: "serve:rlvl751-non-expert",
                    samples: None,
                    probs: COSMIC_PROFILE.probs,
                    four: true,
                    note: "non-expert cosmic rlvl=751; four-color base pool inferred from 37391",
                };
            }
        }
    } else if let Some(found) = lookup_community_group(dpqf) {
        p = found;
    }

    let total: f64 = p.probs.iter().sum();
    let mut probs = p.probs;
    if total > 0.0 && (total - 1.0).abs() > 1e-12 {
        for x in &mut probs {
            *x /= total;
        }
    }
    recipe.condition_probs = probs;
    recipe.force_normal = p.four;
    recipe.condition_version = format!("{RULES_VERSION}/base");
    recipe.condition_source = p.source.to_string();
    recipe.condition_samples = p.samples;
    recipe.condition_note = p.note.to_string();
    recipe
}
