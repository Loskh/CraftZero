use serde::{Deserialize, Serialize};

pub const NUM_CONDITIONS: usize = 11;
pub const NUM_ACTIONS: usize = 38;
pub const FEATURE_DIM: usize = 131;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Condition {
    Normal = 0,
    Good = 1,
    Excellent = 2,
    Poor = 3,
    Centered = 4,
    Sturdy = 5,
    Pliant = 6,
    Malleable = 7,
    Primed = 8,
    GoodOmen = 9,
    Robust = 10,
}

impl Condition {
    #[inline]
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Normal),
            1 => Some(Self::Good),
            2 => Some(Self::Excellent),
            3 => Some(Self::Poor),
            4 => Some(Self::Centered),
            5 => Some(Self::Sturdy),
            6 => Some(Self::Pliant),
            7 => Some(Self::Malleable),
            8 => Some(Self::Primed),
            9 => Some(Self::GoodOmen),
            10 => Some(Self::Robust),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Normal => "NORMAL",
            Self::Good => "GOOD",
            Self::Excellent => "EXCELLENT",
            Self::Poor => "POOR",
            Self::Centered => "CENTERED",
            Self::Sturdy => "STURDY",
            Self::Pliant => "PLIANT",
            Self::Malleable => "MALLEABLE",
            Self::Primed => "PRIMED",
            Self::GoodOmen => "GOOD_OMEN",
            Self::Robust => "ROBUST",
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComboState {
    None = 0,
    BasicTouch = 1,
    StandardTouch = 2,
    Observe = 3,
}

impl ComboState {
    #[inline]
    #[must_use]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::BasicTouch,
            2 => Self::StandardTouch,
            3 => Self::Observe,
            _ => Self::None,
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Action {
    BasicSynthesis = 0,
    CarefulSynthesis = 1,
    RapidSynthesis = 2,
    Groundwork = 3,
    PrudentSynthesis = 4,
    IntensiveSynthesis = 5,
    BasicTouch = 6,
    StandardTouch = 7,
    AdvancedTouch = 8,
    HastyTouch = 9,
    DaringTouch = 10,
    ByregotsBlessing = 11,
    PreciseTouch = 12,
    PrudentTouch = 13,
    PreparatoryTouch = 14,
    TrainedFinesse = 15,
    RefinedTouch = 16,
    DelicateSynthesis = 17,
    MuscleMemory = 18,
    Reflect = 19,
    MastersMend = 20,
    ImmaculateMend = 21,
    Manipulation = 22,
    TricksOfTheTrade = 23,
    WasteNot = 24,
    WasteNot2 = 25,
    Veneration = 26,
    Innovation = 27,
    GreatStrides = 28,
    FinalAppraisal = 29,
    TrainedPerfection = 30,
    Observe = 31,
    HeartAndSoul = 32,
    CarefulObservation = 33,
    QuickInnovation = 34,
    StellarSteadyHand = 35,
    TrainedEye = 36,
    MaterialMiracle = 37,
}

pub const ALL_ACTIONS: [Action; NUM_ACTIONS] = [
    Action::BasicSynthesis,
    Action::CarefulSynthesis,
    Action::RapidSynthesis,
    Action::Groundwork,
    Action::PrudentSynthesis,
    Action::IntensiveSynthesis,
    Action::BasicTouch,
    Action::StandardTouch,
    Action::AdvancedTouch,
    Action::HastyTouch,
    Action::DaringTouch,
    Action::ByregotsBlessing,
    Action::PreciseTouch,
    Action::PrudentTouch,
    Action::PreparatoryTouch,
    Action::TrainedFinesse,
    Action::RefinedTouch,
    Action::DelicateSynthesis,
    Action::MuscleMemory,
    Action::Reflect,
    Action::MastersMend,
    Action::ImmaculateMend,
    Action::Manipulation,
    Action::TricksOfTheTrade,
    Action::WasteNot,
    Action::WasteNot2,
    Action::Veneration,
    Action::Innovation,
    Action::GreatStrides,
    Action::FinalAppraisal,
    Action::TrainedPerfection,
    Action::Observe,
    Action::HeartAndSoul,
    Action::CarefulObservation,
    Action::QuickInnovation,
    Action::StellarSteadyHand,
    Action::TrainedEye,
    Action::MaterialMiracle,
];

impl Action {
    #[inline]
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        if (v as usize) < NUM_ACTIONS {
            Some(ALL_ACTIONS[v as usize])
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::BasicSynthesis => "BasicSynthesis",
            Self::CarefulSynthesis => "CarefulSynthesis",
            Self::RapidSynthesis => "RapidSynthesis",
            Self::Groundwork => "Groundwork",
            Self::PrudentSynthesis => "PrudentSynthesis",
            Self::IntensiveSynthesis => "IntensiveSynthesis",
            Self::BasicTouch => "BasicTouch",
            Self::StandardTouch => "StandardTouch",
            Self::AdvancedTouch => "AdvancedTouch",
            Self::HastyTouch => "HastyTouch",
            Self::DaringTouch => "DaringTouch",
            Self::ByregotsBlessing => "ByregotsBlessing",
            Self::PreciseTouch => "PreciseTouch",
            Self::PrudentTouch => "PrudentTouch",
            Self::PreparatoryTouch => "PreparatoryTouch",
            Self::TrainedFinesse => "TrainedFinesse",
            Self::RefinedTouch => "RefinedTouch",
            Self::DelicateSynthesis => "DelicateSynthesis",
            Self::MuscleMemory => "MuscleMemory",
            Self::Reflect => "Reflect",
            Self::MastersMend => "MastersMend",
            Self::ImmaculateMend => "ImmaculateMend",
            Self::Manipulation => "Manipulation",
            Self::TricksOfTheTrade => "TricksOfTheTrade",
            Self::WasteNot => "WasteNot",
            Self::WasteNot2 => "WasteNotII",
            Self::Veneration => "Veneration",
            Self::Innovation => "Innovation",
            Self::GreatStrides => "GreatStrides",
            Self::FinalAppraisal => "FinalAppraisal",
            Self::TrainedPerfection => "TrainedPerfection",
            Self::Observe => "Observe",
            Self::HeartAndSoul => "HeartAndSoul",
            Self::CarefulObservation => "CarefulObservation",
            Self::QuickInnovation => "QuickInnovation",
            Self::StellarSteadyHand => "StellarSteadyHand",
            Self::TrainedEye => "TrainedEye",
            Self::MaterialMiracle => "MaterialMiracle",
        }
    }

    #[inline]
    #[must_use]
    pub const fn level_req(self) -> u8 {
        match self {
            Self::BasicSynthesis => 1,
            Self::CarefulSynthesis => 62,
            Self::RapidSynthesis => 9,
            Self::Groundwork => 72,
            Self::PrudentSynthesis => 88,
            Self::IntensiveSynthesis => 78,
            Self::BasicTouch => 5,
            Self::StandardTouch => 18,
            Self::AdvancedTouch => 68,
            Self::HastyTouch => 9,
            Self::DaringTouch => 96,
            Self::ByregotsBlessing => 50,
            Self::PreciseTouch => 53,
            Self::PrudentTouch => 66,
            Self::PreparatoryTouch => 71,
            Self::TrainedFinesse => 90,
            Self::RefinedTouch => 92,
            Self::DelicateSynthesis => 76,
            Self::MuscleMemory => 54,
            Self::Reflect => 69,
            Self::MastersMend => 7,
            Self::ImmaculateMend => 98,
            Self::Manipulation => 65,
            Self::TricksOfTheTrade => 13,
            Self::WasteNot => 15,
            Self::WasteNot2 => 47,
            Self::Veneration => 15,
            Self::Innovation => 26,
            Self::GreatStrides => 21,
            Self::FinalAppraisal => 42,
            Self::TrainedPerfection => 100,
            Self::Observe => 13,
            Self::HeartAndSoul => 86,
            Self::CarefulObservation => 55,
            Self::QuickInnovation => 96,
            Self::StellarSteadyHand => 90,
            Self::TrainedEye => 80,
            Self::MaterialMiracle => 1,
        }
    }

    #[inline]
    #[must_use]
    pub const fn duration_sec(self) -> u32 {
        match self {
            Self::BasicSynthesis
            | Self::CarefulSynthesis
            | Self::RapidSynthesis
            | Self::Groundwork
            | Self::PrudentSynthesis
            | Self::IntensiveSynthesis
            | Self::BasicTouch
            | Self::StandardTouch
            | Self::AdvancedTouch
            | Self::HastyTouch
            | Self::DaringTouch
            | Self::ByregotsBlessing
            | Self::PreciseTouch
            | Self::PrudentTouch
            | Self::PreparatoryTouch
            | Self::TrainedFinesse
            | Self::RefinedTouch
            | Self::DelicateSynthesis
            | Self::MuscleMemory
            | Self::Reflect
            | Self::TrainedEye => 3,
            _ => 2,
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_zero_step(self) -> bool {
        matches!(
            self,
            Self::FinalAppraisal
                | Self::HeartAndSoul
                | Self::CarefulObservation
                | Self::QuickInnovation
        )
    }

    #[inline]
    #[must_use]
    pub const fn no_condition_roll(self) -> bool {
        matches!(
            self,
            Self::FinalAppraisal | Self::HeartAndSoul | Self::QuickInnovation
        )
    }

    #[inline]
    #[must_use]
    pub const fn skips_buff_ticks(self) -> bool {
        matches!(
            self,
            Self::FinalAppraisal
                | Self::HeartAndSoul
                | Self::CarefulObservation
                | Self::QuickInnovation
        )
    }

    #[inline]
    #[must_use]
    pub const fn skips_on_fail(self) -> bool {
        matches!(
            self,
            Self::Reflect
                | Self::MastersMend
                | Self::ImmaculateMend
                | Self::Manipulation
                | Self::TricksOfTheTrade
                | Self::WasteNot
                | Self::WasteNot2
                | Self::Veneration
                | Self::Innovation
                | Self::GreatStrides
                | Self::FinalAppraisal
                | Self::TrainedPerfection
                | Self::Observe
                | Self::HeartAndSoul
                | Self::CarefulObservation
                | Self::QuickInnovation
                | Self::StellarSteadyHand
                | Self::TrainedEye
        )
    }

    #[inline]
    #[must_use]
    pub const fn is_progress(self) -> bool {
        matches!(
            self,
            Self::BasicSynthesis
                | Self::CarefulSynthesis
                | Self::RapidSynthesis
                | Self::Groundwork
                | Self::PrudentSynthesis
                | Self::IntensiveSynthesis
                | Self::MuscleMemory
        )
    }

    #[inline]
    #[must_use]
    pub const fn is_quality(self) -> bool {
        matches!(
            self,
            Self::BasicTouch
                | Self::StandardTouch
                | Self::AdvancedTouch
                | Self::HastyTouch
                | Self::DaringTouch
                | Self::ByregotsBlessing
                | Self::PreciseTouch
                | Self::PrudentTouch
                | Self::PreparatoryTouch
                | Self::TrainedFinesse
                | Self::RefinedTouch
                | Self::Reflect
        )
    }

    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return None;
        }
        match trimmed {
            "WasteNot2" => return Some(Self::WasteNot2),
            "MasterMend" => return Some(Self::MastersMend),
            _ => {}
        }
        for a in ALL_ACTIONS {
            if a.name() == trimmed {
                return Some(a);
            }
        }
        let norm: String = trimmed
            .chars()
            .filter(|c| *c != '_' && *c != ' ')
            .flat_map(char::to_lowercase)
            .collect();
        match norm.as_str() {
            "wastenot2" | "wastenotii" => Some(Self::WasteNot2),
            "mastermend" | "mastersmend" => Some(Self::MastersMend),
            "byregotsblessing" => Some(Self::ByregotsBlessing),
            "tricksofthetrade" => Some(Self::TricksOfTheTrade),
            "heartandsoul" => Some(Self::HeartAndSoul),
            "carefulobservation" | "carefulobs" => Some(Self::CarefulObservation),
            "quickinnovation" => Some(Self::QuickInnovation),
            "stellarsteadyhand" => Some(Self::StellarSteadyHand),
            "materialmiracle" => Some(Self::MaterialMiracle),
            _ => ALL_ACTIONS.into_iter().find(|a| {
                let an: String = a.name().chars().flat_map(char::to_lowercase).collect();
                an == norm
            }),
        }
    }
}

#[must_use]
pub const fn level_table(level: u32) -> u32 {
    match level {
        0..=50 => level,
        51 => 120,
        52 => 125,
        53 => 130,
        54 => 133,
        55 => 136,
        56 => 139,
        57 => 142,
        58 => 145,
        59 => 148,
        60 => 150,
        61 => 260,
        62 => 265,
        63 => 270,
        64 => 273,
        65 => 276,
        66 => 279,
        67 => 282,
        68 => 285,
        69 => 288,
        70 => 290,
        71 => 390,
        72 => 395,
        73 => 400,
        74 => 403,
        75 => 406,
        76 => 409,
        77 => 412,
        78 => 415,
        79 => 418,
        80 => 420,
        81 => 517,
        82 => 520,
        83 => 525,
        84 => 530,
        85 => 535,
        86 => 540,
        87 => 545,
        88 => 550,
        89 => 555,
        90 => 560,
        91 => 650,
        92 => 653,
        93 => 656,
        94 => 660,
        95 => 665,
        96 => 670,
        97 => 675,
        98 => 680,
        99 => 685,
        100 => 690,
        _ => level,
    }
}

pub const HQ_TABLE: [u8; 101] = [
    1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8,
    8, 9, 9, 9, 10, 10, 10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15, 16, 16,
    17, 17, 17, 18, 18, 18, 19, 19, 20, 20, 21, 22, 23, 24, 26, 28, 31, 34, 38, 42, 47, 52, 58,
    64, 68, 71, 74, 76, 78, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 94, 96, 98, 100,
];
