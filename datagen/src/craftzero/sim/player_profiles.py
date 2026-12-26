from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from craftzero.sim.constants import Condition
from craftzero.sim.recipe import RecipeSpec


@dataclass(frozen=True, slots=True)
class StatBuffSpec:
    cms_pct: float = 0.0
    cms_cap: int = 0
    ctrl_pct: float = 0.0
    ctrl_cap: int = 0
    cp_pct: float = 0.0
    cp_cap: int = 0

    def bonus(self, base_cms: int, base_ctrl: int, base_cp: int) -> tuple[int, int, int]:
        d_cms = min(math.floor(base_cms * self.cms_pct), self.cms_cap) if self.cms_pct > 0 else 0
        d_ctrl = (
            min(math.floor(base_ctrl * self.ctrl_pct), self.ctrl_cap) if self.ctrl_pct > 0 else 0
        )
        d_cp = min(math.floor(base_cp * self.cp_pct), self.cp_cap) if self.cp_pct > 0 else 0
        return d_cms, d_ctrl, d_cp


CASUAL_NO_OVERMELD_TIERS: tuple[str, ...] = ("unmelded", "scrip", "safe_slots")


def infer_profile_tier(profile_id: str, explicit_tier: str = "") -> str:
    """Resolve a profile's melding tier from explicit config or its id suffix."""
    tier = explicit_tier.strip().lower()
    if tier:
        return tier
    pid = profile_id.lower()
    if "safe_slots" in pid:
        return "safe_slots"
    if "scrip" in pid:
        return "scrip"
    if "unmelded" in pid:
        return "unmelded"
    if "extreme" in pid:
        return "extreme"
    if "bis" in pid:
        return "bis"
    if "mid" in pid:
        return "mid"
    if "budget" in pid:
        return "budget"
    return "unknown"


@dataclass(frozen=True, slots=True)
class BaseGearProfile:
    id: str
    patch: str
    cms: int
    ctrl: int
    cp: int
    weight: float
    tier: str = ""
    label: str = ""


_CONSUMABLE_LABELS: dict[str, str] = {
    "none": "裸",
    "allipebre_only": "食物",
    "allipebre_cunning": "食药",
    "rroneek_only": "食物(犎牛)",
    "rroneek_cunning": "食药(犎牛)",
    "ceviche_cunning": "食药(腌鱼)",
}


def format_consumable_label(consumable_id: str) -> str:
    """Return human-readable Chinese label for a consumable combo id."""
    return _CONSUMABLE_LABELS.get(str(consumable_id), str(consumable_id))


@dataclass(frozen=True, slots=True)
class ConsumableCombo:
    id: str
    meal: str | None
    potion: str | None
    prob: float


def apply_consumables(
    base_cms: int,
    base_ctrl: int,
    base_cp: int,
    meal: StatBuffSpec | None = None,
    potion: StatBuffSpec | None = None,
    *,
    specialist: bool = False,
    specialist_bonus: tuple[int, int, int] = (20, 20, 15),
) -> tuple[int, int, int]:
    """Apply FF14 meal + potion (each relative to bare stats) and optional Specialist bonus."""
    cms = int(base_cms)
    ctrl = int(base_ctrl)
    cp = int(base_cp)
    if specialist:
        cms += specialist_bonus[0]
        ctrl += specialist_bonus[1]
        cp += specialist_bonus[2]
    b_cms = cms
    b_ctrl = ctrl
    b_cp = cp
    if meal is not None:
        dm, dt, dp = meal.bonus(b_cms, b_ctrl, b_cp)
        cms += dm
        ctrl += dt
        cp += dp
    if potion is not None:
        dm, dt, dp = potion.bonus(b_cms, b_ctrl, b_cp)
        cms += dm
        ctrl += dt
        cp += dp
    return cms, ctrl, cp


@dataclass(frozen=True, slots=True)
class PlayerGearProfiles:
    meals: dict[str, StatBuffSpec]
    potions: dict[str, StatBuffSpec]
    specialist_bonus: tuple[int, int, int]
    base_profiles: tuple[BaseGearProfile, ...]
    consumable_combos: tuple[ConsumableCombo, ...]
    cms_rel_jitter: tuple[float, float]
    ctrl_rel_jitter: tuple[float, float]
    cp_abs_jitter: tuple[int, int]
    specialist_prob: float
    regular_sq_ratios: tuple[tuple[float, float], ...]
    expert_sq_ratios: tuple[tuple[float, float], ...]
    cond_dr_prob: float
    cond_dr_mult_range: tuple[float, float]
    cond_dr_min_normal_prob: float

    @classmethod
    def load(cls, path: str | Path = "configs/player_gear_profiles.yaml") -> PlayerGearProfiles:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}

        def _parse_buff(d: dict[str, Any]) -> StatBuffSpec:
            return StatBuffSpec(
                cms_pct=float(d.get("cms_pct", 0.0)),
                cms_cap=int(d.get("cms_cap", 0)),
                ctrl_pct=float(d.get("ctrl_pct", 0.0)),
                ctrl_cap=int(d.get("ctrl_cap", 0)),
                cp_pct=float(d.get("cp_pct", 0.0)),
                cp_cap=int(d.get("cp_cap", 0)),
            )

        meals = {k: _parse_buff(v) for k, v in (raw.get("meals") or {}).items()}
        potions = {k: _parse_buff(v) for k, v in (raw.get("potions") or {}).items()}
        sp_raw = raw.get("specialist_bonus") or {}
        sp_bonus = (int(sp_raw.get("cms", 20)), int(sp_raw.get("ctrl", 20)), int(sp_raw.get("cp", 15)))
        profiles = tuple(
            BaseGearProfile(
                id=str(p["id"]),
                patch=str(p.get("patch", "7.x")),
                cms=int(p["cms"]),
                ctrl=int(p["ctrl"]),
                cp=int(p["cp"]),
                weight=float(p.get("weight", 1.0)),
                tier=infer_profile_tier(str(p["id"]), str(p.get("tier", ""))),
                label=str(p.get("label", p["id"])),
            )
            for p in raw["base_profiles"]
        )
        combos = tuple(
            ConsumableCombo(
                id=str(c["id"]),
                meal=str(c["meal"]) if c.get("meal") else None,
                potion=str(c["potion"]) if c.get("potion") else None,
                prob=float(c.get("prob", 1.0)),
            )
            for c in raw["consumable_combos"]
        )
        pert = raw.get("perturbation") or {}
        cms_j = pert.get("cms_rel_jitter", [-0.04, 0.04])
        ctrl_j = pert.get("ctrl_rel_jitter", [-0.05, 0.05])
        cp_j = pert.get("cp_abs_jitter", [-20, 15])
        sq_raw = raw.get("starting_quality_sampling") or {}
        reg_sq = tuple((float(x["ratio"]), float(x["prob"])) for x in sq_raw.get("regular_recipes", [{"ratio": 0.0, "prob": 1.0}]))
        exp_sq = tuple((float(x["ratio"]), float(x["prob"])) for x in sq_raw.get("expert_recipes", [{"ratio": 0.0, "prob": 1.0}]))
        dr_raw = raw.get("condition_prob_randomization") or {}
        dr_mult = dr_raw.get("mult_range", [0.80, 1.20])
        return cls(
            meals=meals,
            potions=potions,
            specialist_bonus=sp_bonus,
            base_profiles=profiles,
            consumable_combos=combos,
            cms_rel_jitter=(float(cms_j[0]), float(cms_j[1])),
            ctrl_rel_jitter=(float(ctrl_j[0]), float(ctrl_j[1])),
            cp_abs_jitter=(int(cp_j[0]), int(cp_j[1])),
            specialist_prob=float(pert.get("specialist_prob", 0.55)),
            regular_sq_ratios=reg_sq,
            expert_sq_ratios=exp_sq,
            cond_dr_prob=float(dr_raw.get("prob", 0.28)),
            cond_dr_mult_range=(float(dr_mult[0]), float(dr_mult[1])),
            cond_dr_min_normal_prob=float(dr_raw.get("min_normal_prob", 0.05)),
        )


def is_no_overmeld_profile(profile: BaseGearProfile) -> bool:
    """Return True if a profile uses no overmelds (unmelded, scrip, or guaranteed safe slots)."""
    return infer_profile_tier(profile.id, profile.tier) in CASUAL_NO_OVERMELD_TIERS


def is_casual_consumable(combo: ConsumableCombo) -> bool:
    """Return True if a consumable combo uses no potion (none or single meal)."""
    return combo.potion is None


def filter_player_profiles(
    profiles: PlayerGearProfiles,
    *,
    no_overmeld_only: bool = False,
    allowed_tiers: tuple[str, ...] | None = None,
    no_potion_only: bool = False,
) -> PlayerGearProfiles:
    """Return a filtered PlayerGearProfiles view for targeted evaluation or OOD sampling."""
    tier_set = {t.strip().lower() for t in allowed_tiers} if allowed_tiers is not None else None
    base_filtered = tuple(
        p
        for p in profiles.base_profiles
        if (not no_overmeld_only or is_no_overmeld_profile(p))
        and (tier_set is None or infer_profile_tier(p.id, p.tier) in tier_set)
    )
    if not base_filtered:
        raise ValueError("Filtered player gear profiles produced an empty base_profiles list")

    combo_filtered = tuple(
        c for c in profiles.consumable_combos if (not no_potion_only or is_casual_consumable(c))
    )
    if not combo_filtered:
        raise ValueError("Filtered player gear profiles produced an empty consumable_combos list")

    return replace(
        profiles,
        base_profiles=base_filtered,
        consumable_combos=combo_filtered,
    )


def casual_no_overmeld_weight_share(profiles: PlayerGearProfiles) -> float:
    """Return total weight share of unmelded + scrip + safe_slots profiles."""
    total = sum(p.weight for p in profiles.base_profiles)
    if total <= 0.0:
        return 0.0
    casual = sum(p.weight for p in profiles.base_profiles if is_no_overmeld_profile(p))
    return float(casual / total)


def casual_consumable_prob_share(profiles: PlayerGearProfiles) -> float:
    """Return total probability share of potion-free consumable combos (none or single meal)."""
    total = sum(c.prob for c in profiles.consumable_combos)
    if total <= 0.0:
        return 0.0
    casual = sum(c.prob for c in profiles.consumable_combos if is_casual_consumable(c))
    return float(casual / total)


def perturb_condition_probs(
    spec: RecipeSpec,
    rng: np.random.Generator,
    *,
    mult_range: tuple[float, float] = (0.80, 1.20),
    min_normal_prob: float = 0.05,
) -> RecipeSpec:
    """Multiply active non-Normal condition probabilities independently and renormalize.

    Preserves disallowed conditions (0.0) and Condition.POOR (0.0).
    """
    probs = list(float(p) for p in spec.condition_probs)
    norm_idx = int(Condition.NORMAL)
    orig_norm = probs[norm_idx]
    lo, hi = float(mult_range[0]), float(mult_range[1])

    non_norm_sum = 0.0
    for i, p in enumerate(probs):
        if i == norm_idx or p <= 0.0:
            continue
        probs[i] = p * float(rng.uniform(lo, hi))
        non_norm_sum += probs[i]

    if non_norm_sum <= 0.0:
        return spec

    if orig_norm > 0.0:
        max_non_norm = max(0.0, 1.0 - float(min_normal_prob))
        if non_norm_sum > max_non_norm:
            scale = max_non_norm / non_norm_sum
            non_norm_sum = 0.0
            for i in range(len(probs)):
                if i != norm_idx and probs[i] > 0.0:
                    probs[i] *= scale
                    non_norm_sum += probs[i]
        probs[norm_idx] = max(0.0, 1.0 - non_norm_sum)
    else:
        for i in range(len(probs)):
            if probs[i] > 0.0:
                probs[i] /= non_norm_sum
        probs[norm_idx] = 0.0

    return replace(spec, condition_probs=tuple(probs))
