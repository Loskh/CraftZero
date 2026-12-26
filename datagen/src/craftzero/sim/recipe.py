import math
import struct
from dataclasses import dataclass, replace

from craftzero.sim.constants import HQ_TABLE, LEVEL_TABLE, NUM_CONDITIONS, Condition


def _fround(x: float) -> float:
    """Emulate JavaScript Math.fround (IEEE-754 single-precision float rounding)."""
    return struct.unpack("f", struct.pack("f", x))[0]


def hq_percent_from_quality(quality: int, max_quality: int) -> int:
    """Compute FFXIV HQ probability (%) from current quality and recipe max quality."""
    if max_quality <= 0:
        return 100
    q_pct = min(max(0, quality) / max_quality, 1.0) * 100.0
    if q_pct <= 0.0:
        return 1
    if q_pct >= 100.0:
        return 100
    return HQ_TABLE[math.floor(q_pct)]


def target_quality_for_hq_percent(recipe_quality: int, min_hq_percent: int) -> int:
    """Return the minimum integer quality achieving at least `min_hq_percent` on HQ_TABLE."""
    if recipe_quality <= 0 or min_hq_percent <= 1:
        return 0
    if min_hq_percent >= 100:
        return recipe_quality
    lo = 0
    hi = recipe_quality
    while lo < hi:
        mid = (lo + hi) // 2
        if hq_percent_from_quality(mid, recipe_quality) >= min_hq_percent:
            hi = mid
        else:
            lo = mid + 1
    return lo


def target_quality_for_tier(recipe_quality: int, tier_ratio: float) -> int:
    """Return minimum integer quality achieving a collectable tier ratio (e.g., 0.75 or 1.00)."""
    if recipe_quality <= 0 or tier_ratio <= 0.0:
        return 0
    return max(0, min(recipe_quality, math.ceil(recipe_quality * tier_ratio)))


def compute_base_progress(
    craftsmanship: int,
    crafter_level: int,
    rlvl: int,
    progress_divider: int,
    progress_modifier: int,
) -> int:
    """Compute base 100% progress value matching Teamcraft / FFXIV integer truncation."""
    base_value = (craftsmanship * 10) / progress_divider + 2.0
    if LEVEL_TABLE.get(crafter_level, crafter_level) <= rlvl:
        mod = progress_modifier or 100
        return math.floor(_fround(base_value * mod * _fround(0.01)))
    return math.floor(base_value)


def compute_base_quality(
    control: int,
    crafter_level: int,
    rlvl: int,
    quality_divider: int,
    quality_modifier: int,
) -> int:
    """Compute base 100% quality value matching Teamcraft / FFXIV integer truncation."""
    base_value = (control * 10) / quality_divider + 35.0
    if LEVEL_TABLE.get(crafter_level, crafter_level) <= rlvl:
        mod = quality_modifier or 100
        return math.floor(_fround(base_value * mod * _fround(0.01)))
    return math.floor(base_value)


def default_condition_probs(
    conditions_flag: int,
    is_expert: bool,
    crafter_level: int = 100,
) -> tuple[float, ...]:
    """Compute normalized 11-element condition probabilities matching Teamcraft."""
    good_chance = 0.25 if crafter_level >= 63 else 0.20
    weights = [0.0] * NUM_CONDITIONS
    non_normal_sum = 0.0

    for cond in Condition:
        if cond == Condition.NORMAL:
            continue
        if not (conditions_flag & (1 << int(cond))):
            continue
        if cond == Condition.GOOD:
            rate = 0.12 if is_expert else good_chance
        elif cond == Condition.EXCELLENT:
            rate = 0.0 if is_expert else 0.04
        elif cond == Condition.POOR:
            rate = 0.0
        elif cond == Condition.CENTERED:
            rate = 0.15
        elif cond == Condition.STURDY:
            rate = 0.15
        elif cond == Condition.PLIANT:
            rate = 0.12
        elif cond == Condition.MALLEABLE:
            rate = 0.12
        elif cond == Condition.PRIMED:
            rate = 0.12
        elif cond == Condition.GOOD_OMEN:
            rate = 0.10
        elif cond == Condition.ROBUST:
            rate = 0.10
        else:
            rate = 0.0
        weights[int(cond)] = rate
        non_normal_sum += rate

    weights[int(Condition.NORMAL)] = max(0.0, 1.0 - non_normal_sum)
    total = sum(weights)
    if total <= 0.0:
        weights[int(Condition.NORMAL)] = 1.0
        total = 1.0
    return tuple(w / total for w in weights)


@dataclass(frozen=True, slots=True)
class RecipeSpec:
    """Immutable specification for an FFXIV crafting recipe."""

    name: str
    rlvl: int
    progress: int
    quality: int
    durability: int
    progress_divider: int
    quality_divider: int
    progress_modifier: int
    quality_modifier: int
    conditions_flag: int = 15
    is_expert: bool = False
    condition_probs: tuple[float, ...] = ()
    stellar_steady_hand_charges: int = 0
    job_level: int = 100
    recipe_id: int | None = None
    force_normal: bool = False
    condition_version: str = "legacy"
    condition_source: str = "default"
    condition_samples: int | None = None
    condition_note: str = ""

    def __post_init__(self) -> None:
        if not self.condition_probs:
            probs = default_condition_probs(self.conditions_flag, self.is_expert)
            object.__setattr__(self, "condition_probs", probs)
        else:
            if len(self.condition_probs) != NUM_CONDITIONS:
                raise ValueError(f"condition_probs must have length {NUM_CONDITIONS}")
            if not all(math.isfinite(p) and p >= 0 for p in self.condition_probs):
                raise ValueError("condition probabilities must be finite and nonnegative")
            total = sum(self.condition_probs)
            if total <= 0.0:
                raise ValueError("condition_probs sum must be positive")
            if abs(total - 1.0) > 1e-6:
                object.__setattr__(
                    self, "condition_probs", tuple(p / total for p in self.condition_probs)
                )


@dataclass(frozen=True, slots=True)
class CrafterStats:
    """Crafter stats & specialist configuration."""

    craftsmanship: int
    control: int
    cp: int
    level: int = 100
    specialist: bool = True
    delineations: int = 3
    manipulation: bool = True
    splendorous_buff: bool = False


@dataclass(frozen=True, slots=True)
class SimContext:
    """Precomputed immutable simulation context shared across a search tree."""

    recipe: RecipeSpec
    stats: CrafterStats
    base_progress: int
    base_quality: int
    active_conditions: tuple[tuple[Condition, float], ...]
    max_steps: int = 80
    starting_quality: int = 0
    target_quality: int = 0
    decision_delay: float = 0.4

    @classmethod
    def create(
        cls,
        recipe: RecipeSpec,
        stats: CrafterStats,
        max_steps: int = 80,
        starting_quality: int = 0,
        target_quality: int | None = None,
    ) -> "SimContext":
        base_prog = compute_base_progress(
            stats.craftsmanship,
            stats.level,
            recipe.rlvl,
            recipe.progress_divider,
            recipe.progress_modifier,
        )
        base_qual = compute_base_quality(
            stats.control,
            stats.level,
            recipe.rlvl,
            recipe.quality_divider,
            recipe.quality_modifier,
        )

        # If regular recipe uses default condition_probs, ensure lv<63 Good=20% trait applies.
        cond_probs = recipe.condition_probs
        if not recipe.is_expert and stats.level < 63 and cond_probs == default_condition_probs(
            recipe.conditions_flag, False, 100
        ):
            cond_probs = default_condition_probs(recipe.conditions_flag, False, stats.level)
            recipe = replace(recipe, condition_probs=cond_probs)

        active = tuple(
            (Condition(i), float(p))
            for i, p in enumerate(recipe.condition_probs)
            if p > 1e-9
        )
        sq = max(0, min(starting_quality, recipe.quality))
        tq = recipe.quality if target_quality is None else max(0, min(int(target_quality), recipe.quality))
        return cls(
            recipe=recipe,
            stats=stats,
            base_progress=base_prog,
            base_quality=base_qual,
            active_conditions=active,
            max_steps=max_steps,
            starting_quality=sq,
            target_quality=tq,
        )
