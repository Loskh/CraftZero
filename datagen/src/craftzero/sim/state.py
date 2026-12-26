from dataclasses import dataclass

from craftzero.sim.constants import ComboState, Condition
from craftzero.sim.recipe import SimContext


@dataclass(frozen=True, slots=True)
class SimState:
    """Immutable, hashable, flat-field simulation state aligned for future Rust Copy porting."""

    step: int = 0
    progress: int = 0
    quality: int = 0
    durability: int = 70
    cp: int = 600
    condition: int = int(Condition.NORMAL)

    # Buffs & stacks
    inner_quiet: int = 0
    muscle_memory: int = 0
    waste_not: int = 0
    veneration: int = 0
    innovation: int = 0
    great_strides: int = 0
    manipulation: int = 0
    final_appraisal: int = 0
    stellar_steady_hand: int = 0

    # Flags & mission/specialist charges
    trained_perfection_active: bool = False
    trained_perfection_used: bool = False
    heart_and_soul_active: bool = False
    heart_and_soul_used: bool = False
    quick_innovation_used: bool = False
    careful_obs_used: int = 0
    stellar_steady_hand_charges: int = 0
    expedience_active: bool = False
    combo: int = int(ComboState.NONE)
    material_miracle_available: bool = False
    material_miracle_remaining_seconds: float = 0.

    def __post_init__(self):
        seconds = self.material_miracle_remaining_seconds
        if not 0 <= seconds <= 45 or (seconds and self.material_miracle_available):
            raise ValueError("Inconsistent Material Miracle state")

    @classmethod
    def initial(cls, ctx: SimContext, starting_quality: int | None = None) -> "SimState":
        sq = ctx.starting_quality if starting_quality is None else starting_quality
        return cls(
            step=0,
            progress=0,
            quality=sq,
            durability=ctx.recipe.durability,
            cp=ctx.stats.cp,
            condition=int(Condition.NORMAL),
            stellar_steady_hand_charges=ctx.recipe.stellar_steady_hand_charges,
        )

    def is_completed(self, ctx: SimContext) -> bool:
        return self.progress >= ctx.recipe.progress

    def is_failed(self, ctx: SimContext) -> bool:
        return self.durability <= 0 and self.progress < ctx.recipe.progress

    def is_terminal(self, ctx: SimContext) -> bool:
        return self.progress >= ctx.recipe.progress or self.durability <= 0
