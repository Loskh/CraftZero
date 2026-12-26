from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from craftzero.sim.constants import Action
from craftzero.sim.recipe import SimContext, hq_percent_from_quality
from craftzero.sim.rules import chance_outcomes, legal_action_mask, sample_step
from craftzero.sim.state import SimState


class RewardFn(Protocol):
    def __call__(self, state: SimState, ctx: SimContext) -> float: ...


@dataclass(frozen=True, slots=True)
class TargetRewardFn:
    """Binary target-quality reward with small step penalty: 1 - λ * steps if completed and quality >= target_quality else 0."""

    step_penalty: float = 1e-3

    def __call__(self, state: SimState, ctx: SimContext) -> float:
        if not state.is_completed(ctx):
            return 0.0
        if state.quality < ctx.target_quality:
            return 0.0
        return max(0.0, 1.0 - self.step_penalty * state.step)


def hq_percent(state: SimState, ctx: SimContext) -> int:
    return hq_percent_from_quality(state.quality, ctx.recipe.quality)


class CraftingEnv:
    """Stateful wrapper around immutable SimState for rollouts & evaluation."""

    def __init__(
        self,
        ctx: SimContext,
        reward_fn: RewardFn | None = None,
        prune_noop: bool = True,
    ) -> None:
        self.ctx = ctx
        self.reward_fn: RewardFn = reward_fn or TargetRewardFn()
        self.prune_noop = prune_noop
        self.state = SimState.initial(ctx)

    def reset(self, starting_quality: int | None = None) -> SimState:
        self.state = SimState.initial(self.ctx, starting_quality=starting_quality)
        return self.state

    def legal_mask(self) -> np.ndarray:
        return legal_action_mask(self.state, self.ctx, prune_noop=self.prune_noop)

    def chance_outcomes(self, action: Action) -> list[tuple[float, SimState]]:
        return chance_outcomes(self.state, self.ctx, action)

    def step(self, action: Action, rng: np.random.Generator) -> tuple[SimState, float, bool, dict]:
        next_state, succeeded = sample_step(self.state, self.ctx, action, rng)
        self.state = next_state
        done = self.state.is_terminal(self.ctx) or self.state.step >= self.ctx.max_steps
        reward = self.reward_fn(self.state, self.ctx) if done else 0.0
        info = {
            "succeeded": succeeded,
            "completed": self.state.is_completed(self.ctx),
            "quality_ratio": min(self.state.quality / max(self.ctx.recipe.quality, 1), 1.0),
            "hq_percent": hq_percent(self.state, self.ctx),
        }
        return self.state, reward, done, info
