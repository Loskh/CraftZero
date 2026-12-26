from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from craftzero.raphael.conditions_data import supports_adversarial
from craftzero.raphael.midstate_solver import (
    MidstateSolution,
    MidstateSolverHandle,
    MidstateSolverPool,
    _with_normal_condition,
)
from craftzero.search.finish_solver import FinishSolver
from craftzero.sim.constants import ACTION_DURATION_SEC, Action
from craftzero.sim.recipe import SimContext
from craftzero.sim.rules import (
    _ZERO_STEP_ACTIONS,
    action_success_rate,
    apply_action_outcome,
    is_action_legal,
    legal_action_mask,
)
from craftzero.sim.state import SimState


def action_time_cost(action: Action) -> int:
    """Action duration in seconds matching raphael-sim/src/actions.rs."""
    return ACTION_DURATION_SEC[action]


def count_game_steps(actions: Sequence[Action]) -> int:
    """Count game steps (excluding 0-step skills) matching SimState.step."""
    return sum(1 for a in actions if a not in _ZERO_STEP_ACTIONS)


def _scenario_ctx_key(ctx: SimContext) -> tuple:
    r = ctx.recipe
    s = ctx.stats
    return (
        s.craftsmanship,
        s.control,
        s.cp,
        s.level,
        s.specialist,
        s.delineations,
        r.recipe_id,
        r.progress,
        r.quality,
        r.durability,
        ctx.base_progress,
        ctx.base_quality,
        r.job_level,
        r.is_expert,
        r.conditions_flag,
        r.condition_version,
        r.condition_probs,
        r.force_normal,
        ctx.decision_delay,
        s.manipulation,
        s.splendorous_buff,
        r.stellar_steady_hand_charges,
        ctx.target_quality,
        ctx.max_steps,
    )


def _solver_state_key(state: SimState, guard: int, max_steps: int) -> tuple:
    """Hashable state key for cross-seed continuation cache."""
    step_bucket = state.step if state.step >= max_steps - 25 else (0 if state.step == 0 else -1)
    return (
        step_bucket,
        state.progress,
        state.quality,
        state.durability,
        state.cp,
        state.inner_quiet,
        state.muscle_memory,
        state.waste_not,
        state.veneration,
        state.innovation,
        state.great_strides,
        state.manipulation,
        state.final_appraisal,
        state.stellar_steady_hand,
        state.stellar_steady_hand_charges,
        state.trained_perfection_active,
        state.trained_perfection_used,
        state.heart_and_soul_active,
        state.heart_and_soul_used,
        state.quick_innovation_used,
        state.careful_obs_used,
        state.expedience_active,
        state.combo,
        state.material_miracle_available,
        state.material_miracle_remaining_seconds,
        guard,
    )


@dataclass(frozen=True, slots=True)
class MPCConfig:
    threads: int = 4
    midstate_timeout_ms: int = 1000
    midstate_max_nodes: int = 200_000
    use_adversarial: bool = False
    max_adv_ssh_charges: int = 1
    use_finish_solver: bool = True
    max_cache_entries: int = 100_000
    pool_max_handles: int = 2


def _is_action_safe_with_handle(
    handle_norm: MidstateSolverHandle | None,
    finish_solver: FinishSolver | None,
    ctx: SimContext,
    state: SimState,
    action: Action,
) -> bool:
    """Exact progress-completion safety check supporting heart_and_soul_active & Primed buffs."""
    succ_rate = action_success_rate(state, action)
    branches = (True,) if succ_rate >= 100 else ((False,) if succ_rate <= 0 else (True, False))
    for succeeded in branches:
        nxt = apply_action_outcome(state, ctx, action, succeeded)
        if nxt.is_completed(ctx):
            continue
        if nxt.durability <= 0 or nxt.step >= ctx.max_steps:
            return False
        if handle_norm is not None:
            if not handle_norm.can_finish(nxt):
                return False
        elif finish_solver is not None:
            if not finish_solver.can_finish(nxt):
                return False
    return True


def _safe_mask_with_handle(
    handle_norm: MidstateSolverHandle | None,
    finish_solver: FinishSolver | None,
    ctx: SimContext,
    state: SimState,
    legal_m: np.ndarray,
) -> tuple[np.ndarray, bool]:
    if not legal_m.any():
        return legal_m.copy(), False
    if handle_norm is None:
        if finish_solver is not None:
            return finish_solver.safe_action_mask(state, legal_mask=legal_m)
        return legal_m.copy(), True
    if not state.heart_and_soul_active and state.stellar_steady_hand <= 3 and finish_solver is not None:
        safe_m, has_safe = finish_solver.safe_action_mask(state, legal_mask=legal_m)
        if ctx.stats.specialist and not state.heart_and_soul_used:
            blocked = legal_m & (~safe_m)
            for idx in np.flatnonzero(blocked):
                if _is_action_safe_with_handle(handle_norm, finish_solver, ctx, state, Action(int(idx))):
                    safe_m[int(idx)] = True
            if safe_m.any():
                return safe_m, True
        return safe_m, has_safe
    safe_m = np.zeros_like(legal_m)
    for idx in np.flatnonzero(legal_m):
        if _is_action_safe_with_handle(handle_norm, finish_solver, ctx, state, Action(int(idx))):
            safe_m[int(idx)] = True
    if safe_m.any():
        return safe_m, True
    return legal_m.copy(), False


@dataclass(slots=True)
class _InterruptedBound:
    min_quality: int
    max_steps: int
    allow_non_max: bool
    max_nodes: int
    timeout_ms: int


@dataclass(slots=True)
class _NoTargetBound:
    max_steps: int
    max_duration: int
    strict_better: bool


@dataclass(slots=True)
class _CacheEntry:
    optimal_sol: MidstateSolution | None = None
    no_target_max_steps: int = -1
    no_sol_min_quality: int = 10**9
    no_target_strict_bounds: list[_NoTargetBound] = field(default_factory=list)
    interrupted_bounds: list[_InterruptedBound] = field(default_factory=list)


class _ContinuationCache:
    """Sound cross-seed cache for MidstateSolverHandle.solve_from results."""

    def __init__(self, target_quality: int, max_entries: int = 100_000) -> None:
        self.target_quality = target_quality
        self.max_entries = max(1, max_entries)
        self._data: dict[tuple, _CacheEntry] = {}

    def clear(self) -> None:
        self._data.clear()

    def __len__(self) -> int:
        return len(self._data)

    @staticmethod
    def _no_sol() -> MidstateSolution:
        return MidstateSolution(
            solved=False,
            actions=(),
            final_quality=0,
            capped_quality=0,
            steps=0,
            duration=0,
            optimal=True,
            solve_ms=0.0,
            inserted_nodes=0,
            processed_nodes=0,
            status="no_solution",
            error="NoSolution",
        )

    @staticmethod
    def _interrupted_sol() -> MidstateSolution:
        return MidstateSolution(
            solved=False,
            actions=(),
            final_quality=0,
            capped_quality=0,
            steps=0,
            duration=0,
            optimal=False,
            solve_ms=0.0,
            inserted_nodes=0,
            processed_nodes=0,
            status="interrupted",
            error="Interrupted",
        )

    @staticmethod
    def _satisfies(
        sol: MidstateSolution,
        *,
        min_quality: int,
        max_steps: int,
        max_duration: int,
        strict_better: bool,
        allow_non_max: bool,
        target_quality: int,
    ) -> bool:
        if not sol.solved:
            return False
        if not allow_non_max and sol.capped_quality < target_quality:
            return False
        if sol.capped_quality > min_quality:
            return True
        if sol.capped_quality < min_quality:
            return False
        if sol.steps < max_steps:
            return True
        if sol.steps > max_steps:
            return False
        if sol.duration < max_duration:
            return True
        if sol.duration > max_duration:
            return False
        return not strict_better

    def lookup(
        self,
        key: tuple,
        *,
        min_quality: int,
        max_steps: int,
        max_duration: int,
        strict_better: bool,
        allow_non_max: bool,
        max_nodes: int,
        timeout_ms: int,
    ) -> MidstateSolution | None:
        entry = self._data.get(key)
        if entry is None:
            return None
        opt = entry.optimal_sol
        if opt is not None:
            if opt.solved and self._satisfies(
                opt,
                min_quality=min_quality,
                max_steps=max_steps,
                max_duration=max_duration,
                strict_better=strict_better,
                allow_non_max=allow_non_max,
                target_quality=self.target_quality,
            ):
                return opt
            return self._no_sol()
        if min_quality >= entry.no_sol_min_quality:
            return self._no_sol()
        if min_quality >= self.target_quality:
            if max_steps <= entry.no_target_max_steps:
                return self._no_sol()
            for nb in entry.no_target_strict_bounds:
                if max_steps < nb.max_steps:
                    return self._no_sol()
                if max_steps == nb.max_steps:
                    if max_duration < nb.max_duration:
                        return self._no_sol()
                    if max_duration == nb.max_duration and (strict_better or not nb.strict_better):
                        return self._no_sol()
        for ib in entry.interrupted_bounds:
            if (
                ib.min_quality <= min_quality
                and ib.max_steps >= max_steps
                and (ib.allow_non_max or not allow_non_max)
                and (ib.max_nodes == 0 or (max_nodes > 0 and ib.max_nodes >= max_nodes))
                and (ib.timeout_ms == 0 or (timeout_ms > 0 and ib.timeout_ms >= timeout_ms))
            ):
                return self._interrupted_sol()
        return None

    def store(
        self,
        key: tuple,
        sol: MidstateSolution,
        *,
        min_quality: int,
        max_steps: int,
        max_duration: int,
        strict_better: bool,
        allow_non_max: bool,
        max_nodes: int,
        timeout_ms: int,
    ) -> None:
        if len(self._data) >= self.max_entries and key not in self._data:
            self._data.clear()
        entry = self._data.get(key)
        if entry is None:
            entry = _CacheEntry()
            self._data[key] = entry
        if sol.solved and sol.optimal:
            if sol.capped_quality >= self.target_quality or (
                min_quality == 0 and max_steps >= 255 and allow_non_max
            ):
                entry.optimal_sol = sol
        elif sol.status == "no_solution":
            if max_steps >= 255 and allow_non_max and min_quality < entry.no_sol_min_quality:
                entry.no_sol_min_quality = min_quality
            if min_quality == 0 and max_steps >= 255 and allow_non_max:
                entry.optimal_sol = sol
            elif min_quality >= self.target_quality:
                if not strict_better and max_duration >= 255:
                    if max_steps > entry.no_target_max_steps:
                        entry.no_target_max_steps = max_steps
                else:
                    if max_steps > 0 and max_steps - 1 > entry.no_target_max_steps:
                        entry.no_target_max_steps = max_steps - 1
                    new_nb = _NoTargetBound(
                        max_steps=max_steps,
                        max_duration=max_duration,
                        strict_better=strict_better,
                    )
                    if len(entry.no_target_strict_bounds) < 4:
                        entry.no_target_strict_bounds.append(new_nb)
        elif sol.status == "interrupted":
            new_b = _InterruptedBound(
                min_quality=min_quality,
                max_steps=max_steps,
                allow_non_max=allow_non_max,
                max_nodes=max_nodes,
                timeout_ms=timeout_ms,
            )
            if len(entry.interrupted_bounds) < 4:
                entry.interrupted_bounds.append(new_b)


class MidstateContinuationOracle:
    """Reusable deterministic solver & safety-mask oracle for CraftZero V4.1+."""

    def __init__(self, config: MPCConfig | None = None) -> None:
        self.cfg = config or MPCConfig()
        self._pool = MidstateSolverPool(
            max_handles=self.cfg.pool_max_handles,
            threads_per_handle=self.cfg.threads,
        )
        self.ctx: SimContext | None = None
        self._ctx_key: tuple | None = None
        self.finish_solver: FinishSolver | None = None
        self.handle_norm: MidstateSolverHandle | None = None
        self.handle_adv: MidstateSolverHandle | None = None
        self.adv_eligible: bool = False
        self.adv_unavailable: bool = False
        self._cache_norm: _ContinuationCache | None = None
        self._cache_adv: _ContinuationCache | None = None

    def __enter__(self) -> MidstateContinuationOracle:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        self.release_scenario()
        self._pool.close_all()

    def release_scenario(self, ctx: SimContext | None = None) -> None:
        if ctx is not None and self._ctx_key is not None and _scenario_ctx_key(ctx) != self._ctx_key:
            return
        self.handle_norm = None
        self.handle_adv = None
        self.finish_solver = None
        self._cache_norm = None
        self._cache_adv = None
        self.ctx = None
        self._ctx_key = None
        self.adv_eligible = False
        self.adv_unavailable = False
        self._pool.close_all()

    def prepare_scenario(self, ctx: SimContext) -> None:
        ckey = _scenario_ctx_key(ctx)
        if self._ctx_key == ckey and self.handle_norm is not None:
            return
        self.release_scenario()
        self.ctx = ctx
        self._ctx_key = ckey
        self.finish_solver = FinishSolver(ctx) if self.cfg.use_finish_solver else None
        self.handle_norm = self._pool.get_or_create(
            ctx,
            adversarial=False,
            backload_progress=False,
            allow_non_max_quality=True,
        )
        self.handle_adv = None
        self.adv_unavailable = False
        self.adv_eligible = bool(
            self.cfg.use_adversarial
            and supports_adversarial(ctx.recipe)
            and ctx.recipe.stellar_steady_hand_charges <= self.cfg.max_adv_ssh_charges
        )
        self._cache_norm = _ContinuationCache(ctx.target_quality, self.cfg.max_cache_entries)
        self._cache_adv = _ContinuationCache(ctx.target_quality, self.cfg.max_cache_entries)

    def reset_normal_scenario(self, ctx: SimContext) -> None:
        previous = self.ctx
        if self.cfg.use_adversarial or previous is None or self.handle_norm is None:
            raise ValueError("Expected a prepared normal-only oracle")
        allowed = replace(
            previous,
            starting_quality=ctx.starting_quality,
            active_conditions=ctx.active_conditions,
            recipe=replace(previous.recipe, condition_probs=ctx.recipe.condition_probs),
        )
        if allowed != ctx:
            raise ValueError("Incompatible solver table")
        self.ctx = ctx
        self._ctx_key = _scenario_ctx_key(ctx)
        self.finish_solver = FinishSolver(ctx) if self.cfg.use_finish_solver else None
        self._cache_norm = _ContinuationCache(ctx.target_quality, self.cfg.max_cache_entries)
        self._cache_adv = _ContinuationCache(ctx.target_quality, self.cfg.max_cache_entries)

    def can_finish(self, state: SimState) -> bool:
        assert self.handle_norm is not None
        return self.handle_norm.can_finish(state)

    def is_action_safe(self, state: SimState, action: Action) -> bool:
        assert self.ctx is not None
        if not is_action_legal(state, self.ctx, action, prune_noop=False):
            return False
        if action_success_rate(state, action) < 100:
            return False
        if self.cfg.use_finish_solver and (self.handle_norm is not None or self.finish_solver is not None):
            return _is_action_safe_with_handle(
                self.handle_norm, self.finish_solver, self.ctx, state, action
            )
        return True

    def safe_action_mask(
        self,
        state: SimState,
        *,
        prune_noop: bool = True,
        legal_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, bool]:
        assert self.ctx is not None
        legal_m = (
            legal_mask
            if legal_mask is not None
            else legal_action_mask(state, self.ctx, prune_noop=prune_noop)
        )
        return _safe_mask_with_handle(self.handle_norm, self.finish_solver, self.ctx, state, legal_m)

    def quality_upper_bound(self, state: SimState) -> int:
        assert self.ctx is not None and self.handle_norm is not None
        if state.quality >= self.ctx.target_quality:
            return self.ctx.target_quality
        return self.handle_norm.quality_upper_bound(state)

    def step_lower_bound(self, state: SimState, *, allow_extend: bool = False) -> int:
        assert self.handle_norm is not None
        return self.handle_norm.step_lower_bound(state, allow_extend=allow_extend)

    def solve_continuation(
        self,
        state: SimState,
        *,
        min_quality: int = 0,
        max_steps: int = 255,
        max_duration: int = 255,
        strict_better: bool = False,
        allow_non_max: bool = True,
        max_nodes: int = 0,
        timeout_ms: int = 0,
    ) -> tuple[MidstateSolution, bool, bool]:
        assert self.ctx is not None and self.handle_norm is not None and self._cache_norm is not None
        norm_state = _with_normal_condition(state)
        key = _solver_state_key(norm_state, 0, self.ctx.max_steps)
        hit = self._cache_norm.lookup(
            key,
            min_quality=min_quality,
            max_steps=max_steps,
            max_duration=max_duration,
            strict_better=strict_better,
            allow_non_max=allow_non_max,
            max_nodes=max_nodes,
            timeout_ms=timeout_ms,
        )
        if hit is not None:
            return hit, False, True
        sol = self.handle_norm.solve_from(
            norm_state,
            min_quality=min_quality,
            max_steps=max_steps,
            max_duration=max_duration,
            strict_better=strict_better,
            allow_non_max_quality_override=allow_non_max,
            max_nodes=max_nodes,
            timeout_ms=timeout_ms,
        )
        self._cache_norm.store(
            key,
            sol,
            min_quality=min_quality,
            max_steps=max_steps,
            max_duration=max_duration,
            strict_better=strict_better,
            allow_non_max=allow_non_max,
            max_nodes=max_nodes,
            timeout_ms=timeout_ms,
        )
        return sol, True, False
