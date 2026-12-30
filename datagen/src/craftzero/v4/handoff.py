"""Strict cross-threshold deterministic MPC handoff with conservative full-branch verification.

Core invariant:
- Never hand off before 100% deterministic reachability to `ctx.target_quality` is verified
  across EVERY reachable condition branch (including Poor, Malleable early-finish, and Primed).
- Zero salvage handoff: inconclusive / below-threshold states immediately return None in O(1).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from craftzero.raphael.conditions_data import has_poor_condition, supports_adversarial
from craftzero.raphael.midstate_solver import MidstateSolverHandle
from craftzero.search.mpc import action_time_cost, count_game_steps
from craftzero.sim.constants import Action, Condition
from craftzero.sim.recipe import SimContext
from craftzero.sim.rules import (
    _NO_CONDITION_ROLL_IN_GAME,
    _ZERO_STEP_ACTIONS,
    action_success_rate,
    apply_action_outcome,
    chance_outcomes,
    is_action_legal,
    legal_action_mask,
    next_condition_dist,
)
from craftzero.sim.state import SimState
from craftzero.v4.verify import goal

_GOOD_COMPRESS_ACTIONS: tuple[Action, ...] = (
    Action.BYREGOTS_BLESSING,
    Action.PRECISE_TOUCH,
    Action.INTENSIVE_SYNTHESIS,
    Action.PREPARATORY_TOUCH,
    Action.TRICKS_OF_THE_TRADE,
    Action.GROUNDWORK,
    Action.DELICATE_SYNTHESIS,
)
_EXCELLENT_COMPRESS_ACTIONS: tuple[Action, ...] = (
    Action.BYREGOTS_BLESSING,
    Action.PRECISE_TOUCH,
    Action.PREPARATORY_TOUCH,
    Action.ADVANCED_TOUCH,
    Action.STANDARD_TOUCH,
    Action.BASIC_TOUCH,
    Action.REFINED_TOUCH,
    Action.INTENSIVE_SYNTHESIS,
    Action.TRICKS_OF_THE_TRADE,
)
_PLIANT_COMPRESS_ACTIONS: tuple[Action, ...] = (
    Action.IMMACULATE_MEND,
    Action.MANIPULATION,
    Action.WASTE_NOT_2,
    Action.MASTERS_MEND,
    Action.PREPARATORY_TOUCH,
    Action.WASTE_NOT,
    Action.GREAT_STRIDES,
    Action.INNOVATION,
    Action.VENERATION,
)
_STURDY_COMPRESS_ACTIONS: tuple[Action, ...] = (
    Action.PREPARATORY_TOUCH,
    Action.GROUNDWORK,
    Action.DELICATE_SYNTHESIS,
    Action.CAREFUL_SYNTHESIS,
    Action.BASIC_SYNTHESIS,
    Action.ADVANCED_TOUCH,
    Action.STANDARD_TOUCH,
    Action.BASIC_TOUCH,
    Action.REFINED_TOUCH,
)
_MALLEABLE_COMPRESS_ACTIONS: tuple[Action, ...] = (
    Action.GROUNDWORK,
    Action.CAREFUL_SYNTHESIS,
    Action.PRUDENT_SYNTHESIS,
    Action.BASIC_SYNTHESIS,
    Action.DELICATE_SYNTHESIS,
    Action.FINAL_APPRAISAL,
)
_PRIMED_COMPRESS_ACTIONS: tuple[Action, ...] = (
    Action.MANIPULATION,
    Action.WASTE_NOT_2,
    Action.WASTE_NOT,
    Action.INNOVATION,
    Action.VENERATION,
    Action.GREAT_STRIDES,
    Action.QUICK_INNOVATION,
    Action.STELLAR_STEADY_HAND,
)
_FAVORABLE_COMPRESS_CANDIDATES: dict[Condition, tuple[Action, ...]] = {
    Condition.GOOD: _GOOD_COMPRESS_ACTIONS,
    Condition.EXCELLENT: _EXCELLENT_COMPRESS_ACTIONS,
    Condition.PLIANT: _PLIANT_COMPRESS_ACTIONS,
    Condition.STURDY: _STURDY_COMPRESS_ACTIONS,
    Condition.ROBUST: _STURDY_COMPRESS_ACTIONS,
    Condition.MALLEABLE: _MALLEABLE_COMPRESS_ACTIONS,
    Condition.PRIMED: _PRIMED_COMPRESS_ACTIONS,
    Condition.GOOD_OMEN: _GOOD_COMPRESS_ACTIONS,
}


def robust_dominated(
    state: SimState,
    ctx: SimContext,
    actions: Sequence[Action],
    *,
    limit: int = 256,
    max_ms: float | None = None,
) -> bool:
    """Sound conservative full-branch verifier for a fixed deterministic suffix.

    Collapses states identical in everything except `(quality, cp, durability)` to their
    componentwise worst-case lower bound `(min quality, min cp, min durability)`, while
    preserving exact durability when `Action.GROUNDWORK` still appears ahead and
    `durability < 20` (where Groundwork's half-efficiency threshold could flip progress).

    Returns True iff EVERY reachable branch completes with `quality >= ctx.target_quality`.
    """
    if not actions:
        return goal(state, ctx)
    deadline = (time.perf_counter() + max_ms / 1000.0) if max_ms is not None else None
    n = len(actions)
    has_gw_after = [False] * (n + 1)
    for i in range(n - 1, -1, -1):
        has_gw_after[i] = has_gw_after[i + 1] or (actions[i] == Action.GROUNDWORK)

    states: list[SimState] = [state]
    for i, act in enumerate(actions):
        if deadline is not None and time.perf_counter() >= deadline:
            return False
        gw_rem = has_gw_after[i + 1]
        todo: dict[tuple[SimState, int], SimState] = {}
        for x in states:
            if goal(x, ctx):
                continue
            if (
                x.step >= ctx.max_steps
                or not is_action_legal(x, ctx, act, prune_noop=False)
                or action_success_rate(x, act) != 100
            ):
                return False
            for _, y in chance_outcomes(x, ctx, act):
                if goal(y, ctx):
                    continue
                if y.is_terminal(ctx):
                    return False
                dur_key = y.durability if (gw_rem and y.durability < 20) else -1
                key = (replace(y, quality=0, cp=0, durability=0), dur_key)
                prev = todo.get(key)
                if prev is None:
                    todo[key] = y
                else:
                    todo[key] = replace(
                        prev,
                        quality=min(prev.quality, y.quality),
                        cp=min(prev.cp, y.cp),
                        durability=min(prev.durability, y.durability),
                    )
                if len(todo) > limit:
                    return False
        states = list(todo.values())
        if not states:
            return True
    return not states


def _seq_cost(actions: Sequence[Action]) -> tuple[int, int, int]:
    """Compare deterministic sequences lexicographically: fewer game steps, actions, duration."""
    gs = count_game_steps(actions)
    ta = len(actions)
    dur = sum(action_time_cost(a) for a in actions)
    return (gs, ta, dur)


def _supports_fast_adv_cert(ctx: SimContext) -> bool:
    return (
        supports_adversarial(ctx.recipe)
        and (not ctx.recipe.force_normal)
        and ctx.recipe.stellar_steady_hand_charges == 0
        and (not ctx.stats.specialist)
    )


def _verify_and_trim(
    state: SimState,
    ctx: SimContext,
    actions: Sequence[Action],
    *,
    limit: int,
    max_ms: float | None,
) -> tuple[Action, ...] | None:
    seq = tuple(actions)
    if not seq:
        return None
    if robust_dominated(state, ctx, seq, limit=limit, max_ms=max_ms):
        return seq
    return None


@dataclass(frozen=True, slots=True)
class HandoffConfig:
    probe_max_slb: int = 12
    probe_max_slb_heavy: int = 8
    probe_timeout_ms: int = 15
    probe_max_nodes: int = 25_000
    probe_verify_limit: int = 128
    probe_verify_max_ms: float | None = 5.0
    probe_timeout_cooldown: int = 4
    probe_reject_cooldown: int = 2
    replan_turn_budget_ms: float | None = 12.0
    replan_timeout_ms: int = 6
    replan_max_nodes: int = 12_000
    replan_verify_limit: int = 128
    async_cert_max_nodes: int = 1_200_000
    async_cert_timeout_ms: int = 2_500
    async_cert_verify_limit: int = 512

    @classmethod
    def for_collection(cls) -> HandoffConfig:
        """Offline decisions use node and verification limits on every host."""
        return cls(
            probe_timeout_ms=0,
            probe_verify_max_ms=None,
            replan_turn_budget_ms=None,
            replan_timeout_ms=0,
        )


class AsyncCertificateProbe:
    """Non-blocking background opening certificate search using an isolated solver handle.

    NEVER shares `oracle.handle_norm` across threads because `cz_solver_solve_from` takes an
    exclusive `RwLock::write()`.
    """

    def __init__(
        self,
        ctx: SimContext,
        oracle: Any,
        cfg: HandoffConfig | None = None,
    ) -> None:
        self.ctx = ctx
        self.cfg = cfg or HandoffConfig()
        self._cancel = threading.Event()
        self.route: tuple[Action, ...] | None = None
        self.done: bool = False
        self._thread: threading.Thread | None = None

        handle = getattr(oracle, "handle_norm", None)
        if not isinstance(handle, MidstateSolverHandle):
            self.done = True
            return
        s0 = SimState.initial(ctx)
        try:
            if not handle.can_finish(s0) or handle.quality_upper_bound(s0) < ctx.target_quality:
                self.done = True
                return
        except Exception:
            self.done = True
            return

        self._thread = threading.Thread(
            target=self._run,
            name="craftzero-async-cert",
            daemon=True,
        )
        self._thread.start()

    def _run(self) -> None:
        try:
            if self._cancel.is_set():
                return
            ctx = self.ctx
            s0 = SimState.initial(ctx)
            use_adv = _supports_fast_adv_cert(ctx)
            with MidstateSolverHandle.create(
                ctx,
                adversarial=use_adv,
                allow_non_max_quality=False,
                threads=1,
            ) as h:
                if self._cancel.is_set():
                    return
                sol = h.solve_from(
                    s0,
                    min_quality=ctx.target_quality,
                    allow_non_max_quality_override=False,
                    max_nodes=self.cfg.async_cert_max_nodes,
                    timeout_ms=self.cfg.async_cert_timeout_ms,
                    adversarial_guard=2 if use_adv else None,
                )
            if (
                not self._cancel.is_set()
                and sol.reaches_target(ctx.target_quality)
                and sol.actions
                and robust_dominated(
                    s0,
                    ctx,
                    sol.actions,
                    limit=self.cfg.async_cert_verify_limit,
                )
            ):
                self.route = tuple(sol.actions)
        except Exception:
            self.route = None
        finally:
            self.done = True

    def cancel(self) -> None:
        self._cancel.set()

    def get_route(self) -> tuple[Action, ...] | None:
        return self.route if self.done else None


def solve_opening_certificate(
    ctx: SimContext,
    oracle: Any,
    cfg: HandoffConfig | None = None,
) -> tuple[Action, ...] | None:
    """Synchronous opening certificate helper for deterministic offline evaluation."""
    hcfg = cfg or HandoffConfig()
    handle = getattr(oracle, "handle_norm", None)
    if not isinstance(handle, MidstateSolverHandle):
        return None
    s0 = SimState.initial(ctx)
    if not handle.can_finish(s0) or handle.quality_upper_bound(s0) < ctx.target_quality:
        return None

    # Use an isolated temporary handle so opening search NEVER mutates oracle.handle_norm's SLB table.
    try:
        with MidstateSolverHandle.create(
            ctx,
            adversarial=False,
            allow_non_max_quality=False,
            threads=1,
        ) as h_norm:
            sol_n = h_norm.solve_from(
                s0,
                min_quality=ctx.target_quality,
                allow_non_max_quality_override=False,
                max_nodes=hcfg.async_cert_max_nodes,
                timeout_ms=hcfg.async_cert_timeout_ms,
            )
        if sol_n.reaches_target(ctx.target_quality) and sol_n.actions:
            verified = _verify_and_trim(
                s0, ctx, sol_n.actions, limit=hcfg.async_cert_verify_limit, max_ms=None
            )
            if verified is not None:
                return verified
    except Exception:
        pass

    # For light non-specialist regular recipes, try an isolated Poor-proof adversarial solve.
    if _supports_fast_adv_cert(ctx):
        try:
            with MidstateSolverHandle.create(
                ctx,
                adversarial=True,
                allow_non_max_quality=False,
                threads=1,
            ) as h_adv:
                sol_a = h_adv.solve_from(
                    s0,
                    min_quality=ctx.target_quality,
                    allow_non_max_quality_override=False,
                    max_nodes=hcfg.async_cert_max_nodes,
                    timeout_ms=hcfg.async_cert_timeout_ms,
                    adversarial_guard=2,
                )
            if sol_a.reaches_target(ctx.target_quality) and sol_a.actions:
                verified_a = _verify_and_trim(
                    s0, ctx, sol_a.actions, limit=hcfg.async_cert_verify_limit, max_ms=None
                )
                if verified_a is not None:
                    return verified_a
        except Exception:
            return None
    return None


def _build_opening_attachment_map(
    ctx: SimContext,
    route: tuple[Action, ...],
    *,
    max_depth: int = 3,
) -> dict[SimState, tuple[Action, ...]]:
    """Precompute reachable states for the first few steps of a verified opening route."""
    states_map: dict[SimState, tuple[Action, ...]] = {}
    s0 = SimState.initial(ctx)
    frontier: list[tuple[SimState, tuple[Action, ...]]] = [(s0, route)]
    for _ in range(max_depth):
        next_frontier: list[tuple[SimState, tuple[Action, ...]]] = []
        for s, seq in frontier:
            if not seq or s.is_terminal(ctx):
                continue
            states_map[s] = seq
            act = seq[0]
            if not is_action_legal(s, ctx, act, prune_noop=False):
                continue
            for _, child in chance_outcomes(s, ctx, act):
                if not child.is_terminal(ctx) and seq[1:]:
                    next_frontier.append((child, seq[1:]))
            if len(states_map) > 512:
                return states_map
        frontier = next_frontier
        if not frontier:
            break
    return states_map


class StrictHandoffController:
    """Per-craft strict lock-win MPC controller.

    - Below `target_quality` or inconclusive -> returns None immediately (neural MCTS runs).
    - Once locked onto a `robust_dominated`-verified suffix:
      - Normal/Centered/Poor: executes next action in ~0ms (zero solver calls).
      - Favorable conditions or Malleable: runs bounded MPC step compression and switches
        ONLY if the shorter continuation ALSO passes `robust_dominated`.
    """

    def __init__(
        self,
        ctx: SimContext,
        oracle: Any,
        evaluator: Any,
        cfg: HandoffConfig | None = None,
        *,
        async_probe: AsyncCertificateProbe | None = None,
        opening_route: tuple[Action, ...] | None = None,
    ) -> None:
        self.ctx = ctx
        self.oracle = oracle
        self.evaluator = evaluator
        self.cfg = cfg or HandoffConfig()
        self.async_probe = async_probe
        self._opening_route: tuple[Action, ...] | None = (
            tuple(opening_route) if opening_route else None
        )
        self._opening_states: dict[SimState, tuple[Action, ...]] | None = None
        if self._opening_route is not None:
            self._opening_states = _build_opening_attachment_map(ctx, self._opening_route)

        self._locked_next: dict[SimState, tuple[Action, ...]] = {}
        self._last_decision: tuple[SimState, tuple[Action, ...]] | None = None
        self._timeout_cooldown: int = 0
        self._reject_cooldown: int = 0
        self._last_probe_quality: int = -1

        # Telemetry
        self.handoff_turns: int = 0
        self.zero_search_turns: int = 0
        self.compressed_turns: int = 0
        self.probe_calls: int = 0
        self.probe_hits: int = 0
        self.fallbacks: int = 0

    def reset(self) -> None:
        self._locked_next.clear()
        self._last_decision = None
        self._timeout_cooldown = 0
        self._reject_cooldown = 0
        self._last_probe_quality = -1

    def stats(self) -> dict[str, int]:
        return {
            "handoff_turns": self.handoff_turns,
            "zero_search_turns": self.zero_search_turns,
            "compressed_turns": self.compressed_turns,
            "probe_calls": self.probe_calls,
            "probe_hits": self.probe_hits,
            "fallbacks": self.fallbacks,
        }

    def _refresh_async_route(self) -> tuple[Action, ...] | None:
        if self._opening_route is None and self.async_probe is not None:
            r = self.async_probe.get_route()
            if r:
                self._opening_route = tuple(r)
                self._opening_states = _build_opening_attachment_map(self.ctx, self._opening_route)
        return self._opening_route

    def _commit_plan(self, state: SimState, seq: tuple[Action, ...]) -> Action:
        chosen = seq[0]
        rem = seq[1:]
        nxt_map: dict[SimState, tuple[Action, ...]] = {}
        if rem:
            for _, child in chance_outcomes(state, self.ctx, chosen):
                if not child.is_terminal(self.ctx):
                    nxt_map[child] = rem
        self._locked_next = nxt_map
        self._last_decision = (state, seq)
        self.handoff_turns += 1
        return chosen

    def _try_compress_step(
        self,
        state: SimState,
        current_seq: tuple[Action, ...],
    ) -> tuple[Action, ...]:
        """Try finding a strictly shorter verified continuation on favorable/Malleable conditions."""
        handle = getattr(self.oracle, "handle_norm", None)
        if not isinstance(handle, MidstateSolverHandle):
            return current_seq
        cond = Condition(state.condition)
        cand_actions = _FAVORABLE_COMPRESS_CANDIDATES.get(cond)
        if not cand_actions:
            return current_seq

        ctx = self.ctx
        tq = ctx.target_quality
        best_seq = current_seq
        best_cost = _seq_cost(current_seq)
        budget = self.cfg.replan_turn_budget_ms
        deadline = time.perf_counter() + budget / 1000.0 if budget is not None else None
        legal_m = legal_action_mask(state, ctx, prune_noop=True)

        no_roll = _NO_CONDITION_ROLL_IN_GAME

        # Direct root re-solve first if current action is not already the best shortcut.
        for act in cand_actions:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            if not legal_m[int(act)] or action_success_rate(state, act) != 100:
                continue
            after = apply_action_outcome(state, ctx, act, True)
            if after.is_completed(ctx):
                if after.quality >= tq:
                    cand = (act,)
                    if _seq_cost(cand) < best_cost:
                        best_seq = cand
                        best_cost = _seq_cost(cand)
                continue
            if after.durability <= 0 or after.step >= ctx.max_steps:
                continue
            if act in no_roll:
                child_state = replace(after, condition=state.condition)
                dist = ((Condition(state.condition), 1.0),)
            else:
                dist = next_condition_dist(
                    state.condition,
                    after,
                    ctx,
                    act,
                    prev_miracle_seconds=state.material_miracle_remaining_seconds,
                )
                # Forced single color (e.g. Excellent->Poor, GoodOmen->Good, Robust->Sturdy)
                if len(dist) == 1:
                    child_state = replace(after, condition=int(dist[0][0]))
                else:
                    child_state = replace(after, condition=int(Condition.NORMAL))

            # Handle forced Excellent->Poor / GoodOmen->Good / Robust->Sturdy deterministically on the solver side.
            query_state = replace(child_state, condition=int(Condition.NORMAL))
            if not handle.can_finish(query_state):
                continue
            if query_state.quality < tq and handle.quality_upper_bound(query_state) < tq:
                continue
            slb = handle.step_lower_bound(query_state, allow_extend=False)
            act_gs = 0 if act in _ZERO_STEP_ACTIONS else 1
            if act_gs + slb >= best_cost[0] and act != best_seq[0]:
                # Cannot strictly beat current game step count.
                continue

            max_steps_allowed = max(1, best_cost[0] - act_gs)
            sol = handle.solve_from(
                query_state,
                min_quality=tq,
                max_steps=min(255, max_steps_allowed),
                allow_non_max_quality_override=False,
                max_nodes=self.cfg.replan_max_nodes,
                timeout_ms=self.cfg.replan_timeout_ms,
            )
            if not sol.reaches_target(tq) or not sol.actions:
                continue
            cand = (act, *sol.actions)
            cand_cost = _seq_cost(cand)
            if cand_cost >= best_cost:
                continue
            if robust_dominated(
                state,
                ctx,
                cand,
                limit=self.cfg.replan_verify_limit,
                max_ms=(
                    None if deadline is None else max(1.0, (deadline - time.perf_counter()) * 1000.0)
                ),
            ):
                best_seq = cand
                best_cost = cand_cost

        if best_seq is not current_seq:
            self.compressed_turns += 1
        return best_seq

    def advise(self, state: SimState) -> Action | None:
        ctx = self.ctx
        if state.is_terminal(ctx) or state.quality >= ctx.target_quality:
            return None
        handle = getattr(self.oracle, "handle_norm", None)
        if not isinstance(handle, MidstateSolverHandle):
            return None

        # 1. Exact duplicate request repeat (0ms).
        if self._last_decision is not None and self._last_decision[0] == state:
            self.zero_search_turns += 1
            return self._last_decision[1][0]

        # 2. Already locked onto a verified suffix.
        locked_seq = self._locked_next.get(state)
        if locked_seq is not None:
            cond = Condition(state.condition)
            if cond not in (Condition.NORMAL, Condition.CENTERED, Condition.POOR) and count_game_steps(locked_seq) >= 2:
                seq = self._try_compress_step(state, locked_seq)
            else:
                seq = locked_seq
                self.zero_search_turns += 1
            return self._commit_plan(state, seq)

        # If we previously had a lock and the observed state did not match any expected child, record fallback.
        if self._locked_next:
            self._locked_next.clear()
            self._last_decision = None
            self.fallbacks += 1

        # 3. Opening certificate (sync precomputed or async probe completed by step 0-2).
        opening = self._refresh_async_route()
        if opening is not None:
            s0 = SimState.initial(ctx)
            if state == s0:
                self.zero_search_turns += 1
                return self._commit_plan(state, opening)
            if (
                state == replace(s0, material_miracle_available=True)
                and robust_dominated(state, ctx, opening, limit=self.cfg.probe_verify_limit)
            ):
                self.zero_search_turns += 1
                return self._commit_plan(state, opening)
            if self._opening_states is not None:
                attached = self._opening_states.get(state)
                if attached is not None:
                    cond = Condition(state.condition)
                    if cond not in (Condition.NORMAL, Condition.CENTERED, Condition.POOR) and count_game_steps(attached) >= 2:
                        seq = self._try_compress_step(state, attached)
                    else:
                        seq = attached
                        self.zero_search_turns += 1
                    return self._commit_plan(state, seq)

        # 4. Strict mid-craft cross-threshold handoff probe.
        if state.heart_and_soul_active:
            return None
        metrics = self.evaluator.query_metrics(state, ctx)
        if not metrics.can_finish or metrics.quality_ub < ctx.target_quality:
            return None
        max_slb = (
            self.cfg.probe_max_slb_heavy
            if ctx.recipe.stellar_steady_hand_charges >= 2
            else self.cfg.probe_max_slb
        )
        if metrics.step_lb > max_slb:
            return None

        if self._timeout_cooldown > 0:
            if metrics.step_lb > 5:
                self._timeout_cooldown -= 1
                return None
        elif self._reject_cooldown > 0:
            if (
                metrics.step_lb > 6
                and state.quality < self._last_probe_quality + 2 * ctx.base_quality
            ):
                self._reject_cooldown -= 1
                return None

        cond = Condition(state.condition)
        self.probe_calls += 1
        self._last_probe_quality = state.quality
        tq = ctx.target_quality
        has_poor = (
            (not ctx.recipe.is_expert)
            and has_poor_condition(ctx.recipe.conditions_flag)
            and (not ctx.recipe.force_normal)
        )

        # Try pre-built adversarial handle first if present (never builds it synchronously).
        h_adv = getattr(self.oracle, "handle_adv", None)
        if has_poor and isinstance(h_adv, MidstateSolverHandle):
            guard = 0 if cond == Condition.POOR else (1 if cond == Condition.EXCELLENT else 2)
            if h_adv.quality_upper_bound(state, adversarial_guard=guard, unreliable_quality=0) >= tq:
                sol_a = h_adv.solve_from(
                    state,
                    min_quality=tq,
                    allow_non_max_quality_override=False,
                    max_nodes=self.cfg.probe_max_nodes,
                    timeout_ms=self.cfg.probe_timeout_ms,
                    adversarial_guard=guard,
                    unreliable_quality=0,
                )
                if sol_a.reaches_target(tq) and sol_a.actions:
                    verified_a = _verify_and_trim(
                        state,
                        ctx,
                        sol_a.actions,
                        limit=self.cfg.probe_verify_limit,
                        max_ms=self.cfg.probe_verify_max_ms,
                    )
                    if verified_a is not None:
                        self.probe_hits += 1
                        self._timeout_cooldown = 0
                        self._reject_cooldown = 0
                        if cond not in (Condition.NORMAL, Condition.CENTERED, Condition.POOR) and count_game_steps(verified_a) >= 2:
                            verified_a = self._try_compress_step(state, verified_a)
                        return self._commit_plan(state, verified_a)

        # Normal table solve + strict full-branch robust_dominated verification.
        sol = handle.solve_from(
            state,
            min_quality=tq,
            allow_non_max_quality_override=False,
            max_nodes=self.cfg.probe_max_nodes,
            timeout_ms=self.cfg.probe_timeout_ms,
        )
        if sol.reaches_target(tq) and sol.actions:
            verified = _verify_and_trim(
                state,
                ctx,
                sol.actions,
                limit=self.cfg.probe_verify_limit,
                max_ms=self.cfg.probe_verify_max_ms,
            )
            if verified is not None:
                self.probe_hits += 1
                self._timeout_cooldown = 0
                self._reject_cooldown = 0
                if cond not in (Condition.NORMAL, Condition.CENTERED, Condition.POOR) and count_game_steps(verified) >= 2:
                    verified = self._try_compress_step(state, verified)
                return self._commit_plan(state, verified)

        if sol.status == "interrupted":
            self._timeout_cooldown = self.cfg.probe_timeout_cooldown
        else:
            self._reject_cooldown = self.cfg.probe_reject_cooldown
        return None
