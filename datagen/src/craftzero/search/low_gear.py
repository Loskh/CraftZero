from __future__ import annotations

import math

import numpy as np
import torch

from craftzero.model.encoder import O1LookupMetrics, StateEncoder
from craftzero.model.evaluator import masked_softmax
from craftzero.model.network import CraftResNetMLP
from craftzero.raphael.midstate_solver import _with_normal_condition
from craftzero.search.finish_solver import FinishSolver
from craftzero.search.mpc import MidstateContinuationOracle, _solver_state_key, count_game_steps
from craftzero.sim.constants import NUM_ACTIONS, Action
from craftzero.sim.env import TargetRewardFn
from craftzero.sim.recipe import SimContext
from craftzero.sim.rules import (
    apply_action_outcome,
    is_action_legal,
    preview_progress_gain,
    preview_quality_gain,
)
from craftzero.sim.state import SimState

_HS_CONSUMERS = frozenset(
    {
        Action.PRECISE_TOUCH,
        Action.INTENSIVE_SYNTHESIS,
        Action.TRICKS_OF_THE_TRADE,
    }
)


def _strip_hs_active(state: SimState) -> SimState:
    if not state.heart_and_soul_active:
        return state
    from dataclasses import replace

    return replace(state, heart_and_soul_active=False)


def _is_one_step_endgame_hopeless(state: SimState, ctx: SimContext) -> bool:
    """Sound provable upper bound for 1-step-left endgames (zero false zeros)."""
    tq = ctx.target_quality
    if state.quality >= tq or state.progress >= ctx.recipe.progress:
        return False
    one_step_left = state.step >= ctx.max_steps - 1
    dur_trapped = (
        state.durability <= 5
        and state.manipulation == 0
        and state.cp < 68
        and not state.trained_perfection_active
        and state.trained_perfection_used
        and not state.heart_and_soul_active
    )
    if not (one_step_left or dur_trapped):
        return False

    rem_prog = ctx.recipe.progress - state.progress
    max_gain = 0
    if is_action_legal(state, ctx, Action.DELICATE_SYNTHESIS, prune_noop=False):
        if preview_progress_gain(state, ctx, Action.DELICATE_SYNTHESIS) >= rem_prog:
            q_gain = preview_quality_gain(state, ctx, Action.DELICATE_SYNTHESIS)
            # Conservatively account for optional 0-step QuickInnovation if usable before finishing.
            if (
                not one_step_left
                and state.innovation == 0
                and is_action_legal(state, ctx, Action.QUICK_INNOVATION, prune_noop=False)
            ):
                q_gain = int(math.ceil(q_gain * 1.6))
            max_gain = max(max_gain, q_gain)
    return (state.quality + max_gain) < tq


class O1OracleMetricsCache:
    """Single source of truth for O(1) precomputed Raphael metrics & sound hard bounds.

    Invariants:
    - Never calls `solve_from` or `step_lower_bound(allow_extend=True)`.
    - Never calls `handle_norm.quality_upper_bound` with `heart_and_soul_active=True`.
    - Never returns 0 merely because `not can_finish` or `quality_upper_bound < target_quality`.
    """

    def __init__(
        self,
        oracle: MidstateContinuationOracle,
        *,
        step_penalty: float = 1e-3,
        max_cache_entries: int = 65_536,
    ) -> None:
        self.oracle = oracle
        self.step_penalty = float(step_penalty)
        self.max_cache_entries = max(1, int(max_cache_entries))
        self._reward_fn = TargetRewardFn(step_penalty=self.step_penalty)
        self._metrics_cache: dict[tuple, tuple[bool, int, int]] = {}
        self._cache_ctx_key: tuple | None = None

    def reset_cache(self) -> None:
        self._metrics_cache.clear()
        self._cache_ctx_key = None

    def sync_ctx(self, ctx: SimContext) -> None:
        del ctx
        ckey = self.oracle._ctx_key
        if ckey != self._cache_ctx_key:
            self._metrics_cache.clear()
            self._cache_ctx_key = ckey

    def query_norm_metrics(self, state: SimState, ctx: SimContext) -> tuple[bool, int, int]:
        """Return (can_finish, qub_norm, slb_norm) strictly in O(1) with HS-active guard."""
        self.sync_ctx(ctx)
        if state.is_completed(ctx):
            return True, min(ctx.target_quality, int(state.quality)), 0
        if state.durability <= 0 or state.step >= ctx.max_steps:
            return False, 0, 255

        norm_s = _with_normal_condition(state)
        key = _solver_state_key(norm_s, 0, ctx.max_steps)
        if state.heart_and_soul_active:
            # Only the first HS action uses the observed condition.
            key += (state.condition,)
        cached = self._metrics_cache.get(key)
        if cached is not None:
            return cached

        handle = self.oracle.handle_norm
        if handle is None:
            can_fin = (
                self.oracle.finish_solver.can_finish(state)
                if self.oracle.finish_solver is not None
                else True
            )
            return (can_fin, int(state.quality), 255)

        if state.heart_and_soul_active:
            best_fin = False
            best_qub = -1
            best_slb = 255
            for act in _HS_CONSUMERS:
                if not is_action_legal(state, ctx, act, prune_noop=False):
                    continue
                s_after = apply_action_outcome(state, ctx, act, True)
                if s_after.is_completed(ctx):
                    best_fin = True
                    best_qub = max(best_qub, min(ctx.target_quality, int(s_after.quality)))
                    best_slb = min(best_slb, 1)
                    continue
                if s_after.durability <= 0 or s_after.step >= ctx.max_steps:
                    continue
                sub_fin, sub_qub, sub_slb = self.query_norm_metrics(_with_normal_condition(s_after), ctx)
                if sub_fin:
                    best_fin = True
                    if sub_qub > best_qub:
                        best_qub = sub_qub
                    if sub_slb < 255 and (sub_slb + 1) < best_slb:
                        best_slb = sub_slb + 1
            if best_qub < 0:
                stripped = _strip_hs_active(state)
                best_fin = handle.can_finish(stripped)
                if best_fin:
                    best_qub = (
                        ctx.target_quality
                        if stripped.quality >= ctx.target_quality
                        else handle.quality_upper_bound(stripped)
                    )
                    best_slb = handle.step_lower_bound(stripped, allow_extend=False)
                else:
                    best_qub = 0
                    best_slb = 255
            res = (best_fin, int(best_qub), int(best_slb))
        else:
            can_fin = handle.can_finish(norm_s)
            if not can_fin:
                res = (False, 0, 255)
            else:
                qub = (
                    ctx.target_quality
                    if norm_s.quality >= ctx.target_quality
                    else handle.quality_upper_bound(norm_s)
                )
                slb = handle.step_lower_bound(norm_s, allow_extend=False)
                res = (True, int(qub), int(slb))

        if len(self._metrics_cache) >= self.max_cache_entries:
            self._metrics_cache.clear()
        self._metrics_cache[key] = res
        return res

    def query_metrics(self, state: SimState, ctx: SimContext) -> O1LookupMetrics:
        can_fin, qub, slb = self.query_norm_metrics(state, ctx)
        fin_ub = 0.0
        if self.oracle.finish_solver is not None:
            try:
                fin_ub = float(self.oracle.finish_solver.upper_bound(FinishSolver._key(state)))
            except Exception:
                fin_ub = 0.0
        return O1LookupMetrics(
            can_finish=can_fin,
            quality_ub=qub,
            step_lb=slb,
            finish_progress_ub=fin_ub,
        )

    def cache_only_deterministic_hit(self, state: SimState, ctx: SimContext) -> int | None:
        """Pure-Python dict lookup in oracle caches (0 Rust calls). Returns game steps or None."""
        tq = ctx.target_quality
        norm_s = _with_normal_condition(state)
        if self.oracle.adv_eligible and self.oracle._cache_adv is not None:
            key_a = _solver_state_key(norm_s, 1, ctx.max_steps)
            ent_a = self.oracle._cache_adv._data.get(key_a)
            if (
                ent_a is not None
                and ent_a.optimal_sol is not None
                and ent_a.optimal_sol.reaches_target(tq)
            ):
                return count_game_steps(ent_a.optimal_sol.actions)
        if (not self.oracle.adv_eligible) and self.oracle._cache_norm is not None:
            key_n = _solver_state_key(norm_s, 0, ctx.max_steps)
            ent_n = self.oracle._cache_norm._data.get(key_n)
            if (
                ent_n is not None
                and ent_n.optimal_sol is not None
                and ent_n.optimal_sol.reaches_target(tq)
            ):
                return count_game_steps(ent_n.optimal_sol.actions)
        return None

    def hard_bounds(self, state: SimState, ctx: SimContext) -> tuple[float | None, float | None]:
        """Strictly sound mathematical bounds returning (value, p_succ) or (None, None).

        Never hard-zeros merely because the normal-only table reports `can_finish=False`,
        because stochastic lines (gamble skills, favorable conditions, Material Miracle)
        can still finish.
        """
        tq = ctx.target_quality
        if state.is_completed(ctx):
            v = float(self._reward_fn(state, ctx))
            return v, (1.0 if state.quality >= tq else 0.0)
        if state.durability <= 0 or state.step >= ctx.max_steps:
            return 0.0, 0.0

        if _is_one_step_endgame_hopeless(state, ctx):
            return 0.0, 0.0

        if state.quality >= tq:
            solver = self.oracle.finish_solver
            if solver is not None and solver.can_finish(state):
                _, _, slb = self.query_norm_metrics(state, ctx)
                if 0 < slb < 255:
                    est_slb = slb
                else:
                    rem_prog = max(0, ctx.recipe.progress - state.progress)
                    est_slb = max(1, math.ceil(rem_prog / max(1.0, ctx.base_progress * 1.8)))
                val = max(0.0, 1.0 - self.step_penalty * (state.step + est_slb))
                return val, 1.0

        return None, None


class NeuralRaphaelEvaluator:
    """Strictly O(1) decomposed neural evaluator backed by precomputed Raphael lookup tables."""

    def __init__(
        self,
        model: CraftResNetMLP,
        oracle: MidstateContinuationOracle,
        *,
        device: str | torch.device = "cpu",
        step_penalty: float | None = None,
        allow_careful_observation: bool = False,
        max_cache_entries: int = 65_536,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.oracle = oracle
        self.step_penalty = (
            float(step_penalty) if step_penalty is not None else float(model.config.step_penalty)
        )
        self.allow_careful_observation = bool(allow_careful_observation)
        self.metrics_cache = O1OracleMetricsCache(
            oracle,
            step_penalty=self.step_penalty,
            max_cache_entries=max_cache_entries,
        )

    def reset_cache(self) -> None:
        self.metrics_cache.reset_cache()

    def query_metrics(self, state: SimState, ctx: SimContext) -> O1LookupMetrics:
        return self.metrics_cache.query_metrics(state, ctx)

    def hard_bounds(self, state: SimState, ctx: SimContext) -> tuple[float | None, float | None]:
        return self.metrics_cache.hard_bounds(state, ctx)

    @torch.inference_mode()
    def predict_detailed(self, state: SimState, ctx: SimContext) -> dict[str, float]:
        metrics = self.metrics_cache.query_metrics(state, ctx)
        hb_val, hb_ps = self.hard_bounds(state, ctx)
        feat = StateEncoder.encode(state, ctx, metrics)[None, :]
        out = self.model.forward_heads(torch.from_numpy(feat).to(self.device))
        exp_q = float(torch.clamp(out.expected_quality_ratio[0], 0.0, 1.0).item())
        p_succ = float(torch.clamp(out.p_success[0], 0.0, 1.0).item())
        rem_steps = float(max(0.0, out.rem_steps[0].item()))
        slb_t = torch.tensor([metrics.step_lb], dtype=torch.float32, device=self.device)
        cur_t = torch.tensor([state.step], dtype=torch.float32, device=self.device)
        val = float(
            CraftResNetMLP.compose_target_value(
                out.p_success[0:1],
                out.rem_steps[0:1],
                cur_t,
                self.step_penalty,
                slb=slb_t,
            )[0].item()
        )

        if hb_val is not None:
            val = float(hb_val)
            p_succ = float(hb_ps if hb_ps is not None else hb_val)
            exp_q = min(1.0, max(state.quality, 0) / float(max(1, ctx.target_quality)))
            if state.is_completed(ctx):
                rem_steps = 0.0
            elif 0 < metrics.step_lb < 255 and hb_ps == 1.0:
                rem_steps = float(metrics.step_lb)

        return {
            "value": val,
            "p_success": p_succ,
            "rem_steps": rem_steps,
            "expected_quality_ratio": exp_q,
            "can_finish": 1.0 if metrics.can_finish else 0.0,
            "qub": float(metrics.quality_ub),
            "slb": float(metrics.step_lb),
        }

    @torch.inference_mode()
    def evaluate_batch(
        self,
        states: list[SimState],
        ctxs: list[SimContext],
        masks: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(states)
        if n == 0:
            return (
                np.zeros((0, NUM_ACTIONS), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0, 2), dtype=np.float32),
            )

        metrics_list = [
            self.metrics_cache.query_metrics(st, ctx) for st, ctx in zip(states, ctxs, strict=True)
        ]
        feats = StateEncoder.encode_batch(states, ctxs, metrics_list)
        x = torch.from_numpy(feats).to(self.device)
        out = self.model.forward_heads(x)
        logits = out.policy_logits.cpu().numpy().astype(np.float32, copy=True)

        if not self.allow_careful_observation:
            co_idx = int(Action.CAREFUL_OBSERVATION)
            for i in range(n):
                if masks[i, co_idx] and int(masks[i].sum()) > 1:
                    logits[i, co_idx] = -25.0
        priors = masked_softmax(logits, masks)

        cur_steps = torch.tensor(
            [st.step for st in states], dtype=torch.float32, device=self.device
        )
        slbs = torch.tensor(
            [m.step_lb for m in metrics_list], dtype=torch.float32, device=self.device
        )
        vals_t = CraftResNetMLP.compose_target_value(
            out.p_success,
            out.rem_steps,
            cur_steps,
            self.step_penalty,
            slb=slbs,
        )
        values = vals_t.cpu().numpy().astype(np.float32)
        p_succ_np = np.clip(out.p_success.cpu().numpy(), 0.0, 1.0).astype(np.float32)
        exp_q_np = np.clip(out.expected_quality_ratio.cpu().numpy(), 0.0, 1.0).astype(np.float32)
        aux = np.stack((p_succ_np, exp_q_np), axis=-1)

        for i, (st, ctx) in enumerate(zip(states, ctxs, strict=True)):
            hb_val, hb_ps = self.hard_bounds(st, ctx)
            if hb_val is not None:
                values[i] = float(hb_val)
                aux[i, 0] = float(hb_ps if hb_ps is not None else hb_val)
                aux[i, 1] = min(1.0, max(st.quality, 0) / float(max(1, ctx.target_quality)))

        return priors, values, aux
