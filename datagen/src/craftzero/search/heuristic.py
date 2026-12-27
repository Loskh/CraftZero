"""Raphael table-based priors and value estimates for the first, weight-free search."""

import math

import numpy as np

from craftzero.model.encoder import O1LookupMetrics
from craftzero.model.evaluator import masked_softmax
from craftzero.search.low_gear import O1OracleMetricsCache
from craftzero.search.mpc import MidstateContinuationOracle
from craftzero.sim.constants import NUM_ACTIONS, Action, ComboState, Condition
from craftzero.sim.recipe import SimContext
from craftzero.sim.rules import (
    action_cp_cost,
    action_durability_cost,
    chance_outcomes,
    is_action_legal,
    preview_progress_gain,
)
from craftzero.sim.state import SimState

_GAMBLE_ACTIONS = frozenset(
    {
        Action.RAPID_SYNTHESIS,
        Action.HASTY_TOUCH,
        Action.DARING_TOUCH,
    }
)

_CONDITION_RICHNESS_WEIGHTS: dict[Condition, float] = {
    Condition.GOOD: 1.2,
    Condition.EXCELLENT: 2.5,
    Condition.CENTERED: 1.3,
    Condition.STURDY: 1.1,
    Condition.PLIANT: 1.5,
    Condition.MALLEABLE: 0.8,
    Condition.PRIMED: 0.9,
    Condition.GOOD_OMEN: 1.0,
    Condition.ROBUST: 1.6,
}

_SETUP_BUFF_ACTIONS = frozenset(
    {
        Action.MUSCLE_MEMORY,
        Action.VENERATION,
        Action.WASTE_NOT,
        Action.WASTE_NOT_2,
        Action.MANIPULATION,
        Action.INNOVATION,
        Action.GREAT_STRIDES,
        Action.STELLAR_STEADY_HAND,
        Action.HEART_AND_SOUL,
        Action.QUICK_INNOVATION,
        Action.TRAINED_PERFECTION,
    }
)

_FA_THREAT_PROGRESS_ACTIONS = (
    Action.BASIC_SYNTHESIS,
    Action.CAREFUL_SYNTHESIS,
    Action.GROUNDWORK,
    Action.PRUDENT_SYNTHESIS,
    Action.INTENSIVE_SYNTHESIS,
    Action.DELICATE_SYNTHESIS,
    Action.RAPID_SYNTHESIS,
)


def _final_appraisal_is_relevant(state: SimState, ctx: SimContext) -> bool:
    """Return True iff FinalAppraisal can actually prevent premature completion right now."""
    if state.quality >= ctx.target_quality or state.progress <= 0 or state.final_appraisal > 0:
        return False
    rem_prog = ctx.recipe.progress - state.progress
    if rem_prog <= 0:
        return False
    for act in _FA_THREAT_PROGRESS_ACTIONS:
        if is_action_legal(state, ctx, act, prune_noop=False):
            if preview_progress_gain(state, ctx, act) >= rem_prog:
                return True
    return False


def _recipe_richness(ctx: SimContext) -> float:
    rho = 0.0
    for cond, prob in ctx.active_conditions:
        w = _CONDITION_RICHNESS_WEIGHTS.get(cond, 0.0)
        if w > 0.0:
            rho += float(prob) * w
    return rho


class O1RaphaelEvaluator:
    """Strictly O(1) leaf evaluator powered by precomputed Raphael tables.

    Invariants:
    - Never calls `solve_from` or `step_lower_bound(allow_extend=True)`.
    - Never calls `handle_norm.quality_upper_bound` with `heart_and_soul_active=True`.
    - Never returns 0 merely because `quality_upper_bound < target_quality`.
    """

    def __init__(
        self,
        oracle: MidstateContinuationOracle,
        *,
        step_penalty: float = 1e-3,
        root_one_ply_prior: bool = True,
        root_prior_temp: float = 0.08,
        allow_careful_observation: bool = False,
        max_cache_entries: int = 65_536,
    ) -> None:
        self.oracle = oracle
        self.step_penalty = float(step_penalty)
        self.root_one_ply_prior = bool(root_one_ply_prior)
        self.root_prior_temp = max(1e-4, float(root_prior_temp))
        self.allow_careful_observation = bool(allow_careful_observation)
        self.max_cache_entries = max(1, int(max_cache_entries))

        self.metrics_cache = O1OracleMetricsCache(
            oracle,
            step_penalty=self.step_penalty,
            max_cache_entries=self.max_cache_entries,
        )
        self._ctx = None
        self._next_eval_is_root: bool = False

    def reset_cache(self) -> None:
        self.metrics_cache.reset_cache()

    def _sync_ctx(self, ctx: SimContext) -> None:
        if self._ctx != ctx:
            self._ctx = ctx
            self._cached_richness = _recipe_richness(ctx)
            self._cached_has_centered = any(
                c == Condition.CENTERED and p > 0 for c, p in ctx.active_conditions
            )
        self.metrics_cache.sync_ctx(ctx)

    def _query_norm_metrics(self, state: SimState, ctx: SimContext) -> tuple[bool, int, int]:
        return self.metrics_cache.query_norm_metrics(state, ctx)

    def query_metrics(self, state: SimState, ctx: SimContext) -> O1LookupMetrics:
        return self.metrics_cache.query_metrics(state, ctx)

    def _cache_only_deterministic_hit(self, state: SimState, ctx: SimContext) -> int | None:
        return self.metrics_cache.cache_only_deterministic_hit(state, ctx)

    def hard_bounds(self, state: SimState, ctx: SimContext) -> tuple[float | None, float | None]:
        return self.metrics_cache.hard_bounds(state, ctx)

    @staticmethod
    def _condition_surplus_qub(state: SimState, ctx: SimContext) -> float:
        cond = Condition(state.condition)
        if cond == Condition.NORMAL:
            return 0.0
        bq = float(ctx.base_quality)
        iq_mult = 1.0 + 0.1 * state.inner_quiet
        inno_mult = 1.5 if state.innovation > 0 else 1.0
        gs_bonus = 1.0 if state.great_strides > 0 else 0.0
        rem_qual = float(max(0, ctx.target_quality - state.quality))

        if cond == Condition.GOOD:
            # Tricks (+20 CP) or PreciseTouch (+1 IQ + 0.5x qual).
            tricks_eq = 0.70 * bq * iq_mult
            touch_eq = min(rem_qual, 0.75 * bq * iq_mult * (inno_mult + gs_bonus)) + 0.35 * bq
            return max(tricks_eq, touch_eq)
        if cond == Condition.EXCELLENT:
            # Huge quality spike (capped reasonably against remaining quality gap).
            spike = min(rem_qual, 3.0 * bq * iq_mult * (inno_mult + gs_bonus))
            return max(0.85 * bq * iq_mult, spike)
        if cond == Condition.POOR:
            if rem_qual <= 0.0:
                return 0.0
            return -0.60 * bq
        if cond == Condition.PLIANT:
            return 1.30 * bq
        if cond == Condition.STURDY:
            return 0.85 * bq
        if cond == Condition.ROBUST:
            return 1.75 * bq
        if cond == Condition.CENTERED:
            # Strong gamble-action enabler (RapidSynthesis 75%, Hasty/Daring 85%).
            rem_prog = max(0, ctx.recipe.progress - state.progress)
            if rem_prog > 2.5 * ctx.base_progress:
                return 0.85 * bq
            if rem_qual > 0.0:
                return 0.70 * bq
            return 0.25 * bq
        if cond == Condition.MALLEABLE:
            return 0.55 * bq
        if cond == Condition.PRIMED:
            return 0.60 * bq
        if cond == Condition.GOOD_OMEN:
            return 0.70 * bq
        return 0.0

    def score_state(self, state: SimState, ctx: SimContext) -> tuple[float, float, float]:
        """Return O(1) (value, p_succ, exp_quality_ratio) without false-zeroing below threshold."""
        self._sync_ctx(ctx)
        tq = max(1, ctx.target_quality)
        hb_val, hb_ps = self.hard_bounds(state, ctx)
        if hb_val is not None:
            exp_q = min(1.0, max(state.quality, 0) / float(tq))
            return float(hb_val), float(hb_ps if hb_ps is not None else hb_val), float(exp_q)

        _, qub, slb = self._query_norm_metrics(state, ctx)
        rem_prog = max(0, ctx.recipe.progress - state.progress)
        eff_dur = (
            state.durability
            + state.manipulation * 5.0
            + (
                10.0
                if (state.trained_perfection_active or not state.trained_perfection_used)
                else 0.0
            )
            + (state.cp / 11.5) * 5.0
        )
        min_prog_dur = math.ceil(rem_prog / max(1.0, ctx.base_progress * 2.5)) * 10.0
        steps_cap = float(max(0, ctx.max_steps - state.step - 1))
        t_res = max(0.0, min(steps_cap, (eff_dur - 0.5 * min_prog_dur) / 10.0))

        rho = self._cached_richness
        gamble_opp = 0.0
        if rem_prog > 2.5 * ctx.base_progress:
            gamble_opp += 0.55
        if state.inner_quiet < 10:
            gamble_opp += 0.45
        if self._cached_has_centered:
            gamble_opp += 0.50

        bq = max(1.0, float(ctx.base_quality))
        mu_future = t_res * bq * (0.45 * rho + 0.18 * gamble_opp)
        sigma_future = max(
            0.35 * bq,
            math.sqrt(max(t_res, 0.25)) * bq * (0.65 + 1.10 * rho + 0.45 * gamble_opp),
        )
        surplus = self._condition_surplus_qub(state, ctx)
        eff_qub = float(qub) + surplus + mu_future
        z = (eff_qub - float(ctx.target_quality)) / sigma_future
        p_succ = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
        p_succ = max(1e-4, min(0.995, p_succ))

        est_rem = slb if (0 < slb < 255) else max(1, int(round(t_res)) + 2)
        val = p_succ * max(0.0, 1.0 - self.step_penalty * (state.step + est_rem))
        exp_q_ratio = min(1.0, max(state.quality, qub) / float(tq))
        return float(val), float(p_succ), float(exp_q_ratio)

    def _score_actions_o1(
        self,
        state: SimState,
        ctx: SimContext,
        mask: np.ndarray,
        row_logits: np.ndarray,
    ) -> None:
        rem_prog = max(0, ctx.recipe.progress - state.progress)
        rem_qual = max(0, ctx.target_quality - state.quality)
        cond = Condition(state.condition)
        eff_dur = state.durability + state.manipulation * 5

        safe_pot = 1.8 if ctx.stats.level >= 82 else (1.5 if ctx.stats.level >= 62 else 1.2)
        safe_cp_step = 7 if ctx.stats.level >= 62 else 0
        steps_to_finish = math.ceil(rem_prog / max(1.0, ctx.base_progress * safe_pot))
        finish_dur_needed = steps_to_finish * 10
        finish_cp_needed = steps_to_finish * safe_cp_step
        need_finish_now = rem_qual <= 0 and rem_prog > 0
        need_repair = (
            rem_prog > 0
            and state.durability <= 20
            and state.manipulation == 0
            and rem_prog > ctx.base_progress * 2.0
        )

        for a_idx in np.flatnonzero(mask):
            act = Action(int(a_idx))
            if not self.allow_careful_observation and act == Action.CAREFUL_OBSERVATION:
                row_logits[a_idx] = -25.0
                continue
            score = 0.0
            dur_cost = action_durability_cost(state, act)
            cp_cost = action_cp_cost(state, act)

            if state.step == 0:
                if act == Action.TRAINED_EYE and state.cp - cp_cost >= finish_cp_needed:
                    score = 6.0
                elif act == Action.MUSCLE_MEMORY:
                    score = 3.8
                elif act == Action.REFLECT:
                    score = 3.0
                elif act == Action.TRAINED_PERFECTION:
                    score = 1.8
                elif act == Action.HEART_AND_SOUL:
                    score = 1.6
                else:
                    score = -1.2
                row_logits[a_idx] = score
                continue

            if need_finish_now:
                if (
                    act == Action.VENERATION
                    and state.veneration == 0
                    and rem_prog > ctx.base_progress * 3.6
                    and state.cp >= finish_cp_needed + 18
                    and state.durability > 10
                ):
                    score += 3.8
                elif act == Action.GROUNDWORK and (
                    state.trained_perfection_active or state.durability >= dur_cost
                ):
                    score += 4.5
                elif act in (Action.CAREFUL_SYNTHESIS, Action.PRUDENT_SYNTHESIS):
                    score += 3.8
                elif act == Action.BASIC_SYNTHESIS:
                    score += 3.0
                elif act == Action.RAPID_SYNTHESIS and rem_prog > ctx.base_progress * 3.5:
                    score += (
                        2.6
                        if (cond == Condition.CENTERED or state.stellar_steady_hand > 0)
                        else 1.2
                    )
                elif act in (
                    Action.IMMACULATE_MEND,
                    Action.MASTERS_MEND,
                    Action.MANIPULATION,
                    Action.TRAINED_PERFECTION,
                ):
                    score += 1.5 if state.durability <= 10 else -2.0
                else:
                    score -= 12.0
                row_logits[a_idx] = score
                continue

            # Repair / efficiency windows
            if need_repair:
                if act == Action.IMMACULATE_MEND and ctx.recipe.durability - state.durability >= 30:
                    score += 4.2
                elif act == Action.MANIPULATION and state.manipulation == 0 and state.cp >= 120:
                    score += 3.6
                elif act == Action.MASTERS_MEND and ctx.recipe.durability - state.durability >= 25:
                    score += 2.9
                elif act == Action.TRAINED_PERFECTION:
                    score += 2.5

            # Condition-specific high-value actions
            if cond in (Condition.GOOD, Condition.EXCELLENT):
                if act == Action.PRECISE_TOUCH and rem_qual > 0:
                    score += 3.4
                elif act == Action.TRICKS_OF_THE_TRADE and state.cp < ctx.stats.cp - 20:
                    score += 3.0
                elif act == Action.INTENSIVE_SYNTHESIS and rem_prog > ctx.base_progress * 2.0:
                    score += 2.8
                elif (
                    act == Action.BYREGOTS_BLESSING
                    and state.inner_quiet >= 8
                    and (state.innovation > 0 or state.great_strides > 0)
                ):
                    score += 4.0

            if cond == Condition.PLIANT:
                if act in (
                    Action.IMMACULATE_MEND,
                    Action.MANIPULATION,
                    Action.WASTE_NOT_2,
                    Action.MASTERS_MEND,
                ):
                    score += 3.0
                elif act == Action.PREPARATORY_TOUCH and rem_qual > 0:
                    score += 1.8

            if cond in (Condition.STURDY, Condition.ROBUST):
                if act == Action.PREPARATORY_TOUCH and rem_qual > 0:
                    score += 2.5
                elif act == Action.GROUNDWORK and rem_prog > 0:
                    score += 2.2
                elif act in (Action.HASTY_TOUCH, Action.DARING_TOUCH) and rem_qual > 0:
                    score += 2.1

            if cond == Condition.CENTERED:
                if act == Action.RAPID_SYNTHESIS and rem_prog > ctx.base_progress * 2.5:
                    score += 3.2
                elif act in (Action.HASTY_TOUCH, Action.DARING_TOUCH) and rem_qual > 0:
                    score += 2.8

            if cond == Condition.MALLEABLE and rem_prog > 0:
                if act == Action.RAPID_SYNTHESIS and state.stellar_steady_hand > 0:
                    score += 3.2
                elif act in (Action.GROUNDWORK, Action.CAREFUL_SYNTHESIS, Action.PRUDENT_SYNTHESIS):
                    score += 2.6

            if cond == Condition.PRIMED:
                if act in (
                    Action.MANIPULATION,
                    Action.INNOVATION,
                    Action.VENERATION,
                    Action.WASTE_NOT_2,
                ):
                    score += 2.1

            # Gamble synergy with active buffs
            if act == Action.RAPID_SYNTHESIS and rem_prog > ctx.base_progress * 2.5:
                if state.stellar_steady_hand > 0:
                    score += 3.0
                elif state.muscle_memory > 0 or state.veneration > 0:
                    score += 2.0
                elif cond == Condition.CENTERED:
                    score += 0.8  # already boosted above
                else:
                    score += 0.3
            elif act == Action.DARING_TOUCH and rem_qual > 0:
                if state.expedience_active:
                    score += 2.6
                if state.innovation > 0:
                    score += 0.9
                if state.stellar_steady_hand > 0:
                    score += 1.4
            elif act == Action.HASTY_TOUCH and rem_qual > 0:
                if state.waste_not > 0 or state.innovation > 0 or state.stellar_steady_hand > 0:
                    score += 1.6
                elif state.cp < 140:
                    score += 1.8

            # Standard quality / progress rotation
            if act == Action.BYREGOTS_BLESSING:
                if state.inner_quiet >= 9 and (state.innovation > 0 or state.great_strides > 0):
                    score += 3.6
                elif state.inner_quiet < 6:
                    score -= 3.5
            elif (
                act == Action.INNOVATION
                and state.inner_quiet >= 3
                and state.innovation == 0
                and rem_qual > 0
            ):
                score += 2.3
            elif (
                act == Action.GREAT_STRIDES
                and state.inner_quiet >= 8
                and state.great_strides == 0
                and rem_qual > 0
            ):
                score += 2.0
            elif act == Action.STELLAR_STEADY_HAND and state.stellar_steady_hand == 0:
                score += 2.5
            elif (
                act == Action.REFINED_TOUCH
                and state.combo == ComboState.BASIC_TOUCH
                and state.inner_quiet < 10
            ):
                score += 2.4
            elif act == Action.STANDARD_TOUCH and state.combo == ComboState.BASIC_TOUCH:
                score += 1.9
            elif act == Action.ADVANCED_TOUCH and state.combo in (
                ComboState.STANDARD_TOUCH,
                ComboState.OBSERVE,
            ):
                score += 2.3
            elif act == Action.TRAINED_FINESSE and state.inner_quiet == 10 and rem_qual > 0:
                score += 2.4
            elif (
                act == Action.DELICATE_SYNTHESIS
                and rem_prog > ctx.base_progress * 1.5
                and rem_qual > 0
            ):
                score += 1.8
            elif act == Action.PRUDENT_TOUCH and state.waste_not == 0 and rem_qual > 0:
                score += 1.5
            elif act == Action.BASIC_TOUCH and state.combo == ComboState.NONE and rem_qual > 0:
                score += 0.9
            elif (
                act == Action.VENERATION
                and state.veneration == 0
                and rem_prog > ctx.base_progress * 3.6
                and state.muscle_memory == 0
            ):
                score += 1.9
            elif act == Action.GROUNDWORK and (state.veneration > 0 or state.muscle_memory > 0):
                score += 2.8
            elif act in (Action.CAREFUL_SYNTHESIS, Action.PRUDENT_SYNTHESIS) and (
                state.veneration > 0 or state.muscle_memory > 0
            ):
                score += 1.9
            elif act == Action.HEART_AND_SOUL and cond not in (Condition.GOOD, Condition.EXCELLENT):
                score += 1.1
            elif act == Action.QUICK_INNOVATION and state.innovation == 0 and rem_qual > 0:
                score += 1.3
            elif act == Action.FINAL_APPRAISAL:
                if _final_appraisal_is_relevant(state, ctx):
                    score += 0.6
                else:
                    row_logits[a_idx] = -25.0
                    continue
            elif act in (Action.OBSERVE, Action.CAREFUL_OBSERVATION):
                score -= 2.5

            if (
                state.durability - dur_cost + (5 if state.manipulation > 0 else 0)
                < finish_dur_needed
                and eff_dur >= finish_dur_needed
                and act
                not in (
                    Action.IMMACULATE_MEND,
                    Action.MASTERS_MEND,
                    Action.MANIPULATION,
                    Action.TRAINED_PERFECTION,
                )
            ):
                score -= 1.2

            row_logits[a_idx] = score

    def _score_root_one_ply(
        self,
        state: SimState,
        ctx: SimContext,
        mask: np.ndarray,
        row_logits: np.ndarray,
    ) -> None:
        base_logits = np.full(NUM_ACTIONS, -20.0, dtype=np.float32)
        self._score_actions_o1(state, ctx, mask, base_logits)

        legal_indices = np.flatnonzero(mask)
        evs: dict[int, float] = {}
        for a_idx in legal_indices:
            act = Action(int(a_idx))
            ev = 0.0
            for prob, ns in chance_outcomes(state, ctx, act):
                nv, _, _ = self.score_state(ns, ctx)
                ev += prob * nv
            # Small setup-buff synergy bonus so 2-ply combos always enter Gumbel top-12.
            bonus = 0.0
            if act in _SETUP_BUFF_ACTIONS:
                bonus = max(0.0, float(base_logits[a_idx])) * 0.012
            elif act in _GAMBLE_ACTIONS and base_logits[a_idx] >= 2.0:
                bonus = float(base_logits[a_idx]) * 0.008
            elif act in (
                Action.PRECISE_TOUCH,
                Action.INTENSIVE_SYNTHESIS,
                Action.TRICKS_OF_THE_TRADE,
            ):
                bonus = max(0.0, float(base_logits[a_idx])) * 0.008
            evs[int(a_idx)] = ev + bonus

        if not evs:
            return
        max_ev = max(evs.values())
        temp = self.root_prior_temp
        for a_int, val in evs.items():
            row_logits[a_int] = (val - max_ev) / temp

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
        use_root_1ply = False
        if self._next_eval_is_root:
            self._next_eval_is_root = False
            use_root_1ply = n == 1 and self.root_one_ply_prior

        logits = np.full((n, NUM_ACTIONS), -20.0, dtype=np.float32)
        values = np.zeros(n, dtype=np.float32)
        aux = np.zeros((n, 2), dtype=np.float32)

        for i, (st, ctx) in enumerate(zip(states, ctxs, strict=True)):
            val, p_succ, exp_q = self.score_state(st, ctx)
            values[i] = val
            aux[i, 0] = p_succ
            aux[i, 1] = exp_q
            if use_root_1ply and i == 0:
                self._score_root_one_ply(st, ctx, masks[i], logits[i])
            else:
                self._score_actions_o1(st, ctx, masks[i], logits[i])

        priors = masked_softmax(logits, masks)
        return priors, values, aux
