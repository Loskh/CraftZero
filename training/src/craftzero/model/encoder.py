from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from craftzero.sim.constants import NUM_CONDITIONS, Action, Condition
from craftzero.sim.recipe import SimContext
from craftzero.sim.rules import (
    is_action_legal,
    next_condition_dist,
    preview_progress_gain,
    preview_quality_gain,
)
from craftzero.sim.state import SimState

FEATURE_DIM = 131
SCHEMA = "cz-v4.1"
ENCODER_KIND = "C"

# Fixed slots matching exit44_soup training layout (former MAX_HQ one-hot + collectable tiers).
_FIXED_OBJECTIVE_SLOTS = (0.0, 1.0, 0.0, 0.0, 0.50, 0.75, 1.00)


@dataclass(frozen=True, slots=True)
class O1LookupMetrics:
    """Strictly O(1) precomputed table lookup values (never calls solve_from)."""

    can_finish: bool
    quality_ub: int
    step_lb: int
    finish_progress_ub: float = 0.0


def _clamp(x: float, lo: float = 0.0, hi: float = 2.0) -> float:
    return lo if x < lo else (hi if x > hi else x)


class StateEncoder:
    """Single canonical 131-dim encoder (`cz-v4.1`, `kind=C`) for craftzero V4.1+."""

    feature_dim: int = FEATURE_DIM

    @staticmethod
    def encode(
        state: SimState,
        ctx: SimContext,
        metrics: O1LookupMetrics | None = None,
    ) -> np.ndarray:
        out = np.zeros(FEATURE_DIM, dtype=np.float32)
        StateEncoder._fill_row(out, state, ctx, metrics)
        return out

    @staticmethod
    def encode_batch(
        states: Sequence[SimState],
        ctxs: Sequence[SimContext],
        metrics_list: Sequence[O1LookupMetrics | None] | None = None,
    ) -> np.ndarray:
        batch = np.zeros((len(states), FEATURE_DIM), dtype=np.float32)
        if metrics_list is None:
            for i, (st, ctx) in enumerate(zip(states, ctxs, strict=True)):
                StateEncoder._fill_row(batch[i], st, ctx, None)
        else:
            for i, (st, ctx, m) in enumerate(zip(states, ctxs, metrics_list, strict=True)):
                StateEncoder._fill_row(batch[i], st, ctx, m)
        return batch

    @staticmethod
    def _fill_row(
        out: np.ndarray,
        state: SimState,
        ctx: SimContext,
        metrics: O1LookupMetrics | None,
    ) -> None:
        max_prog = max(float(ctx.recipe.progress), 1.0)
        max_qual = max(float(ctx.recipe.quality), 1.0)
        max_dur = max(float(ctx.recipe.durability), 1.0)
        max_cp = max(float(ctx.stats.cp), 1.0)
        base_prog = max(float(ctx.base_progress), 1.0)
        base_qual = max(float(ctx.base_quality), 1.0)

        rem_prog = max(0.0, max_prog - state.progress)
        rem_qual = max(0.0, max_qual - state.quality)

        # [0..14] Progress, quality, durability, CP & remaining-action scales
        out[0] = _clamp(state.progress / max_prog, 0.0, 1.5)
        out[1] = _clamp(rem_prog / max_prog, 0.0, 1.0)
        out[2] = _clamp(rem_prog / (10.0 * base_prog), 0.0, 2.0)
        out[3] = _clamp(state.quality / max_qual, 0.0, 1.5)
        out[4] = _clamp(rem_qual / max_qual, 0.0, 1.0)
        out[5] = _clamp(rem_qual / (10.0 * base_qual), 0.0, 3.0)
        out[6] = _clamp(state.durability / max_dur, 0.0, 1.0)
        out[7] = _clamp(state.durability / 80.0, 0.0, 1.2)
        out[8] = _clamp(state.cp / max_cp, 0.0, 1.0)
        out[9] = _clamp(state.cp / 800.0, 0.0, 1.2)
        out[10] = _clamp(state.step / 60.0, 0.0, 1.5)
        out[11] = 1.0 if state.step == 0 else 0.0
        out[12] = _clamp(base_prog / max_prog, 0.0, 1.0)
        out[13] = _clamp(base_qual / max_qual, 0.0, 1.0)

        # [14..22] Recipe, crafter & Material Miracle conditioning
        out[14] = _clamp(max_dur / 80.0, 0.0, 1.5)
        out[15] = _clamp(max_cp / 800.0, 0.0, 1.5)
        out[16] = math.log1p(max_prog) / 10.0
        out[17] = math.log1p(max_qual) / 11.0
        out[18] = 1.0 if state.material_miracle_available else 0.0
        out[19] = 1.0 if ctx.stats.specialist else 0.0
        out[20] = state.material_miracle_remaining_seconds / 45.0
        out[21] = _clamp(ctx.recipe.stellar_steady_hand_charges / 3.0, 0.0, 1.0)

        # [22..33] Current condition one-hot (11 dims)
        cond_idx = int(state.condition)
        if 0 <= cond_idx < NUM_CONDITIONS:
            out[22 + cond_idx] = 1.0

        # [33..44] Base recipe condition probability distribution (11 dims)
        for i, p in enumerate(ctx.recipe.condition_probs):
            out[33 + i] = float(p)

        # [44..70] Buff durations & flags (26 dims)
        out[44] = state.inner_quiet / 10.0
        out[45] = 1.0 if state.inner_quiet == 10 else 0.0

        timed_buffs = (
            (state.muscle_memory, 7.0),
            (state.waste_not, 10.0),
            (state.veneration, 6.0),
            (state.innovation, 6.0),
            (state.great_strides, 5.0),
            (state.manipulation, 10.0),
            (state.final_appraisal, 7.0),
            (state.stellar_steady_hand, 5.0),
        )
        for idx, (val, denom) in enumerate(timed_buffs):
            out[46 + idx] = _clamp(val / denom, 0.0, 1.2)
            out[54 + idx] = 1.0 if val > 0 else 0.0

        delin_used = (
            int(state.heart_and_soul_used)
            + int(state.quick_innovation_used)
            + state.careful_obs_used
        )
        delin_left = max(0, ctx.stats.delineations - delin_used)
        out[62] = 1.0 if state.trained_perfection_active else 0.0
        out[63] = 1.0 if state.trained_perfection_used else 0.0
        out[64] = 1.0 if state.heart_and_soul_active else 0.0
        out[65] = 1.0 if state.heart_and_soul_used else 0.0
        out[66] = 1.0 if state.quick_innovation_used else 0.0
        out[67] = _clamp(min(3 - state.careful_obs_used, delin_left) / 3.0, 0.0, 1.0)
        out[68] = _clamp(state.stellar_steady_hand_charges / 3.0, 0.0, 1.0)
        out[69] = 1.0 if state.expedience_active else 0.0

        # [70..74] Combo state one-hot (4 dims)
        combo_idx = int(state.combo)
        if 0 <= combo_idx < 4:
            out[70 + combo_idx] = 1.0

        # [74..88] Tactical derived features (14 dims)
        eff_dur = (
            state.durability
            + state.manipulation * 5.0
            + (10.0 if state.trained_perfection_active else 0.0)
        )
        out[74] = _clamp(eff_dur / max_dur, 0.0, 2.0)
        out[75] = _clamp(eff_dur / 80.0, 0.0, 2.0)

        prog_mult = (
            1.0 + (1.0 if state.muscle_memory > 0 else 0.0) + (0.5 if state.veneration > 0 else 0.0)
        ) * (1.5 if state.condition == Condition.MALLEABLE else 1.0)
        cond_q = 1.0
        if state.condition == Condition.GOOD:
            cond_q = 1.75 if ctx.stats.splendorous_buff else 1.5
        elif state.condition == Condition.EXCELLENT:
            cond_q = 4.0
        elif state.condition == Condition.POOR:
            cond_q = 0.5
        qual_mult = (
            (1.0 + (1.0 if state.great_strides > 0 else 0.0) + (0.5 if state.innovation > 0 else 0.0))
            * (1.0 + 0.1 * state.inner_quiet)
            * cond_q
        )
        out[76] = _clamp(prog_mult / 3.75, 0.0, 1.5)
        out[77] = _clamp(qual_mult / 10.0, 0.0, 2.0)

        safe_prog_pot = 1.8 if ctx.stats.level >= 82 else (1.5 if ctx.stats.level >= 62 else 1.2)
        safe_cp_per_step = 7.0 if ctx.stats.level >= 62 else 0.0
        steps_safe_needed = (
            math.ceil(rem_prog / max(1.0, base_prog * safe_prog_pot)) if rem_prog > 0 else 0
        )
        est_dur_needed = steps_safe_needed * 10.0
        est_cp_needed = steps_safe_needed * safe_cp_per_step
        out[78] = _clamp((eff_dur - est_dur_needed) / max_dur, -1.0, 1.5)
        out[79] = _clamp((state.cp - est_cp_needed) / max_cp, -1.0, 1.5)
        one_shot_pot = 3.6 if ctx.stats.level >= 86 else (3.0 if ctx.stats.level >= 72 else safe_prog_pot)
        one_shot_prog = base_prog * one_shot_pot * prog_mult
        out[80] = 1.0 if (rem_prog <= one_shot_prog) else 0.0

        out[81] = 1.0 if state.condition == Condition.PLIANT else 0.0
        out[82] = 1.0 if state.condition in (Condition.STURDY, Condition.ROBUST) else 0.0
        out[83] = 1.0 if state.condition == Condition.MALLEABLE else 0.0
        out[84] = 1.0 if state.condition in (Condition.GOOD, Condition.EXCELLENT) else 0.0
        out[85] = 1.0 if state.condition == Condition.CENTERED else 0.0
        out[86] = 1.0 if state.condition == Condition.PRIMED else 0.0
        out[87] = 1.0 if state.condition in (Condition.GOOD_OMEN, Condition.ROBUST) else 0.0

        # [88..92] Level, over-level & starting quality features (4 dims)
        out[88] = _clamp(ctx.stats.level / 100.0, 0.0, 1.0)
        out[89] = _clamp((ctx.stats.level - ctx.recipe.job_level) / 50.0, -1.0, 1.0)
        out[90] = 1.0 if is_action_legal(state, ctx, Action.TRAINED_EYE, prune_noop=True) else 0.0
        out[91] = _clamp(ctx.starting_quality / max_qual, 0.0, 1.0)

        # [92..99] Fixed constant slots matching exit44_soup weights (7 dims)
        for offset, val in enumerate(_FIXED_OBJECTIVE_SLOTS):
            out[92 + offset] = val

        # [99..108] Exact single-step action preview gains relative to remaining max targets (9 dims)
        rem_prog_denom = max(rem_prog, 1.0)
        rem_qual_denom = max(rem_qual, 1.0)
        out[99] = _clamp(preview_progress_gain(state, ctx, Action.BASIC_SYNTHESIS) / rem_prog_denom, 0.0, 1.5)
        out[100] = _clamp(preview_progress_gain(state, ctx, Action.CAREFUL_SYNTHESIS) / rem_prog_denom, 0.0, 1.5)
        out[101] = _clamp(preview_progress_gain(state, ctx, Action.GROUNDWORK) / rem_prog_denom, 0.0, 1.5)
        out[102] = _clamp(preview_progress_gain(state, ctx, Action.RAPID_SYNTHESIS) / rem_prog_denom, 0.0, 1.5)
        out[103] = _clamp(preview_quality_gain(state, ctx, Action.BASIC_TOUCH) / rem_qual_denom, 0.0, 1.5)
        out[104] = _clamp(preview_quality_gain(state, ctx, Action.PREPARATORY_TOUCH) / rem_qual_denom, 0.0, 1.5)
        out[105] = _clamp(preview_quality_gain(state, ctx, Action.BYREGOTS_BLESSING) / rem_qual_denom, 0.0, 1.5)
        out[106] = _clamp(preview_progress_gain(state, ctx, Action.DELICATE_SYNTHESIS) / rem_prog_denom, 0.0, 1.5)
        out[107] = _clamp(preview_quality_gain(state, ctx, Action.DELICATE_SYNTHESIS) / rem_qual_denom, 0.0, 1.5)

        # [108..120] Target-quality & O(1) Raphael lookup features (12 dims)
        tq = max(float(ctx.target_quality), 1.0)
        out[108] = 1.0 if metrics is not None else 0.0
        out[109] = 1.0 if (metrics is not None and metrics.can_finish) else 0.0
        out[110] = _clamp(tq / max_qual, 0.0, 1.0)
        out[111] = _clamp(state.quality / tq, 0.0, 1.5)
        out[112] = _clamp(max(0.0, tq - state.quality) / tq, 0.0, 1.0)
        if metrics is not None:
            qub = float(metrics.quality_ub)
            slb = int(metrics.step_lb)
            slb_valid = 0 <= slb < 255
            out[113] = _clamp(qub / tq, 0.0, 1.5)
            out[114] = _clamp((tq - qub) / tq, -0.5, 1.5)
            out[115] = _clamp((tq - qub) / (10.0 * base_qual), -2.0, 3.0)
            out[116] = 1.0 if (metrics.can_finish and qub >= tq) else 0.0
            out[117] = _clamp(slb / 40.0, 0.0, 1.5) if slb_valid else 1.5
            out[118] = 1.0 if slb_valid else 0.0
            out[119] = (
                3.0
                if rem_prog <= 0.0
                else _clamp(float(metrics.finish_progress_ub) / rem_prog, 0.0, 3.0)
            )
        else:
            out[117] = 1.5

        # [120..131] Next-condition distribution after a reference normal rolling action (11 dims)
        for k, p in next_condition_dist(
            state.condition,
            state,
            ctx,
            Action.BASIC_TOUCH,
            prev_miracle_seconds=state.material_miracle_remaining_seconds,
        ):
            out[120 + int(k)] = float(p)
