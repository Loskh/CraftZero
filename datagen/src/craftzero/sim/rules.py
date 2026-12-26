from __future__ import annotations

import math
import struct
from dataclasses import replace

import numpy as np

from craftzero.sim.constants import (
    ACTION_DURATION_SEC,
    ACTION_LEVEL_REQ,
    NUM_ACTIONS,
    Action,
    ComboState,
    Condition,
)
from craftzero.sim.recipe import SimContext
from craftzero.sim.state import SimState

_ZERO_STEP_ACTIONS = frozenset(
    {
        Action.FINAL_APPRAISAL,
        Action.HEART_AND_SOUL,
        Action.CAREFUL_OBSERVATION,
        Action.QUICK_INNOVATION,
    }
)

_NO_CONDITION_ROLL_IN_GAME = frozenset(
    {
        Action.FINAL_APPRAISAL,
        Action.HEART_AND_SOUL,
        Action.QUICK_INNOVATION,
    }
)

_SKIP_BUFF_TICKS_ACTIONS = frozenset(
    {
        Action.FINAL_APPRAISAL,
        Action.HEART_AND_SOUL,
        Action.CAREFUL_OBSERVATION,
        Action.QUICK_INNOVATION,
    }
)

_SKIP_ON_FAIL_ACTIONS = frozenset(
    {
        Action.REFLECT,
        Action.MASTERS_MEND,
        Action.IMMACULATE_MEND,
        Action.MANIPULATION,
        Action.TRICKS_OF_THE_TRADE,
        Action.WASTE_NOT,
        Action.WASTE_NOT_2,
        Action.VENERATION,
        Action.INNOVATION,
        Action.GREAT_STRIDES,
        Action.FINAL_APPRAISAL,
        Action.TRAINED_PERFECTION,
        Action.OBSERVE,
        Action.HEART_AND_SOUL,
        Action.CAREFUL_OBSERVATION,
        Action.QUICK_INNOVATION,
        Action.STELLAR_STEADY_HAND,
        Action.TRAINED_EYE,
    }
)

_PROGRESS_ACTIONS = frozenset(
    {
        Action.BASIC_SYNTHESIS,
        Action.CAREFUL_SYNTHESIS,
        Action.RAPID_SYNTHESIS,
        Action.GROUNDWORK,
        Action.PRUDENT_SYNTHESIS,
        Action.INTENSIVE_SYNTHESIS,
        Action.MUSCLE_MEMORY,
    }
)

_QUALITY_ACTIONS = frozenset(
    {
        Action.BASIC_TOUCH,
        Action.STANDARD_TOUCH,
        Action.ADVANCED_TOUCH,
        Action.HASTY_TOUCH,
        Action.DARING_TOUCH,
        Action.BYREGOTS_BLESSING,
        Action.PRECISE_TOUCH,
        Action.PRUDENT_TOUCH,
        Action.PREPARATORY_TOUCH,
        Action.TRAINED_FINESSE,
        Action.REFINED_TOUCH,
        Action.REFLECT,
    }
)


def _fround(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


def _delineations_used(state: SimState) -> int:
    return (
        int(state.heart_and_soul_used)
        + int(state.quick_innovation_used)
        + state.careful_obs_used
    )


_ACTIONS = tuple(Action)
_BASE_CP = {
    Action.BASIC_SYNTHESIS: 0,
    Action.CAREFUL_SYNTHESIS: 7,
    Action.RAPID_SYNTHESIS: 0,
    Action.GROUNDWORK: 18,
    Action.PRUDENT_SYNTHESIS: 18,
    Action.INTENSIVE_SYNTHESIS: 6,
    Action.BASIC_TOUCH: 18,
    Action.HASTY_TOUCH: 0,
    Action.DARING_TOUCH: 0,
    Action.BYREGOTS_BLESSING: 24,
    Action.PRECISE_TOUCH: 18,
    Action.PRUDENT_TOUCH: 25,
    Action.PREPARATORY_TOUCH: 40,
    Action.TRAINED_FINESSE: 32,
    Action.REFINED_TOUCH: 24,
    Action.DELICATE_SYNTHESIS: 32,
    Action.MUSCLE_MEMORY: 6,
    Action.REFLECT: 6,
    Action.MASTERS_MEND: 88,
    Action.IMMACULATE_MEND: 112,
    Action.MANIPULATION: 96,
    Action.TRICKS_OF_THE_TRADE: 0,
    Action.WASTE_NOT: 56,
    Action.WASTE_NOT_2: 98,
    Action.VENERATION: 18,
    Action.INNOVATION: 18,
    Action.GREAT_STRIDES: 32,
    Action.FINAL_APPRAISAL: 1,
    Action.TRAINED_PERFECTION: 0,
    Action.OBSERVE: 7,
    Action.HEART_AND_SOUL: 0,
    Action.CAREFUL_OBSERVATION: 0,
    Action.QUICK_INNOVATION: 0,
    Action.STELLAR_STEADY_HAND: 0,
    Action.TRAINED_EYE: 250,
    Action.MATERIAL_MIRACLE: 0,
    Action.STANDARD_TOUCH: 32,
    Action.ADVANCED_TOUCH: 46,
}


def action_base_cp_cost(state: SimState, action: Action) -> int:
    if action == Action.STANDARD_TOUCH and state.combo == ComboState.BASIC_TOUCH:
        return 18
    if action == Action.ADVANCED_TOUCH and state.combo in (ComboState.STANDARD_TOUCH, ComboState.OBSERVE):
        return 18
    try:
        return _BASE_CP[action]
    except KeyError:
        raise ValueError(f"Unknown action: {action}") from None


def action_cp_cost(state: SimState, action: Action) -> int:
    base_cost = action_base_cp_cost(state, action)
    if state.condition == Condition.PLIANT:
        return math.ceil(base_cost / 2)
    return base_cost


def action_base_durability_cost(action: Action) -> int:
    if action in (Action.GROUNDWORK, Action.PREPARATORY_TOUCH):
        return 20
    if action in (Action.PRUDENT_SYNTHESIS, Action.PRUDENT_TOUCH):
        return 5
    if action in (
        Action.BASIC_SYNTHESIS,
        Action.CAREFUL_SYNTHESIS,
        Action.RAPID_SYNTHESIS,
        Action.INTENSIVE_SYNTHESIS,
        Action.BASIC_TOUCH,
        Action.STANDARD_TOUCH,
        Action.ADVANCED_TOUCH,
        Action.HASTY_TOUCH,
        Action.DARING_TOUCH,
        Action.BYREGOTS_BLESSING,
        Action.PRECISE_TOUCH,
        Action.REFINED_TOUCH,
        Action.DELICATE_SYNTHESIS,
        Action.MUSCLE_MEMORY,
        Action.REFLECT,
    ):
        return 10
    return 0


def action_durability_cost(state: SimState, action: Action) -> int:
    base_dur = action_base_durability_cost(action)
    if base_dur == 0:
        return 0
    if state.trained_perfection_active:
        return 0
    divider = 1
    if state.waste_not > 0:
        divider *= 2
    if state.condition in (Condition.STURDY, Condition.ROBUST):
        divider *= 2
    return math.ceil(base_dur / divider)


def action_success_rate(state: SimState, action: Action) -> int:
    if action in (Action.RAPID_SYNTHESIS, Action.HASTY_TOUCH, Action.DARING_TOUCH):
        if state.stellar_steady_hand > 0:
            return 100
        base = 50 if action == Action.RAPID_SYNTHESIS else 60
        if state.condition == Condition.CENTERED:
            return min(100, base + 25)
        return base
    return 100


def is_action_legal(
    state: SimState,
    ctx: SimContext,
    action: Action,
    *,
    prune_noop: bool = True,
) -> bool:
    if state.is_terminal(ctx):
        return False
    if prune_noop and state.step >= ctx.max_steps:
        return False
    if ctx.stats.level < ACTION_LEVEL_REQ[action]:
        return False

    if action == Action.MATERIAL_MIRACLE:
        return state.material_miracle_available
    if action == Action.MANIPULATION and not ctx.stats.manipulation:
        return False
    if action_cp_cost(state, action) > state.cp:
        return False

    if action in (Action.MUSCLE_MEMORY, Action.REFLECT):
        return state.step == 0

    if action == Action.TRAINED_EYE:
        if ctx.recipe.is_expert or state.step != 0:
            return False
        if (ctx.stats.level - ctx.recipe.job_level) < 10:
            return False
        if prune_noop and state.quality >= ctx.recipe.quality:
            return False
        return True

    if action in (Action.PRUDENT_SYNTHESIS, Action.PRUDENT_TOUCH):
        if state.waste_not > 0:
            return False

    if action in (Action.INTENSIVE_SYNTHESIS, Action.PRECISE_TOUCH, Action.TRICKS_OF_THE_TRADE):
        if not (
            state.heart_and_soul_active
            or state.condition in (Condition.GOOD, Condition.EXCELLENT)
        ):
            return False
        if prune_noop and action == Action.TRICKS_OF_THE_TRADE and state.cp >= ctx.stats.cp:
            return False

    if action == Action.DARING_TOUCH:
        return state.expedience_active

    if action == Action.HASTY_TOUCH and state.expedience_active:
        return False

    if action == Action.BYREGOTS_BLESSING:
        if state.inner_quiet < 1:
            return False
        if prune_noop and state.quality >= ctx.recipe.quality:
            return False

    if action == Action.TRAINED_FINESSE:
        if state.inner_quiet != 10:
            return False
        if prune_noop and state.quality >= ctx.recipe.quality:
            return False

    if action == Action.TRAINED_PERFECTION:
        return not state.trained_perfection_used

    if action == Action.HEART_AND_SOUL:
        if not ctx.stats.specialist or state.heart_and_soul_used:
            return False
        if _delineations_used(state) >= ctx.stats.delineations:
            return False
        if prune_noop and state.condition in (Condition.GOOD, Condition.EXCELLENT):
            return False

    if action == Action.CAREFUL_OBSERVATION:
        if not ctx.stats.specialist:
            return False
        if state.careful_obs_used >= 3:
            return False
        if _delineations_used(state) >= ctx.stats.delineations:
            return False

    if action == Action.QUICK_INNOVATION:
        if not ctx.stats.specialist or state.quick_innovation_used:
            return False
        if state.innovation > 0:
            return False
        if _delineations_used(state) >= ctx.stats.delineations:
            return False

    if action == Action.STELLAR_STEADY_HAND:
        if state.stellar_steady_hand_charges <= 0:
            return False
        if prune_noop and state.stellar_steady_hand >= 3:
            return False

    if prune_noop:
        if action in (Action.MASTERS_MEND, Action.IMMACULATE_MEND):
            if state.durability >= ctx.recipe.durability:
                return False
        if action == Action.FINAL_APPRAISAL:
            if state.final_appraisal > 0 or state.progress == 0:
                return False
        if action == Action.WASTE_NOT and state.waste_not >= 4:
            return False
        if action == Action.WASTE_NOT_2 and state.waste_not >= 8:
            return False
        if action == Action.VENERATION and state.veneration >= 4:
            return False
        if action == Action.INNOVATION and state.innovation >= 4:
            return False
        if action == Action.GREAT_STRIDES and state.great_strides >= 3:
            return False
        if action == Action.MANIPULATION and state.manipulation >= 8:
            return False
        if action == Action.OBSERVE and state.step >= ctx.max_steps - 1:
            return False

    return True


def legal_action_mask(
    state: SimState,
    ctx: SimContext,
    *,
    prune_noop: bool = True,
) -> np.ndarray:
    mask = np.zeros(NUM_ACTIONS, dtype=bool)
    if state.is_terminal(ctx) or (prune_noop and state.step >= ctx.max_steps):
        return mask
    for action in _ACTIONS:
        if is_action_legal(state, ctx, action, prune_noop=prune_noop):
            mask[action] = True
    return mask


def _progress_potency(state: SimState, ctx: SimContext, action: Action) -> int:
    level = ctx.stats.level
    if action == Action.BASIC_SYNTHESIS:
        return 120 if level >= 31 else 100
    if action == Action.CAREFUL_SYNTHESIS:
        return 180 if level >= 82 else 150
    if action == Action.RAPID_SYNTHESIS:
        return 500 if level >= 63 else 250
    if action == Action.GROUNDWORK:
        base_pot = 360 if level >= 86 else 300
        dur_cost = action_durability_cost(state, action)
        if state.trained_perfection_active or state.durability >= dur_cost:
            return base_pot
        return base_pot // 2
    if action == Action.PRUDENT_SYNTHESIS:
        return 180
    if action == Action.INTENSIVE_SYNTHESIS:
        return 400
    if action == Action.MUSCLE_MEMORY:
        return 300
    if action == Action.DELICATE_SYNTHESIS:
        return 150 if level >= 94 else 100
    return 0


def _quality_potency(state: SimState, action: Action) -> int:
    if action == Action.BASIC_TOUCH:
        return 100
    if action == Action.STANDARD_TOUCH:
        return 125
    if action == Action.ADVANCED_TOUCH:
        return 150
    if action == Action.HASTY_TOUCH:
        return 100
    if action == Action.DARING_TOUCH:
        return 150
    if action == Action.BYREGOTS_BLESSING:
        return min(100 + state.inner_quiet * 20, 300)
    if action == Action.PRECISE_TOUCH:
        return 150
    if action == Action.PRUDENT_TOUCH:
        return 100
    if action == Action.PREPARATORY_TOUCH:
        return 200
    if action == Action.TRAINED_FINESSE:
        return 100
    if action == Action.REFINED_TOUCH:
        return 100
    if action == Action.DELICATE_SYNTHESIS:
        return 100
    if action == Action.REFLECT:
        return 300
    return 0


def preview_progress_gain(state: SimState, ctx: SimContext, action: Action) -> int:
    """Exact progress gain if `action` succeeds in `state` (used by rules and encoder)."""
    potency = _progress_potency(state, ctx, action)
    if potency == 0:
        return 0
    buff_mod = 1.0
    if state.muscle_memory > 0:
        buff_mod += 1.0
    if state.veneration > 0:
        buff_mod += 0.5
    cond_mod = 1.5 if state.condition == Condition.MALLEABLE else 1.0
    efficiency = potency * buff_mod
    return math.floor((ctx.base_progress * cond_mod * efficiency) / 100.0)


def preview_quality_gain(state: SimState, ctx: SimContext, action: Action) -> int:
    """Exact quality gain if `action` succeeds in `state` (used by rules and encoder)."""
    if action == Action.TRAINED_EYE:
        return max(0, ctx.recipe.quality - state.quality)
    potency = _quality_potency(state, action)
    if potency == 0:
        return 0
    cond_mod = 1.0
    if state.condition == Condition.EXCELLENT:
        cond_mod = 4.0
    elif state.condition == Condition.POOR:
        cond_mod = 0.5
    elif state.condition == Condition.GOOD:
        cond_mod = 1.75 if ctx.stats.splendorous_buff else 1.5
    buff_mult = 1.0
    if state.great_strides > 0:
        buff_mult += 1.0
    if state.innovation > 0:
        buff_mult += 0.5
    buff_mod = (buff_mult * (100 + state.inner_quiet * 10)) / 100.0
    efficiency = _fround(potency * buff_mod)
    return math.floor((ctx.base_quality * cond_mod * efficiency) / 100.0)


def apply_action_outcome(
    state: SimState,
    ctx: SimContext,
    action: Action,
    succeeded: bool,
) -> SimState:
    """Apply deterministic outcome of an action BEFORE rolling next condition."""
    if action == Action.MATERIAL_MIRACLE:
        if not succeeded:
            return state
        if not state.material_miracle_available:
            raise ValueError("Material Miracle unavailable")
        return replace(state, material_miracle_available=False, material_miracle_remaining_seconds=45.)
    prog = state.progress
    qual = state.quality
    dur = state.durability
    cp = state.cp
    cond = Condition(state.condition)

    iq = state.inner_quiet
    mume = state.muscle_memory
    wn = state.waste_not
    ven = state.veneration
    inno = state.innovation
    gs = state.great_strides
    manip = state.manipulation
    fa = state.final_appraisal
    ssh = state.stellar_steady_hand

    tp_active = state.trained_perfection_active
    tp_used = state.trained_perfection_used
    hs_active = state.heart_and_soul_active
    hs_used = state.heart_and_soul_used
    qi_used = state.quick_innovation_used
    co_used = state.careful_obs_used
    ssh_charges = state.stellar_steady_hand_charges
    expedience = state.expedience_active
    combo = ComboState.NONE

    mume_applied_this_step = False
    wn_applied_this_step = False
    ven_applied_this_step = False
    inno_applied_this_step = False
    gs_applied_this_step = False
    manip_applied_this_step = False
    fa_applied_this_step = False
    ssh_applied_this_step = False
    expedience_applied_this_step = False

    primed_bonus = 2 if cond == Condition.PRIMED else 0

    if succeeded:
        if action in _PROGRESS_ACTIONS or action == Action.DELICATE_SYNTHESIS:
            prog += preview_progress_gain(state, ctx, action)
            if mume > 0:
                mume = 0
            if fa > 0 and prog >= ctx.recipe.progress:
                prog = min(prog, ctx.recipe.progress - 1)
                fa = 0

        if action == Action.TRAINED_EYE:
            qual = max(qual, ctx.recipe.quality)
        elif action in _QUALITY_ACTIONS or action == Action.DELICATE_SYNTHESIS:
            qual += preview_quality_gain(state, ctx, action)
            if gs > 0:
                gs = 0

            if action == Action.BYREGOTS_BLESSING:
                iq = 0
            elif action == Action.REFLECT:
                iq = min(10, iq + 2)
            elif action in (Action.PRECISE_TOUCH, Action.PREPARATORY_TOUCH):
                iq = min(10, iq + 2)
            elif action == Action.REFINED_TOUCH:
                extra = 1 if state.combo == ComboState.BASIC_TOUCH else 0
                iq = min(10, iq + 1 + extra)
            elif ctx.stats.level >= 11:
                iq = min(10, iq + 1)

            if action == Action.HASTY_TOUCH and ctx.stats.level >= 96:
                expedience = True
                expedience_applied_this_step = True

        if action == Action.MUSCLE_MEMORY:
            mume = 5 + primed_bonus
            mume_applied_this_step = True
        elif action == Action.MASTERS_MEND:
            dur = min(ctx.recipe.durability, dur + 30)
        elif action == Action.IMMACULATE_MEND:
            dur = ctx.recipe.durability
        elif action == Action.MANIPULATION:
            manip = 8 + primed_bonus
            manip_applied_this_step = True
        elif action == Action.TRICKS_OF_THE_TRADE:
            cp = min(ctx.stats.cp, cp + 20)
        elif action == Action.WASTE_NOT:
            wn = 4 + primed_bonus
            wn_applied_this_step = True
        elif action == Action.WASTE_NOT_2:
            wn = 8 + primed_bonus
            wn_applied_this_step = True
        elif action == Action.VENERATION:
            ven = 4 + primed_bonus
            ven_applied_this_step = True
        elif action == Action.INNOVATION:
            inno = 4 + primed_bonus
            inno_applied_this_step = True
        elif action == Action.GREAT_STRIDES:
            gs = 3 + primed_bonus
            gs_applied_this_step = True
        elif action == Action.FINAL_APPRAISAL:
            fa = 5 + primed_bonus
            fa_applied_this_step = True
        elif action == Action.TRAINED_PERFECTION:
            tp_active = True
            tp_used = True
        elif action == Action.HEART_AND_SOUL:
            hs_active = True
            hs_used = True
        elif action == Action.CAREFUL_OBSERVATION:
            co_used += 1
        elif action == Action.QUICK_INNOVATION:
            inno = 1 + primed_bonus
            qi_used = True
            inno_applied_this_step = True
        elif action == Action.STELLAR_STEADY_HAND:
            ssh = 3 + primed_bonus
            ssh_applied_this_step = True
            if ssh_charges > 0:
                ssh_charges -= 1

    if succeeded:
        if action == Action.BASIC_TOUCH:
            combo = ComboState.BASIC_TOUCH
        elif action == Action.STANDARD_TOUCH and state.combo == ComboState.BASIC_TOUCH:
            combo = ComboState.STANDARD_TOUCH
        elif action == Action.OBSERVE:
            combo = ComboState.OBSERVE

    raw_dur_cost = action_durability_cost(state, action)
    if state.trained_perfection_active and action_base_durability_cost(action) > 0:
        tp_active = False
    else:
        dur -= raw_dur_cost

    cp -= action_cp_cost(state, action)

    reached_terminal = prog >= ctx.recipe.progress or dur <= 0
    skips_ticks = action in _SKIP_BUFF_TICKS_ACTIONS
    skip_on_fail = (not succeeded) and (action in _SKIP_ON_FAIL_ACTIONS)

    if not reached_terminal and not skips_ticks and not skip_on_fail:
        if (
            hs_active
            and cond not in (Condition.GOOD, Condition.EXCELLENT)
            and action
            in (Action.INTENSIVE_SYNTHESIS, Action.PRECISE_TOUCH, Action.TRICKS_OF_THE_TRADE)
        ):
            hs_active = False

        if manip > 0 and not manip_applied_this_step:
            dur = min(ctx.recipe.durability, dur + 5)

        if mume > 0 and not mume_applied_this_step:
            mume -= 1
        if wn > 0 and not wn_applied_this_step:
            wn -= 1
        if ven > 0 and not ven_applied_this_step:
            ven -= 1
        if inno > 0 and not inno_applied_this_step:
            inno -= 1
        if gs > 0 and not gs_applied_this_step:
            gs -= 1
        if manip > 0 and not manip_applied_this_step:
            manip -= 1
        if fa > 0 and not fa_applied_this_step:
            fa -= 1
        if ssh > 0 and not ssh_applied_this_step:
            ssh -= 1
        if expedience and not expedience_applied_this_step:
            expedience = False

    new_step = state.step if action in _ZERO_STEP_ACTIONS else state.step + 1

    return SimState(
        step=new_step,
        progress=prog,
        quality=qual,
        durability=dur,
        cp=cp,
        condition=state.condition,
        inner_quiet=iq,
        muscle_memory=mume,
        waste_not=wn,
        veneration=ven,
        innovation=inno,
        great_strides=gs,
        manipulation=manip,
        final_appraisal=fa,
        stellar_steady_hand=ssh,
        trained_perfection_active=tp_active,
        trained_perfection_used=tp_used,
        heart_and_soul_active=hs_active,
        heart_and_soul_used=hs_used,
        quick_innovation_used=qi_used,
        careful_obs_used=co_used,
        stellar_steady_hand_charges=ssh_charges,
        expedience_active=expedience,
        combo=int(combo),
        material_miracle_available=state.material_miracle_available,
        material_miracle_remaining_seconds=max(0., round(
            state.material_miracle_remaining_seconds - ACTION_DURATION_SEC[action] - ctx.decision_delay, 6)) if state.material_miracle_remaining_seconds else 0.,
    )


# Community table row 2. Activation refreshes immediately; expiry is checked at cast time.
MIRACLE_DIST = ((Condition.GOOD,.15),(Condition.CENTERED,.20),(Condition.STURDY,.20),
                (Condition.PLIANT,.15),(Condition.MALLEABLE,.15),(Condition.PRIMED,.15))


def next_condition_dist(
    prev_condition: int,
    next_state: SimState,
    ctx: SimContext,
    action: Action,
    prev_miracle_seconds: float | None = None,
) -> tuple[tuple[Condition, float], ...]:
    if next_state.is_terminal(ctx):
        return ((Condition(prev_condition), 1.0),)

    if action in _NO_CONDITION_ROLL_IN_GAME:
        return ((Condition(prev_condition), 1.0),)

    if action == Action.MATERIAL_MIRACLE:
        if next_state.material_miracle_remaining_seconds > 0:
            return MIRACLE_DIST
        return ((Condition(prev_condition), 1.0),)

    if prev_miracle_seconds is not None:
        if prev_miracle_seconds > ctx.decision_delay:
            return MIRACLE_DIST
    elif next_state.material_miracle_remaining_seconds > 0:
        return MIRACLE_DIST
    prev = Condition(prev_condition)
    if prev == Condition.EXCELLENT:
        return ((Condition.POOR, 1.0),)
    if prev == Condition.GOOD_OMEN:
        return ((Condition.GOOD, 1.0),)
    if prev == Condition.ROBUST:
        return ((Condition.STURDY, 1.0),)

    if ctx.recipe.force_normal and prev in (Condition.GOOD, Condition.POOR):
        return ((Condition.NORMAL, 1.0),)
    return ctx.active_conditions


def chance_outcomes(
    state: SimState,
    ctx: SimContext,
    action: Action,
) -> list[tuple[float, SimState]]:
    succ_rate = action_success_rate(state, action)
    if succ_rate >= 100:
        branches = [(1.0, apply_action_outcome(state, ctx, action, True))]
    elif succ_rate <= 0:
        branches = [(1.0, apply_action_outcome(state, ctx, action, False))]
    else:
        p_succ = succ_rate / 100.0
        branches = [
            (p_succ, apply_action_outcome(state, ctx, action, True)),
            (1.0 - p_succ, apply_action_outcome(state, ctx, action, False)),
        ]

    merged: dict[SimState, float] = {}
    for p_branch, intermediate in branches:
        cond_dist = next_condition_dist(
            state.condition,
            intermediate,
            ctx,
            action,
            prev_miracle_seconds=state.material_miracle_remaining_seconds,
        )
        for cond, p_cond in cond_dist:
            ns = replace(intermediate, condition=int(cond))
            merged[ns] = merged.get(ns, 0.0) + p_branch * p_cond

    return [(prob, st) for st, prob in merged.items()]


def sample_next_condition(
    prev_condition: int,
    next_state: SimState,
    ctx: SimContext,
    action: Action,
    rng: np.random.Generator,
    prev_miracle_seconds: float | None = None,
) -> Condition:
    dist = next_condition_dist(
        prev_condition,
        next_state,
        ctx,
        action,
        prev_miracle_seconds=prev_miracle_seconds,
    )
    if len(dist) == 1:
        return dist[0][0]
    u = float(rng.random())
    acc = 0.0
    for cond, prob in dist:
        acc += prob
        if u < acc:
            return cond
    return dist[-1][0]


def sample_step(
    state: SimState,
    ctx: SimContext,
    action: Action,
    rng: np.random.Generator,
) -> tuple[SimState, bool]:
    succ_rate = action_success_rate(state, action)
    if succ_rate >= 100:
        succeeded = True
    elif succ_rate <= 0:
        succeeded = False
    else:
        succeeded = float(rng.random()) * 100.0 <= succ_rate

    intermediate = apply_action_outcome(state, ctx, action, succeeded)
    next_cond = sample_next_condition(
        state.condition,
        intermediate,
        ctx,
        action,
        rng,
        prev_miracle_seconds=state.material_miracle_remaining_seconds,
    )
    if next_cond == intermediate.condition:
        return intermediate, succeeded

    ns = replace(intermediate, condition=int(next_cond))
    return ns, succeeded


def apply_observed_transition(
    state: SimState,
    ctx: SimContext,
    action: Action,
    succeeded: bool,
    observed_condition: Condition,
) -> SimState:
    intermediate = apply_action_outcome(state, ctx, action, succeeded)
    if int(observed_condition) == intermediate.condition:
        return intermediate
    return replace(intermediate, condition=int(observed_condition))
