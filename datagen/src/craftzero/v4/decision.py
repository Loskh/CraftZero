"""Shared safe opener and post-target deterministic finish fast paths."""

from craftzero.sim.constants import Action
from craftzero.sim.rules import action_success_rate, apply_action_outcome, is_action_legal


def finish(s, c, oracle):
    for a in (
        Action.BASIC_SYNTHESIS,
        Action.CAREFUL_SYNTHESIS,
        Action.INTENSIVE_SYNTHESIS,
        Action.GROUNDWORK,
        Action.MUSCLE_MEMORY,
        Action.RAPID_SYNTHESIS,
    ):
        if (
            is_action_legal(s, c, a)
            and action_success_rate(s, a) == 100
            and apply_action_outcome(s, c, a, True).is_completed(c)
        ):
            return a
    if oracle.finish_solver is None:
        return None
    seq = oracle.finish_solver.find_finish_sequence(s)
    return seq[0] if seq and is_action_legal(s, c, seq[0]) else None


def fixed_advice(s, c, oracle):
    if (
        s.quality < c.target_quality
        and is_action_legal(s, c, Action.TRAINED_EYE)
        and oracle.finish_solver is not None
        and oracle.finish_solver.is_action_safe(s, Action.TRAINED_EYE)
    ):
        return Action.TRAINED_EYE, "opener"
    if s.quality >= c.target_quality:
        step = finish(s, c, oracle)
        if step is not None:
            return step, "finish"
    return None, None
