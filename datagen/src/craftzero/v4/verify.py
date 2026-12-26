"""Conservative feasibility certificates. Failure to verify means unknown."""

from dataclasses import replace

from craftzero.sim.rules import (
    action_success_rate,
    apply_action_outcome,
    chance_outcomes,
    is_action_legal,
)
from craftzero.sim.state import SimState


def goal(s, c):
    return s.is_completed(c) and s.quality >= c.target_quality


def white(s, c, actions):
    for a in actions:
        if goal(s, c):
            return True
        if (
            s.step >= c.max_steps
            or not is_action_legal(s, c, a, prune_noop=False)
            or action_success_rate(s, a) != 100
        ):
            return False
        s = replace(apply_action_outcome(s, c, a, True), condition=0)
    return goal(s, c)


def robust(s, c, actions, limit=256):
    # Fixed suffix only. Keep the worst quality among states identical in
    # every other field. Legality below uses unpruned game rules.
    states = [s]
    for a in actions:
        todo = {}
        for x in states:
            if goal(x, c):
                continue
            if x.step >= c.max_steps or not is_action_legal(x, c, a, prune_noop=False):
                return False
            for _, y in chance_outcomes(x, c, a):
                if goal(y, c):
                    continue
                if y.is_terminal(c):
                    return False
                key = replace(y, quality=0)
                if key not in todo or y.quality < todo[key].quality:
                    todo[key] = y
                if len(todo) > limit:
                    return False
        states = todo.values()
        if not states:
            return True
    return not states


def evidence(c, oracle, ms=180, nodes=60000):
    s = SimState.initial(c)
    sol = oracle.handle_norm.solve_from(
        s,
        min_quality=c.target_quality,
        allow_non_max_quality_override=False,
        max_nodes=nodes,
        timeout_ms=ms,
    )
    return check_route(c, sol.actions, sol.status)


def check_route(c, actions, status="replayed"):
    s = SimState.initial(c)
    ok = bool(actions) and white(s, c, actions)
    safe = ok and robust(s, c, actions)
    info = dict(
        status=status,
        white=ok,
        guarantee=safe,
        reason="" if safe else "no verified universal suffix",
        actions=list(actions) if ok else [],
    )
    if ok:
        lo, hi = 0, s.cp
        while lo < hi:
            mid = (lo + hi) // 2
            cheaper = replace(c, stats=replace(c.stats, cp=mid))
            if white(replace(s, cp=mid), cheaper, actions):
                hi = mid
            else:
                lo = mid + 1
        margin = 1 - lo / max(s.cp, 1)
        info.update(
            min_route_cp=lo,
            margin=margin,
            difficulty="near" if margin < 0.08 else "medium" if margin < 0.25 else "ample",
        )
    else:
        info["difficulty"] = "unknown"
    return info
