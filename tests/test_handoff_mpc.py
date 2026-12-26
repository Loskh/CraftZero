from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

from craftzero.raphael.midstate_solver import MidstateSolution
from craftzero.sim.constants import Action, Condition
from craftzero.sim.recipe import SimContext
from craftzero.sim.rules import apply_observed_transition
from craftzero.sim.state import SimState
from craftzero.v4.handoff import (
    AsyncCertificateProbe,
    HandoffConfig,
    StrictHandoffController,
    robust_dominated,
)
from craftzero.v4.panels import panel


def _fake_sol(actions, *, solved=True, final_quality=10000, status="solved"):
    return MidstateSolution(
        solved=solved,
        actions=tuple(actions),
        final_quality=final_quality,
        capped_quality=final_quality,
        steps=len(actions),
        duration=len(actions) * 2,
        optimal=solved,
        solve_ms=1.0,
        inserted_nodes=10,
        processed_nodes=10,
        status=status,
    )


def test_below_threshold_never_triggers_handoff_or_solver_call():
    c, _ = panel("val_7x")[0].contexts()
    s = replace(SimState.initial(c), step=5, progress=1000, quality=500)
    calls = 0

    class FakeHandle:
        def solve_from(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            return _fake_sol([Action.BASIC_SYNTHESIS])

    from craftzero.v4 import handoff as mod

    orig = mod.MidstateSolverHandle
    try:
        mod.MidstateSolverHandle = FakeHandle  # type: ignore[misc]
        oracle = SimpleNamespace(handle_norm=FakeHandle(), handle_adv=None)
        ev = SimpleNamespace(
            query_metrics=lambda st, ctx: SimpleNamespace(
                can_finish=True, quality_ub=ctx.target_quality - 1, step_lb=4
            )
        )
        ctrl = StrictHandoffController(c, oracle, ev)
        assert ctrl.advise(s) is None
        assert calls == 0

        # Also test not can_finish even if qub >= target_quality.
        ev2 = SimpleNamespace(
            query_metrics=lambda st, ctx: SimpleNamespace(
                can_finish=False, quality_ub=ctx.target_quality + 1000, step_lb=4
            )
        )
        ctrl2 = StrictHandoffController(c, oracle, ev2)
        assert ctrl2.advise(s) is None
        assert calls == 0
    finally:
        mod.MidstateSolverHandle = orig  # type: ignore[misc]


def test_regular_4color_never_hands_off_on_poor_vulnerable_route():
    # Regular 4-color recipe (has Poor condition)
    x = next(z for z in panel("val") if not z.contexts()[0].recipe.is_expert and z.contexts()[0].recipe.conditions_flag == 15)
    c, _ = x.contexts()
    c = replace(c, recipe=replace(c.recipe, progress=1), target_quality=c.base_quality, starting_quality=0)
    s = SimState.initial(c)

    # Normal sequence reaches target_quality (Observe -> Observe -> BasicTouch -> BasicSynthesis),
    # BUT Excellent -> Poor on BasicTouch halves quality below target_quality!
    vuln_seq = (Action.OBSERVE, Action.OBSERVE, Action.BASIC_TOUCH, Action.BASIC_SYNTHESIS)
    assert not robust_dominated(s, c, vuln_seq)

    # Safe sequence from Normal: GreatStrides -> ByregotsBlessing -> BasicSynthesis
    # (from Normal, next turn can be Excellent/Good/Normal, never Poor on Byregot!)
    safe_s = replace(s, inner_quiet=5, quality=0)
    safe_seq = (Action.GREAT_STRIDES, Action.BYREGOTS_BLESSING, Action.BASIC_SYNTHESIS)
    assert robust_dominated(safe_s, c, safe_seq)

    from craftzero.v4 import handoff as mod

    orig = mod.MidstateSolverHandle
    try:

        class FakeHandle:
            def __init__(self, seq):
                self._seq = seq

            def solve_from(self, *args, **kwargs):
                return _fake_sol(self._seq, final_quality=c.target_quality)

            def can_finish(self, st):
                return True

            def quality_upper_bound(self, st):
                return c.target_quality

            def step_lower_bound(self, st, allow_extend=False):
                return 3

        mod.MidstateSolverHandle = FakeHandle  # type: ignore[misc]
        ev = SimpleNamespace(
            query_metrics=lambda st, ctx: SimpleNamespace(
                can_finish=True, quality_ub=ctx.target_quality, step_lb=3
            )
        )
        ctrl_vuln = StrictHandoffController(c, SimpleNamespace(handle_norm=FakeHandle(vuln_seq), handle_adv=None), ev)
        assert ctrl_vuln.advise(s) is None
        assert ctrl_vuln.probe_hits == 0

        ctrl_safe = StrictHandoffController(c, SimpleNamespace(handle_norm=FakeHandle(safe_seq), handle_adv=None), ev)
        assert ctrl_safe.advise(safe_s) == Action.GREAT_STRIDES
        assert ctrl_safe.probe_hits == 1
    finally:
        mod.MidstateSolverHandle = orig  # type: ignore[misc]


def test_expert_malleable_early_finish_rejected_and_sturdy_pliant_dominated():
    # Expert recipe with Malleable (flag includes bit for MALLEABLE=5)
    exp_case = next(z for z in panel("val_7x") if z.contexts()[0].recipe.is_expert and (z.contexts()[0].recipe.conditions_flag & (1 << int(Condition.MALLEABLE))))
    c_exp, _ = exp_case.contexts()
    # Set progress so Normal BasicSynthesis (1.2x) leaves 1 progress, but Malleable (1.8x) finishes early!
    rem = int(c_exp.base_progress * 1.4)
    s_early = replace(
        SimState.initial(c_exp),
        step=5,
        progress=c_exp.recipe.progress - rem,
        quality=0,
        durability=40,
        cp=300,
        condition=int(Condition.NORMAL),
    )
    # Observe -> BasicSynthesis -> BasicTouch -> BasicSynthesis risks Malleable early finish.
    assert not robust_dominated(s_early, c_exp, (Action.OBSERVE, Action.BASIC_SYNTHESIS, Action.BASIC_TOUCH, Action.BASIC_SYNTHESIS))

    # Expert recipe without Poor/Malleable (36979 has flags for NORMAL, GOOD, STURDY, PLIANT, etc.):
    # verify monotone dominance handles state blowup cleanly AND respects Groundwork dur<20 guard.
    case_36979 = next(z for z in panel("val_7x") if z.rid == 36979)
    c_m, _ = case_36979.contexts()
    s_gw = replace(
        SimState.initial(c_m),
        step=10,
        progress=c_m.recipe.progress - c_m.base_progress * 3,
        quality=c_m.target_quality,
        durability=25,
        cp=200,
        condition=int(Condition.NORMAL),
    )
    # If Groundwork hits at dur=25 (>=20), full 3.6x progress finishes in 1 step!
    assert robust_dominated(s_gw, c_m, (Action.GROUNDWORK,))
    # At dur=10 (<20), Groundwork gives half progress (1.8x) and does NOT finish in 1 step.
    assert not robust_dominated(replace(s_gw, durability=10), c_m, (Action.GROUNDWORK,))

    # Ensure Sturdy/Pliant branching over repeated Observation+Touch does NOT falsely fail dominance.
    c_no_poor = SimContext.create(
        replace(c_m.recipe, progress=100, quality=100, conditions_flag=(1 << int(Condition.NORMAL)) | (1 << int(Condition.STURDY)) | (1 << int(Condition.PLIANT))),
        c_m.stats,
        target_quality=100,
    )
    s_np = replace(SimState.initial(c_no_poor), step=1, durability=60, cp=400)
    seq_np = (Action.OBSERVE,) * 12 + (Action.BASIC_TOUCH, Action.BASIC_SYNTHESIS)
    # Without dominance this creates 3^12 = 531,441 states; with dominance it finishes in milliseconds!
    assert robust_dominated(s_np, c_no_poor, seq_np, limit=32)


def test_post_handoff_zero_search_compression_and_fallback():
    x = next(z for z in panel("val_7x") if z.rid == 36979)
    c, _ = x.contexts()
    s0 = replace(
        SimState.initial(c),
        step=5,
        progress=c.recipe.progress - int(c.base_progress * 2.5),
        quality=c.target_quality - int(c.base_quality * 1.5),
        durability=50,
        cp=400,
        inner_quiet=5,
        condition=int(Condition.NORMAL),
    )
    # Initial locked sequence: Observe -> PreparatoryTouch -> Groundwork (3 steps)
    seq_long = (Action.OBSERVE, Action.PREPARATORY_TOUCH, Action.GROUNDWORK)
    assert robust_dominated(s0, c, seq_long)

    # On Good, PreciseTouch -> Groundwork (2 steps) or directly shorter if solved!
    s1_good = apply_observed_transition(s0, c, Action.OBSERVE, True, Condition.GOOD)
    s1_norm = apply_observed_transition(s0, c, Action.OBSERVE, True, Condition.NORMAL)
    short_tail = (Action.GROUNDWORK,)

    from craftzero.v4 import handoff as mod

    orig = mod.MidstateSolverHandle
    try:
        solve_calls = 0

        class FakeHandle:
            def solve_from(self, st, **kwargs):
                nonlocal solve_calls
                solve_calls += 1
                if st.quality >= c.target_quality:
                    return _fake_sol(short_tail, final_quality=st.quality)
                return _fake_sol(seq_long, final_quality=c.target_quality)

            def can_finish(self, st):
                return True

            def quality_upper_bound(self, st):
                return c.target_quality

            def step_lower_bound(self, st, allow_extend=False):
                return 1 if st.quality >= c.target_quality else 3

        mod.MidstateSolverHandle = FakeHandle  # type: ignore[misc]
        ev = SimpleNamespace(
            query_metrics=lambda st, ctx: SimpleNamespace(
                can_finish=True, quality_ub=ctx.target_quality, step_lb=3
            )
        )
        ctrl = StrictHandoffController(c, SimpleNamespace(handle_norm=FakeHandle(), handle_adv=None), ev)
        # Lock on s0
        a0 = ctrl.advise(s0)
        assert a0 == Action.OBSERVE
        calls_after_lock = solve_calls

        # Normal successor executes next step with ZERO solver calls
        a1 = ctrl.advise(s1_norm)
        assert a1 == Action.PREPARATORY_TOUCH
        assert solve_calls == calls_after_lock

        # Test deviation fallback: unexpected CP/durability clears lock and returns None
        s_dev = replace(s1_norm, cp=s1_norm.cp - 20)
        # Re-lock from s0 to verify deviation directly
        ctrl.reset()
        assert ctrl.advise(s0) == Action.OBSERVE
        ev_below = SimpleNamespace(
            query_metrics=lambda st, ctx: SimpleNamespace(
                can_finish=True, quality_ub=ctx.target_quality - 1, step_lb=3
            )
        )
        ctrl.evaluator = ev_below
        assert ctrl.advise(s_dev) is None
        assert ctrl.fallbacks == 1

        # Test favorable condition compression when locked: s1_good compresses (PreparatoryTouch, Groundwork)
        ctrl.reset()
        ctrl.evaluator = ev
        assert ctrl.advise(s0) == Action.OBSERVE
        # On Good, PreciseTouch boosts quality; check whether s1_good actually has a shorter verified sequence
        a_good = ctrl.advise(s1_good)
        assert a_good is not None
        assert ctrl.handoff_turns >= 2
    finally:
        mod.MidstateSolverHandle = orig  # type: ignore[misc]


def test_async_certificate_probe_mock_safe_and_non_blocking():
    c, _ = panel("val_7x")[0].contexts()
    probe = AsyncCertificateProbe(c, SimpleNamespace(handle_norm=None), HandoffConfig())
    assert probe.done is True
    assert probe.get_route() is None
    probe.cancel()
