from __future__ import annotations

import ctypes
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from craftzero.sim.constants import NUM_ACTIONS, Action, ComboState, Condition
from craftzero.sim.recipe import SimContext
from craftzero.sim.rules import (
    action_success_rate,
    apply_action_outcome,
    apply_observed_transition,
    is_action_legal,
    legal_action_mask,
)
from craftzero.sim.state import SimState

FinishKey = tuple[int, int, int, int, int, int, int, bool, bool, int, bool]

FINISH_BASE_ACTIONS: tuple[Action, ...] = (
    Action.VENERATION,
    Action.GROUNDWORK,
    Action.CAREFUL_SYNTHESIS,
    Action.BASIC_SYNTHESIS,
    Action.PRUDENT_SYNTHESIS,
    Action.TRAINED_PERFECTION,
    Action.WASTE_NOT,
    Action.WASTE_NOT_2,
    Action.MANIPULATION,
    Action.IMMACULATE_MEND,
    Action.MASTERS_MEND,
)

_HIGH_CP_ACTIONS: frozenset[Action] = frozenset(
    {
        Action.WASTE_NOT,
        Action.MASTERS_MEND,
        Action.MANIPULATION,
        Action.WASTE_NOT_2,
        Action.IMMACULATE_MEND,
        Action.TRAINED_EYE,
        Action.FINAL_APPRAISAL,
    }
)
_HIGH_DUR_ACTIONS: frozenset[Action] = frozenset(
    {
        Action.GROUNDWORK,
        Action.PREPARATORY_TOUCH,
    }
)
_HIGH_RES_ACTIONS: frozenset[Action] = _HIGH_CP_ACTIONS | _HIGH_DUR_ACTIONS
_GT_18CP_OR_20DUR_ACTIONS: frozenset[Action] = _HIGH_RES_ACTIONS | frozenset(
    {
        Action.STANDARD_TOUCH,
        Action.ADVANCED_TOUCH,
        Action.BYREGOTS_BLESSING,
        Action.PRUDENT_TOUCH,
        Action.TRAINED_FINESSE,
        Action.REFINED_TOUCH,
        Action.DELICATE_SYNTHESIS,
        Action.GREAT_STRIDES,
    }
)
_MAX_CP_ACTIONS: frozenset[Action] = frozenset({Action.TRAINED_EYE, Action.FINAL_APPRAISAL})

_RUST_LIB: ctypes.CDLL | None = None
_RUST_LIB_PROBED = False


def _load_rust_lib() -> ctypes.CDLL | None:
    global _RUST_LIB, _RUST_LIB_PROBED
    if _RUST_LIB_PROBED:
        return _RUST_LIB
    _RUST_LIB_PROBED = True

    unified_name = (
        "craftzero_solver.dll"
        if sys.platform == "win32"
        else ("libcraftzero_solver.dylib" if sys.platform == "darwin" else "libcraftzero_solver.so")
    )

    bundle_dir = getattr(sys, "_MEIPASS", None)
    if getattr(sys, "frozen", False) and bundle_dir:
        dll_path = Path(bundle_dir) / unified_name
    else:
        from craftzero.paths import find_repo_root

        repo_root = find_repo_root(Path(__file__).resolve())
        dll_path = repo_root / "inference" / "target" / "release" / unified_name
    if not dll_path.exists():
        return None
    try:
        lib = ctypes.CDLL(str(dll_path))
        lib.finish_solver_new.argtypes = [
            ctypes.c_uint16,
            ctypes.c_uint16,
            ctypes.c_uint16,
            ctypes.c_uint16,
            ctypes.c_uint8,
            ctypes.c_uint8,
        ]
        lib.finish_solver_new.restype = ctypes.c_void_p
        lib.finish_solver_free.argtypes = [ctypes.c_void_p]
        lib.finish_solver_free.restype = None
        lib.finish_solver_can_reach.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint16,
            ctypes.c_uint16,
            ctypes.c_uint16,
            ctypes.c_uint8,
            ctypes.c_uint8,
            ctypes.c_uint8,
            ctypes.c_uint8,
            ctypes.c_uint8,
            ctypes.c_uint8,
            ctypes.c_uint8,
            ctypes.c_uint8,
            ctypes.c_uint8,
            ctypes.c_uint8,
        ]
        lib.finish_solver_can_reach.restype = ctypes.c_uint8
        _RUST_LIB = lib
    except Exception:
        _RUST_LIB = None
    return _RUST_LIB


class FinishSolver:
    """Lazy-memoized worst-case (Normal condition) progress-completion feasibility solver."""

    def __init__(self, ctx: SimContext, *, use_rust: bool = True) -> None:
        self.ctx = ctx
        self.target = ctx.recipe.progress
        self.max_dur = ctx.recipe.durability

        self._lb: dict[FinishKey, int] = {}
        self._ub: dict[FinishKey, int] = {}
        self._bounded_cache: dict[tuple[FinishKey, int, int], bool] = {}
        self._fa_cache: dict[tuple[int, int, int, int, int, int, int, int, int, bool, bool, int, bool, int], bool] = {}
        self._can_finish_memo: dict[tuple[int, int, int, int, int, int, int, int, bool, bool, int, bool, int], bool] = {}
        self._safe_mask_cache: dict[tuple, tuple[np.ndarray, bool]] = {}

        self._rust_lib = _load_rust_lib() if use_rust else None
        self._rust_ptr: int | None = None
        if self._rust_lib is not None and ctx.recipe.progress <= 65535:
            self._rust_ptr = int(
                self._rust_lib.finish_solver_new(
                    min(65535, ctx.stats.cp),
                    min(65535, ctx.recipe.durability),
                    min(65535, ctx.recipe.progress),
                    min(65535, ctx.base_progress),
                    min(255, ctx.stats.level),
                    min(255, ctx.recipe.stellar_steady_hand_charges),
                )
            ) or None

        def _hit_prog(act: Action, *, ven: bool = False) -> int:
            st = SimState(
                step=0 if act == Action.MUSCLE_MEMORY else 1,
                durability=max(20, self.max_dur),
                cp=500,
                veneration=4 if ven else 0,
                stellar_steady_hand=3 if act == Action.RAPID_SYNTHESIS else 0,
            )
            if not is_action_legal(st, ctx, act, prune_noop=False):
                return 0
            return apply_action_outcome(st, ctx, act, True).progress

        self.p_basic = _hit_prog(Action.BASIC_SYNTHESIS)
        self.p_basic_ven = _hit_prog(Action.BASIC_SYNTHESIS, ven=True)
        self.p_careful = _hit_prog(Action.CAREFUL_SYNTHESIS)
        self.p_careful_ven = _hit_prog(Action.CAREFUL_SYNTHESIS, ven=True)
        self.p_gw = _hit_prog(Action.GROUNDWORK)
        self.p_gw_ven = _hit_prog(Action.GROUNDWORK, ven=True)
        self.p_prud = _hit_prog(Action.PRUDENT_SYNTHESIS)
        self.p_prud_ven = _hit_prog(Action.PRUDENT_SYNTHESIS, ven=True)
        self.p_rapid = _hit_prog(Action.RAPID_SYNTHESIS)
        self.p_rapid_ven = _hit_prog(Action.RAPID_SYNTHESIS, ven=True)
        self.p_mume = _hit_prog(Action.MUSCLE_MEMORY)

        lam_min = max((self.max_dur - 1) / 112.0, 80.0 / 98.0, 40.0 / 96.0)
        self.lambdas = (lam_min, lam_min * 1.35, lam_min * 2.0, lam_min * 4.0)

        def _max_rate(lam: float, allow_rapid: bool) -> float:
            candidates = [
                (self.p_basic, 10, 0.0),
                (self.p_basic_ven, 10, 4.5),
                (self.p_careful, 10, 7.0),
                (self.p_careful_ven, 10, 11.5),
                (self.p_gw, 20, 18.0),
                (self.p_gw_ven, 20, 22.5),
                (self.p_prud, 5, 18.0),
                (self.p_prud_ven, 5, 22.5),
            ]
            if allow_rapid:
                candidates.append((self.p_rapid, 10, 0.0))
                candidates.append((self.p_rapid_ven, 10, 4.5))
            return max((p / (d + lam * c) for p, d, c in candidates if p > 0), default=0.0)

        self.rates_no_ssh = tuple(_max_rate(lam, False) for lam in self.lambdas)
        self.rates_ssh = tuple(_max_rate(lam, True) for lam in self.lambdas)
        self.ven_bonus_no_ssh = (
            max(
                self.p_gw_ven - self.p_gw,
                self.p_careful_ven - self.p_careful,
                self.p_prud_ven - self.p_prud,
                self.p_basic_ven - self.p_basic,
                0,
            )
            + 1
        )
        self.ven_bonus_ssh = max(self.ven_bonus_no_ssh, self.p_rapid_ven - self.p_rapid + 1)
        self.mume_bonus_no_ssh = max(self.p_gw, self.p_careful, self.p_prud, self.p_basic) + 2
        self.mume_bonus_ssh = max(self.mume_bonus_no_ssh, self.p_rapid + 2)

    def __del__(self) -> None:
        ptr = getattr(self, "_rust_ptr", None)
        lib = getattr(self, "_rust_lib", None)
        if ptr and lib is not None:
            try:
                lib.finish_solver_free(ptr)
            except Exception:
                pass
            self._rust_ptr = None

    @staticmethod
    def _key(state: SimState) -> FinishKey:
        return (
            state.durability,
            state.cp,
            state.muscle_memory,
            state.waste_not,
            state.veneration,
            state.manipulation,
            state.stellar_steady_hand,
            state.trained_perfection_active,
            state.trained_perfection_used,
            state.stellar_steady_hand_charges,
            state.step == 0,
        )

    @staticmethod
    def _norm_state(key: FinishKey, *, fa: int = 0) -> SimState:
        dur, cp, mume, wn, ven, manip, ssh, tp_act, tp_used, ssh_ch, step0 = key
        return SimState(
            step=0 if step0 else 1,
            progress=0,
            quality=0,
            durability=dur,
            cp=cp,
            condition=int(Condition.NORMAL),
            muscle_memory=mume,
            waste_not=wn,
            veneration=ven,
            manipulation=manip,
            final_appraisal=fa,
            stellar_steady_hand=ssh,
            trained_perfection_active=tp_act,
            trained_perfection_used=tp_used,
            stellar_steady_hand_charges=ssh_ch,
            combo=int(ComboState.NONE),
        )

    def upper_bound(self, key: FinishKey) -> int:
        dur, cp, mume, wn, ven, manip, ssh, tp_act, tp_used, ssh_ch, step0 = key
        allow_ssh = (ssh > 0) or (ssh_ch > 0)
        d0 = dur + 5 * manip + 10 * wn + (20 if (tp_act or not tp_used) else 0) + 10
        vb = self.ven_bonus_ssh if allow_ssh else self.ven_bonus_no_ssh
        mb = self.mume_bonus_ssh if allow_ssh else self.mume_bonus_no_ssh
        extra = ven * vb
        if step0:
            extra += self.p_mume + mb
        elif mume > 0:
            extra += mb
        rates = self.rates_ssh if allow_ssh else self.rates_no_ssh
        return min(int(math.ceil((d0 + lam * cp) * rate)) for lam, rate in zip(self.lambdas, rates, strict=True)) + extra

    def _candidate_actions(self, key: FinishKey, fa: int) -> list[Action]:
        acts: list[Action] = []
        if key[10]:
            acts.append(Action.MUSCLE_MEMORY)
        if key[6] > 0:
            acts.append(Action.RAPID_SYNTHESIS)
        if key[9] > 0 and key[6] == 0:
            acts.append(Action.STELLAR_STEADY_HAND)
        acts.extend(FINISH_BASE_ACTIONS)
        if fa > 0:
            acts.append(Action.OBSERVE)
        return acts

    def can_finish(self, state: SimState) -> bool:
        """Return True iff progress target is reachable from `state` under worst-case Normal condition."""
        if state.progress >= self.target:
            return True
        if state.durability <= 0 or state.step >= self.ctx.max_steps:
            return False

        needed = self.target - state.progress
        steps_left = self.ctx.max_steps - state.step
        if state.final_appraisal == 0 and self.p_basic > 0:
            basic_hits = min(steps_left, (state.durability + 9) // 10)
            if basic_hits * self.p_basic >= needed:
                return True

        if self._can_use_rust(state, needed, steps_left):
            s_cap = steps_left if steps_left < 20 else 255
            mkey = (
                needed,
                state.durability,
                state.cp,
                state.muscle_memory,
                state.waste_not,
                state.veneration,
                state.manipulation,
                state.stellar_steady_hand,
                state.trained_perfection_active,
                state.trained_perfection_used,
                state.stellar_steady_hand_charges,
                state.step == 0,
                s_cap,
            )
            cached = self._can_finish_memo.get(mkey)
            if cached is not None:
                return cached
            ans = self._can_reach_rust_state(state, needed, s_cap)
            if len(self._can_finish_memo) < 65536:
                self._can_finish_memo[mkey] = ans
            return ans

        key = self._key(state)
        if state.final_appraisal > 0:
            return self._can_reach_fa(key, state.final_appraisal, needed, steps_left)
        if steps_left < 20:
            return self._can_reach_bounded(key, needed, steps_left)
        return self._can_reach_unbounded(key, needed)

    def _can_use_rust(self, state: SimState, needed: int, steps_left: int) -> bool:
        return (
            self._rust_ptr is not None
            and self._rust_lib is not None
            and state.final_appraisal == 0
            and steps_left >= 1
            and needed <= 65535
            and state.stellar_steady_hand <= 3
            and state.muscle_memory <= 7
            and state.waste_not <= 15
            and state.veneration <= 7
            and state.manipulation <= 15
        )

    def _can_use_rust_key(self, key: FinishKey, needed: int) -> bool:
        dur, _, mume, wn, ven, manip, ssh, _, _, ssh_ch, step0 = key
        return (
            self._rust_ptr is not None
            and self._rust_lib is not None
            and needed <= 65535
            and ssh <= 3
            and mume <= 7
            and wn <= 15
            and ven <= 7
            and manip <= 15
        )

    def _can_reach_rust_state(self, state: SimState, needed: int, steps_left: int = 255) -> bool:
        assert self._rust_lib is not None and self._rust_ptr is not None
        return bool(
            self._rust_lib.finish_solver_can_reach(
                self._rust_ptr,
                state.durability,
                state.cp,
                needed,
                state.muscle_memory,
                state.waste_not,
                state.veneration,
                state.manipulation,
                state.stellar_steady_hand,
                1 if state.trained_perfection_active else 0,
                1 if state.trained_perfection_used else 0,
                min(255, state.stellar_steady_hand_charges),
                1 if state.step == 0 else 0,
                min(255, steps_left),
            )
        )

    def _can_reach_rust_key(self, key: FinishKey, needed: int, steps_left: int = 255) -> bool:
        assert self._rust_lib is not None and self._rust_ptr is not None
        dur, cp, mume, wn, ven, manip, ssh, tp_act, tp_used, ssh_ch, step0 = key
        return bool(
            self._rust_lib.finish_solver_can_reach(
                self._rust_ptr,
                dur,
                cp,
                needed,
                mume,
                wn,
                ven,
                manip,
                ssh,
                1 if tp_act else 0,
                1 if tp_used else 0,
                min(255, ssh_ch),
                1 if step0 else 0,
                min(255, steps_left),
            )
        )

    def _can_reach_unbounded(self, key: FinishKey, needed: int) -> bool:
        if needed <= 0:
            return True
        if key[0] <= 0:
            return False

        if self._lb.get(key, -1) >= needed:
            return True
        if self._ub.get(key, 10**9) < needed:
            return False
        if self.upper_bound(key) < needed:
            return False

        st = self._norm_state(key)
        for act in self._candidate_actions(key, 0):
            if act == Action.IMMACULATE_MEND and st.durability + 30 >= self.max_dur:
                continue
            if not is_action_legal(st, self.ctx, act, prune_noop=True):
                continue
            ns = apply_action_outcome(st, self.ctx, act, True)
            gain = ns.progress
            if gain >= needed:
                self._lb[key] = max(self._lb.get(key, 0), gain)
                return True
            if ns.durability <= 0:
                continue
            if self._can_reach_unbounded(self._key(ns), needed - gain):
                self._lb[key] = max(self._lb.get(key, 0), needed)
                return True

        prev_ub = self._ub.get(key, 10**9)
        if needed - 1 < prev_ub:
            self._ub[key] = needed - 1
        return False

    def _can_reach_bounded(self, key: FinishKey, needed: int, steps_left: int) -> bool:
        if needed <= 0:
            return True
        if key[0] <= 0 or steps_left <= 0:
            return False
        if steps_left >= 20:
            if self._can_use_rust_key(key, needed):
                return self._can_reach_rust_key(key, needed, 255)
            return self._can_reach_unbounded(key, needed)
        if self._can_use_rust_key(key, needed):
            return self._can_reach_rust_key(key, needed, steps_left)
        if self.upper_bound(key) < needed:
            return False
        if self._ub.get(key, 10**9) < needed:
            return False

        bkey = (key, needed, steps_left)
        cached = self._bounded_cache.get(bkey)
        if cached is not None:
            return cached

        st = self._norm_state(key)
        for act in self._candidate_actions(key, 0):
            if act == Action.IMMACULATE_MEND and st.durability + 30 >= self.max_dur:
                continue
            if not is_action_legal(st, self.ctx, act, prune_noop=True):
                continue
            ns = apply_action_outcome(st, self.ctx, act, True)
            gain = ns.progress
            if gain >= needed:
                self._bounded_cache[bkey] = True
                return True
            if ns.durability <= 0:
                continue
            if self._can_reach_bounded(self._key(ns), needed - gain, steps_left - 1):
                self._bounded_cache[bkey] = True
                return True

        self._bounded_cache[bkey] = False
        return False

    def _can_reach_fa(self, key: FinishKey, fa: int, needed: int, steps_left: int) -> bool:
        if needed <= 0:
            return True
        if key[0] <= 0 or steps_left <= 0:
            return False
        if fa <= 0:
            return self._can_reach_bounded(key, needed, steps_left)
        if self.upper_bound(key) < needed:
            return False
        if steps_left >= 20 and self._can_use_rust_key(key, needed):
            if not self._can_reach_rust_key(key, needed):
                return False

        steps_capped = min(steps_left, 20)
        fkey = (needed, *key, fa, steps_capped)
        cached = self._fa_cache.get(fkey)
        if cached is not None:
            return cached

        # Construct state with progress = target - needed so FinalAppraisal caps at target - 1
        dur, cp, mume, wn, ven, manip, ssh, tp_act, tp_used, ssh_ch, step0 = key
        st = SimState(
            step=max(0, self.ctx.max_steps - steps_left),
            progress=self.target - needed,
            quality=0,
            durability=dur,
            cp=cp,
            condition=int(Condition.NORMAL),
            muscle_memory=mume,
            waste_not=wn,
            veneration=ven,
            manipulation=manip,
            final_appraisal=fa,
            stellar_steady_hand=ssh,
            trained_perfection_active=tp_act,
            trained_perfection_used=tp_used,
            stellar_steady_hand_charges=ssh_ch,
            combo=int(ComboState.NONE),
        )
        # Ensure step == 0 flag matches step0 when step0 is True
        if step0:
            st = SimState(
                step=0,
                progress=self.target - needed,
                quality=0,
                durability=dur,
                cp=cp,
                condition=int(Condition.NORMAL),
                muscle_memory=mume,
                waste_not=wn,
                veneration=ven,
                manipulation=manip,
                final_appraisal=fa,
                stellar_steady_hand=ssh,
                trained_perfection_active=tp_act,
                trained_perfection_used=tp_used,
                stellar_steady_hand_charges=ssh_ch,
                combo=int(ComboState.NONE),
            )

        for act in self._candidate_actions(key, fa):
            if act == Action.IMMACULATE_MEND and st.durability + 30 >= self.max_dur:
                continue
            if not is_action_legal(st, self.ctx, act, prune_noop=True):
                continue
            ns = apply_action_outcome(st, self.ctx, act, True)
            if ns.progress >= self.target:
                self._fa_cache[fkey] = True
                return True
            if ns.durability <= 0:
                continue
            rem = self.target - ns.progress
            if self._can_reach_fa(self._key(ns), ns.final_appraisal, rem, steps_left - 1):
                self._fa_cache[fkey] = True
                return True

        self._fa_cache[fkey] = False
        return False

    def is_action_safe(self, state: SimState, action: Action) -> bool:
        """Return True iff every possible success/failure branch remains completable or completes."""
        succ_rate = action_success_rate(state, action)
        branches = (True,) if succ_rate >= 100 else ((False,) if succ_rate <= 0 else (True, False))
        for succeeded in branches:
            nxt = apply_action_outcome(state, self.ctx, action, succeeded)
            if nxt.is_completed(self.ctx):
                continue
            if nxt.durability <= 0 or nxt.step >= self.ctx.max_steps:
                return False
            if not self.can_finish(nxt):
                return False
        return True

    def safe_action_mask(
        self,
        state: SimState,
        *,
        prune_noop: bool = True,
        legal_mask: np.ndarray | None = None,
        use_fast_paths: bool = True,
    ) -> tuple[np.ndarray, bool]:
        """Filter `legal_mask` to safe actions; falls back to full legal mask if none are safe."""
        base_mask = (
            legal_mask
            if legal_mask is not None
            else legal_action_mask(state, self.ctx, prune_noop=prune_noop)
        )
        if not base_mask.any():
            return base_mask.copy(), False

        sleft = self.ctx.max_steps - state.step
        if use_fast_paths:
            skey = (
                state.progress,
                state.durability,
                state.cp,
                state.condition,
                state.muscle_memory,
                state.waste_not,
                state.veneration,
                state.manipulation,
                state.final_appraisal,
                state.stellar_steady_hand,
                state.trained_perfection_active,
                state.trained_perfection_used,
                state.stellar_steady_hand_charges,
                state.expedience_active,
                state.combo,
                state.step == 0,
                sleft if sleft <= 22 else 23,
                state.material_miracle_remaining_seconds,
                base_mask.tobytes(),
            )
            cached_sm = self._safe_mask_cache.get(skey)
            if cached_sm is not None:
                return cached_sm[0].copy(), cached_sm[1]

        def _ret(m: np.ndarray, has_s: bool) -> tuple[np.ndarray, bool]:
            if use_fast_paths and len(self._safe_mask_cache) < 32768:
                self._safe_mask_cache[skey] = (m.copy(), has_s)
            return m, has_s

        if use_fast_paths and state.final_appraisal == 0:
            if (
                state.condition == int(Condition.NORMAL)
                and state.manipulation == 0
                and not state.heart_and_soul_active
                and not self.can_finish(state)
            ):
                return _ret(base_mask.copy(), False)

            if sleft > 21:
                wn_next = max(0, state.waste_not - 1)
                ven_next = max(0, state.veneration - 1)
                manip_next = max(0, state.manipulation - 1)
                ssh_next = max(0, state.stellar_steady_hand - 1)

                if state.durability > 20 and state.cp >= 112:
                    margin_big = SimState(
                        step=1,
                        progress=state.progress,
                        quality=0,
                        durability=state.durability - 20,
                        cp=state.cp - 112,
                        condition=int(Condition.NORMAL),
                        waste_not=wn_next,
                        veneration=ven_next,
                        manipulation=manip_next,
                        stellar_steady_hand=ssh_next,
                        trained_perfection_used=True,
                        stellar_steady_hand_charges=0,
                    )
                    if self.can_finish(margin_big):
                        safe_mask = base_mask.copy()
                        for act in _MAX_CP_ACTIONS:
                            idx = int(act)
                            if safe_mask[idx] and not self.is_action_safe(state, act):
                                safe_mask[idx] = False
                        if safe_mask.any():
                            return _ret(safe_mask, True)
                        return _ret(base_mask.copy(), False)

                if state.durability > 10 and state.cp >= 46:
                    margin_std = SimState(
                        step=1,
                        progress=state.progress,
                        quality=0,
                        durability=state.durability - 10,
                        cp=state.cp - 46,
                        condition=int(Condition.NORMAL),
                        waste_not=wn_next,
                        veneration=ven_next,
                        manipulation=manip_next,
                        stellar_steady_hand=ssh_next,
                        trained_perfection_used=True,
                        stellar_steady_hand_charges=0,
                    )
                    if self.can_finish(margin_std):
                        safe_mask = base_mask.copy()
                        for act in _HIGH_RES_ACTIONS:
                            idx = int(act)
                            if safe_mask[idx] and not self.is_action_safe(state, act):
                                safe_mask[idx] = False
                        if safe_mask.any():
                            return _ret(safe_mask, True)
                        return _ret(base_mask.copy(), False)

                if state.durability > 10 and state.cp >= 18:
                    margin_18 = SimState(
                        step=1,
                        progress=state.progress,
                        quality=0,
                        durability=state.durability - 10,
                        cp=state.cp - 18,
                        condition=int(Condition.NORMAL),
                        waste_not=wn_next,
                        veneration=ven_next,
                        manipulation=manip_next,
                        stellar_steady_hand=ssh_next,
                        trained_perfection_used=True,
                        stellar_steady_hand_charges=0,
                    )
                    if self.can_finish(margin_18):
                        safe_mask = base_mask.copy()
                        for act in _GT_18CP_OR_20DUR_ACTIONS:
                            idx = int(act)
                            if safe_mask[idx] and not self.is_action_safe(state, act):
                                safe_mask[idx] = False
                        if safe_mask.any():
                            return _ret(safe_mask, True)
                        return _ret(base_mask.copy(), False)

        safe_mask = np.zeros(NUM_ACTIONS, dtype=bool)
        if use_fast_paths:
            seen_branch: dict[tuple, bool] = {}
            for idx in np.flatnonzero(base_mask):
                act = Action(int(idx))
                succ_rate = action_success_rate(state, act)
                branches = (True,) if succ_rate >= 100 else ((False,) if succ_rate <= 0 else (True, False))
                ok = True
                for succeeded in branches:
                    nxt = apply_action_outcome(state, self.ctx, act, succeeded)
                    if nxt.is_completed(self.ctx):
                        continue
                    if nxt.durability <= 0 or nxt.step >= self.ctx.max_steps:
                        ok = False
                        break
                    sleft_n = self.ctx.max_steps - nxt.step
                    bkey = (
                        nxt.progress,
                        nxt.durability,
                        nxt.cp,
                        nxt.muscle_memory,
                        nxt.waste_not,
                        nxt.veneration,
                        nxt.manipulation,
                        nxt.final_appraisal,
                        nxt.stellar_steady_hand,
                        nxt.trained_perfection_active,
                        nxt.trained_perfection_used,
                        nxt.stellar_steady_hand_charges,
                        nxt.step == 0,
                        sleft_n if sleft_n < 20 else 20,
                    )
                    branch_ok = seen_branch.get(bkey)
                    if branch_ok is None:
                        branch_ok = self.can_finish(nxt)
                        seen_branch[bkey] = branch_ok
                    if not branch_ok:
                        ok = False
                        break
                if ok:
                    safe_mask[int(idx)] = True
        else:
            for idx in np.flatnonzero(base_mask):
                if self.is_action_safe(state, Action(int(idx))):
                    safe_mask[int(idx)] = True

        if safe_mask.any():
            return _ret(safe_mask, True)
        return _ret(base_mask.copy(), False)

    def find_finish_sequence(self, state: SimState) -> tuple[Action, ...] | None:
        """Construct a deterministic Normal-condition finish sequence if `can_finish(state)` is True."""
        if state.progress >= self.target:
            return ()
        if not self.can_finish(state):
            return None

        seq: list[Action] = []
        cur = SimState(
            step=state.step,
            progress=state.progress,
            quality=state.quality,
            durability=state.durability,
            cp=state.cp,
            condition=int(Condition.NORMAL),
            inner_quiet=state.inner_quiet,
            muscle_memory=state.muscle_memory,
            waste_not=state.waste_not,
            veneration=state.veneration,
            innovation=state.innovation,
            great_strides=state.great_strides,
            manipulation=state.manipulation,
            final_appraisal=state.final_appraisal,
            stellar_steady_hand=state.stellar_steady_hand,
            trained_perfection_active=state.trained_perfection_active,
            trained_perfection_used=state.trained_perfection_used,
            heart_and_soul_active=state.heart_and_soul_active,
            heart_and_soul_used=state.heart_and_soul_used,
            quick_innovation_used=state.quick_innovation_used,
            careful_obs_used=state.careful_obs_used,
            stellar_steady_hand_charges=state.stellar_steady_hand_charges,
            expedience_active=state.expedience_active,
            combo=state.combo,
        )

        while cur.progress < self.target:
            steps_left = self.ctx.max_steps - cur.step
            if cur.durability <= 0 or steps_left <= 0:
                return None

            key = self._key(cur)
            chosen: Action | None = None
            chosen_next: SimState | None = None

            for act in self._candidate_actions(key, cur.final_appraisal):
                if act == Action.IMMACULATE_MEND and cur.durability + 30 >= self.max_dur:
                    continue
                if not is_action_legal(cur, self.ctx, act, prune_noop=True):
                    continue
                ns = apply_action_outcome(cur, self.ctx, act, True)
                if ns.progress >= self.target:
                    chosen = act
                    chosen_next = ns
                    break
                if ns.durability <= 0 or (steps_left - 1) <= 0:
                    continue
                if self.can_finish(ns):
                    chosen = act
                    chosen_next = ns
                    break

            if chosen is None or chosen_next is None:
                return None
            seq.append(chosen)
            cur = chosen_next

        return tuple(seq)

    def replay_finish_sequence(
        self,
        state: SimState,
        actions: Sequence[Action],
        conditions: Sequence[Condition] | None = None,
    ) -> SimState:
        """Replay a finish sequence under Normal or a given condition stream with safe PRIMED adaptation."""
        cur = state
        for idx, act in enumerate(actions):
            if cur.is_terminal(self.ctx) or cur.step >= self.ctx.max_steps:
                break

            exec_act = act
            if exec_act == Action.PRUDENT_SYNTHESIS and cur.waste_not > 0:
                exec_act = Action.CAREFUL_SYNTHESIS

            if not is_action_legal(cur, self.ctx, exec_act, prune_noop=False):
                # e.g., PRIMED extended StellarSteadyHand or a buff/mend became redundant after better conditions
                continue

            if not is_action_legal(cur, self.ctx, exec_act, prune_noop=True) and exec_act in (
                Action.MASTERS_MEND,
                Action.IMMACULATE_MEND,
                Action.STELLAR_STEADY_HAND,
            ):
                continue

            cond = (
                Condition.NORMAL
                if conditions is None
                else conditions[idx % len(conditions)]
            )
            cur = apply_observed_transition(cur, self.ctx, exec_act, True, cond)
        return cur
