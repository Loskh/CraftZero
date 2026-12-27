from __future__ import annotations

import ctypes
import os
import sys
import threading
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path

from craftzero.raphael.conditions_data import supports_adversarial
from craftzero.search.finish_solver import FinishSolver
from craftzero.sim.constants import Action, ComboState, Condition
from craftzero.sim.recipe import SimContext
from craftzero.sim.rules import apply_action_outcome, is_action_legal
from craftzero.sim.state import SimState

_HEADROOM_AUTO = 0xFFFF


class _SolverConfigC(ctypes.Structure):
    _fields_ = [
        ("max_cp", ctypes.c_uint16),
        ("max_durability", ctypes.c_uint16),
        ("max_progress", ctypes.c_uint16),
        ("target_quality", ctypes.c_uint16),
        ("base_progress", ctypes.c_uint16),
        ("base_quality", ctypes.c_uint16),
        ("extra_cp_headroom", ctypes.c_uint16),
        ("job_level", ctypes.c_uint8),
        ("allow_manipulation", ctypes.c_uint8),
        ("allow_trained_eye", ctypes.c_uint8),
        ("allow_heart_and_soul", ctypes.c_uint8),
        ("allow_quick_innovation", ctypes.c_uint8),
        ("is_expert", ctypes.c_uint8),
        ("adversarial", ctypes.c_uint8),
        ("backload_progress", ctypes.c_uint8),
        ("allow_non_max_quality", ctypes.c_uint8),
        ("stellar_steady_hand_charges", ctypes.c_uint8),
        ("num_threads", ctypes.c_uint8),
    ]


class _MidstateInputC(ctypes.Structure):
    _fields_ = [
        ("progress", ctypes.c_uint16),
        ("quality", ctypes.c_uint16),
        ("unreliable_quality", ctypes.c_uint16),
        ("durability", ctypes.c_uint16),
        ("cp", ctypes.c_uint16),
        ("inner_quiet", ctypes.c_uint8),
        ("muscle_memory", ctypes.c_uint8),
        ("waste_not", ctypes.c_uint8),
        ("veneration", ctypes.c_uint8),
        ("innovation", ctypes.c_uint8),
        ("great_strides", ctypes.c_uint8),
        ("manipulation", ctypes.c_uint8),
        ("stellar_steady_hand", ctypes.c_uint8),
        ("stellar_steady_hand_charges", ctypes.c_uint8),
        ("tp_active", ctypes.c_uint8),
        ("tp_available", ctypes.c_uint8),
        ("hs_active", ctypes.c_uint8),
        ("hs_available", ctypes.c_uint8),
        ("qi_available", ctypes.c_uint8),
        ("expedience", ctypes.c_uint8),
        ("combo", ctypes.c_uint8),
        ("adversarial_guard", ctypes.c_uint8),
    ]


class _SolveOptionsC(ctypes.Structure):
    _fields_ = [
        ("min_quality", ctypes.c_uint16),
        ("max_steps", ctypes.c_uint8),
        ("max_duration", ctypes.c_uint8),
        ("strict_better", ctypes.c_uint8),
        ("allow_non_max_quality_override", ctypes.c_int8),
        ("max_nodes", ctypes.c_uint64),
        ("timeout_ms", ctypes.c_uint64),
    ]


class _SolveResultC(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("optimal", ctypes.c_uint8),
        ("action_len", ctypes.c_uint16),
        ("final_quality", ctypes.c_uint16),
        ("capped_quality", ctypes.c_uint16),
        ("steps", ctypes.c_uint16),
        ("duration", ctypes.c_uint16),
        ("solve_us", ctypes.c_uint64),
        ("inserted_nodes", ctypes.c_uint64),
        ("processed_nodes", ctypes.c_uint64),
    ]


class _HandleStatsC(ctypes.Structure):
    _fields_ = [
        ("finish_states", ctypes.c_uint64),
        ("finish_values", ctypes.c_uint64),
        ("qub_states_main", ctypes.c_uint64),
        ("qub_states_shards", ctypes.c_uint64),
        ("qub_values", ctypes.c_uint64),
        ("slb_states", ctypes.c_uint64),
        ("slb_values", ctypes.c_uint64),
        ("precompute_finish_us", ctypes.c_uint64),
        ("precompute_qub_us", ctypes.c_uint64),
        ("precompute_slb_us", ctypes.c_uint64),
        ("precompute_total_us", ctypes.c_uint64),
        ("durability_cost", ctypes.c_uint16),
        ("precomputed_max_cp", ctypes.c_uint16),
    ]


_SOLVER_LIB: ctypes.CDLL | None = None
_SOLVER_LIB_LOCK = threading.Lock()


def default_midstate_solver_lib_path() -> Path:
    env_p = os.environ.get("CRAFTZERO_SOLVER_LIB_PATH")
    if env_p:
        return Path(env_p)
    if sys.platform == "win32":
        fname = "craftzero_solver.dll"
    elif sys.platform == "darwin":
        fname = "libcraftzero_solver.dylib"
    else:
        fname = "libcraftzero_solver.so"
    bundle_dir = getattr(sys, "_MEIPASS", None)
    if getattr(sys, "frozen", False) and bundle_dir:
        return Path(bundle_dir) / fname
    from craftzero.paths import find_repo_root

    repo_root = find_repo_root(Path(__file__).resolve())
    return repo_root / "inference" / "target" / "release" / fname


def _bind_solver(lib: ctypes.CDLL) -> None:
    lib.cz_solver_create.argtypes = [ctypes.POINTER(_SolverConfigC)]
    lib.cz_solver_create.restype = ctypes.c_void_p

    lib.cz_solver_free.argtypes = [ctypes.c_void_p]
    lib.cz_solver_free.restype = None

    lib.cz_solver_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_HandleStatsC)]
    lib.cz_solver_stats.restype = ctypes.c_int32

    lib.cz_solver_last_error.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.cz_solver_last_error.restype = ctypes.c_size_t

    lib.cz_solver_can_finish.argtypes = [ctypes.c_void_p, ctypes.POINTER(_MidstateInputC)]
    lib.cz_solver_can_finish.restype = ctypes.c_int32

    lib.cz_solver_quality_ub.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_MidstateInputC),
        ctypes.POINTER(ctypes.c_uint16),
    ]
    lib.cz_solver_quality_ub.restype = ctypes.c_int32

    lib.cz_solver_step_lb.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_MidstateInputC),
        ctypes.c_uint8,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.cz_solver_step_lb.restype = ctypes.c_int32

    lib.cz_solver_solve_from.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_MidstateInputC),
        ctypes.POINTER(_SolveOptionsC),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(_SolveResultC),
    ]
    lib.cz_solver_solve_from.restype = ctypes.c_int32

    lib.finish_solver_new_v2.argtypes = [ctypes.c_uint16] * 4 + [ctypes.c_uint8] * 3
    lib.finish_solver_new_v2.restype = ctypes.c_void_p
    lib.finish_solver_free.argtypes = [ctypes.c_void_p]
    lib.finish_solver_free.restype = None
    lib.finish_solver_can_reach_v2.argtypes = (
        [ctypes.c_void_p]
        + [ctypes.c_uint16] * 3
        + [ctypes.c_uint8] * 9
        + [ctypes.c_uint32, ctypes.c_uint8]
    )
    lib.finish_solver_can_reach_v2.restype = ctypes.c_uint8


def load_solver_lib(*, optional: bool = False) -> ctypes.CDLL | None:
    """Bind both solver APIs together before publishing the shared handle."""
    global _SOLVER_LIB
    with _SOLVER_LIB_LOCK:
        if _SOLVER_LIB is not None:
            return _SOLVER_LIB
        path = default_midstate_solver_lib_path()
        build = "cargo build --locked --release --manifest-path inference/Cargo.toml -p craftzero-ffi"
        if not path.is_file():
            if optional and not os.environ.get("CRAFTZERO_SOLVER_LIB_PATH"):
                return None
            raise FileNotFoundError(f"Missing craftzero_solver at {path}. Build with `{build}`.")
        try:
            lib = ctypes.CDLL(str(path))
            _bind_solver(lib)
        except (AttributeError, OSError) as exc:
            raise ValueError(
                f"Incompatible craftzero_solver at {path} ({exc}). Rebuild with `{build}` "
                "and check CRAFTZERO_SOLVER_LIB_PATH."
            ) from exc
        _SOLVER_LIB = lib
        return lib


@dataclass(frozen=True, slots=True)
class MidstateSolution:
    solved: bool
    actions: tuple[Action, ...]
    final_quality: int
    capped_quality: int
    steps: int
    duration: int
    optimal: bool
    solve_ms: float
    inserted_nodes: int
    processed_nodes: int
    status: str  # "solved" | "no_solution" | "interrupted" | "error"
    error: str | None = None

    def reaches_target(self, target_quality: int) -> bool:
        return self.solved and self.final_quality >= target_quality

    def meets_score(
        self, min_quality: int, max_steps: int, max_duration: int, strict: bool
    ) -> bool:
        score = (self.capped_quality, -self.steps, -self.duration)
        bound = (min_quality, -max_steps, -max_duration)
        return self.solved and (score > bound if strict else score >= bound)

    def is_better_than(self, other: MidstateSolution) -> bool:
        if not self.solved:
            return False
        if not other.solved:
            return True
        if self.capped_quality != other.capped_quality:
            return self.capped_quality > other.capped_quality
        if self.steps != other.steps:
            return self.steps < other.steps
        if self.duration != other.duration:
            return self.duration < other.duration
        return self.final_quality > other.final_quality


@dataclass(frozen=True, slots=True)
class HandleStats:
    finish_states: int
    finish_values: int
    qub_states_main: int
    qub_states_shards: int
    qub_values: int
    slb_states: int
    slb_values: int
    precompute_finish_ms: float
    precompute_qub_ms: float
    precompute_slb_ms: float
    precompute_total_ms: float
    durability_cost: int
    precomputed_max_cp: int


def _to_rs_combo(state: SimState) -> int:
    if state.step == 0:
        return 3
    if state.combo == ComboState.BASIC_TOUCH:
        return 1
    if state.combo in (ComboState.STANDARD_TOUCH, ComboState.OBSERVE):
        return 2
    return 0


def _default_adversarial_guard(state: SimState) -> int:
    if state.step == 0:
        return 2
    cond = Condition(state.condition)
    if cond in (Condition.NORMAL, Condition.GOOD):
        return 2
    return 0


def _resolve_extra_cp_headroom(ctx: SimContext, extra_cp_headroom: int | None) -> int:
    if extra_cp_headroom is not None:
        return max(0, int(extra_cp_headroom))
    has_cp_cond = bool(
        ctx.recipe.conditions_flag & ((1 << int(Condition.PLIANT)) | (1 << int(Condition.PRIMED)))
    )
    return _HEADROOM_AUTO if has_cp_cond else 0


def _availability_flags(
    state: SimState,
    ctx: SimContext,
) -> tuple[bool, bool, bool, bool, bool]:
    """Return (tp_avail, hs_active, hs_avail, qi_avail, needs_delin_split)."""
    tp_avail = (not state.trained_perfection_used) and ctx.stats.level >= 100
    hs_active = bool(state.heart_and_soul_active)
    delin_used = (
        int(state.heart_and_soul_used)
        + int(state.quick_innovation_used)
        + state.careful_obs_used
    )
    rem_delin = max(0, ctx.stats.delineations - delin_used)
    can_hs = (
        (not hs_active)
        and (not state.heart_and_soul_used)
        and ctx.stats.specialist
        and ctx.stats.level >= 86
        and rem_delin >= 1
    )
    can_qi = (
        (not state.quick_innovation_used)
        and ctx.stats.specialist
        and ctx.stats.level >= 96
        and rem_delin >= 1
    )
    needs_split = rem_delin == 1 and can_hs and can_qi
    return tp_avail, hs_active, can_hs, can_qi, needs_split


def _make_midstate_input(
    state: SimState,
    ctx: SimContext,
    *,
    adversarial: bool,
    adversarial_guard: int | None = None,
    unreliable_quality: int = 0,
    hs_avail_override: bool | None = None,
    qi_avail_override: bool | None = None,
) -> _MidstateInputC:
    tp_avail, hs_active, hs_avail, qi_avail, _ = _availability_flags(state, ctx)
    if hs_avail_override is not None:
        hs_avail = hs_avail_override
    if qi_avail_override is not None:
        qi_avail = qi_avail_override

    guard = (
        _default_adversarial_guard(state)
        if adversarial_guard is None
        else max(0, min(2, int(adversarial_guard)))
    )
    return _MidstateInputC(
        progress=max(0, min(65535, int(state.progress))),
        quality=max(0, min(65535, int(state.quality))),
        unreliable_quality=max(0, min(65535, int(unreliable_quality))) if adversarial else 0,
        durability=max(0, min(65535, int(state.durability))),
        cp=max(0, min(65535, int(state.cp))),
        inner_quiet=max(0, min(10, int(state.inner_quiet))),
        muscle_memory=max(0, min(7, int(state.muscle_memory))),
        waste_not=max(0, min(15, int(state.waste_not))),
        veneration=max(0, min(7, int(state.veneration))),
        innovation=max(0, min(7, int(state.innovation))),
        great_strides=max(0, min(7, int(state.great_strides))),
        manipulation=max(0, min(15, int(state.manipulation))),
        stellar_steady_hand=max(0, min(7, int(state.stellar_steady_hand))),
        stellar_steady_hand_charges=max(0, min(255, int(state.stellar_steady_hand_charges))),
        tp_active=int(bool(state.trained_perfection_active)),
        tp_available=int(tp_avail),
        hs_active=int(hs_active),
        hs_available=int(hs_avail),
        qi_available=int(qi_avail),
        expedience=int(bool(state.expedience_active)),
        combo=_to_rs_combo(state),
        adversarial_guard=guard if adversarial else 0,
    )


def _with_normal_condition(state: SimState) -> SimState:
    if state.condition == int(Condition.NORMAL):
        return state
    return replace(state, condition=int(Condition.NORMAL))


def _replay_normal_completion(
    ctx: SimContext,
    state: SimState,
    actions: tuple[Action, ...],
) -> tuple[bool, int, tuple[tuple[Action, ...], SimState] | None]:
    cur = _with_normal_condition(state)
    fa_trigger_snapshot: tuple[tuple[Action, ...], SimState] | None = None
    for idx, act in enumerate(actions):
        if cur.is_terminal(ctx) or cur.step >= ctx.max_steps:
            break
        if not is_action_legal(cur, ctx, act, prune_noop=False):
            return False, cur.quality, fa_trigger_snapshot
        prev_fa = cur.final_appraisal
        cur = apply_action_outcome(cur, ctx, act, True)
        if prev_fa > 0 and cur.final_appraisal == 0 and fa_trigger_snapshot is None and not cur.is_terminal(ctx):
            fa_trigger_snapshot = (actions[: idx + 1], cur)
    return cur.is_completed(ctx), int(cur.quality), fa_trigger_snapshot


_FA_WAIT_OR_PROGRESS_ACTIONS: tuple[Action, ...] = (
    Action.BASIC_SYNTHESIS,
    Action.CAREFUL_SYNTHESIS,
    Action.GROUNDWORK,
    Action.PRUDENT_SYNTHESIS,
    Action.INTENSIVE_SYNTHESIS,
    Action.DELICATE_SYNTHESIS,
    Action.RAPID_SYNTHESIS,
    Action.OBSERVE,
    Action.VENERATION,
    Action.MASTERS_MEND,
    Action.IMMACULATE_MEND,
    Action.MANIPULATION,
    Action.WASTE_NOT,
    Action.WASTE_NOT_2,
    Action.TRAINED_PERFECTION,
)


_SHORT_MACRO_ACTIONS = frozenset(
    {
        Action.WASTE_NOT,
        Action.WASTE_NOT_2,
        Action.VENERATION,
        Action.GREAT_STRIDES,
        Action.INNOVATION,
        Action.MANIPULATION,
        Action.STELLAR_STEADY_HAND,
    }
)


def _prefix_duration(actions: tuple[Action, ...]) -> int:
    # Match Raphael's macro score, including three-second Observe and specialist actions.
    return sum(2 if action in _SHORT_MACRO_ACTIONS else 3 for action in actions)


class MidstateSolverHandle:
    """Persistent precomputed Raphael solver handle supporting midstate queries & solve_from."""

    def __init__(
        self,
        ctx: SimContext,
        ptr: int,
        lib: ctypes.CDLL,
        *,
        adversarial: bool,
        backload_progress: bool,
        allow_non_max_quality: bool,
    ) -> None:
        self.ctx = ctx
        self._ptr: int | None = ptr
        self._lib = lib
        self.adversarial = adversarial
        self.backload_progress = backload_progress
        self.allow_non_max_quality = allow_non_max_quality
        self._fa_finish_solver: FinishSolver | None = None

    @classmethod
    def create(
        cls,
        ctx: SimContext,
        *,
        adversarial: bool = False,
        backload_progress: bool = False,
        allow_non_max_quality: bool = True,
        extra_cp_headroom: int | None = None,
        threads: int = 4,
    ) -> MidstateSolverHandle:
        if adversarial and not supports_adversarial(ctx.recipe):
            raise ValueError(
                f"adversarial=True is not allowed for recipe '{ctx.recipe.name}' "
                f"(is_expert={ctx.recipe.is_expert}, conditions_flag={ctx.recipe.conditions_flag})"
            )

        lib = load_solver_lib()
        allow_trained_eye = (
            (not ctx.recipe.is_expert) and (ctx.stats.level - ctx.recipe.job_level) >= 10
        )
        headroom = _resolve_extra_cp_headroom(ctx, extra_cp_headroom)
        cfg = _SolverConfigC(
            max_cp=min(65535, int(ctx.stats.cp)),
            max_durability=min(65535, int(ctx.recipe.durability)),
            max_progress=min(65535, int(ctx.recipe.progress)),
            target_quality=min(65535, int(ctx.target_quality)),
            base_progress=min(65535, int(ctx.base_progress)),
            base_quality=min(65535, int(ctx.base_quality)),
            extra_cp_headroom=min(65535, headroom),
            job_level=min(255, int(ctx.stats.level)),
            allow_manipulation=int(ctx.stats.level >= 65 and ctx.stats.manipulation),
            allow_trained_eye=int(allow_trained_eye),
            allow_heart_and_soul=int(ctx.stats.specialist and ctx.stats.level >= 86),
            allow_quick_innovation=int(ctx.stats.specialist and ctx.stats.level >= 96),
            is_expert=int(ctx.recipe.is_expert),
            adversarial=int(adversarial),
            backload_progress=int(backload_progress),
            allow_non_max_quality=int(allow_non_max_quality),
            stellar_steady_hand_charges=min(255, int(ctx.recipe.stellar_steady_hand_charges)),
            num_threads=max(0, min(255, int(threads))),
        )
        ptr = int(lib.cz_solver_create(ctypes.byref(cfg)) or 0)
        if not ptr:
            raise RuntimeError(
                f"Failed to create MidstateSolverHandle for recipe={ctx.recipe.recipe_id or ctx.recipe.name}"
            )
        return cls(
            ctx,
            ptr,
            lib,
            adversarial=adversarial,
            backload_progress=backload_progress,
            allow_non_max_quality=allow_non_max_quality,
        )

    def _ensure_open(self) -> int:
        if self._ptr is None:
            raise RuntimeError("MidstateSolverHandle has been closed")
        return self._ptr

    def close(self) -> None:
        ptr = getattr(self, "_ptr", None)
        lib = getattr(self, "_lib", None)
        if ptr and lib is not None:
            try:
                lib.cz_solver_free(ctypes.c_void_p(ptr))
            finally:
                self._ptr = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> MidstateSolverHandle:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _last_error(self) -> str:
        ptr = self._ptr
        if not ptr:
            return ""
        buf = ctypes.create_string_buffer(1024)
        n = self._lib.cz_solver_last_error(ctypes.c_void_p(ptr), buf, ctypes.sizeof(buf))
        return buf.raw[:n].decode("utf-8", errors="replace")

    def stats(self) -> HandleStats:
        ptr = self._ensure_open()
        st = _HandleStatsC()
        rc = self._lib.cz_solver_stats(ctypes.c_void_p(ptr), ctypes.byref(st))
        if rc != 0:
            raise RuntimeError(f"cz_solver_stats failed with rc={rc}")
        return HandleStats(
            finish_states=int(st.finish_states),
            finish_values=int(st.finish_values),
            qub_states_main=int(st.qub_states_main),
            qub_states_shards=int(st.qub_states_shards),
            qub_values=int(st.qub_values),
            slb_states=int(st.slb_states),
            slb_values=int(st.slb_values),
            precompute_finish_ms=st.precompute_finish_us / 1000.0,
            precompute_qub_ms=st.precompute_qub_us / 1000.0,
            precompute_slb_ms=st.precompute_slb_us / 1000.0,
            precompute_total_ms=st.precompute_total_us / 1000.0,
            durability_cost=int(st.durability_cost),
            precomputed_max_cp=int(st.precomputed_max_cp),
        )

    def can_finish(self, state: SimState) -> bool:
        ptr = self._ensure_open()
        if state.progress >= self.ctx.recipe.progress:
            return True
        if state.durability <= 0 or state.step >= self.ctx.max_steps:
            return False
        if state.final_appraisal > 0:
            if self._fa_finish_solver is None:
                self._fa_finish_solver = FinishSolver(self.ctx)
            return self._fa_finish_solver.can_finish(state)

        inp = _make_midstate_input(state, self.ctx, adversarial=self.adversarial)
        rc = int(self._lib.cz_solver_can_finish(ctypes.c_void_p(ptr), ctypes.byref(inp)))
        if rc < 0:
            raise RuntimeError(f"cz_solver_can_finish failed (rc={rc}): {self._last_error()}")
        return bool(rc)

    def _query_qub_single(
        self,
        state: SimState,
        *,
        adversarial_guard: int | None = None,
        unreliable_quality: int = 0,
        hs_avail_override: bool | None = None,
        qi_avail_override: bool | None = None,
    ) -> int:
        ptr = self._ensure_open()
        inp = _make_midstate_input(
            state,
            self.ctx,
            adversarial=self.adversarial,
            adversarial_guard=adversarial_guard,
            unreliable_quality=unreliable_quality,
            hs_avail_override=hs_avail_override,
            qi_avail_override=qi_avail_override,
        )
        out_ub = ctypes.c_uint16(0)
        rc = int(
            self._lib.cz_solver_quality_ub(
                ctypes.c_void_p(ptr), ctypes.byref(inp), ctypes.byref(out_ub)
            )
        )
        if rc != 0:
            raise RuntimeError(f"cz_solver_quality_ub failed (rc={rc}): {self._last_error()}")
        return int(out_ub.value)

    def quality_upper_bound(
        self,
        state: SimState,
        *,
        adversarial_guard: int | None = None,
        unreliable_quality: int = 0,
    ) -> int:
        if state.progress >= self.ctx.recipe.progress:
            return min(self.ctx.target_quality, int(state.quality))
        if state.durability <= 0:
            return 0
        _, _, _, _, needs_split = _availability_flags(state, self.ctx)
        if needs_split:
            q_hs = self._query_qub_single(
                state,
                adversarial_guard=adversarial_guard,
                unreliable_quality=unreliable_quality,
                hs_avail_override=True,
                qi_avail_override=False,
            )
            q_qi = self._query_qub_single(
                state,
                adversarial_guard=adversarial_guard,
                unreliable_quality=unreliable_quality,
                hs_avail_override=False,
                qi_avail_override=True,
            )
            return max(q_hs, q_qi)
        return self._query_qub_single(
            state,
            adversarial_guard=adversarial_guard,
            unreliable_quality=unreliable_quality,
        )

    def _query_slb_single(
        self,
        state: SimState,
        *,
        allow_extend: bool,
        adversarial_guard: int | None = None,
        unreliable_quality: int = 0,
        hs_avail_override: bool | None = None,
        qi_avail_override: bool | None = None,
    ) -> int:
        ptr = self._ensure_open()
        inp = _make_midstate_input(
            state,
            self.ctx,
            adversarial=self.adversarial,
            adversarial_guard=adversarial_guard,
            unreliable_quality=unreliable_quality,
            hs_avail_override=hs_avail_override,
            qi_avail_override=qi_avail_override,
        )
        out_lb = ctypes.c_uint8(0)
        rc = int(
            self._lib.cz_solver_step_lb(
                ctypes.c_void_p(ptr),
                ctypes.byref(inp),
                1 if allow_extend else 0,
                ctypes.byref(out_lb),
            )
        )
        if rc != 0:
            raise RuntimeError(f"cz_solver_step_lb failed (rc={rc}): {self._last_error()}")
        return int(out_lb.value)

    def step_lower_bound(
        self,
        state: SimState,
        *,
        allow_extend: bool = False,
        adversarial_guard: int | None = None,
        unreliable_quality: int = 0,
    ) -> int:
        if state.progress >= self.ctx.recipe.progress:
            return 0 if state.quality >= self.ctx.target_quality else 255
        if state.durability <= 0:
            return 255
        _, _, _, _, needs_split = _availability_flags(state, self.ctx)
        if needs_split:
            s_hs = self._query_slb_single(
                state,
                allow_extend=allow_extend,
                adversarial_guard=adversarial_guard,
                unreliable_quality=unreliable_quality,
                hs_avail_override=True,
                qi_avail_override=False,
            )
            s_qi = self._query_slb_single(
                state,
                allow_extend=allow_extend,
                adversarial_guard=adversarial_guard,
                unreliable_quality=unreliable_quality,
                hs_avail_override=False,
                qi_avail_override=True,
            )
            return min(s_hs, s_qi)
        return self._query_slb_single(
            state,
            allow_extend=allow_extend,
            adversarial_guard=adversarial_guard,
            unreliable_quality=unreliable_quality,
        )

    def _solve_rust_single(
        self,
        state: SimState,
        *,
        min_quality: int,
        max_steps: int,
        max_duration: int,
        strict_better: bool,
        allow_non_max_quality_override: bool | None,
        max_nodes: int,
        timeout_ms: int,
        adversarial_guard: int | None,
        unreliable_quality: int,
        hs_avail_override: bool | None = None,
        qi_avail_override: bool | None = None,
    ) -> MidstateSolution:
        ptr = self._ensure_open()
        inp = _make_midstate_input(
            state,
            self.ctx,
            adversarial=self.adversarial,
            adversarial_guard=adversarial_guard,
            unreliable_quality=unreliable_quality,
            hs_avail_override=hs_avail_override,
            qi_avail_override=qi_avail_override,
        )
        allow_override = (
            -1
            if allow_non_max_quality_override is None
            else (1 if allow_non_max_quality_override else 0)
        )
        opts = _SolveOptionsC(
            min_quality=max(0, min(65535, int(min_quality))),
            max_steps=max(0, min(255, int(max_steps))),
            max_duration=max(0, min(255, int(max_duration))),
            strict_better=1 if strict_better else 0,
            allow_non_max_quality_override=allow_override,
            max_nodes=max(0, int(max_nodes)),
            timeout_ms=max(0, int(timeout_ms)),
        )
        res = _SolveResultC()
        action_buf = (ctypes.c_uint8 * 256)()
        rc = int(
            self._lib.cz_solver_solve_from(
                ctypes.c_void_p(ptr),
                ctypes.byref(inp),
                ctypes.byref(opts),
                action_buf,
                len(action_buf),
                ctypes.byref(res),
            )
        )
        solve_ms = res.solve_us / 1000.0
        if rc == 0:
            n = int(res.action_len)
            actions = tuple(Action(int(action_buf[i])) for i in range(n))
            return MidstateSolution(
                solved=True,
                actions=actions,
                final_quality=int(res.final_quality),
                capped_quality=int(res.capped_quality),
                steps=int(res.steps),
                duration=int(res.duration),
                optimal=bool(res.optimal),
                solve_ms=solve_ms,
                inserted_nodes=int(res.inserted_nodes),
                processed_nodes=int(res.processed_nodes),
                status="solved",
            )
        if rc == 1:
            return MidstateSolution(
                solved=False,
                actions=(),
                final_quality=0,
                capped_quality=0,
                steps=0,
                duration=0,
                optimal=True,
                solve_ms=solve_ms,
                inserted_nodes=int(res.inserted_nodes),
                processed_nodes=int(res.processed_nodes),
                status="no_solution",
                error="NoSolution",
            )
        if rc == 2:
            return MidstateSolution(
                solved=False,
                actions=(),
                final_quality=0,
                capped_quality=0,
                steps=0,
                duration=0,
                optimal=False,
                solve_ms=solve_ms,
                inserted_nodes=int(res.inserted_nodes),
                processed_nodes=int(res.processed_nodes),
                status="interrupted",
                error="Interrupted",
            )
        err = self._last_error() or f"cz_solver_solve_from error rc={rc}"
        return MidstateSolution(
            solved=False,
            actions=(),
            final_quality=0,
            capped_quality=0,
            steps=0,
            duration=0,
            optimal=False,
            solve_ms=solve_ms,
            inserted_nodes=int(res.inserted_nodes),
            processed_nodes=int(res.processed_nodes),
            status="error",
            error=err,
        )

    def _solve_split_delin(
        self,
        state: SimState,
        *,
        min_quality: int,
        max_steps: int,
        max_duration: int,
        strict_better: bool,
        allow_non_max_quality_override: bool | None,
        max_nodes: int,
        timeout_ms: int,
        adversarial_guard: int | None,
        unreliable_quality: int,
    ) -> MidstateSolution:
        _, _, _, _, needs_split = _availability_flags(state, self.ctx)
        if not needs_split:
            return self._solve_rust_single(
                state,
                min_quality=min_quality,
                max_steps=max_steps,
                max_duration=max_duration,
                strict_better=strict_better,
                allow_non_max_quality_override=allow_non_max_quality_override,
                max_nodes=max_nodes,
                timeout_ms=timeout_ms,
                adversarial_guard=adversarial_guard,
                unreliable_quality=unreliable_quality,
            )

        sol_hs = self._solve_rust_single(
            state,
            min_quality=min_quality,
            max_steps=max_steps,
            max_duration=max_duration,
            strict_better=strict_better,
            allow_non_max_quality_override=allow_non_max_quality_override,
            max_nodes=max_nodes,
            timeout_ms=timeout_ms,
            adversarial_guard=adversarial_guard,
            unreliable_quality=unreliable_quality,
            hs_avail_override=True,
            qi_avail_override=False,
        )
        if sol_hs.solved:
            qi_min_q = sol_hs.capped_quality
            qi_max_s = min(255, sol_hs.steps)
            qi_max_d = min(255, sol_hs.duration)
            qi_strict = True
        else:
            qi_min_q = min_quality
            qi_max_s = max_steps
            qi_max_d = max_duration
            qi_strict = strict_better

        sol_qi = self._solve_rust_single(
            state,
            min_quality=qi_min_q,
            max_steps=qi_max_s,
            max_duration=qi_max_d,
            strict_better=qi_strict,
            allow_non_max_quality_override=allow_non_max_quality_override,
            max_nodes=max_nodes,
            timeout_ms=timeout_ms,
            adversarial_guard=adversarial_guard,
            unreliable_quality=unreliable_quality,
            hs_avail_override=False,
            qi_avail_override=True,
        )
        if sol_hs.solved or sol_qi.solved:
            best = sol_qi if sol_qi.is_better_than(sol_hs) else sol_hs
            return replace(best, optimal=sol_hs.optimal and sol_qi.optimal)
        return sol_qi if sol_qi.status != "no_solution" else sol_hs

    def _solve_with_final_appraisal(
        self,
        state: SimState,
        *,
        min_quality: int,
        max_steps: int,
        max_duration: int,
        strict_better: bool,
        allow_non_max_quality_override: bool | None,
        max_nodes: int,
        timeout_ms: int,
        adversarial_guard: int | None,
        unreliable_quality: int,
    ) -> MidstateSolution:
        norm_root = _with_normal_condition(state)
        # Fast path: try direct Rust solve and verify Normal replay isn't blocked by FinalAppraisal.
        direct = self._solve_split_delin(
            norm_root,
            min_quality=min_quality,
            max_steps=max_steps,
            max_duration=max_duration,
            strict_better=strict_better,
            allow_non_max_quality_override=allow_non_max_quality_override,
            max_nodes=max_nodes,
            timeout_ms=timeout_ms,
            adversarial_guard=adversarial_guard,
            unreliable_quality=unreliable_quality,
        )
        if direct.solved:
            ok, rep_q, fa_snap = _replay_normal_completion(self.ctx, norm_root, direct.actions)
            if (
                ok
                and (self.adversarial or rep_q >= direct.capped_quality)
                and direct.meets_score(min_quality, max_steps, max_duration, strict_better)
            ):
                return direct
        else:
            fa_snap = None

        allow_non_max = (
            self.allow_non_max_quality
            if allow_non_max_quality_override is None
            else allow_non_max_quality_override
        )
        best: MidstateSolution | None = None
        seen: set[tuple] = set()
        sub_calls = 0
        max_sub_calls = 24

        def _consider(candidate: MidstateSolution) -> None:
            nonlocal best
            if not candidate.meets_score(min_quality, max_steps, max_duration, strict_better):
                return
            if not allow_non_max and candidate.capped_quality < self.ctx.target_quality:
                return
            if best is None or candidate.is_better_than(best):
                best = candidate

        def _try_suffix(prefix: tuple[Action, ...], cur: SimState) -> None:
            nonlocal sub_calls
            if sub_calls >= max_sub_calls or cur.step >= self.ctx.max_steps:
                return
            sub_calls += 1
            duration = _prefix_duration(prefix)
            sub = self._solve_split_delin(
                cur,
                min_quality=best.capped_quality if best else min_quality,
                max_steps=max(0, (best.steps if best else max_steps) - len(prefix)),
                max_duration=max(0, (best.duration if best else max_duration) - duration),
                strict_better=best is not None or strict_better,
                allow_non_max_quality_override=allow_non_max_quality_override,
                max_nodes=max_nodes,
                timeout_ms=timeout_ms,
                adversarial_guard=0 if self.adversarial else None,
                unreliable_quality=0,
            )
            if sub.solved:
                ok, rep_q, _ = _replay_normal_completion(self.ctx, cur, sub.actions)
                if not ok or (not self.adversarial and rep_q < sub.capped_quality):
                    return
                full_actions = prefix + sub.actions
                cand = MidstateSolution(
                    solved=True,
                    actions=full_actions,
                    final_quality=sub.final_quality,
                    capped_quality=sub.capped_quality,
                    steps=len(full_actions),
                    duration=duration + sub.duration,
                    optimal=False,
                    solve_ms=sub.solve_ms,
                    inserted_nodes=sub.inserted_nodes,
                    processed_nodes=sub.processed_nodes,
                    status="solved",
                )
                _consider(cand)

        if fa_snap is not None:
            _try_suffix(fa_snap[0], fa_snap[1])

        def _rec(cur: SimState, prefix: tuple[Action, ...], depth: int) -> None:
            if sub_calls >= max_sub_calls:
                return
            if cur.is_completed(self.ctx):
                capped = min(self.ctx.target_quality, cur.quality)
                cand = MidstateSolution(
                    solved=True,
                    actions=prefix,
                    final_quality=cur.quality,
                    capped_quality=capped,
                    steps=len(prefix),
                    duration=_prefix_duration(prefix),
                    optimal=False,
                    solve_ms=0.0,
                    inserted_nodes=0,
                    processed_nodes=0,
                    status="solved",
                )
                _consider(cand)
                return
            if cur.durability <= 0 or cur.step >= self.ctx.max_steps:
                return
            if cur.final_appraisal == 0:
                _try_suffix(prefix, cur)
                return
            if depth >= 2:
                return

            key = (cur, len(prefix), _prefix_duration(prefix))
            if key in seen:
                return
            seen.add(key)

            cand_actions = (
                tuple(Action) if cur.final_appraisal == 1 else _FA_WAIT_OR_PROGRESS_ACTIONS
            )
            next_states: list[tuple[int, Action, SimState]] = []
            for act in cand_actions:
                if act in (
                    Action.FINAL_APPRAISAL,
                    Action.CAREFUL_OBSERVATION,
                    Action.HASTY_TOUCH,
                    Action.DARING_TOUCH,
                ):
                    continue
                if act == Action.RAPID_SYNTHESIS and cur.stellar_steady_hand <= 0:
                    continue
                if not is_action_legal(cur, self.ctx, act, prune_noop=True):
                    continue
                nxt = apply_action_outcome(cur, self.ctx, act, True)
                if nxt.durability <= 0 and not nxt.is_completed(self.ctx):
                    continue
                priority = 0 if (nxt.is_completed(self.ctx) or nxt.final_appraisal == 0) else 1
                next_states.append((priority, act, nxt))

            next_states.sort(key=lambda item: item[0])
            for _, act, nxt in next_states:
                if sub_calls >= max_sub_calls:
                    break
                _rec(nxt, prefix + (act,), depth + 1)

        _rec(norm_root, (), 0)
        if best is None and norm_root.final_appraisal > 2:
            cur = norm_root
            prefix = ()
            while cur.final_appraisal and is_action_legal(cur, self.ctx, Action.OBSERVE):
                cur = apply_action_outcome(cur, self.ctx, Action.OBSERVE, True)
                prefix += (Action.OBSERVE,)
            if not cur.final_appraisal:
                _try_suffix(prefix, cur)
        if best is not None:
            return best
        if direct.status == "error":
            return direct
        # The restricted prefix search cannot prove that no continuation exists.
        return MidstateSolution(
            solved=False,
            actions=(),
            final_quality=0,
            capped_quality=0,
            steps=0,
            duration=0,
            optimal=False,
            solve_ms=direct.solve_ms,
            inserted_nodes=direct.inserted_nodes,
            processed_nodes=direct.processed_nodes,
            status="interrupted",
            error="Interrupted",
        )

    def solve_from(
        self,
        state: SimState,
        *,
        min_quality: int = 0,
        max_steps: int = 255,
        max_duration: int = 255,
        strict_better: bool = False,
        allow_non_max_quality_override: bool | None = None,
        max_nodes: int = 0,
        timeout_ms: int = 0,
        adversarial_guard: int | None = None,
        unreliable_quality: int = 0,
    ) -> MidstateSolution:
        if state.progress >= self.ctx.recipe.progress:
            capped = min(self.ctx.target_quality, int(state.quality))
            allow_nm = (
                self.allow_non_max_quality
                if allow_non_max_quality_override is None
                else allow_non_max_quality_override
            )
            if (
                (not allow_nm and capped < self.ctx.target_quality)
                or capped < min_quality
                or (strict_better and (capped, 0, 0) == (min_quality, max_steps, max_duration))
            ):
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
            return MidstateSolution(
                solved=True,
                actions=(),
                final_quality=int(state.quality),
                capped_quality=capped,
                steps=0,
                duration=0,
                optimal=True,
                solve_ms=0.0,
                inserted_nodes=0,
                processed_nodes=0,
                status="solved",
            )

        if state.final_appraisal > 0:
            return self._solve_with_final_appraisal(
                state,
                min_quality=min_quality,
                max_steps=max_steps,
                max_duration=max_duration,
                strict_better=strict_better,
                allow_non_max_quality_override=allow_non_max_quality_override,
                max_nodes=max_nodes,
                timeout_ms=timeout_ms,
                adversarial_guard=adversarial_guard,
                unreliable_quality=unreliable_quality,
            )

        return self._solve_split_delin(
            state,
            min_quality=min_quality,
            max_steps=max_steps,
            max_duration=max_duration,
            strict_better=strict_better,
            allow_non_max_quality_override=allow_non_max_quality_override,
            max_nodes=max_nodes,
            timeout_ms=timeout_ms,
            adversarial_guard=adversarial_guard,
            unreliable_quality=unreliable_quality,
        )


class MidstateSolverPool:
    """Thread-safe LRU pool sharing precomputed MidstateSolverHandle instances across seeds."""

    def __init__(
        self,
        *,
        max_handles: int = 16,
        threads_per_handle: int = 4,
    ) -> None:
        self.max_handles = max(1, int(max_handles))
        self.threads_per_handle = max(0, int(threads_per_handle))
        self._handles: OrderedDict[tuple, MidstateSolverHandle] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def make_key(
        ctx: SimContext,
        *,
        adversarial: bool,
        backload_progress: bool,
        allow_non_max_quality: bool,
        extra_cp_headroom: int | None,
    ) -> tuple:
        r = ctx.recipe
        s = ctx.stats
        headroom = _resolve_extra_cp_headroom(ctx, extra_cp_headroom)
        return (
            s.craftsmanship,
            s.control,
            s.cp,
            s.level,
            s.specialist,
            s.delineations,
            s.manipulation,
            r.progress,
            r.quality,
            r.durability,
            ctx.base_progress,
            ctx.base_quality,
            r.job_level,
            r.is_expert,
            r.conditions_flag,
            r.stellar_steady_hand_charges,
            ctx.target_quality,
            ctx.max_steps,
            bool(adversarial),
            bool(backload_progress),
            bool(allow_non_max_quality),
            headroom,
        )

    def get_or_create(
        self,
        ctx: SimContext,
        *,
        adversarial: bool = False,
        backload_progress: bool = False,
        allow_non_max_quality: bool = True,
        extra_cp_headroom: int | None = None,
    ) -> MidstateSolverHandle:
        key = self.make_key(
            ctx,
            adversarial=adversarial,
            backload_progress=backload_progress,
            allow_non_max_quality=allow_non_max_quality,
            extra_cp_headroom=extra_cp_headroom,
        )
        with self._lock:
            existing = self._handles.get(key)
            if existing is not None:
                self._handles.move_to_end(key)
                return existing

        handle = MidstateSolverHandle.create(
            ctx,
            adversarial=adversarial,
            backload_progress=backload_progress,
            allow_non_max_quality=allow_non_max_quality,
            extra_cp_headroom=extra_cp_headroom,
            threads=self.threads_per_handle,
        )
        evicted: list[MidstateSolverHandle] = []
        with self._lock:
            if key in self._handles:
                # Another thread built the same handle concurrently; close duplicate.
                evicted.append(handle)
                self._handles.move_to_end(key)
                res = self._handles[key]
            else:
                self._handles[key] = handle
                while len(self._handles) > self.max_handles:
                    _, old_h = self._handles.popitem(last=False)
                    evicted.append(old_h)
                res = handle
        for h in evicted:
            h.close()
        return res

    def __len__(self) -> int:
        with self._lock:
            return len(self._handles)

    def close_all(self) -> None:
        with self._lock:
            items = list(self._handles.values())
            self._handles.clear()
        for h in items:
            h.close()

    def __enter__(self) -> MidstateSolverPool:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close_all()
