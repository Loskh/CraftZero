from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator

from craftzero.model.network import CraftResNetMLP
from craftzero.search.config import SearchConfig
from craftzero.search.low_gear import NeuralRaphaelEvaluator
from craftzero.search.mcts import StochasticMCTS
from craftzero.search.mpc import MidstateContinuationOracle, MPCConfig
from craftzero.sim.conditions import VERSION as RULES_VERSION
from craftzero.sim.constants import ACTION_NAMES, Action, Condition
from craftzero.sim.env import TargetRewardFn
from craftzero.sim.recipe import SimContext
from craftzero.sim.rules import apply_action_outcome, next_condition_dist
from craftzero.sim.state import SimState
from craftzero.v4.decision import fixed_advice
from craftzero.v4.encoding import SCHEMA as V4_SCHEMA
from craftzero.v4.handoff import AsyncCertificateProbe, StrictHandoffController
from craftzero.v4.identity import Match, context, identify


class RecipePayload(BaseModel):
    recipe_id: int | None = None
    is_expert: bool = False
    job_level: int = 100
    rlvl: int | None = None
    conditions_flag: int = 15
    durability: int
    quality: int
    progress: int
    quality_modifier: int
    quality_divider: int
    progress_modifier: int
    progress_divider: int
    stellar_steady_hand_charges: int = 0


class StatsPayload(BaseModel):
    craftsmanship: int
    control: int
    cp: int
    level: int = Field(default=100, ge=1)
    manipulation: bool = True
    splendorous_buff: bool = False
    specialist: bool = False


class StatePayload(BaseModel):
    material_miracle_available: bool = False
    material_miracle_remaining_seconds: float = Field(default=0, ge=0, le=45)
    step: int = 0
    progress: int = 0
    quality: int = 0
    durability: int = 70
    cp: int = Field(default=600, ge=0)
    condition: int = 0
    inner_quiet: int = 0
    muscle_memory: int = 0
    waste_not: int = 0
    veneration: int = 0
    innovation: int = 0
    great_strides: int = 0
    manipulation: int = 0
    final_appraisal: int = 0
    stellar_steady_hand: int = 0
    trained_perfection_active: bool = False
    trained_perfection_used: bool = False
    heart_and_soul_active: bool = False
    heart_and_soul_used: bool = False
    quick_innovation_used: bool = False
    careful_obs_used: int = 0
    stellar_steady_hand_charges: int = 0
    expedience_active: bool = False
    combo: int = 0

    @model_validator(mode="after")
    def check_miracle(self) -> StatePayload:
        if self.material_miracle_available and self.material_miracle_remaining_seconds > 0:
            raise ValueError("An active Material Miracle cannot be activated again")
        return self


class AdviseRequest(BaseModel):
    schema_version: int | None = Field(default=None, ge=1, le=4)
    craft_id: str | None = None
    state_source: str | None = None
    action_count: int | None = None
    observed_action: int | str | None = None
    observed_at: datetime | None = None
    confirmed_at: datetime | None = None
    recipe: RecipePayload
    stats: StatsPayload
    starting_quality: int = 0
    target_quality: int | None = Field(default=None, ge=0)
    state: StatePayload
    sims: int | None = Field(default=None, ge=1, le=2048)


class HeadValues(BaseModel):
    value: float
    p_success: float
    rem_steps: float
    expected_quality_ratio: float
    can_finish: bool
    qub: float
    slb: float
    root_value: float


class CandidateInfo(BaseModel):
    action: int
    prob: float
    prior: float
    q_value: float
    visits: int
    is_safe: bool


class ServeMeta(BaseModel):
    model_name: str | None = None
    encoder: str | None = None
    num_actions: int | None = None
    rules_version: str = ""
    decision_source: str = ""
    recipe_id: int | None = None
    rlvl: int = 0
    match_source: str = ""
    cosmic: bool = False
    base_progress: int = 0
    base_quality: int = 0
    target_quality: int = 0
    condition_source: str = ""
    cache_hit: bool = True
    prepare_ms: float = 0.0
    miracle_available_effective: bool = False


class AdviseResponse(BaseModel):
    action: int | None
    terminal: bool
    elapsed_ms: float
    can_finish: bool = True
    sims: int = 0
    sims_executed: int = 0
    value_mode: str = ""
    heads: HeadValues | None = None
    candidates: list[CandidateInfo] = Field(default_factory=list)
    meta: ServeMeta | None = None


_MAX_SCENARIO_CACHE = 8
_MAX_CRAFT_SESSIONS = 4
_NON_LIVE_STATE_SOURCES = frozenset({"editor", "recipe_note", "rollout", "preview", "simulation"})
_NAME_TO_ACTION: dict[str, Action] = {name: action for action, (name, _) in ACTION_NAMES.items()}
_ACTION_ALIASES: dict[str, Action] = {
    "WasteNot2": Action.WASTE_NOT_2,
    "MasterMend": Action.MASTERS_MEND,
}
_NORM_TO_ACTION: dict[str, Action] = {
    **{k.lower().replace("_", ""): v for k, v in _NAME_TO_ACTION.items()},
    **{k.lower().replace("_", ""): v for k, v in _ACTION_ALIASES.items()},
    **{a.name.lower().replace("_", ""): a for a in Action},
}


def _resolve_action_name(value: int | str | None) -> Action | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        try:
            return Action(value)
        except ValueError:
            return None
    if not value:
        return None
    act = _NAME_TO_ACTION.get(value) or _ACTION_ALIASES.get(value)
    if act is not None:
        return act
    return _NORM_TO_ACTION.get(value.lower().replace("_", "").replace(" ", ""))


@dataclass(slots=True)
class _CraftSession:
    mcts: StochasticMCTS | None = None
    sims: int = 0
    last_state: SimState | None = None
    last_action: int | None = None
    rollback_root: Any = None
    rollback_action: int | None = None
    handoff: StrictHandoffController | None = None


def _checkpoint_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_model_info(ckpt: Path, model: Any, meta: Any) -> dict[str, Any]:
    cfg = getattr(model, "config", None)
    encoder = getattr(cfg, "encoder", None)
    input_dim = getattr(cfg, "input_dim", None)
    num_actions = getattr(cfg, "num_actions", None)
    training = meta.get("training") if isinstance(meta, dict) else None
    name = (
        training.get("name")
        if isinstance(training, dict) and isinstance(training.get("name"), str)
        else (ckpt.parent.name if ckpt.stem == "best" else ckpt.stem)
    )
    epoch = meta.get("epoch") if isinstance(meta, dict) and isinstance(meta.get("epoch"), int) else None
    return {
        "name": name,
        "epoch": epoch,
        "sha256": _checkpoint_sha256(ckpt),
        "encoder": encoder if isinstance(encoder, str) else "C",
        "input_dim": input_dim if isinstance(input_dim, int) and not isinstance(input_dim, bool) else 131,
        "num_actions": num_actions if isinstance(num_actions, int) and not isinstance(num_actions, bool) else 38,
        "value_mode": "decomposed",
        "schema_version": V4_SCHEMA,
    }


def _safe_can_finish(oracle: Any, sim_state: SimState) -> bool:
    fs = getattr(oracle, "finish_solver", None)
    if fs is None or not hasattr(fs, "can_finish"):
        return True
    try:
        val = fs.can_finish(sim_state)
    except Exception:
        return True
    return val if isinstance(val, bool) else True


def _extract_oracle_metrics(evaluator: Any, sim_state: SimState, ctx: SimContext) -> dict[str, Any] | None:
    query = getattr(evaluator, "query_metrics", None)
    if not callable(query):
        return None
    try:
        metrics = query(sim_state, ctx)
    except Exception:
        return None
    can_finish = getattr(metrics, "can_finish", None)
    qub = getattr(metrics, "quality_ub", None)
    slb = getattr(metrics, "step_lb", None)
    fub = getattr(metrics, "finish_progress_ub", None)
    if not (
        isinstance(can_finish, bool)
        and isinstance(qub, (int, float))
        and not isinstance(qub, bool)
        and isinstance(slb, (int, float))
        and not isinstance(slb, bool)
        and isinstance(fub, (int, float))
        and not isinstance(fub, bool)
    ):
        return None
    return {
        "can_finish": can_finish,
        "quality_ub": float(qub),
        "step_lb": float(slb),
        "finish_progress_ub": float(fub),
    }


def _next_condition_probs(
    sim_state: SimState,
    ctx: SimContext,
    action: Action | int | str | None,
) -> dict[str, float] | None:
    if action is None or sim_state.is_terminal(ctx):
        return None
    act = action if isinstance(action, Action) else _resolve_action_name(action)
    if act is None:
        return None
    try:
        after = apply_action_outcome(sim_state, ctx, act, True)
        dist = next_condition_dist(
            sim_state.condition,
            after,
            ctx,
            act,
            prev_miracle_seconds=sim_state.material_miracle_remaining_seconds,
        )
    except Exception:
        return None
    return {Condition(int(k)).name: round(float(p), 6) for k, p in dist if p > 0}


def _resolved_info(
    match: Match,
    ctx: SimContext,
    sim_state: SimState,
    action: Action | int | str | None,
) -> dict[str, Any]:
    return {
        "recipe_id": match.recipe_id,
        "rlvl": match.rlvl,
        "match_source": match.source,
        "candidate_count": len(match.candidates),
        "cosmic": match.cosmic,
        "base_progress": ctx.base_progress,
        "base_quality": ctx.base_quality,
        "starting_quality": ctx.starting_quality,
        "target_quality": ctx.target_quality,
        "full_quality": ctx.recipe.quality,
        "target_ratio": round(ctx.target_quality / max(1, ctx.recipe.quality), 6),
        "condition_version": ctx.recipe.condition_version,
        "condition_source": ctx.recipe.condition_source,
        "force_normal": ctx.recipe.force_normal,
        "miracle_available_effective": bool(sim_state.material_miracle_available),
        "base_condition_probs": {
            Condition(int(k)).name: round(float(p), 6)
            for k, p in ctx.active_conditions
            if p > 0
        },
        "next_condition_probs": _next_condition_probs(sim_state, ctx, action),
    }


def make_search_mcts(
    ctx,
    oracle,
    evaluator,
    sims: int,
    target_step_penalty: float = 1e-3,
    *,
    gumbel_max_considered: int | None = None,
    reuse_tree: bool = True,
    use_transposition_table: bool = True,
) -> StochasticMCTS:
    """Create a configured StochasticMCTS matching canonical V4.1+ Serve settings."""
    max_considered = (12 if sims >= 128 else 8) if gumbel_max_considered is None else gumbel_max_considered
    search_cfg = SearchConfig(
        num_simulations=sims,
        gumbel_max_considered=max_considered,
        eval_batch_size=8,
        reuse_tree=reuse_tree,
        use_transposition_table=use_transposition_table,
    )
    reward_fn = TargetRewardFn(step_penalty=target_step_penalty)
    return StochasticMCTS(
        ctx,
        evaluator,
        config=search_cfg,
        reward_fn=reward_fn,
        finish_solver=oracle.finish_solver,
        hard_bounds_fn=getattr(evaluator, "hard_bounds", None),
        enforce_hs_consume=True,
        prune_irrelevant_fa=True,
    )


def search_advice(
    sim_state,
    ctx,
    oracle,
    evaluator,
    sims: int,
    rng,
    target_step_penalty: float = 1e-3,
    *,
    temperature: float = 0.0,
    add_noise: bool = False,
    gumbel_max_considered: int | None = None,
    reuse_tree: bool = True,
    use_transposition_table: bool = True,
    mcts: StochasticMCTS | None = None,
):
    """Single canonical Serve search implementation for HTTP, paired MC, and self-play."""
    if mcts is None:
        mcts = make_search_mcts(
            ctx,
            oracle,
            evaluator,
            sims,
            target_step_penalty,
            gumbel_max_considered=gumbel_max_considered,
            reuse_tree=reuse_tree,
            use_transposition_table=use_transposition_table,
        )
    return mcts.search(sim_state, rng, temperature=temperature, add_noise=add_noise)


def create_serve_app(
    checkpoint_path: str | Path,
    default_sims: int = 512,
    oracle_threads: int = 4,
    target_step_penalty: float = 1e-3,
    log_dir: str | Path | None = "logs/serve",
) -> FastAPI:
    ckpt = Path(checkpoint_path)
    model, ckpt_meta = CraftResNetMLP.load_checkpoint(ckpt)
    model.eval()
    model_info = _extract_model_info(ckpt, model, ckpt_meta)
    server_info = {
        "rules_version": RULES_VERSION,
        "default_sims": int(default_sims),
        "oracle_threads": int(oracle_threads),
        "target_step_penalty": float(target_step_penalty),
    }

    lock = threading.Lock()
    log_lock = threading.Lock()
    directory = Path(log_dir).resolve() if log_dir is not None else None

    def write_log(status: int, **fields: Any) -> None:
        if directory is None:
            return
        try:
            now = datetime.now().astimezone()
            record = dict(
                timestamp=now.isoformat(timespec="milliseconds"),
                checkpoint=str(ckpt),
                model=model_info,
                server=server_info,
                status=status,
                **fields,
            )
            line = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            with log_lock:
                directory.mkdir(parents=True, exist_ok=True)
                with (directory / f"{now.date()}.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(line + "\n")
        except (OSError, ValueError, TypeError):
            logging.getLogger("uvicorn.error").exception("Cannot write CraftZero advice log in %s", directory)

    scenario_cache: OrderedDict[tuple[Any, ...], tuple[SimContext, MidstateContinuationOracle, NeuralRaphaelEvaluator]] = (
        OrderedDict()
    )
    async_probes: dict[SimContext, AsyncCertificateProbe] = {}
    craft_sessions: OrderedDict[tuple[str | None, SimContext], _CraftSession] = OrderedDict()
    rng = np.random.default_rng(0)

    def _get_craft_session(craft_id: str | None, ctx: SimContext) -> _CraftSession:
        skey = (craft_id, ctx)
        if skey in craft_sessions:
            craft_sessions.move_to_end(skey)
            return craft_sessions[skey]
        sess = _CraftSession()
        craft_sessions[skey] = sess
        while len(craft_sessions) > _MAX_CRAFT_SESSIONS:
            craft_sessions.popitem(last=False)
        return sess

    def _get_scenario(
        req: AdviseRequest,
    ) -> tuple[SimContext, MidstateContinuationOracle, NeuralRaphaelEvaluator, Match, bool, float]:
        match = identify(req)
        ctx = context(req)
        key = (ctx,)
        if key in scenario_cache:
            scenario_cache.move_to_end(key)
            cached_ctx, oracle, evaluator = scenario_cache[key]
            return cached_ctx, oracle, evaluator, match, True, 0.0

        t_prep = time.perf_counter()
        oracle = MidstateContinuationOracle(MPCConfig(threads=oracle_threads, use_adversarial=False))
        oracle.prepare_scenario(ctx)
        evaluator = NeuralRaphaelEvaluator(
            model,
            oracle,
            device="cpu",
            step_penalty=target_step_penalty,
        )
        prepare_ms = (time.perf_counter() - t_prep) * 1000.0
        async_probes[ctx] = AsyncCertificateProbe(ctx, oracle)
        scenario_cache[key] = (ctx, oracle, evaluator)
        while len(scenario_cache) > _MAX_SCENARIO_CACHE:
            evicted_key, (_, evicted_oracle, _) = scenario_cache.popitem(last=False)
            evicted_ctx = evicted_key[0]
            evicted_probe = async_probes.pop(evicted_ctx, None)
            if evicted_probe is not None:
                evicted_probe.cancel()
            for skey in [k for k in craft_sessions if k[1] == evicted_ctx]:
                craft_sessions.pop(skey, None)
            close_fn = getattr(evicted_oracle, "close", None)
            if callable(close_fn):
                close_fn()
        return ctx, oracle, evaluator, match, False, prepare_ms

    app = FastAPI(title="CraftZero Craftimizer Sidecar", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.model_info = model_info
    app.state.server_info = server_info

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "checkpoint": str(ckpt),
            "model": model_info,
            "server": server_info,
        }

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        if request.url.path == "/advise":
            write_log(
                422,
                received_at=datetime.now().astimezone().isoformat(timespec="milliseconds"),
                errors=[{"loc": e["loc"], "type": e["type"], "msg": e.get("msg", "")} for e in exc.errors()],
            )
        return await request_validation_exception_handler(request, exc)

    @app.post("/advise", response_model=AdviseResponse)
    def advise(req: AdviseRequest) -> AdviseResponse:
        if directory is None:
            return solve(req)[0]
        received_at = datetime.now().astimezone().isoformat(timespec="milliseconds")
        started = time.perf_counter()
        target = req.recipe.quality if req.target_quality is None else min(req.target_quality, req.recipe.quality)
        fields = dict(
            received_at=received_at,
            request=req.model_dump(mode="json"),
            target_quality=target,
            sims_budget=req.sims or default_sims,
        )
        try:
            result, trace = solve(req)
        except HTTPException as exc:
            write_log(
                exc.status_code,
                **fields,
                error_type=type(exc).__name__,
                error=str(exc.detail),
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
            )
            raise
        except Exception as exc:
            write_log(
                500,
                **fields,
                error_type=type(exc).__name__,
                error=str(exc),
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
            )
            raise
        write_log(200, **fields, **trace, response=result.model_dump(mode="json"))
        return result

    def _build_meta(
        *,
        decision_source: str,
        match: Match,
        ctx: SimContext,
        sim_state: SimState,
        cache_hit: bool,
        prepare_ms: float,
    ) -> ServeMeta:
        return ServeMeta(
            model_name=model_info["name"],
            encoder=model_info["encoder"],
            num_actions=model_info["num_actions"],
            rules_version=RULES_VERSION,
            decision_source=decision_source,
            recipe_id=match.recipe_id,
            rlvl=match.rlvl,
            match_source=match.source,
            cosmic=match.cosmic,
            base_progress=ctx.base_progress,
            base_quality=ctx.base_quality,
            target_quality=ctx.target_quality,
            condition_source=ctx.recipe.condition_source,
            cache_hit=cache_hit,
            prepare_ms=round(prepare_ms, 3),
            miracle_available_effective=bool(sim_state.material_miracle_available),
        )

    def _build_trace(
        *,
        decision_source: str,
        match: Match,
        ctx: SimContext,
        sim_state: SimState,
        evaluator: NeuralRaphaelEvaluator,
        action: Action | int | str | None,
        cache_hit: bool,
        prepare_ms: float,
        total_ms: float,
        search_info: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        trace: dict[str, Any] = {
            "decision_source": decision_source,
            "resolved": _resolved_info(match, ctx, sim_state, action),
            "oracle": _extract_oracle_metrics(evaluator, sim_state, ctx),
            "timing": {
                "cache_hit": cache_hit,
                "prepare_ms": round(prepare_ms, 3),
                "solve_ms": round(max(0.0, total_ms - prepare_ms), 3),
                "total_ms": round(total_ms, 3),
            },
        }
        if search_info is not None:
            trace["search"] = search_info
        return trace

    def solve(req: AdviseRequest) -> tuple[AdviseResponse, dict[str, Any]]:
        t0 = time.perf_counter()
        if req.schema_version is not None and req.schema_version not in (1, 4):
            raise HTTPException(422, "Unsupported request schema")
        if req.schema_version != 4 and req.state.material_miracle_available:
            raise HTTPException(422, "Material Miracle requires v4 client action support")
        st = req.state
        sim_state = SimState(
            step=st.step,
            progress=st.progress,
            quality=st.quality,
            durability=st.durability,
            cp=st.cp,
            condition=st.condition,
            inner_quiet=st.inner_quiet,
            muscle_memory=st.muscle_memory,
            waste_not=st.waste_not,
            veneration=st.veneration,
            innovation=st.innovation,
            great_strides=st.great_strides,
            manipulation=st.manipulation,
            final_appraisal=st.final_appraisal,
            stellar_steady_hand=st.stellar_steady_hand,
            trained_perfection_active=st.trained_perfection_active,
            trained_perfection_used=st.trained_perfection_used,
            heart_and_soul_active=st.heart_and_soul_active,
            heart_and_soul_used=st.heart_and_soul_used,
            quick_innovation_used=st.quick_innovation_used,
            careful_obs_used=st.careful_obs_used,
            stellar_steady_hand_charges=st.stellar_steady_hand_charges,
            expedience_active=st.expedience_active,
            combo=st.combo,
            material_miracle_available=st.material_miracle_available,
            material_miracle_remaining_seconds=st.material_miracle_remaining_seconds,
        )

        is_preview = req.state_source in _NON_LIVE_STATE_SOURCES
        with lock:
            ctx, oracle, evaluator, match, cache_hit, prepare_ms = _get_scenario(req)
            if sim_state.is_terminal(ctx) or sim_state.step >= ctx.max_steps:
                if not is_preview and (req.craft_id, ctx) in craft_sessions:
                    sess = craft_sessions[(req.craft_id, ctx)]
                    if sess.mcts is not None:
                        sess.mcts.reset()
                    if sess.handoff is not None:
                        sess.handoff.reset()
                    sess.last_state = None
                    sess.last_action = None
                    sess.rollback_root = None
                    sess.rollback_action = None
                total_ms = (time.perf_counter() - t0) * 1000.0
                resp = AdviseResponse(
                    action=None,
                    terminal=True,
                    elapsed_ms=total_ms,
                    can_finish=sim_state.is_completed(ctx),
                    meta=_build_meta(
                        decision_source="terminal",
                        match=match,
                        ctx=ctx,
                        sim_state=sim_state,
                        cache_hit=cache_hit,
                        prepare_ms=prepare_ms,
                    ),
                )
                return resp, _build_trace(
                    decision_source="terminal",
                    match=match,
                    ctx=ctx,
                    sim_state=sim_state,
                    evaluator=evaluator,
                    action=None,
                    cache_hit=cache_hit,
                    prepare_ms=prepare_ms,
                    total_ms=total_ms,
                )

            fixed, origin = fixed_advice(sim_state, ctx, oracle)
            if fixed is not None:
                if not is_preview and (req.craft_id, ctx) in craft_sessions:
                    sess = craft_sessions[(req.craft_id, ctx)]
                    sess.rollback_root = None
                    sess.rollback_action = None
                    sess.last_state = sim_state
                    sess.last_action = int(fixed)
                action_id = int(fixed)
                source = origin or "fixed"
                total_ms = (time.perf_counter() - t0) * 1000.0
                resp = AdviseResponse(
                    action=action_id,
                    terminal=False,
                    elapsed_ms=total_ms,
                    can_finish=_safe_can_finish(oracle, sim_state),
                    value_mode=source,
                    meta=_build_meta(
                        decision_source=source,
                        match=match,
                        ctx=ctx,
                        sim_state=sim_state,
                        cache_hit=cache_hit,
                        prepare_ms=prepare_ms,
                    ),
                )
                return resp, _build_trace(
                    decision_source=source,
                    match=match,
                    ctx=ctx,
                    sim_state=sim_state,
                    evaluator=evaluator,
                    action=fixed,
                    cache_hit=cache_hit,
                    prepare_ms=prepare_ms,
                    total_ms=total_ms,
                )

            if not is_preview:
                sess_h = _get_craft_session(req.craft_id, ctx)
                if sess_h.handoff is None:
                    sess_h.handoff = StrictHandoffController(
                        ctx,
                        oracle,
                        evaluator,
                        async_probe=async_probes.get(ctx),
                    )
                handoff_act = sess_h.handoff.advise(sim_state)
                if handoff_act is not None:
                    if sess_h.mcts is not None:
                        sess_h.mcts.reset()
                    sess_h.rollback_root = None
                    sess_h.rollback_action = None
                    sess_h.last_state = sim_state
                    sess_h.last_action = int(handoff_act)
                    action_id = int(handoff_act)
                    total_ms = (time.perf_counter() - t0) * 1000.0
                    resp = AdviseResponse(
                        action=action_id,
                        terminal=False,
                        elapsed_ms=total_ms,
                        can_finish=True,
                        sims=0,
                        value_mode="mpc_handoff",
                        meta=_build_meta(
                            decision_source="mpc_handoff",
                            match=match,
                            ctx=ctx,
                            sim_state=sim_state,
                            cache_hit=cache_hit,
                            prepare_ms=prepare_ms,
                        ),
                    )
                    return resp, _build_trace(
                        decision_source="mpc_handoff",
                        match=match,
                        ctx=ctx,
                        sim_state=sim_state,
                        evaluator=evaluator,
                        action=handoff_act,
                        cache_hit=cache_hit,
                        prepare_ms=prepare_ms,
                        total_ms=total_ms,
                        search_info={"handoff": sess_h.handoff.stats()},
                    )

            sims = int(req.sims if req.sims is not None else default_sims)
            if is_preview:
                res = search_advice(
                    sim_state,
                    ctx,
                    oracle,
                    evaluator,
                    sims,
                    rng,
                    target_step_penalty,
                    reuse_tree=False,
                    use_transposition_table=True,
                )
            else:
                sess = _get_craft_session(req.craft_id, ctx)
                if sess.mcts is None or sess.sims != sims:
                    sess.mcts = make_search_mcts(
                        ctx,
                        oracle,
                        evaluator,
                        sims,
                        target_step_penalty,
                        reuse_tree=True,
                        use_transposition_table=True,
                    )
                    sess.sims = sims
                    sess.last_state = None
                    sess.last_action = None
                    sess.rollback_root = None
                    sess.rollback_action = None

                obs_act = _resolve_action_name(req.observed_action)
                pref_act = int(obs_act) if obs_act is not None else sess.last_action

                if (
                    sess.last_state == sim_state
                    and sess.mcts.root is not None
                    and sess.mcts.root.state == sim_state
                ):
                    pass
                elif (
                    sess.rollback_root is not None
                    and sess.last_state is not None
                    and sim_state.step == sess.last_state.step
                    and sim_state != sess.last_state
                ):
                    rb_pref = int(obs_act) if obs_act is not None else sess.rollback_action
                    reused = sess.mcts.advance_root_any(
                        sim_state,
                        preferred_action=rb_pref,
                        from_node=sess.rollback_root,
                        prune_table=True,
                    )
                    if not reused:
                        sess.mcts.reset()
                    sess.rollback_root = None
                    sess.rollback_action = None
                elif req.state_source == "prediction":
                    prev_root = sess.mcts.root
                    reused = sess.mcts.advance_root_any(
                        sim_state,
                        preferred_action=pref_act,
                        prune_table=False,
                    )
                    if reused:
                        sess.rollback_root = prev_root
                        sess.rollback_action = pref_act
                        sess.mcts._prune_node_table(prev_root, sess.mcts.root)
                    else:
                        sess.mcts.reset()
                        sess.rollback_root = None
                        sess.rollback_action = None
                else:
                    reused = sess.mcts.advance_root_any(
                        sim_state,
                        preferred_action=pref_act,
                        prune_table=True,
                    )
                    if not reused:
                        sess.mcts.reset()
                    sess.rollback_root = None
                    sess.rollback_action = None

                res = search_advice(
                    sim_state,
                    ctx,
                    oracle,
                    evaluator,
                    sims,
                    rng,
                    target_step_penalty,
                    reuse_tree=True,
                    use_transposition_table=True,
                    mcts=sess.mcts,
                )
                sess.last_state = sim_state
                sess.last_action = int(res.action)

            search_info = {
                "tree_reused": bool(getattr(res, "tree_reused", False)),
                "tt_hits": int(getattr(res, "tt_hits", 0)),
                "distinct_leaves": int(getattr(res, "distinct_leaves", 0)),
            }
            best_action = Action(res.action)
            action_id = int(best_action)
            fs = oracle.finish_solver
            can_finish = _safe_can_finish(oracle, sim_state)
            det = evaluator.predict_detailed(sim_state, ctx)
            heads = HeadValues(
                value=float(det["value"]),
                p_success=float(det["p_success"]),
                rem_steps=float(det["rem_steps"]),
                expected_quality_ratio=float(det["expected_quality_ratio"]),
                can_finish=bool(det["can_finish"] >= 0.5),
                qub=float(det["qub"]),
                slb=float(det["slb"]),
                root_value=float(res.root_value),
            )
            candidates: list[CandidateInfo] = []
            for row in res.top_actions[:8]:
                act = Action(row["action"])
                candidates.append(
                    CandidateInfo(
                        action=int(act),
                        prob=float(row["prob"]),
                        prior=float(row["prior"]),
                        q_value=float(row["q_value"]),
                        visits=int(row["visits"]),
                        is_safe=bool(fs.is_action_safe(sim_state, act)) if fs is not None else True,
                    )
                )
            total_ms = (time.perf_counter() - t0) * 1000.0
            resp = AdviseResponse(
                action=action_id,
                terminal=False,
                elapsed_ms=total_ms,
                can_finish=bool(can_finish),
                sims=sims,
                sims_executed=res.sims_executed,
                value_mode="decomposed",
                heads=heads,
                candidates=candidates,
                meta=_build_meta(
                    decision_source="search",
                    match=match,
                    ctx=ctx,
                    sim_state=sim_state,
                    cache_hit=cache_hit,
                    prepare_ms=prepare_ms,
                ),
            )
            return resp, _build_trace(
                decision_source="search",
                match=match,
                ctx=ctx,
                sim_state=sim_state,
                evaluator=evaluator,
                action=best_action,
                cache_hit=cache_hit,
                prepare_ms=prepare_ms,
                total_ms=total_ms,
                search_info=search_info,
            )

    return app
