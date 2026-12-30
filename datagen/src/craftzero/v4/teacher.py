"""Generate Raphael-assisted trajectories for cold start, distillation, and ExIt."""

from __future__ import annotations

import gzip
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import lru_cache

import numpy as np
import torch

from craftzero.model.network import NetworkConfig
from craftzero.pipeline.artifacts import digest, load, save, sha, training_model, version
from craftzero.raphael.midstate_solver import load_solver_lib
from craftzero.search.heuristic import O1RaphaelEvaluator
from craftzero.search.low_gear import NeuralRaphaelEvaluator
from craftzero.search.mpc import MidstateContinuationOracle, MPCConfig
from craftzero.serve import search_advice
from craftzero.sim.constants import Action
from craftzero.sim.rules import is_action_legal, legal_action_mask
from craftzero.sim.state import SimState
from craftzero.v4.arena import draw
from craftzero.v4.decision import fixed_advice
from craftzero.v4.freeze import scenario_partition
from craftzero.v4.handoff import HandoffConfig, StrictHandoffController
from craftzero.v4.inference_server import InferenceBatchServer, RemoteNeuralRaphaelEvaluator
from craftzero.v4.sampling import context, read_cases, verify_case
from craftzero.v4.verify import evidence, goal, robust

MM = Action.MATERIAL_MIRACLE
TP = Action.TRAINED_PERFECTION

_CF_OPENING_EXCLUDE = frozenset(
    {
        Action.OBSERVE,
        Action.CAREFUL_OBSERVATION,
        Action.FINAL_APPRAISAL,
        Action.TRICKS_OF_THE_TRADE,
    }
)

_REMOTE_STATE: dict | None = None


def _init_remote_worker(model_config: NetworkConfig, slot_queue, req_queue, resp_queues) -> None:
    global _REMOTE_STATE
    wid = int(slot_queue.get())
    _REMOTE_STATE = dict(
        model_config=model_config,
        worker_id=wid,
        req_queue=req_queue,
        resp_queue=resp_queues[wid],
    )


@dataclass(frozen=True)
class ExplorationConfig:
    """Self-play exploration and counterfactual intervention settings."""

    enabled: bool = False
    temp_early: float = 0.5
    temp_mid: float = 0.0
    cutoff_early: int = 4
    cutoff_mid: int = 14
    gumbel_max_considered: int = 12
    cf_opening_prob: float = 0.0
    cf_defer_tp_prob: float = 0.0
    defer_tp_until: int = 10

    def params_for_step(self, step: int) -> tuple[float, bool, int]:
        if not self.enabled:
            return 0.0, False, 8
        if step < self.cutoff_early:
            return self.temp_early, True, self.gumbel_max_considered
        if step < self.cutoff_mid:
            return self.temp_mid, True, self.gumbel_max_considered
        return 0.0, False, 8

    @classmethod
    def from_cfg(cls, cfg: dict) -> ExplorationConfig | None:
        if not any(cfg.get(k) for k in ("explore", "cf_opening_prob", "cf_defer_tp_prob")):
            return None
        return cls(
            enabled=bool(cfg.get("explore", False)),
            temp_early=float(cfg.get("temp_early", 0.5)),
            temp_mid=float(cfg.get("temp_mid", 0.0)),
            cutoff_early=int(cfg.get("cutoff_early", 4)),
            cutoff_mid=int(cfg.get("cutoff_mid", 14)),
            gumbel_max_considered=int(cfg.get("gumbel_max_considered", 12)),
            cf_opening_prob=float(cfg.get("cf_opening_prob", 0.0)),
            cf_defer_tp_prob=float(cfg.get("cf_defer_tp_prob", 0.0)),
            defer_tp_until=int(cfg.get("defer_tp_until", 10)),
        )


def _sample_cf_opening(mask: np.ndarray, rng: np.random.Generator) -> Action:
    legal = [int(a) for a in np.flatnonzero(mask)]
    filtered = [a for a in legal if Action(a) not in _CF_OPENING_EXCLUDE]
    pool = filtered if filtered else legal
    return Action(int(pool[int(rng.integers(len(pool)))]))


def rollout(
    c,
    oracle,
    ev,
    seed,
    timing,
    proof,
    budget,
    *,
    explore: ExplorationConfig | None = None,
):
    s = replace(SimState.initial(c), material_miracle_available=timing != "off")
    # Final Appraisal can recur without advancing the step counter. Draw per
    # action and keep search and exploration independent of the replay seed stream.
    env_rng = np.random.default_rng(seed)
    search_rng, cf_rng = env_rng.spawn(2)
    cf_open = bool(
        explore and explore.cf_opening_prob > 0 and cf_rng.random() < explore.cf_opening_prob
    )
    cf_defer_tp = bool(
        explore and explore.cf_defer_tp_prob > 0 and cf_rng.random() < explore.cf_defer_tp_prob
    )
    decisions = []
    route = list(proof["actions"]) if proof["guarantee"] else []
    if route and not robust(s, c, route):
        raise ValueError("invalid certificate")
    handoff = StrictHandoffController(c, oracle, ev, HandoffConfig.for_collection())
    while not s.is_terminal(c) and s.step < c.max_steps:
        mask = legal_action_mask(s, c)
        metrics = ev.query_metrics(s, c)
        pi = np.zeros(len(mask))
        sims = 0
        value = None
        a, origin = fixed_advice(s, c, oracle)
        if a is not None:
            route.clear()
        elif route:
            a = Action(route.pop(0))
            origin = "certificate"
        elif mask[MM] and timing in ("early", "late") and s.step >= (2 if timing == "early" else 9):
            a = MM
            origin = "forced"
        elif cf_open and s.step == 0 and int(mask.sum()) > 1:
            a = _sample_cf_opening(mask, cf_rng)
            origin = "cf_opening"
        if a is None:
            a = handoff.advise(s)
            origin = "mpc"
        if a is None:
            origin = "search"
            if isinstance(ev, O1RaphaelEvaluator):
                ev._next_eval_is_root = True
            obs = replace(s, material_miracle_available=False) if timing in ("early", "late") else s
            deferred_tp = False
            if (
                cf_defer_tp
                and explore is not None
                and s.step < explore.defer_tp_until
                and mask[TP]
                and int(mask.sum()) > 1
            ):
                obs = replace(obs, trained_perfection_used=True)
                deferred_tp = True
            temp, add_noise, max_cons = (
                explore.params_for_step(s.step) if explore is not None else (0.0, False, 8)
            )
            res = search_advice(
                obs,
                c,
                oracle,
                ev,
                budget,
                search_rng,
                temperature=temp,
                add_noise=add_noise,
                gumbel_max_considered=max_cons,
            )
            sims = res.sims_executed
            a = Action(res.action)
            value = float(res.root_value)
            pi = res.policy.astype(float)
            if deferred_tp:
                origin = "cf_defer_tp"
        else:
            pi[a] = 1.0
        if not mask[a]:
            if not is_action_legal(s, c, a, prune_noop=False):
                raise ValueError((a, s))
            mask[a] = True
        if not np.isclose(pi.sum(), 1.0) or pi[~mask].sum() > 1e-6:
            raise ValueError((pi, mask))
        after, ok = draw(s, c, a, *env_rng.random(2))
        decisions.append(
            dict(
                state=asdict(s),
                metrics=asdict(metrics),
                mask=np.flatnonzero(mask).tolist(),
                policy=[[int(k), float(pi[k])] for k in np.flatnonzero(pi)],
                source=origin,
                sims=int(sims),
                value=value,
                action=int(a),
                success=ok,
                condition=int(after.condition),
            )
        )
        s = after
    if proof["guarantee"] and not goal(s, c):
        raise ValueError("lost certificate")
    return dict(
        seed=seed,
        timing=timing,
        proof=proof,
        ctx=asdict(c),
        decisions=decisions,
        final=asdict(s),
        hit=goal(s, c),
        completed=s.is_completed(c),
        quality=min(s.quality / c.recipe.quality, 1.0) if s.is_completed(c) else 0.0,
    )


@lru_cache(maxsize=1)
def _model(path, fingerprint, partition):
    if sha(path) != fingerprint:
        raise ValueError("Teacher checkpoint changed")
    return training_model(path, partition=partition).eval()


def worker(job):
    path, x, cfg, first = job
    torch.set_num_threads(1)
    verify_case(x)
    c = context(x)
    with MidstateContinuationOracle(MPCConfig(threads=1, use_adversarial=False)) as oracle:
        oracle.prepare_scenario(c)
        if not cfg["model"]:
            ev = O1RaphaelEvaluator(oracle)
        elif _REMOTE_STATE is not None:
            ev = RemoteNeuralRaphaelEvaluator(
                _REMOTE_STATE["model_config"],
                oracle,
                _REMOTE_STATE["worker_id"],
                _REMOTE_STATE["req_queue"],
                _REMOTE_STATE["resp_queue"],
            )
        else:
            ev = NeuralRaphaelEvaluator(
                _model(cfg["model"], cfg["model_sha"], cfg["partition"]), oracle
            )
        proof = evidence(c, oracle, ms=0, nodes=cfg["solve_nodes"])
        timing = "auto" if x["miracle"] == "start" else "off"
        episodes = [
            rollout(
                c,
                oracle,
                ev,
                first + j,
                timing,
                proof,
                cfg["budget"],
                explore=ExplorationConfig.from_cfg(cfg),
            )
            for j in range(cfg["games"])
        ]
    body = dict(case=x, episodes=episodes, config=digest(cfg))
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(
        gzip.compress(json.dumps(body, allow_nan=False).encode(), compresslevel=2, mtime=0)
    )
    tmp.replace(path)
    return path.name, sha(path)


def generation_cases(folder, dev):
    train, val = read_cases(folder, "train", "val")
    val = [x for x in val if x["axis"] == "unseen"]
    # Keep development labels separate from the training buffers.
    selected = {}
    for x in val:
        if x["grade"] == "normal":
            selected.setdefault(x["group"], x)
    val = list(selected.values())
    if dev > len(val):
        raise ValueError("Too few independent development groups")
    return train + val[:dev]


def generate(
    folder,
    out,
    *,
    model=None,
    mode=None,
    workers=1,
    dev=65,
    games=4,
    budget=96,
    seed=2026,
    solve_nodes=60000,
    infer_device="cpu",
    **explore,
):
    mode = mode or ("neural" if model else "heuristic")
    if mode not in {"heuristic", "neural", "exit"} or bool(model) != (mode != "heuristic"):
        raise ValueError(f"Check {mode} teacher mode and explicit model path")
    if min(workers, dev, games, budget, solve_nodes) < 1:
        raise ValueError("Positive workers, dev, games, budget and node limit required")
    unknown = explore.keys() - (
        ExplorationConfig.__dataclass_fields__.keys() - {"enabled"} | {"explore"}
    )
    if unknown:
        raise ValueError(f"Unknown exploration settings {sorted(unknown)}")
    for key in ("cf_opening_prob", "cf_defer_tp_prob"):
        if not 0 <= explore.get(key, 0) <= 1:
            raise ValueError(f"Invalid probability for {key}")
    cases = generation_cases(folder, dev)
    # Validate the native midstate and finish APIs before writing shards or spawning workers.
    solver = load_solver_lib()
    model_sha = sha(model) if model else None
    partition = scenario_partition(folder)
    # Check provenance before opening an output. Keep the CPU worker cache
    # separate because InferenceBatchServer moves its model onto its device.
    parent = training_model(model, partition=partition) if model else None
    device = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if model and infer_device == "auto"
        else infer_device
    )
    cfg = dict(
        mode=mode,
        infer_device=device if model else None,
        version=version(),
        scenarios=sha(folder / "manifest.json"),
        partition=partition,
        solver_sha=sha(solver._name),
        model=str(model) if model else None,
        model_sha=model_sha,
        budget=budget,
        games=games,
        seed=seed,
        dev=dev,
        solve_nodes=solve_nodes,
        **explore,
    )
    save(out / "config.json", cfg, frozen=True)
    save(out / "cases.json", cases, frozen=True)
    jobs = []
    files = {}
    for i, x in enumerate(cases):
        path = out / f"{i:06}.json.gz"
        marker = path.with_suffix(".sha256")
        if marker.exists():
            if not path.exists() or sha(path) != load(marker):
                raise ValueError(f"Damaged shard {path}")
            files[path.name] = load(marker)
        else:
            jobs.append((path, x, cfg, seed + i * games))

    def collect(results):
        for i, (name, h) in enumerate(results):
            save((out / name).with_suffix(".sha256"), h)
            files[name] = h
            if i % 25 == 0 or i + 1 == len(jobs):
                print(f"Generated {len(files)}/{len(cases)}", flush=True)

    if jobs:
        mp_ctx = mp.get_context("spawn")
        if model and device != "cpu":
            with InferenceBatchServer(parent, workers, device=device, mp_ctx=mp_ctx) as srv:
                with ProcessPoolExecutor(
                    workers,
                    mp_context=mp_ctx,
                    initializer=_init_remote_worker,
                    initargs=(srv.model_config, srv.slot_queue, srv.req_queue, srv.resp_queues),
                ) as pool:
                    collect(pool.map(worker, jobs))
        elif workers > 1:
            with ProcessPoolExecutor(workers, mp_context=mp_ctx) as pool:
                collect(pool.map(worker, jobs))
        else:
            collect(map(worker, jobs))
    save(
        out / "manifest.json",
        dict(version=version(), config=digest(cfg), cases=digest(cases), files=files),
        frozen=True,
    )
