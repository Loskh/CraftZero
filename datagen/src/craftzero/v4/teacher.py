"""Generate matched V4.1+ self-play trajectories with canonical Gumbel-Max DAG MCTS."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from craftzero.model.network import CraftResNetMLP, NetworkConfig
from craftzero.search.low_gear import NeuralRaphaelEvaluator
from craftzero.search.mpc import MidstateContinuationOracle, MPCConfig
from craftzero.serve import search_advice
from craftzero.sim.conditions import VERSION
from craftzero.sim.constants import Action
from craftzero.sim.rules import is_action_legal, legal_action_mask
from craftzero.sim.state import SimState
from craftzero.v4.arena import draw, network
from craftzero.v4.decision import finish
from craftzero.v4.encoding import ACTIONS, SCHEMA
from craftzero.v4.inference_server import InferenceBatchServer, RemoteNeuralRaphaelEvaluator
from craftzero.v4.materials import tables
from craftzero.v4.panels import ROOT, SEED, group, mechanism
from craftzero.v4.sampling import (
    adaptive_generation_indices,
    environment,
    generation_indices,
    scenario,
    variant,
)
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
    rng = np.random.default_rng(seed)
    stream = rng.random((c.max_steps + 12, 2))
    cf_rng = np.random.default_rng(seed + 7919)
    cf_open = bool(explore and explore.cf_opening_prob > 0 and cf_rng.random() < explore.cf_opening_prob)
    cf_defer_tp = bool(
        explore and explore.cf_defer_tp_prob > 0 and cf_rng.random() < explore.cf_defer_tp_prob
    )
    decisions = []
    route = list(proof["actions"]) if proof["guarantee"] else []
    if route and not robust(s, c, route):
        raise ValueError("invalid certificate")
    for u, v in stream:
        if s.is_terminal(c) or s.step >= c.max_steps:
            break
        mask = legal_action_mask(s, c)
        metrics = ev.query_metrics(s, c)
        pi = np.zeros(len(mask))
        sims = 0
        value = None
        a = None
        if route:
            a = Action(route.pop(0))
            origin = "certificate"
        elif s.quality < c.target_quality and mask[Action.TRAINED_EYE]:
            a = Action.TRAINED_EYE
            origin = "eye"
        elif s.quality >= c.target_quality:
            a = finish(s, c, oracle)
            origin = "finish"
        elif mask[MM] and timing in ("early", "late") and s.step >= (2 if timing == "early" else 9):
            a = MM
            origin = "forced"
        elif cf_open and s.step == 0 and int(mask.sum()) > 1:
            a = _sample_cf_opening(mask, cf_rng)
            origin = "cf_opening"
        if a is None:
            origin = "search"
            double = proof["difficulty"] == "near" or (
                s.step > 0
                and abs(metrics.quality_ub - c.target_quality) < c.base_quality
                and 0 < s.durability <= 15
            )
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
                budget * (2 if double else 1),
                rng,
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
        after, ok = draw(s, c, a, u, v)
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


def worker(job):
    path, index, cfg = job
    torch.set_num_threads(1)
    seed = cfg["seed"]
    case = scenario(index, seed)
    model = None if _REMOTE_STATE is not None else network(Path(cfg["path"]), cfg["sha256"])
    explore = ExplorationConfig.from_cfg(cfg)
    data = dict(
        case=asdict(case),
        group=group(case.rid),
        mechanism=mechanism(case.rid),
        index=index,
        episodes=[],
    )
    base, _ = case.contexts()
    t0 = time.perf_counter()
    with MidstateContinuationOracle(MPCConfig(threads=1, use_adversarial=False)) as oracle:
        oracle.prepare_scenario(base)
        data["prepare"] = time.perf_counter() - t0

        @lru_cache(maxsize=64)
        def certificate(ctx):
            return evidence(ctx, oracle, ms=cfg["solve_ms"])

        for j in range(cfg["games"]):
            c, band, timing, trial = variant(case, index, j, seed)
            arms = (
                [("both", band)]
                if band not in ("white", "scarce", "rich")
                else [("mix", band), ("control", "base")]
            )
            for arm, name in arms:
                ctx = environment(c, name, trial)
                if _REMOTE_STATE is not None:
                    ev = RemoteNeuralRaphaelEvaluator(
                        _REMOTE_STATE["model_config"],
                        oracle,
                        _REMOTE_STATE["worker_id"],
                        _REMOTE_STATE["req_queue"],
                        _REMOTE_STATE["resp_queue"],
                    )
                else:
                    ev = NeuralRaphaelEvaluator(model, oracle)
                proof = certificate(ctx)
                d = rollout(ctx, oracle, ev, trial, timing, proof, cfg["budget"], explore=explore)
                data["episodes"].append(dict(arm=arm, band=name, j=j, **d))
    data["elapsed"] = time.perf_counter() - t0
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with gzip.open(tmp, "wt", encoding="utf8", compresslevel=2) as stream:
        json.dump(data, stream, allow_nan=False)
    tmp.rename(path)
    return (
        path.name,
        case.rid,
        round(data["prepare"], 2),
        round(data["elapsed"], 2),
        sum(len(e["decisions"]) for e in data["episodes"]),
        sum(e["hit"] for e in data["episodes"]),
    )


def run(args):
    out = ROOT / args.name
    out.mkdir(exist_ok=True, parents=True)
    model = ROOT / args.model / "best.pt"
    cfg = dict(
        path=str(model),
        sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        version=VERSION,
        schema=SCHEMA,
        actions=ACTIONS,
        materials=tables()[1],
        **{
            k: v
            for k, v in vars(args).items()
            if k not in ("workers", "count", "offset", "charges", "infer_device", "infer_batch", "infer_wait_ms")
        },
    )
    stamp = out / "config.json"
    if not 1 <= args.games <= 100:
        raise ValueError("games must be in [1,100] to keep streams separate")
    if "generation" in cfg:
        shards_per_gen = int(getattr(args, "shards", 48))
        mech_weights_raw = getattr(args, "mech_weights", None)
        mech_weights = json.loads(mech_weights_raw) if mech_weights_raw else None
        indices = (
            adaptive_generation_indices(
                cfg["generation"], count=shards_per_gen, mech_weights=mech_weights
            )
            if mech_weights
            else generation_indices(cfg["generation"], count=shards_per_gen)
        )
        if any(scenario(i, cfg["seed"]).axis != "train" for i in indices):
            raise ValueError("Self-play sampled a held-out context")
    else:
        indices = range(args.offset, args.offset + args.count)
    text = json.dumps(cfg, indent=2)
    if stamp.exists() and stamp.read_text() != text:
        raise ValueError("Mismatched teacher config")
    if not stamp.exists():
        tmp_stamp = out / f"config.{os.getpid()}.tmp"
        tmp_stamp.write_text(text)
        tmp_stamp.replace(stamp)
    jobs = []
    for i in indices:
        path = out / f"{i:05}.json.gz"
        if (
            args.charges is not None
            and scenario(i, cfg["seed"]).contexts()[0].recipe.stellar_steady_hand_charges
            not in args.charges
        ):
            continue
        if not path.exists():
            jobs.append((path, i, cfg))
    if not jobs:
        return
    infer_device = getattr(args, "infer_device", None)
    if infer_device:
        dev = (
            "cuda"
            if infer_device == "auto" and torch.cuda.is_available()
            else ("cpu" if infer_device == "auto" else infer_device)
        )
        srv_model = CraftResNetMLP.load_checkpoint(model)[0].eval()
        mp_ctx = mp.get_context("spawn")
        with InferenceBatchServer(
            srv_model,
            args.workers,
            device=dev,
            max_batch=int(getattr(args, "infer_batch", 128)),
            max_wait_ms=float(getattr(args, "infer_wait_ms", 1.5)),
            mp_ctx=mp_ctx,
        ) as srv:
            with (
                ProcessPoolExecutor(
                    args.workers,
                    mp_context=mp_ctx,
                    initializer=_init_remote_worker,
                    initargs=(srv.model_config, srv.slot_queue, srv.req_queue, srv.resp_queues),
                ) as pool,
                (out / "progress.log").open("a") as log,
            ):
                tasks = [pool.submit(worker, x) for x in jobs]
                for j, f in enumerate(as_completed(tasks)):
                    result = f.result()
                    line = f"{time.strftime('%H:%M:%S')} {j + 1}/{len(tasks)} {result}"
                    print(line, flush=True)
                    print(line, file=log, flush=True)
    else:
        with ProcessPoolExecutor(args.workers) as pool, (out / "progress.log").open("a") as log:
            tasks = [pool.submit(worker, x) for x in jobs]
            for j, f in enumerate(as_completed(tasks)):
                result = f.result()
                line = f"{time.strftime('%H:%M:%S')} {j + 1}/{len(tasks)} {result}"
                print(line, flush=True)
                print(line, file=log, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--model", default="exit44_soup")
    p.add_argument("--generation", type=int, default=argparse.SUPPRESS)
    p.add_argument("--shards", type=int, default=argparse.SUPPRESS)
    p.add_argument("--mech-weights", type=str, default=argparse.SUPPRESS)
    p.add_argument("--explore", action="store_true", default=argparse.SUPPRESS)
    p.add_argument("--temp-early", type=float, default=argparse.SUPPRESS)
    p.add_argument("--temp-mid", type=float, default=argparse.SUPPRESS)
    p.add_argument("--cutoff-early", type=int, default=argparse.SUPPRESS)
    p.add_argument("--cutoff-mid", type=int, default=argparse.SUPPRESS)
    p.add_argument("--gumbel-max-considered", type=int, default=argparse.SUPPRESS)
    p.add_argument("--cf-opening-prob", type=float, default=argparse.SUPPRESS)
    p.add_argument("--cf-defer-tp-prob", type=float, default=argparse.SUPPRESS)
    p.add_argument("--defer-tp-until", type=int, default=argparse.SUPPRESS)
    p.add_argument("--infer-device", default=None)
    p.add_argument("--infer-batch", type=int, default=128)
    p.add_argument("--infer-wait-ms", type=float, default=1.5)
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--games", type=int, default=8)
    p.add_argument("--charges", type=int, nargs="+")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--budget", type=int, default=192)
    p.add_argument("--solve-ms", type=int, default=0)
    p.add_argument("--seed", type=int, default=SEED)
    run(p.parse_args())
