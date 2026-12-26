"""Replayable paired Monte Carlo (`net` and canonical Track 1+2+3 `serve`)."""

import argparse
import gzip
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from functools import lru_cache
from io import BytesIO

import numpy as np
import torch

from craftzero.model.network import CraftResNetMLP
from craftzero.search.low_gear import NeuralRaphaelEvaluator
from craftzero.search.mpc import MidstateContinuationOracle, MPCConfig
from craftzero.serve import make_search_mcts, search_advice
from craftzero.sim.constants import Action
from craftzero.sim.rules import (
    action_success_rate,
    apply_action_outcome,
    is_action_legal,
    legal_action_mask,
    next_condition_dist,
)
from craftzero.sim.state import SimState
from craftzero.v4.decision import fixed_advice
from craftzero.v4.evaluation import (
    DEFAULT_BUDGET,
    expected_scenario,
    fingerprint,
    matches,
    scenario,
)
from craftzero.v4.handoff import HandoffConfig, StrictHandoffController, solve_opening_certificate
from craftzero.v4.materials import tables
from craftzero.v4.panels import ROOT, SEED, panel, stress
from craftzero.v4.verify import evidence, goal


def draw(s, c, a, u, v):
    success = 100 * u < action_success_rate(s, a)
    p = apply_action_outcome(s, c, a, success)
    dist = next_condition_dist(
        s.condition, p, c, a, prev_miracle_seconds=s.material_miracle_remaining_seconds
    )
    color = dist[-1][0]
    for candidate, weight in dist:
        v -= weight
        if v < 0:
            color = candidate
            break
    return replace(p, condition=int(color)), bool(success)


def network(path, sha256=None):
    return _network(path, sha256 or fingerprint(path))


@lru_cache(maxsize=10)
def _network(path, sha256):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"Checkpoint changed before loading {path}")
    return CraftResNetMLP.load_checkpoint(BytesIO(data))[0].eval()


def play(
    case, oracle, c, env, model, method, budget, n, start, proof, *, sha256=None, opening_route=None
):
    sha256 = sha256 or fingerprint(model)
    rng = np.random.default_rng(SEED)
    latency = []
    search_stats = dict(calls=0, sims=0, distinct_leaves=0, tt_hits=0, tree_reuse_hits=0)
    decision_counts: dict[str, int] = {}

    ev = NeuralRaphaelEvaluator(network(model, sha256), oracle)
    handoff = (
        StrictHandoffController(c, oracle, ev, HandoffConfig(), opening_route=opening_route)
        if method == "serve"
        else None
    )

    @lru_cache(maxsize=65536)
    def decide_net(s):
        t = time.perf_counter()
        mask = legal_action_mask(s, c)
        priors = ev.evaluate_batch([s], [c], mask[None, :])[0][0]
        a = Action(int(priors.argmax()))
        latency.append((time.perf_counter() - t) * 1000)
        return a

    episode_mcts = None

    def decide_serve(s):
        t = time.perf_counter()
        a, origin = fixed_advice(s, c, oracle)
        if a is not None:
            decision_counts[origin or "fixed"] = decision_counts.get(origin or "fixed", 0) + 1
            latency.append((time.perf_counter() - t) * 1000)
            return a
        assert handoff is not None
        h_act = handoff.advise(s)
        if h_act is not None:
            if episode_mcts is not None:
                episode_mcts.reset()
            decision_counts["mpc_handoff"] = decision_counts.get("mpc_handoff", 0) + 1
            latency.append((time.perf_counter() - t) * 1000)
            return h_act
        res = search_advice(
            s,
            c,
            oracle,
            ev,
            budget,
            rng,
            reuse_tree=True,
            use_transposition_table=True,
            mcts=episode_mcts,
        )
        search_stats["calls"] += 1
        search_stats["sims"] += int(getattr(res, "sims_executed", 0))
        search_stats["distinct_leaves"] += int(getattr(res, "distinct_leaves", 0))
        search_stats["tt_hits"] += int(getattr(res, "tt_hits", 0))
        search_stats["tree_reuse_hits"] += int(bool(getattr(res, "tree_reused", False)))
        decision_counts["search"] = decision_counts.get("search", 0) + 1
        latency.append((time.perf_counter() - t) * 1000)
        return Action(res.action)

    rows = []
    for seed in range(SEED + start, SEED + start + n):
        stream = np.random.default_rng(seed).random((c.max_steps + 12, 2))
        s = replace(SimState.initial(c), material_miracle_available=case.miracle != "off")
        if handoff is not None:
            handoff.reset()
        episode_mcts = (
            make_search_mcts(c, oracle, ev, budget, reuse_tree=True, use_transposition_table=True)
            if method == "serve"
            else None
        )
        trace = []
        active = 0
        for u, v in stream:
            if s.is_terminal(c) or s.step >= c.max_steps:
                break
            active += int(s.material_miracle_remaining_seconds > 0)
            if case.miracle == "fixed" and s.step >= 3 and s.material_miracle_available:
                a = Action.MATERIAL_MIRACLE
            else:
                obs = replace(s, material_miracle_available=False) if case.miracle == "fixed" else s
                a = decide_net(obs) if method == "net" else decide_serve(obs)
            if not is_action_legal(s, c, a, prune_noop=False):
                raise ValueError((s, a))
            s, success = draw(s, env, a, u, v)
            if episode_mcts is not None:
                episode_mcts.advance_root(int(a), s)
            trace.append([int(a), int(success), s.condition])
        completed = s.is_completed(c)
        hit = goal(s, c)
        rows.append(
            dict(
                seed=seed,
                sr=int(hit),
                bust=int(not completed),
                steps=s.step,
                active=active,
                quality=min(1, s.quality / max(1, c.recipe.quality)) if completed else 0.0,
                failure=""
                if hit
                else "short"
                if completed
                else "broken"
                if s.is_failed(c)
                else "cap",
                trace=trace,
            )
        )
    return dict(
        **scenario(case, c, env),
        proof=proof,
        method=method,
        budget=budget if method != "net" else 0,
        model=str(model),
        sha256=sha256,
        ms=np.percentile(latency, [50, 95]).tolist(),
        calls=len(latency),
        decisions=decision_counts if handoff else None,
        handoff_stats=handoff.stats() if handoff else None,
        search_stats=search_stats,
        rows=rows,
    )


def worker(job):
    case, outputs, n, budget, start = job
    torch.set_num_threads(1)
    c, env = case.contexts()
    with MidstateContinuationOracle(MPCConfig(threads=1, use_adversarial=False)) as oracle:
        oracle.prepare_scenario(c)
        proof = evidence(c, oracle)
        for path, model, method, sha256 in outputs:
            prepare_ms = 0.0
            opening_route = None
            if method == "serve":
                t = time.perf_counter()
                opening_route = solve_opening_certificate(c, oracle, HandoffConfig())
                prepare_ms = (time.perf_counter() - t) * 1000
            data = play(
                case,
                oracle,
                c,
                env,
                model,
                method,
                budget,
                n,
                start,
                proof,
                sha256=sha256,
                opening_route=opening_route,
            )
            data["extra_prepare_ms"] = prepare_ms
            temp = path.with_suffix(f".{os.getpid()}.tmp")
            with gzip.open(temp, "wt", encoding="utf8", compresslevel=2) as f:
                json.dump(data, f)
            temp.replace(path)
    return case.label


def cases(s):
    if s == "blind_val7x":
        base = panel("val_7x")
        return [
            *[replace(x, known=False, search="fallback") for x in base],
            *[replace(x, actual="drought", known=False, search="base") for x in base],
            *[replace(x, actual="drought", known=False, search="fallback") for x in base],
            *[replace(x, actual="drought", known=True, search="base") for x in base],
        ]
    if s == "stress":
        return stress("val")
    if s == "accept_stress":
        return stress("test")
    return panel(s)


def batches(case, outputs, pack):
    if not pack or case.contexts()[0].recipe.stellar_steady_hand_charges:
        yield outputs
        return
    models = list(dict.fromkeys(x[1] for x in outputs))
    for i in range(0, len(models), pack):
        yield [o for o in outputs if o[1] in models[i : i + pack]]


def run(args):
    models = {key: ROOT / key / "best.pt" for key in args.models}
    digests = {key: fingerprint(path) for key, path in models.items()}
    seeds = range(SEED + args.start, SEED + args.start + args.n)
    out = ROOT / args.name
    out.mkdir(exist_ok=True, parents=True)
    stamp = out / "config.json"
    config = json.dumps(
        {k: v for k, v in vars(args).items() if k not in ("workers", "pack")}
        | dict(materials=tables()[1]),
        indent=2,
    )
    if stamp.exists():
        if stamp.read_text() != config:
            raise ValueError("Run config mismatch, choose a new name")
    else:
        stamp.write_text(config)
    jobs = []
    for case in cases(args.side):
        if getattr(args, "ids", None) and case.rid not in args.ids:
            continue
        if args.axis and case.axis != args.axis:
            continue
        outputs = []
        expected = expected_scenario(case)
        for method in args.methods:
            for key, model in models.items():
                p = out / f"{case.label}_{key.replace('/', '-')}_{method}.json.gz"
                if p.is_file():
                    with gzip.open(p, "rt", encoding="utf8") as f:
                        record = json.load(f)
                    if matches(record, expected, method, args.budget, digests[key], seeds):
                        continue
                outputs.append((p, model, method, digests[key]))
        if outputs:
            for chunk in batches(case, outputs, args.pack):
                jobs.append((case, chunk, args.n, args.budget, args.start))
    if args.pack:
        jobs.sort(
            key=lambda task: (
                -int(task[0].contexts()[0].recipe.stellar_steady_hand_charges > 0),
                task[0].contexts()[0].recipe.force_normal,
            )
        )
    if not jobs:
        return
    with ProcessPoolExecutor(args.workers) as pool:
        fs = [pool.submit(worker, job) for job in jobs]
        errors = []
        for j, f in enumerate(as_completed(fs)):
            try:
                result = f.result()
            except Exception as ex:
                import traceback

                traceback.print_exc()
                errors.append(str(ex))
                continue
            line = f"{time.strftime('%H:%M:%S')} {j + 1}/{len(fs)} {result}"
            print(line, flush=True)
            with (out / "progress.log").open("a") as f:
                print(line, file=f)
        if errors:
            raise RuntimeError(errors)
    for key, model in models.items():
        if fingerprint(model) != digests[key]:
            raise ValueError(f"Checkpoint changed during evaluation: {model}")


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--side", default="val_7x")
    p.add_argument("--axis")
    p.add_argument("--ids", nargs="+", type=int, default=argparse.SUPPRESS)
    p.add_argument("--pack", type=int, default=0)
    p.add_argument("--models", nargs="+", default=["exit44_soup"])
    p.add_argument("--methods", nargs="+", choices=["net", "serve"], default=["net", "serve"])
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
