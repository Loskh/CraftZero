"""Offline paired rollouts using Rust with independent replay in the Python simulator."""

import gzip
import json
import subprocess
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from craftzero.pipeline.artifacts import digest, save, sha, training_model, version
from craftzero.pipeline.evaluation import benchmark_case
from craftzero.sim.conditions import VERSION
from craftzero.sim.rules import legal_action_mask
from craftzero.sim.state import SimState
from craftzero.v4.dataset import validate
from craftzero.v4.export_weights import export_checkpoint
from craftzero.v4.freeze import scenario_partition
from craftzero.v4.sampling import context, verify_case
from craftzero.v4.teacher import _sample_cf_opening, generation_cases


def plan(x, c, cfg, seed):
    env = np.random.default_rng(seed)
    search, cf = env.spawn(2)
    selected = cf.random() < cfg["cf_opening_prob"]
    defer = cf.random() < cfg["cf_defer_tp_prob"]
    initial = replace(SimState.initial(c), material_miracle_available=x["miracle"] == "start")
    mask = legal_action_mask(initial, c)
    opening = int(_sample_cf_opening(mask, cf)) if selected and mask.sum() > 1 else None
    return dict(
        seed=seed,
        search_seed=int(search.bit_generator.random_raw()),
        opening=opening,
        defer_until=cfg["defer_tp_until"] if defer else 0,
        uniforms=env.random((4 * c.max_steps + 32, 2)).tolist(),
    )


def validate_pair(row, c, game):
    for mode in ["greedy", "search"]:
        e = row[mode]
        e["ctx"] = asdict(c)
        assert e["seed"] == game["seed"]
        assert all(np.isfinite(v) for d in e["decisions"] for v in d["metrics"].values())
        assert all((d["source"] == "greedy") == (mode == "greedy") for d in e["decisions"])
        assert e["timing"] == row["search"]["timing"]
        for _ in validate(c, e):
            pass
    g, e = row["greedy"], row["search"]
    diff = {}
    for i, (u, v) in enumerate(zip(g["decisions"], e["decisions"], strict=False)):
        assert u["state"] == v["state"]
        if u["action"] != v["action"]:
            diff = dict(
                at=i,
                net_action=u["action"],
                action=v["action"],
                source=v["source"],
                cp=u["state"]["cp"],
                durability=u["state"]["durability"],
                quality=u["state"]["quality"],
                predicted=u["predicted"],
                search_value=v["value"],
            )
            break
    return dict(
        seed=game["seed"],
        net=g["hit"],
        hit=e["hit"],
        bust=not e["completed"],
        net_bust=not g["completed"],
        premature=g["completed"] and not g["hit"],
        net_steps=g["final"]["step"],
        steps=e["final"]["step"],
        quality=g["final"]["quality"],
        target=c.target_quality,
        first=diff,
        p0=g["decisions"][0]["predicted"],
        search_turns=sum(d["source"] == "search" for d in e["decisions"]),
    )


def select_cases(cases, dev, indices):
    """Indices always refer to the original Train split, never the auxiliary Dev tail."""
    if indices is None:
        return cases
    if isinstance(indices, str):
        indices = [int(x) for x in indices.split(",")]
    if not indices or any(type(i) is not int or not 0 <= i < len(cases) - dev for i in indices):
        raise ValueError("Provide valid zero-based Train indices")
    if len(indices) != len(set(indices)):
        raise ValueError("Repeated Train index")
    return [cases[i] for i in indices] + cases[-dev:]


def collect(
    folder,
    dest,
    model,
    seed,
    *,
    bench,
    dev=1,
    workers=8,
    games=8,
    budget=512,
    temperature=0.5,
    opening=0.15,
    defer_tp=0.1,
    indices=None,
    solve_nodes=60000,
):
    """Compile only search trajectories after validating both paths."""
    from craftzero.v4.dataset import compile_data

    if not __debug__:
        raise RuntimeError("Strict replay requires Python assertions")
    if min(games, dev, workers, solve_nodes) < 1 or seed < 0 or budget < 128:
        raise ValueError("Need positive counts, nonnegative seed and >=128 simulations")
    if (
        not 0 <= opening <= 1
        or not 0 <= defer_tp <= 1
        or not np.isfinite(temperature)
        or temperature < 0
    ):
        raise ValueError("Invalid intervention probability or temperature")
    cases = select_cases(generation_cases(folder, dev), dev, indices)
    exe = Path(bench)
    model = Path(model)
    out = dest / "raw"
    opts = dict(
        games=games,
        seed=seed,
        budget=budget,
        temp_early=temperature,
        cutoff_early=4,
        cf_opening_prob=opening,
        cf_defer_tp_prob=defer_tp,
        defer_tp_until=10,
    )
    partition = scenario_partition(folder)
    if training_model(model, partition=partition).config.input_dim != 131:
        raise ValueError("Incompatible model")
    dest.mkdir(parents=True)
    sft = out.parent / "parent.safetensors"
    export_checkpoint(Path(model), sft, rules_version=VERSION)
    cfg = dict(
        mode="exit",
        infer_device="cpu",
        version=version(),
        scenarios=sha(folder / "manifest.json"),
        partition=partition,
        solver_sha=sha(exe),
        model=str(model),
        model_sha=sha(model),
        export=sha(sft),
        dev=dev,
        solve_nodes=solve_nodes,
        backend="rust-paired-v1",
        wrapper=sha(__file__),
        threads=workers,
        **opts,
    )
    save(out / "config.json", cfg, frozen=True)
    save(out / "cases.json", cases, frozen=True)
    files = {}
    diagnostics = []
    agg = Counter()
    greedy = out.parent / "greedy"
    greedy.mkdir(exist_ok=True)
    for i, x in enumerate(cases):
        verify_case(x)
        assert x["axis"] == ("train" if i < len(cases) - dev else "unseen")
        c = context(x)
        start = time.monotonic()
        streams = [plan(x, c, cfg, seed + i * games + j) for j in range(games)]
        request = dict(
            case=benchmark_case(x, c),
            games=streams,
            sims=cfg["budget"],
            solve_nodes=solve_nodes,
            temperature=cfg["temp_early"],
            explore_steps=cfg["cutoff_early"],
        )
        cmd = [str(exe), "collect", "--threads", str(workers), "--model", str(sft)]
        stdout = subprocess.run(
            cmd,
            input=json.dumps(request, allow_nan=False).encode(),
            stdout=subprocess.PIPE,
            check=True,
        ).stdout
        rows = list(map(json.loads, stdout.splitlines()))
        diag = [validate_pair(r, c, g) for r, g in zip(rows, streams, strict=True)]
        fname = f"{i:06}.json.gz"
        for mode, path in [("search", out / fname), ("greedy", greedy / fname)]:
            body = dict(case=x, episodes=[r[mode] for r in rows], config=digest(cfg))
            with path.open("xb") as z:
                z.write(
                    gzip.compress(
                        json.dumps(body, allow_nan=False).encode(), compresslevel=2, mtime=0
                    )
                )
            save(path.with_suffix(".sha256"), sha(path), frozen=True)
        files[fname] = sha(out / fname)
        if x["axis"] == "train":
            for item in diag:
                agg.update(
                    games=1,
                    net=item["net"],
                    hit=item["hit"],
                    rescued=not item["net"] and item["hit"],
                    regression=item["net"] and not item["hit"],
                    net_bust=item["net_bust"],
                    bust=item["bust"],
                    premature=item["premature"],
                    search_turns=item["search_turns"],
                )
            diagnostics.append(
                dict(
                    label=x["label"],
                    rid=x["rid"],
                    group=x["group"],
                    entries=diag,
                    greedy_sha=sha(greedy / fname),
                )
            )
        print(
            i + 1, len(cases), x["label"], round(time.monotonic() - start, 1), dict(agg), flush=True
        )
    save(
        out / "manifest.json",
        dict(version=version(), config=digest(cfg), cases=digest(cases), files=files),
        frozen=True,
    )
    save(out.parent / "diagnostics.json", diagnostics)
    meta = compile_data(out, dest / "data")
    return dict(training_pairs=dict(agg), replayed=meta["summary"])
