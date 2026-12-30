"""Run or verify a frozen four-panel CPU comparison, one model per directory."""

import argparse
import time
from datetime import UTC, datetime
from pathlib import Path

import fast_benchmark as fast
import policy_benchmark as base

from craftzero.pipeline.artifacts import digest, load, save, sha
from craftzero.pipeline.evaluation import cases_for

PANELS = ("val_7x", "test_hard", "test_eye", "test")
BATCH = 16


def settings(bench, model, panels):
    runtime = dict(
        backend="rust-cpu",
        solver_threads=2,
        nn_cache_mb=256,
        cache_mb=512,
        disk_cache=False,
        batch=BATCH,
        worker=sha(fast.__file__),
        validator=sha(base.__file__),
    )
    return dict(
        bench=sha(bench),
        model=sha(model),
        runner=sha(__file__),
        runtime=runtime,
        measurement=digest(runtime),
        threads=8,
        max_steps=128,
        seeds=300,
        budgets=[0, 512],
        panels={k: dict(count=len(v), sha=digest(v)) for k, v in panels.items()},
    )


def pending(folder, cases, cfg):
    todo = []
    for i, c in enumerate(cases):
        key = folder / f"{i:04}"
        spec = key.with_suffix(".case")
        marker = key.with_suffix(".json")
        result = key.with_suffix(".jsonl")
        if spec.exists() and digest(load(spec)) != digest([c]):
            raise ValueError(f"Modified case {key}")
        if not marker.exists():
            if result.exists():
                raise ValueError(f"Unmarked result at {key}, keep and inspect before recovery")
            todo.append(i)
            continue
        m = load(marker)
        if (
            m["index"] != i
            or m["case"] != digest(c)
            or not spec.exists()
            or m["config"] != digest(cfg)
            or m["result"] != sha(result)
            or m["cache_hit"]
        ):
            raise ValueError(f"Wrong shard or configuration at {key}")
        base.validate(result, c["label"], cfg["seeds"], cfg["budgets"])
    return todo


def run(a):
    panels = {k: cases_for(k, a.scenarios, max_steps=128) for k in PANELS}
    cfg = settings(a.bench, a.model, panels)
    if a.expect and load(a.expect) != cfg:
        raise ValueError("Different model, input, engine or runner from frozen protocol")
    if a.verify:
        if load(a.out / "frozen.json") != cfg:
            raise ValueError("Different frozen run")
    else:
        if a.out.exists() and any(a.out.iterdir()) and not (a.out / "frozen.json").is_file():
            raise ValueError("Refusing a nonempty directory without frozen.json")
        save(a.out / "frozen.json", cfg, frozen=True)
    opts = argparse.Namespace(
        bench=a.bench,
        model=a.model,
        threads=cfg["threads"],
        seeds=cfg["seeds"],
        budgets=cfg["budgets"],
        solver_threads=cfg["runtime"]["solver_threads"],
        cache_mb=cfg["runtime"]["cache_mb"],
        nn_cache_mb=cfg["runtime"]["nn_cache_mb"],
        cache_dir=None,
        plan=None,
        gpu=False,
        gpu_graphs=False,
    )
    for panel in PANELS:
        if panel not in a.only:
            continue
        cases = panels[panel]
        folder = a.out.resolve() / panel
        todo = pending(folder, cases, cfg)
        print(panel, "verified", len(cases) - len(todo), "of", len(cases), flush=True)
        if a.verify and todo:
            raise ValueError(f"Incomplete {panel} at {todo[0]}")
        if not todo:
            continue
        folder.mkdir(parents=True, exist_ok=True)
        for start in range(0, len(todo), BATCH):
            ids = todo[start : start + BATCH]
            attempt = folder / f"attempt-{time.time_ns()}"
            attempt.mkdir()
            print(panel, ids, datetime.now(UTC).isoformat(), flush=True)
            fast.worker(opts, folder, cases, ids, None, cfg, attempt / "worker-0")
            save(attempt / "profile.json", fast.profile(attempt), frozen=True)
        if pending(folder, cases, cfg):
            raise ValueError(f"Partial panel {panel}")
    print("Verified", a.only, datetime.now(UTC).isoformat(), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("bench", "model", "out", "scenarios"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--expect", type=Path, help="Exact expected frozen.json for this model")
    p.add_argument("--only", choices=PANELS, nargs="+", default=PANELS)
    p.add_argument("--verify", action="store_true", help="Read-only, fail on any missing shard")
    run(p.parse_args())


if __name__ == "__main__":
    main()
