"""Persistent Rust benchmarking for separate speed studies. Does not resume formal jobs."""

import argparse
import importlib.metadata
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import policy_benchmark
import policy_study

from craftzero.pipeline.artifacts import digest, load, save, sha
from craftzero.pipeline.evaluation import cases_for

WORKER = Path(__file__).with_name("torch_bench_worker.py").resolve()


def schedule(indices, costs, jobs):
    """Longest predicted duration first. Use original indices for results and RNG."""
    bins = [[] for _ in range(min(jobs, len(indices)))]
    totals = [0.0] * len(bins)
    for index in sorted(indices, key=lambda i: (-costs.get(i, 1.0), i)):
        k = min(range(len(bins)), key=lambda i: (totals[i], len(bins[i]), i))
        bins[k].append(index)
        totals[k] += costs.get(index, 1.0)
    return bins


def timing(line, index):
    fields = dict(x.split("=", 1) for x in line.split()[1:])
    if int(fields["index"]) != index or fields["cache_hit"] not in ("true", "false"):
        raise ValueError("Worker reported wrong case")
    return dict(
        prep_ms=float(fields["prep_ms"]),
        opening_ms=float(fields["opening_ms"]),
        games_s=float(fields["games_s"]),
        cache_hit=fields["cache_hit"] == "true",
    )


def profile(attempt):
    counters = dict(calls=0, batches=0, rows=0, caller_us=0, gpu_pipe_us=0)
    cached_rows = 0
    errors = {}
    checked = 0
    for log in attempt.glob("worker-*/stderr.log"):
        with log.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if not line.startswith(("CZ_NN ", "CZ_CHECK ")):
                    continue
                fields = dict(x.split("=", 1) for x in line.split()[1:])
                if line.startswith("CZ_NN "):
                    cached_rows += int(fields.get("cached_rows", 0))
                    for key in counters:
                        counters[key] += int(fields[key])
                else:
                    checked += int(fields["rows"])
                    for key in ("logits", "success", "quality", "steps"):
                        errors[key] = max(errors.get(key, 0.0), float(fields[key]))
    batches = counters["batches"]
    return dict(
        **counters,
        checked_rows=checked,
        max_abs_error=errors,
        cached_rows=cached_rows,
        rows_per_batch=(counters["rows"] - cached_rows) / batches if batches else None,
    )


def parameters(a):
    if min(a.jobs, a.threads, a.solver_threads, a.cache_mb, a.seeds) < 1:
        raise ValueError("Expected positive concurrency, cache and seed counts")
    if (a.gpu and a.nn_cache_mb) or not 0 <= a.nn_cache_mb <= 4096:
        raise ValueError("--nn-cache-mb requires CPU and a limit of 0 to 4096 MiB")
    if a.gpu_graphs and not a.gpu:
        raise ValueError("--gpu-graphs requires --gpu")
    if a.gpu and a.jobs != 1:
        raise ValueError("Use one shared GPU worker and tune --threads for concurrent games")
    if a.check_requests < 0 or (a.check_requests and not a.gpu):
        raise ValueError("--check-requests requires GPU inference")
    if bool(a.selection) != bool(a.plan) or (a.plan and a.panel != "val"):
        raise ValueError("Study needs --panel val, --selection and --plan together")
    if a.plan and (a.budgets != [0, 512] or a.seeds != 300):
        raise ValueError("Study uses seeds and budgets from its plan")
    if min(a.budgets) < 0 or len(set(a.budgets)) != len(a.budgets):
        raise ValueError("Budgets must be distinct and nonnegative")
    if not 0 < a.gpu_rows <= 8192 or not 0 <= a.gpu_wait_us <= 100000:
        raise ValueError("Invalid batching limits")


def command(a, spec, raw):
    cmd = [
        a.bench.resolve(),
        "study" if a.plan else "val7x",
        "--model",
        a.model.resolve(),
        "--cases",
        spec,
        "--jsonl",
        raw,
        "--threads",
        a.threads,
        "--profile",
        "--solver-threads",
        a.solver_threads,
        "--cache-mb",
        a.cache_mb,
    ]
    if a.nn_cache_mb:
        cmd += ["--nn-cache-mb", a.nn_cache_mb]
    if a.gpu_graphs:
        cmd += ["--gpu-graphs"]
    if a.cache_dir:
        cmd += ["--cache-dir", a.cache_dir.resolve()]
    if a.plan:
        cmd += ["--plan", a.out.resolve() / "plan.json"]
    else:
        cmd += [
            "--seeds",
            a.seeds,
            "--sims",
            ",".join(map(str, a.budgets)),
            "--serial-lat-seeds",
            0,
        ]
    if a.gpu:
        cmd += [
            "--gpu-python",
            sys.executable,
            "--gpu-worker",
            WORKER,
            "--gpu-rows",
            a.gpu_rows,
            "--gpu-wait-us",
            a.gpu_wait_us,
            "--check-requests",
            a.check_requests,
        ]
    return list(map(str, cmd))


def extract(stream, target, case, a, plan):
    """The worker flushes a complete scenario before its CZ_CASE acknowledgement."""
    n = plan["seeds"] * len(plan["arms"]) if plan else a.seeds * len(a.budgets)
    with target.open("xb") as out:
        for _ in range(n):
            line = stream.readline()
            if not line.endswith(b"\n"):
                raise ValueError("Partial Rust output")
            out.write(line)
    if plan:
        policy_study.validate(target, case["label"], plan)
    else:
        policy_benchmark.validate(target, case["label"], a.seeds, a.budgets)


def worker(a, folder, cases, ids, plan, cfg, work):
    work.mkdir()
    spec, raw = work / "cases.json", work / "stream.partial"
    save(spec, [cases[i] for i in ids], frozen=True)
    cmd = command(a, spec, raw)
    save(work / "invocation.json", dict(command=cmd, indices=ids, config=digest(cfg)), frozen=True)
    env = dict(
        os.environ,
        RAYON_NUM_THREADS=str(a.solver_threads),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONUTF8="1",
    )
    if sha(a.model) != cfg["model"] or sha(a.bench) != cfg["bench"]:
        raise ValueError("Changed model or executable")
    t = time.monotonic()
    offset = count = 0
    with (work / "stderr.log").open("xb") as log, (work / "stdout.log").open("xb") as output:
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, env=env) as proc:
            try:
                for line in proc.stdout:
                    output.write(line)
                    if not line.startswith(b"CZ_CASE "):
                        continue
                    info = timing(line.decode("ascii"), count)
                    idx = ids[count]
                    base = folder / f"{idx:04}"
                    case = cases[idx]
                    with raw.open("rb") as stream:
                        stream.seek(offset)
                        part = work / f"{idx:04}.partial"
                        extract(stream, part, case, a, plan)
                        offset = stream.tell()
                    result = base.with_suffix(".jsonl")
                    if result.exists():
                        raise FileExistsError(f"Unmarked shard retained: {result}")
                    save(base.with_suffix(".case"), [case], frozen=True)
                    part.rename(result)
                    duration = time.monotonic() - t
                    save(
                        base.with_suffix(".json"),
                        dict(
                            index=idx,
                            case=digest(case),
                            result=sha(result),
                            seconds=duration,
                            config=digest(cfg),
                            command=cmd,
                            peak_rss=policy_benchmark.peak_rss(proc),
                            **info,
                        ),
                        frozen=True,
                    )
                    count += 1
                    print(
                        f"{work.name} {count}/{len(ids)} {case['label']} {duration:.2f}s",
                        flush=True,
                    )
                    t = time.monotonic()
            except BaseException:
                if proc.poll() is None:
                    proc.kill()
                raise
        if proc.returncode:
            raise RuntimeError(f"Rust failed ({proc.returncode}). See {work / 'stderr.log'}")
    if count != len(ids) or raw.stat().st_size != offset:
        raise ValueError("Partial batch or trailing output")
    # Only discard this process's redundant streaming copy, after all shards are validated.
    raw.unlink()


def run(a):
    parameters(a)
    if a.plan:
        selected, cases = policy_study.select(a)
        plan = load(a.plan)
    else:
        cases = cases_for(a.panel, a.scenarios, max_steps=a.max_steps)
        selected = list(range(len(cases)))
        plan = None
    if not cases or len({x["label"] for x in cases}) != len(cases):
        raise ValueError("Expected uniquely labelled cases")
    if a.limit is not None:
        if not 1 <= a.limit <= len(cases):
            raise ValueError("Invalid case limit")
        selected, cases = selected[: a.limit], cases[: a.limit]
    runtime = dict(
        jobs=a.jobs,
        solver_threads=a.solver_threads,
        cache_mb=a.cache_mb,
        nn_cache_mb=a.nn_cache_mb,
        cache=bool(a.cache_dir),
        backend="torch-gpu-fp32" if a.gpu else "rust-cpu",
    )
    if a.gpu:
        runtime.update(
            gpu_rows=a.gpu_rows,
            gpu_graphs=a.gpu_graphs,
            gpu_wait_us=a.gpu_wait_us,
            check_requests=a.check_requests,
            worker=sha(WORKER),
            torch=importlib.metadata.version("torch"),
        )
    cfg = dict(
        bench=sha(a.bench),
        model=sha(a.model),
        runner=sha(__file__),
        threads=a.threads,
        max_steps=a.max_steps,
        indices=selected,
        panels={a.panel: dict(count=len(cases), sha=digest(cases))},
        runtime=runtime,
        measurement=digest(runtime),
        plan=digest(plan) if plan else None,
        seeds=plan["seeds"] if plan else a.seeds,
        budgets=[x["budget"] for x in plan["arms"]] if plan else a.budgets,
    )
    if a.out.exists() and any(a.out.iterdir()) and not (a.out / "fast.json").is_file():
        raise ValueError("Choose a new speed trial directory")
    save(a.out / "fast.json", cfg, frozen=True)
    save(a.out / "frozen.json", cfg, frozen=True)
    if plan:
        save(a.out / "plan.json", plan, frozen=True)
    if a.cache_dir:
        a.cache_dir.mkdir(parents=True, exist_ok=True)
    folder = a.out / a.panel
    folder.mkdir(exist_ok=True)
    costs = {}
    todo = []
    for i, case in enumerate(cases):
        base = folder / f"{i:04}"
        marker = base.with_suffix(".json")
        result = base.with_suffix(".jsonl")
        if marker.exists():
            m = load(marker)
            if (
                m["config"] != digest(cfg)
                or m["index"] != i
                or m["case"] != digest(case)
                or digest(load(base.with_suffix(".case"))) != digest([case])
                or m["result"] != sha(result)
            ):
                raise ValueError(f"Modified shard {base}")
            continue
        if result.exists():
            raise ValueError(f"Unmarked shard retained at {base}")
        if a.history:
            old = a.history / a.panel / f"{i:04}.json"
            if a.plan and not old.exists():
                old = a.history / f"{i:04}.json"
                if old.exists() and load(old)["case"] == sha(old.with_suffix(".case")):
                    if digest(load(old.with_suffix(".case"))) == digest([case]):
                        costs[i] = float(load(old)["seconds"])
            if old.exists():
                h = load(old)
                if h["case"] == digest(case):
                    costs[i] = float(h["seconds"])
        todo.append(i)
    if not todo:
        print("All shards already verified")
        return
    attempt = a.out / f"attempt-{time.time_ns()}"
    attempt.mkdir()
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        pending = [
            pool.submit(worker, a, folder, cases, ids, plan, cfg, attempt / f"worker-{i}")
            for i, ids in enumerate(schedule(todo, costs, a.jobs))
        ]
        for future in pending:
            future.result()
    stats = [load(folder / f"{i:04}.json") for i in todo]
    summary = dict(
        completed=datetime.now(UTC).isoformat(),
        wall_s=time.monotonic() - start,
        cases=len(todo),
        neural=profile(attempt),
        cache_hits=sum(x["cache_hit"] for x in stats),
        **{k: sum(x[k] for x in stats) for k in ("prep_ms", "opening_ms", "games_s")},
    )
    save(attempt / "summary.json", summary, frozen=True)
    print(summary, flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("bench", "model", "out", "scenarios"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument(
        "--panel",
        choices=("val", "val_eye", "val_7x", "test", "test_hard", "test_eye"),
        default="val",
    )
    for key in ("selection", "plan", "history", "cache-dir"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--max-steps", choices=(80, 128), type=int, default=128)
    p.add_argument("--limit", type=int)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--solver-threads", type=int, default=2)
    p.add_argument("--cache-mb", type=int, default=512)
    p.add_argument("--seeds", type=int, default=300)
    p.add_argument("--budgets", type=int, nargs="+", default=[0, 512])
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--gpu-graphs", action="store_true")
    p.add_argument("--nn-cache-mb", type=int, default=0)
    p.add_argument("--gpu-rows", type=int, default=256)
    p.add_argument("--gpu-wait-us", type=int, default=0)
    p.add_argument("--check-requests", type=int, default=0)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
