"""Run a paired Rust ablation on verified validation cases, resuming per case."""

import argparse
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from policy_benchmark import peak_rss

from craftzero.pipeline.artifacts import digest, load, save, sha
from craftzero.pipeline.evaluation import cases_for


def validate(path, label, plan):
    count = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            n, offset = divmod(count, plan["seeds"])
            if n >= len(plan["arms"]):
                raise ValueError("Excess output")
            arm = plan["arms"][n]
            r = row["result"]
            expected = (label, arm["name"], arm["budget"], plan["start"] + offset)
            if (row["label"], row["arm"], row["budget"], r["seed"]) != expected:
                raise ValueError(f"Unexpected row {count}")
            if r["sims_executed"] > r["searches"] * row["budget"]:
                raise ValueError("Exceeded simulation budget")
            if plan.get("trace"):
                trace = r.get("trace", [])
                roots = [d["root"] for d in trace if "root" in d]
                if (
                    len(trace) != len(r["latencies_ms"])
                    or not all(0 <= d["sims"] <= arm["budget"] for d in roots)
                    or sum(d["sims"] for d in roots) != r["sims_executed"]
                ):
                    raise ValueError("Missing decision or invalid simulation count")
            count += 1
    if count != len(plan["arms"]) * plan["seeds"]:
        raise ValueError("Incomplete output")
    return count


def check_cache(a):
    if a.cache_mb is not None:
        if a.cache_dir is None:
            raise ValueError("--cache-mb requires --cache-dir")
        if a.cache_mb < 0:
            raise ValueError("--cache-mb must be nonnegative")


def cache_config(a):
    """Frozen settings for the disk cache. Empty when off, so no keys are added."""
    if a.cache_dir is None:
        return {}
    config = dict(cache_dir=str(a.cache_dir.resolve()))
    if a.cache_mb is not None:
        config["cache_mb"] = a.cache_mb
    return config


def command(a, spec, tmp):
    cmd = [
        a.bench.resolve(),
        "study",
        "--model",
        a.model,
        "--cases",
        spec,
        "--threads",
        a.threads,
        "--plan",
        a.plan,
        "--jsonl",
        tmp,
    ]
    if a.cache_dir is not None:
        cmd += ["--cache-dir", a.cache_dir.resolve()]
        if a.cache_mb is not None:
            cmd += ["--cache-mb", a.cache_mb]
    return list(map(str, cmd))


def measure(a, frozen, plan, idx, case):
    shard = a.out / f"{idx:04}"
    spec = shard.with_suffix(".case")
    marker = shard.with_suffix(".json")
    result = shard.with_suffix(".jsonl")
    save(spec, [case], frozen=True)
    if marker.exists():
        rec = load(marker)
        if rec["result"] != sha(result) or rec["case"] != sha(spec):
            raise ValueError("Existing shard differs")
        return
    if not all(sha(getattr(a, k)) == frozen[k] for k in ("bench", "model", "plan")):
        raise ValueError("Inputs changed")
    tmp = shard.with_suffix(f".{time.time_ns()}.partial")
    cmd = command(a, spec, tmp)
    if a.cache_dir is not None:
        a.cache_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC)
    clock = time.monotonic()
    with tmp.with_suffix(".log").open("xb") as log:
        with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT) as process:
            rss = 0
            while process.poll() is None:
                rss = max(rss, peak_rss(process))
                try:
                    process.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
            status = process.returncode
    elapsed = time.monotonic() - clock
    if status:
        raise RuntimeError(f"Study failed at {spec} ({status})")
    count = validate(tmp, case["label"], plan)
    if result.exists():
        raise ValueError(f"Orphan output retained at {result}, verified retry at {tmp}")
    tmp.rename(result)
    save(
        marker,
        dict(
            index=idx,
            started=started.isoformat(),
            case=sha(spec),
            command=cmd,
            peak_rss=rss,
            seconds=elapsed,
            result=sha(result),
            games=count,
        ),
        frozen=True,
    )
    print(f"{idx + 1}/{len(frozen['indices'])} {elapsed:.2f}s {rss / 2**20:.0f}MiB", flush=True)


def select(a):
    index = load(a.selection)
    cases = cases_for("val", a.scenarios)
    ids = index["indices"]
    if (
        index["val"] != digest(cases)
        or not ids
        or len(ids) != len(set(ids))
        or any(type(i) is not int or not 0 <= i < len(cases) for i in ids)
    ):
        raise ValueError("Expected distinct indices from the pinned validation panel")
    active = cases_for("val", a.scenarios, max_steps=a.max_steps)
    return ids, [active[i] for i in ids]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("scenarios", "model", "bench", "selection", "plan", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--max-steps", type=int, choices=(80, 128), required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--cache-dir", type=Path, help="Solver disk cache directory (default: off)")
    parser.add_argument("--cache-mb", type=int, help="Disk cache cap in MiB (0: unlimited)")
    a = parser.parse_args()
    check_cache(a)
    ids, cases = select(a)
    a.out.mkdir(parents=True, exist_ok=True)
    plan = load(a.plan)
    frozen = dict(
        runner=sha(__file__),
        bench=sha(a.bench),
        selection=sha(a.selection),
        model=sha(a.model),
        plan=sha(a.plan),
        indices=ids,
        cases=digest(cases),
        max_steps=a.max_steps,
        threads=a.threads,
        **cache_config(a),
    )
    save(a.out / "frozen.json", frozen, frozen=True)
    save(a.out / "plan.json", plan, frozen=True)
    save(a.out / "cases.json", cases, frozen=True)
    for i, c in enumerate(cases):
        measure(a, frozen, plan, i, c)


if __name__ == "__main__":
    main()
