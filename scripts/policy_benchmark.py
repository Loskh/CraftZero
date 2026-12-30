"""Run one frozen model without emitting scores. Compare independent runs later."""

import argparse
import ctypes
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from craftzero.pipeline.artifacts import canonical, digest, load, save, sha
from craftzero.pipeline.evaluation import cases_for


def peak_rss(process):
    if sys.platform != "win32":
        return 0
    buf = (ctypes.c_size_t * 10)()
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.c_void_p(int(process._handle)), ctypes.byref(buf), ctypes.sizeof(buf)
    )
    return int(buf[1]) if ok else 0


def validate(path, label, seeds, budgets):
    rows = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            x = json.loads(line)
            group, index = divmod(rows, seeds)
            if (
                group >= len(budgets)
                or x["label"] != label
                or x["budget"] != budgets[group]
                or x["result"]["seed"] != index
            ):
                raise ValueError(f"Mismatched evaluation row {rows} in {path}")
            rows += 1
    if rows != seeds * len(budgets):
        raise ValueError(f"Incomplete evaluation file {path}")


def measure(args, record, name, idx, case):
    folder = args.out / name
    folder.mkdir(exist_ok=True)
    shard = folder / f"{idx:04d}"
    spec = shard.with_suffix(".case")
    output = shard.with_suffix(".jsonl")
    marker = shard.with_suffix(".json")
    if marker.is_file():
        if load(marker)["result"] != sha(output):
            raise ValueError(f"Corrupt shard {output}")
        return
    if sha(args.bench) != record["bench"] or sha(args.model) != record["model"]:
        raise ValueError("Executable or weights changed during the run")
    save(spec, [case], frozen=True)
    trial = shard.with_suffix(f".{time.time_ns()}")
    partial = Path(f"{trial}.partial")
    cmd = list(
        map(
            str,
            [
                args.bench,
                "val7x",
                "--model",
                args.model,
                "--cases",
                spec,
                "--seeds",
                args.seeds,
                "--sims",
                ",".join(map(str, args.budgets)),
                "--threads",
                args.threads,
                "--serial-lat-seeds",
                0,
                "--jsonl",
                partial,
            ],
        )
    )
    started = datetime.now(UTC).isoformat()
    t = time.monotonic()
    peak = 0
    with Path(f"{trial}.log").open("xb") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            peak = max(peak, peak_rss(proc))
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, cmd)
    validate(partial, case["label"], args.seeds, args.budgets)
    result = sha(partial)
    if output.exists() and sha(output) != result:
        output.rename(Path(f"{trial}.unmarked"))
    partial.replace(output)
    elapsed = time.monotonic() - t
    summary = dict(
        started=started,
        seconds=elapsed,
        peak_rss=peak,
        case=digest(case),
        result=result,
        index=idx,
        command=cmd,
    )
    save(marker, summary, frozen=True)
    print(
        f"{name} {idx + 1}/{record['panels'][name]['count']} {elapsed:.2f}s {peak // 2**20}MiB",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scenarios", type=Path, required=True)
    p.add_argument(
        "--panels",
        nargs="+",
        required=True,
        choices=["val", "val_eye", "val_7x", "test", "test_eye", "test_hard"],
    )
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seeds", type=int, default=300)
    p.add_argument("--budgets", nargs="+", type=int, default=[0, 512])
    args = p.parse_args()
    if min(args.seeds, args.threads) < 1 or len(set(args.budgets)) != len(args.budgets):
        p.error("Expected positive seeds and threads and distinct budgets")
    panels = {name: cases_for(name, args.scenarios) for name in args.panels}
    record = dict(
        model=sha(args.model),
        bench=sha(args.bench),
        runner=sha(__file__),
        seeds=args.seeds,
        threads=args.threads,
        budgets=args.budgets,
        panels={k: dict(count=len(v), sha=digest(v)) for k, v in panels.items()},
    )
    save(args.out / "frozen.json", record, frozen=True)
    print(canonical(record), flush=True)
    for name, cases in panels.items():
        for i, case in enumerate(cases):
            measure(args, record, name, i, case)
    print("Complete", datetime.now(UTC).isoformat(), flush=True)


if __name__ == "__main__":
    main()
