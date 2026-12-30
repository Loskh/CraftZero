"""Portable, independently resumable parts of one weight-free generation run."""

import gzip
import hashlib
import json
import multiprocessing
import platform
import re
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from craftzero.pipeline.artifacts import canonical, digest, load, save, sha, version
from craftzero.raphael.midstate_solver import load_solver_lib
from craftzero.v4.freeze import scenario_partition
from craftzero.v4.teacher import generation_cases, worker


def _plan(folder, num_parts=64, games=4, budget=96, dev=65, seed=2026, solve_nodes=60000):
    if min(num_parts, games, budget, dev, solve_nodes) < 1 or seed < 0:
        raise ValueError("Invalid collection parameters")
    cases = generation_cases(folder, dev)
    if num_parts > len(cases):
        raise ValueError("More parts than scenarios")
    cfg = dict(
        mode="heuristic",
        model=None,
        model_sha=None,
        infer_device=None,
        explore=False,
        version=version(),
        scenarios=sha(folder / "manifest.json"),
        partition=scenario_partition(folder),
        games=games,
        budget=budget,
        dev=dev,
        seed=seed,
        solve_nodes=solve_nodes,
    )
    # Spread expensive recipes across hosts. Never renumber cases or split games.
    order = sorted(
        range(len(cases)),
        key=lambda i: (
            not cases[i]["expert"],
            cases[i]["band"],
            cases[i]["group"],
            i,
        ),
    )
    batches = {i + 1: order[i::num_parts] for i in range(num_parts)}
    plan = dict(format=1, config=cfg, cases=digest(cases), batches=batches)
    return cases, cfg, batches, digest(plan)


def _numbers(spec, count):
    selected = []
    for item in str(spec).split(","):
        if not re.fullmatch(r"[0-9]+(-[0-9]+)?", item):
            raise ValueError(f"Invalid task number {item!r}")
        bounds = item.split("-")
        start, end = int(bounds[0]), int(bounds[-1])
        if not 1 <= start <= end <= count:
            raise ValueError(f"Tasks must be between 1 and {count}")
        selected.extend(range(start, end + 1))
    if len(set(selected)) != len(selected):
        raise ValueError("Duplicate task numbers")
    return selected


def _filename(i):
    return f"{i:06}.json.gz"


def _check_body(data, case, cfg, i):
    raw = json.loads(gzip.decompress(data))
    start = cfg["seed"] + i * cfg["games"]
    if (
        raw["config"] != digest(cfg)
        or raw["case"] != case
        or [e["seed"] for e in raw["episodes"]] != list(range(start, start + cfg["games"]))
    ):
        raise ValueError(f"Wrong configuration, scenario or seeds at index {i}")


def _pack(dest, work, part, plan_id, files, solver):
    meta = dict(
        plan=plan_id,
        part=part,
        files=files,
        solver_sha=solver,
        platform=platform.system(),
        python=platform.python_version(),
    )
    tmp = dest.with_suffix(".tmp")
    with ZipFile(tmp, "w") as archive:
        archive.writestr("part.json", canonical(meta))
        for name, expected in sorted(files.items()):
            data = (work / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Changed shard {name}")
            archive.writestr(name, data)
    tmp.replace(dest)
    print(f"Ready {dest.name} ({len(files)} scenarios)", flush=True)


def _read_part(path, plan, *, dest=None, expected=None):
    cases, cfg, batches, plan_id = plan
    try:
        with ZipFile(path) as archive:
            meta = json.loads(archive.read("part.json"))
            part = meta["part"]
            if meta["plan"] != plan_id or type(part) is not int or part not in batches:
                raise ValueError(f"Foreign plan or invalid part in {path}")
            if expected is not None and part != expected:
                raise ValueError(f"Unexpected part in {path}")
            names = {_filename(i) for i in batches[part]}
            if set(meta["files"]) != names or sorted(archive.namelist()) != sorted(
                names | {"part.json"}
            ):
                raise ValueError(f"Wrong or duplicate files in {path}")
            if not re.fullmatch("[0-9a-f]{64}", meta["solver_sha"]):
                raise ValueError(f"Invalid solver hash in {path}")
            origin = dict(cfg, solver_sha=meta["solver_sha"])
            for i in batches[part]:
                name = _filename(i)
                data = archive.read(name)
                if hashlib.sha256(data).hexdigest() != meta["files"][name]:
                    raise ValueError(f"Damaged shard {name} in {path}")
                _check_body(data, cases[i], origin, i)
                if dest is not None:
                    # Only use names computed from our plan, never paths in the archive.
                    (dest / name).write_bytes(data)
                    save((dest / name).with_suffix(".sha256"), meta["files"][name])
            return meta
    except (BadZipFile, KeyError, OSError, EOFError, TypeError) as exc:
        raise ValueError(f"Invalid task archive {path}: {exc}") from exc


def _available_mib():
    if platform.system() == "Windows":
        import ctypes

        # MEMORYSTATUSEX contains two DWORDs followed by seven DWORDLONGs.
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_uint32),
                ("load", ctypes.c_uint32),
                ("total", ctypes.c_uint64),
                ("available", ctypes.c_uint64),
                ("other", ctypes.c_uint64 * 5),
            ]

        status = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ctypes.WinError()
        return status.available // 2**20
    if platform.system() == "Linux":
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    raise ValueError("Cannot read available RAM on this system. Omit --reserve-mib.")


def _dispatch(jobs, workers, reserve_mib, record):
    # Keep at most one scenario per process in flight, so a low-memory pause
    # also stops dispatching work from the executor's internal queue.
    jobs = deque(jobs)
    active = {}
    pool = None
    paused = False
    try:
        while jobs or active:
            while jobs and len(active) < workers:
                if reserve_mib and _available_mib() < reserve_mib:
                    if not paused:
                        print(f"Waiting for {reserve_mib} MiB available RAM", flush=True)
                    paused = True
                    break
                paused = False
                part, job = jobs.popleft()
                if workers == 1:
                    record(part, worker(job))
                else:
                    if pool is None:
                        pool = ProcessPoolExecutor(
                            workers, mp_context=multiprocessing.get_context("spawn")
                        )
                    active[pool.submit(worker, job)] = part
            if active:
                done, _ = wait(active, timeout=5 if paused else None, return_when=FIRST_COMPLETED)
                for task in done:
                    record(active.pop(task), task.result())
            elif jobs:
                time.sleep(5)
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)


def collect(folder, out, *, parts, workers=1, reserve_mib=0, **options):
    """Use the same teacher as generate, with one archive per completed part."""
    if workers < 1 or reserve_mib < 0:
        raise ValueError("Positive workers and nonnegative memory reserve required")
    plan = _plan(folder, **options)
    cases, cfg, batches, plan_id = plan
    selected = _numbers(parts, len(batches))
    cfg = dict(cfg, solver_sha=sha(load_solver_lib()._name))
    work = out / ".partial" / plan_id / cfg["solver_sha"]
    work.mkdir(parents=True, exist_ok=True)
    save(out / "plan.json", dict(plan=plan_id, parts=len(batches), cases=len(cases)), frozen=True)
    print(f"Plan {plan_id} · tasks {selected} · {workers} workers", flush=True)
    jobs, pending = [], {}
    for part in selected:
        dest = out / f"part-{part:04}.zip"
        if dest.exists():
            _read_part(dest, plan, expected=part)
            print(f"Verified {dest.name}", flush=True)
            continue
        files = {}
        for i in batches[part]:
            path = work / _filename(i)
            marker = path.with_suffix(".sha256")
            if marker.exists():
                if not path.exists() or sha(path) != load(marker):
                    raise ValueError(f"Damaged shard {path}")
                _check_body(path.read_bytes(), cases[i], cfg, i)
                files[path.name] = load(marker)
            else:
                jobs.append((part, (path, cases[i], cfg, cfg["seed"] + i * cfg["games"])))
        if len(files) == len(batches[part]):
            _pack(dest, work, part, plan_id, files, cfg["solver_sha"])
        else:
            pending[part] = (dest, files)

    def record(part, result):
        name, checksum = result
        save((work / name).with_suffix(".sha256"), checksum)
        dest, files = pending[part]
        files[name] = checksum
        if len(files) == len(batches[part]):
            _pack(dest, work, part, plan_id, files, cfg["solver_sha"])
        elif len(files) % 10 == 0:
            print(f"Task {part}: {len(files)}/{len(batches[part])}", flush=True)

    _dispatch(jobs, workers, reserve_mib, record)


def merge(folder, out, *, inputs, **options):
    """Publish a complete raw folder only after validating all task archives."""
    plan = _plan(folder, **options)
    cases, cfg, batches, plan_id = plan
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Use an empty raw directory: {out}")
    paths = []
    for item in map(Path, inputs):
        if not item.exists():
            raise ValueError(f"Missing input {item}")
        paths.extend(sorted(item.glob("*.zip")) if item.is_dir() else [item])
    files, solvers, records = {}, {}, {}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as scratch:
        stage = Path(scratch) / "raw"
        stage.mkdir()
        for path in paths:
            meta = _read_part(path, plan, dest=stage)
            part = meta["part"]
            if part in records:
                raise ValueError(f"Duplicate task {part} in {path}")
            files.update(meta["files"])
            solvers.update(dict.fromkeys(meta["files"], meta["solver_sha"]))
            records[part] = dict(
                platform=meta["platform"],
                python=meta["python"],
                solver_sha=meta["solver_sha"],
                archive_sha=sha(path),
            )
        missing = sorted(batches.keys() - records.keys())
        if missing:
            raise ValueError("Missing tasks: " + ",".join(map(str, missing)))
        cfg = dict(cfg, solver_sha=solvers)
        save(stage / "config.json", cfg)
        save(stage / "cases.json", cases)
        save(
            stage / "manifest.json",
            dict(
                version=version(),
                config=digest(cfg),
                cases=digest(cases),
                files=files,
                plan=plan_id,
                parts=records,
            ),
        )
        if out.exists():
            out.rmdir()
        stage.rename(out)
    print(f"Merged {len(records)} tasks, {len(files)} scenarios, {len(files) * cfg['games']} games")
