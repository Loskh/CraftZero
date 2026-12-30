"""Append complete Dev passes to an immutable collection using the original teacher."""

import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from craftzero.pipeline import parts
from craftzero.pipeline.artifacts import digest, load, save, sha, version


def _extra_plan(base, extra_games):
    cases, cfg, _, parent = base
    passes, remainder = divmod(extra_games, cfg["games"])
    if remainder or passes < 1:
        raise ValueError("extra_games must be a positive multiple of games")
    dev = cases[-cfg["dev"] :]
    if len({x["group"] for x in dev}) != cfg["dev"] or any(
        x["axis"] != "unseen" or x["grade"] != "normal" for x in dev
    ):
        raise ValueError("Expected distinct, frozen Dev groups")
    extended = cases + dev * passes
    # Keep the global index, four-game seed stride and producer configuration unchanged.
    batches = {1: list(range(len(cases), len(extended)))}
    plan = digest(
        dict(format="dev-passes-v1", parent=parent, cases=digest(extended), batches=batches)
    )
    return extended, cfg, batches, plan


def collect_dev(folder, out, *, extra_games, workers=1, reserve_mib=0, **options):
    if workers < 1 or reserve_mib < 0:
        raise ValueError("Positive workers and nonnegative memory reserve required")
    base = parts._plan(folder, **options)
    plan = _extra_plan(base, extra_games)
    cases, cfg, batches, plan_id = plan
    indices = batches[1]
    solver = sha(parts.load_solver_lib()._name)
    origin = dict(cfg, solver_sha=solver)
    work = out / ".partial" / plan_id / solver
    work.mkdir(parents=True, exist_ok=True)
    save(out / "plan.json", dict(parent=base[-1], plan=plan_id, solver=solver), frozen=True)
    archive = out / "dev-extra.zip"
    if archive.exists():
        if parts._read_part(archive, plan, expected=1)["solver_sha"] != solver:
            raise ValueError("Changed Dev solver")
        print(f"Verified {archive}")
        return
    jobs, files = [], {}
    for i in indices:
        path = work / parts._filename(i)
        marker = path.with_suffix(".sha256")
        if marker.exists():
            if not path.is_file() or sha(path) != load(marker):
                raise ValueError(f"Damaged Dev shard {path}")
            parts._check_body(path.read_bytes(), cases[i], origin, i)
            files[path.name] = load(marker)
        else:
            jobs.append((i, (path, cases[i], origin, cfg["seed"] + i * cfg["games"])))

    def record(i, result):
        name, checksum = result
        if name != parts._filename(i):
            raise ValueError(f"Unexpected Dev shard {name}")
        save((work / name).with_suffix(".sha256"), checksum)
        files[name] = checksum
        if len(files) % 10 == 0:
            print(f"Dev {len(files)}/{len(indices)}", flush=True)

    print(f"Dev plan {plan_id} · {len(indices)} shards · {workers} workers", flush=True)
    parts._dispatch(jobs, workers, reserve_mib, record)
    parts._pack(archive, work, 1, plan_id, files, solver)
    parts._read_part(archive, plan, expected=1)


def extend_dev(folder, out, *, raw, extra, extra_games, **options):
    """Publish a derived replay input without changing either source.

    The replay format counts trailing Dev *shards*. Increasing that count
    changes each shard's config digest, so verify the original envelope before
    rebinding it. Episode data, global indices and per-shard solvers stay fixed.
    """
    source, archive = Path(raw), Path(extra)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use an empty output directory")
    base = parts._plan(folder, **options)
    original, cfg, batches, parent = base
    plan = _extra_plan(base, extra_games)
    cases, _, additional, plan_id = plan
    meta = load(source / "manifest.json")
    config = load(source / "config.json")
    solvers = {
        parts._filename(i): meta["parts"][str(k)]["solver_sha"]
        for k, indices in batches.items()
        for i in indices
    }
    if (
        meta["version"] != version()
        or meta["plan"] != parent
        or meta["config"] != digest(config)
        or config != dict(cfg, solver_sha=solvers)
        or meta["cases"] != digest(original)
        or load(source / "cases.json") != original
        or set(meta["files"]) != set(solvers)
    ):
        raise ValueError("Expected the complete matching merged base run")

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "raw"
        stage.mkdir()
        addon = parts._read_part(archive, plan, expected=1, dest=stage)
        if addon["solver_sha"] not in set(solvers.values()):
            raise ValueError("Dev solver absent from original run")
        solvers.update(dict.fromkeys(addon["files"], addon["solver_sha"]))
        hashes = meta["files"] | addon["files"]
        dev_count = cfg["dev"] + len(additional[1])
        derived = dict(cfg, dev=dev_count, solver_sha=solvers)
        files = {}
        for i, case in enumerate(cases):
            name = parts._filename(i)
            path = (source if i < len(original) else stage) / name
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != hashes[name]:
                raise ValueError(f"Changed source shard {name}")
            origin = dict(cfg, solver_sha=solvers[name])
            parts._check_body(data, case, origin, i)
            body = json.loads(gzip.decompress(data))
            body["config"] = digest(dict(origin, dev=dev_count))
            payload = json.dumps(body, allow_nan=False).encode()
            (stage / name).write_bytes(gzip.compress(payload, compresslevel=2, mtime=0))
            files[name] = sha(stage / name)
            save((stage / name).with_suffix(".sha256"), files[name])

        provenance = dict(
            base_plan=parent,
            base_manifest=sha(source / "manifest.json"),
            extra_plan=plan_id,
            extra_archive=sha(archive),
            groups=cfg["dev"],
            games_per_group=cfg["games"] + extra_games,
        )
        save(stage / "cases.json", cases)
        save(stage / "config.json", derived)
        save(
            stage / "manifest.json",
            dict(
                version=version(),
                config=digest(derived),
                cases=digest(cases),
                files=files,
                dev_extension=provenance,
            ),
        )
        if out.exists():
            out.rmdir()
        stage.rename(out)
    print(
        f"Train {(len(cases) - dev_count) * cfg['games']} games, Dev {dev_count * cfg['games']} games"
    )
