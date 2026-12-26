"""Build a generation's training set without altering either replay source."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from craftzero.sim.conditions import VERSION
from craftzero.v4.encoding import ACTIONS, SCHEMA
from craftzero.v4.evaluation import fingerprint
from craftzero.v4.materials import tables
from craftzero.v4.panels import ROOT, SEED
from craftzero.v4.sampling import MECHANISMS, partitions


def fraction(generation, generations=8):
    if not 1 <= generation <= generations or generations < 2:
        raise ValueError("Invalid generation")
    return 0.4 - 0.25 * (generation - 1) / (generations - 1)


def check_config(source, checkpoint=None, *, allowed_versions=None):
    record = json.loads((source / "coverage.json").read_text())
    cfg = record["config"]
    valid_versions = {VERSION} if allowed_versions is None else ({VERSION} | set(allowed_versions))
    if (
        cfg["schema"] != SCHEMA
        or cfg["version"] not in valid_versions
        or cfg["actions"] != list(ACTIONS)
        or cfg.get("materials") != tables()[1]
    ):
        raise ValueError(f"Incompatible replay {source}")
    if checkpoint and cfg["sha256"] != fingerprint(checkpoint):
        raise ValueError("Self-play checkpoint mismatch")
    return cfg


def check_ids(ids, dev):
    allowed = set().union(*(partitions()[m, dev] for m in MECHANISMS))
    if not len(ids) or not set(np.unique(ids)).issubset(allowed):
        raise ValueError("Recipes outside the requested partition")


def sample_rows(fresh, teacher, share, seed):
    if not 0 < share < 1 or fresh < 1:
        raise ValueError("Expected nonempty self-play and a proper teacher fraction")
    n = round(fresh * share / (1 - share))
    if not 0 < n <= teacher:
        raise ValueError("Not enough unique teacher states at this ratio")
    return np.random.default_rng(seed).choice(teacher, n, replace=False)


def combine(current, teacher, dev, dest, share, seed):
    with np.load(dev) as holdout:
        check_ids(holdout["rid"], True)
    with np.load(current) as fresh, np.load(teacher) as old:
        if set(fresh.files) != set(old.files):
            raise ValueError("Label columns differ")
        ids, archive = fresh["rid"], old["rid"]
        check_ids(ids, False)
        check_ids(archive, False)
        idx = sample_rows(len(ids), len(archive), share, seed)
        data = {}
        for k in sorted(fresh.files):
            a, b = fresh[k], old[k]
            if (
                a.shape[0] != len(ids)
                or b.shape[0] != len(archive)
                or a.shape[1:] != b.shape[1:]
                or a.dtype != b.dtype
            ):
                raise ValueError(f"Column shape or dtype mismatch for {k}")
            data[k] = np.concatenate([a, b[idx]])
    np.savez_compressed(dest, **data)
    return dict(fresh=len(ids), teacher=len(idx), share=len(idx) / (len(ids) + len(idx)))


def build(out, current, teacher, warm, generation, generations=8, arm="mix"):
    base = ROOT / teacher
    incoming = ROOT / current
    check_config(base)
    checkpoint = ROOT / warm / "best.pt"
    cfg = check_config(incoming, checkpoint)
    if cfg.get("generation") != generation:
        raise ValueError("Self-play generation mismatch")
    share = fraction(generation, generations)
    seed = SEED + generation
    train = f"train-{arm}.npz"
    dev = base / "dev-mix.npz"
    manifest = dict(
        current=current,
        teacher=teacher,
        warm=warm,
        generation=generation,
        generations=generations,
        arm=arm,
        target=share,
        seed=seed,
        inputs={str(p): fingerprint(p) for p in (incoming / train, base / train, dev, checkpoint)},
    )
    target = ROOT / out
    target.parent.mkdir(exist_ok=True, parents=True)
    if target.exists():
        saved = json.loads((target / "composition.json").read_text())
        if saved["config"] != manifest or any(
            fingerprint(target / name) != sha for name, sha in saved["outputs"].items()
        ):
            raise ValueError("Generation or output mismatch")
        return saved
    import tempfile

    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "data"
        stage.mkdir()
        counts = combine(incoming / train, base / train, dev, stage / "train-mix.npz", share, seed)
        shutil.copyfile(dev, stage / "dev-mix.npz")
        result = dict(
            config=manifest,
            counts=counts,
            outputs={p.name: fingerprint(p) for p in stage.glob("*.npz")},
        )
        (stage / "composition.json").write_text(json.dumps(result, indent=2))
        stage.rename(target)
    return result


def teacher_share(generation, generations=10, start=0.35, end=0.05):
    if not 1 <= generation <= generations or generations < 2:
        raise ValueError("Invalid generation")
    if not (0.0 <= end <= start < 1.0):
        raise ValueError("Invalid teacher decay schedule")
    return start - (start - end) * (generation - 1) / (generations - 1)


def combine_window(sources, teacher, dev, dest, share, decay, seed):
    """Combine a sliding window of self-play generations with decayed sample weights and static teacher."""
    if not sources:
        raise ValueError("Expected at least one self-play source")
    if not 0.0 < decay <= 1.0:
        raise ValueError("Decay must be in (0, 1]")
    if not 0.0 <= share < 1.0:
        raise ValueError("Teacher share must be in [0, 1)")

    with np.load(dev) as holdout:
        check_ids(holdout["rid"], True)

    opened = [np.load(p) for p in sources]
    try:
        cols = set(opened[-1].files)
        for z in opened:
            if set(z.files) != cols:
                raise ValueError("Self-play window label columns differ")
            check_ids(z["rid"], False)
        with np.load(teacher) as old:
            if set(old.files) != cols:
                raise ValueError("Teacher label columns differ from self-play")
            archive = old["rid"]
            check_ids(archive, False)

            window_len = len(opened)
            sp_counts = [len(z["rid"]) for z in opened]
            sp_total = sum(sp_counts)
            if sp_total < 1:
                raise ValueError("Expected nonempty self-play window")

            if share > 0.0:
                t_n = round(sp_total * share / (1.0 - share))
                if not 0 < t_n <= len(archive):
                    raise ValueError("Not enough unique teacher states at this ratio")
                t_idx = np.random.default_rng(seed).choice(len(archive), t_n, replace=False)
            else:
                t_idx = np.zeros(0, dtype=np.int64)

            data = {}
            for k in sorted(cols):
                parts = [z[k] for z in opened]
                if len(t_idx):
                    parts.append(old[k][t_idx])
                ref_shape = parts[0].shape[1:]
                ref_dtype = parts[0].dtype
                for arr in parts:
                    if arr.shape[1:] != ref_shape or arr.dtype != ref_dtype:
                        raise ValueError(f"Column shape or dtype mismatch for {k}")
                data[k] = np.concatenate(parts, axis=0)

            weights = []
            for pos, n_rows in enumerate(sp_counts):
                age = (window_len - 1) - pos
                weights.append(np.full(n_rows, float(decay**age), dtype=np.float32))
            if len(t_idx):
                weights.append(np.ones(len(t_idx), dtype=np.float32))
            data["sample_weight"] = np.concatenate(weights, axis=0)
    finally:
        for z in opened:
            z.close()

    np.savez_compressed(dest, **data)
    total_rows = sp_total + len(t_idx)
    return dict(
        selfplay_rows=sp_total,
        per_source=sp_counts,
        teacher=len(t_idx),
        share=len(t_idx) / max(1, total_rows),
        decay=float(decay),
    )


def build_window(
    out,
    current,
    teacher,
    warm,
    generation,
    *,
    history=(),
    generations=10,
    window=5,
    decay=0.75,
    teacher_start=0.35,
    teacher_end=0.05,
    arm="mix",
    allow_teacher_versions=(),
):
    if window < 1:
        raise ValueError("Window size must be >= 1")
    base = ROOT / teacher
    incoming = ROOT / current
    check_config(base, allowed_versions=allow_teacher_versions or None)
    checkpoint = ROOT / warm / "best.pt"
    cfg = check_config(incoming, checkpoint)
    if cfg.get("generation") != generation:
        raise ValueError("Self-play generation mismatch")

    prior_names = [h for h in history if h != current]
    window_names = [*(prior_names[-(window - 1) :] if window > 1 else []), current]
    for name in window_names[:-1]:
        h_cfg = check_config(ROOT / name)
        if h_cfg.get("generation", 0) >= generation:
            raise ValueError(f"History source {name} is not older than generation {generation}")

    share = teacher_share(generation, generations, start=teacher_start, end=teacher_end)
    seed = SEED + generation
    train = f"train-{arm}.npz"
    dev = base / "dev-mix.npz"
    source_paths = [ROOT / name / train for name in window_names]
    manifest = dict(
        mode="window",
        current=current,
        sources=window_names,
        teacher=teacher,
        warm=warm,
        generation=generation,
        generations=generations,
        window=window,
        decay=decay,
        teacher_start=teacher_start,
        teacher_end=teacher_end,
        arm=arm,
        target=share,
        seed=seed,
        inputs={str(p): fingerprint(p) for p in (*source_paths, base / train, dev, checkpoint)},
    )
    target = ROOT / out
    target.parent.mkdir(exist_ok=True, parents=True)
    if target.exists():
        saved = json.loads((target / "composition.json").read_text())
        if saved["config"] != manifest or any(
            fingerprint(target / name) != sha for name, sha in saved["outputs"].items()
        ):
            raise ValueError("Generation or output mismatch")
        return saved

    import tempfile

    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "data"
        stage.mkdir()
        counts = combine_window(
            source_paths, base / train, dev, stage / "train-mix.npz", share, decay, seed
        )
        shutil.copyfile(dev, stage / "dev-mix.npz")
        result = dict(
            config=manifest,
            counts=counts,
            outputs={p.name: fingerprint(p) for p in stage.glob("*.npz")},
        )
        (stage / "composition.json").write_text(json.dumps(result, indent=2))
        stage.rename(target)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("out", "current", "teacher", "warm"):
        p.add_argument(name)
    p.add_argument("--generation", type=int, required=True)
    p.add_argument("--generations", type=int, default=8)
    p.add_argument("--arm", choices=["control", "mix"], default="mix")
    p.add_argument("--history", nargs="*", default=None)
    p.add_argument("--window", type=int, default=None)
    p.add_argument("--decay", type=float, default=0.75)
    p.add_argument("--teacher-start", type=float, default=0.35)
    p.add_argument("--teacher-end", type=float, default=0.05)
    p.add_argument("--allow-teacher-version", nargs="*", default=())
    args = p.parse_args()
    if args.window is not None or args.history is not None:
        print(
            json.dumps(
                build_window(
                    args.out,
                    args.current,
                    args.teacher,
                    args.warm,
                    args.generation,
                    history=args.history or (),
                    generations=args.generations,
                    window=args.window or 5,
                    decay=args.decay,
                    teacher_start=args.teacher_start,
                    teacher_end=args.teacher_end,
                    arm=args.arm,
                    allow_teacher_versions=args.allow_teacher_version,
                ),
                indent=2,
            )
        )
    else:
        print(
            json.dumps(
                build(
                    args.out,
                    args.current,
                    args.teacher,
                    args.warm,
                    args.generation,
                    generations=args.generations,
                    arm=args.arm,
                ),
                indent=2,
            )
        )
