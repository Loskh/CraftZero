"""Combine externally specified replay datasets. Inputs are ordered oldest first."""

import shutil

import numpy as np

from craftzero.pipeline.artifacts import save, sha, verify_data, version


def combine_window(sources, teacher, dev, dest, share, decay, seed):
    """Combine a sliding window of self-play generations with decayed sample weights and static teacher."""
    if not sources:
        raise ValueError("Expected at least one self-play source")
    if not 0.0 < decay <= 1.0:
        raise ValueError("Decay must be in (0, 1]")
    if not 0.0 <= share < 1.0:
        raise ValueError("Teacher share must be in [0, 1)")

    with np.load(dev) as holdout:
        reserved = set(holdout["rid"])

    opened = [np.load(p) for p in sources]
    try:
        cols = set(opened[-1].files)
        for z in opened:
            if set(z.files) != cols:
                raise ValueError("Self-play window label columns differ")
            if reserved.intersection(z["rid"]):
                raise ValueError("Overlapping training and dev recipes")
        with np.load(teacher) as old:
            if set(old.files) != cols:
                raise ValueError("Teacher label columns differ from self-play")
            archive = old["rid"]
            if reserved.intersection(archive):
                raise ValueError("Overlapping teacher and dev recipes")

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


def mix(sources, teacher, out, share=0.3, decay=0.75, seed=2026):
    manifests = [verify_data(folder) for folder in [*sources, teacher]]
    partition = manifests[-1]["partition"]
    if any(m["partition"] != partition for m in manifests):
        raise ValueError("Cannot mix different recipe partitions")
    refs = [sha(folder / "manifest.json") for folder in [*sources, teacher]]
    if len(set(refs)) != len(refs) or any("raw" not in m for m in manifests):
        raise ValueError("Expected distinct, unmixed sources")
    config = dict(sources=refs[:-1], teacher=refs[-1], share=share, decay=decay, seed=seed)
    out.mkdir(exist_ok=True, parents=True)
    save(out / "source.json", config, frozen=True)
    if (out / "manifest.json").exists():
        existing = verify_data(out)
        if existing["inputs"] != config or existing["partition"] != partition:
            raise ValueError("Replay inputs changed")
        return existing["counts"]
    counts = combine_window(
        [d / "train-mix.npz" for d in sources],
        teacher / "train-mix.npz",
        teacher / "dev-mix.npz",
        out / "train-mix.npz",
        share,
        decay,
        seed,
    )
    shutil.copyfile(teacher / "dev-mix.npz", out / "dev-mix.npz")
    save(
        out / "manifest.json",
        dict(
            version=version(),
            partition=partition,
            files={k: sha(out / k) for k in ("train-mix.npz", "dev-mix.npz")},
            inputs=config,
            counts=counts,
        ),
        frozen=True,
    )
    return counts
