"""Deterministic manifests. A source or data change invalidates descendants."""

import hashlib
import json
import os
from functools import cache
from pathlib import Path

from craftzero.sim.conditions import VERSION
from craftzero.v4.encoding import schema


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, data, *, frozen=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if frozen and path.exists():
        if digest(load(path)) != digest(data):
            raise ValueError(f"Incompatible existing {path}. Use another output directory.")
        return
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(canonical(data) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)


@cache
def sources():
    def tree(*roots):
        paths = sorted(
            f
            for r in map(Path, roots)
            for f in ([r] if r.is_file() else r.rglob("*"))
            if f.suffix in {".rs", ".py", ".toml", ".lock"}
            and f.name not in {"evaluation.py", "reports.py", "export_weights.py", "cycle.py"}
        )
        if not paths:
            raise ValueError("Run craftzero from the repository root")
        return digest(
            {
                f.as_posix(): hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                for f in paths
            }
        )

    return dict(
        format=3,
        rules=VERSION,
        encoding=schema(),
        simulator=tree("datagen/src/craftzero/sim", "inference/crates/craftzero-core"),
        solver=tree(
            "inference/Cargo.lock",
            "inference/crates/raphael-solver",
            "inference/crates/raphael-sim",
            "inference/crates/craftzero-ffi",
            "datagen/src/craftzero/raphael",
            "datagen/src/craftzero/search",
        ),
        generator=tree(
            "datagen/src/craftzero/serve.py",
            "uv.lock",
            "datagen/src/craftzero/pipeline",
            "datagen/src/craftzero/v4",
            "training/src/craftzero",
        ),
        tables={
            p: hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in [
                "data/val7x_cases.json",
                "data/benchmarks/test_hard_v1.json",
                "data/benchmarks/v1_manifest.json",
                "data/benchmarks/v2_manifest.json",
                "data/benchmarks/eras/inputs.json",
                "data/crafting_inputs.json",
                "data/raphael_catalog.json",
                "data/recipe_materials.json",
                "configs/player_gear_profiles.yaml",
                "configs/sampling.yaml",
                "configs/sampling_v2.yaml",
            ]
        },
    )


@cache
def version():
    return digest(sources())


def require_partition(meta):
    key = meta.get("partition")
    if not isinstance(key, str) or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("Missing or invalid recipe partition")
    return key


def verify_data(folder):
    meta = load(folder / "manifest.json")
    if (
        meta["version"] != version()
        or set(meta["files"]) != {"train-mix.npz", "dev-mix.npz"}
        or any(sha(folder / k) != h for k, h in meta["files"].items())
    ):
        raise ValueError(f"Foreign or changed training data in {folder}")
    require_partition(meta)
    return meta


def training_model(path, *, partition=None):
    from craftzero.model.network import CraftResNetMLP

    model, meta = CraftResNetMLP.load_checkpoint(path)
    if meta.get("training", {}).get("version") != version():
        raise ValueError(
            "This checkpoint is for evaluation only. Supply a current training checkpoint."
        )
    original = require_partition(meta["training"])
    if partition is not None and original != partition:
        raise ValueError("Training checkpoint comes from a different recipe partition")
    return model
