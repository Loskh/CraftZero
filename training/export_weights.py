"""Export a CraftResNetMLP PyTorch checkpoint (.pt) to standalone fp32 .safetensors."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np

from craftzero.model.encoder import SCHEMA
from craftzero.model.network import CraftResNetMLP


def write_safetensors(
    path: Path,
    tensors: dict[str, np.ndarray],
    metadata: dict[str, str],
) -> None:
    header: dict[str, object] = {"__metadata__": {k: str(v) for k, v in metadata.items()}}
    blobs: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name], dtype="<f4")
        raw = arr.tobytes()
        end = offset + len(raw)
        header[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, end],
        }
        blobs.append(raw)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for blob in blobs:
            f.write(blob)


def read_safetensors(path: Path) -> tuple[dict[str, str], dict[str, np.ndarray]]:
    with path.open("rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_base = 8 + header_len
        data = f.read()
    meta = dict(header.pop("__metadata__", {}))
    tensors: dict[str, np.ndarray] = {}
    for name, info in header.items():
        if info["dtype"] != "F32":
            raise ValueError(f"Unsupported dtype {info['dtype']} for tensor {name}")
        start, end = info["data_offsets"]
        arr = np.frombuffer(data, dtype="<f4", count=(end - start) // 4, offset=start).reshape(
            tuple(info["shape"])
        )
        tensors[name] = arr.copy()
    del data_base
    return meta, tensors


def export_checkpoint(
    pt_path: Path,
    out_path: Path,
    *,
    model_name: str | None = None,
    rules_version: str = "7.x-20261226.1",
) -> dict[str, object]:
    with pt_path.open("rb") as source:
        source_sha = hashlib.file_digest(source, "sha256").hexdigest()
        source.seek(0)
        model, meta_src = CraftResNetMLP.load_checkpoint(source)
    cfg = model.config
    if cfg.hidden_dim < 2 or cfg.num_blocks < 1:
        raise ValueError("Expected a nonempty residual network and prediction heads")
    if not math.isfinite(cfg.step_penalty) or not (
        0 < cfg.max_remaining_steps_scale * 2 <= float(np.finfo(np.float32).max)
    ):
        raise ValueError("Invalid value head configuration")
    tensors = {k: v.float().numpy() for k, v in model.state_dict().items()}

    name = model_name
    if not name:
        training = meta_src.get("training") if isinstance(meta_src, dict) else None
        if isinstance(training, dict) and isinstance(training.get("name"), str):
            name = training["name"]
        else:
            name = pt_path.parent.name if pt_path.stem == "best" else pt_path.stem

    epoch = ""
    if isinstance(meta_src, dict) and isinstance(meta_src.get("epoch"), int):
        epoch = str(meta_src["epoch"])

    metadata = {
        "schema": SCHEMA,
        "encoder": cfg.encoder,
        "input_dim": str(cfg.input_dim),
        "hidden_dim": str(cfg.hidden_dim),
        "num_blocks": str(cfg.num_blocks),
        "num_actions": str(cfg.num_actions),
        "value_mode": "decomposed",
        "step_penalty": str(cfg.step_penalty),
        "max_remaining_steps_scale": str(cfg.max_remaining_steps_scale),
        "model_name": name,
        "epoch": epoch,
        "rules_version": rules_version,
        "source_sha256": source_sha,
    }

    write_safetensors(out_path, tensors, metadata)

    # Bit-for-bit round-trip verification
    rt_meta, rt_tensors = read_safetensors(out_path)
    assert rt_meta == metadata
    assert set(rt_tensors.keys()) == set(tensors.keys())
    max_diff = 0.0
    total_params = 0
    for k, orig in tensors.items():
        arr = rt_tensors[k]
        assert arr.shape == orig.shape
        diff = float(np.max(np.abs(arr - orig)))
        if diff > max_diff:
            max_diff = diff
        total_params += int(orig.size)
    assert max_diff == 0.0, f"Round-trip mismatch: max_diff={max_diff}"

    return {
        "output": str(out_path),
        "bytes": out_path.stat().st_size,
        "tensors": len(tensors),
        "params": total_params,
        "max_abs_diff": max_diff,
        "metadata": metadata,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Export CraftResNetMLP .pt checkpoint to .safetensors")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model-name", default=None)
    p.add_argument("--rules-version", default="7.x-20261226.1")
    args = p.parse_args()
    info = export_checkpoint(
        args.checkpoint,
        args.output,
        model_name=args.model_name,
        rules_version=args.rules_version,
    )
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
