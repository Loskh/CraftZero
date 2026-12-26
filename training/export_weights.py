"""Export a CraftResNetMLP PyTorch checkpoint (.pt) to standalone fp32 .safetensors."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
    payload = torch.load(pt_path, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    sd = payload["state_dict"]
    meta_src = payload.get("meta") or {}

    tensors: dict[str, np.ndarray] = {}
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        tensors[k] = v.detach().cpu().to(torch.float32).numpy()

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
        "schema": "cz-v4.1",
        "encoder": str(cfg.get("encoder", "C")),
        "input_dim": str(cfg["input_dim"]),
        "hidden_dim": str(cfg["hidden_dim"]),
        "num_blocks": str(cfg["num_blocks"]),
        "num_actions": str(cfg["num_actions"]),
        "value_mode": str(cfg.get("value_mode", "decomposed")),
        "step_penalty": str(cfg.get("step_penalty", 0.001)),
        "max_remaining_steps_scale": str(cfg.get("max_remaining_steps_scale", 60.0)),
        "model_name": name,
        "epoch": epoch,
        "rules_version": rules_version,
        "source_sha256": _sha256(pt_path),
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
