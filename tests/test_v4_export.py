import json

import numpy as np
import pytest
import torch

from craftzero.model.encoder import FEATURE_DIM, SCHEMA
from craftzero.model.network import CraftResNetMLP, NetworkConfig
from craftzero.sim.constants import NUM_ACTIONS
from craftzero.v4 import train
from training.export_weights import export_checkpoint, read_safetensors


@pytest.mark.parametrize(
    "field",
    ["inputs", "actions", "value_mode", "hidden_dim", "step_penalty", "max_remaining_steps_scale"],
)
def test_export_rejects_incompatible_checkpoint(tmp_path, field):
    source = tmp_path / "best.pt"
    dest = tmp_path / "model.safetensors"
    CraftResNetMLP(NetworkConfig(hidden_dim=8, num_blocks=1)).save_checkpoint(source)
    payload = torch.load(source, weights_only=False)
    if field in ("inputs", "actions"):
        payload["schema"][field].reverse()
    elif field == "value_mode":
        payload["config"][field] = "scalar"
    elif field == "step_penalty":
        payload["config"][field] = float("nan")
    elif field == "max_remaining_steps_scale":
        payload["config"][field] = 0
    else:
        payload["config"][field] = 16
    torch.save(payload, source)
    dest.write_bytes(b"previous")
    with pytest.raises(
        (ValueError, RuntimeError), match="schema mismatch|value_mode|size mismatch|value head"
    ):
        export_checkpoint(source, dest)
    assert dest.read_bytes() == b"previous"


def test_scratch_train_and_export(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "ROOT", tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    pi = np.eye(NUM_ACTIONS, dtype=np.float32)[:2]
    np.savez(
        data / "train-mix.npz",
        rid=[1, 2],
        C=np.zeros((2, FEATURE_DIM), dtype=np.float32),
        mask=pi.astype(bool),
        pi=pi,
        y=np.array([[1, 8, 1], [0, 0, 0.5]], dtype=np.float32),
    )
    args = train.parser().parse_args(
        ["model", "--data", "data", "--scratch", "--smoke", "--device", "cpu", "--epochs", "1"]
    )
    train.train(args)
    folder = tmp_path / "model"
    config = json.loads((folder / "config.json").read_text())
    assert config["source_sha"] is None and config["warm"] is None
    assert config["anchor_kl"] == config["anchor_val"] == config["terminal"] == 0
    dest = folder / "model.safetensors"
    result = export_checkpoint(folder / "best.pt", dest)
    metadata, weights = read_safetensors(dest)
    assert metadata["schema"] == SCHEMA and metadata["value_mode"] == "decomposed"
    assert metadata["epoch"] == "1" and result["max_abs_diff"] == 0
    assert weights["policy_head.2.bias"].shape == (NUM_ACTIONS,)


def test_scratch_rejects_warm_regularization(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "ROOT", tmp_path)
    args = train.parser().parse_args(["m", "--data", "d", "--scratch", "--anchor-kl", "0.1"])
    with pytest.raises(ValueError, match="regularization"):
        train.train(args)
