import importlib.util
from pathlib import Path

import pytest
import torch

from craftzero.rl.env import INPUTS, STATS, STRIDE
from craftzero.rl.network import Policy

spec = importlib.util.spec_from_file_location("policy_opening", Path("scripts/policy_opening.py"))
opening = importlib.util.module_from_spec(spec)
spec.loader.exec_module(opening)


def test_opening_preferences_are_paired_and_disallow_failures():
    other = torch.ones(2, 5, 10)
    eye = other.clone()
    other[0, 0, 2] = 0
    eye[:, 0, 5] = 3  # more reliable but slower
    eye[0, 1, 2] = 0
    other[0, 1, 2] = 0
    other[:, 2, 5] = 2
    eye[:, 3, 5] = 2
    assert opening.preferences(other, eye).tolist() == [1, 0, 1, 0, 1]


def test_excludes_validation_and_only_changes_one_logit():
    with pytest.raises(ValueError, match="outside Train"):
        opening.rollout(None, [{"axis": "eye"}], 2, 1, True, "cpu")
    torch.manual_seed(102)
    model = Policy(32, 1)
    x = torch.randn(16, STRIDE)
    x[:, INPUTS:STATS] = 1
    x[8:, INPUTS + opening.EYE] = 0
    before = model(x[:, :INPUTS]).detach()
    labels = torch.arange(8) % 2
    curve = opening.fit(model, x[:8], labels.float(), 12, 0.04)
    after = model(x[:, :INPUTS]).detach()
    assert curve[-1]["loss"] < curve[0]["loss"]
    assert (after != before).any(0).nonzero().ravel().tolist() == [opening.EYE]
    assert not (model.infer(x[8:])[0].argmax(1) == opening.EYE).any()


def test_risk_multiplier_needs_a_failure_to_finish():
    data = torch.ones(3, 3, 10)
    data[1, 0, 2] = 0
    data[2, 1, 2:4] = 0
    assert opening.risk_weights(data, 25).tolist() == [1, 25, 1]
    assert opening.risk_weights(data, 1).tolist() == [1, 1, 1]
    for weight in (0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            opening.risk_weights(data, weight)
