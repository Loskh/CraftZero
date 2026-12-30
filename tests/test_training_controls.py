import json
from pathlib import Path

import numpy as np
import pytest
import torch

from craftzero.cli.main import build_parser
from craftzero.rl.env import ACTIONS, INPUTS, VectorEnv, native_path
from craftzero.rl.learn import load_exit_buffers, run
from craftzero.rl.network import SCHEMA

FIXTURE = Path("inference/crates/craftzero-bench/tests/collect-38202.json")


def options(*extra):
    return build_parser().parse_args(
        ["learn-policy", "--scenarios", "cases", "--out", "run", *extra]
    )


def exit_dataset(tmp_path, pi, mask):
    n = len(pi)
    path = tmp_path / "exit.npz"
    np.savez(
        path,
        obs=np.zeros((n, INPUTS), np.float32),
        mask=mask,
        pi=pi,
        is_search=np.ones(n, np.int8),
        completed=np.ones(n, np.int8),
        outcome_tag=np.zeros(n, np.int8),
        hit=np.ones(n, np.float32),
        quality=np.ones(n, np.float32),
        rem_steps=np.ones(n, np.float32),
    )
    return path


def load_policy_targets(path, **kwargs):
    pol, _ = load_exit_buffers(
        path, SCHEMA, "cpu", wins_only=False, rescued_weight=3.0, load_val=False, **kwargs
    )
    return pol["pi"]


def two_rows():
    mask = np.zeros((2, ACTIONS), np.bool_)
    pi = np.zeros((2, ACTIONS), np.float32)
    mask[0, :3] = True
    pi[0, :2] = 0.99, 0.01
    mask[1, 4:8] = True
    pi[1, 4:7] = 0.6, 0.3, 0.1
    # Tolerated rounding residue on an illegal action.
    pi[1, 9] = 5e-7
    return pi, mask


def test_exit_target_temp_defaults_off_and_unit_temperature_is_a_no_op(tmp_path):
    assert options().exit_target_temp == 1.0
    pi, mask = two_rows()
    path = exit_dataset(tmp_path, pi, mask)
    default = load_policy_targets(path)
    unit = load_policy_targets(path, target_temp=1.0)
    assert default.dtype == unit.dtype == torch.float32
    assert torch.equal(default, unit)
    assert torch.equal(default, torch.from_numpy(np.where(mask, pi, 0.0).astype(np.float32)))


@pytest.mark.parametrize("temp", (0.5, 2.0, 4.0))
def test_exit_target_temp_keeps_the_legal_support(tmp_path, temp):
    pi, mask = two_rows()
    out = load_policy_targets(exit_dataset(tmp_path, pi, mask), target_temp=temp)
    assert out.dtype == torch.float32
    assert torch.equal(out > 0, torch.from_numpy(mask & (pi > 0)))
    torch.testing.assert_close(out.sum(-1), torch.ones(2))
    expected = np.where(mask, pi, 0.0).astype(np.float64) ** (1 / temp)
    expected /= expected.sum(-1, keepdims=True)
    torch.testing.assert_close(out, torch.from_numpy(expected).float())


def test_exit_target_temp_two_softens_a_sharp_target(tmp_path):
    pi, mask = two_rows()
    out = load_policy_targets(exit_dataset(tmp_path, pi, mask), target_temp=2.0)
    torch.testing.assert_close(out[0, :2], torch.tensor([0.909, 0.091]), atol=5e-4, rtol=0)
    assert out[0, 2] == 0


@pytest.mark.parametrize("temp", (0.0, -1.0, float("nan"), float("inf")))
def test_invalid_exit_target_temp_is_rejected(tmp_path, temp):
    pi, mask = two_rows()
    with pytest.raises(ValueError, match="temperature"):
        load_policy_targets(exit_dataset(tmp_path, pi, mask), target_temp=temp)
    with pytest.raises(ValueError, match="exit-target-temp"):
        run(options(f"--exit-target-temp={temp}"))


def test_underflowing_exit_target_temp_is_not_silently_dropped(tmp_path):
    pi, mask = two_rows()
    with pytest.raises(ValueError, match="underflows"):
        load_policy_targets(exit_dataset(tmp_path, pi, mask), target_temp=1e-4)


def test_normal_jitter_option_defaults_off_and_parses():
    assert options().normal_jitter == 0.0
    assert options("--normal-jitter", "0.35").normal_jitter == 0.35


@pytest.mark.parametrize("value", ("-0.1", "1.1", "nan", "inf"))
def test_invalid_normal_jitter_stops_before_device_initialization(value):
    with pytest.raises(ValueError, match="probabilities"):
        run(options(f"--normal-jitter={value}"))


def four_orb_cases():
    row = json.loads(FIXTURE.read_text(encoding="utf-8"))
    row["axis"] = "train"
    recipe = row["ctx"]["recipe"]
    recipe.update(force_normal=True, is_expert=False, conditions_flag=15)
    recipe["condition_probs"] = [0.71, 0.25, 0.04] + [0.0] * 8
    return json.dumps([row]).encode()


@pytest.mark.skipif(not native_path().exists(), reason="build craftzero-bench --lib --release")
def test_native_normal_jitter_is_training_only_and_changes_synthetic_rates():
    cases = four_orb_cases()
    with pytest.raises(ValueError, match="only to training"):
        VectorEnv(cases, 8, 43, training=False, normal_jitter=0.5)
    for invalid in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="only to training"):
            VectorEnv(cases, 8, 43, training=True, normal_jitter=invalid)
    with (
        VectorEnv(cases, 64, 43, training=True, synthetic=1) as base,
        VectorEnv(cases, 64, 43, training=True, synthetic=1, normal_jitter=0.0) as off,
        VectorEnv(cases, 64, 43, training=True, synthetic=1, normal_jitter=1.0) as on,
    ):
        assert torch.equal(base.buf, off.buf)
        # A stale native library ignores the unknown key and fails here.
        assert not torch.equal(base.buf, on.buf), "rebuild craftzero-bench --lib"
