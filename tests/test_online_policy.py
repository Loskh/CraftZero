import json
from pathlib import Path

import pytest
import torch

from craftzero.cli.main import build_parser
from craftzero.rl.env import ACTIONS, INPUTS, STATS, STRIDE, VectorEnv, native_path
from craftzero.rl.learn import check_device, late_policy_weights, replay_subset, run, targets
from craftzero.rl.network import SCHEMA, Policy, export, load_policy
from craftzero.sim.conditions import VERSION
from craftzero.v4.export_weights import read_safetensors


def test_v2_warm_start_checks_parent_without_blocking_independent_inference(tmp_path):
    from craftzero.pipeline.artifacts import load, save, sha
    from craftzero.v4.freeze import LOCK

    cases = tmp_path / "cases"
    save(cases / "manifest.json", {"dataset": "v2"})
    save(cases / "train.json", [])
    source = tmp_path / "manifest.json"
    path = tmp_path / "policy.pt"
    model = Policy(16, 1)
    state = dict(schema=SCHEMA, rules=VERSION, config=model.config, model=model.state_dict())
    save(source, {"train": "legacy"})
    torch.save(dict(state, manifest=sha(source)), path)
    assert load_policy(path, "cpu").config == model.config
    with pytest.raises(ValueError, match="frozen V2 split"):
        load_policy(path, "cpu", training_cases=cases)
    for fingerprint in (load(LOCK)["panels"]["train"]["contexts"], sha(cases / "train.json")):
        save(source, {"train": fingerprint})
        with pytest.raises(ValueError, match="verified training manifest"):
            load_policy(path, "cpu", training_cases=cases)
        torch.save(dict(state, manifest=sha(source)), path)
        assert load_policy(path, "cpu", training_cases=cases).config == model.config


def test_cuda_is_default_and_missing_device_is_fatal(monkeypatch):
    opts = build_parser().parse_args(["learn-policy", "--scenarios", "cases", "--out", "run"])
    assert opts.device == "cuda"
    assert opts.hard_replay == 0
    assert opts.max_steps == 80
    assert opts.quality_ceiling == 1.18
    assert opts.bust_penalty == 0
    assert opts.miss_penalty == 0
    assert opts.late_policy_weight == 1
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="unavailable"):
        check_device(opts.device)


@pytest.mark.parametrize("limit", (80, 128))
def test_actor_weights_use_remaining_steps_before_reset_and_preserve_total_mass(limit):
    frames = torch.zeros(3, 2, STRIDE)
    frames[:, :, 15] = torch.tensor([[17, 16], [16, 1], [15, limit]]) / limit
    weights, n = late_policy_weights(frames, 4, limit)
    assert n == 4
    torch.testing.assert_close(weights, torch.tensor([1, 4, 4, 4, 4, 1]) / 3)
    frames[:, :, STATS:] = 1
    torch.testing.assert_close(late_policy_weights(frames, 4, limit)[0], weights)
    torch.testing.assert_close(late_policy_weights(frames, 1, limit)[0], torch.ones(6))
    for steps in (1, limit):
        frames[:, :, 15] = steps / limit
        torch.testing.assert_close(late_policy_weights(frames, 4, limit)[0], torch.ones(6))


@pytest.mark.parametrize("factor", ["0", "nan", "inf", "1e100"])
def test_reject_unusable_actor_weights_before_training(factor, tmp_path):
    args = build_parser().parse_args(
        [
            "learn-policy",
            "--scenarios",
            "cases",
            "--out",
            str(tmp_path / "run"),
            "--late-policy-weight",
            factor,
        ]
    )
    with pytest.raises(ValueError, match="late-policy-weight"):
        run(args)
    assert not (tmp_path / "run").exists()


def test_returns_stop_at_terminal_and_bootstrap_at_horizon():
    stats = torch.zeros(3, 1, 10)
    stats[:, :, 8] = 1
    stats[0, 0, 0] = 0.2
    stats[1, 0, :5] = torch.tensor([0.8, 1.0, 1.0, 1.0, 1.0])
    values = torch.full((4, 1, 4), 0.7)
    y, adv = targets(stats, values, 0.0, 1.0)
    torch.testing.assert_close(y[0, 0], torch.tensor([1.0, 1.0, 1.0, 0.05]))
    torch.testing.assert_close(y[1, 0], torch.tensor([0.8, 1.0, 1.0, 0.025]))
    torch.testing.assert_close(y[2, 0], torch.tensor([0.7, 0.7, 0.7, 0.725]))
    torch.testing.assert_close(adv[:, 0], torch.tensor([0.3, 0.1, 0.0]))


def test_optional_bust_cost_only_affects_return_through_the_unfinished_game():
    stats = torch.zeros(5, 1, 10)
    # Completed below goal, another game that busts, then a new success.
    stats[0, 0, 1:4] = torch.tensor([1, 0, 1])
    stats[2, 0, 1:4] = torch.tensor([1, 0, 0])
    stats[3, 0, 1:4] = torch.tensor([1, 1, 1])
    values = torch.full((6, 1, 4), 0.3)
    base, adv = targets(stats, values, 0.0015, 0.5)
    cost, penalized = targets(stats, values, 0.0015, 0.5, bust_penalty=0.4)
    expected = torch.tensor([0.0, -0.2, -0.4, 0.0, 0.0])
    torch.testing.assert_close((cost - base)[:, 0, 0], expected)
    torch.testing.assert_close((penalized - adv)[:, 0], expected)
    torch.testing.assert_close(cost[:, :, 1:], base[:, :, 1:])


def test_miss_cost_applies_to_both_kinds_of_failure_only():
    stats = torch.zeros(5, 1, 10)
    stats[1, 0, 1:4] = torch.tensor([1, 0, 1])
    stats[2, 0, 1:4] = torch.tensor([1, 1, 1])
    stats[3, 0, 1:4] = torch.tensor([1, 0, 0])
    values = torch.full((6, 1, 4), 0.4)
    base, adv = targets(stats, values, 0.0015, 0.5)
    for bust in (0.0, 0.4):
        ret, changed = targets(stats, values, 0.0015, 0.5, bust_penalty=bust, miss_penalty=0.6)
        expected = torch.tensor([-0.3, -0.6, 0, -0.6 - bust, 0])
        torch.testing.assert_close((ret - base)[:, 0, 0], expected)
        torch.testing.assert_close((changed - adv)[:, 0], expected)
        torch.testing.assert_close(ret[:, :, 1:], base[:, :, 1:])


@pytest.mark.parametrize("cost", ["-1", "nan", "inf"])
def test_invalid_miss_cost_stops_before_device_initialization(cost):
    from craftzero.rl.learn import run

    args = build_parser().parse_args(
        ["learn-policy", "--scenarios", "cases", "--out", "run", "--miss-penalty", cost]
    )
    with pytest.raises(ValueError, match="miss-penalty"):
        run(args)


def test_actor_only_masks_supplied_actions_and_export_roundtrip(tmp_path):
    model = Policy(32, 1)
    x = torch.zeros(ACTIONS, STRIDE)
    x[:, INPUTS:STATS] = torch.eye(ACTIONS)
    scores, raw = model.infer(x)
    assert torch.equal(scores.argmax(1), torch.arange(ACTIONS))
    assert raw.shape == (ACTIONS, 4)
    path = tmp_path / "policy.pt"
    torch.save(
        dict(schema=SCHEMA, rules=VERSION, config=model.config, model=model.state_dict()), path
    )
    torch.testing.assert_close(load_policy(path, "cpu").infer(x)[0], scores)
    output = tmp_path / "policy.safetensors"
    export(path, output)
    meta, state = read_safetensors(output)
    assert meta["schema"] == SCHEMA
    assert int(meta["input_dim"]) == INPUTS
    assert int(meta["num_actions"]) == ACTIONS
    restored = Policy(32, 1)
    restored.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
    torch.testing.assert_close(restored.infer(x)[1], raw)


@pytest.mark.skipif(not native_path().exists(), reason="build craftzero-bench --lib --release")
def test_native_fixed_streams_and_held_out_rejection():
    fixture = Path("inference/crates/craftzero-bench/tests/collect-38202.json")
    row = json.loads(fixture.read_text(encoding="utf-8"))
    row["axis"] = "unseen"
    data = json.dumps([row]).encode()
    with pytest.raises(ValueError, match="partition"):
        VectorEnv(data, 8, 10, training=True)
    with VectorEnv(data, 8, 10, training=False) as a, VectorEnv(data, 8, 10, training=False) as b:
        with pytest.raises(ValueError, match="uint8"):
            a.step(torch.zeros(8))
        for _ in range(20):
            action = a.buf[:, INPUTS:STATS].argmax(1).byte()
            torch.testing.assert_close(a.step(action), b.step(action))
        assert a.buf[:, STATS + 1].all()


@pytest.mark.parametrize("limit", (80, 128))
def test_rust_actor_matches_python_and_native_env(tmp_path, limit):
    import subprocess
    import sys

    bench = native_path().parent / (
        "craftzero-bench.exe" if sys.platform == "win32" else "craftzero-bench"
    )
    if not bench.exists() or not native_path().exists():
        pytest.skip("build both craftzero-bench targets for Rust inference parity")
    fixture = Path("inference/crates/craftzero-bench/tests/collect-38202.json")
    case = json.loads(fixture.read_text(encoding="utf-8"))
    ctx = case["ctx"]
    ctx["max_steps"] = limit
    ctx["stats"]["cp"] = 80
    ctx["recipe"]["progress"] = ctx["base_progress"] * 4
    ctx["recipe"]["quality"] = ctx["target_quality"] = ctx["base_quality"] * 4
    ctx["starting_quality"] = 0
    data = json.dumps([case]).encode()
    (tmp_path / "cases.json").write_bytes(data)
    torch.manual_seed(307)
    model = Policy(32, 1)
    checkpoint = tmp_path / "net.pt"
    torch.save(
        dict(schema=SCHEMA, rules=VERSION, config=model.config, model=model.state_dict()),
        checkpoint,
    )
    export(checkpoint, tmp_path / "model.safetensors")
    subprocess.run(
        [
            str(bench),
            "val7x",
            "--cases",
            str(tmp_path / "cases.json"),
            "--model",
            str(tmp_path / "model.safetensors"),
            "--sims",
            "0",
            "--seeds",
            "16",
            "--threads",
            "1",
            "--jsonl",
            str(tmp_path / "rows"),
        ],
        check=True,
        timeout=30,
    )
    rows = [json.loads(line)["result"] for line in (tmp_path / "rows").read_text().splitlines()]
    with torch.no_grad(), VectorEnv(data, 16, 200000, training=False) as env:
        for _ in range(ctx["max_steps"] + 20):
            alive = env.buf[:, STATS + 1] == 0
            expected = (limit - env.buf[alive, STATS + 5]) / limit
            torch.testing.assert_close(env.buf[alive, 15], expected)
            env.step(model.infer(env.buf)[0].argmax(1).byte())
            if env.buf[:, STATS + 1].all():
                break
        assert env.buf[:, STATS + 1].all()
        for stats, row in zip(env.buf[:, STATS:], rows, strict=True):
            assert bool(stats[2]) == row["success"]
            assert bool(stats[3]) != row["bust"]
            assert stats[4].item() == pytest.approx(min(1, row["quality"] / ctx["target_quality"]))
            assert stats[5].item() == row["steps"]


@pytest.mark.skipif(not native_path().exists(), reason="build craftzero-bench --lib --release")
def test_long_progress_counts_and_random_stream_isolation():
    case = json.loads(
        Path("inference/crates/craftzero-bench/tests/collect-38202.json").read_text(
            encoding="utf-8"
        )
    )
    case["axis"] = "train"
    case["ctx"]["recipe"]["job_level"] = 100
    case["ctx"]["stats"]["level"] = 100
    data = json.dumps([case]).encode()
    with pytest.raises(ValueError, match="only to training"):
        VectorEnv(data, 2, 41, training=False, long_progress=1)
    kwargs = dict(training=True, synthetic=1, long_progress=1)
    with VectorEnv(data, 128, 41, **kwargs) as a, VectorEnv(data, 128, 41, **kwargs) as b:
        assert a.buf[:, 0].min() > 1.55
        assert a.buf[:, 1].max() < 0.35
        count = 0
        for _ in range(40):
            act = a.buf[:, INPUTS:STATS].argmax(1).byte()
            torch.testing.assert_close(a.step(act, synthetic=1), b.step(act, synthetic=1))
            count += int(a.buf[:, STATS + 1].sum())
        assert a.completed_long() == b.completed_long() == count > 0


@pytest.mark.skipif(not native_path().exists(), reason="build craftzero-bench --lib --release")
def test_leveling_and_long_progress_are_disjoint_train_augmentations():
    case = json.loads(
        Path("inference/crates/craftzero-bench/tests/collect-38202.json").read_bytes()
    )
    case["axis"] = "train"
    case["ctx"]["stats"]["level"] = 100
    lower = json.loads(json.dumps(case))
    lower["ctx"]["stats"]["level"] = 17
    lower["ctx"]["recipe"]["job_level"] = 16
    lower["ctx"]["recipe"]["is_expert"] = False
    data = json.dumps([case, lower]).encode()
    for train, level, long in [(False, 1, 0), (True, 0.6, 0.5), (True, -0.1, 0.5)]:
        with pytest.raises(ValueError, match="only to training"):
            VectorEnv(data, 8, 9, training=train, leveling=level, long_progress=long)
    with VectorEnv(
        data, 128, 41, training=True, synthetic=1, long_progress=0.6, leveling=0.4
    ) as env:
        assert 0 < int((env.buf[:, 55] > 0).sum()) < 128
        count = 0
        for _ in range(50):
            act = env.buf[:, INPUTS:STATS].argmax(1).byte()
            env.step(act, synthetic=1)
            count += int(env.buf[:, STATS + 1].sum())
        assert env.completed_long() > 0 and env.completed_leveling() > 0
        assert env.completed_long() + env.completed_leveling() == count
        assert not env.buf[:, STATS + 6].any()


def test_hard_probe_selects_only_attainable_inconsistent_train_starts(monkeypatch):
    cases = [{"axis": "train"}] * 5
    stats = torch.zeros(16, len(cases), 10)
    for i, wins in enumerate([0, 1, 14, 15, 16]):
        stats[:wins, i, 2] = 1
    monkeypatch.setattr("craftzero.rl.learn.greedy_games", lambda *args, env_lib=None: stats)
    subset = replay_subset(None, json.dumps(cases), 44, "cpu")
    assert subset == dict(base=44, seeds=16, wins=[0, 1, 14, 15, 16], indices=[1, 2])
    stats.zero_()
    with pytest.raises(ValueError, match="No Train"):
        replay_subset(None, json.dumps(cases), 44, "cpu")
    cases[0] = {"axis": "unseen"}
    with pytest.raises(ValueError, match="Train cases only"):
        replay_subset(None, json.dumps(cases), 44, "cpu")


def test_synthetic_quality_ceiling_rejects_inactive_or_empty_ranges():
    from craftzero.rl.env import validate_ceiling

    for value in (0.6, 0.600000001, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="greater than 0.6"):
            validate_ceiling(value, 1, 0, 0)
    with pytest.raises(ValueError, match="ordinary synthetic"):
        validate_ceiling(1.5, 0, 0, 0)
    with pytest.raises(ValueError, match="ordinary synthetic"):
        validate_ceiling(1.5, 1, 0.25, 0.75)


@pytest.mark.skipif(not native_path().exists(), reason="build craftzero-bench --lib --release")
def test_synthetic_quality_ceiling_is_read_back_and_does_not_change_equipment():
    row = json.loads(Path("inference/crates/craftzero-bench/tests/collect-38202.json").read_bytes())
    row["axis"] = "train"
    cases = json.dumps([row]).encode()
    with pytest.raises(ValueError, match="only to training"):
        VectorEnv(cases, 8, 43, training=False, synthetic=1, quality_ceiling=1.55)
    with (
        VectorEnv(cases, 64, 43, training=True, synthetic=1) as base,
        VectorEnv(cases, 64, 43, training=True, synthetic=1, quality_ceiling=1.55) as harder,
    ):
        assert torch.equal(base.buf[:, [0, 2, 3]], harder.buf[:, [0, 2, 3]])
        assert (harder.buf[:, 1] >= base.buf[:, 1]).all()
        assert (harder.buf[:, 1] > base.buf[:, 1]).any()


@pytest.mark.skipif(not native_path().exists(), reason="build craftzero-bench --lib --release")
def test_replayed_episodes_stay_real_and_do_not_enter_validation():
    row = json.loads(Path("inference/crates/craftzero-bench/tests/collect-38202.json").read_bytes())
    row["axis"] = "train"
    cases = json.dumps([row]).encode()
    opts = dict(hard_replay=1, replay_indices=[0])
    with pytest.raises(ValueError, match="only to training"):
        VectorEnv(cases, 8, 43, training=False, **opts)
    with pytest.raises(ValueError, match="Invalid contexts"):
        VectorEnv(cases, 8, 43, training=True, hard_replay=1, replay_indices=[1])
    with VectorEnv(cases, 8, 43, training=True, **opts) as env:
        count = 0
        for _ in range(40):
            env.step(env.buf[:, INPUTS:STATS].argmax(1).byte())
            count += int(env.buf[:, STATS + 1].sum())
            assert env.buf[:, STATS + 6].all()
        assert env.completed_replay() == count > 0


def test_growing_the_policy_preserves_logits_and_can_learn(tmp_path):
    torch.manual_seed(137)
    policy = Policy(32, 1).eval()
    obs = torch.randn(20, INPUTS)
    before = policy(obs).detach()
    rng = torch.get_rng_state()
    policy.extend(2)
    assert torch.equal(torch.get_rng_state(), rng)
    assert policy.config == {"width": 32, "blocks": 3}
    assert not any(b.training for b in policy.blocks)
    assert torch.equal(policy(obs), before)
    policy.train()
    policy(obs).square().mean().backward()
    for b in policy.blocks[1:]:
        assert b.fc[-1].weight.grad.abs().sum() > 0
    path = tmp_path / "extended.pt"
    torch.save(
        dict(schema=SCHEMA, rules=VERSION, config=policy.config, model=policy.state_dict()), path
    )
    assert torch.equal(load_policy(path, "cpu")(obs), before)
    for k in (-1, 62):
        with pytest.raises(ValueError, match="Rust"):
            policy.extend(k)
    for w, b in [(0, 0), (4097, 0), (1, -1), (1, 65)]:
        with pytest.raises(ValueError, match="Rust"):
            Policy(w, b)


def test_forced_exploration_only_changes_eligible_new_training_games():
    from craftzero.rl.learn import condition_openers
    from craftzero.sim.constants import Action

    i = int(Action.MUSCLE_MEMORY)
    frame = torch.zeros(5, STRIDE)
    frame[:, 0] = 39 / 25
    frame[:, STATS + 1] = 1
    frame[:, INPUTS:STATS] = 1
    frame[1, 0] = 38.9 / 25
    frame[2, STATS + 1] = 0
    frame[3, INPUTS + i] = 0
    before = frame.clone()
    draws = torch.tensor([0.1, 0.1, 0.1, 0.1, 0.7])
    assert condition_openers(frame, draws, 0.7).tolist() == [2, 1]
    assert torch.equal(frame[1:], before[1:])
    assert frame[0, INPUTS:STATS].sum() == frame[0, INPUTS + i] == 1
    assert torch.equal(frame[:, :INPUTS], before[:, :INPUTS])
    assert torch.equal(frame[:, STATS:], before[:, STATS:])
    scores, _ = Policy(32, 1).infer(frame)
    assert scores.log_softmax(1)[0, i].item() == 0
    assert condition_openers(before, draws, 1, first=True).tolist() == [3, 3]


def test_max_steps_only_changes_frozen_context_limit():
    from craftzero.rl.env import at_limit

    data = b'[{"ctx":{"max_steps":80,"target_quality":500},"axis":"train"}]'
    assert at_limit(data, 80) == data
    extended = json.loads(at_limit(data, 128))
    assert extended == [{"ctx": {"max_steps": 128, "target_quality": 500}, "axis": "train"}]
    with pytest.raises(ValueError, match="step limit"):
        at_limit(data, 130)
    a = build_parser().parse_args(
        ["learn-policy", "--scenarios", "cases", "--out", "test", "--max-steps", "128"]
    )
    assert a.max_steps == 128 and a.horizon == 32


def test_unnormalized_environment_is_rejected(monkeypatch):
    import craftzero.rl.env as binding

    closed = []

    def inconsistent(self, _):
        self.buf[:, 15] = 1.6

    class Library:
        def cz_env_create(*args):
            return 1

        def cz_env_tick(*args):
            return 0

        def cz_env_free(ptr):
            closed.append(ptr)

    monkeypatch.setattr(binding.ct, "CDLL", lambda _: Library)
    monkeypatch.setattr(VectorEnv, "step", inconsistent)
    with pytest.raises(RuntimeError, match="normalized"):
        VectorEnv(b"[]", 2, 1, training=False)
    assert closed == [1]
