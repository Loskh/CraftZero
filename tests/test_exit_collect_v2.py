import importlib.util
import io
import json
import sys
from datetime import datetime
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location("exit_collect_v2", "scripts/exit_collect_v2.py")
collect = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collect)

CASES = 7


def options(shard=None, num_shards=None, verify=False):
    return SimpleNamespace(shard=shard, num_shards=num_shards, verify=verify)


@pytest.mark.parametrize(
    "a",
    [options(), options(verify=True), options(0, 1), options(0, 4), options(3, 4)],
)
def test_valid_sharding(a):
    collect.check_sharding(a)


@pytest.mark.parametrize(
    "a",
    [
        options(shard=0),
        options(num_shards=2),
        options(-1, 2),
        options(2, 2),
        options(0, 0),
        options(0, -1),
        options(0, 2, verify=True),
    ],
)
def test_invalid_sharding(a):
    with pytest.raises(ValueError):
        collect.check_sharding(a)


@pytest.mark.parametrize("chosen", [1, 7, 12])
@pytest.mark.parametrize("k", [1, 3, 4, 13])
def test_shards_partition_the_cases(chosen, k):
    parts = [list(collect.shard_indices(options(i, k), chosen)) for i in range(k)]
    assert all(n % k == i for i, part in enumerate(parts) for n in part)
    assert sorted(n for part in parts for n in part) == list(range(chosen))
    assert list(collect.shard_indices(options(), chosen)) == list(range(chosen))


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Drive the real CLI and collect_one with a fake bench process and a frozen clock."""
    (tmp_path / "scenarios").mkdir()
    (tmp_path / "scenarios" / "manifest.json").write_text('{"dataset":"v2"}')
    (tmp_path / "selection.json").write_text('{"model":"m","inputs":"i","rows":[]}')
    (tmp_path / "bench").write_bytes(b"bench")
    subset = [
        (
            dict(group=f"g{i % 2}", label=f"case-{i}", miracle="off"),
            SimpleNamespace(max_steps=1),
            {},
        )
        for i in range(CASES)
    ]
    calls = []

    class Bench:
        pid = -1
        returncode = 0

        def __init__(self, cmd, stdin, stdout, stderr):
            self.stdin = io.BytesIO()
            self.stdin.close = lambda: None  # keep the request readable
            stdout.write(b"rows\n")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            calls.append(json.loads(self.stdin.getvalue())["case"]["label"])
            return False

        def poll(self):
            return 0

    outcome = dict(net=False, hit=True)
    monkeypatch.setattr(collect, "check_v2_model", lambda *a: ("m", {}))
    monkeypatch.setattr(collect, "load_selected_subset", lambda *a: subset)
    monkeypatch.setattr(collect, "audit_v2", lambda *a: [outcome])
    monkeypatch.setattr(collect.subprocess, "Popen", Bench)
    monkeypatch.setattr(
        collect, "time", SimpleNamespace(time_ns=lambda: 1, perf_counter=lambda: 0.0)
    )
    monkeypatch.setattr(
        collect, "datetime", SimpleNamespace(now=lambda tz: datetime(2027, 1, 1, tzinfo=tz))
    )

    def main(out, *extra):
        argv = ["exit_collect_v2", "collect"]
        for flag, value in [
            ("--selection", tmp_path / "selection.json"),
            ("--scenarios", tmp_path / "scenarios"),
            ("--model", tmp_path / "model"),
            ("--bench", tmp_path / "bench"),
            ("--out", tmp_path / out),
            ("--games", 4),
            ("--threads", 2),
        ]:
            argv += [flag, str(value)]
        monkeypatch.setattr(sys, "argv", argv + list(extra))
        calls.clear()
        collect.main()
        return list(calls)

    main.root = tmp_path
    return main


def files(folder, pattern):
    return {p.name: p.read_bytes() for p in folder.glob(pattern)}


@pytest.mark.parametrize("limit", [None, 5])
def test_shards_then_finalize_match_a_single_process(run, capsys, limit):
    extra = [] if limit is None else ["--limit", str(limit)]
    chosen = limit or CASES
    out = run.root / "sharded"

    run("direct", *extra)
    for k in range(3):
        collected = run("sharded", *extra, "--shard", str(k), "--num-shards", "3")
        assert collected == [f"case-{i}" for i in range(k, chosen, 3)]
        assert not list(out.glob("replay-*.json"))
        assert (
            f"SHARD {k}/3 COMPLETE ({len(collected)} cases); "
            f"run collect without --shard to finalize replay-{chosen}.json"
        ) in capsys.readouterr().out

    # Finalizing and verifying reuse every shard without running bench again.
    assert run("sharded", *extra) == []
    assert run("sharded", *extra, "--verify") == []
    for pattern in ("manifest.json", "[0-9]*.json", "replay-*.json"):
        assert files(out, pattern) == files(run.root / "direct", pattern)
    assert list(files(out, "replay-*.json")) == [f"replay-{chosen}.json"]
    assert not list(out.glob("*.new")) and not list(out.glob("*.tmp"))


def test_publish_manifest_never_replaces_an_existing_one(tmp_path):
    manifest = tmp_path / "manifest.json"
    collect.publish_manifest(manifest, {"sims": 512})
    first = manifest.read_bytes()
    collect.publish_manifest(manifest, {"sims": 512})
    collect.publish_manifest(manifest, {"sims": 1})
    assert manifest.read_bytes() == first
    assert list(tmp_path.iterdir()) == [manifest]


@pytest.mark.parametrize("sharding", [[], ["--shard", "0", "--num-shards", "2"]])
def test_manifest_appearing_during_a_race_is_checked(run, monkeypatch, sharding):
    run("first")
    theirs = (run.root / "first" / "manifest.json").read_bytes()
    manifest = run.root / "second" / "manifest.json"
    exists = type(manifest).exists

    def racing_exists(path):
        # Another process publishes right after this one sees no manifest.
        if path == manifest and not exists(path):
            path.write_bytes(winner)
            return False
        return exists(path)

    monkeypatch.setattr(type(manifest), "exists", racing_exists)
    if sharding:
        winner = theirs
        assert run("second", *sharding)
        manifest.unlink()

    winner = theirs.replace(b'"games":4', b'"games":6')
    assert winner != theirs
    with pytest.raises(ValueError, match="Manifest mismatch|Incompatible existing"):
        run("second", *sharding)
    assert manifest.read_bytes() == winner


def test_existing_manifest_must_match(run):
    shard = ["--shard", "1", "--num-shards", "2"]
    run("out", "--shard", "0", "--num-shards", "2")
    assert run("out", *shard)
    with pytest.raises(ValueError, match="Manifest mismatch"):
        run("out", *shard, "--nodes", "1")
    with pytest.raises(ValueError, match="Manifest mismatch"):
        run("out", "--nodes", "1")
