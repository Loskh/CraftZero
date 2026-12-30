from pathlib import Path
from types import SimpleNamespace

import pytest

from craftzero.pipeline.artifacts import canonical, digest, load, save


def test_runner_rejects_seed_budget_and_trace_mismatches(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import policy_study as study

    plan = dict(start=10, seeds=1, trace=True, arms=[dict(name="base", mode="search", budget=16)])
    game = dict(
        seed=10, searches=1, sims_executed=16, latencies_ms=[1.0], trace=[dict(root=dict(sims=16))]
    )
    shard = tmp_path / "test.jsonl"
    for fields in ({}, {"seed": 0}, {"trace": []}, {"sims_executed": 15}, {"searches": 0}):
        row = canonical(dict(label="val", arm="base", budget=16, result=game | fields)) + "\n"
        shard.write_text(row)
        if fields:
            with pytest.raises(ValueError):
                study.validate(shard, "val", plan)
        else:
            assert study.validate(shard, "val", plan) == 1
            shard.write_text(row * 2)
            with pytest.raises(ValueError):
                study.validate(shard, "val", plan)


def test_runner_loads_only_frozen_val_indices(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import policy_study as study

    def cases(name, path, *, max_steps=80):
        assert name == "val"
        return [{"ctx": {"max_steps": max_steps}}]

    monkeypatch.setattr(study, "cases_for", cases)
    opt = SimpleNamespace(scenarios=None, max_steps=128, selection=tmp_path / "s.json")
    for indices in ([0], [-1], [True], [0, 0], [], [2]):
        save(opt.selection, dict(indices=indices, val=digest(cases("val", None))))
        if indices == [0]:
            assert study.select(opt) == ([0], cases("val", None, max_steps=128))
        else:
            with pytest.raises(ValueError):
                study.select(opt)


@pytest.mark.parametrize(
    "cache_dir,cache_mb", [(None, None), ("cache", None), ("cache", 0), ("cache", 2048)]
)
def test_runner_disk_cache_is_opt_in(monkeypatch, tmp_path, cache_dir, cache_mb):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import policy_study as study

    monkeypatch.chdir(tmp_path)
    argv = ["policy_study.py", "--out", "out", "--max-steps", "80"]
    for k in ("scenarios", "model", "bench", "selection", "plan"):
        save(tmp_path / k, {})
        argv += ["--" + k, k]
    extra, keys = [], {}
    if cache_dir is not None:
        resolved = str((tmp_path / cache_dir).resolve())
        argv += ["--cache-dir", cache_dir]
        extra, keys = ["--cache-dir", resolved], dict(cache_dir=resolved)
    if cache_mb is not None:
        argv += ["--cache-mb", str(cache_mb)]
        extra += ["--cache-mb", str(cache_mb)]
        keys["cache_mb"] = cache_mb
    commands = []
    monkeypatch.setattr("sys.argv", argv)
    monkeypatch.setattr(study, "select", lambda a: ([0], [{}]))
    monkeypatch.setattr(
        study, "measure", lambda a, *rest: commands.append(study.command(a, "spec", "tmp"))
    )
    study.main()

    base = [str((tmp_path / "bench").resolve()), "study", "--model", "model", "--cases", "spec"]
    base += ["--threads", "8", "--plan", "plan", "--jsonl", "tmp"]
    assert commands == [base + extra]
    frozen = load(tmp_path / "out/frozen.json")
    original = {"runner", "bench", "selection", "model", "plan", "indices", "cases"}
    assert set(frozen) == original | {"max_steps", "threads"} | set(keys)
    assert {k: frozen[k] for k in keys} == keys


def test_runner_rejects_invalid_cache_settings(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import policy_study as study

    for cache_dir, cache_mb, message in (
        (None, 0, "requires --cache-dir"),
        (None, 512, "requires --cache-dir"),
        (Path("cache"), -1, "must be nonnegative"),
    ):
        with pytest.raises(ValueError, match=message):
            study.check_cache(SimpleNamespace(cache_dir=cache_dir, cache_mb=cache_mb))
