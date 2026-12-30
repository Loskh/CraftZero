import importlib.util
import json
from pathlib import Path

import pytest

from craftzero.pipeline.artifacts import digest, save, sha


def module(name):
    spec = importlib.util.spec_from_file_location(name, Path("scripts", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bench = module("policy_benchmark")
report = module("policy_compare")


def fixture(root, wins, label="sample"):
    case = dict(
        label=label,
        rid=1,
        axis="recipe",
        ctx=dict(
            target_quality=10, recipe=dict(quality=11), max_steps=80, active_conditions=[(0, 1.0)]
        ),
    )
    data = root / "val_7x"
    data.mkdir(parents=True)
    save(data / "0000.case", [case])
    path = data / "0000.jsonl"
    with path.open("w") as stream:
        for k in (0, 512):
            for seed, hit in enumerate(wins):
                success = bool(k or hit)
                r = dict(
                    seed=seed,
                    success=success,
                    quality=11 if success else 1,
                    bust=False,
                    guaranteed=True,
                    lost_guar=not success,
                    steps=seed + 1,
                    latencies_ms=[0.1],
                    searches=int(bool(k)),
                    sims_executed=k,
                )
                print(json.dumps(dict(label=label, budget=k, result=r)), file=stream)
    save(
        data / "0000.json",
        dict(index=0, case=digest(case), result=sha(path), seconds=2, peak_rss=4),
    )
    config = dict(
        panels={"val_7x": dict(sha=digest([case]), count=1)},
        bench="A",
        model=root.name,
        threads=1,
        budgets=[0, 512],
        seeds=len(wins),
        runner="B",
    )
    return case, (root.name, root, config)


def test_comparison_pairs_by_seed_and_separates_search(tmp_path):
    case, a = fixture(tmp_path / "old", [True, False, False])
    _, b = fixture(tmp_path / "new", [True, True, False])
    rows = report.compare("val_7x", [case], [a, b], tmp_path / "output")
    summary = [r for r in rows if r["section"] == "historical" and r["model"] == "new"]
    assert summary[0]["delta"] == pytest.approx(1 / 3)
    assert summary[0]["pooled_delta"] == pytest.approx(1 / 3)
    assert summary[0]["hit_steps_delta"] == 0.5
    assert summary[0]["completed_steps_delta"] == 0
    assert summary[0]["mean_hit_steps"] == 1.5
    assert summary[0]["mean_completed_steps"] == 2
    assert summary[0]["lost"] == 1
    assert summary[1]["delta"] == 0
    assert summary[1]["gain"] == pytest.approx(1 / 3)


def test_mismatched_execution_and_incomplete_shards_fail(tmp_path):
    case, a = fixture(tmp_path / "old", [True, False])
    _, b = fixture(tmp_path / "new", [True, False])
    b[2]["bench"] = "foreign"
    with pytest.raises(ValueError, match="mix"):
        report.compare("val_7x", [case], [a, b], tmp_path / "output")
    path = a[1] / "val_7x" / "0000.jsonl"
    bench.validate(path, case["label"], 2, [0, 512])
    with pytest.raises(ValueError):
        bench.validate(path, case["label"], 3, [0, 512])
    path.write_text("")
    with pytest.raises(ValueError, match="identity"):
        report.read_shard(a[1] / "val_7x", 0, case, 2, [0, 512])


def test_full_test_has_a_distinct_summary_and_verifies_case_files(tmp_path):
    case, a = fixture(tmp_path / "a", [True, False, True])
    (a[1] / "val_7x").rename(a[1] / "test")
    a[2]["panels"]["test"] = a[2]["panels"].pop("val_7x")
    rows = report.compare("test", [case], [a], tmp_path / "report")
    assert {r["section"] for r in rows} == {"recipe", "test_all"}
    assert all(r["games"] == 3 for r in rows)
    with pytest.raises(ValueError, match="unique"):
        report.compare("test", [case, case], [a], tmp_path / "dup")
    save(a[1] / "test" / "0000.case", [dict(case, rid=2)])
    with pytest.raises(ValueError, match="identity"):
        report.compare("test", [case], [a], tmp_path / "bad")
