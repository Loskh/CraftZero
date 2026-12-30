import json

import numpy as np
import pytest

from craftzero.pipeline.evaluation import aggregate, cases_for, measures, paired, summarize, tags


def test_alternate_limit_preserves_all_other_fields():
    from craftzero.cli.main import build_parser
    from craftzero.pipeline.evaluation import with_step_limit

    args = build_parser().parse_args(["evaluate", "--max-steps", "128"])
    old = cases_for("val_7x", None)
    new = cases_for("val_7x", None, max_steps=args.max_steps)
    assert len(old) == len(new) == 18
    for a, b in zip(old, new, strict=True):
        assert a["ctx"]["max_steps"] == 80
        assert b == dict(a, ctx=dict(a["ctx"], max_steps=128))
    with pytest.raises(ValueError, match="80-step"):
        with_step_limit(new, 128)
    with pytest.raises(ValueError, match="80 or 128"):
        with_step_limit(old, 100)


def test_paired_comparisons_and_macro_weighting():
    cases = [
        dict(axis="unseen", label=str(i), rid=rid, group=str(rid))
        for i, rid in enumerate([1, 1, 1, 2])
    ]
    metrics = {
        x["label"]: dict(
            games=2,
            success=2 if x["rid"] == 1 else 0,
            bust=0,
            full=0,
            lost=0,
            guaranteed=0,
            completed_steps=10,
            completed=2,
            hit_steps=0,
            latency_ms=0,
            actions=0,
        )
        for x in cases
    }
    hits = {k: np.full(2, v["success"] / 2) for k, v in metrics.items()}
    report, vec = aggregate(cases, metrics, hits, "primary")
    assert report["macro"] == 0.5
    assert report["success_rate"] == 0.75
    assert report["lost_rate"] is None
    assert paired(vec, vec) == {"delta": 0.0, "ci95": [0.0, 0.0]}
    assert paired(vec, np.ones_like(vec))["ci95"] == [-0.5, -0.5]
    assert paired(vec[:1], vec[:1])["ci95"] is None


def test_tier_downgrade_and_failures():
    case = dict(
        ctx=dict(recipe=dict(quality=100), target_quality=90),
        tiers=dict(tier1=30, tier2=60, tier3=90),
    )
    rows = [
        dict(
            quality=q,
            success=q >= 90 and not bust,
            bust=bust,
            guaranteed=True,
            lost_guar=q < 90 or bust,
            steps=5,
            searches=1,
            sims_executed=512,
            latencies_ms=[2],
        )
        for q, bust in [(10, False), (30, False), (80, False), (100, False), (100, True)]
    ]
    result = measures(case, rows)
    assert result["drop_tier1"] == result["drop_tier2"] == result["full"] == 1
    assert result["completed"] == result["lost"] == 4
    assert result["hit_steps"] == 5 and result["completed_steps"] == 20


def test_enforce_paired_seed_identity(tmp_path):
    cases = cases_for("val_7x", None)
    assert len(cases) == 18 and "historical" in tags(cases[0], "val_7x")
    assert len(cases_for("history", None)) == 8
    bad = tmp_path / "results.jsonl"
    row = dict(label=cases[0]["label"], budget=512, result={"seed": 0})
    bad.write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError, match="paired seed"):
        summarize("val_7x", cases, [("test", bad)], 2, 512)


def test_resume_paired_benchmark_after_interruption(tmp_path, monkeypatch):
    import subprocess
    from pathlib import Path

    from craftzero.pipeline.evaluation import run_benchmark

    path = tmp_path / "result.jsonl"
    cases = [{"label": "a"}, {"label": "b"}]
    calls = []

    def run(args, **kwargs):
        spec = Path(args[args.index("--cases") + 1])
        label = json.loads(spec.read_text())[0]["label"]
        calls.append(label)
        if len(calls) == 2:
            raise subprocess.CalledProcessError(1, args)
        Path(args[-1]).write_text(label + "\n")

    monkeypatch.setattr(subprocess, "run", run)

    def run_all():
        run_benchmark("bench", "model", cases, path, 2, 512, 1)

    with pytest.raises(subprocess.CalledProcessError):
        run_all()
    assert not path.exists()
    run_all()
    assert calls == ["a", "b", "b"]
    assert path.read_text() == "a\nb\n"


def test_v2_acceptance_runs_four_panels_with_the_sharded_benchmark_settings(tmp_path, monkeypatch):
    import subprocess
    from pathlib import Path

    import yaml

    from craftzero.cli.main import build_parser
    from craftzero.pipeline.evaluation import run_benchmark

    steps = yaml.safe_load(Path("configs/acceptance_v2.yaml").read_text())["steps"]
    cases = steps[1]
    assert cases["dataset"] == "v2"
    panels = [s for s in steps if s["command"] == "evaluate"]
    assert [p["panel"] for p in panels] == ["val_7x", "test", "test_eye", "test_hard"]
    for s in panels:
        assert s["scenarios"] == cases["out"] and s["models"] is None
        assert (s["seeds"], s["sims"], s["threads"], s["serial_lat_seeds"]) == (300, 512, 8, 0)
    assert steps[-1]["inputs"] == [p["out"] for p in panels]
    assert build_parser().parse_args(["evaluate", "--serial-lat-seeds", "0"]).serial_lat_seeds == 0

    def check(args, **kwargs):
        assert args[args.index("--serial-lat-seeds") + 1] == "0"
        Path(args[-1]).write_text("ok\n")

    monkeypatch.setattr(subprocess, "run", check)
    run_benchmark("bench", "model", [{"label": "a"}], tmp_path / "out.jsonl", 300, 512, 8, 0)
