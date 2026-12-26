import gzip
import json
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor

import pytest

from craftzero.model.network import CraftResNetMLP, NetworkConfig
from craftzero.v4 import arena, cycle, report
from craftzero.v4.evaluation import DEFAULT_BUDGET, expected_scenario, fingerprint, matches
from craftzero.v4.panels import SEED, panel


def test_network_cache_tracks_checkpoint_contents(tmp_path):
    path = tmp_path / "best.pt"
    CraftResNetMLP(NetworkConfig(hidden_dim=8, num_blocks=1)).save_checkpoint(path)
    old = arena.network(path)
    assert arena.network(path) is old
    CraftResNetMLP(NetworkConfig(hidden_dim=16, num_blocks=1)).save_checkpoint(path)
    assert arena.network(path).config.hidden_dim == 16


def test_evaluation_identity():
    expected = expected_scenario(panel("val_7x")[0])
    seeds = range(SEED + 1, SEED + 3)
    data = dict(
        expected,
        method="serve",
        budget=DEFAULT_BUDGET,
        sha256="m",
        rows=[{"seed": s} for s in seeds],
    )

    def valid(record):
        return matches(record, expected, "serve", DEFAULT_BUDGET, "m", seeds)

    assert valid(data)
    for change in (
        dict(sha256=None),
        dict(method="net"),
        dict(budget=1),
        dict(rules="old"),
        dict(ctx={}),
        dict(case={}),
        dict(environment={}),
        dict(rows=[{"seed": SEED}, {"seed": SEED + 1}]),
        dict(rows=data["rows"][:1] * 2),
    ):
        assert not valid(data | change)


@pytest.fixture
def validation(tmp_path, monkeypatch):
    for module in (arena, report, cycle):
        monkeypatch.setattr(module, "ROOT", tmp_path)
    for key in ("base", "trial01", "teacher", "trial01Data", "trial01Raw"):
        (tmp_path / key).mkdir()
    (tmp_path / "base/best.pt").write_bytes(b"base")
    (tmp_path / "trial01/best.pt").write_bytes(b"winner")
    (tmp_path / "trial01Data/coverage.json").write_text("{}")
    (tmp_path / "trial01Raw/config.json").write_text("{}")
    for file in ("coverage.json", "train-mix.npz", "dev-mix.npz"):
        (tmp_path / "teacher" / file).touch()
    jobs = []

    def worker(job):
        case, outputs, n, budget, start = job
        for path, model, method, digest in outputs:
            jobs.append((model.parent.name, method, start))
            hit = int(model.read_bytes() == b"winner")
            row = dict(
                sr=hit, bust=0, steps=8, active=0, quality=0.9, failure="" if hit else "short"
            )
            data = dict(
                expected_scenario(case),
                proof=dict(
                    guarantee=False, white=False, actions=[], status="ok", difficulty="easy"
                ),
                method=method,
                budget=0 if method == "net" else budget,
                sha256=digest,
                ms=[1, 1],
                rows=[dict(row, seed=SEED + start + i) for i in range(n)],
            )
            with gzip.open(path, "wt") as f:
                json.dump(data, f)
        return case.label

    def invoke(cmd, *_):
        if cmd[0] == "arena":
            arena.run(arena.parser().parse_args(cmd[1:]))
        elif cmd[0] == "report":
            return report.report(**vars(report.parser().parse_args(cmd[1:])))

    monkeypatch.setattr(arena, "worker", worker)
    monkeypatch.setattr(arena, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(cycle, "invoke", invoke)
    cfg = dict(
        prefix="trial",
        initial="base",
        teacher="teacher",
        generations=2,
        validation=dict(seeds=1, confirm_seeds=2, ids=[36208], inputs=["baseline"]),
    )
    invoke("arena baseline --models base --ids 36208 --n 2".split())
    jobs.clear()
    return cfg, jobs, invoke


@pytest.mark.parametrize("two_stage", [False, True])
def test_cycle_revalidates_results_before_promotion(validation, tmp_path, two_stage):
    cfg, jobs, invoke = validation
    if not two_stage:
        cfg["validation"].pop("confirm_seeds")
    plan = cycle.build_commands(cfg, 1, "base", [], 1)
    stages = ["", "_confirm"] if two_stage else [""]
    for suffix in stages:
        invoke(plan["arena" + suffix])
        summary = invoke(plan["report" + suffix])
        assert summary["serve/recipe/trial01"]["macro"] == 1
    expected_jobs = jobs.copy()
    jobs.clear()
    result = tmp_path / "trial01Stats/summary.json"
    timestamp = result.stat().st_mtime_ns
    for suffix in stages:
        invoke(plan["arena" + suffix])
        invoke(plan["report" + suffix])
    assert jobs == [] and result.stat().st_mtime_ns == timestamp

    path = tmp_path / "trial01/best.pt"
    path.write_bytes(b"other")
    for suffix in stages:
        with pytest.raises(ValueError, match="checkpoint mismatch"):
            invoke(plan["report" + suffix])
    args = Namespace(workers=1, gpu_path=None, heavy_gb=0, dry_run=False)
    record = cycle.run_cycle(cfg, 1, args)["generations"]["1"]
    assert jobs == expected_jobs
    assert record["stage"] == ("confirm" if two_stage else "single")
    assert not record["accepted"] and record["champion_after"] == "base"
    assert record["checkpoints"]["trial01"] == fingerprint(path)
    assert record["challenger_metrics"]["serve/recipe"]["macro"] == 0


def test_report_checks_current_panel_and_summary(validation, tmp_path):
    cfg, _, invoke = validation
    plan = cycle.build_commands(cfg, 1, "base", [], 1)
    invoke(plan["arena"])
    expected = invoke(plan["report"])
    result = tmp_path / "trial01ScreenStats/summary.json"
    result.write_text("{}")
    assert invoke(plan["report"]) == expected
    for directory in ("baseline", "trial01Probe"):
        for path in (tmp_path / directory).glob("*.json.gz"):
            with gzip.open(path, "rt") as f:
                data = json.load(f)
            with gzip.open(path, "wt") as f:
                json.dump(dict(data, rules="old"), f)
    with pytest.raises(ValueError, match="Stale validation"):
        invoke(plan["report"])


def test_missing_cycle_inputs_fail_before_selfplay(tmp_path, monkeypatch):
    monkeypatch.setattr(cycle, "ROOT", tmp_path)
    cfg = dict(
        prefix="trial",
        initial="base",
        teacher="teacher",
        generations=2,
        validation=dict(seeds=1, ids=[36208], evidence="proofs", inputs=["baseline"]),
    )
    args = Namespace(workers=1, dry_run=True)
    cycle.run_cycle(cfg, 1, args)
    args.dry_run = False
    with pytest.raises(FileNotFoundError) as error:
        cycle.run_cycle(cfg, 1, args)
    for name in (
        "best.pt",
        "coverage.json",
        "train-mix.npz",
        "dev-mix.npz",
        "checks.json",
        "*.json.gz",
    ):
        assert name in str(error.value)
