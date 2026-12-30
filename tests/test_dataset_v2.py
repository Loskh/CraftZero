import hashlib
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest

from craftzero.cli.main import main
from craftzero.pipeline.artifacts import digest, load, save
from craftzero.pipeline.era_gear import RECIPES
from craftzero.pipeline.evaluation import cases_for, era_details, panel_sections, tags
from craftzero.rl.env import scenario_bytes
from craftzero.v4.coverage import input_key, statkey
from craftzero.v4.freeze import LOCK, check_lock, partition_hash, scenario_partition
from craftzero.v4.sampling import read_cases, verify_case


@pytest.fixture(scope="module")
def suite(tmp_path_factory):
    folder = tmp_path_factory.mktemp("scenarios")
    assert main(["scenarios", "--out", str(folder)]) == 0
    return folder


def test_v2_lock_replays_the_original_panels_and_prevents_leaks(suite):
    meta = load(suite / "manifest.json")
    locked = load(LOCK)
    partitions = load(suite / "split.json")
    assert meta["dataset"] == "v2" and meta["freeze"] == digest(locked)
    assert scenario_partition(suite) == partition_hash(partitions) == locked["partition"]
    assert locked["counts"] == {"train": 478, "val": 68, "test": 71, "history": 20}
    assert len(locked["promoted"]) == 9
    assert locked["sizes"] == dict(
        train=6000, val=619, test=682, test_hard=54, val_eye=8, test_eye=10
    )
    original = load("data/benchmarks/v1_manifest.json")
    rows = {name: load(suite / (name + ".json")) for name in locked["sizes"]}
    for name in ("test", "val", "test_eye", "val_eye"):
        n = original["sizes"][name]
        assert digest(rows[name][:n]) == original["manifests"][name]
    for name in ("train", "val"):
        assert (
            hashlib.sha256(scenario_bytes(suite, name)).hexdigest()
            == locked["panels"][name]["contexts"]
        )
    for name in ("test", "test_hard", "test_eye", "val_eye"):
        assert digest(cases_for(name, suite)) == locked["panels"][name]["contexts"]
    assert digest(cases_for("val_7x", suite)) == locked["val_7x"]
    assert not set(map(input_key, rows["val"])) & set(map(input_key, rows["test"]))
    assert not set(map(input_key, rows["train"])) & set(map(input_key, rows["test_hard"]))
    assert len(set(map(input_key, rows["test_hard"])) & set(map(input_key, rows["test"]))) == 14
    known = {r["group"] for r in rows["train"]}
    held = {
        (r["group"], statkey(r))
        for name in ["val", "test"]
        for r in rows[name]
        if r["axis"] == "gear"
    }
    assert len(held) == 96 and {k for k, _ in held} <= known
    assert not {(r["group"], statkey(r)) for r in rows["train"]} & held
    for name in ("test", "test_hard", "val", "val_eye", "test_eye"):
        assert not {r["group"] for r in rows[name] if r["axis"] != "gear"} & known
    assert partition_hash(dict(partitions, version="other")) == partition_hash(partitions)
    corrupted = deepcopy(partitions)
    corrupted["groups"]["34611"]["side"] = "train"
    with pytest.raises(ValueError, match="frozen"):
        check_lock(meta, corrupted)
    corrupted = deepcopy(meta)
    corrupted["manifests"]["train"] = corrupted["manifests"]["test"]
    with pytest.raises(ValueError, match="frozen"):
        check_lock(corrupted, partitions)


def test_v2_references_and_outfit_reporting(suite):
    val, test, train, hard = read_cases(suite, "val", "test", "train", "test_hard")
    anchors = [r for r in val + test + train if r.get("reference_id")]
    assert len(anchors) == len({r["reference_id"] for r in anchors}) == 56
    assert {r["rid"] for r in anchors} == set(RECIPES)
    assert all(r["target_quality"] == RECIPES[r["rid"]]["target"] for r in anchors)
    assert sum(r["goal"] == "benchmark_full" for r in anchors) == 7
    for side in (val, test, train):
        subset = [r for r in side if "reference_id" in r]
        assert {r["era"] for r in subset} == {50, 60, 70, 80, 90, 100}
        assert {r["era"] for r in subset if r["expert"]} == {80, 90, 100}
    assert len([r for r in test if r.get("v1_train_group")]) == 23
    assert Counter(r["era"] for r in train if r.get("bucket") == "era_expert") == {
        80: 350,
        90: 400,
        100: 300,
    }
    assert all(tags(r, "test_hard") == [r["outfit"]] for r in hard)
    assert len({r["outfit"] for r in hard}) == 18
    assert hard[:30] == load("data/benchmarks/test_hard_v1.json")
    old = next(x for x in test if x.get("reference_id") and x["rid"] == 35699)
    assert {
        "era_lv90",
        "same_level_expert",
        "icexiv",
        "v1_train_group",
        "era_bis",
        "historical_cap",
    } <= tags(old, "test")
    assert "leveling_player" not in tags(old, "test")
    assert "primary" not in tags(old, "test")
    for corrupt in (
        dict(old, era=100),
        dict(old, target_quality=1),
        dict(old, shift=123),
        dict(old, meal=None),
    ):
        with pytest.raises(ValueError):
            verify_case(corrupt)
    slots = deepcopy(next(r for r in test if r["gear_type"] == "overmeld"))
    slots["equipment"]["melds"][0].append(41778)
    with pytest.raises(ValueError):
        verify_case(slots)
    for row in (c for c in anchors if c["axis"] == "era" and c["goal"] == "benchmark_full"):
        actual = {
            x["target_quality"]
            for x in val + test
            if x["rid"] == row["rid"] and x["stats"] == row["stats"]
        }
        assert all(q in actual for q in row["tiers"].values())


def test_v2_rejects_wrong_plan_and_changed_inputs(suite, tmp_path, capsys):
    with pytest.raises(SystemExit) as err:
        main(["scenarios", "--dataset", "v2", "--count", "10", "--out", str(tmp_path)])
    assert err.value.code == 2 and "V2 uses" in capsys.readouterr().err
    for name in ("split", "manifest", "test"):
        save(tmp_path / (name + ".json"), load(suite / (name + ".json")))
    rows = load(tmp_path / "test.json")
    rows[0]["rid"] = 35699
    save(tmp_path / "test.json", rows)
    with pytest.raises(ValueError, match="changed scenarios"):
        read_cases(tmp_path, "test")
    split = load(tmp_path / "split.json")
    split["groups"]["34611"]["side"] = "train"
    save(tmp_path / "split.json", split)
    with pytest.raises(ValueError, match="Changed scenario split"):
        scenario_partition(tmp_path)


def test_exit_rejects_a_current_code_v1_parent_before_v2_generation(suite, tmp_path, monkeypatch):
    from craftzero.cli.paired_exit import collect
    from craftzero.model.network import CraftResNetMLP
    from craftzero.pipeline.artifacts import version
    from craftzero.v4 import sampling, teacher

    checkpoint = tmp_path / "v1.pt"
    v1 = partition_hash(sampling.split())
    assert v1 != scenario_partition(suite)
    CraftResNetMLP().save_checkpoint(
        checkpoint, {"training": {"version": version(), "partition": v1}}
    )
    out = tmp_path / "v2"
    monkeypatch.setattr(teacher, "load_solver_lib", lambda: None)
    with pytest.raises(ValueError, match="different recipe partition"):
        teacher.generate(suite, out, model=checkpoint, dev=1, games=1)
    with pytest.raises(ValueError, match="different recipe partition"):
        collect(suite, out, checkpoint, 2026, bench="unused", indices=[0])
    assert not out.exists()


def test_v2_reports_keep_the_old_core_and_separate_configuration_evidence(suite):
    for panel, n, added, references in [("val", 429, 190, 13), ("test", 501, 181, 16)]:
        cases = cases_for(panel, suite)
        sections = panel_sections(cases, panel)
        assert sections["v1_core"] == cases[:n]
        assert sections["era"] == cases[n:]
        assert len(sections["icexiv"]) == references
        assert len(sections["era_items"]) + len(sections["era_reported"]) == added
        assert all(era_details(c)["reference_id"] for c in sections["icexiv"])
        assert all(not era_details(c) for c in sections["v1_core"])
        assert len(sections["all_same_level_expert"]) > len(sections["same_level_expert"])
        assert not {c["label"] for c in sections["primary"]} & {c["label"] for c in sections["era"]}
        assert sections[f"{panel}_all"] == cases
        assert f"{panel}_all" not in panel_sections(cases[:n], panel)
    hard = cases_for("test_hard", suite)
    assert set(panel_sections(hard, "test_hard")) == {c["outfit"] for c in hard}
    assert sum(bool(era_details(c)) for c in hard) == 24
