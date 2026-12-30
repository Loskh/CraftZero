from collections import Counter
from copy import deepcopy

import pytest

from craftzero.pipeline import era_gear as era
from craftzero.pipeline.artifacts import load
from craftzero.pipeline.gear import eligible, options
from craftzero.v4.panels import catalog
from craftzero.v4.sampling import frozen_v1


def test_all_reference_profiles_and_old_shortfall():
    counts = Counter()
    missing = shortfall = 0
    for rid in era.RECIPES:
        option = era.reference(rid)
        stats = option[0]
        counts[stats.level] += 1
        assert stats.level == catalog().to_recipe_spec(rid).job_level
        assert eligible(rid, stats)
        assert option in options(rid, stats.level)
        prior = options(rid, stats.level, "v1")
        if stats.level < 100:
            missing += not prior
            shortfall += all(r[0].cp < stats.cp for r in prior)
    assert counts == {50: 5, 60: 6, 70: 5, 80: 10, 90: 10, 100: 20}
    assert missing == 10 and shortfall == 36
    assert len(era.PROFILES) == 18
    assert len(era.TABLE["buffs"]) == 13
    with pytest.raises(ValueError, match="Unknown"):
        options(35699, 90, "v3")


def test_outfits_are_legal_for_each_job_and_meals_do_not_stack():
    for level in era.LEVELS[:-1]:
        for job in range(8):
            for o in era.outfits(job, level):
                if o.items:
                    assert o.base == era.item_stats(job, level, o.items, o.melds)
                    for iid, gems in zip(o.items, o.melds, strict=True):
                        slots = era.TABLE["items"][str(iid)]["slots"]
                        if o.kind == "safe_slots":
                            assert len(gems) <= slots
                        if o.kind == "budget":
                            assert len(gems) <= slots + 1
                else:
                    assert o.evidence() == {"basis": "reported"}
            for stats, _, _, mode, meal, potion in era.combinations(job, level):
                assert bool(meal) == (mode != "none")
                assert bool(potion) == (mode == "both")
                assert stats.level == level and stats.manipulation == (level >= 65)
                assert not stats.specialist or level >= 55
                assert not potion or level >= 70


def test_socket_order_blocks_illegal_advanced_slots_and_wrong_items():
    build = next(x for x in era.outfits(0, 90) if x.kind == "overmeld")
    # A grade X cannot occupy the second overmeld slot.
    invalid = [(33938,) * 3, *build.melds[1:]]
    with pytest.raises(ValueError, match="Invalid materia"):
        era.item_stats(0, 90, build.items, invalid)
    with pytest.raises(ValueError, match="equipment"):
        era.item_stats(1, 90, build.items, build.melds)
    with pytest.raises(ValueError, match="Invalid materia"):
        era.item_stats(0, 90, build.items, [(41778,), *build.melds[1:]])
    with pytest.raises(ValueError, match="twelve"):
        era.item_stats(0, 90, build.items[:-1], build.melds)
    assert any(v[1] == "overmeld" and not v[0].specialist for v in options(34611, 80))


def test_legacy_reader_pins_the_complete_v1_manifest():
    original = load("data/benchmarks/v1_manifest.json")
    assert frozen_v1(original)
    changed = deepcopy(original)
    changed["manifests"]["train"] = changed["manifests"]["val"]
    assert not frozen_v1(changed)


def test_published_inputs_require_a_matched_engine_and_unchanged_tables(monkeypatch):
    from craftzero.v4 import sampling

    original = load("data/benchmarks/v1_manifest.json")
    old = original["sources"]
    current = deepcopy(sampling.sources())
    monkeypatch.setattr(sampling, "sources", lambda: current)
    assert frozen_v1(original)
    for key in ("simulator", "solver"):
        with monkeypatch.context() as patch:
            patch.setitem(current, key, old[key])
            assert not frozen_v1(original)
            patch.setitem(current, key, "unknown")
            assert not frozen_v1(original)
    current.update(simulator=old["simulator"], solver=old["solver"])
    assert frozen_v1(original)
    current["tables"]["data/raphael_catalog.json"] = "different"
    assert not frozen_v1(original)


def test_itemized_v2_coverage_and_reference_profile_totals(tmp_path):
    import csv
    import subprocess
    import sys
    from pathlib import Path

    out = tmp_path / "coverage.csv"
    subprocess.run([sys.executable, "scripts/era_coverage.py", "--out", out], check=True)
    assert out.read_bytes() == Path("data/benchmarks/eras/coverage.csv").read_bytes()
    with out.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert Counter(x["panel"] for x in rows) == {"train": 27, "val": 13, "test": 16}
    lower = [x for x in rows if int(x["level"]) < 100]
    assert len(lower) == 36
    assert all(int(x["itemized_options"]) for x in lower)
    assert sum(int(x["itemized_cp_gap"]) <= 0 for x in lower) == 28
    assert sum(x["itemized_matches_or_exceeds_all"] == "True" for x in lower) == 23


def test_limits_are_conservative_and_cover_every_missing_itemized_build(monkeypatch):
    import csv
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import era_limits

    # A dominance reduction must never eliminate a possible trade-off.
    assert era_limits.maximal([(6, 4, 2), (6, 3, 1), (5, 5, 1), (4, 2, 4)]) == [
        (6, 4, 2),
        (5, 5, 1),
        (4, 2, 4),
    ]
    for level in (50, 60, 70, 80, 90):
        for job in range(8):
            for outfit in era.outfits(job, level):
                if not outfit.items:
                    continue
                for iid, melds in zip(outfit.items, outfit.melds, strict=True):
                    meta = era.TABLE["items"][str(iid)]
                    g = era.INPUT["gear"][str(iid)]
                    stats = g["stats"].copy()
                    for gem in melds:
                        row = era.TABLE["materia"][str(gem)]
                        j = row["stat"]
                        stats[j] = min(meta["caps"][j], stats[j] + row["value"])
                    assert any(
                        all(a >= b for a, b in zip(v, stats, strict=True))
                        for v in era_limits.per_item(g, meta)
                    )

    limits = load("data/benchmarks/eras/limits.json")
    assert limits["revision"] == era.TABLE["revision"]
    assert all(v == era.TABLE["sheets"][k] for k, v in limits["sheets"].items())
    assert limits["slots"] == list(era.SLOTS)
    with Path("data/benchmarks/eras/coverage.csv").open(encoding="utf-8") as f:
        gaps = [r for r in csv.DictReader(f) if int(r["itemized_cp_gap"] or "0") > 0]
    assert len(gaps) == len(limits["checks"]) == 8
    for r, check in zip(gaps, limits["checks"], strict=True):
        assert int(r["rid"]) == check["rid"]
        assert int(r["cp"]) == check["reference_cp"]
        assert int(r["itemized_highest_cp"]) == check["best_itemized_cp"]
        assert check["best_itemized_cp"] <= check["final_cp_upper"]
        if check["final_cp_upper"] >= check["reference_cp"]:
            assert check["control_upper_at_required_craft_and_reference_cp"] < int(r["req_control"])
            assert check["level"] == 50 and check["separate_specialist_cp"] is None
        else:
            assert check["separate_specialist_cp"] > check["reference_cp"]
