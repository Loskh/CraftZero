from collections import Counter, defaultdict
from dataclasses import replace

import pytest

from craftzero.pipeline.artifacts import digest, load, save
from craftzero.pipeline.gear import INPUT, RECIPES, RULES, combinations, eligible, pieces
from craftzero.sim.recipe import CrafterStats, SimContext
from craftzero.v4.panels import catalog, gear_7x
from craftzero.v4.sampling import (
    context,
    generate_cases,
    read_cases,
    safe_eye,
    targets,
    verify_case,
)


def test_exact_targets_and_missing_thresholds():
    assert RECIPES.keys() == catalog().recipes.keys()
    for rid, row in RECIPES.items():
        kind, *qs = row["goal"]
        maximum = catalog().to_recipe_spec(rid).quality
        goals = targets(rid, maximum)
        if kind == "completion":
            assert goals == {}
        elif kind == "hq":
            assert goals == ({"hq": maximum} if maximum else {})
        elif kind == "required":
            assert goals == {"required": qs[0]}
        else:
            for j, q in enumerate(qs, 1):
                if kind == "percent":
                    q = -(-maximum * q // 100)
                else:
                    assert q % 10 == 0
                assert goals.get(f"tier{j}") == (q if 0 < q <= maximum else None)


def test_outfits_and_gates():
    for job in range(8):
        outfit = pieces(job, 100, 750, True)
        assert len(outfit) == 12
        assert all(job in INPUT["gear"][item]["jobs"] for item in outfit.values())
        s = next(
            row[0]
            for row in combinations(job, 100)
            if row[1] == "scrip" and row[3] == "none" and not row[0].specialist
        )
        assert (s.craftsmanship, s.control, s.cp) == (5404, 4808, 550)
    meal = next(
        row[0]
        for row in combinations(0, 100)
        if row[2] == "p73_safe_slots"
        and not row[0].specialist
        and row[4] == "salmon_jerky_hq"
        and row[5] is None
    )
    assert (meal.craftsmanship, meal.control, meal.cp) == (5634, 5207, 599)
    with pytest.raises(ValueError, match="requirements"):
        gear_7x("p73_scrip", req_control=5080)
    rid = next(
        i
        for i, e in catalog().recipes.items()
        if e.req_craftsmanship and e.req_control and not RECIPES[i]["specialist"]
    )
    entry = catalog().recipes[rid]
    stats = CrafterStats(entry.req_craftsmanship, entry.req_control, 550, 100, False)
    assert eligible(rid, stats)
    assert not eligible(rid, replace(stats, craftsmanship=stats.craftsmanship - 1))
    assert not eligible(rid, replace(stats, control=stats.control - 1))


def test_reproducible_cycle_without_recipe_or_equipment_leaks(tmp_path):
    manifest = generate_cases(tmp_path, 4000, 2026)
    assert manifest["training"]["bucket"] == RULES["cycle"]
    assert not manifest["unseen_gear_groups"]
    assert not any(manifest["missing_bases"].values())
    assert (
        manifest["base"]["val"]
        == manifest["base"]["test"]
        == dict(unseen=195, gear=48, distribution=36, mechanism=24)
    )
    assert digest(generate_cases(tmp_path, 4000, 2026)) == digest(manifest)
    split = load(tmp_path / "split.json")
    assert split["counts"] == dict(train=487, val=65, test=65, history=20)
    assert len(split["missing_tiers"]) == 132
    ids = [rid for r in split["groups"].values() for rid in r["ids"]]
    assert len(ids) == len(set(ids)) == len(RECIPES)
    train, val, test, val_eye, test_eye = read_cases(
        tmp_path, "train", "val", "test", "val_eye", "test_eye"
    )
    assert all(safe_eye(context(x)) for x in val_eye + test_eye)
    assert all(safe_eye(context(x)) == (x["bucket"] == "eye") for x in train)
    assert all(x["initial"] == 0 for x in train if x["expert"])
    assert {x["group"] for x in val if x["axis"] != "gear"}.isdisjoint(x["group"] for x in test)

    def outfit(x):
        return x["group"], digest(x["stats"])

    held = [outfit(x) for x in val + test if x["axis"] == "gear"]
    assert not set(held).intersection(map(outfit, train))
    assert len(set(held)) == 96
    for panel in (val, test):
        grouped = defaultdict(list)
        for x in panel:
            if x["axis"] == "unseen":
                grouped[x["group"]].append(x)
        assert len(grouped) == 65
        for rows in grouped.values():
            assert len({(x["rid"], x["initial"], x["shift"]) for x in rows}) == 1
            assert Counter((x["grade"], x["goal"]) for x in rows) == Counter(
                (g, k) for g in ("low", "normal", "high") for k in rows[0]["tiers"]
            )
    x = train[0]
    x["stats"]["cp"] += 1
    with pytest.raises(ValueError, match="Illegal"):
        verify_case(x)
    save(tmp_path / "train.json", train)
    with pytest.raises(ValueError, match="changed"):
        read_cases(tmp_path, "train")


def test_trained_eye_thresholds():
    r = replace(catalog().to_recipe_spec(35584), progress=1, job_level=70, is_expert=False)
    stats = CrafterStats(3950, 3660, 250, 80, False)
    ctx = SimContext.create(r, stats, target_quality=1000)
    assert safe_eye(ctx)
    assert not safe_eye(replace(ctx, stats=replace(stats, cp=249)))
    assert not safe_eye(replace(ctx, recipe=replace(r, job_level=71)))
    assert not safe_eye(
        replace(ctx, stats=replace(stats, level=79), recipe=replace(r, job_level=60))
    )
    assert not safe_eye(replace(ctx, recipe=replace(r, is_expert=True)))
    assert not safe_eye(replace(ctx, starting_quality=1000))
    rid = next(i for i, e in catalog().recipes.items() if e.max_level_scaling >= 80)
    synced = catalog().to_recipe_spec(rid, 80)
    assert not safe_eye(replace(ctx, recipe=synced))


def test_completion_only_rules():
    from craftzero.sim.state import SimState
    from craftzero.v4.verify import goal

    for rid, row in RECIPES.items():
        if row["goal"] != ["completion"]:
            continue
        r = catalog().to_recipe_spec(rid)
        ctx = SimContext.create(r, CrafterStats(5404, 4808, 550), target_quality=0)
        state = SimState.initial(ctx)
        assert not goal(state, ctx)
        assert goal(replace(state, progress=r.progress, durability=0), ctx)
        assert not goal(replace(state, durability=0), ctx)
