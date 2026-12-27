import json
from collections import Counter
from statistics import median

from craftzero.benchmarks import hard_panel, workload
from craftzero.pipeline.artifacts import digest
from craftzero.pipeline.evaluation import cases_for, summarize, tags
from craftzero.pipeline.gear import INPUT, eligible
from craftzero.v4.materials import qualities
from craftzero.v4.panels import catalog
from craftzero.v4.sampling import context, split, targets, verify_case


def test_hard_panel_matches_frozen_held_out_cases():
    cases = cases_for("test_hard", None)
    assert digest(hard_panel()) == digest(cases)
    assert len(cases) == len({x["label"] for x in cases}) == 30
    groups = split()["groups"]
    threshold = median(workload(x["ctx"]) for x in cases_for("val_7x", None))
    for x in cases:
        group = groups[x["group"]]
        assert group["side"] == "test" and x["rid"] in group["usable"]
        assert not catalog().recipes[x["rid"]].max_level_scaling
        assert x["ctx"]["recipe"]["job_level"] == x["stats"]["level"] == 100
        assert x["initial"] == x["shift"] == 0 and x["miracle"] == "off"
        if x["outfit"] == "i750_bis_plus":
            assert x["stats"]["specialist"] and x["gear"] == "p73_bis_tc"
            assert (x["food"], x["meal"], x["potion"]) == ("both", "ceviche_hq", "cunning_hq")
            stats = x["ctx"]["stats"]
            assert (stats["craftsmanship"], stats["control"], stats["cp"]) == (5981, 5481, 787)
        else:
            assert not x["stats"]["specialist"] and x["food"] == "none"
        assert x["goal"] in {"hq", "required", "tier3"}
        if x["grade"] == "low":
            assert workload(x["ctx"]) >= threshold
        ctx = context(x)
        assert eligible(x["rid"], ctx.stats)
        assert x["initial"] in qualities(x["rid"], ctx.recipe.quality)
        assert ctx.target_quality == targets(x["rid"], ctx.recipe.quality)[x["goal"]]
        # Both HQ accessory upgrades are benchmark-only combinations.
        if x["outfit"] not in {"i720_750", "i720_750_unmelded"}:
            verify_case(x)
    assert Counter(x["expert"] for x in cases) == {False: 18, True: 12}
    assert not {"36202", "36997"}.intersection(x["group"] for x in cases)


def test_hard_panel_outfits_and_sections():
    cases = cases_for("test_hard", None)
    levels = {
        "i690": [690] * 12,
        "i720_690": [720] * 7 + [690] * 5,
        "i720_750_unmelded": [720] * 7 + [750] * 5,
        "i720_750": [720] * 7 + [750] * 5,
        "i750": [750] * 12,
    }
    for x in cases:
        # The BiS build is verified against its named profile, not an itemized safe-slot set.
        if x["outfit"] == "i750_bis_plus":
            continue
        items = [INPUT["gear"][str(i)] for i in x["items"]]
        assert [i["slot"] for i in items] == [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 12]
        assert [i["ilvl"] for i in items] == levels[x["outfit"]]
        assert all(i["hq"] and catalog().recipes[x["rid"]].job_id in i["jobs"] for i in items)
        assert not items[-1]["unique"]
    outfits = set(levels) | {"i750_bis_plus"}
    for gid in {x["group"] for x in cases}:
        rows = [x for x in cases if x["group"] == gid]
        assert {x["outfit"] for x in rows} == outfits
        builds = {x["outfit"]: x for x in rows}
        upgrade = builds["i720_750"]
        assert upgrade["items"] == builds["i720_690"]["items"][:7] + builds["i750"]["items"][7:]
        stats = upgrade["ctx"]["stats"]
        assert (stats["craftsmanship"], stats["control"], stats["cp"]) == (5252, 4749, 599)
        bare = builds["i720_750_unmelded"]
        assert bare["items"] == upgrade["items"] and bare["gear_type"] == "unmelded"
        assert bare["ctx"]["stats"] == dict(stats, craftsmanship=5120, control=4565, cp=550)
        assert (
            len({(x["rid"], x["target_quality"], tuple(x["env_condition_probs"])) for x in rows})
            == 1
        )
    counts = Counter(k for x in cases for k in tags(x, "test_hard"))
    assert counts == dict.fromkeys(outfits, 5)


def test_hard_report_pairs_models_only_within_each_outfit(tmp_path):
    cases = cases_for("test_hard", None)
    files = []
    for model in ("reference", "candidate"):
        path = tmp_path / f"{model}.jsonl"
        files.append((model, path))
        with path.open("w") as stream:
            for c in cases:
                for budget in (0, 512):
                    hit = model == "candidate" and c["outfit"] == "i750_bis_plus" and budget == 512
                    result = dict(
                        seed=0,
                        success=hit,
                        quality=c["target_quality"] if hit else 0,
                        bust=False,
                        guaranteed=False,
                        lost_guar=False,
                        steps=1,
                        searches=0,
                        sims_executed=0,
                        latencies_ms=[],
                    )
                    print(
                        json.dumps(dict(label=c["label"], budget=budget, result=result)),
                        file=stream,
                    )
    summary, detail = summarize("test_hard", cases, files, 1, 512)
    expected = list(dict.fromkeys(c["outfit"] for c in cases))
    assert len(expected) == 6
    assert [row["section"] for row in summary] == expected * 4
    assert all(row["outfit"] in expected for row in detail)
    for row in summary:
        assert row["cases"] == row["games"] == 5
        if row["model"] == "candidate":
            assert row["delta"] == float(row["section"] == "i750_bis_plus" and row["budget"] == 512)
