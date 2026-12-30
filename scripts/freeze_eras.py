"""Build the offline V2 era inputs from pinned job, item and benchmark data."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from craftzero.pipeline.artifacts import load, save, sha
from craftzero.pipeline.gear import INPUT, RECIPES, eligible
from craftzero.sim.player_profiles import StatBuffSpec, apply_consumables
from craftzero.sim.recipe import CrafterStats
from craftzero.v4.panels import catalog

BENCH = "0349f1a27705f255c2fc6bb7bb125ad0ff0df6ac"
SHA = "a05a73e8520825ccbe39925c28d248b1de4e7cdffa4a0d35e1f4523362d77c86"
CSV = {
    "Item": INPUT["sources"]["Item"],
    "BaseParam": "6b9868ee718eed5b69859222d13d1b192646a41262df117a097d02f5ea5dd8f6",
    "ItemAction": "ad4f7bb6561bdb5d556738912dc0ef13b5138078648a15c65108e8b358d492c6",
    "ItemFood": "5dd67647f728bf48ecdd44f0d7d63e32b3844bf502d8077cbc77263a320d7869",
    "ItemLevel": "62c0103af2751f5ec5bf893905d48131671dfc66ccc08f9ef8380f3df6b94e6c",
    "Materia": "eb957a99cd430af84cac88e38456e04253ca497873b7e8260de63d81d2d411fe",
    "MateriaGrade": "88fcd5bfd48da24967213c6c3efaa36a816fb9168c29928225d4783ebdcb0e98",
}
PARAMS = {70: "cms", 71: "ctrl", 11: "cp"}
LEVELS = (50, 60, 70, 80, 90)
SLOTS = (1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 12)


def sheet(folder, name):
    path = folder / f"{name}.csv"
    if sha(path) != CSV[name]:
        raise ValueError(f"Unexpected {name} CSV. Use {INPUT['revision']}.")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            yield int(row["#"]), row


def stat_vector(obj):
    return [obj[k] for k in ("craftsmanship", "control", "cp")]


def consumables(players, items, actions, foods):
    result = {}
    for player in players.values():
        for kind, buff in player["consumables"].items():
            if not buff:
                continue
            key = str(buff["item_id"])
            item = items[int(key)]
            action = actions[int(item["ItemAction"])]
            food = foods[int(action["DataHQ[1]"])]
            if item["CanBeHq"] != "True" or (action["Action"] == "846") != (kind == "potion"):
                raise ValueError(f"Unexpected consumable {key}")
            stats = {}
            for i in range(3):
                param = int(food[f"BaseParam[{i}]"])
                if param:
                    if food[f"IsRelative[{i}]"] != "True":
                        raise ValueError(f"Expected a percentage for {key}")
                    stat = PARAMS[param]
                    stats[stat + "_pct"] = int(food[f"ValueHQ[{i}]"]) / 100
                    stats[stat + "_cap"] = int(food[f"MaxHQ[{i}]"])
            result[key] = dict(kind=kind, buff=stats)
    return result


def profiles(players, buffs):
    result = {}
    for key, p in players.items():
        if p["profile_group"] != "era_bis":
            continue
        base = stat_vector(p["bare_stats"])
        meal, potion = [
            str(p["consumables"][k]["item_id"]) if p["consumables"][k] else None
            for k in ("meal", "potion")
        ]
        calc = apply_consumables(
            *base, *(StatBuffSpec(**buffs[k]["buff"]) if k else None for k in (meal, potion))
        )
        if (
            p["specialist"]
            or (p["level"] >= 65) != p["manipulation"]
            or list(calc) != stat_vector(p)
        ):
            raise ValueError(f"Could not reproduce {key} from item buffs")
        result[key] = dict(
            level=p["level"], bare=base, meal=meal, potion=potion, final=stat_vector(p)
        )
    return result


def recipes(data, configs):
    result = {}
    for r in data["recipes"]:
        rid = r["recipe_id"]
        entry = catalog().recipes[rid]
        key = r["stat_profiles"]["era_bis"]
        profile = configs[key]
        lv = profile["level"]
        spec = catalog().to_recipe_spec(rid, lv)
        props = dict(
            item_id=entry.item_id,
            job_id=entry.job_id,
            rlvl=spec.rlvl,
            class_job_level=spec.job_level,
            durability=spec.durability,
            max_progress=spec.progress,
            max_quality=spec.quality,
            progress_divider=spec.progress_divider,
            progress_modifier=spec.progress_modifier,
            quality_divider=spec.quality_divider,
            quality_modifier=spec.quality_modifier,
            is_expert=spec.is_expert,
            is_cosmic=entry.is_cosmic,
            required_craftsmanship=entry.req_craftsmanship,
            required_control=entry.req_control,
            is_specialist_required=RECIPES[rid]["specialist"],
        )
        diff = {k: (r[k], v) for k, v in props.items() if r[k] != v}
        stats = CrafterStats(*profile["final"], lv, False, manipulation=lv >= 65)
        if diff or spec.job_level != lv or not eligible(rid, stats) or str(rid) in result:
            raise ValueError(f"Wrong configuration {rid} {diff}")
        duty = {str(a["action_id"]): a["charges"] for a in r["duty_actions"]}
        if (
            set(duty) - {"46843", "41269"}
            or duty.get("46843", 0) != entry.stellar_steady_hand_charges
        ):
            raise ValueError(f"Unexpected mission {rid}")
        result[str(rid)] = dict(
            key=r["id"],
            patch=r["patch"],
            profile=key,
            target=r["target_quality"],
            duty=duty,
            objective=r["objective_type"],
        )
    if len(result) != 56:
        raise ValueError("Expected the pinned 56 distinct recipe IDs")
    return result


def choose_outfits(items):
    # Current slot layout. No belt. Keep actual item IDs, including each tool.
    pool = defaultdict(list)
    for key, g in INPUT["gear"].items():
        lv, slot = g["level"], g["slot"]
        if lv not in LEVELS:
            continue
        item = items[int(key)]
        crafted = item["IsAdvancedMeldingPermitted"] == "True" and g["hq"]
        # ARR main tools are unmeldable. There was no complete scrip set at 50.
        if lv == 50 and slot == 1:
            crafted = g["rarity"] == 3
        token = (
            lv > 50
            and g["ilvl"] <= {60: 200, 70: 350, 80: 500, 90: 620}.get(lv, 0)
            and not g["hq"]
            and g["rarity"] in (2, 3)
            and item["IsAdvancedMeldingPermitted"] == "False"
        )
        for job in g["jobs"]:
            for kind, valid in (("crafted", crafted), ("scrip", token)):
                if valid:
                    pool[lv, job, kind, slot].append((-g["ilvl"], -sum(g["stats"]), int(key)))
    outfits = {}
    for lv in LEVELS:
        for job in range(8):
            for kind in ("crafted", "scrip") if lv > 50 else ("crafted",):
                ids = []
                for slot in SLOTS:
                    candidates = sorted(pool[lv, job, kind, slot])
                    legal = [
                        i
                        for _, _, i in candidates
                        if i not in ids or not INPUT["gear"][str(i)]["unique"]
                    ]
                    if not legal:
                        raise ValueError(f"No gear for {lv} {job} {kind} {slot}")
                    ids.append(legal[0])
                outfits[f"{lv}-{job}-{kind}"] = ids
    return outfits


def details(outfits, items, params, levels):
    out = {}
    for i in sorted({i for ids in outfits.values() for i in ids}):
        g = INPUT["gear"][str(i)]
        item = items[i]
        limits = []
        for stat in PARAMS:
            row = params[stat]
            # ItemLevel, BaseParam.MeldParam[item modifier], then slot coefficient.
            multiplier = int(row[f"MeldParam[{item['BaseParamModifier']}]"])
            slot = list(row)[g["slot"] + 2]
            if not slot.endswith("Percent"):
                raise ValueError(f"Unexpected slot column {slot}")
            base = int(levels[g["ilvl"]][row["Name"]])
            limits.append(((base * multiplier // 100) * int(row[slot]) // 100 + 5) // 10)
        out[str(i)] = dict(
            slots=int(item["MateriaSlotCount"]),
            advanced=item["IsAdvancedMeldingPermitted"] == "True",
            caps=limits,
        )
    return out


def build(folder, bench):
    if sha(bench) != SHA:
        raise ValueError(f"Use dataset/recipes_2x_to_7x.json at {BENCH}")
    data = load(bench)
    players = data["player_stat_profiles"]
    selected = {int(k) for k, g in INPUT["gear"].items() if g["level"] in LEVELS}
    selected.update(x["item_id"] for p in players.values() for x in p["consumables"].values() if x)
    materia = {
        int(r["BaseParam"]): r for _, r in sheet(folder, "Materia") if int(r["BaseParam"]) in PARAMS
    }
    grades = dict(sheet(folder, "MateriaGrade"))
    selected.update(int(r[f"Item[{j}]"]) for r in materia.values() for j in grades)
    items = {i: r for i, r in sheet(folder, "Item") if i in selected}
    gems = {}
    for idx, g in grades.items():
        for axis, stat in enumerate(PARAMS):
            row = materia[stat]
            key = row[f"Item[{idx}]"]
            gems[key] = dict(
                grade=idx + 1,
                stat=axis,
                ilvl=int(items[int(key)]["LevelItem"]),
                value=int(row[f"Value[{idx}]"]),
                extra=[int(g[f"OvermeldHQPercent[{s}]"]) > 0 for s in range(4)],
            )
    buffs = consumables(
        players, items, dict(sheet(folder, "ItemAction")), dict(sheet(folder, "ItemFood"))
    )
    configs = profiles(players, buffs)
    outfits = choose_outfits(items)
    return dict(
        version=2,
        revision=INPUT["revision"],
        sheets=CSV,
        source=dict(repo="icexiv/craft-solver-bench", commit=BENCH, sha256=SHA),
        profiles=configs,
        recipes=recipes(data, configs),
        buffs=buffs,
        materia=gems,
        outfits=outfits,
        items=details(
            outfits, items, dict(sheet(folder, "BaseParam")), dict(sheet(folder, "ItemLevel"))
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_dir", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/benchmarks/eras/inputs.json"))
    args = parser.parse_args()
    save(args.out, build(args.csv_dir, args.benchmark), frozen=True)
