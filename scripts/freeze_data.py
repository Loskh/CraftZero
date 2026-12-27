"""Build the offline v3 input tables from an English ffxiv-datamining CSV checkout."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

REVISION = "5d45773d35a859bf2ea25c20616554cb508bc5ae"
JOBS = "CRP BSM ARM GSM LTW WVR ALC CUL".split()
SLOTS = (1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12)
PARAMS = (70, 71, 11)


def rows(name):
    file = source / (name + ".csv")
    hashes[name] = hashlib.sha256(file.read_bytes()).hexdigest()
    with file.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def ratings(row, fields):
    return [int(row[f]) * 10 for f in fields.split()]


def nested(table, name, keys):
    for row in rows(table):
        for field, value in row.items():
            if field.endswith("." + name) and int(value):
                yield (
                    int(value),
                    [
                        int(row[field.rsplit(".", 1)[0] + "." + key]) * 10 if key else 0
                        for key in keys
                    ],
                )


def build_targets(items):
    shop = {
        r["#"]: ratings(r, "LowCollectability MidCollectability HighCollectability")
        for r in rows("CollectablesShopRefine")
    }
    refine = {
        r["#"]: ratings(r, "CollectabilityLow CollectabilityMid CollectabilityHigh")
        for r in rows("CollectablesRefine")
    }
    ishgard = dict(
        nested(
            "HWDCrafterSupply",
            "ItemTradeIn",
            ["BaseCollectableRating", "MidCollectableRating", "HighCollectableRating"],
        )
    )
    sharlayan = dict(
        nested(
            "SharlayanCraftWorksSupply", "ItemId", [None, "CollectabilityMid", "CollectabilityHigh"]
        )
    )
    deliveries = defaultdict(set)
    for r in rows("SatisfactionSupply"):
        deliveries[int(r["Item"])].add(
            tuple(ratings(r, "CollectabilityLow CollectabilityMid CollectabilityHigh"))
        )
    wks = {
        r["#"]: [int(r[k + "Percent"]) for k in ("Low", "Mid", "High")]
        for r in rows("WKSMissionToDoEvalutionRefin")
    }
    out = {}
    for r in rows("Recipe"):
        rid, item = int(r["#"]), int(r["ItemResult"])
        if rid not in catalog:
            continue
        if item != catalog[rid]["item_id"]:
            raise ValueError(f"Wrong item for recipe {rid}")
        k, idx = r["CollectableMetadataKey"], r["CollectableMetadata"]
        if int(r["RequiredQuality"]):
            rule = ["required", int(r["RequiredQuality"])]
        elif items[item]["IsCollectable"] == "True":
            fields = {
                "1": shop.get(idx),
                "2": ishgard.get(item),
                "4": sharlayan.get(item),
                "6": refine.get(idx),
                "7": wks.get(idx),
            }
            if len(deliveries[item]) == 1:
                fields["3"] = next(iter(deliveries[item]))
            rule = ["percent" if k == "7" else "tiers", *(fields.get(k) or [0] * 3)]
        elif r["CanHq"] == "True" and items[item]["CanBeHq"] == "True":
            rule = ["hq"]
        else:
            rule = ["completion"]
        out[rid] = dict(goal=rule, specialist=r["IsSpecializationRequired"] == "True")
    if set(out) != set(catalog):
        raise ValueError("Incomplete recipe table")
    return out


def gear_catalog(items):
    categories = {
        r["#"]: [i for i, job in enumerate(JOBS) if r[job] == "True"]
        for r in rows("ClassJobCategory")
    }
    pieces = {}
    for iid, r in items.items():
        jobs = categories[r["ClassJobCategory"]]
        slot = int(r["EquipSlotCategory"])
        if (
            not jobs
            or slot not in SLOTS
            or r["GrandCompany"] != "0"
            or int(r["LevelItem"]) > 750
            or r["IsPvP"] == "True"
        ):
            continue
        stats = [0, 0, 0]
        for suffix in ["", "Special"] if r["CanBeHq"] == "True" else [""]:
            for i in range(6):
                key = int(r[f"BaseParam{suffix}[{i}]"])
                if key in PARAMS:
                    stats[PARAMS.index(key)] += int(r[f"BaseParamValue{suffix}[{i}]"])
        if not sum(stats) or r["EquipRestriction"] not in ("0", "1"):
            continue
        pieces[iid] = dict(
            jobs=jobs,
            slot=slot,
            level=int(r["LevelEquip"]),
            ilvl=int(r["LevelItem"]),
            stats=stats,
            unique=r["IsUnique"] == "True",
            hq=r["CanBeHq"] == "True",
            rarity=int(r["Rarity"]),
        )
    return pieces


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_dir", type=Path)
    source = parser.parse_args().csv_dir
    hashes = {}
    catalog = {
        r["recipe_id"]: r
        for r in json.loads(Path("data/raphael_catalog.json").read_text())["recipes"]
    }
    items = {int(r["#"]): r for r in rows("Item")}
    obj = dict(
        revision=REVISION, recipes=build_targets(items), gear=gear_catalog(items), sources=hashes
    )
    dest = Path("data/crafting_inputs.json")
    if dest.is_file():
        previous = json.loads(dest.read_text())
        if previous["revision"] == REVISION and previous["sources"] != hashes:
            raise ValueError(
                f"Input checksums differ from pinned ffxiv-datamining revision {REVISION}"
            )
    dest.write_text(json.dumps(obj, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
