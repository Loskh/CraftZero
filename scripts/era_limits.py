"""Check unexplained V2 CP gaps with an optimistic bound over the equipment catalog."""

import argparse
from collections import defaultdict
from pathlib import Path

from era_coverage import rows
from freeze_eras import CSV, details, sheet

from craftzero.pipeline.artifacts import save
from craftzero.pipeline.era_gear import SLOTS, TABLE, buffs, options
from craftzero.pipeline.gear import INPUT
from craftzero.sim.player_profiles import apply_consumables


def maximal(values):
    """Drop dominated (craftsmanship, control, CP) triples."""
    kept = []
    for triple in sorted(set(values), reverse=True):
        if all(y < triple[1] or z < triple[2] for _, y, z in kept):
            kept.append(triple)
    return kept


def per_item(gear, meta):
    # Relax the rules by allowing an earlier socket to be skipped. Each grade
    # has no inventory limit and each socket contributes to at most one stat.
    states = [tuple(gear["stats"])]
    slots = meta["slots"]
    for j in range(5 if slots and meta["advanced"] else slots):
        best = [0, 0, 0]
        for m in TABLE["materia"].values():
            if m["ilvl"] <= gear["ilvl"] and (j < slots or m["extra"][j - slots]):
                stat = m["stat"]
                best[stat] = max(best[stat], m["value"])
        next_states = states.copy()
        for old in states:
            for stat, value in enumerate(best):
                new = list(old)
                new[stat] = min(meta["caps"][stat], old[stat] + value)
                if new[stat] > old[stat]:
                    next_states.append(tuple(new))
        states = maximal(next_states)
    return states


def by_slot(job, level, items):
    values = defaultdict(list)
    for key, meta in items.items():
        gear = INPUT["gear"][key]
        if job in gear["jobs"] and gear["level"] <= level:
            values[gear["slot"]].extend(per_item(gear, meta))
    # Both rings may use the same upper bound, even if one is unique.
    return {k: maximal(v) for k, v in values.items()}


def bound(record, pool):
    raw = 180 + sum(max(t[2] for t in pool[slot]) for slot in SLOTS)
    meal, potion = buffs(record["meal"]), buffs(record["potion"])
    total = apply_consumables(0, 0, raw, meal, potion)[2]
    result = dict(bare_cp_upper=raw, final_cp_upper=total)
    if total < record["cp"]:
        return result
    frontier = [(0, 0, 180)]
    for slot in SLOTS:
        frontier = maximal((a + x, b + y, c + z) for a, b, c in frontier for x, y, z in pool[slot])
    final = (apply_consumables(*s, meal, potion) for s in frontier)
    ctrl = max(
        (y for x, y, z in final if x >= record["req_craftsmanship"] and z >= record["cp"]),
        default=None,
    )
    if ctrl is not None and ctrl >= record["req_control"]:
        raise ValueError(f"Cannot rule out an alternative build for {record['rid']}")
    result["control_upper_at_required_craft_and_reference_cp"] = ctrl
    return result


def audit(folder):
    gaps = [r for r in rows() if r["level"] < 100 and r["itemized_cp_gap"] > 0]
    maximum = max(r["level"] for r in gaps)
    ids = {int(k) for k, g in INPUT["gear"].items() if g["level"] <= maximum}
    item_rows = {i: r for i, r in sheet(folder, "Item") if i in ids}
    items = details(
        {"all": ids}, item_rows, dict(sheet(folder, "BaseParam")), dict(sheet(folder, "ItemLevel"))
    )
    pools = {}
    checks = []
    for r in gaps:
        job, lv, rid = r["job"], r["level"], r["rid"]
        if (job, lv) not in pools:
            pools[job, lv] = by_slot(job, lv, items)
        alt = [
            x.cp
            for x, kind, _, _, meal, potion in options(rid, lv)
            if x.specialist and kind != "era_bis" and (meal, potion) == (r["meal"], r["potion"])
        ]
        checks.append(
            dict(
                rid=rid,
                level=lv,
                job=job,
                reference_cp=r["cp"],
                req_craftsmanship=r["req_craftsmanship"],
                req_control=r["req_control"],
                meal=r["meal"],
                potion=r["potion"],
                best_itemized_cp=r["itemized_highest_cp"],
                separate_specialist_cp=max(alt, default=None),
                **bound(r, pools[job, lv]),
            )
        )
    return dict(
        revision=TABLE["revision"],
        sheets={k: CSV[k] for k in ("Item", "BaseParam", "ItemLevel", "Materia", "MateriaGrade")},
        items=len(items),
        slots=list(SLOTS),
        rules="no specialist, reference consumables, allow duplicate rings and skipped sockets",
        checks=checks,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_dir", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.csv_dir)
    save(args.out, result, frozen=True)
    print(len(result["checks"]), "equipment shortfalls checked")
