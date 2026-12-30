"""Report recipe gates and CP coverage without using policies, scores or training traces."""

import argparse
import csv
from pathlib import Path

from craftzero.pipeline import era_gear
from craftzero.pipeline.artifacts import load
from craftzero.pipeline.gear import options
from craftzero.v4.freeze import LOCK
from craftzero.v4.panels import catalog


def rows():
    anchors = load(LOCK)["anchors"]
    for rid, ref in sorted(era_gear.RECIPES.items(), key=lambda kv: (kv[1]["patch"], kv[0])):
        a = anchors[str(rid)]
        expected, _, key, _, meal, potion = era_gear.reference(rid)
        lv = expected.level
        gate = catalog().recipes[rid]
        legacy = options(rid, lv, "v1")
        builds = [
            row
            for row in era_gear.options(rid, lv)
            if row[1] != "era_bis" and not row[0].specialist
        ]
        # The old shortfall was measured against all V1 options, even specialist ones.
        # Keep V2 item totals separate from the benchmark's unsourced meld details.
        v1_cp = max((r[0].cp for r in legacy), default=None)
        best = max(builds, key=lambda r: (r[0].cp, r[0].control, r[0].craftsmanship), default=None)
        if a["profile"] != key or a["target"] != ref["target"] or a["level"] != lv:
            raise ValueError(f"Wrong reference at {rid}")
        yield dict(
            patch=ref["patch"],
            reference=ref["key"],
            rid=rid,
            job=catalog().recipes[rid].job_id,
            level=lv,
            expert=a["expert"],
            group=a["group"],
            panel=a["panel"],
            label=a["label"],
            v1_side=a["v1_side"],
            v1_train_group=a["v1_train_group"],
            quality=a["target"],
            goal=a["goal"],
            reference_profile=key,
            req_craftsmanship=gate.req_craftsmanship,
            req_control=gate.req_control,
            craftsmanship=expected.craftsmanship,
            control=expected.control,
            cp=expected.cp,
            meal=meal,
            potion=potion,
            v1_options=len(legacy),
            v1_highest_cp=v1_cp,
            v1_cp_shortfall=expected.cp - v1_cp if v1_cp is not None else None,
            **(
                dict(
                    itemized_options=len(builds),
                    itemized_highest_cp=best[0].cp if best else None,
                    itemized_cp_gap=expected.cp - best[0].cp if best else None,
                    itemized_craftsmanship=best[0].craftsmanship if best else None,
                    itemized_control=best[0].control if best else None,
                    itemized_profile=best[2] if best else None,
                    itemized_meal=best[4] if best else None,
                    itemized_potion=best[5] if best else None,
                    itemized_matches_or_exceeds_all=any(
                        s.craftsmanship >= expected.craftsmanship
                        and s.control >= expected.control
                        and s.cp >= expected.cp
                        for s, *_ in builds
                    ),
                )
                if lv < 100
                else {}
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    records = list(rows())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(len(records), "reference configurations")
