"""Paired environment effects within one checkpoint. Never mix historical cases into validation."""

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import asdict

from craftzero.v4.arena import cases
from craftzero.v4.panels import ROOT, panel
from craftzero.v4.report import load_runs, merge_runs, paired, selected, stats


def check(d, x):
    c, env = x.contexts()
    if (
        asdict(x) != d["case"]
        or json.loads(json.dumps(asdict(c))) != d["ctx"]
        or json.loads(json.dumps(asdict(env.recipe))) != d["environment"]
    ):
        raise ValueError(x.label)


def kind(x):
    if x.axis.startswith("resources-"):
        return x.axis
    if x.miracle != "off":
        return x.miracle + "-skill"
    if x.search == "fallback":
        return "blind_drought" if x.actual == "drought" else "blind_fallback"
    if x.actual == "drought":
        return "known_drought" if x.known else "uninformed_drought"
    return x.actual + ("-known" if x.known else "-hidden")


def tv_distance(p, q):
    return 0.5 * sum(abs(x - y) for x, y in zip(p, q, strict=True))


def measure(items):
    base = [a for a, b in items]
    # Validate contexts before aligning case identifiers for the seed join.
    changed = [dict(b, case=a["case"], case_id=a["case_id"]) for a, b in items]
    a, b = stats(base), stats(changed)
    diff = paired(changed, base)
    if not diff or diff["pairs"] != b["games"] or a["games"] != b["games"]:
        raise ValueError("Expected exactly matched seed sets")
    changed_actions = []
    for nominal, variant in items:
        traces = {r["seed"]: r.get("trace") for r in nominal["rows"]}
        for r in variant["rows"]:
            prev = traces[r["seed"]]
            if prev and r.get("trace"):
                changed_actions.append([t[0] for t in prev] != [t[0] for t in r["trace"]])
    return dict(
        groups=a["groups"],
        games=a["games"],
        nominal=a["macro"],
        variant=b["macro"],
        difference=diff["delta"],
        lower=diff["ci"][0],
        upper=diff["ci"][1],
        nominal_bust=a["bust"],
        variant_bust=b["bust"],
        nominal_steps=a["steps"],
        variant_steps=b["steps"],
        active=b["active"],
        worst=b["worst"],
        p10=b["p10"],
        trajectory_change=sum(changed_actions) / len(changed_actions) if changed_actions else None,
    )


def run(out, names, models, side, frozen, seeds):
    base_side = {
        "sensitivity": "history",
        "auto": "history",
        "stress": "val",
        "resources": "val",
        "accept_stress": "test",
        "shift": "val",
        "accept_shift": "test",
        "blind_val7x": "val_7x",
    }[side]
    nominal = {x.rid: x for x in panel(base_side)}
    variants = cases(side)
    known_drought_cases = {
        x.rid: x for x in variants if x.actual == "drought" and x.known and x.search == "base"
    }
    want = {x.label for x in variants} | {nominal[x.rid].label for x in variants}
    records = (
        d for d in merge_runs(load_runs(names)) if d["case_id"] in want and d["method"] == "serve"
    )
    table = {(d["case_id"], d["key"]): d for d in selected(records, seeds, models)}
    proofs = json.loads((ROOT / frozen / "checks.json").read_text()) if frozen else {}
    rows = []
    summary = defaultdict(list)
    for model in models:
        for x in variants:
            ref = nominal[x.rid]
            a = table[ref.label, model]
            b = table[x.label, model]
            check(a, ref)
            check(b, x)
            if a["budget"] != b["budget"] or a["sha256"] != b["sha256"]:
                raise ValueError("Expected fixed policy and budget")
            if x.search == "fallback" and x.actual == ref.actual and a[
                "environment"
            ] != b["environment"]:
                raise ValueError("Cannot change actual draws during search ablation")
            if not x.known and x.search == "base" and ref.actual == "base" and a["ctx"] != b["ctx"]:
                raise ValueError("Unknown distribution leaked into search")
            if (
                not x.known
                and x.search == "fallback"
                and b["ctx"]["recipe"]["condition_source"] != "teamcraft"
            ):
                raise ValueError("Calibrated prior leaked into fallback search")
            if (
                not x.known
                and x.actual == "drought"
                and b["ctx"]["recipe"]["condition_probs"] == b["environment"]["condition_probs"]
            ):
                raise ValueError("Drought distribution leaked into uninformed search")
            result = measure([(a, b)])
            proof = proofs[ref.label]["proof"] if frozen else a["proof"]
            if frozen and proofs[ref.label]["ctx"] != a["ctx"]:
                raise ValueError("wrong baseline certificate")
            tags = [f"{key}/{proof[key]}" for key in ("white", "guarantee", "difficulty")]
            tv = tv_distance(
                b["ctx"]["recipe"]["condition_probs"], b["environment"]["condition_probs"]
            )
            rows.append(
                dict(
                    model=model,
                    case=x.label,
                    axis=ref.axis,
                    mechanism=b["mechanism"],
                    change=kind(x),
                    tv_ctx_env=tv,
                    white=proof["white"],
                    guarantee=proof["guarantee"],
                    difficulty=proof["difficulty"],
                    **result,
                )
            )
            if base_side != "history":
                for tag in ["all", *tags, b["mechanism"], f"axis/{ref.axis}"]:
                    summary[model + "/" + kind(x) + "/" + tag].append((a, b))
            else:
                print(
                    x.label,
                    model,
                    *(
                        round(100 * result[k], 2)
                        for k in ("nominal", "variant", "difference", "lower", "upper")
                    ),
                )
            if not x.known and x.actual == "drought" and x.rid in known_drought_cases:
                kd_case = known_drought_cases[x.rid]
                kd = table[kd_case.label, model]
                check(kd, kd_case)
                if kd["environment"] != b["environment"]:
                    raise ValueError("Drought mismatch contrast requires identical environment")
                if kd["budget"] != b["budget"] or kd["sha256"] != b["sha256"]:
                    raise ValueError("Expected fixed policy and budget")
                mismatch_change = f"{kind(x)}_vs_known_drought"
                mismatch_result = measure([(kd, b)])
                rows.append(
                    dict(
                        model=model,
                        case=x.label,
                        axis=ref.axis,
                        mechanism=b["mechanism"],
                        change=mismatch_change,
                        tv_ctx_env=tv,
                        white=proof["white"],
                        guarantee=proof["guarantee"],
                        difficulty=proof["difficulty"],
                        **mismatch_result,
                    )
                )
                if base_side != "history":
                    for tag in ["all", *tags, b["mechanism"], f"axis/{ref.axis}"]:
                        summary[model + "/" + mismatch_change + "/" + tag].append((kd, b))
    metrics = {k: measure(v) for k, v in summary.items()}
    dest = ROOT / out
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "summary.json").write_text(json.dumps(metrics, indent=2))
    (dest / "inputs.json").write_text(
        json.dumps(dict(names=names, models=models, side=side, frozen=frozen, seeds=seeds))
    )
    with (dest / "effects.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for k, v in metrics.items():
        if k.endswith("/all"):
            print(
                k,
                v["games"],
                *(
                    round(100 * v[j], 2)
                    for j in ("nominal", "variant", "difference", "lower", "upper")
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("names", nargs="+")
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--side", default="stress")
    p.add_argument("--seeds", type=int, default=300)
    p.add_argument("--frozen")
    run(**vars(p.parse_args()))
