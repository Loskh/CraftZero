"""Per-group paired estimates. Regression cases never enter validation aggregates."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict

import numpy as np

from craftzero.v4.panels import ROOT, SEED


def load_runs(names):
    for name in names:
        for f in sorted((ROOT / name).glob("*.json.gz")):
            with gzip.open(f, "rt") as stream:
                d = json.load(stream)
            suffix = f.stem.split("_", 1)[1].rsplit("_", 1)[0]
            d["key"] = suffix
            d["case_id"] = f.name.split("_", 1)[0]
            yield d


def merge_runs(records):
    """Reconcile evidence without consulting outcomes, and append disjoint seed ranges."""
    by_case = {}
    checkpoints = {}
    combined = {}
    for d in records:
        name = d["case_id"]
        if d.get("sha256") and checkpoints.setdefault(d["key"], d["sha256"]) != d["sha256"]:
            raise ValueError(f"checkpoint mismatch for {d['key']}")
        first = by_case.setdefault(name, d)
        if any(d[k] != first[k] for k in ("case", "ctx", "environment", "group", "mechanism")):
            raise ValueError(f"case mismatch for {name}")

        def strength(proof):
            return (
                proof["guarantee"],
                proof["white"],
                proof.get("margin", -1),
                tuple(proof["actions"]),
                str(proof["status"]),
            )

        if strength(d["proof"]) > strength(first["proof"]):
            by_case[name] = d
        key = name, d["method"], d["key"]
        if key not in combined:
            combined[key] = dict(d, rows=[], batches=[], seeds=set())
        item = combined[key]
        if d["budget"] != item["budget"]:
            raise ValueError(f"budget mismatch for {key}")
        for r in d["rows"]:
            if r["seed"] in item["seeds"]:
                raise ValueError(f"duplicate seed in {key}")
            item["seeds"].add(r["seed"])
            item["rows"].append(r)
        item["batches"].append(d["ms"])
    for d in combined.values():
        d["proof"] = by_case[d["case_id"]]["proof"]
        d["ms"] = np.median(d.pop("batches"), axis=0).tolist()
        del d["seeds"]
        yield d


def stats(items):
    grouped = defaultdict(list)
    for d in items:
        grouped[tuple(d["group"])].append(d)

    def avg(k):
        return [
            np.mean([np.mean([r[k] for r in d["rows"]]) for d in ds]) for ds in grouped.values()
        ]

    groups = avg("sr")
    all_rows = [r for d in items for r in d["rows"]]
    durations = [r["steps"] for r in all_rows if not r["bust"]]
    return dict(
        groups=len(groups),
        games=len(all_rows),
        failures=dict(Counter(r["failure"] for r in all_rows if not r["sr"])),
        lost_guarantees=sum(
            1 - r["sr"] for d in items if d["proof"]["guarantee"] for r in d["rows"]
        ),
        guaranteed_games=sum(len(d["rows"]) for d in items if d["proof"]["guarantee"]),
        macro=float(np.mean(groups)),
        worst=float(min(groups)),
        p10=float(np.percentile(groups, 10)),
        bust=float(np.mean(avg("bust"))),
        micro=float(np.mean([r["sr"] for r in all_rows])),
        quality=float(np.mean(avg("quality"))),
        q10=float(np.percentile([r["quality"] for r in all_rows], 10)),
        steps=float(np.mean(durations)) if durations else None,
        active=float(np.mean(avg("active"))),
        median_case_ms=np.median([d["ms"] for d in items], axis=0).tolist(),
    )


def paired(left, right, metric="sr"):
    ref = {d["case_id"]: d for d in right}
    groups = defaultdict(list)
    for d in left:
        if d["case_id"] not in ref:
            continue
        b = ref[d["case_id"]]
        assert d["budget"] == b["budget"] and d["case"] == b["case"]
        baseline = {r["seed"]: r[metric] for r in b["rows"]}
        diff = [r[metric] - baseline[r["seed"]] for r in d["rows"] if r["seed"] in baseline]
        if diff:
            groups[tuple(d["group"])].append(diff)
    if not groups:
        return None
    rng = np.random.default_rng(SEED)
    means = np.array([np.mean([np.mean(x) for x in g]) for g in groups.values()])
    if len(means) == 1:
        diffs = next(iter(groups.values()))
        samples = np.mean([rng.choice(x, size=(3000, len(x))).mean(axis=1) for x in diffs], axis=0)
    else:
        samples = rng.choice(means, size=(5000, len(means))).mean(axis=1)
    return dict(
        groups=len(means),
        pairs=sum(len(x) for g in groups.values() for x in g),
        delta=float(means.mean()),
        ci=np.percentile(samples, [2.5, 97.5]).tolist(),
    )


def selected(records, seeds=None, models=None, axis=None, ids=None):
    """Keep a common prefix from all named policies. Latency reflects full batches."""
    required = set(range(SEED, SEED + seeds)) if seeds is not None else None
    if seeds is not None and seeds < 1:
        raise ValueError("Need a positive number of seeds")
    seen = defaultdict(set)
    versions = set()
    budgets = {}
    recipe_ids = defaultdict(set)
    for d in records:
        if models and d["key"] not in models or axis and d["case"]["axis"] != axis:
            continue
        if ids:
            if d["case"]["rid"] not in ids:
                continue
            recipe_ids[d["method"]].add(d["case"]["rid"])
        if budgets.setdefault(d["method"], d["budget"]) != d["budget"]:
            raise ValueError("Inconsistent search budgets")
        if required is not None:
            rows = [r for r in d["rows"] if r["seed"] in required]
            if {r["seed"] for r in rows} != required:
                raise ValueError(f"Incomplete seed range for {d['case_id']} {d['key']}")
            d = dict(d, rows=rows)
        versions.add(d.get("rules"))
        seen[d["method"], d["case_id"]].add(d["key"])
        yield d
    if len(versions) > 1:
        raise ValueError("Inconsistent rule versions")
    if ids and any(found != set(ids) for found in recipe_ids.values()):
        raise ValueError("Missing requested recipes")
    if not seen:
        raise ValueError("No matching data")
    if models:
        for (method, case), keys in seen.items():
            expected = {"solver"} if method == "mpc" else set(models) - {"solver"}
            if keys != expected:
                raise ValueError(f"Incomplete {method} panel for {case}: {keys ^ expected}")


def cross_search(records, policies, ids=None):
    """Pair distinct search algorithms on a common, explicit set of scenarios."""
    seen = set()
    budgets = set()
    for d in records:
        key = d["method"] + "@" + d["key"]
        rid = d["case"]["rid"]
        if key not in policies or (ids and rid not in ids):
            continue
        seen.add(rid)
        budgets.add(d["budget"])
        if not d["budget"] or len(budgets) > 1:
            raise ValueError("Need the same positive search budget")
        yield dict(d, method="search", key=key)
    if ids and set(ids) != seen:
        raise ValueError("Missing requested recipes")


def report(
    names,
    out=None,
    reference="v2",
    frozen=None,
    seeds=None,
    models=None,
    axis=None,
    policies=None,
    ids=None,
):
    by = defaultdict(list)
    detail = []
    proofs = {}
    losses = []
    merged = merge_runs(load_runs(names))
    if policies:
        if models or reference not in policies or not ids or axis:
            raise ValueError(
                "Provide --reference method@model and explicit --ids for cross-search comparisons"
            )
        merged = cross_search(merged, policies, ids)
    records = list(selected(merged, seeds, policies or models, axis, ids))
    filters = dict(seeds=seeds, models=models, axis=axis, policies=policies, ids=ids)
    if frozen:
        checks = json.loads((ROOT / frozen / "checks.json").read_text())
        for d in records:
            row = checks.get(d["case_id"])
            if row is None:
                continue
            if (
                row["ctx"] != d["ctx"]
                or row["case"] != d["case"]
                or row["environment"] != d["environment"]
            ):
                raise ValueError("Frozen certificate scenario mismatch")
            d["proof"] = row["proof"]
    refs = {(d["case_id"], d["method"]): d for d in records if d["key"] == reference}
    for d in records:
        proofs[d["case_id"]] = d["proof"]
        if d["proof"]["guarantee"]:
            for r in d["rows"]:
                if not r["sr"]:
                    n = next(
                        (
                            j
                            for j, (a, t) in enumerate(
                                zip(d["proof"]["actions"], r["trace"], strict=False)
                            )
                            if a != t[0]
                        ),
                        None,
                    )
                    losses.append([d["case_id"], d["method"], d["key"], r["seed"], r["failure"], n])
        ref = refs.get((d["case_id"], d["method"]))
        diff = paired([d], [ref]) if ref and ref is not d else None
        x = d["case"]
        axis = x["axis"]
        if axis == "history":
            axis = d["case_id"]
        elif x["actual"] in ("white", "low"):
            axis += f"-{x['actual']}-{x['known']}"
        by[d["method"], axis, d["key"]].append(d)
        detail.append(
            dict(
                model=d["key"],
                method=d["method"],
                axis=axis,
                scenario=d["case_id"],
                ref=reference,
                pairs=diff["pairs"] if diff else None,
                delta=diff["delta"] if diff else None,
                lower=diff["ci"][0] if diff else None,
                upper=diff["ci"][1] if diff else None,
                mechanism=d["mechanism"],
                difficulty=d["proof"]["difficulty"],
                specialist=x["stats"]["specialist"],
                white=d["proof"]["white"],
                guarantee=d["proof"]["guarantee"],
                **stats([d]),
            )
        )
    summary = {}
    for (method, axis, k), items in sorted(by.items()):
        name = f"{method}/{axis}/{k}"
        row = stats(items)
        if k != reference:
            baseline = by.get((method, axis, reference), [])
            row["vs_" + reference] = paired(items, baseline)
            row["bust_vs_" + reference] = paired(items, baseline, "bust")
        row["strata"] = {}
        for dim in (
            "mechanism",
            "difficulty",
            "specialist",
            "guarantee",
            "white",
            "mechanism_difficulty",
        ):
            subsets = defaultdict(list)
            for d in items:
                if dim == "mechanism_difficulty":
                    value = d["mechanism"] + "/" + d["proof"]["difficulty"]
                elif dim == "specialist":
                    value = d["case"]["stats"]["specialist"]
                else:
                    value = d[dim] if dim in d else d["proof"][dim]
                subsets[str(value)].append(d)
            row["strata"][dim] = {k2: stats(v) for k2, v in subsets.items()}
        summary[name] = row
        print(
            name,
            row["groups"],
            row["games"],
            " ".join(f"{100 * row[v]:.2f}" for v in ["macro", "bust", "worst", "p10"]),
        )
    if detail:
        folder = ROOT / (out or names[-1])
        if out:
            folder.mkdir(parents=True, exist_ok=False)
        (folder / "evidence.json").write_text(json.dumps(proofs, indent=2))
        (folder / "inputs.json").write_text(
            json.dumps(dict(names=names, reference=reference, frozen=frozen, **filters))
        )
        with (folder / "losses.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                ["case", "method", "model", "seed", "failure", "first_divergence_zero_based"]
            )
            w.writerows(losses)
        (folder / "summary.json").write_text(json.dumps(summary, indent=2))
        with (folder / "cases.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(detail[0]))
            w.writeheader()
            w.writerows(detail)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument("--out")
    p.add_argument("--reference", default="v2")
    p.add_argument("--frozen")
    p.add_argument("--seeds", type=int, help="require the same first N seeds for each policy")
    p.add_argument("--models", nargs="+")
    p.add_argument("--axis")
    p.add_argument("--policies", nargs="+", help="Explicit search method@checkpoint pairs")
    p.add_argument("--ids", type=int, nargs="+")
    report(**vars(p.parse_args()))
