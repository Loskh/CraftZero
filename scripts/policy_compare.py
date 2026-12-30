"""Recheck frozen single-model shards and compute paired reports, without ranking models."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from craftzero.pipeline.artifacts import digest, load, save, sha
from craftzero.pipeline.evaluation import (
    aggregate,
    cases_for,
    era_details,
    measures,
    paired,
    panel_sections,
    rates,
)


def intervals(samples):
    if len(samples) < 2 or not np.isfinite(samples).all():
        return None, None
    return tuple(np.quantile(samples, (0.025, 0.975)).tolist())


def bootstrap_steps(counts, draws):
    """Resample common seed IDs. The denominator can differ for each model."""
    sums = np.stack(counts).sum(axis=0)
    result = {}
    for i, name in [(0, "completed_steps"), (2, "hit_steps")]:
        num = sums[:, i][draws].sum(axis=1)
        den = sums[:, i + 1][draws].sum(axis=1)
        result[name] = np.divide(num, den, out=np.full(num.shape, np.nan), where=den != 0)
    return result


def read_shard(root, idx, case, seeds, budgets):
    base = root / f"{idx:04d}"
    marker = load(base.with_suffix(".json"))
    path = base.with_suffix(".jsonl")
    if (
        marker["index"] != idx
        or marker["case"] != digest(case)
        or digest(load(base.with_suffix(".case"))) != digest([case])
        or sha(path) != marker["result"]
    ):
        raise ValueError(f"Shard identity mismatch at {base}")
    rows = {k: [] for k in budgets}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            k = row["budget"]
            r = row["result"]
            if k not in rows or row["label"] != case["label"] or r["seed"] != len(rows[k]):
                raise ValueError(f"Wrong case, budget or seed at {base}")
            hit = not r["bust"] and r["quality"] >= case["ctx"]["target_quality"]
            if (
                r["success"] != hit
                or r["lost_guar"] != (r["guaranteed"] and not hit)
                or not 0 <= r["steps"] <= case["ctx"]["max_steps"]
                or r["searches"] < 0
                or not 0 <= r["sims_executed"] <= k * r["searches"]
                or (k == 0 and r["searches"] != 0)
            ):
                raise ValueError(f"Inconsistent game at {base} seed {r['seed']}")
            rows[k].append(r)
    if not all(len(seq) == seeds for seq in rows.values()):
        raise ValueError(f"Incomplete paired seed coverage at {base}")
    return marker, rows


def write_csv(out, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compare(panel, cases, runs, out):
    summaries, detail, timings = [], [], []
    reference, ref_steps = {}, {}
    if not cases or len({c["label"] for c in cases}) != len(cases):
        raise ValueError("Expected nonempty cases with unique labels")
    sections = panel_sections(cases, panel, full_test=True)
    cfg = runs[0][2]
    limit = cfg.get("max_steps", 80)
    if limit not in (80, 128) or any(c["ctx"]["max_steps"] != limit for c in cases):
        raise ValueError("Wrong comparison step limit")
    if "runtime" in cfg and digest(cfg["runtime"]) != cfg["measurement"]:
        raise ValueError("Unverified runtime")
    n = cfg["seeds"]
    budgets = cfg["budgets"]
    if n < 2 or len(budgets) != 2 or budgets[0] != 0 or budgets[1] <= 0:
        raise ValueError("Expected paired net and search runs with at least two seeds")
    draws = np.random.default_rng(2026).integers(n, size=(2000, n))
    for j, (label, root, meta) in enumerate(runs):
        if meta["panels"][panel] != dict(count=len(cases), sha=digest(cases)):
            raise ValueError("Panel fingerprint mismatch")
        if meta.get("max_steps", 80) != limit or any(
            meta.get(k) != cfg.get(k)
            for k in ("bench", "threads", "budgets", "seeds", "runner", "measurement", "runtime")
        ):
            raise ValueError("Cannot mix different evaluation configurations")
        metrics = {k: {} for k in budgets}
        hits = {k: {} for k in budgets}
        counts = {k: {} for k in budgets}
        marks = []
        for idx, c in enumerate(cases):
            mark, data = read_shard(root / panel, idx, c, n, budgets)
            if "runtime" in meta and mark.get("config") != digest(meta):
                raise ValueError("Mismatched runtime per shard")
            marks.append(mark)
            name = c["label"]
            for k, rows in data.items():
                items = metrics[k][name] = measures(c, rows)
                vec = hits[k][name] = np.array([r["success"] for r in rows], dtype=float)
                steps = np.array([r["steps"] for r in rows])
                done = np.array([not r["bust"] for r in rows])
                counts[k][name] = np.stack((done * steps, done, vec * steps, vec), axis=1)
                row = dict(
                    model=label,
                    label=name,
                    rid=c["rid"],
                    group=c.get("group"),
                    axis=c["axis"],
                    grade=c.get("outfit", c.get("grade")),
                    goal=c.get("goal"),
                    target=c["ctx"]["target_quality"],
                    budget=k,
                    **era_details(c),
                    **items,
                    **rates(items),
                )
                key = ("case", k, name)
                if j:
                    row["delta"] = float((vec - reference[key]).mean())
                    row["delta_lo"], row["delta_hi"] = intervals(
                        (vec - reference[key])[draws].mean(1)
                    )
                    row["only_candidate"] = int((vec > reference[key]).sum())
                    row["only_reference"] = int((vec < reference[key]).sum())
                else:
                    reference[key] = vec
                detail.append(row)
        timings.append(
            dict(
                name=label,
                sha=meta["model"],
                seconds=sum(x["seconds"] for x in marks),
                peak_rss=max(x["peak_rss"] for x in marks),
                shards=[x["result"] for x in marks],
            )
        )
        net = {}
        for k in budgets:
            for sec, rows in sections.items():
                summary, vec = aggregate(rows, metrics[k], hits[k], sec)
                row = dict(model=label, budget=k, section=sec, **summary)
                row["lo95"], row["hi95"] = intervals(vec[draws].mean(1))
                key = ("group", k, sec)
                # A second paired estimate gives every game equal weight.
                # Use the same environment draws, including across target tiers.
                pooled = np.mean([hits[k][c["label"]] for c in rows], axis=0)
                row["pooled_lo95"], row["pooled_hi95"] = intervals(pooled[draws].mean(1))
                if j:
                    diff = paired(vec, reference[key])
                    row["delta"] = diff["delta"]
                    row["delta_lo"], row["delta_hi"] = diff["ci95"]
                    micro = paired(pooled, reference[key, "pooled"])
                    row["pooled_delta"] = micro["delta"]
                    row["pooled_delta_lo"], row["pooled_delta_hi"] = micro["ci95"]
                else:
                    reference[key] = vec
                    reference[key, "pooled"] = pooled
                step_stats = bootstrap_steps([counts[k][r["label"]] for r in rows], draws)
                for title, sampled in step_stats.items():
                    row[title + "_lo95"], row[title + "_hi95"] = intervals(sampled)
                    mean = row["mean_" + title]
                    if j:
                        ref_mean, ref_sampled = ref_steps[key, title]
                        row[title + "_delta"] = (
                            mean - ref_mean if mean is not None and ref_mean is not None else None
                        )
                        row[title + "_delta_lo95"], row[title + "_delta_hi95"] = intervals(
                            sampled - ref_sampled
                        )
                    else:
                        ref_steps[key, title] = mean, sampled
                if k == 0:
                    net[sec] = vec
                else:
                    gain = paired(vec, net[sec])
                    row["gain"] = gain["delta"]
                    row["gain_lo"], row["gain_hi"] = gain["ci95"]
                summaries.append(row)
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / f"{panel}-summary.csv", summaries)
    write_csv(out / f"{panel}-cases.csv", detail)
    save(
        out / f"{panel}.json",
        dict(
            panel=panel,
            cases=digest(cases),
            seeds=n,
            budgets=budgets,
            threads=cfg["threads"],
            bench=cfg["bench"],
            runner=cfg["runner"],
            **{k: cfg[k] for k in ("max_steps", "measurement", "runtime") if k in cfg},
            script=sha(__file__),
            models=timings,
            bootstrap=dict(seed=2026, draws=2000),
        ),
    )
    return summaries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", required=True, type=Path)
    p.add_argument("--labels", nargs="+")
    p.add_argument("--panels", nargs="+", required=True)
    p.add_argument("--scenarios", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    labels = a.labels or [root.name for root in a.runs]
    if len(set(labels)) != len(a.runs) or len(labels) != len(a.runs):
        p.error("Supply a unique label per run")
    runs = [
        (label, root, load(root / "frozen.json"))
        for label, root in zip(labels, a.runs, strict=True)
    ]
    for panel in a.panels:
        cases = cases_for(panel, a.scenarios, max_steps=runs[0][2].get("max_steps", 80))
        rows = compare(panel, cases, runs, a.out)
        for r in rows:
            if panel == "test_hard" or r["section"] in ("historical", "primary", "test_all", "eye"):
                print(
                    panel,
                    r["model"],
                    r["section"],
                    r["budget"],
                    f"{r['macro']:.4%}",
                    "bust",
                    r["bust"],
                    "lost",
                    r["lost"],
                )


if __name__ == "__main__":
    main()
