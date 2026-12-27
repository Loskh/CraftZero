"""Evaluate all supplied models on identical Rust contexts and environment streams."""

import json
import os
import shutil
import subprocess
from collections import defaultdict
from dataclasses import asdict
from itertools import groupby
from pathlib import Path

import numpy as np

from craftzero.sim.conditions import VERSION
from craftzero.v4.panels import panel as historical_panel
from craftzero.v4.sampling import context, read_cases, verify_case

from .artifacts import digest, load, save, sha, version


def benchmark_case(row, c):
    return dict(
        row,
        ctx=asdict(c),
        ratio=c.target_quality / c.recipe.quality,
        env_force_normal=c.recipe.force_normal,
        env_condition_probs=c.recipe.condition_probs,
    )


def cases_for(panel, scenarios):
    if panel == "val_7x":
        return load("data/val7x_cases.json")
    if panel == "test_hard":
        return load("data/benchmarks/test_hard_v1.json")
    if panel == "history":
        specs = historical_panel("history")
        rows = [dict(label=x.label, axis=x.axis, rid=x.rid, miracle=x.miracle) for x in specs]
        contexts = [x.contexts()[0] for x in specs]
    else:
        if panel not in ("val", "test", "val_eye", "test_eye") or not scenarios:
            raise ValueError(
                "Use val_7x, history, test_hard or a frozen val/test[_eye] panel with --scenarios"
            )
        folder = Path(scenarios)
        (rows,) = read_cases(folder, panel)
        for x in rows:
            verify_case(x)
        contexts = [context(x) for x in rows]
    return [benchmark_case(row, c) for row, c in zip(rows, contexts, strict=True)]


def ratio(a, b):
    return a / b if b else None


def measures(case, rows):
    completed = [r for r in rows if not r["bust"]]
    hits = [r for r in rows if r["success"]]
    times = [t for r in rows for t in r["latencies_ms"]]
    n = len(rows)
    max_q = case["ctx"]["recipe"]["quality"]
    tiers = {k: q for k, q in case.get("tiers", {}).items() if k.startswith("tier")}
    downs = {
        k: sum(
            not r["success"]
            and r["quality"] >= q
            and not any(r["quality"] >= v > q for v in tiers.values())
            for r in completed
        )
        for k, q in tiers.items()
        if q < case["ctx"]["target_quality"]
    }
    return dict(
        games=n,
        success=len(hits),
        completed=len(completed),
        bust=n - len(completed),
        full=sum(r["quality"] >= max_q for r in completed),
        guaranteed=sum(r["guaranteed"] for r in rows),
        lost=sum(r["lost_guar"] for r in rows),
        completed_steps=sum(r["steps"] for r in completed),
        hit_steps=sum(r["steps"] for r in hits),
        searches=sum(r["searches"] for r in rows),
        simulations=sum(r["sims_executed"] for r in rows),
        latency_ms=sum(times),
        actions=len(times),
        drop_tier1=downs.get("tier1", 0),
        drop_tier2=downs.get("tier2", 0),
    )


def tags(c, panel):
    if panel == "test_hard":
        return [c["outfit"]]
    axis = c["axis"]
    if panel == "val_7x":
        return ["historical", axis]
    if "grade" not in c or axis == "eye":
        return [axis]
    labels = [
        axis,
        c["goal"],
        c["band"],
        c["gear_type"],
        c["food"],
        "cap_player" if c["stats"]["level"] == 100 else "leveling_player",
    ]
    if c["expert"]:
        labels.append("expert_recipe")
    if c["cosmic"]:
        labels.append("cosmic_recipe")
    if c["gear_type"] in {"mixed", "scrip", "safe_slots", "unmelded", "leveling"}:
        labels.append("no_overmeld")
    if axis == "unseen":
        labels.append(c["grade"])
        if c["grade"] in ("low", "normal"):
            labels.append("primary")
    return set(labels)


def aggregate(cases, metrics, hits, group_name):
    # Average goals within recipe, then recipes. For val_7x the three axes are equally weighted.
    grouped = defaultdict(list)
    for c in cases:
        key = c["axis"] if group_name == "historical" else c.get("group", str(c["rid"]))
        grouped[key].append(hits[c["label"]])
    per_seed = np.mean([np.mean(v, axis=0) for v in grouped.values()], axis=0)
    totals = {k: sum(metrics[c["label"]][k] for c in cases) for k in next(iter(metrics.values()))}
    return dict(
        cases=len(cases), **totals, macro=float(np.mean(per_seed)), **rates(totals)
    ), per_seed


def rates(t):
    return dict(
        success_rate=t["success"] / t["games"],
        bust_rate=t["bust"] / t["games"],
        full_rate=t["full"] / t["games"],
        lost_rate=ratio(t["lost"], t["guaranteed"]),
        mean_completed_steps=ratio(t["completed_steps"], t["completed"]),
        mean_hit_steps=ratio(t["hit_steps"], t["success"]),
        ms_per_action=ratio(t["latency_ms"], t["actions"]),
    )


def paired(a, b):
    delta = a - b
    # Resample paired environment seeds, preserving dependence across gear and goals.
    ci = None
    if len(delta) > 1:
        draws = np.random.default_rng(2026).choice(delta, size=(2000, len(delta)), replace=True)
        ci = np.quantile(draws.mean(axis=1), [0.025, 0.975]).tolist()
    return dict(delta=float(delta.mean()), ci95=ci)


def summarize(panel, cases, files, seeds, sims):
    result = []
    detail = []
    by_label = {x["label"]: x for x in cases}
    sections = defaultdict(list)
    for c in cases:
        for name in tags(c, panel):
            sections[name].append(c)
    section_names = list(sections) if panel == "test_hard" else sorted(sections)
    reference = {}
    for i, (model, path) in enumerate(files):
        metrics = {0: {}, sims: {}}
        hits = {0: {}, sims: {}}
        with path.open() as stream:
            for (label, budget), items in groupby(
                map(json.loads, stream), lambda r: (r["label"], r["budget"])
            ):
                rows = [item["result"] for item in items]
                if label in metrics[budget] or [r["seed"] for r in rows] != list(range(seeds)):
                    raise ValueError("Duplicate or missing paired seed")
                c = by_label[label]
                summary = metrics[budget][label] = measures(c, rows)
                hit = hits[budget][label] = np.array([r["success"] for r in rows], dtype=float)
                key = (budget, label)
                if not i:
                    reference[key] = hit
                detail.append(
                    dict(
                        model=model,
                        label=label,
                        axis=c["axis"],
                        rid=c["rid"],
                        goal=c.get("goal"),
                        **(
                            {"outfit": c["outfit"]}
                            if panel == "test_hard"
                            else {"grade": c.get("grade")}
                        ),
                        budget=budget,
                        method="serve" if budget else "net",
                        target_quality=c["ctx"]["target_quality"],
                        **summary,
                        **rates(summary),
                        **(paired(hit, reference[key]) if i else {}),
                    )
                )
        for budget in (0, sims):
            if metrics[budget].keys() != by_label.keys():
                raise ValueError("Incomplete Rust evaluation")
            for name in section_names:
                summary, vec = aggregate(sections[name], metrics[budget], hits[budget], name)
                key = (budget, "section", name)
                if not i:
                    reference[key] = vec
                result.append(
                    dict(
                        model=model,
                        method="serve" if budget else "net",
                        budget=budget,
                        section=name,
                        **summary,
                        **(paired(vec, reference[key]) if i else {}),
                    )
                )
    return result, detail


def run_benchmark(exe, model, cases, path, seeds, sims, threads):
    """Keep a verified result per case so a long run can resume between recipes."""
    if path.is_file():
        return
    cache = path.parent / (path.stem + "-parts")
    cache.mkdir(exist_ok=True)
    assembled = path.with_suffix(".tmp")
    with assembled.open("wb") as stream:
        for idx, case in enumerate(cases):
            part = cache / f"{idx:04d}.jsonl"
            marker = part.with_suffix(".sha256")
            if marker.exists():
                if sha(part) != load(marker):
                    raise ValueError(f"Damaged evaluation shard {part}")
            else:
                print(f"{model} [{idx + 1}/{len(cases)}] {case['label']}", flush=True)
                spec = cache / "case.json"
                save(spec, [case])
                subprocess.run(
                    [
                        str(exe),
                        "val7x",
                        "--model",
                        str(model),
                        "--cases",
                        str(spec),
                        "--seeds",
                        str(seeds),
                        "--sims",
                        f"0,{sims}",
                        "--threads",
                        str(threads),
                        "--jsonl",
                        str(part),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                save(marker, sha(part))
            with part.open("rb") as src:
                shutil.copyfileobj(src, stream)
    assembled.replace(path)


def evaluate(
    out, models, panel="val_7x", scenarios=None, sims=512, seeds=None, threads=1, limit=None
):
    from craftzero.v4.export_weights import export_checkpoint

    from .reports import report

    if seeds is None:
        seeds = 64 if panel.startswith("val") and panel != "val_7x" else 300
    if (
        not isinstance(models, list)
        or not models
        or threads < 0
        or sims <= 0
        or seeds < 1
        or (limit is not None and limit < 1)
    ):
        raise ValueError("Expected models and positive evaluation budgets")
    models = list(map(str, models))
    cases = cases_for(panel, scenarios)[:limit]
    exe = Path("inference/target/release") / (
        "craftzero-bench.exe" if os.name == "nt" else "craftzero-bench"
    )
    cfg = dict(
        panel=panel,
        sims=sims,
        seeds=seeds,
        limited=limit is not None,
        threads=threads,
        version=version(),
        benchmark=sha(exe),
        models=[dict(path=m, sha=sha(m)) for m in models],
        cases=digest(cases),
    )
    save(out / "config.json", cfg, frozen=True)
    save(out / "cases.json", cases, frozen=True)
    files = []
    for i, name in enumerate(models):
        model = Path(name)
        if model.suffix == ".pt":
            model = out / f"model-{i}.safetensors"
            export_checkpoint(Path(name), model, rules_version=VERSION)
        path = out / f"model-{i}.jsonl"
        files.append((name, path))
        run_benchmark(exe, model, cases, path, seeds, sims, threads)
    save(out / "results.json", {path.name: sha(path) for _, path in files}, frozen=True)
    summary, detail = summarize(panel, cases, files, seeds, sims)
    save(out / "evaluation.json", dict(config=cfg, summary=summary, cases=detail))
    report(out, [out])
