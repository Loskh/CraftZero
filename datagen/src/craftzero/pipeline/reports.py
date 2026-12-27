"""Objective, machine-readable and human-readable run reports."""

import csv

from .artifacts import load, save


def write_table(folder, name, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (folder / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def report(folder, inputs):
    folder.mkdir(parents=True, exist_ok=True)
    tables = {}
    metadata = {}
    for directory in inputs:
        if not directory.is_dir():
            raise ValueError(f"Missing report input {directory}")
        name = str(directory)
        metadata[name] = {}

        def append(table, row, name=name):
            tables.setdefault(table, []).append(dict(run=name, **row))

        if (directory / "manifest.json").exists():
            meta = load(directory / "manifest.json")
            metadata[name]["manifest"] = meta
            for k, v in meta.get("training", {}).items():
                for item, n in v.items():
                    append("distribution", dict(field=k, value=item, count=n))
            for k in ("missing_tiers", "completion_only", "shifted", "specialist"):
                if k in meta:
                    append("distribution", dict(field=k, value="total", count=meta[k]))
            for item, n in meta.get("unavailable_gear", {}).items():
                append("distribution", dict(field="unavailable_gear", value=item, count=n))
            for side, v in meta.get("summary", {}).items():
                append(
                    "generation",
                    dict(
                        side=side,
                        hit_rate=v["hit"] / v["games"],
                        bust_rate=v["bust"] / v["games"],
                        **v,
                    ),
                )
            if "counts" in meta:
                append("mix", meta["counts"])
        if (directory / "config.json").exists():
            metadata[name]["config"] = load(directory / "config.json")
        if (directory / "metrics.json").exists():
            for x in load(directory / "metrics.json")["history"]:
                append("training", x)
        if (directory / "evaluation.json").exists():
            record = load(directory / "evaluation.json")
            for k in ["summary", "cases"]:
                for x in record[k]:
                    append(k, x)
        if not metadata[name]:
            raise ValueError(f"No report data in {directory}")
    save(folder / "report.json", dict(inputs=metadata, tables=tables))
    lines = ["# CraftZero", ""]
    for run, item in metadata.items():
        cfg = item.get("config", {})
        if "panel" in cfg:
            scope = "limited sample" if cfg["limited"] else "full panel"
            lines.extend(
                [
                    f"**{run}** · {cfg['panel']} · {scope} · {cfg['seeds']} seeds · {cfg['sims']} simulations",
                    "",
                ]
            )
    for table, rows in tables.items():
        write_table(folder, table, rows)
        if table == "cases":
            continue
        lines.extend([f"## {table}", ""])
        if table == "summary":
            lines.extend(
                [
                    "Paired differences use the first supplied model as reference. Intervals resample paired seeds.",
                    "",
                ]
            )
        columns = {
            "summary": "run model method budget section games macro full_rate bust lost guaranteed mean_completed_steps mean_hit_steps delta ci95",
            "training": "run epoch loss ce agreement ece brier step_mae quality_mae",
        }.get(table)
        keys = columns.split() if columns else list(rows[0])
        lines += ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
        for row in rows:

            def cell(k, row=row):
                val = row.get(k)
                if val is None:
                    return "—"
                return f"{val:.5f}" if isinstance(val, float) else str(val).replace("|", "\\|")

            lines.append("| " + " | ".join(map(cell, keys)) + " |")
        lines.append("")
    (folder / "report.md").write_text("\n".join(lines), encoding="utf-8")
