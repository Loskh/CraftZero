"""Read-only paired 4-panel comparison across engines on identical frozen panels and seeds.

Reuses policy_compare.read_shard & craftzero.pipeline.evaluation verbatim (exact SHA,
per-game invariant checks, group-macro & pooled rates, and 2000-draw seed=2026 bootstrap),
allowing cross-engine system comparison (e.g., bench04 vs bench07-v6 vs bench08-v8tf).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for rel in ("datagen/src", "training/src", "scripts"):
    p = str(ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

from craftzero.pipeline.artifacts import digest, load
from craftzero.pipeline.evaluation import (
    aggregate,
    cases_for,
    measures,
    paired,
    panel_sections,
)
from policy_compare import intervals, read_shard


def analyze_panel(panel, scen_dir, run_specs):
    cases = cases_for(panel, scen_dir, max_steps=128)
    sections = panel_sections(cases, panel, full_test=True)
    if panel == "test":
        sections["expert_recipe=0"] = [c for c in cases if not c["expert"]]
        sections["expert_recipe=1"] = [c for c in cases if c["expert"]]
        sections["use_delineations=0"] = [
            c for c in cases if not (c["stats"]["specialist"] and int(c["stats"]["delineations"]) > 0)
        ]
        sections["use_delineations=1"] = [
            c for c in cases if c["stats"]["specialist"] and int(c["stats"]["delineations"]) > 0
        ]
        sections["GoodOmen"] = [c for c in cases if c["ctx"]["recipe"]["condition_probs"][9] > 0]
        sections["lv<100"] = [c for c in cases if int(c["ctx"]["recipe"]["job_level"]) < 100]
        sections["lv==100"] = [c for c in cases if int(c["ctx"]["recipe"]["job_level"]) == 100]

    n = 300
    budgets = [0, 512]
    draws = np.random.default_rng(2026).integers(n, size=(2000, n))
    all_metrics, all_hits, all_extra, timings = {}, {}, {}, {}

    for label, root in run_specs:
        meta = load(root / "frozen.json")
        if meta["panels"][panel] != dict(count=len(cases), sha=digest(cases)):
            raise ValueError(f"panel sha mismatch {label} {panel}")
        if meta["seeds"] != n or meta["budgets"] != budgets or meta["max_steps"] != 128:
            raise ValueError(f"unexpected evaluation settings in {label} {panel}")
        all_metrics[label], all_hits[label], all_extra[label] = {0: {}, 512: {}}, {0: {}, 512: {}}, {0: {}, 512: {}}
        marks = []
        for idx, c in enumerate(cases):
            mark, data = read_shard(root / panel, idx, c, n, budgets)
            if mark.get("config") != digest(meta):
                raise ValueError(f"config mismatch {label} {panel} {idx}")
            marks.append(mark)
            cname = c["label"]
            for k in budgets:
                rows = data[k]
                all_metrics[label][k][cname] = measures(c, rows)
                all_hits[label][k][cname] = np.array([r["success"] for r in rows], dtype=float)
                all_extra[label][k][cname] = dict(
                    h128=sum(int((not r["success"]) and r["steps"] >= 128) for r in rows),
                )
        timings[label] = dict(
            bench=meta["bench"],
            model=meta["model"],
            seconds=round(sum(x["seconds"] for x in marks), 1),
            peak_rss_mb=round(max(x["peak_rss"] for x in marks) / (1024 * 1024), 1),
        )

    out = {"panel": panel, "cases": len(cases), "timings": timings, "sections": {}, "inversions": {}}
    for label, _ in run_specs:
        inv = []
        for c in cases:
            cn = c["label"]
            w0, w512 = all_hits[label][0][cn], all_hits[label][512][cn]
            if float(w512.mean()) < float(w0.mean()) - 1e-12:
                diff = w512 - w0
                lo, hi = intervals(diff[draws].mean(1))
                inv.append(
                    dict(
                        label=cn,
                        pure=round(float(w0.mean()) * 100, 3),
                        mcts512=round(float(w512.mean()) * 100, 3),
                        delta_pp=round(float(diff.mean()) * 100, 3),
                        ci_lo=round(lo * 100, 3),
                        ci_hi=round(hi * 100, 3),
                    )
                )
        inv.sort(key=lambda x: x["delta_pp"])
        out["inversions"][label] = dict(total=len(inv), stat_sig=sum(1 for x in inv if x["ci_hi"] < 0), worst10=inv[:10])

    cand_lbl = run_specs[-1][0]
    for sec_name, rows_sec in sections.items():
        if not rows_sec:
            continue
        sec_rec = {"n_cases": len(rows_sec), "models": {}}
        vecs, pooleds = {}, {}
        for label, _ in run_specs:
            sec_rec["models"][label] = {}
            for k in budgets:
                summary, vec = aggregate(rows_sec, all_metrics[label][k], all_hits[label][k], sec_name)
                pooled = np.mean([all_hits[label][k][c["label"]] for c in rows_sec], axis=0)
                vecs[(label, k)], pooleds[(label, k)] = vec, pooled
                ex_h128 = sum(all_extra[label][k][c["label"]]["h128"] for c in rows_sec)
                rec = dict(
                    macro=round(summary["macro"] * 100, 4),
                    pooled=round(summary["success_rate"] * 100, 4),
                    wins=int(summary["success"]),
                    games=int(summary["games"]),
                    bust=int(summary["bust"]),
                    lost=int(summary["lost"]),
                    h128=int(ex_h128),
                    lock_pct=round(summary["guaranteed"] / summary["games"] * 100, 2),
                    completed_steps=round(summary["mean_completed_steps"], 2) if summary["mean_completed_steps"] else None,
                    hit_steps=round(summary["mean_hit_steps"], 2) if summary["mean_hit_steps"] else None,
                    sims=round(summary["simulations"] / summary["games"], 1),
                    ms_per_act=round(summary["ms_per_action"], 3) if summary["ms_per_action"] else None,
                )
                if k == 512:
                    g = paired(vec, vecs[(label, 0)])
                    rec["gain_macro_pp"] = round(g["delta"] * 100, 4)
                    rec["gain_macro_ci"] = [round(x * 100, 4) for x in g["ci95"]]
                if label == cand_lbl:
                    for ref_lbl, _ in run_specs[:-1]:
                        dm = paired(vec, vecs[(ref_lbl, k)])
                        dp = paired(pooled, pooleds[(ref_lbl, k)])
                        rec[f"vs_{ref_lbl}_macro_pp"] = round(dm["delta"] * 100, 4)
                        rec[f"vs_{ref_lbl}_macro_ci"] = [round(x * 100, 4) for x in dm["ci95"]]
                        rec[f"vs_{ref_lbl}_pooled_pp"] = round(dp["delta"] * 100, 4)
                        rec[f"vs_{ref_lbl}_pooled_ci"] = [round(x * 100, 4) for x in dp["ci95"]]
                        rec[f"vs_{ref_lbl}_wins"] = int(
                            summary["success"] - sec_rec["models"][ref_lbl][str(k)]["wins"]
                        )
                sec_rec["models"][label][str(k)] = rec
        out["sections"][sec_name] = sec_rec
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", required=True, type=Path)
    p.add_argument("--labels", nargs="+", required=True)
    p.add_argument("--panels", nargs="+", default=["val_7x", "test_eye", "test_hard", "test"])
    p.add_argument("--scenarios", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if len(a.runs) != len(a.labels) or len(set(a.labels)) != len(a.labels):
        p.error("Provide one unique label per run directory")
    run_specs = list(zip(a.labels, a.runs, strict=True))
    a.out.mkdir(parents=True, exist_ok=True)
    full = {}
    cand = run_specs[-1][0]
    refs = [lbl for lbl, _ in run_specs[:-1]]
    for panel in a.panels:
        res = analyze_panel(panel, a.scenarios, run_specs)
        full[panel] = res
        (a.out / f"{panel}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"\n=== {panel.upper()} (cases={res['cases']}) ===")
        print("  Timings:", " | ".join(f"{k}: {v['seconds']:.1f}s peak={v['peak_rss_mb']:.0f}MB" for k, v in res["timings"].items()))
        print("  Inversions(tot/sig):", " | ".join(f"{k}: {v['total']}/{v['stat_sig']}" for k, v in res["inversions"].items()))
        for sec, sr in res["sections"].items():
            if panel == "test" and sec not in (
                "test_all", "v1_core", "era", "primary", "unseen",
                "expert_recipe=0", "expert_recipe=1", "use_delineations=0", "use_delineations=1",
                "GoodOmen", "lv<100", "lv==100", "same_level_expert", "same_level_regular",
            ):
                continue
            c5 = sr["models"][cand]["512"]
            c0 = sr["models"][cand]["0"]
            ref_str = " | ".join(
                f"vs{r} {c5[f'vs_{r}_macro_pp']:+.3f}pp ({c5[f'vs_{r}_wins']:+d}w)" for r in refs
            )
            print(f"  [{sec:<26} n={sr['n_cases']:3d}] pure={c0['macro']:6.2f}% 512={c5['macro']:6.3f}% | {ref_str} | b={c5['bust']} lg={c5['lost']} h128={c5['h128']}")
    (a.out / "summary_all4.json").write_text(json.dumps(full, indent=2) + "\n", encoding="utf-8")
    print("\nSAVED:", a.out / "summary_all4.json")


if __name__ == "__main__":
    main()
