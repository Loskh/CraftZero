"""Run a resumable V4.1+ ExIt series with two-stage Champion-Challenger gating."""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from craftzero.v4.evaluation import fingerprint
from craftzero.v4.panels import ROOT, panel
from craftzero.v4.sampling import MECHANISMS


def read(path):
    return json.loads(path.read_text())


def invoke(args, gpu_path, ram):
    if ram:
        import psutil

        while psutil.virtual_memory().available < ram * 1e9:
            time.sleep(15)
    env = os.environ.copy()
    if gpu_path and (args[0] == "train" or (args[0] == "teacher" and "--infer-device" in args)):
        env["PYTHONPATH"] = gpu_path
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "craftzero.v4." + args[0], *args[1:]], env=env
    )
    print(time.strftime("%Y-%m-%d %H:%M:%S"), proc.pid, *args, flush=True)
    if proc.wait():
        raise subprocess.CalledProcessError(proc.returncode, proc.args)


def compute_frontier_weights(coverage, floor=0.85):
    strata = coverage.get("strata", {})
    by_mech = {m: [0, 0] for m in MECHANISMS}
    for k, v in strata.items():
        if not k.startswith("train/mix/mechanism/"):
            continue
        mech = k.removeprefix("train/mix/mechanism/").split("/")[0]
        if mech in by_mech:
            by_mech[mech][0] += int(v.get("hit", 0))
            by_mech[mech][1] += int(v.get("games", 0))
    weights = {}
    for m, (hits, games) in by_mech.items():
        if games <= 0:
            weights[m] = 1.0
            continue
        sr = hits / games
        if 0.20 <= sr <= 0.85:
            closeness = 1.0 - abs(sr - 0.525) / 0.325
            weights[m] = round(1.5 + 1.5 * max(0.0, closeness), 3)
        elif sr < 0.20:
            weights[m] = 1.2
        else:
            weights[m] = round(float(floor), 3)
    return weights


def _aggregate_promotion_metrics(metrics, method):
    axes = [f"{method}/{a}" for a in ("recipe", "gear", "distribution") if f"{method}/{a}" in metrics]
    if not axes:
        raise ValueError(f"Missing {method} metrics for promotion check")
    return dict(
        macro=sum(metrics[k]["macro"] for k in axes) / len(axes),
        recipe=metrics.get(f"{method}/recipe", {}).get("macro", sum(metrics[k]["macro"] for k in axes) / len(axes)),
        bust=max(metrics[k]["bust"] for k in axes),
        steps=sum(metrics[k]["steps"] for k in axes) / len(axes),
        lost=sum(int(metrics[k].get("lost_guarantees", 0)) for k in axes),
        guar_games=sum(int(metrics[k].get("guaranteed_games", 0)) for k in axes),
        games=sum(int(metrics[k].get("games", 0)) for k in axes),
    )


def _promotion_deltas(challenger, champion):
    ch_s, cp_s = _aggregate_promotion_metrics(challenger, "serve"), _aggregate_promotion_metrics(champion, "serve")
    ch_n, cp_n = _aggregate_promotion_metrics(challenger, "net"), _aggregate_promotion_metrics(champion, "net")
    guar_denom = max(ch_s["guar_games"], cp_s["guar_games"])
    if guar_denom > 0:
        lost_rate_delta = (ch_s["lost"] / max(1, ch_s["guar_games"])) - (cp_s["lost"] / max(1, cp_s["guar_games"]))
    elif ch_s["lost"] == 0 and cp_s["lost"] == 0:
        lost_rate_delta = 0.0
    else:
        lost_rate_delta = (ch_s["lost"] - cp_s["lost"]) / max(1, ch_s["games"], cp_s["games"])
    return dict(
        serve_macro_delta=ch_s["macro"] - cp_s["macro"],
        serve_recipe_delta=ch_s["recipe"] - cp_s["recipe"],
        serve_bust_delta=ch_s["bust"] - cp_s["bust"],
        serve_steps_delta=ch_s["steps"] - cp_s["steps"],
        serve_lost_delta=ch_s["lost"] - cp_s["lost"],
        serve_lost_rate_delta=lost_rate_delta,
        serve_guaranteed_games=guar_denom,
        net_macro_delta=ch_n["macro"] - cp_n["macro"],
    )


def evaluate_screen(challenger, champion, gate=None):
    gate = gate or {}
    details = _promotion_deltas(challenger, champion)
    if details["serve_bust_delta"] > float(gate.get("max_bust_regression", 0.002)):
        return False, f"screen bust regression ({details['serve_bust_delta']:+.4f})", details
    if details["net_macro_delta"] < -float(gate.get("max_net_regression", 0.03)):
        return False, f"screen net collapse ({details['net_macro_delta']:+.4f})", details
    min_delta = float(gate.get("screen_min_macro_delta", -0.005))
    if details["serve_macro_delta"] < min_delta:
        return False, f"screen macro below threshold ({details['serve_macro_delta']:+.4f} < {min_delta:+.4f})", details
    return True, f"screen passed ({details['serve_macro_delta']:+.4f})", details


def evaluate_promotion(challenger, champion, gate=None):
    gate = gate or {}
    details = _promotion_deltas(challenger, champion)
    if details["serve_bust_delta"] > float(gate.get("max_bust_regression", 0.002)):
        return False, f"bust regression ({details['serve_bust_delta']:+.4f})", details
    max_lost_rate = gate.get("max_lost_guarantee_rate_delta")
    if max_lost_rate is not None:
        if details["serve_lost_rate_delta"] > float(max_lost_rate):
            return False, f"lost guarantee rate increased ({details['serve_lost_rate_delta']:+.4f})", details
    elif details["serve_lost_delta"] > int(gate.get("max_lost_guarantee_delta", 0)):
        return False, f"lost guarantees increased ({details['serve_lost_delta']:+d})", details
    if details["net_macro_delta"] < -float(gate.get("max_net_regression", 0.03)):
        return False, f"net collapse ({details['net_macro_delta']:+.4f})", details
    min_gain = float(gate.get("min_macro_gain", 0.003))
    tie_band = float(gate.get("tie_band", 0.002))
    if details["serve_macro_delta"] >= min_gain and details["serve_recipe_delta"] >= -tie_band:
        return True, f"serve macro improved ({details['serve_macro_delta']:+.4f})", details
    if (
        details["serve_macro_delta"] >= -tie_band
        and details["serve_steps_delta"] <= -float(gate.get("min_step_improve", 0.5))
        and details["net_macro_delta"] >= 0.0
    ):
        return True, f"tie on macro with shorter steps ({details['serve_steps_delta']:+.2f}) and net gain", details
    return False, f"insufficient serve gain ({details['serve_macro_delta']:+.4f})", details


def build_commands(cfg, g, champion, history, workers, *, lr_scale=1.0, mech_weights=None):
    if not 1 <= g <= cfg["generations"] or workers < 1:
        raise ValueError("Check generation and worker counts")
    v = cfg["validation"]
    panel_name = str(v.get("panel", "val_7x"))
    ids = [str(i) for i in v["ids"]]
    if not ids or not set(map(int, ids)) <= {x.rid for x in panel(panel_name)}:
        raise ValueError(f"ExIt monitoring requires valid IDs from panel({panel_name!r})")

    name = f"{cfg['prefix']}{g:02}"
    raw, data, mix, probe = [name + s for s in ("Raw", "Data", "Mix", "Probe")]
    sp = cfg.get("selfplay", {})
    shards = int(sp.get("shards", 96))
    sample = [
        "teacher", raw, "--generation", str(g), "--shards", str(shards),
        "--model", champion, "--games", str(int(sp.get("games", 8))),
        "--budget", str(int(sp.get("budget", 192))), "--solve-ms", str(sp.get("solve_ms", 0)),
    ]
    if sp.get("explore", True):
        sample.extend([
            "--explore", "--temp-early", str(sp.get("temp_early", 0.5)),
            "--temp-mid", str(sp.get("temp_mid", 0.0)),
            "--cutoff-early", str(sp.get("cutoff_early", 4)),
            "--cutoff-mid", str(sp.get("cutoff_mid", 14)),
            "--gumbel-max-considered", str(sp.get("gumbel_max_considered", 12)),
        ])
    if float(sp.get("cf_opening_prob", 0.0)) > 0:
        sample.extend(["--cf-opening-prob", str(sp["cf_opening_prob"])])
    if float(sp.get("cf_defer_tp_prob", 0.0)) > 0:
        sample.extend(["--cf-defer-tp-prob", str(sp["cf_defer_tp_prob"]), "--defer-tp-until", str(sp.get("defer_tp_until", 10))])
    if mech_weights:
        sample.extend(["--mech-weights", json.dumps(mech_weights, sort_keys=True)])
    if sp.get("infer_device"):
        sample.extend(["--infer-device", str(sp["infer_device"]), "--infer-batch", str(sp.get("infer_batch", 128)), "--infer-wait-ms", str(sp.get("infer_wait_ms", 1.5))])

    rp = cfg.get("replay", {})
    mix_cmd = [
        "replay_mix", mix, data, cfg["teacher"], champion,
        "--generation", str(g), "--generations", str(cfg["generations"]),
        "--window", str(rp.get("window", 5)), "--decay", str(rp.get("decay", 0.75)),
        "--teacher-start", str(rp.get("teacher_start", 0.30)), "--teacher-end", str(rp.get("teacher_end", 0.10)),
    ]
    if history:
        mix_cmd.extend(["--history", *history])
    for tv in rp.get("allow_teacher_versions") or []:
        mix_cmd.extend(["--allow-teacher-version", str(tv)])

    tr = cfg.get("train", {})
    lr = float(tr.get("lr", 2.4e-5)) * float(lr_scale)
    train_cmd = [
        "train", name, "--warm", champion, "--data", mix, "--lr", f"{lr:.8g}",
        "--filter-demos", "--epochs", str(tr.get("epochs", 4)),
        "--anchor-kl", str(tr.get("anchor_kl", 0.04)), "--anchor-val", str(tr.get("anchor_val", 0.08)),
    ]
    if tr.get("cosine", True):
        train_cmd.append("--cosine")
    if float(tr.get("terminal", 0.75)) > 0:
        train_cmd.extend(["--terminal", str(tr.get("terminal", 0.75))])
    if float(tr.get("policy_miss_weight", 1.0)) < 1.0:
        train_cmd.extend(["--policy-miss-weight", str(tr["policy_miss_weight"])])

    ds_cmd = ["dataset", raw, data, "--count", str(shards)]
    if float(tr.get("terminal", 0.75)) > 0:
        ds_cmd.append("--terminal")

    report_models = []
    for cand in (v.get("baseline"), cfg["initial"], champion, name):
        if cand and cand not in report_models:
            report_models.append(cand)

    screen_seeds = int(v["seeds"])
    confirm_seeds = int(v.get("confirm_seeds", 0))
    two_stage = confirm_seeds > screen_seeds

    def _arena_cmd(out_name, n_seeds, start=0):
        cmd = ["arena", out_name, "--side", panel_name, "--models", name, "--workers", str(workers), "--pack", "1", "--ids", *ids, "--n", str(n_seeds)]
        if start:
            cmd.extend(["--start", str(start)])
        return cmd

    def _report_cmd(out_name, inputs, n_seeds):
        cmd = ["report", *inputs, "--out", out_name, "--models", *report_models, "--reference", champion, "--seeds", str(n_seeds), "--ids", *ids]
        cmd.extend(["--validation-panel", panel_name])
        if v.get("evidence"):
            cmd.extend(["--frozen", str(v["evidence"])])
        return cmd

    screen_inputs = list(v["inputs"])
    if champion != cfg["initial"] and (champion + "Probe") not in screen_inputs:
        screen_inputs.append(champion + "Probe")
    screen_inputs.append(probe)

    plan = {
        "light": [*sample, "--workers", str(workers), "--charges", "0"],
        "heavy": [*sample, "--workers", "1", "--charges", "1", "2", "4"],
        "dataset": ds_cmd,
        "mix": mix_cmd,
        "train": train_cmd,
        "arena": _arena_cmd(probe, screen_seeds, start=0),
        "report": _report_cmd(name + ("ScreenStats" if two_stage else "Stats"), screen_inputs, screen_seeds),
    }
    if two_stage:
        probe_confirm = name + "ProbeConfirm"
        confirm_inputs = list(v["inputs"])
        if champion != cfg["initial"]:
            for cp in (champion + "Probe", champion + "ProbeConfirm"):
                if cp not in confirm_inputs:
                    confirm_inputs.append(cp)
        confirm_inputs.extend([probe, probe_confirm])
        plan["arena_confirm"] = _arena_cmd(probe_confirm, confirm_seeds - screen_seeds, start=screen_seeds)
        plan["report_confirm"] = _report_cmd(name + "Stats", confirm_inputs, confirm_seeds)
    return plan


def _extract_model_metrics(summary, model_name, ids, seeds, panel_name="val_7x"):
    rows = {}
    cases_panel = panel(panel_name)
    for method in ("net", "serve"):
        for axis in ("recipe", "gear", "distribution"):
            groups = sum(x.axis == axis and x.rid in ids for x in cases_panel)
            if not groups:
                continue
            row = summary[f"{method}/{axis}/{model_name}"]
            if (row["groups"], row["games"]) != (groups, groups * seeds):
                raise ValueError(f"Incomplete validation for {model_name}/{method}/{axis}")
            rows[f"{method}/{axis}"] = {
                k: row[k]
                for k in ("macro", "bust", "steps", "worst", "p10", "lost_guarantees", "games")
            }
            rows[f"{method}/{axis}"]["guaranteed_games"] = int(row.get("guaranteed_games", 0))
    return rows


def _check_inputs(cfg, champion):
    v = cfg["validation"]
    teacher = ROOT / cfg["teacher"]
    models = {champion, cfg["initial"]}
    if v.get("baseline"):
        models.add(v["baseline"])
    paths = [ROOT / key / "best.pt" for key in sorted(models)]
    paths.extend(teacher / f for f in ("coverage.json", "train-mix.npz", "dev-mix.npz"))
    if v.get("evidence"):
        paths.append(ROOT / v["evidence"] / "checks.json")
    missing = [str(path) for path in paths if not path.is_file()]
    for name in v["inputs"]:
        if not any((ROOT / name).glob("*.json.gz")):
            missing.append(str(ROOT / name / "*.json.gz"))
    if missing:
        raise FileNotFoundError("Missing cycle inputs: " + ", ".join(missing))
    return {key: fingerprint(ROOT / key / "best.pt") for key in sorted(models)}


def _validation_summary(cmd, checkpoints):
    invoke(cmd, None, 0)
    folder = ROOT / cmd[cmd.index("--out") + 1]
    inputs = read(folder / "inputs.json")
    result = folder / "summary.json"
    if inputs["checkpoints"] != checkpoints or inputs["summary_sha256"] != fingerprint(result):
        raise ValueError(f"Stale validation summary in {folder}")
    return read(result)


def run_cycle(cfg, g, args):
    state_path = ROOT / f"{cfg['prefix']}_state.json"
    state = (
        read(state_path)
        if state_path.exists()
        else dict(champion=cfg["initial"], history=[], reject_streak=0, lr_scale=1.0, mech_weights=None, generations={})
    )
    plan = build_commands(cfg, g, state["champion"], state["history"], args.workers, lr_scale=state["lr_scale"], mech_weights=state["mech_weights"])
    name = f"{cfg['prefix']}{g:02}"
    if args.dry_run:
        for step, cmd in plan.items():
            print(step, " ".join(cmd))
        return state
    checkpoints = _check_inputs(cfg, state["champion"])
    t = time.perf_counter()
    stamp = ROOT / (name + "Raw") / "config.json"
    with ThreadPoolExecutor(1) as pool:
        light = pool.submit(invoke, plan["light"], args.gpu_path, 0)
        while not stamp.exists() and not light.done():
            time.sleep(1)
        if light.done():
            light.result()
        invoke(plan["heavy"], args.gpu_path, args.heavy_gb)
        light.result()
    if not (ROOT / (name + "Data")).exists():
        invoke(plan["dataset"], None, 0)
    invoke(plan["mix"], None, 0)
    invoke(plan["train"], args.gpu_path, 0)
    checkpoints[name] = fingerprint(ROOT / name / "best.pt")
    invoke(plan["arena"], None, 0)
    v = cfg["validation"]
    panel_name = str(v.get("panel", "val_7x"))
    two_stage = "arena_confirm" in plan
    cov = read(ROOT / (name + "Data") / "coverage.json")
    screen_record = None
    summary = _validation_summary(plan["report"], checkpoints)
    if two_stage:
        ch_s = _extract_model_metrics(
            summary, name, v["ids"], int(v["seeds"]), panel_name=panel_name
        )
        cp_s = _extract_model_metrics(
            summary, state["champion"], v["ids"], int(v["seeds"]), panel_name=panel_name
        )
        screen_ok, screen_reason, screen_details = evaluate_screen(ch_s, cp_s, cfg.get("gating"))
        screen_record = dict(seeds=int(v["seeds"]), passed=screen_ok, reason=screen_reason, details=screen_details, challenger_metrics=ch_s)
        if screen_ok:
            invoke(plan["arena_confirm"], None, 0)
            summary = _validation_summary(plan["report_confirm"], checkpoints)
            ch_m = _extract_model_metrics(summary, name, v["ids"], int(v["confirm_seeds"]), panel_name=panel_name)
            cp_m = _extract_model_metrics(summary, state["champion"], v["ids"], int(v["confirm_seeds"]), panel_name=panel_name)
            accepted, reason, details = evaluate_promotion(ch_m, cp_m, cfg.get("gating"))
            stage = "confirm"
        else:
            ch_m, accepted, reason, details, stage = ch_s, False, screen_reason, screen_details, "screen"
    else:
        ch_m = _extract_model_metrics(summary, name, v["ids"], int(v["seeds"]), panel_name=panel_name)
        cp_m = _extract_model_metrics(summary, state["champion"], v["ids"], int(v["seeds"]), panel_name=panel_name)
        accepted, reason, details = evaluate_promotion(ch_m, cp_m, cfg.get("gating"))
        stage = "single"
    for key, digest in checkpoints.items():
        if fingerprint(ROOT / key / "best.pt") != digest:
            raise ValueError(f"Checkpoint changed during validation: {key}")
    state["history"].append(name + "Data")
    if cfg.get("selfplay", {}).get("adaptive_frontier", True):
        state["mech_weights"] = compute_frontier_weights(cov, floor=float(cfg.get("selfplay", {}).get("frontier_floor", 0.85)))
    gate_cfg = cfg.get("gating", {})
    if accepted:
        state["champion"] = name
        state["reject_streak"] = 0
        state["lr_scale"] = 1.0
    else:
        state["reject_streak"] += 1
        state["lr_scale"] = max(0.25, state["lr_scale"] * float(gate_cfg.get("reject_lr_decay", 0.6)))
    record = dict(
        generation=g, challenger=name, parent=plan["train"][3], stage=stage, checkpoints=checkpoints,
        accepted=accepted, reason=reason, details=details, challenger_metrics=ch_m,
        champion_after=state["champion"], reject_streak=state["reject_streak"],
        seconds=time.perf_counter() - t,
    )
    if screen_record is not None:
        record["screen"] = screen_record
    state["generations"][str(g)] = record
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2, allow_nan=False))
    print(json.dumps(record, indent=2, allow_nan=False), flush=True)
    return state


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/train_v4.yaml"))
    p.add_argument("--first", type=int, default=1)
    p.add_argument("--last", type=int)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--gpu-path")
    p.add_argument("--heavy-gb", type=float, default=0)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf8"))
    last = cfg["generations"] if args.last is None else args.last
    if not 1 <= args.first <= last <= cfg["generations"]:
        p.error("Invalid generation range")
    max_rejects = int(cfg.get("gating", {}).get("max_reject_streak", 2))
    for g in range(args.first, last + 1):
        state = run_cycle(cfg, g, args)
        if not args.dry_run and state["reject_streak"] >= max_rejects:
            print(f"Stopping ExIt after {state['reject_streak']} consecutive rejections (champion={state['champion']})", flush=True)
            break
