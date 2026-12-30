"""Train-only screening, strict paired XP02 gate collection, and reporting for cz-policy-v2.

Strictly enforces:
- Train split only (axis == "train", never Val/Test)
- cz-policy-v2 Scheme A observations (obs[15] == 0.0, obs[57] == 0.0)
- Full Python simulator replay verification via paired_exit.validate_pair
- 12/12 discovery vs held-out Train confirmation split for ExIt gate decisions
"""

import argparse
import gzip
import io
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np

from craftzero.pipeline.artifacts import canonical, digest, load, save, sha
from craftzero.pipeline.evaluation import benchmark_case, paired
from craftzero.rl.env import ACTIONS, INPUTS
from craftzero.sim import conditions, rules
from craftzero.sim.constants import Action
from craftzero.sim.rules import (
    action_success_rate,
    apply_action_outcome,
    is_action_legal,
    legal_action_mask,
    next_condition_dist,
)
from craftzero.sim.state import SimState
from craftzero.v4 import verify as v4_verify
from craftzero.v4.freeze import signature
from craftzero.v4.sampling import context, read_cases, verify_case
from craftzero.v4.verify import goal, robust, white

UNMODIFIED = dict(cf_opening_prob=0.0, cf_defer_tp_prob=0.0, defer_tp_until=0)


def draw(s, c, a, u, v):
    success = 100 * u < action_success_rate(s, a)
    p = apply_action_outcome(s, c, a, success)
    dist = next_condition_dist(
        s.condition, p, c, a, prev_miracle_seconds=s.material_miracle_remaining_seconds
    )
    color = dist[-1][0]
    for candidate, weight in dist:
        v -= weight
        if v < 0:
            color = candidate
            break
    return replace(p, condition=int(color)), bool(success)


def plan_game(c, seed):
    env = np.random.default_rng(seed)
    search, _cf = env.spawn(2)
    return dict(
        seed=seed,
        search_seed=int(search.bit_generator.random_raw()),
        opening=None,
        defer_until=0,
        uniforms=env.random((4 * c.max_steps + 32, 2)).tolist(),
    )


def validate_episode(c, e):
    s = replace(SimState.initial(c), material_miracle_available=e["timing"] != "off")
    env_rng = np.random.default_rng(e["seed"])
    proof = e["proof"]
    if proof["white"]:
        assert white(s, c, proof["actions"])
    if proof["guarantee"]:
        assert proof["white"] and robust(s, c, proof["actions"])
    count = 0
    for d in e["decisions"]:
        assert s.step < c.max_steps, f"Action past step limit for seed {e['seed']}"
        a = Action(d["action"])
        assert asdict(s) == d["state"] and is_action_legal(s, c, a, prune_noop=False)
        count += a == Action.MATERIAL_MIRACLE
        mask = legal_action_mask(s, c)
        mask[a] = True
        assert d["mask"] == np.flatnonzero(mask).tolist()
        pi = np.zeros(len(mask), np.float32)
        for k, p in d["policy"]:
            pi[k] = p
        assert np.all(pi >= 0) and np.isclose(pi.sum(), 1) and not pi[~mask].any()
        s, ok = draw(s, c, a, *env_rng.random(2))
        assert d["success"] == ok and d["condition"] == s.condition
    assert count <= 1 and asdict(s) == e["final"]
    assert e["hit"] == goal(s, c) and e["completed"] == s.is_completed(c)
    assert e["quality"] == (min(1, s.quality / c.recipe.quality) if s.is_completed(c) else 0)
    assert not proof["guarantee"] or e["hit"]
    assert s.is_terminal(c) or s.step == c.max_steps, (
        f"Truncated craft: recipe={c.recipe.recipe_id}, seed={e['seed']}, "
        f"step={s.step}/{c.max_steps}, actions={len(e['decisions'])}"
    )


def validate_pair(row, c, game):
    for mode in ("greedy", "search"):
        e = row[mode]
        assert e["seed"] == game["seed"]
        assert all(np.isfinite(v) for d in e["decisions"] for v in d["metrics"].values())
        assert all((d["source"] == "greedy") == (mode == "greedy") for d in e["decisions"])
        assert e["timing"] == row["search"]["timing"]
        validate_episode(c, e)
    g, e = row["greedy"], row["search"]
    diff = {}
    for i, (u, v) in enumerate(zip(g["decisions"], e["decisions"], strict=False)):
        assert u["state"] == v["state"]
        if u["action"] != v["action"]:
            diff = dict(
                at=i,
                net_action=u["action"],
                action=v["action"],
                source=v["source"],
                cp=u["state"]["cp"],
                durability=u["state"]["durability"],
                quality=u["state"]["quality"],
                predicted=u["predicted"],
                search_value=v["value"],
            )
            break
    return dict(
        seed=game["seed"],
        net=g["hit"],
        hit=e["hit"],
        bust=not e["completed"],
        net_bust=not g["completed"],
        premature=g["completed"] and not g["hit"],
        net_steps=g["final"]["step"],
        steps=e["final"]["step"],
        quality=g["final"]["quality"],
        target=c.target_quality,
        first=diff,
        p0=g["decisions"][0]["predicted"],
        search_turns=sum(d["source"] == "search" for d in e["decisions"]),
    )


def uses_delineations(stats: dict) -> bool:
    """Whether delineation-consuming specialist skills (HeartAndSoul/CarefulObs/QuickInnovation) are enabled."""
    return bool(stats.get("specialist", False)) and int(stats.get("delineations", 0)) > 0


def require(condition, error):
    if not condition:
        raise ValueError(error)


def replay_hash():
    return digest({m.__name__: sha(m.__file__) for m in (rules, conditions, v4_verify)})


def peak_rss_bytes(proc):
    if sys.platform == "linux":
        try:
            with open(f"/proc/{proc.pid}/status", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmHWM:"):
                        return int(line.split()[1]) * 1024
        except OSError:
            return 0
    return 0


def read_model_meta(model: Path):
    with model.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
    return header.get("__metadata__", {})


def check_v2_model(model: Path, expected_sha: str | None = None):
    h = sha(model)
    if expected_sha is not None:
        require(h == expected_sha, f"Model sha mismatch: {h} != {expected_sha}")
    meta = read_model_meta(model)
    require(
        meta.get("schema") == "cz-policy-v2",
        f"Expected cz-policy-v2 model, got schema={meta.get('schema')!r}",
    )
    return h, meta


def load_train_cases(scenarios: Path):
    require(load(scenarios / "manifest.json").get("dataset") == "v2", "Expected frozen V2")
    (train,) = read_cases(scenarios, "train")
    require(train and all(x["axis"] == "train" for x in train), "Expected strictly Train cases")
    return train


def load_v2_safetensors(model_path: Path):
    import torch
    from safetensors.torch import load_file
    from craftzero.rl.network import PolicyV2

    model_sha, meta = check_v2_model(model_path)
    model = PolicyV2(
        width=int(meta["hidden_dim"]),
        blocks=int(meta["num_blocks"]),
        value_hidden=int(meta["value_hidden"]),
    )
    state = load_file(str(model_path), device="cpu")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, model_sha, meta


def cmd_screen(a):
    """Screen all Train cases with solver-free VectorEnv (feature_version=2) to find uncertain Train targets."""
    import torch
    from craftzero.rl.env import STATS, VectorEnv

    torch.set_num_threads(max(1, a.threads))
    model, model_sha, meta = load_v2_safetensors(a.model)
    train = load_train_cases(a.scenarios)
    a.out.mkdir(parents=True, exist_ok=True)

    cases = []
    for x in train:
        verify_case(x)
        c = replace(context(x), max_steps=128)
        cases.append(benchmark_case(x, c))

    wins = np.zeros(len(cases), dtype=np.int32)
    busts = np.zeros(len(cases), dtype=np.int32)
    steps_sum = np.zeros(len(cases), dtype=np.int64)
    chunk = max(1, a.chunk)
    t0 = time.perf_counter()

    with torch.inference_mode():
        for lo in range(0, len(cases), chunk):
            hi = min(len(cases), lo + chunk)
            sub = cases[lo:hi]
            m = len(sub)
            n = m * a.seeds
            with VectorEnv(
                canonical(sub).encode(),
                n,
                a.start,
                training=False,
                feature_version=2,
                path=a.env_lib,
            ) as env:
                for _t in range(512):
                    logits, _vals = model.infer(env.buf)
                    act = logits.argmax(1).byte()
                    env.step(act)
                    if env.buf[:, STATS + 1].all():
                        break
                else:
                    raise ValueError(f"Incomplete VectorEnv lanes in chunk [{lo}:{hi}]")
                st = env.buf[:, STATS:].numpy().reshape(a.seeds, m, -1)
            win = st[:, :, 2].astype(bool)
            comp = st[:, :, 3].astype(bool)
            st_steps = st[:, :, 5].astype(np.int64)
            wins[lo:hi] = win.sum(axis=0)
            busts[lo:hi] = (~comp).sum(axis=0)
            steps_sum[lo:hi] = st_steps.sum(axis=0)
            print(
                f"screen {hi}/{len(cases)} ({time.perf_counter() - t0:.1f}s) "
                f"cum_win={wins[:hi].sum() / (hi * a.seeds):.4%}",
                flush=True,
            )

    elapsed = time.perf_counter() - t0

    exclude_inputs = set()
    if a.exclude_selection is not None:
        prev = load(a.exclude_selection)
        exclude_inputs = {r["input"] for r in prev["rows"]}

    # Group and bucket statistics
    by_group = defaultdict(list)
    for i, x in enumerate(train):
        if a.min_wins <= int(wins[i]) <= a.max_wins:
            if exclude_inputs and signature(cases[i]) in exclude_inputs:
                continue
            by_group[x["group"]].append(i)

    rng = np.random.default_rng(a.seed)
    selected = []
    seen = set()
    mid = a.seeds / 2.0
    for group in sorted(by_group):
        idxs = list(by_group[group])
        rng.shuffle(idxs)
        idxs.sort(key=lambda i: (abs(int(wins[i]) - mid), -int(busts[i])))
        kept = 0
        for i in idxs:
            h = signature(cases[i])
            if h in seen:
                continue
            seen.add(h)
            selected.append(
                dict(
                    index=int(i),
                    group=group,
                    input=h,
                    wins=int(wins[i]),
                    busts=int(busts[i]),
                    mean_steps=round(float(steps_sum[i]) / a.seeds, 2),
                    label=train[i]["label"],
                    expert_recipe=bool(cases[i]["expert"]),
                    expert=bool(cases[i]["expert"]),
                    use_delineations=uses_delineations(train[i]["stats"]),
                )
            )
            kept += 1
            if kept == a.per_group:
                break

    # Deterministic cap if max_cases is specified, preserving group breadth first
    if a.max_cases is not None and len(selected) > a.max_cases:
        per_g = defaultdict(list)
        for r in selected:
            per_g[r["group"]].append(r)
        groups_sorted = sorted(
            per_g.keys(),
            key=lambda g: (abs(per_g[g][0]["wins"] - mid), g),
        )
        capped = []
        round_idx = 0
        while len(capped) < a.max_cases:
            added = False
            for g in groups_sorted:
                if round_idx < len(per_g[g]):
                    capped.append(per_g[g][round_idx])
                    added = True
                    if len(capped) == a.max_cases:
                        break
            if not added:
                break
            round_idx += 1
        selected = sorted(capped, key=lambda r: (r["group"], r["index"]))

    sub_cases = [cases[r["index"]] for r in selected]
    selection = dict(
        schema="cz-policy-v2",
        model=model_sha,
        model_meta=meta,
        env_lib=sha(a.env_lib),
        scenarios=sha(a.scenarios / "manifest.json"),
        seeds=a.seeds,
        start=a.start,
        min_wins=a.min_wins,
        max_wins=a.max_wins,
        per_group=a.per_group,
        seed=a.seed,
        total_train=len(train),
        eligible_cases=sum(len(v) for v in by_group.values()),
        eligible_groups=len(by_group),
        selected_cases=len(selected),
        selected_groups=len({r["group"] for r in selected}),
        per_group_counts=dict(Counter(r["group"] for r in selected)),
        inputs=digest(sub_cases),
        rows=selected,
    )
    sel_path = a.out / "selection.json"
    save(sel_path, selection, frozen=True)

    win_hist = dict(sorted(Counter(int(w) for w in wins).items()))
    summary = dict(
        seconds=round(elapsed, 2),
        total_train=len(train),
        mean_win_rate=round(float(wins.mean() / a.seeds), 6),
        zero_win_cases=int((wins == 0).sum()),
        perfect_win_cases=int((wins == a.seeds).sum()),
        uncertain_1_to_14=int(((wins >= 1) & (wins <= a.seeds - 2)).sum()),
        uncertain_2_to_14=int(((wins >= 2) & (wins <= a.seeds - 2)).sum()),
        eligible_cases=selection["eligible_cases"],
        eligible_groups=selection["eligible_groups"],
        selected_cases=selection["selected_cases"],
        selected_groups=selection["selected_groups"],
        selected_expert_recipe=sum(r.get("expert_recipe", r.get("expert", False)) for r in selected),
        selected_regular_recipe=sum(not r.get("expert_recipe", r.get("expert", False)) for r in selected),
        selected_use_delineations=sum(r.get("use_delineations", r.get("specialist", False)) for r in selected),
        win_histogram=win_hist,
    )
    save(a.out / "screen_summary.json", summary, frozen=True)
    print(json.dumps(summary, indent=2), flush=True)


def check_decision_v2(d, c):
    obs = np.asarray(d["observation"], dtype=np.float32)
    state = d["state"]
    require(
        obs.shape == (INPUTS,)
        and np.isfinite(obs).all()
        and obs[2] == np.float32(state["durability"] / 80)
        and obs[3] == np.float32(state["cp"] / 700)
        and obs[10] == int(state["quality"] >= c.target_quality)
        and obs[15] == np.float32(0.0)
        and obs[57] == np.float32(0.0)
        and obs[60 + state["condition"]] == 1.0,
        f"Invalid v2 observation at step={state['step']}: x15={obs[15]} x57={obs[57]}",
    )
    keys = [i for i, _ in d["policy"]]
    require(
        all(type(i) is int and 0 <= i < ACTIONS and i in d["mask"] for i in keys)
        and len(set(keys)) == len(keys)
        and all(np.isfinite(p) and p > 0 for _, p in d["policy"]),
        "Invalid sparse policy",
    )
    source = d["source"]
    require(
        source in {"greedy", "search", "opener", "certificate", "finish", "mpc"},
        f"Unregistered source {source!r}",
    )
    if source == "greedy":
        require(np.isfinite(d["predicted"]) and 0 <= d["predicted"] <= 1, "Invalid prediction")
    if source == "search":
        require(d["sims"] in (0, 512) and np.isfinite(d["value"]), "Invalid search budget/value")
    else:
        require(d["sims"] == 0, "Unexpected simulation count")
    if not d["sims"]:
        require(d["policy"] == [[d["action"], 1.0]], "Unexpected forced move")
    if "top_actions" in d:
        require(
            all(
                type(r["action"]) is int
                and r["action"] in d["mask"]
                and np.isfinite(r["prior"])
                and r["prior"] >= 0
                and type(r["visits"]) is int
                and r["visits"] >= 0
                and np.isfinite(r["q"])
                for r in d["top_actions"]
            ),
            "Invalid top_actions",
        )


def policy_signal(greedy, search):
    pi = dict(search["policy"])
    played = pi.get(search["action"], 0.0)
    return dict(
        learnable=search["action"] in greedy["mask"] and played > 0,
        played_mass=played,
        raw_mass=pi.get(greedy["action"], 0.0),
        top_mass=max(pi.values()),
    )


def replay_v2(row, c, game, case):
    require(__debug__, "Strict replay requires Python assertions (do not pass -O)")
    expected = "auto" if case["miracle"] == "start" else "off"
    require(row["search"]["timing"] == expected, "Changed miracle timing")
    result = validate_pair(row, c, game)
    for mode in ("greedy", "search"):
        for d in row[mode]["decisions"]:
            check_decision_v2(d, c)
    diff = result["first"]
    if diff:
        a, b = (row[m]["decisions"][diff["at"]] for m in ("greedy", "search"))
        require(a["observation"] == b["observation"], "Unequal observation at divergence")
        diff.update(
            sims=b["sims"],
            **policy_signal(a, b),
            match=digest([case["label"], a["state"], a["action"], b["action"]]),
        )
    return result


def audit_v2(blob, req, c):
    out = []
    for line, game in zip(io.BytesIO(blob), req["games"], strict=True):
        row = json.loads(line)
        out.append(replay_v2(row, c, game, req["case"]))
    return out


def load_selected_subset(scenarios: Path, spec: dict):
    train = load_train_cases(scenarios)
    subset = []
    for row in spec["rows"]:
        i = row["index"]
        require(type(i) is int and 0 <= i < len(train), "Invalid Train index")
        x = train[i]
        verify_case(x)
        c = replace(context(x), max_steps=128)
        case = benchmark_case(x, c)
        require(
            x["axis"] == "train"
            and x["label"] == row["label"]
            and row["group"] == x["group"]
            and row["expert"] == case["expert"]
            and row["input"] == signature(case),
            "Selection mismatch against train.json",
        )
        subset.append((case, c, row))
    require(
        subset
        and len({signature(x) for x, _, _ in subset}) == len(subset)
        and digest([x for x, _, _ in subset]) == spec["inputs"],
        "Unexpected selected Train inputs",
    )
    return subset


def make_request(case, ctx, cfg, index):
    count = cfg["games"]
    first = cfg["base"] + index * count
    request = dict(
        case=case,
        games=[plan_game(ctx, first + i) for i in range(count)],
        sims=cfg["sims"],
        solve_nodes=cfg["nodes"],
        temperature=0,
        explore_steps=0,
        observations=True,
        tuning=cfg.get("tuning", {}),
    )
    if cfg.get("record_top_actions"):
        request["record_top_actions"] = True
    return request


def checked_blob(folder: Path, marker: dict, idx: int, group: str, label: str):
    require(
        marker["index"] == idx
        and marker["group"] == group
        and marker["label"] == label
        and re.fullmatch(rf"{idx:04}\.[0-9]+\.jsonl\.gz", marker["file"]),
        "Wrong shard identity",
    )
    blob = folder / marker["file"]
    require(sha(blob) == marker["raw"], "Changed rollout data")
    return blob


def collect_one(a, cfg, idx, case, c, row):
    base = a.out / f"{idx:04}"
    rec = base.with_suffix(".json")
    request_body = make_request(case, c, cfg, idx)
    check_v2_model(a.model, cfg["model"])
    require(sha(a.bench) == cfg["bench"], "Changed bench executable")
    if rec.exists():
        m = load(rec)
        blob = checked_blob(a.out, m, idx, case["group"], case["label"])
        require(m["request"] == digest(request_body), "Changed shard request")
        if a.verify:
            with gzip.open(blob, "rb") as h:
                require(m["outcomes"] == audit_v2(h.read(), request_body, c), "Replay mismatch")
        return m
    require(not a.verify, f"Missing shard {idx}")
    start = time.perf_counter()
    stamp = datetime.now(UTC).isoformat()
    file = base.name + f".{time.time_ns()}"
    cmd = [
        str(a.bench.resolve()),
        "collect",
        "--threads",
        str(cfg["threads"]),
        "--model",
        str(a.model.resolve()),
    ]
    rss = 0
    with (a.out / (file + ".log")).open("xb") as log, TemporaryFile() as data:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=data, stderr=log) as proc:
            try:
                proc.stdin.write(canonical(request_body).encode())
                proc.stdin.close()
            except BrokenPipeError:
                pass
            while proc.poll() is None:
                rss = max(rss, peak_rss_bytes(proc))
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    continue
            rss = max(rss, peak_rss_bytes(proc))
        data.seek(0)
        raw = data.read()
    blob = a.out / (file + ".jsonl.gz")
    with blob.open("xb") as dest:
        dest.write(gzip.compress(raw, compresslevel=2, mtime=0))
    require(proc.returncode == 0, f"Rust exited {proc.returncode}, see {file}.log")
    metrics = audit_v2(raw, request_body, c)
    m = dict(
        index=idx,
        group=case["group"],
        label=case["label"],
        expert_recipe=bool(row.get("expert_recipe", row.get("expert", False))),
        use_delineations=bool(row.get("use_delineations", row.get("specialist", False))),
        request=digest(request_body),
        file=blob.name,
        raw=sha(blob),
        outcomes=metrics,
        command=cmd,
        python=sys.version,
        numpy=np.__version__,
        peak_rss=rss,
        started=stamp,
        seconds=time.perf_counter() - start,
    )
    save(rec, m, frozen=True)
    return m


def check_sharding(a):
    """Validate --shard/--num-shards; both absent means one process collects every case."""
    if a.shard is None and a.num_shards is None:
        return
    require(
        a.shard is not None and a.num_shards is not None,
        "--shard and --num-shards must be given together",
    )
    require(
        a.num_shards >= 1 and 0 <= a.shard < a.num_shards,
        "Require --num-shards >= 1 and 0 <= --shard < --num-shards",
    )
    require(not a.verify, "--verify checks the full run; omit --shard/--num-shards")


def shard_indices(a, chosen):
    if a.num_shards is None:
        return range(chosen)
    return range(a.shard, chosen, a.num_shards)


def publish_manifest(path: Path, cfg):
    """Atomically create manifest.json, never replacing one from a concurrent shard."""
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.new")
    save(tmp, cfg)
    try:
        # Windows rename refuses an existing target; POSIX needs a hard link for that.
        (os.rename if os.name == "nt" else os.link)(tmp, path)
    except FileExistsError:
        pass
    finally:
        tmp.unlink(missing_ok=True)


def cmd_collect(a):
    check_sharding(a)
    require(
        __debug__
        and min(a.threads, a.games, a.nodes, a.sims) > 0
        and a.base >= 0
        and a.games >= 4
        and a.games % 2 == 0,
        "Require assertions and positive even paired game count",
    )
    spec = load(a.selection)
    model_sha, _ = check_v2_model(a.model, spec["model"])
    subset = load_selected_subset(a.scenarios, spec)
    a.out.mkdir(parents=True, exist_ok=True)
    tuning = json.loads(a.tuning) if a.tuning else {}
    require(isinstance(tuning, dict), "--tuning must decode to a JSON object")
    cfg = dict(
        schema="cz-policy-v2",
        base=a.base,
        games=a.games,
        nodes=a.nodes,
        threads=a.threads,
        tuning=tuning,
        bench=sha(a.bench),
        program=sha(__file__),
        replay=replay_hash(),
        selection=sha(a.selection),
        scenarios=sha(a.scenarios / "manifest.json"),
        model=model_sha,
        inputs=spec["inputs"],
        sims=a.sims,
        steps=128,
    )
    if a.record_top_actions:
        cfg["record_top_actions"] = True
    chosen = len(subset) if a.limit is None else a.limit
    require(1 <= chosen <= len(subset), "Invalid limit")
    manifest = a.out / "manifest.json"
    if not manifest.exists():
        require(not a.verify, "Missing manifest.json")
        if a.num_shards is None:
            save(manifest, cfg, frozen=True)
        else:
            publish_manifest(manifest, cfg)
    require(load(manifest) == cfg, "Manifest mismatch; use a fresh output directory")

    markers = []
    tot_raw = tot_search = tot_rescued = tot_dropped = 0
    for i in shard_indices(a, chosen):
        case, c, row = subset[i]
        m = collect_one(a, cfg, i, case, c, row)
        markers.append(m)
        oc = m["outcomes"]
        r_hit = sum(int(p["net"]) for p in oc)
        s_hit = sum(int(p["hit"]) for p in oc)
        resc = sum(int(p["hit"] and not p["net"]) for p in oc)
        drop = sum(int(p["net"] and not p["hit"]) for p in oc)
        tot_raw += r_hit
        tot_search += s_hit
        tot_rescued += resc
        tot_dropped += drop
        print(
            f"{i + 1}/{chosen} {m['label']} raw={r_hit}/{a.games} search={s_hit}/{a.games} "
            f"(+{resc}/-{drop}) cum=+{tot_rescued}/-{tot_dropped} "
            f"{m['seconds']:.2f}s {m['peak_rss'] / 2**20:.0f}MiB",
            flush=True,
        )
    if a.num_shards is not None:
        # Only an unsharded run sees every marker, so only it writes replay-N.json.
        print(
            f"SHARD {a.shard}/{a.num_shards} COMPLETE ({len(markers)} cases); "
            f"run collect without --shard to finalize replay-{chosen}.json",
            flush=True,
        )
        return
    provenance = dict(
        manifest=sha(manifest),
        markers=digest(markers),
        shards=[sha(a.out / f"{i:04}.json") for i in range(chosen)],
        episodes=2 * a.games * chosen,
        cases=chosen,
        groups=dict(Counter(m["group"] for m in markers)),
    )
    index = a.out / f"replay-{chosen}.json"
    if a.verify:
        require(load(index) == provenance, "Shard digest mismatch")
    else:
        save(index, provenance, frozen=True)


# --- Reporting (mirrors docs/experiments/20261228-search/tools/probe_results.py) ---

def good_move(pair, sims=512):
    first = pair["first"]
    return bool(
        first and first["source"] == "search" and first["sims"] == sims and first["learnable"]
    )


def repeated(pairs, sign):
    net = sum(int(p["hit"]) - int(p["net"]) for p in pairs)
    risk = sum(int(p["bust"]) - int(p["net_bust"]) for p in pairs)
    return sign * net >= 2 and sign * risk <= 0


def buckets(ref, sign=1, sims=512):
    by_key = defaultdict(list)
    for pair in ref:
        if good_move(pair, sims):
            by_key[pair["first"]["match"]].append(pair)
    return {key for key, pairs in by_key.items() if repeated(pairs, sign)}


def count_outcomes(rows):
    labels = Counter()
    for p in rows:
        labels["games"] += 1
        labels["rescued"] += int(p["hit"] and not p["net"])
        labels["dropped"] += int(p["net"] and not p["hit"])
        labels["raw_hit"] += int(p["net"])
        labels["search_hit"] += int(p["hit"])
        labels["raw_bust"] += int(p["net_bust"])
        labels["search_bust"] += int(p["bust"])
        labels["raw_completed_miss"] += int(p["premature"])
        labels["search_completed_miss"] += int(not p["bust"] and not p["hit"])
        labels["raw_steps"] += int(p["net_steps"])
        labels["search_steps"] += int(p["steps"])
    return {
        k: labels[k]
        for k in (
            "games",
            "raw_hit",
            "search_hit",
            "rescued",
            "dropped",
            "raw_bust",
            "search_bust",
            "raw_completed_miss",
            "search_completed_miss",
            "raw_steps",
            "search_steps",
        )
    }


def target_quality(rows, sims=512):
    roots = [p for p in rows if p["first"].get("source") == "search" and p["first"]["sims"] == sims]

    def stats(items):
        n = len(items)
        played = sum(x["played_mass"] for x in items)
        raw = sum(x["raw_mass"] for x in items)
        return dict(
            n=n,
            unsupported=sum(not x["learnable"] for x in items),
            top_choice=sum(x["played_mass"] == x["top_mass"] for x in items),
            favors_raw=sum(x["played_mass"] < x["raw_mass"] for x in items),
            mean_played=round(played / n, 4) if n else None,
            mean_raw=round(raw / n, 4) if n else None,
        )

    return dict(
        all=stats([p["first"] for p in roots]),
        rescued=stats([p["first"] for p in roots if p["hit"] and not p["net"]]),
        dropped=stats([p["first"] for p in roots if p["net"] and not p["hit"]]),
    )


def summarize(batch, sims=512):
    by_group = defaultdict(list)
    for group, rows in batch:
        if rows:
            by_group[group].append(rows)

    def delta(rows):
        return float(np.mean([int(r["hit"]) - int(r["net"]) for r in rows]))

    gains = [float(np.mean([delta(v) for v in lists])) for lists in by_group.values()]
    observations = [r for _, rows in batch for r in rows]
    out = dict(
        counts=count_outcomes(observations),
        policy_signal=target_quality(observations, sims),
        cases=sum(len(t) for t in by_group.values()),
        groups=len(gains),
        improved_groups=sum(int(q > 0) for q in gains),
        regressed_groups=sum(int(q < 0) for q in gains),
    )
    if gains:
        out["macro_by_group"] = paired(np.asarray(gains), np.zeros(len(gains)))
    return out


def cmd_report(a):
    spec = load(a.selection)
    cfg = load(a.folder / "manifest.json")
    sims = cfg["sims"]
    proof = load(a.folder / f"replay-{a.count}.json")
    require(proof["cases"] == a.count and len(proof["shards"]) == a.count, "Incomplete replay")
    half = cfg["games"] // 2
    summary = defaultdict(list)
    slices = defaultdict(list)
    keys = {}

    for i, h in enumerate(proof["shards"]):
        marker = a.folder / f"{i:04}.json"
        m = load(marker)
        require(sha(marker) == h, f"Changed marker {i}")
        recorded = spec["rows"][i]
        checked_blob(a.folder, m, i, recorded["group"], recorded["label"])
        g = m["group"]
        games = m["outcomes"]
        discovery, confirmation = games[:half], games[half:]
        parts = {"discovery": discovery, "confirmation": confirmation}
        summary["all"].append((g, games))
        is_exp_recipe = bool(recorded.get("expert_recipe", recorded.get("expert", False)))
        has_delin = bool(recorded.get("use_delineations", recorded.get("specialist", False)))
        slices[f"expert_recipe={int(is_exp_recipe)}"].append((g, games))
        slices[f"use_delineations={int(has_delin)}"].append((g, games))
        for part, seq in parts.items():
            summary[part].append((g, seq))
            summary[part + "_searched"].append((g, [p for p in seq if good_move(p, sims)]))
        for direction, sign in (("benefit", 1), ("harm", -1)):
            found = buckets(discovery, sign, sims)
            for key in sorted(found):
                same = {
                    part: [p for p in seq if good_move(p, sims) and p["first"]["match"] == key]
                    for part, seq in parts.items()
                }
                branch = same["discovery"][0]["first"]
                keys[key] = dict(
                    index=i,
                    group=g,
                    direction=direction,
                    at=branch["at"],
                    action=branch["action"],
                    raw_action=branch["net_action"],
                    confirmed=repeated(same["confirmation"], sign),
                    reversed=repeated(same["confirmation"], -sign),
                    **{part: count_outcomes(v) for part, v in same.items()},
                )
            for part, seq in parts.items():
                summary[part + "_" + direction].append(
                    (g, [p for p in seq if good_move(p, sims) and p["first"]["match"] in found])
                )

    benefit_keys = [v for v in keys.values() if v["direction"] == "benefit"]
    confirmed_benefit_groups = sorted({v["group"] for v in benefit_keys if v["confirmed"]})
    conf_ben = summarize(summary["confirmation_benefit"], sims)
    conf_all = summarize(summary["confirmation"], sims)
    gate_pass = bool(
        conf_ben.get("macro_by_group", {}).get("delta", 0.0) > 0.0
        and conf_ben["counts"]["search_bust"] <= conf_ben["counts"]["raw_bust"]
        and len(confirmed_benefit_groups) >= 2
    )
    out = dict(
        cases=a.count,
        games_per_case=cfg["games"],
        sims=sims,
        gate_pass=gate_pass,
        benefit_buckets_found=len(benefit_keys),
        benefit_buckets_confirmed=sum(int(v["confirmed"]) for v in benefit_keys),
        benefit_buckets_reversed=sum(int(v["reversed"]) for v in benefit_keys),
        confirmed_benefit_groups=confirmed_benefit_groups,
        summary={k: summarize(v, sims) for k, v in summary.items()},
        slices={k: summarize(v, sims) for k, v in slices.items()},
    )
    if a.out is not None:
        save(a.out, out, frozen=True)
    print(json.dumps(out, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("screen")
    ps.add_argument("--scenarios", type=Path, required=True)
    ps.add_argument("--model", type=Path, required=True)
    ps.add_argument("--env-lib", type=Path, required=True)
    ps.add_argument("--out", type=Path, required=True)
    ps.add_argument("--seeds", type=int, default=16)
    ps.add_argument("--start", type=int, default=2500000)
    ps.add_argument("--threads", type=int, default=16)
    ps.add_argument("--chunk", type=int, default=500)
    ps.add_argument("--min-wins", type=int, default=1)
    ps.add_argument("--max-wins", type=int, default=14)
    ps.add_argument("--per-group", type=int, default=2)
    ps.add_argument("--max-cases", type=int, default=160)
    ps.add_argument("--exclude-selection", type=Path)
    ps.add_argument("--seed", type=int, default=20270222)
    ps.set_defaults(fn=cmd_screen)

    pc = sub.add_parser("collect")
    pc.add_argument("--selection", type=Path, required=True)
    pc.add_argument("--scenarios", type=Path, required=True)
    pc.add_argument("--model", type=Path, required=True)
    pc.add_argument("--bench", type=Path, required=True)
    pc.add_argument("--out", type=Path, required=True)
    pc.add_argument("--threads", type=int, default=24)
    pc.add_argument("--games", type=int, default=24)
    pc.add_argument("--sims", type=int, default=512)
    pc.add_argument("--nodes", type=int, default=25000)
    pc.add_argument("--base", type=int, default=3100000)
    pc.add_argument("--limit", type=int)
    pc.add_argument("--verify", action="store_true")
    pc.add_argument("--record-top-actions", action="store_true")
    pc.add_argument("--tuning", type=str, default="", help="Optional JSON object passed as SearchTuning to bench collect")
    pc.add_argument("--shard", type=int, help="collect only cases i with i %% num-shards == shard")
    pc.add_argument("--num-shards", type=int, help="number of concurrent collect processes")
    pc.set_defaults(fn=cmd_collect)

    pr = sub.add_parser("report")
    pr.add_argument("--folder", type=Path, required=True)
    pr.add_argument("--selection", type=Path, required=True)
    pr.add_argument("--count", type=int, required=True)
    pr.add_argument("--out", type=Path)
    pr.set_defaults(fn=cmd_report)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
