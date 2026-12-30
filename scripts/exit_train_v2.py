"""Compile verified XP02-v2b Train trajectories and train cz-policy-v2 ExIt models (ExIt-V / ExIt-P+V).

Strictly Train/Val only:
- Training data comes ONLY from verified Train-only XP02 shards + live Train VectorEnv anchor rollouts.
- Validation uses ONLY val.json and val_eye.json (never Test or v2r_xp04_nj025_750).
- Enforces cz-policy-v2 Scheme A invariants (x[15] == 0.0, x[57] == 0.0) throughout.
"""

import argparse
import copy
import gzip
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from craftzero.pipeline.artifacts import canonical, load, save, sha
from craftzero.pipeline.evaluation import benchmark_case
from craftzero.rl.env import ACTIONS, INPUTS, STATS, VectorEnv
from craftzero.rl.network import SCHEMA_V2, PolicyV2
from craftzero.sim.conditions import VERSION
from craftzero.v4.export_weights import read_safetensors, write_safetensors
from craftzero.v4.sampling import context, read_cases, verify_case

SOURCE_TO_ID = {"greedy": 0, "search": 1, "mpc": 2, "finish": 3}


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def read_v2_safetensors(path: Path, device="cpu"):
    meta, tensors = read_safetensors(path)
    require(meta.get("schema") == SCHEMA_V2, f"Expected {SCHEMA_V2}, got {meta.get('schema')!r}")
    model = PolicyV2(
        width=int(meta["hidden_dim"]),
        blocks=int(meta["num_blocks"]),
        value_hidden=int(meta["value_hidden"]),
    )
    model.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in tensors.items()}, strict=True)
    return model.to(device), meta


def export_v2_safetensors(model: PolicyV2, out: Path, name: str, parent_sha: str):
    meta = {
        "schema": SCHEMA_V2,
        "encoder": "policy128_v2",
        "model_name": name,
        "input_dim": INPUTS,
        "num_actions": ACTIONS,
        "rules_version": VERSION,
        "num_blocks": model.config["blocks"],
        "hidden_dim": model.config["width"],
        "value_hidden": model.config["value_hidden"],
        "step_penalty": 0.001,
        "max_remaining_steps_scale": 40.0,
        "source_sha256": parent_sha,
    }
    state = {k: v.detach().cpu().float().contiguous().numpy() for k, v in model.state_dict().items()}
    write_safetensors(out, state, meta)


def cmd_compile(a):
    """Compile one or more verified XP02-v2b collect folders into a compact float16/float32 .npz."""
    t0 = time.perf_counter()
    obs_list = []
    mask_list = []
    pi_list = []
    is_search_list = []
    source_list = []
    outcome_list = []
    completed_list = []
    hit_list = []
    qual_list = []
    rem_list = []
    step_list = []
    sval_list = []
    group_list = []

    group_to_id = {}
    seen_episodes = set()
    shard_count = 0
    pair_count = 0
    outcome_counts = Counter()

    for folder in a.folders:
        manifest = load(folder / "manifest.json")
        require(manifest.get("schema") == SCHEMA_V2, f"Non-v2 manifest in {folder}")
        markers = sorted(p for p in folder.glob("[0-9][0-9][0-9][0-9].json"))
        require(markers, f"No shard markers found in {folder}")
        for mp in markers:
            m = load(mp)
            blob = folder / m["file"]
            require(blob.is_file() and sha(blob) == m["raw"], f"Corrupt shard {blob}")
            gname = m["group"]
            gid = group_to_id.setdefault(gname, len(group_to_id))
            label = m["label"]
            shard_count += 1
            with gzip.open(blob, "rt", encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    g, s = row["greedy"], row["search"]
                    ep_key = (label, int(s["seed"]))
                    if ep_key in seen_episodes:
                        continue
                    seen_episodes.add(ep_key)
                    pair_count += 1
                    g_hit = bool(g["hit"])
                    s_hit = bool(s["hit"])
                    if s_hit and not g_hit:
                        tag = 2  # rescued
                    elif g_hit and not s_hit:
                        tag = 3  # dropped
                    elif s_hit and g_hit:
                        tag = 1  # both win
                    else:
                        tag = 0  # both lose
                    outcome_counts[tag] += 1

                    modes = [("search", 1, s)]
                    if a.include_greedy:
                        modes.append(("greedy", 0, g))
                    for _mname, is_s, ep in modes:
                        fstep = int(ep["final"]["step"])
                        ehit = 1.0 if ep["hit"] else 0.0
                        ecomp = 1 if ep["completed"] else 0
                        equal = float(ep["quality"])
                        for d in ep["decisions"]:
                            ob = np.asarray(d["observation"], dtype=np.float32)
                            require(
                                ob.shape == (INPUTS,) and ob[15] == 0.0 and ob[57] == 0.0,
                                f"Scheme A violation in {blob}",
                            )
                            mk = np.zeros(ACTIONS, dtype=np.bool_)
                            mk[d["mask"]] = True
                            pi = np.zeros(ACTIONS, dtype=np.float32)
                            for k, p in d["policy"]:
                                pi[k] = p
                            cstep = int(d["state"]["step"])
                            rem = max(0, fstep - cstep) / 40.0
                            sv = float(d["value"]) if d["value"] is not None else float("nan")
                            obs_list.append(ob)
                            mask_list.append(mk)
                            pi_list.append(pi)
                            is_search_list.append(is_s)
                            source_list.append(SOURCE_TO_ID.get(d["source"], 4))
                            outcome_list.append(tag)
                            completed_list.append(ecomp)
                            hit_list.append(ehit)
                            qual_list.append(equal)
                            rem_list.append(rem)
                            step_list.append(cstep)
                            sval_list.append(sv)
                            group_list.append(gid)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    obs_arr = np.asarray(obs_list, dtype=np.float32)
    mask_arr = np.asarray(mask_list, dtype=np.bool_)
    pi_arr = np.asarray(pi_list, dtype=np.float16)
    is_search_arr = np.asarray(is_search_list, dtype=np.uint8)
    source_arr = np.asarray(source_list, dtype=np.uint8)
    outcome_arr = np.asarray(outcome_list, dtype=np.uint8)
    completed_arr = np.asarray(completed_list, dtype=np.uint8)
    hit_arr = np.asarray(hit_list, dtype=np.float32)
    qual_arr = np.asarray(qual_list, dtype=np.float32)
    rem_arr = np.asarray(rem_list, dtype=np.float32)
    step_arr = np.asarray(step_list, dtype=np.int16)
    sval_arr = np.asarray(sval_list, dtype=np.float32)
    group_arr = np.asarray(group_list, dtype=np.int32)

    np.savez_compressed(
        a.out,
        obs=obs_arr,
        mask=mask_arr,
        pi=pi_arr,
        is_search=is_search_arr,
        source_id=source_arr,
        outcome_tag=outcome_arr,
        completed=completed_arr,
        hit=hit_arr,
        quality=qual_arr,
        rem_steps=rem_arr,
        cur_step=step_arr,
        search_value=sval_arr,
        group_id=group_arr,
    )
    meta = dict(
        schema=SCHEMA_V2,
        folders=[str(f) for f in a.folders],
        shards=shard_count,
        pairs=pair_count,
        groups=len(group_to_id),
        total_states=int(len(obs_arr)),
        search_states=int((is_search_arr == 1).sum()),
        greedy_states=int((is_search_arr == 0).sum()),
        mcts_root_states=int(((is_search_arr == 1) & (source_arr == 1)).sum()),
        rescued_search_states=int(((is_search_arr == 1) & (outcome_arr == 2)).sum()),
        dropped_search_states=int(((is_search_arr == 1) & (outcome_arr == 3)).sum()),
        outcome_pairs={
            "both_lose": outcome_counts[0],
            "both_win": outcome_counts[1],
            "rescued": outcome_counts[2],
            "dropped": outcome_counts[3],
        },
        seconds=round(time.perf_counter() - t0, 2),
        dataset_sha=sha(a.out),
    )
    save(a.out.with_suffix(".meta.json"), meta, frozen=True)
    print(json.dumps(meta, indent=2), flush=True)


@torch.no_grad()
def collect_train_anchor(
    anchor_model: PolicyV2,
    scenarios: Path,
    env_lib: Path | None,
    device: str,
    seeds: int,
    base_seed: int,
    chunk_cases: int = 1000,
):
    """Collect fresh pure-policy Train rollouts across all 6,000 Train cases to anchor easy/eye/delineations."""
    (train_rows,) = read_cases(scenarios, "train")
    require(all(x["axis"] == "train" for x in train_rows), "Anchor requires Train only")
    cases = []
    for x in train_rows:
        verify_case(x)
        cases.append(benchmark_case(x, replace(context(x), max_steps=128)))

    obs_chunks = []
    mask_chunks = []
    hit_chunks = []
    qual_chunks = []
    rem_chunks = []
    t0 = time.perf_counter()

    for lo in range(0, len(cases), chunk_cases):
        hi = min(len(cases), lo + chunk_cases)
        sub = cases[lo:hi]
        n = len(sub) * seeds
        step_obs = []
        step_mask = []
        step_before = []
        step_alive = []
        with VectorEnv(
            canonical(sub).encode(),
            n,
            base_seed + lo,
            training=False,
            pinned=(device == "cuda"),
            feature_version=2,
            path=env_lib,
        ) as env:
            for dec_idx in range(512):
                buf = env.buf.to(device, non_blocking=env.buf.is_pinned())
                alive = buf[:, STATS + 1] == 0
                if not alive.any():
                    break
                cur_step = (
                    torch.zeros(n, dtype=torch.float32, device=device)
                    if dec_idx == 0
                    else buf[:, STATS + 5].clone()
                )
                logits, _vals = anchor_model.infer(buf)
                act = logits.argmax(dim=1)
                step_obs.append(buf[alive, :INPUTS].cpu())
                step_mask.append((buf[alive, INPUTS:STATS] > 0).cpu())
                step_before.append(cur_step[alive].cpu())
                step_alive.append(alive.cpu())
                env.step(act.byte().cpu())
                if env.buf[:, STATS + 1].all():
                    break
            else:
                raise RuntimeError("Train anchor rollout exceeded 512 ticks")
            f_hit = env.buf[:, STATS + 2].clone()
            f_qual = env.buf[:, STATS + 4].clone().clamp(0.0, 1.0)
            f_step = env.buf[:, STATS + 5].clone()

        for o, m, sb, al in zip(step_obs, step_mask, step_before, step_alive, strict=True):
            idx = al.nonzero(as_tuple=False).squeeze(1)
            obs_chunks.append(o)
            mask_chunks.append(m)
            hit_chunks.append(f_hit[idx])
            qual_chunks.append(f_qual[idx])
            rem_chunks.append(((f_step[idx] - sb).clamp(min=0.0) / 40.0))

    obs_t = torch.cat(obs_chunks, dim=0)
    mask_t = torch.cat(mask_chunks, dim=0)
    hit_t = torch.cat(hit_chunks, dim=0)
    qual_t = torch.cat(qual_chunks, dim=0)
    rem_t = torch.cat(rem_chunks, dim=0)
    require((obs_t[:, 15] == 0).all() and (obs_t[:, 57] == 0).all(), "Anchor Scheme A violation")
    print(
        f"[anchor] collected {len(obs_t):,} Train states ({len(cases)} cases x {seeds} seeds) "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return dict(obs=obs_t, mask=mask_t, hit=hit_t, quality=qual_t, rem_steps=rem_t)


def compute_ece(preds: np.ndarray, targets: np.ndarray, bins: int = 15) -> float:
    if len(preds) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    n = len(preds)
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        m = (preds >= lo) & (preds < hi if i < bins - 1 else preds <= hi)
        cnt = int(m.sum())
        if cnt:
            ece += (cnt / n) * abs(float(preds[m].mean()) - float(targets[m].mean()))
    return float(ece)


@torch.no_grad()
def evaluate_val(
    model: PolicyV2,
    val_cases: list[dict],
    val_bytes: bytes,
    eye_cases: list[dict],
    eye_bytes: bytes,
    env_lib: Path | None,
    device: str,
    seeds: int = 64,
    base_seed: int = 20270401,
):
    """Exact 619-Val + val_eye solver-free evaluation with 2x2 value calibration audit."""
    model.eval()
    m = len(val_cases)
    n = m * seeds
    p0_pred = np.zeros(n, dtype=np.float32)
    r0_pred = np.zeros(n, dtype=np.float32)
    with VectorEnv(
        val_bytes, n, base_seed, training=False, pinned=(device == "cuda"), feature_version=2, path=env_lib
    ) as env:
        for t in range(512):
            buf = env.buf.to(device, non_blocking=env.buf.is_pinned())
            logits, vals = model.infer(buf)
            if t == 0:
                p0_pred[:] = torch.sigmoid(vals[:, 1]).cpu().numpy()
                r0_pred[:] = (vals[:, 3].clamp(min=0.0) * 40.0).cpu().numpy()
            act = logits.argmax(dim=1).byte().cpu()
            env.step(act)
            if env.buf[:, STATS + 1].all():
                break
        else:
            raise RuntimeError("Val eval exceeded 512 ticks")
        st = env.buf[:, STATS:].numpy().reshape(seeds, m, -1)

    win = st[:, :, 2].astype(bool)
    comp = st[:, :, 3].astype(bool)
    steps = st[:, :, 5].astype(np.float64)
    p0 = p0_pred.reshape(seeds, m)
    r0 = r0_pred.reshape(seeds, m)

    by_group = defaultdict(list)
    reg_g = defaultdict(list)
    exp_recipe_g = defaultdict(list)
    delin_g = defaultdict(list)
    idx_38200 = []
    for j, c in enumerate(val_cases):
        g = c["group"]
        by_group[g].append(j)
        if c["expert"]:
            exp_recipe_g[g].append(j)
        else:
            reg_g[g].append(j)
        if bool(c["stats"].get("specialist", False)) and int(c["stats"].get("delineations", 0)) > 0:
            delin_g[g].append(j)
        if g == "38200":
            idx_38200.append(j)

    def macro(groups_map):
        return float(np.mean([win[:, ii].mean() for ii in groups_map.values()]))

    h128_38200 = int((steps[:, idx_38200] >= 128).sum()) if idx_38200 else 0
    win_38200 = float(win[:, idx_38200].mean()) if idx_38200 else 0.0
    case_wr = win.mean(axis=0)
    expert_recipe_arr = np.array([c["expert"] for c in val_cases], dtype=bool)
    easy_arr = case_wr >= 0.95

    brier = float(((p0 - win.astype(np.float32)) ** 2).mean())
    ece = compute_ece(p0.ravel(), win.astype(np.float32).ravel())
    bias = float((p0 - win.astype(np.float32)).mean())
    rmae = float(np.abs(r0 - steps).mean())

    buckets = {}
    for is_exp_recipe in (False, True):
        for is_easy in (True, False):
            sel = (expert_recipe_arr == is_exp_recipe) & (easy_arr == is_easy)
            if sel.any():
                pp = p0[:, sel].ravel()
                yy = win[:, sel].astype(np.float32).ravel()
                bname = f"{'expert_recipe' if is_exp_recipe else 'regular_recipe'}_{'easy' if is_easy else 'hard'}"
                buckets[bname] = dict(
                    cases=int(sel.sum()),
                    win=round(float(yy.mean()), 5),
                    ece=round(compute_ece(pp, yy), 5),
                    bias=round(float((pp - yy).mean()), 5),
                    brier=round(float(((pp - yy) ** 2).mean()), 5),
                )

    # val_eye evaluation
    em = len(eye_cases)
    en = em * seeds
    with VectorEnv(
        eye_bytes, en, base_seed + 10000, training=False, pinned=(device == "cuda"), feature_version=2, path=env_lib
    ) as env:
        for _t in range(512):
            buf = env.buf.to(device, non_blocking=env.buf.is_pinned())
            logits, _ = model.infer(buf)
            env.step(logits.argmax(dim=1).byte().cpu())
            if env.buf[:, STATS + 1].all():
                break
        else:
            raise RuntimeError("val_eye eval exceeded 512 ticks")
        est = env.buf[:, STATS:].numpy().reshape(seeds, em, -1)

    return dict(
        val_macro=round(macro(by_group), 6),
        reg_macro=round(macro(reg_g), 6),
        expert_recipe_macro=round(macro(exp_recipe_g), 6),
        use_delineations_macro=round(macro(delin_g), 6),
        val_steps=round(float(steps[comp].mean()), 3),
        val_bust=int((~comp).sum()),
        val_38200_win=round(win_38200, 5),
        val_38200_h128=h128_38200,
        val_brier=round(brier, 6),
        val_ece=round(ece, 6),
        val_bias=round(bias, 6),
        val_rem_mae=round(rmae, 4),
        buckets=buckets,
        eye_win=round(float(est[:, :, 2].mean()), 6),
        eye_bust=int((est[:, :, 3] == 0).sum()),
        eye_steps=round(float(est[:, :, 5].mean()), 3),
    )


def masked_kl_anchor(student_logits, anchor_logits, mask):
    """KL(p_anchor || p_student) restricted to legal actions."""
    s_l = student_logits.masked_fill(~mask, -1e9)
    a_l = anchor_logits.masked_fill(~mask, -1e9)
    log_p_s = F.log_softmax(s_l, dim=-1)
    log_p_a = F.log_softmax(a_l, dim=-1)
    p_a = log_p_a.exp()
    return (p_a * (log_p_a - log_p_s)).sum(dim=-1)


def masked_ce_target(logits, pi_target, mask):
    l = logits.masked_fill(~mask, -1e9)
    log_p = F.log_softmax(l, dim=-1)
    return -(pi_target * log_p).sum(dim=-1)


def cmd_train(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() and a.device == "cuda" else "cpu"
    a.out.mkdir(parents=True, exist_ok=True)

    parent_sha = sha(a.parent)
    model, parent_meta = read_v2_safetensors(a.parent, device=device)
    anchor = copy.deepcopy(model).eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    # Load compiled Train-only ExIt dataset
    raw = np.load(a.dataset)
    obs_all = torch.from_numpy(raw["obs"])
    mask_all = torch.from_numpy(raw["mask"])
    pi_all = torch.from_numpy(raw["pi"].astype(np.float32))
    is_search_all = torch.from_numpy(raw["is_search"])
    source_all = torch.from_numpy(raw["source_id"])
    outcome_all = torch.from_numpy(raw["outcome_tag"])
    completed_all = torch.from_numpy(raw["completed"])
    hit_all = torch.from_numpy(raw["hit"])
    qual_all = torch.from_numpy(raw["quality"])
    rem_all = torch.from_numpy(raw["rem_steps"])
    step_all = torch.from_numpy(raw["cur_step"].astype(np.float32))
    sval_all = torch.from_numpy(raw["search_value"])
    group_all = raw["group_id"]

    require(
        bool((obs_all[:, 15] == 0).all()) and bool((obs_all[:, 57] == 0).all()),
        "Dataset violated Scheme A (x[15]==0, x[57]==0)",
    )

    # Optional MCTS backed-up value target blend for search_value states
    eff_hit_all = hit_all.clone()
    if a.mcts_val_blend > 0.0:
        valid_sv = (is_search_all == 1) & (source_all == 1) & torch.isfinite(sval_all)
        # Recover implied p_success from root_value = p_succ * (1 - 0.001 * (step + rem))
        sf = (1.0 - 0.001 * (step_all + rem_all * 40.0)).clamp(min=0.25, max=1.0)
        mcts_ps = (sval_all / sf).clamp(0.0, 1.0)
        eff_hit_all[valid_sv] = (1.0 - a.mcts_val_blend) * hit_all[valid_sv] + a.mcts_val_blend * mcts_ps[valid_sv]

    # Group-disjoint Train / Dev split (90/10 over Train recipe groups)
    uniq_g = np.unique(group_all)
    rng = np.random.default_rng(a.seed)
    perm_g = rng.permutation(uniq_g)
    n_dev_g = max(1, int(round(len(uniq_g) * 0.10)))
    dev_groups = set(perm_g[:n_dev_g].tolist())
    is_dev = np.isin(group_all, list(dev_groups))
    tr_idx = torch.from_numpy(np.flatnonzero(~is_dev))
    dv_idx = torch.from_numpy(np.flatnonzero(is_dev))

    # Policy supervision mask & weights
    if a.policy_filter == "wins_only":
        pol_ok = (is_search_all == 1) & (completed_all == 1) & (hit_all > 0.5) & (outcome_all != 3)
    elif a.policy_filter == "non_dropped":
        pol_ok = (is_search_all == 1) & (completed_all == 1) & (outcome_all != 3)
    else:
        raise ValueError(f"Unknown policy_filter: {a.policy_filter}")
    pol_w_all = torch.zeros(len(obs_all), dtype=torch.float32)
    pol_w_all[pol_ok] = 1.0
    pol_w_all[pol_ok & (outcome_all == 2)] = a.rescued_weight
    pol_w_all[pol_ok & (source_all != 1)] *= a.non_search_weight

    # Collect live Train Anchor Rollouts from all 6,000 Train cases
    anchor_data = None
    if a.anchor_seeds > 0:
        anchor_data = collect_train_anchor(
            anchor, a.scenarios, a.env_lib, device, seeds=a.anchor_seeds, base_seed=a.seed + 50000
        )

    # Prepare Val cases for end-of-epoch monitoring (Val-only!)
    (val_rows,) = read_cases(a.scenarios, "val")
    val_cases = [benchmark_case(r, replace(context(r), max_steps=128)) for r in val_rows]
    val_bytes = canonical(val_cases).encode()
    (eye_rows,) = read_cases(a.scenarios, "val_eye")
    eye_cases = [benchmark_case(r, replace(context(r), max_steps=128)) for r in eye_rows]
    eye_bytes = canonical(eye_cases).encode()

    # Configure trainable parameters & optimizer
    if a.mode == "value":
        for name, p in model.named_parameters():
            trainable = name.startswith("v_norm.") or name.startswith("v_mlp.")
            p.requires_grad_(trainable)
        val_params = [p for p in model.parameters() if p.requires_grad]
        optim = torch.optim.AdamW(val_params, lr=a.val_lr, weight_decay=a.weight_decay)
    elif a.mode == "joint":
        trunk_params = []
        val_params = []
        for name, p in model.named_parameters():
            p.requires_grad_(True)
            if name.startswith("v_norm.") or name.startswith("v_mlp."):
                val_params.append(p)
            else:
                trunk_params.append(p)
        optim = torch.optim.AdamW(
            [
                {"params": trunk_params, "lr": a.lr},
                {"params": val_params, "lr": a.val_lr},
            ],
            weight_decay=a.weight_decay,
        )
    else:
        raise ValueError(f"Unknown mode: {a.mode}")

    steps_per_epoch = max(1, (len(tr_idx) + a.batch_size - 1) // a.batch_size)
    total_steps = steps_per_epoch * a.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=total_steps, eta_min=a.lr * 0.05)

    # Epoch 0 parent baseline
    base_val = evaluate_val(
        anchor, val_cases, val_bytes, eye_cases, eye_bytes, a.env_lib, device, seeds=a.val_seeds
    )
    print(
        f"[ep 00 BASE] macro={base_val['val_macro']:.4%} reg={base_val['reg_macro']:.4%} "
        f"exp_rec={base_val['expert_recipe_macro']:.4%} delin={base_val['use_delineations_macro']:.4%} "
        f"steps={base_val['val_steps']:.2f} bust={base_val['val_bust']} "
        f"38200_h128={base_val['val_38200_h128']} eye={base_val['eye_win']:.4%}({base_val['eye_steps']:.2f}) "
        f"brier={base_val['val_brier']:.5f} ece={base_val['val_ece']:.5f} bias={base_val['val_bias']:+.5f} "
        f"rMAE={base_val['val_rem_mae']:.3f}",
        flush=True,
    )

    history = [dict(epoch=0, val=base_val)]
    best_score = -1e9
    best_ep = 0

    anc_v_params = {
        k: v.detach().clone()
        for k, v in anchor.named_parameters()
        if k.startswith("v_norm.") or k.startswith("v_mlp.")
    }

    for ep in range(1, a.epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        perm = tr_idx[torch.randperm(len(tr_idx))]
        n_anc = len(anchor_data["obs"]) if anchor_data is not None else 0
        tr_stats = defaultdict(float)
        n_batches = 0

        for start in range(0, len(perm), a.batch_size):
            bidx = perm[start : start + a.batch_size]
            x = obs_all[bidx].to(device, non_blocking=True)
            mk = mask_all[bidx].to(device, non_blocking=True)
            pi = pi_all[bidx].to(device, non_blocking=True)
            pw = pol_w_all[bidx].to(device, non_blocking=True)
            y_hit = eff_hit_all[bidx].to(device, non_blocking=True)
            y_q = qual_all[bidx].to(device, non_blocking=True)
            y_rem = rem_all[bidx].to(device, non_blocking=True)

            logits, vals = model(x)
            loss_ps = F.binary_cross_entropy_with_logits(vals[:, 1], y_hit)
            loss_q = F.mse_loss(vals[:, 2], y_q)
            loss_rem = F.smooth_l1_loss(vals[:, 3], y_rem)
            loss_val = loss_ps + 0.5 * loss_q + 0.5 * loss_rem

            loss_pi = torch.tensor(0.0, device=device)
            loss_kl = torch.tensor(0.0, device=device)
            if a.mode == "joint":
                with torch.no_grad():
                    a_logits, _ = anchor(x)
                ce = masked_ce_target(logits, pi, mk)
                wsum = pw.sum()
                if wsum > 0:
                    loss_pi = (ce * pw).sum() / wsum
                loss_kl = masked_kl_anchor(logits, a_logits, mk).mean()

            # Mix live full-Train anchor batch
            loss_anc_val = torch.tensor(0.0, device=device)
            loss_anc_kl = torch.tensor(0.0, device=device)
            if anchor_data is not None and a.anchor_batch > 0:
                ai = torch.randint(0, n_anc, (a.anchor_batch,))
                ax = anchor_data["obs"][ai].to(device, non_blocking=True)
                amk = anchor_data["mask"][ai].to(device, non_blocking=True)
                ah = anchor_data["hit"][ai].to(device, non_blocking=True)
                aq = anchor_data["quality"][ai].to(device, non_blocking=True)
                ar = anchor_data["rem_steps"][ai].to(device, non_blocking=True)
                al, av = model(ax)
                loss_anc_val = (
                    F.binary_cross_entropy_with_logits(av[:, 1], ah)
                    + 0.5 * F.mse_loss(av[:, 2], aq)
                    + 0.5 * F.smooth_l1_loss(av[:, 3], ar)
                )
                if a.mode == "joint":
                    with torch.no_grad():
                        aa_l, _ = anchor(ax)
                    loss_anc_kl = masked_kl_anchor(al, aa_l, amk).mean()

            loss_l2 = torch.tensor(0.0, device=device)
            if a.w_val_l2 > 0.0:
                for k, p in model.named_parameters():
                    if k in anc_v_params:
                        loss_l2 = loss_l2 + F.mse_loss(p, anc_v_params[k])

            if a.mode == "value":
                loss = (
                    (1.0 - a.anchor_val_ratio) * loss_val
                    + a.anchor_val_ratio * loss_anc_val
                    + a.w_val_l2 * loss_l2
                )
            else:
                loss = (
                    a.w_policy * loss_pi
                    + a.w_anchor_kl * loss_kl
                    + a.w_anchor_batch_kl * loss_anc_kl
                    + a.w_value * ((1.0 - a.anchor_val_ratio) * loss_val + a.anchor_val_ratio * loss_anc_val)
                    + a.w_val_l2 * loss_l2
                )

            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()

            tr_stats["loss"] += float(loss.item())
            tr_stats["pi"] += float(loss_pi.item())
            tr_stats["kl"] += float(loss_kl.item())
            tr_stats["anc_kl"] += float(loss_anc_kl.item())
            tr_stats["val"] += float(loss_val.item())
            tr_stats["anc_val"] += float(loss_anc_val.item())
            n_batches += 1

        # Evaluate on held-out Train groups (Dev)
        model.eval()
        dev_ps_preds = []
        dev_hits = []
        dev_pi_ce_sum = 0.0
        dev_pi_w_sum = 0.0
        with torch.no_grad():
            for start in range(0, len(dv_idx), 4096):
                bidx = dv_idx[start : start + 4096]
                x = obs_all[bidx].to(device)
                mk = mask_all[bidx].to(device)
                pi = pi_all[bidx].to(device)
                pw = pol_w_all[bidx].to(device)
                logits, vals = model(x)
                dev_ps_preds.append(torch.sigmoid(vals[:, 1]).cpu().numpy())
                dev_hits.append(hit_all[bidx].numpy())
                if pw.sum() > 0:
                    ce = masked_ce_target(logits, pi, mk)
                    dev_pi_ce_sum += float((ce * pw).sum().item())
                    dev_pi_w_sum += float(pw.sum().item())
        dp = np.concatenate(dev_ps_preds)
        dh = np.concatenate(dev_hits)
        dev_metrics = dict(
            dev_brier=round(float(((dp - dh) ** 2).mean()), 6),
            dev_ece=round(compute_ece(dp, dh), 6),
            dev_pi_ce=round(dev_pi_ce_sum / max(1e-8, dev_pi_w_sum), 5),
        )

        # Evaluate on Val 619 + val_eye
        val_m = evaluate_val(
            model, val_cases, val_bytes, eye_cases, eye_bytes, a.env_lib, device, seeds=a.val_seeds
        )
        ep_out = a.out / f"epoch_{ep:02d}.safetensors"
        export_v2_safetensors(model, ep_out, f"{a.out.name}-ep{ep:02d}", parent_sha)

        # Selection score on Val only: for value mode lower val_brier; for joint mode higher macro (subject to eye==100%)
        if a.mode == "value":
            score = -val_m["val_brier"] - 0.5 * val_m["val_ece"]
        else:
            eye_ok = 1.0 if (val_m["eye_win"] >= 0.9999 and val_m["eye_bust"] == 0) else -1.0
            score = eye_ok * 10.0 + val_m["val_macro"] - 0.25 * val_m["val_brier"]
        if score > best_score:
            best_score = score
            best_ep = ep
            export_v2_safetensors(model, a.out / "policy.safetensors", f"{a.out.name}-best", parent_sha)

        rec = dict(
            epoch=ep,
            seconds=round(time.perf_counter() - t_ep, 1),
            train={k: round(v / max(1, n_batches), 5) for k, v in tr_stats.items()},
            dev=dev_metrics,
            val=val_m,
        )
        history.append(rec)
        print(
            f"[ep {ep:02d} {rec['seconds']:4.1f}s] pi={rec['train']['pi']:.4f} kl={rec['train']['kl']:.4f} "
            f"anc_kl={rec['train']['anc_kl']:.4f} dev_brier={dev_metrics['dev_brier']:.5f} "
            f"| VAL macro={val_m['val_macro']:.4%} ({(val_m['val_macro']-base_val['val_macro'])*100:+.3f}pp) "
            f"reg={val_m['reg_macro']:.4%} exp_rec={val_m['expert_recipe_macro']:.4%} delin={val_m['use_delineations_macro']:.4%} "
            f"steps={val_m['val_steps']:.2f} bust={val_m['val_bust']} 38200_h128={val_m['val_38200_h128']} "
            f"eye={val_m['eye_win']:.4%}({val_m['eye_steps']:.2f}) "
            f"brier={val_m['val_brier']:.5f} ece={val_m['val_ece']:.5f} bias={val_m['val_bias']:+.5f} "
            f"rMAE={val_m['val_rem_mae']:.3f}",
            flush=True,
        )

    save(
        a.out / "summary.json",
        dict(
            mode=a.mode,
            parent=str(a.parent),
            parent_sha=parent_sha,
            dataset=str(a.dataset),
            args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items() if k != "fn"},
            best_epoch=best_ep,
            history=history,
        ),
        frozen=True,
    )
    print(f"DONE best_epoch={best_ep} saved={a.out / 'policy.safetensors'}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("compile")
    pc.add_argument("--folders", type=Path, nargs="+", required=True)
    pc.add_argument("--out", type=Path, required=True)
    pc.add_argument("--include-greedy", action="store_true", default=True)
    pc.add_argument("--no-greedy", dest="include_greedy", action="store_false")
    pc.set_defaults(fn=cmd_compile)

    pt = sub.add_parser("train")
    pt.add_argument("--mode", choices=["value", "joint"], required=True)
    pt.add_argument("--parent", type=Path, required=True)
    pt.add_argument("--dataset", type=Path, required=True)
    pt.add_argument("--scenarios", type=Path, required=True)
    pt.add_argument("--env-lib", type=Path)
    pt.add_argument("--out", type=Path, required=True)
    pt.add_argument("--device", default="cuda")
    pt.add_argument("--epochs", type=int, default=8)
    pt.add_argument("--batch-size", type=int, default=1024)
    pt.add_argument("--anchor-seeds", type=int, default=2)
    pt.add_argument("--anchor-batch", type=int, default=512)
    pt.add_argument("--anchor-val-ratio", type=float, default=0.40)
    pt.add_argument("--lr", type=float, default=1e-4)
    pt.add_argument("--val-lr", type=float, default=3e-4)
    pt.add_argument("--weight-decay", type=float, default=1e-4)
    pt.add_argument("--w-policy", type=float, default=1.0)
    pt.add_argument("--w-anchor-kl", type=float, default=0.35)
    pt.add_argument("--w-anchor-batch-kl", type=float, default=1.0)
    pt.add_argument("--w-value", type=float, default=0.5)
    pt.add_argument("--w-val-l2", type=float, default=0.05)
    pt.add_argument("--mcts-val-blend", type=float, default=0.0)
    pt.add_argument("--policy-filter", choices=["non_dropped", "wins_only"], default="non_dropped")
    pt.add_argument("--rescued-weight", type=float, default=2.5)
    pt.add_argument("--non-search-weight", type=float, default=1.0)
    pt.add_argument("--val-seeds", type=int, default=64)
    pt.add_argument("--seed", type=int, default=20270501)
    pt.set_defaults(fn=cmd_train)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
