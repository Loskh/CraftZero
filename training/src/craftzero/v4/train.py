"""Resumable V4.1+ training for the canonical decomposed policy & value heads."""

import argparse
import json
import os
import shutil
import time
from copy import deepcopy
from dataclasses import asdict

import numpy as np
import torch

from craftzero.model.network import CraftResNetMLP
from craftzero.v4.encoding import schema
from craftzero.v4.evaluation import fingerprint
from craftzero.v4.losses import compute_calibration_metrics, compute_decomposed_loss
from craftzero.v4.panels import ROOT, SEED


def read(
    path,
    device,
    subset=None,
    *,
    filter_demos=False,
    policy_miss_weight=1.0,
    terminal=False,
):
    if not 0.0 <= policy_miss_weight <= 1.0:
        raise ValueError("Invalid policy miss weight")
    with np.load(path) as f:
        ids = f["rid"]
        keep = np.ones(len(ids), bool)
        if subset:
            keep = (ids == ids[-1]) if subset == "dev" else (ids != ids[-1])
        columns = ("C", "mask", "demo_pi", "y", "demo_weight") if filter_demos else ("C", "mask", "pi", "y")
        if terminal:
            if not filter_demos or "terminal" not in f:
                raise ValueError("Terminal loss requires --filter-demos and annotated data")
            valid = f["terminal"]
            if valid.dtype != bool or not valid.any(1).all() or valid[~f["mask"]].any():
                raise ValueError("Expected nonempty legal terminal labels")
            columns += ("terminal",)
        if "sample_weight" in f:
            columns += ("sample_weight",)
        override = {}
        if policy_miss_weight < 1.0:
            if not filter_demos:
                raise ValueError("Policy miss weighting requires filtered demonstrations")
            y0 = np.clip(f["y"][:, 0], 0.0, 1.0)
            hit_scale = (y0 + policy_miss_weight * (1.0 - y0)).astype(np.float32)
            override["demo_weight"] = (f["demo_weight"] * hit_scale).astype(np.float32)
        arrays = tuple(
            torch.from_numpy((override[k] if k in override else f[k])[keep]).to(device)
            for k in columns
        )
        if not keep.any():
            raise ValueError("No training or validation states")
        return arrays, set(ids[keep].tolist())


@torch.inference_mode()
def validate(model, data):
    model.eval()
    x, mask, pi, y = data[:4]
    prob, quality, steps, ce, correct = [], [], [], [], []
    for i in range(0, len(x), 1024):
        j = slice(i, i + 1024)
        out = model.forward_heads(x[j])
        logits = out.policy_logits.masked_fill(~mask[j], -1e9)
        prob.append(out.p_success)
        steps.append(out.rem_steps)
        quality.append(out.expected_quality_ratio)
        ce.append(-(pi[j] * logits.log_softmax(1)).sum(1))
        correct.append((logits.argmax(1) == pi[j].argmax(1)).float())
    pred = torch.stack([torch.cat(v) for v in (prob, steps, quality, ce, correct)], 1).cpu().numpy()
    truth = y.cpu().numpy()
    ok = truth[:, 0] > 0.5
    return dict(
        ce=float(pred[:, 3].mean()),
        agreement=float(pred[:, 4].mean()),
        step_mae=float(abs(pred[ok, 1] - truth[ok, 1]).mean()) if ok.any() else None,
        quality_mae=float(abs(pred[:, 2] - truth[:, 2]).mean()),
        **compute_calibration_metrics(pred[:, 0], truth[:, 0]),
    )


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    out = ROOT / args.name
    source = ROOT / args.data
    if args.scratch:
        args.warm = None
    old = None if args.scratch else ROOT / args.warm / "best.pt"
    train_path = source / f"train-{args.arm}.npz"
    composition = source / "composition.json"
    if composition.exists():
        replay = json.loads(composition.read_text())
        if (
            old is None
            or args.warm != replay["config"]["warm"]
            or args.smoke
            or args.arm != "mix"
            or fingerprint(old) != replay["config"]["inputs"].get(str(old))
            or any(fingerprint(source / name) != sha for name, sha in replay["outputs"].items())
        ):
            raise ValueError("Generation training must use the same policy and replay files")
    if args.anchor_kl is None:
        args.anchor_kl = 0.0 if args.scratch else 0.04
    if args.anchor_val is None:
        args.anchor_val = 0.0 if args.scratch else 0.08
    if args.terminal is None:
        args.terminal = 0.0 if args.scratch else 0.75
    w_anchor_kl = args.anchor_kl
    w_anchor_val = args.anchor_val
    has_anchor = (w_anchor_kl > 0.0) or (w_anchor_val > 0.0)
    if w_anchor_kl < 0.0 or w_anchor_val < 0.0 or (args.scratch and has_anchor):
        raise ValueError("Invalid warm-start regularization")
    model = CraftResNetMLP() if old is None else CraftResNetMLP.load_checkpoint(old)[0]
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, foreach=False)
    sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
        if getattr(args, "cosine", False)
        else None
    )
    anchor = deepcopy(model).eval().requires_grad_(False) if has_anchor else None
    dev_path = train_path if args.smoke else source / "dev-mix.npz"
    tr, train_ids = read(
        train_path,
        device,
        "train" if args.smoke else None,
        filter_demos=getattr(args, "filter_demos", False),
        policy_miss_weight=getattr(args, "policy_miss_weight", 1.0),
        terminal=bool(getattr(args, "terminal", 0.0)),
    )
    val, val_ids = read(dev_path, device, "dev" if args.smoke else None)
    if train_ids & val_ids:
        raise ValueError("Overlapping training and validation recipes")
    cfg = dict(
        **vars(args),
        torch=torch.__version__,
        hardware=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        train_sha=fingerprint(train_path),
        dev_sha=fingerprint(dev_path),
        source_sha=fingerprint(old) if old is not None else None,
        train=len(tr[0]),
        dev=len(val[0]),
        architecture=asdict(model.config),
    )
    out.mkdir(exist_ok=True, parents=True)
    stamp = out / "config.json"
    text = json.dumps(cfg, indent=2)
    if stamp.exists():
        if stamp.read_text() != text:
            raise ValueError("Training configuration mismatch")
    else:
        stamp.write_text(text)
    epochs = sorted(out.glob("epoch-*.pt"))
    start = 0
    history = []
    if epochs:
        state = torch.load(epochs[-1], map_location="cpu", weights_only=False)
        model.load_state_dict(state["state_dict"])
        opt.load_state_dict(state["optimizer"])
        if sched is not None and "scheduler" in state:
            sched.load_state_dict(state["scheduler"])
        history = state["history"]
        start = history[-1]["epoch"]
        del state
    if not history:
        history.append(dict(epoch=0, **validate(model, val)))
    use_filter_demos = bool(getattr(args, "filter_demos", False))
    use_terminal = bool(getattr(args, "terminal", 0.0))
    base_extra = int(use_filter_demos) + int(use_terminal)
    has_sw = len(tr) > 4 + base_extra
    for epoch in range(start + 1, args.epochs + 1):
        t = time.perf_counter()
        torch.manual_seed(args.seed + epoch)
        model.train()
        idx = np.random.default_rng(args.seed + epoch).permutation(len(tr[0]))
        losses = []
        for i in range(0, len(idx), args.batch):
            ids = torch.as_tensor(idx[i : i + args.batch], device=device)
            batch_tensors = tuple(a.index_select(0, ids) for a in tr)
            x, mask, pi, y = batch_tensors[:4]
            pos = 4
            p_weights = batch_tensors[pos] if use_filter_demos else None
            if use_filter_demos:
                pos += 1
            term_choices = batch_tensors[pos] if use_terminal else None
            if use_terminal:
                pos += 1
            s_weights = batch_tensors[pos] if has_sw else None
            opt.zero_grad(set_to_none=True)
            loss, stats = compute_decomposed_loss(
                model,
                x,
                mask,
                pi,
                y[:, 0],
                y[:, 1],
                y[:, 2],
                label_smoothing=0.02,
                policy_weights=p_weights,
                sample_weights=s_weights,
                anchor_model=anchor,
                w_anchor_kl=w_anchor_kl,
                w_anchor_val=w_anchor_val,
                terminal_choices=term_choices,
                w_terminal=getattr(args, "terminal", 0.0),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(stats["total_loss"])
        if sched is not None:
            sched.step()
        row = dict(
            epoch=epoch,
            loss=float(np.mean(losses)),
            **validate(model, val),
            seconds=time.perf_counter() - t,
        )
        history.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
        tmp = out / f"{os.getpid()}.tmp"
        cfg_dict = asdict(model.config)
        cfg_dict["value_mode"] = "decomposed"
        payload = dict(
            config=cfg_dict,
            schema=schema(),
            state_dict=model.state_dict(),
            meta=dict(training=cfg, epoch=epoch),
            history=history,
            optimizer=opt.state_dict(),
        )
        if sched is not None:
            payload["scheduler"] = sched.state_dict()
        torch.save(payload, tmp)
        tmp.rename(out / f"epoch-{epoch:03d}.pt")
    best = min(history[1:], key=lambda r: r["ce"] + 4.0 * r["brier"] + 1.0 * r["ece"])
    if not (out / "best.pt").exists():
        tmp = out / f"{os.getpid()}.tmp"
        shutil.copyfile(out / f"epoch-{best['epoch']:03d}.pt", tmp)
        tmp.rename(out / "best.pt")
    (out / "metrics.json").write_text(
        json.dumps(dict(history=history, best=best), indent=2, allow_nan=False)
    )


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--data", required=True)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--warm", default="exit44_soup")
    source.add_argument("--scratch", action="store_true")
    p.add_argument("--anchor-kl", type=float)
    p.add_argument("--anchor-val", type=float)
    p.add_argument("--filter-demos", action="store_true", default=argparse.SUPPRESS)
    p.add_argument("--terminal", type=float)
    p.add_argument("--policy-miss-weight", type=float, default=1.0)
    p.add_argument("--cosine", action="store_true", default=argparse.SUPPRESS)
    p.add_argument("--arm", choices=["control", "mix"], default="mix")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--lr", type=float, default=2.4e-5)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    return p


if __name__ == "__main__":
    train(parser().parse_args())
