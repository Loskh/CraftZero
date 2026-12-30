"""Learn the Trained Eye logit from paired first-action rollouts on Train only."""

import argparse
import copy
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from craftzero.pipeline.artifacts import canonical, digest, save, sha
from craftzero.pipeline.evaluation import benchmark_case
from craftzero.rl.env import INPUTS, STATS, VectorEnv, at_limit, native_path
from craftzero.rl.learn import check_device, use_pinned_memory
from craftzero.rl.network import SCHEMA, load_policy
from craftzero.sim.conditions import VERSION
from craftzero.sim.constants import Action
from craftzero.v4.sampling import context, read_cases, verify_case

EYE = int(Action.TRAINED_EYE)


def build_cases(scenarios, seed, synthetic):
    (rows,) = read_cases(scenarios, "train")
    originals = []
    for x in rows:
        if x["bucket"] != "eye":
            continue
        verify_case(x)
        c = benchmark_case(x, context(x))
        originals.append({k: c[k] for k in ("axis", "label", "ctx", "miracle")})
    if not originals:
        raise ValueError("Expected Trained Eye templates in Train")
    rng = np.random.default_rng(seed)
    cases = originals.copy()
    for i in range(synthetic):
        task = copy.deepcopy(originals[rng.integers(len(originals))])
        task["label"] = f"synthetic-{i}"
        c = task["ctx"]
        # Include easy jobs, already sufficient quality, and legal openers
        # that leave too little CP to finish. Keep the original character.
        p = rng.uniform(0.05, 12) if rng.random() < 0.35 else rng.uniform(12, 75)
        q = rng.uniform(0.05, 55)
        c["target_quality"] = max(1, round(q * c["base_quality"]))
        c["starting_quality"] = c["target_quality"] if rng.random() < 0.1 else 0
        c["recipe"].update(
            recipe_id=None,
            progress=max(1, round(p * c["base_progress"])),
            quality=c["target_quality"] + 1,
        )
        cases.append(task)
    return cases, len(originals)


@torch.no_grad()
def rollout(model, cases, seed, count, eye, device, max_steps=80):
    if any(x["axis"] != "train" for x in cases):
        raise ValueError("Opening rollout outside Train")
    n = count * len(cases)
    fv = getattr(model, "feature_version", 1)
    with VectorEnv(
        at_limit(canonical(cases).encode(), max_steps),
        n,
        seed,
        training=False,
        pinned=use_pinned_memory(device),
        feature_version=fv,
    ) as env:
        first = env.buf[: len(cases)].clone()
        if not first[:, INPUTS + EYE].all():
            raise ValueError("Ineligible opening")
        limit = max(max_steps, max(x["ctx"]["max_steps"] for x in cases))
        for i in range(limit + 24):
            logits, _ = model.infer(env.buf.to(device))
            if i == 0:
                if eye:
                    action = torch.full((n,), EYE, dtype=torch.uint8)
                else:
                    logits[:, EYE] = -1e8
                    action = logits.argmax(1).byte().cpu()
            else:
                action = logits.argmax(1).byte().cpu()
            env.step(action)
            if env.buf[:, STATS + 1].all():
                return first, env.buf[:, STATS:].clone().view(count, len(cases), -1)
    raise RuntimeError("Opening rollout did not terminate")


def preferences(other, eye):
    """Prefer a reliable hit, then fewer actions. Reject observed unsafe finishes."""
    hit = eye[:, :, 2].mean(0)
    relative = hit - other[:, :, 2].mean(0)
    saved = other[:, :, 5].mean(0) - eye[:, :, 5].mean(0)
    positive = (hit == 1) & ((relative > 0) | ((relative == 0) & (saved >= 0)))
    return positive.float()


def risk_weights(eye, weight):
    if not np.isfinite(weight) or weight < 1:
        raise ValueError("Expected a finite risk weight of at least 1")
    unsafe = (eye[:, :, 3] == 0).any(0)
    return 1.0 + unsafe.float() * (weight - 1.0)


def fit(model, obs, targets, steps, lr, weights=None):
    """Binary comparison to the strongest alternative. All other rows are fixed."""
    device = obs.device
    policy_seq = model.p_head if hasattr(model, "p_head") else model.head
    head = policy_seq[-1]
    with torch.no_grad():
        hidden = policy_seq[:-1](model.blocks(model.proj(obs[:, :INPUTS])))
        logits, _ = model.infer(obs)
        logits[:, EYE] = -1e8
        barrier = logits.amax(dim=1)
        features = torch.cat((hidden, torch.ones_like(barrier[:, None])), dim=1)
        init = torch.cat((head.weight[EYE], head.bias[EYE : EYE + 1]))
    theta = torch.nn.Parameter(init.clone())
    optim = torch.optim.Adam([theta], lr=lr)
    curve = []
    for t in range(1, steps + 1):
        margin = features @ theta - barrier
        loss = (
            F.binary_cross_entropy_with_logits(margin, targets, weight=weights)
            + 0.001 * (theta - init).square().mean()
        )
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        if t == 1 and device.type == "cuda":
            if not all(
                x.is_cuda
                for x in (
                    theta,
                    theta.grad,
                    optim.state[theta]["exp_avg"],
                    optim.state[theta]["exp_avg_sq"],
                )
            ):
                raise RuntimeError("GPU optimizer state required")
        if t == 1 or t % 50 == 0 or t == steps:
            curve.append(dict(step=t, loss=loss.item()))
    if not torch.isfinite(theta).all():
        raise ValueError("Invalid opening weights")
    with torch.no_grad():
        head.weight[EYE].copy_(theta[:-1])
        head.bias[EYE].copy_(theta[-1])
    return curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20270103)
    parser.add_argument("--synthetic", type=int, default=2048)
    parser.add_argument("--base", type=int, default=710000)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--chunk", type=int, default=4)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--lr", type=float, default=0.04)
    parser.add_argument(
        "--risk-weight",
        type=float,
        default=1.0,
        help="Loss multiplier for an observed unfinished craft after Trained Eye",
    )
    parser.add_argument("--max-steps", type=int, default=80)
    a = parser.parse_args()
    if a.max_steps <= 0:
        parser.error("Expected positive max-steps")
    if not np.isfinite(a.risk_weight) or a.risk_weight < 1:
        parser.error("Expected a finite risk weight of at least 1")
    if min(a.synthetic, a.base, a.seed) < 0 or min(a.steps, a.seeds, a.chunk, a.lr) <= 0:
        parser.error("Expected nonnegative seeds and positive training counts")
    gpu = check_device("cuda")
    start = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(a.seed)
    model = load_policy(a.init, "cuda", training_cases=a.scenarios).eval()
    cases, n = build_cases(a.scenarios, a.seed, a.synthetic)
    record = dict(
        time=datetime.now(UTC).isoformat(),
        args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
        originals=n,
        train=sha(a.scenarios / "train.json"),
        cases=digest(cases),
        device=gpu,
        torch=str(torch.__version__),
        parent=sha(a.init),
        source=sha(__file__),
        environment=sha(native_path()),
    )
    save(a.out / "manifest.json", record, frozen=True)
    results = []
    for eye in (False, True):
        parts = []
        for i in range(0, a.seeds, a.chunk):
            obs, stats = rollout(
                model,
                cases,
                a.base + i,
                min(a.seeds - i, a.chunk),
                eye,
                "cuda",
                max_steps=a.max_steps,
            )
            parts.append(stats)
        results.append(torch.cat(parts))
    other, eye = results
    y = preferences(other, eye)
    if not (0 < y.sum() < len(y)):
        raise ValueError("Need both positive and negative opening examples")
    inputs = obs.cuda()
    with torch.no_grad():
        old = model.infer(inputs)[0].argmax(1).cpu() == EYE
    curve = fit(model, inputs, y.cuda(), a.steps, a.lr, risk_weights(eye, a.risk_weight).cuda())
    with torch.no_grad():
        new = model.infer(inputs)[0].argmax(1).cpu() == EYE
    torch.save(
        dict(
            schema=model.schema,
            rules=VERSION,
            config=model.config,
            model=model.state_dict(),
            manifest=sha(a.out / "manifest.json"),
        ),
        a.out / "policy.pt",
    )
    np.savez_compressed(
        a.out / "pairs.npz",
        old=old.numpy(),
        new=new.numpy(),
        labels=y.numpy(),
        other=other.numpy(),
        eye=eye.numpy(),
        obs=obs.numpy(),
    )
    stats = dict(
        positive=int(y.sum()),
        chosen=int(new.sum()),
        correct=int((new == y).sum()),
        originals_chosen=int(new[:n].sum()),
        originals_before=int(old[:n].sum()),
        unsafe_chosen=int(((eye[:, :, 3].min(0).values == 0) & new).sum()),
        seconds=time.monotonic() - start,
        peak_mib=torch.cuda.max_memory_allocated() // 2**20,
        curve=curve,
        sha=sha(a.out / "policy.pt"),
        pairs=sha(a.out / "pairs.npz"),
    )
    save(a.out / "result.json", stats, frozen=True)
    print(canonical(stats), flush=True)


if __name__ == "__main__":
    main()
