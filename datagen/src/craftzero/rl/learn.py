"""Online clipped PPO on independent streams from the CraftZero simulator."""

import argparse
import hashlib
import json
import math
import os
import platform
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from craftzero.pipeline.artifacts import canonical, save, sha
from craftzero.sim.conditions import VERSION
from craftzero.sim.constants import Action

from .env import (
    ACTIONS,
    INPUTS,
    STATS,
    STRIDE,
    VectorEnv,
    at_limit,
    native_path,
    scenario_bytes,
    validate_ceiling,
)
from .network import SCHEMA, SCHEMA_V2, Policy, PolicyV2, load_policy
from .options import arguments


def check_device(device):
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA or ROCm GPU was requested but is unavailable")
        probe = torch.ones((64, 64), device="cuda")
        if (probe @ probe)[0, 0].item() != 64:
            raise RuntimeError("GPU matrix product failed")
        return torch.cuda.get_device_name()
    return platform.processor() or "cpu"


def use_pinned_memory(device):
    # The Windows ROCm runtime can hang while releasing locked host buffers.
    return device == "cuda" and not (os.name == "nt" and torch.version.hip)


@torch.no_grad()
def greedy_games(model, data, cases, seeds, base, device, *, env_lib=None):
    n = seeds * len(cases)
    fv = getattr(model, "feature_version", 1)
    with VectorEnv(
        data,
        n,
        base,
        training=False,
        pinned=use_pinned_memory(device),
        feature_version=fv,
        path=env_lib,
    ) as env:
        for _ in range(max(512, max(c["ctx"]["max_steps"] for c in cases) + 24)):
            scores, _ = model.infer(env.buf.to(device))
            env.step(scores.argmax(-1).byte().cpu())
            if env.buf[:, STATS + 1].all():
                break
        else:
            raise RuntimeError("Unterminated validation game")
        return env.buf[:, STATS:].reshape(seeds, len(cases), -1)


def evaluate(model, data, seeds, base, device, *, env_lib=None):
    cases = json.loads(data)
    stats = greedy_games(model, data, cases, seeds, base, device, env_lib=env_lib)
    cap = torch.tensor([x["ctx"]["stats"]["level"] == 100 for x in cases])
    expert = torch.tensor([x["ctx"]["recipe"]["is_expert"] for x in cases])
    metrics = {}
    for name, mask in (
        ("all", cap | ~cap),
        ("cap", cap),
        ("expert", cap & expert),
        ("regular", cap & ~expert),
        ("level", ~cap),
    ):
        if mask.any():
            rows = stats[:, mask]
            metrics[name] = dict(
                n=rows.shape[0] * rows.shape[1],
                win=rows[:, :, 2].mean().item(),
                bust=(1.0 - rows[:, :, 3]).mean().item(),
                quality=rows[:, :, 4].mean().item(),
                steps=rows[:, :, 5].mean().item(),
            )
    return metrics


def replay_subset(model, data, base, device, *, env_lib=None):
    """Resample starts only. No actions or targets from the probe enter PPO."""
    cases = json.loads(data)
    if not cases or any(c["axis"] != "train" for c in cases):
        raise ValueError("Hard replay requires Train cases only")
    stats = greedy_games(model, data, cases, 16, base, device, env_lib=env_lib)
    wins = stats[:, :, 2].sum(0).int().tolist()
    # Require evidence of feasibility and at least two failures.
    indices = [i for i, n in enumerate(wins) if 1 <= n <= 14]
    if not indices:
        raise ValueError("No Train cases with 1–14 wins from 16 probes")
    return dict(base=base, seeds=16, wins=wins, indices=indices)


def targets(
    stats,
    values,
    step_cost,
    lam,
    bust_penalty=0.0,
    miss_penalty=0.0,
    actions=None,
    observe_cost=0.0,
):
    """Undiscounted, episodic lambda returns. Never bootstrap across a reset."""
    done, win, q, inc = (stats[:, :, j] for j in (1, 2, 4, 8))
    reward = stats[:, :, 0] - step_cost * (0.2 + 0.8 * inc)
    if observe_cost > 0.0 and actions is not None:
        reward = reward - observe_cost * (actions == int(Action.OBSERVE)).to(reward.dtype)
    if bust_penalty:
        # Completion and reaching target quality are distinct terminal events.
        reward = reward - bust_penalty * done * (1 - stats[:, :, 3])
    if miss_penalty:
        reward = reward - miss_penalty * done * (1 - win)
    pay = torch.stack([reward, win, q * done, inc / 40], dim=-1)
    continuation = (1 - done).unsqueeze(-1)
    delta = pay + continuation * values[1:] - values[:-1]
    adv = torch.empty_like(delta)
    tail = torch.zeros_like(delta[0])
    for t in reversed(range(delta.shape[0])):
        tail = delta[t] + lam * continuation[t] * tail
        adv[t] = tail
    return values[:-1] + adv, adv[:, :, 0]


def late_policy_weights(frames, factor, max_steps=80):
    """Use remaining steps in the pre-action observation, never the episode outcome."""
    # policy128[15] is the fraction of the step budget left. In particular a reset in the
    # next row must not hide the final decision of the previous craft.
    late = frames[..., 15] <= 16 / max_steps
    # Normalize across the rollout, preserving the relative weight between
    # shuffled minibatches. Only the actor uses these weights.
    weights = torch.where(late, 1.0, 1.0 / factor)
    return (weights / weights.mean()).flatten(), late.sum()


def decode(raw):
    return torch.stack((raw[:, 0], raw[:, 1].sigmoid(), raw[:, 2], raw[:, 3]), dim=-1)


def condition_openers(frame, draws, fraction, *, first=False):
    """Expose the critic and follow-up policy to rare long-work openings.

    Each draw applies to a new game only. Retain the recorded mask during
    optimization so a forced action has log probability zero in both passes.
    """
    legal = frame[:, INPUTS:STATS]
    at_reset = torch.ones_like(draws, dtype=torch.bool) if first else frame[:, STATS + 1].bool()
    eligible = at_reset & (frame[:, 0] >= 39 / 25) & legal[:, Action.MUSCLE_MEMORY].bool()
    selected = eligible & (draws < fraction)
    # Preserve the original legality of Muscle Memory, including on unselected rows.
    i = int(Action.MUSCLE_MEMORY)
    legal[:, :i].masked_fill_(selected[:, None], 0)
    legal[:, i + 1 :].masked_fill_(selected[:, None], 0)
    return torch.stack((eligible.sum(), selected.sum()))


def load_exit_buffers(
    path: Path,
    schema: str,
    device: str,
    *,
    wins_only: bool,
    rescued_weight: float,
    load_val: bool = True,
    target_temp: float = 1.0,
):
    """Load verified Train-only ExIt search states onto device for auxiliary ExIt updates.

    The value buffer is None unless load_val is set. A target_temp other than 1 raises
    the legal policy targets to 1 / target_temp and renormalizes them.
    """
    if not math.isfinite(target_temp) or target_temp <= 0:
        raise ValueError("ExIt target temperature must be finite and positive")
    raw = np.load(path)
    obs = raw["obs"].astype(np.float32)
    mask = raw["mask"].astype(np.bool_)
    pi = raw["pi"].astype(np.float32)
    is_search = raw["is_search"] == 1
    completed = raw["completed"] == 1
    outcome = raw["outcome_tag"]
    hit = raw["hit"].astype(np.float32)
    qual = raw["quality"].astype(np.float32)
    rem = raw["rem_steps"].astype(np.float32)
    if schema == SCHEMA_V2:
        if not (np.all(obs[:, 15] == 0.0) and np.all(obs[:, 57] == 0.0)):
            raise ValueError("ExIt dataset violated cz-policy-v2 Scheme A (x[15]==0, x[57]==0)")
    val_sel = is_search
    pol_sel = is_search & completed & (outcome != 3)
    if wins_only:
        pol_sel = pol_sel & (hit > 0.5)
    if not pol_sel.any() or not val_sel.any():
        raise ValueError("ExIt dataset has empty policy or value subset")
    target, legal = pi[pol_sel], mask[pol_sel]
    if not (
        np.all(np.isfinite(target))
        and np.all(target >= 0.0)
        and np.allclose(target.sum(axis=-1), 1.0, atol=1e-3)
    ):
        raise ValueError("ExIt policy targets must be finite, nonnegative and sum to 1")
    if np.any(target[~legal] > 1e-6):
        raise ValueError("ExIt policy targets put mass on illegal actions")
    if target_temp != 1.0:
        t = np.where(legal, np.maximum(target.astype(np.float32), 0.0), 0.0)
        t = np.power(t, 1.0 / target_temp, where=t > 0.0, out=np.zeros_like(t))
        row_sum = t.sum(axis=-1, keepdims=True)
        if not np.all(row_sum > 0.0):
            raise ValueError("ExIt target temperature underflows a policy target to zero")
        target = np.divide(t, row_sum, out=np.zeros_like(t), where=row_sum > 0.0)
    pol_w = np.where(outcome[pol_sel] == 2, float(rescued_weight), 1.0).astype(np.float32)
    pol_buf = dict(
        obs=torch.from_numpy(obs[pol_sel]).to(device),
        mask=torch.from_numpy(mask[pol_sel]).to(device),
        # Drop tolerated rounding residue, which the -1e8 logit mask would magnify.
        pi=torch.from_numpy(np.where(legal, target, 0.0).astype(np.float32)).to(device),
        weight=torch.from_numpy(pol_w).to(device),
    )
    val_buf = None
    if load_val:
        val_buf = dict(
            obs=torch.from_numpy(obs[val_sel]).to(device),
            hit=torch.from_numpy(hit[val_sel]).to(device),
            aux=torch.from_numpy(np.stack((qual[val_sel], rem[val_sel]), axis=1)).to(device),
        )
    return pol_buf, val_buf


class Learner:
    def __init__(self, args, env, model, exit_buffers=None):
        self.args = a = args
        self.env, self.model = env, model
        self.exit_pol, self.exit_val = exit_buffers if exit_buffers is not None else (None, None)
        self.optim = torch.optim.Adam(model.parameters(), lr=a.lr, eps=1e-5)
        self.lr = a.lr
        self.frames = torch.empty(a.horizon + 1, a.envs, STRIDE, device=a.device)
        self.actions = torch.empty(a.horizon, a.envs, device=a.device, dtype=torch.long)
        self.logp = torch.empty(a.horizon, a.envs, device=a.device)
        self.values = torch.empty(a.horizon + 1, a.envs, 4, device=a.device)
        self.frames[0].copy_(env.buf)
        self.first_frame = True
        self.opening_rng = None
        if a.muscle_open:
            self.opening_rng = torch.Generator(device=a.device)
            self.opening_rng.manual_seed(a.seed ^ 0x1A32)
        self.exit_rng = None
        if exit_buffers is not None:
            self.exit_rng = torch.Generator(device=a.device)
            self.exit_rng.manual_seed(a.seed ^ 0x5E17)

    @torch.no_grad()
    def collect(self, difficulty):
        a = self.args
        with torch.autocast(a.device, dtype=torch.bfloat16, enabled=a.precision == "bf16"):
            if self.opening_rng is not None:
                draws = torch.rand(a.horizon, a.envs, device=a.device, generator=self.opening_rng)
                self.openings = torch.zeros(2, device=a.device, dtype=torch.long)
            for i in range(a.horizon):
                if self.opening_rng is not None:
                    self.openings += condition_openers(
                        self.frames[i], draws[i], a.muscle_open, first=self.first_frame
                    )
                    self.first_frame = False
                logits, raw = self.model.infer(self.frames[i])
                act = (logits - torch.empty_like(logits).exponential_().log_()).argmax(1)
                host = act.byte().cpu()
                self.actions[i] = act
                self.logp[i] = logits.log_softmax(dim=1).gather(1, act[:, None]).squeeze(1)
                self.values[i] = decode(raw)
                obs = self.env.step(host, difficulty, a.synthetic)
                self.frames[i + 1].copy_(obs, non_blocking=obs.is_pinned())
            self.values[-1] = decode(self.model.infer(self.frames[-1])[1])
        stats = self.frames[1:, :, STATS:]
        ret, adv = targets(
            stats,
            self.values,
            a.step_cost,
            a.gae,
            a.bust_penalty,
            a.miss_penalty,
            actions=self.actions,
            observe_cost=a.observe_cost,
        )
        sd, avg = torch.std_mean(adv, unbiased=False)
        if getattr(a, "group_adv_norm", False):
            # Normalize separately by pure-MDP force_normal dynamics flag x[56]
            fn = self.frames[:-1, :, 56] > 0.5
            norm = torch.empty_like(adv)
            for grp in (fn, ~fn):
                if grp.any():
                    gsd, gavg = torch.std_mean(adv[grp], unbiased=False)
                    norm[grp] = (adv[grp] - gavg) / (gsd + 1e-6)
            flat_adv = norm.flatten()
        else:
            flat_adv = ((adv - avg) / (sd + 1e-6)).flatten()
        if a.late_policy_weight != 1.0:
            weights, self.late_count = late_policy_weights(
                self.frames[:-1], a.late_policy_weight, a.max_steps
            )
            flat_adv = flat_adv * weights
        return ret.view(-1, 4), flat_adv, sd

    def update(self, ret, adv, entropy_coef):
        a = self.args
        n = a.envs * a.horizon
        x = self.frames[:-1].view(n, STRIDE)
        action, old = self.actions.flatten(), self.logp.flatten()
        metrics = []
        for _ in range(a.epochs):
            for idx in torch.randperm(n, device=a.device).split(a.batch):
                with torch.autocast(a.device, dtype=torch.bfloat16, enabled=a.precision == "bf16"):
                    logits, raw = self.model.infer(torch.index_select(x, 0, idx))
                logs = logits.log_softmax(dim=-1)
                chosen = logs.gather(1, action[idx, None]).squeeze(1)
                log_ratio = chosen - old[idx]
                ratio = log_ratio.exp()
                grad = adv[idx]
                pg = -torch.minimum(grad * ratio, grad * ratio.clamp(1 - a.clip, 1 + a.clip)).mean()
                entropy = -(logs.exp() * logs).sum(dim=1).mean()
                target = ret[idx]
                v_loss = F.mse_loss(raw[:, 0], target[:, 0])
                success = F.binary_cross_entropy_with_logits(
                    raw[:, 1], target[:, 1].clamp(0.0, 1.0)
                )
                aux = F.mse_loss(raw[:, 2:], target[:, 2:])
                loss = (
                    pg
                    - entropy_coef * entropy
                    + v_loss
                    + a.win_bce_weight * success
                    + 0.5 * aux
                )
                self.optim.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optim.step()
                with torch.no_grad():
                    metrics.append(
                        torch.stack(
                            (
                                pg,
                                entropy,
                                v_loss,
                                success,
                                aux,
                                (ratio - 1 - log_ratio).mean(),
                                ((ratio - 1).abs() > a.clip).float().mean(),
                                norm,
                            )
                        )
                    )
        summary = torch.stack(metrics).mean(0).tolist()
        keys = ("pg", "entropy", "value_mse", "win_bce", "aux_mse", "kl", "clipped", "grad")
        return dict(zip(keys, summary, strict=True))

    def aux_exit_update(self):
        """PPG-style ExIt phase run after PPO, so PPO's KL and adaptive LR never see it.

        A KL anchor to the post-PPO policy on rollout states limits how far ExIt moves it.
        """
        a = self.args
        amp = dict(device_type=a.device, dtype=torch.bfloat16, enabled=a.precision == "bf16")
        x = self.frames[:-1].view(-1, STRIDE)
        picks = torch.randint(
            len(x), (a.exit_steps, a.exit_batch), generator=self.exit_rng, device=a.device
        )
        # Snapshot both policy and value references before ExIt moves the shared trunk.
        refs = []
        with torch.no_grad(), torch.autocast(**amp):
            for idx in picks:
                r_logits, r_vals = self.model.infer(x[idx])
                refs.append((r_logits.log_softmax(dim=-1), r_vals.float()))
        metrics = []
        for idx, (ref, ref_vals) in zip(picks, refs, strict=True):
            exit_pi_loss = exit_val_loss = disagree = torch.zeros((), device=a.device)
            with torch.autocast(**amp):
                cur_logits, cur_vals = self.model.infer(x[idx])
            logs = cur_logits.log_softmax(dim=-1)
            anchor = (ref.exp() * (ref - logs)).sum(dim=-1).mean()
            v_anchor = F.mse_loss(cur_vals.float(), ref_vals)
            if self.exit_pol is not None and a.exit_pi_weight > 0:
                eb = torch.randint(
                    len(self.exit_pol["obs"]),
                    (a.exit_batch,),
                    generator=self.exit_rng,
                    device=a.device,
                )
                ex_obs = self.exit_pol["obs"][eb]
                ex_mk = self.exit_pol["mask"][eb]
                ex_pi = self.exit_pol["pi"][eb]
                ex_w = self.exit_pol["weight"][eb]
                with torch.autocast(**amp):
                    ex_logits = (
                        self.model(ex_obs)[0]
                        if isinstance(self.model, PolicyV2)
                        else self.model(ex_obs)[:, :ACTIONS]
                    )
                ex_logits = ex_logits.float().masked_fill(~ex_mk, -1e8)
                differ = ex_pi.argmax(dim=-1) != ex_logits.detach().argmax(dim=-1)
                disagree = differ.float().mean()
                if a.exit_divergence_only:
                    ex_w = ex_w * differ
                ce = -(ex_pi * ex_logits.log_softmax(dim=-1)).sum(dim=-1)
                # With no disagreement both sums are zero, so the loss is zero.
                exit_pi_loss = (ce * ex_w).sum() / ex_w.sum().clamp_min(1e-8)
            if self.exit_val is not None and a.exit_val_weight > 0:
                eb = torch.randint(
                    len(self.exit_val["obs"]),
                    (a.exit_batch,),
                    generator=self.exit_rng,
                    device=a.device,
                )
                ex_obs = self.exit_val["obs"][eb]
                ex_hit = self.exit_val["hit"][eb]
                ex_aux = self.exit_val["aux"][eb]
                with torch.autocast(**amp):
                    ex_raw = (
                        self.model(ex_obs)[1]
                        if isinstance(self.model, PolicyV2)
                        else self.model(ex_obs)[:, ACTIONS : ACTIONS + 4]
                    )
                ex_raw = ex_raw.float()
                exit_val_loss = F.binary_cross_entropy_with_logits(
                    ex_raw[:, 1], ex_hit
                ) + 0.5 * F.mse_loss(ex_raw[:, 2:], ex_aux)
            loss = (
                a.exit_pi_weight * exit_pi_loss
                + a.exit_val_weight * exit_val_loss
                + a.exit_anchor_kl * (anchor + 0.5 * v_anchor)
            )
            self.optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optim.step()
            metrics.append(torch.stack((exit_pi_loss, exit_val_loss, anchor, disagree)).detach())
        summary = torch.stack(metrics).mean(0).tolist()
        keys = ("exit_pi", "exit_val", "exit_anchor_kl", "exit_disagree_frac")
        return dict(zip(keys, summary, strict=True))

    def iteration(self, difficulty, entropy_coef):
        t = time.perf_counter()
        ret, adv, sd = self.collect(difficulty)
        stats = self.frames[1:, :, STATS:]
        sums = (stats * stats[:, :, 1:2]).sum((0, 1)).tolist()
        collect_s = time.perf_counter() - t
        metrics = self.update(ret, adv, entropy_coef)
        if self.exit_pol is not None or self.exit_val is not None:
            metrics.update(self.aux_exit_update())
        else:
            metrics.update(exit_pi=0.0, exit_val=0.0)
        self.frames[0].copy_(self.frames[-1])
        if self.args.late_policy_weight != 1.0:
            metrics["late_decisions"] = self.late_count.item()
        if self.opening_rng is not None:
            metrics["eligible_openings"], metrics["muscle_openings"] = self.openings.tolist()
        metrics.update(
            lr=self.lr,
            adv_std=sd.item(),
            games=int(sums[1]),
            win=sums[2] / max(1, sums[1]),
            bust=1 - sums[3] / max(1, sums[1]),
            quality=sums[4] / max(1, sums[1]),
            steps=sums[5] / max(1, sums[1]),
            original=sums[6] / max(1, sums[1]),
            collect_s=collect_s,
            total_s=time.perf_counter() - t,
        )
        a = self.args
        if metrics["kl"] > a.kl * 1.4:
            self.lr = max(a.min_lr, self.lr * 0.8)
        elif metrics["kl"] < a.kl * 0.65:
            self.lr = min(a.max_lr, self.lr * 1.08)
        for group in self.optim.param_groups:
            group["lr"] = self.lr
        return metrics


def now():
    return datetime.now(UTC).isoformat()


def run(a):
    if (
        a.envs * a.horizon % a.batch
        or min(a.horizon, a.batch, a.epochs, a.updates, a.save_every) < 1
    ):
        raise ValueError("The minibatch must divide envs * horizon and counts must be positive")
    if not (
        0 <= a.muscle_open <= 1
        and 0 <= a.long_progress <= 1
        and 0 <= a.leveling <= 1
        and a.long_progress + a.leveling <= 1
        and 0 <= a.synthetic <= 1
        and 0 <= a.hard_replay <= 1
        and 0 <= a.condition_dropout <= 1
        and 0 <= a.normal_jitter <= 1
        and 0 <= a.difficulty <= 1
        and 0 <= a.gae <= 1
    ):
        raise ValueError("Expected probabilities in [0, 1]")
    if a.extra_blocks and not a.init:
        raise ValueError("Use --blocks for a new model. --extra-blocks requires --init.")
    if a.hard_replay and (not a.init or a.synthetic == 1):
        raise ValueError("--hard-replay requires --init and some real Train cases")
    if not math.isfinite(a.bust_penalty) or a.bust_penalty < 0:
        raise ValueError("--bust-penalty must be finite and nonnegative")
    if not math.isfinite(a.miss_penalty) or a.miss_penalty < 0:
        raise ValueError("--miss-penalty must be finite and nonnegative")
    if not math.isfinite(a.observe_cost) or a.observe_cost < 0:
        raise ValueError("--observe-cost must be finite and nonnegative")
    if a.exit_steps < 1:
        raise ValueError("--exit-steps must be positive")
    if not math.isfinite(a.exit_target_temp) or a.exit_target_temp <= 0:
        raise ValueError("--exit-target-temp must be finite and positive")
    if not math.isfinite(a.exit_anchor_kl) or a.exit_anchor_kl < 0:
        raise ValueError("--exit-anchor-kl must be finite and nonnegative")
    if not 1 <= a.late_policy_weight <= 1 / torch.finfo(torch.float32).tiny:
        raise ValueError("--late-policy-weight must be at least 1 with a normal FP32 reciprocal")
    if a.schema == SCHEMA_V2 and a.late_policy_weight != 1.0:
        raise ValueError("--late-policy-weight is incompatible with time-homogeneous cz-policy-v2")
    validate_ceiling(a.quality_ceiling, a.synthetic, a.long_progress, a.leveling)
    name = check_device(a.device)
    a.out.mkdir(exist_ok=False, parents=True)
    torch.manual_seed(a.seed)
    train = scenario_bytes(a.scenarios, "train")
    val = scenario_bytes(a.scenarios, "val") if a.eval_seeds else None
    if a.init:
        model = load_policy(
            a.init, a.device, training_cases=a.scenarios, expected_schema=a.schema
        )
    elif a.schema == SCHEMA_V2:
        model = PolicyV2(a.width, a.blocks, a.value_hidden).to(a.device)
    else:
        model = Policy(a.width, a.blocks).to(a.device)
    if a.extra_blocks:
        model.extend(a.extra_blocks)
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    env_lib = a.env_lib or native_path()
    record = dict(
        time=now(),
        schema=model.schema,
        rules=VERSION,
        args=cfg,
        network=model.config,
        parameters=sum(p.numel() for p in model.parameters()),
        parent=sha(a.init) if a.init else None,
        train=hashlib.sha256(train).hexdigest(),
        val=hashlib.sha256(val).hexdigest() if val else None,
        environment=sha(env_lib),
        device=name,
        torch=str(torch.__version__),
        threads=os.environ.get("RAYON_NUM_THREADS"),
        source={p.name: sha(p) for p in Path(__file__).parent.glob("*.py")},
    )
    if a.exit_dataset is not None:
        record["exit_dataset"] = sha(a.exit_dataset)
    if a.max_steps != 80:
        # Keep the canonical Train and Val hashes above for split and ancestry
        # checks. Record the exact bytes actually passed to the simulator too.
        train = at_limit(train, a.max_steps)
        val = at_limit(val, a.max_steps) if val else None
        record["effective"] = dict(
            train=hashlib.sha256(train).hexdigest(),
            val=hashlib.sha256(val).hexdigest() if val else None,
        )
    indices = []
    if a.hard_replay:
        subset = replay_subset(model, train, a.seed + 1_000_000, a.device, env_lib=env_lib)
        indices = subset["indices"]
        save(a.out / "replay.json", subset, frozen=True)
        record["replay"] = dict(count=len(indices), sha=sha(a.out / "replay.json"))
    save(a.out / "manifest.json", record, frozen=True)
    print(canonical(record), flush=True)
    exit_buffers = None
    if a.exit_dataset is not None and (a.exit_pi_weight > 0 or a.exit_val_weight > 0):
        exit_buffers = load_exit_buffers(
            a.exit_dataset,
            model.schema,
            a.device,
            wins_only=a.exit_wins_only,
            rescued_weight=a.exit_rescued_weight,
            load_val=a.exit_val_weight > 0,
            target_temp=a.exit_target_temp,
        )
    with (
        VectorEnv(
            train,
            a.envs,
            a.seed,
            training=True,
            difficulty=a.difficulty,
            synthetic=a.synthetic,
            pinned=use_pinned_memory(a.device),
            long_progress=a.long_progress,
            leveling=a.leveling,
            quality_ceiling=a.quality_ceiling,
            hard_replay=a.hard_replay,
            replay_indices=indices,
            feature_version=model.feature_version,
            condition_dropout=a.condition_dropout,
            normal_jitter=a.normal_jitter,
            path=env_lib,
        ) as env,
        (a.out / "updates.jsonl").open("x", encoding="utf-8") as stream,
    ):
        learner = Learner(a, env, model, exit_buffers=exit_buffers)
        start = time.perf_counter()
        for step in range(1, a.updates + 1):
            d = a.difficulty + (1 - a.difficulty) * min(1, step / max(1, a.ramp))
            ent = a.entropy + (a.end_entropy - a.entropy) * min(1, step / max(1, a.anneal))
            metrics = learner.iteration(d, ent)
            frames = step * a.envs * a.horizon
            metrics.update(
                update=step,
                frames=frames,
                long_games_cumulative=env.completed_long(),
                leveling_games_cumulative=env.completed_leveling(),
                replay_games_cumulative=env.completed_replay(),
                time=now(),
                difficulty=d,
                entropy_coef=ent,
                fps=frames / (time.perf_counter() - start),
            )
            if a.device == "cuda":
                if step == 1:
                    states = learner.optim.state
                    params = list(model.parameters())
                    # The ExIt phase runs last and leaves no grad on heads it does not train.
                    aux = exit_buffers is not None
                    if not all(
                        p.is_cuda
                        and (aux if p.grad is None else p.grad.is_cuda)
                        and states[p]["exp_avg"].is_cuda
                        and states[p]["exp_avg_sq"].is_cuda
                        for p in params
                    ):
                        raise RuntimeError("Optimizer state or gradients outside GPU")
                    metrics["gpu_parameters_verified"] = len(params)
                metrics["allocated_mib"] = torch.cuda.max_memory_allocated() // 2**20
            if step % a.save_every == 0 or step == a.updates:
                path = a.out / f"policy-{step:06}.pt"
                temp = path.with_suffix(".partial")
                torch.save(
                    dict(
                        schema=model.schema,
                        rules=VERSION,
                        config=model.config,
                        model=model.state_dict(),
                        update=step,
                        frames=frames,
                        manifest=sha(a.out / "manifest.json"),
                    ),
                    temp,
                )
                temp.replace(path)
                metrics["checkpoint"] = sha(path)
                if val:
                    metrics["val"] = evaluate(
                        model, val, a.eval_seeds, a.eval_base, a.device, env_lib=env_lib
                    )
            line = canonical(metrics)
            print(line, file=stream, flush=True)
            if step % 10 == 0 or step <= 2 or "checkpoint" in metrics:
                print(line, flush=True)
    if a.device == "cuda":
        torch.cuda.synchronize()
    print(f"Completed {a.updates} updates at {now()}", flush=True)
    return 0


if __name__ == "__main__":
    run(arguments(argparse.ArgumentParser()).parse_args())
