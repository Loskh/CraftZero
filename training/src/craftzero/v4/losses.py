from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from craftzero.model.network import CraftResNetMLP


def masked_policy_ce(
    logits: torch.Tensor,
    target_probs: torch.Tensor,
    legal_masks: torch.Tensor,
    label_smoothing: float,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    masked_logits = logits.masked_fill(~legal_masks, -1e9)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    if label_smoothing > 0.0:
        legal_f = legal_masks.float()
        uniform = legal_f / legal_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        smoothed = (1.0 - label_smoothing) * target_probs + label_smoothing * uniform
    else:
        smoothed = target_probs
    per_state = -(smoothed * log_probs).sum(dim=-1)
    if sample_weights is None:
        return per_state.mean()
    return (per_state * sample_weights).sum() / sample_weights.sum().clamp_min(1e-8)


def allowed_mass_loss(logits, legal, preferred):
    """Negative log probability of any preferred legal action on informative rows."""
    preferred = preferred & legal
    valid = preferred.any(-1) & (legal & ~preferred).any(-1)
    normal = torch.logsumexp(logits.masked_fill(~legal, -1e9), dim=-1)
    desired = torch.logsumexp(logits.masked_fill(~preferred, -1e9), dim=-1)
    return ((normal - desired) * valid).sum() / valid.sum().clamp_min(1)


def _weighted_mean(values: torch.Tensor, weights: torch.Tensor | None) -> torch.Tensor:
    if weights is None:
        return values.mean()
    return (values * weights).sum() / weights.sum().clamp_min(1e-8)


def compute_decomposed_loss(
    model: CraftResNetMLP,
    x: torch.Tensor,
    legal_masks: torch.Tensor,
    pi_tgt: torch.Tensor,
    target_met: torch.Tensor,
    rem_steps_tgt: torch.Tensor,
    qual_tgt: torch.Tensor,
    *,
    label_smoothing: float = 0.02,
    w_policy: float = 1.0,
    policy_weights: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    w_p_success: float = 1.0,
    w_rem_steps: float = 0.25,
    w_qual: float = 0.5,
    anchor_model: CraftResNetMLP | None = None,
    w_anchor_kl: float = 0.0,
    w_anchor_val: float = 0.0,
    terminal_choices: torch.Tensor | None = None,
    w_terminal: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Multi-head loss for V4.1+ decomposed policy/value training and ExIt."""
    out = model.forward_heads(x)
    eff_policy_weights = (
        policy_weights * sample_weights
        if (policy_weights is not None and sample_weights is not None)
        else (policy_weights if policy_weights is not None else sample_weights)
    )
    loss_p = masked_policy_ce(
        out.policy_logits, pi_tgt, legal_masks, label_smoothing, eff_policy_weights
    )
    loss_ps = _weighted_mean(
        F.binary_cross_entropy_with_logits(out.p_success_logits, target_met, reduction="none"),
        sample_weights,
    )
    succ_mask = target_met > 0.5
    if bool(succ_mask.any()):
        rem_per = F.smooth_l1_loss(
            out.rem_steps[succ_mask], rem_steps_tgt[succ_mask], beta=2.0, reduction="none"
        )
        rem_w = sample_weights[succ_mask] if sample_weights is not None else None
        loss_rem = _weighted_mean(rem_per, rem_w)
    else:
        loss_rem = torch.zeros((), dtype=x.dtype, device=x.device)
    loss_q = _weighted_mean(
        F.smooth_l1_loss(out.expected_quality_ratio, qual_tgt, reduction="none"),
        sample_weights,
    )
    total = w_policy * loss_p + w_p_success * loss_ps + w_rem_steps * loss_rem + w_qual * loss_q

    anchor_kl_val = 0.0
    anchor_val_val = 0.0
    if anchor_model is not None and (w_anchor_kl > 0.0 or w_anchor_val > 0.0):
        with torch.no_grad():
            anchor_out = anchor_model.forward_heads(x)
        if w_anchor_kl > 0.0:
            log_p_model = F.log_softmax(out.policy_logits.masked_fill(~legal_masks, -1e9), dim=-1)
            log_p_anchor = F.log_softmax(
                anchor_out.policy_logits.masked_fill(~legal_masks, -1e9), dim=-1
            )
            p_anchor = log_p_anchor.exp()
            kl_terms = torch.where(
                legal_masks,
                p_anchor * (log_p_anchor - log_p_model),
                torch.zeros_like(p_anchor),
            )
            loss_anchor_kl = kl_terms.sum(dim=-1).mean()
            total = total + w_anchor_kl * loss_anchor_kl
            anchor_kl_val = max(0.0, float(loss_anchor_kl.item()))
        if w_anchor_val > 0.0:
            p_a = anchor_out.p_success.detach()
            bce_m = F.binary_cross_entropy_with_logits(out.p_success_logits, p_a)
            bce_a = F.binary_cross_entropy_with_logits(anchor_out.p_success_logits, p_a)
            rem_scale = max(float(model.config.max_remaining_steps_scale), 1.0)
            loss_anchor_val = (
                (bce_m - bce_a)
                + 0.5
                * F.smooth_l1_loss(
                    out.rem_steps / rem_scale,
                    anchor_out.rem_steps.detach() / rem_scale,
                    beta=0.05,
                )
                + 0.5
                * F.smooth_l1_loss(
                    out.expected_quality_ratio,
                    anchor_out.expected_quality_ratio.detach(),
                    beta=0.05,
                )
            )
            total = total + w_anchor_val * loss_anchor_val
            anchor_val_val = max(0.0, float(loss_anchor_val.item()))

    metrics: dict[str, float] = {
        "policy_loss": float(loss_p.item()),
        "p_success_loss": float(loss_ps.item()),
        "rem_steps_loss": float(loss_rem.item()),
        "qual_loss": float(loss_q.item()),
        "anchor_kl": anchor_kl_val,
        "anchor_val_loss": anchor_val_val,
    }
    if w_terminal:
        if terminal_choices is None or w_terminal < 0:
            raise ValueError("Missing terminal labels or negative weight")
        loss_terminal = allowed_mass_loss(out.policy_logits, legal_masks, terminal_choices)
        total = total + w_terminal * loss_terminal
        metrics["terminal_loss"] = float(loss_terminal.item())
    metrics["total_loss"] = float(total.item())
    return total, metrics


def compute_calibration_metrics(
    p_pred: np.ndarray,
    y_true: np.ndarray,
    num_bins: int = 15,
) -> dict[str, float]:
    """Return ECE, Brier score, BCE, mean predicted prob, and empirical success rate."""
    p = np.clip(np.asarray(p_pred, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = np.asarray(y_true, dtype=np.float64)
    n = len(p)
    if n == 0:
        return {"ece": 0.0, "brier": 0.0, "bce": 0.0, "mean_pred": 0.0, "mean_true": 0.0}

    brier = float(np.mean((p - y) ** 2))
    bce = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    for i in range(num_bins):
        lo, hi = edges[i], edges[i + 1]
        sel = (p >= lo) & (p <= hi) if i == num_bins - 1 else (p >= lo) & (p < hi)
        cnt = int(sel.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(p[sel])) - float(np.mean(y[sel])))

    return {
        "ece": ece,
        "brier": brier,
        "bce": bce,
        "mean_pred": float(np.mean(p)),
        "mean_true": float(np.mean(y)),
    }
