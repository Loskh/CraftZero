from __future__ import annotations

from typing import Protocol

import numpy as np

from craftzero.sim.recipe import SimContext
from craftzero.sim.state import SimState


class Evaluator(Protocol):
    def evaluate_batch(
        self,
        states: list[SimState],
        ctxs: list[SimContext],
        masks: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (priors [B, A], values [B], aux [B, 2])."""
        ...


def masked_softmax(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute numerically stable softmax over legal actions (supports 1D or 2D inputs)."""
    is_1d = logits.ndim == 1
    if is_1d:
        logits = logits[None, :]
        mask = mask[None, :]

    out = np.zeros_like(logits, dtype=np.float32)
    for i in range(logits.shape[0]):
        legal = mask[i].astype(bool)
        if not legal.any():
            continue
        row = logits[i, legal]
        row_max = float(np.max(row))
        exps = np.exp(row - row_max)
        s = float(np.sum(exps))
        if s > 0.0 and np.isfinite(s):
            out[i, legal] = (exps / s).astype(np.float32)
        else:
            out[i, legal] = 1.0 / float(legal.sum())
    return out[0] if is_1d else out
