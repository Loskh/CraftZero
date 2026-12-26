from __future__ import annotations

import numpy as np

from craftzero.sim.state import SimState


class DecisionNode:
    """Tree node representing a deterministic crafter decision state."""

    __slots__ = (
        "state",
        "legal_mask",
        "priors",
        "raw_value",
        "bellman_value",
        "use_bellman_max",
        "aux_pred",
        "visit_count",
        "value_sum",
        "children",
        "expanded",
        "terminal",
        "terminal_value",
        "virtual_loss_count",
        "safe_mask_applied",
        "had_safe_actions",
        "num_legal_actions",
    )

    def __init__(self, state: SimState) -> None:
        self.state = state
        self.legal_mask: np.ndarray | None = None
        self.priors: np.ndarray | None = None
        self.raw_value: float = 0.0
        self.bellman_value: float = 0.0
        self.use_bellman_max: bool = False
        self.aux_pred: np.ndarray | None = None
        self.visit_count: int = 0
        self.value_sum: float = 0.0
        self.children: dict[int, ChanceNode] = {}
        self.expanded: bool = False
        self.terminal: bool = False
        self.terminal_value: float = 0.0
        self.virtual_loss_count: int = 0
        self.safe_mask_applied: bool = False
        self.had_safe_actions: bool = True
        self.num_legal_actions: int = 0

    @property
    def q_value(self) -> float:
        if self.terminal:
            return self.terminal_value
        if self.use_bellman_max and self.visit_count > 1 and self.virtual_loss_count == 0:
            return self.bellman_value
        denom = self.visit_count + self.virtual_loss_count
        if denom == 0:
            return self.raw_value
        return self.value_sum / denom

    def recompute_from_children(self) -> None:
        if self.terminal:
            return
        v_sum = self.raw_value
        v_cnt = 1
        best_q = -1e18
        visited_actions = 0
        for ch in self.children.values():
            if ch.visit_count > 0:
                ev = ch.expected_value
                v_sum += ch.visit_count * ev
                v_cnt += ch.visit_count
                visited_actions += 1
                if ev > best_q:
                    best_q = ev
        self.value_sum = v_sum
        self.visit_count = v_cnt
        if visited_actions > 0:
            mean_q = v_sum / v_cnt
            if self.num_legal_actions > 0 and visited_actions >= self.num_legal_actions:
                self.bellman_value = best_q
            else:
                self.bellman_value = best_q if best_q >= mean_q else mean_q
        else:
            self.bellman_value = self.raw_value


class ChanceNode:
    """Tree node representing stochastic outcome transitions for a chosen action."""

    __slots__ = (
        "action",
        "outcomes",
        "outcome_groups",
        "group_probs",
        "children",
        "visit_count",
        "expected_value",
        "virtual_loss_count",
        "child_virtual_losses",
        "child_visit_counts",
    )

    def __init__(
        self,
        action: int,
        outcomes: list[tuple[float, SimState]],
        *,
        outcome_groups: tuple[int, ...] | None = None,
        group_probs: tuple[float, ...] | None = None,
    ) -> None:
        self.action = action
        self.outcomes = outcomes
        self.outcome_groups = outcome_groups
        self.group_probs = group_probs
        self.children: list[DecisionNode | None] = [None] * len(outcomes)
        self.visit_count: int = 0
        self.expected_value: float = 0.0
        self.virtual_loss_count: int = 0
        self.child_virtual_losses: list[int] = [0] * len(outcomes)
        self.child_visit_counts: list[int] = [0] * len(outcomes)

    def recompute_expected_value(self, fallback: float) -> None:
        """Exact probability-weighted expected value over visited outcome branches."""
        if self.outcome_groups is not None and self.group_probs is not None:
            n_groups = len(self.group_probs)
            g_wsum = [0.0] * n_groups
            g_psum = [0.0] * n_groups
            for (prob, _), g, child in zip(
                self.outcomes, self.outcome_groups, self.children, strict=True
            ):
                if child is not None and child.visit_count > 0:
                    g_wsum[g] += prob * child.q_value
                    g_psum[g] += prob
            total_gp = 0.0
            total_val = 0.0
            for g in range(n_groups):
                if g_psum[g] > 0.0:
                    gp = self.group_probs[g]
                    total_val += gp * (g_wsum[g] / g_psum[g])
                    total_gp += gp
            if total_gp > 0.0:
                self.expected_value = total_val / total_gp
            else:
                self.expected_value = fallback
            return

        weighted_sum = 0.0
        prob_sum = 0.0
        for (prob, _), child in zip(self.outcomes, self.children, strict=True):
            if child is not None and child.visit_count > 0:
                weighted_sum += prob * child.q_value
                prob_sum += prob
        if prob_sum > 0.0:
            self.expected_value = weighted_sum / prob_sum
        else:
            self.expected_value = fallback
