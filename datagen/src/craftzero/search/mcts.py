from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from craftzero.model.evaluator import Evaluator, masked_softmax
from craftzero.search.config import SearchConfig
from craftzero.search.finish_solver import FinishSolver
from craftzero.search.nodes import ChanceNode, DecisionNode
from craftzero.sim.constants import ACTION_NAMES, NUM_ACTIONS, Action, Condition
from craftzero.sim.env import RewardFn, TargetRewardFn
from craftzero.sim.recipe import SimContext
from craftzero.sim.rules import (
    action_success_rate,
    apply_action_outcome,
    chance_outcomes,
    is_action_legal,
    legal_action_mask,
    next_condition_dist,
    preview_progress_gain,
)
from craftzero.sim.state import SimState

_MCTS_HS_CONSUMERS = frozenset(
    {
        Action.PRECISE_TOUCH,
        Action.INTENSIVE_SYNTHESIS,
        Action.TRICKS_OF_THE_TRADE,
    }
)

_MCTS_FA_THREAT_ACTIONS = (
    Action.BASIC_SYNTHESIS,
    Action.CAREFUL_SYNTHESIS,
    Action.GROUNDWORK,
    Action.PRUDENT_SYNTHESIS,
    Action.INTENSIVE_SYNTHESIS,
    Action.DELICATE_SYNTHESIS,
    Action.RAPID_SYNTHESIS,
)


@dataclass(slots=True)
class SearchResult:
    action: int
    policy: np.ndarray
    root_value: float
    aux_pred: np.ndarray
    top_actions: list[dict]
    distinct_leaves: int = 0
    action_mask: np.ndarray | None = None
    had_safe_actions: bool = True
    sims_executed: int = 0
    tt_hits: int = 0
    tree_reused: bool = False


class StochasticMCTS:
    """Chance-Node MCTS supporting Gumbel Sequential Halving and PUCT for FFXIV crafting."""

    def __init__(
        self,
        ctx: SimContext,
        evaluator: Evaluator,
        config: SearchConfig | None = None,
        reward_fn: RewardFn | None = None,
        finish_solver: FinishSolver | None = None,
        *,
        allowed_actions: tuple[Action, ...] | None = None,
        max_steps_override: int | None = None,
        hard_bounds_fn: Callable[[SimState, SimContext], tuple[float | None, float | None]] | None = None,
        enforce_hs_consume: bool = True,
        prune_irrelevant_fa: bool = False,
    ) -> None:
        self.ctx = ctx
        self.evaluator = evaluator
        self.config = config or SearchConfig()
        self.reward_fn: RewardFn = reward_fn or TargetRewardFn()
        self.finish_solver: FinishSolver | None = (
            finish_solver
            if finish_solver is not None
            else (FinishSolver(ctx) if self.config.use_finish_solver else None)
        )
        self._step_cap = ctx.max_steps if max_steps_override is None else int(max_steps_override)
        if allowed_actions is not None:
            mask = np.zeros(NUM_ACTIONS, dtype=bool)
            for a in allowed_actions:
                mask[int(a)] = True
            self._allowed_mask: np.ndarray | None = mask
        else:
            self._allowed_mask = None
        self._hard_bounds_fn = hard_bounds_fn
        self._enforce_hs_consume = enforce_hs_consume
        self._prune_irrelevant_fa = prune_irrelevant_fa
        self.root: DecisionNode | None = None
        self._node_table: dict[SimState, DecisionNode] = {}
        self._last_search_leaf_evals: int = 0
        self._last_sims_executed: int = 0
        self._last_tt_hits: int = 0
        self._last_tree_reused: bool = False

    def reset(self) -> None:
        self.root = None
        self._node_table.clear()

    def _get_or_create_node(self, state: SimState) -> DecisionNode:
        if self.config.use_transposition_table:
            existing = self._node_table.get(state)
            if existing is not None:
                self._last_tt_hits += 1
                return existing
            node = DecisionNode(state)
            if len(self._node_table) < self.config.transposition_table_max_size:
                self._node_table[state] = node
            return node
        return DecisionNode(state)

    def _prune_node_table(self, *roots: DecisionNode | None) -> None:
        if not self.config.use_transposition_table:
            self._node_table.clear()
            return
        start_nodes = roots if roots else (self.root,)
        max_size = self.config.transposition_table_max_size
        new_table: dict[SimState, DecisionNode] = {}
        visited: set[int] = set()
        stack: list[DecisionNode] = []
        for r in start_nodes:
            if r is not None and id(r) not in visited:
                visited.add(id(r))
                stack.append(r)
        while stack:
            cur = stack.pop()
            if len(new_table) < max_size:
                new_table[cur.state] = cur
            for ch in cur.children.values():
                for child in ch.children:
                    if child is not None and id(child) not in visited:
                        visited.add(id(child))
                        stack.append(child)
        self._node_table = new_table

    def advance_root(
        self,
        action: int,
        observed_next_state: SimState,
        *,
        prune_table: bool = True,
    ) -> bool:
        if not self.config.reuse_tree or self.root is None:
            self.reset()
            return False
        ch = self.root.children.get(action)
        if ch is None:
            self.reset()
            return False
        for idx, (_, st) in enumerate(ch.outcomes):
            if st == observed_next_state:
                child = ch.children[idx]
                if child is not None and child.expanded and not child.terminal:
                    self.root = child
                    if prune_table:
                        self._prune_node_table(self.root)
                    return True
        self.reset()
        return False

    def advance_root_any(
        self,
        observed_next_state: SimState,
        preferred_action: int | None = None,
        *,
        from_node: DecisionNode | None = None,
        prune_table: bool = True,
    ) -> bool:
        base = from_node if from_node is not None else self.root
        if not self.config.reuse_tree or base is None:
            self.reset()
            return False
        if preferred_action is not None:
            ch = base.children.get(preferred_action)
            if ch is not None:
                for idx, (_, st) in enumerate(ch.outcomes):
                    if st == observed_next_state:
                        child = ch.children[idx]
                        if child is not None and child.expanded and not child.terminal:
                            self.root = child
                            if prune_table:
                                self._prune_node_table(self.root)
                            return True
        for act, ch in base.children.items():
            if act == preferred_action:
                continue
            for idx, (_, st) in enumerate(ch.outcomes):
                if st == observed_next_state:
                    child = ch.children[idx]
                    if child is not None and child.expanded and not child.terminal:
                        self.root = child
                        if prune_table:
                            self._prune_node_table(self.root)
                        return True
        if from_node is None:
            self.reset()
        return False

    def _ensure_root_expanded(self, state: SimState) -> DecisionNode:
        if (
            self.root is None
            or self.root.state != state
            or (self.root.terminal and not self._is_terminal_state(state))
        ):
            self.root = DecisionNode(state)
            self._node_table.clear()
            if self.config.use_transposition_table:
                self._node_table[state] = self.root
        if not self.root.expanded:
            self._expand_batch([self.root], allow_hard_bounds=False)
        else:
            if getattr(self.evaluator, "_next_eval_is_root", False):
                self.evaluator._next_eval_is_root = False  # type: ignore[attr-defined]
        return self.root

    def _is_terminal_state(self, state: SimState) -> bool:
        return state.is_terminal(self.ctx) or state.step >= self._step_cap

    def _apply_policy_restrictions(self, state: SimState, raw_mask: np.ndarray) -> np.ndarray:
        mask = raw_mask
        if self._allowed_mask is not None:
            mask = mask & self._allowed_mask
        if (
            self._enforce_hs_consume
            and state.heart_and_soul_active
            and Condition(state.condition) not in (Condition.GOOD, Condition.EXCELLENT)
            and mask.any()
        ):
            hs_mask = np.zeros(NUM_ACTIONS, dtype=bool)
            for a in _MCTS_HS_CONSUMERS:
                idx = int(a)
                if mask[idx]:
                    hs_mask[idx] = True
            if hs_mask.any():
                mask = hs_mask
        if self._prune_irrelevant_fa and mask[int(Action.FINAL_APPRAISAL)] and int(mask.sum()) > 1:
            fa_relevant = False
            if (
                state.quality < self.ctx.target_quality
                and state.progress > 0
                and state.final_appraisal == 0
            ):
                rem_prog = self.ctx.recipe.progress - state.progress
                if rem_prog > 0:
                    for act in _MCTS_FA_THREAT_ACTIONS:
                        if is_action_legal(state, self.ctx, act, prune_noop=False):
                            if preview_progress_gain(state, self.ctx, act) >= rem_prog:
                                fa_relevant = True
                                break
            if not fa_relevant:
                mask = mask.copy()
                mask[int(Action.FINAL_APPRAISAL)] = False
        return mask

    def _expand_batch(self, nodes: list[DecisionNode], *, allow_hard_bounds: bool = True) -> None:
        to_eval: list[DecisionNode] = []
        masks: list[np.ndarray] = []

        for node in nodes:
            if node.expanded:
                continue
            node.use_bellman_max = True
            if self._is_terminal_state(node.state):
                node.terminal = True
                node.terminal_value = float(self.reward_fn(node.state, self.ctx))
                node.raw_value = node.terminal_value
                node.bellman_value = node.terminal_value
                node.value_sum = node.terminal_value
                node.visit_count = 1
                node.legal_mask = np.zeros(NUM_ACTIONS, dtype=bool)
                node.priors = np.zeros(NUM_ACTIONS, dtype=np.float32)
                q_ratio = min(node.state.quality / max(self.ctx.recipe.quality, 1), 1.0)
                comp = 1.0 if node.state.is_completed(self.ctx) else 0.0
                node.aux_pred = np.array([comp, comp * q_ratio], dtype=np.float32)
                node.expanded = True
                continue

            if allow_hard_bounds and self._hard_bounds_fn is not None:
                hard_val, hard_p_succ = self._hard_bounds_fn(node.state, self.ctx)
                if hard_val is not None:
                    hv = float(hard_val)
                    node.terminal = True
                    node.terminal_value = hv
                    node.raw_value = hv
                    node.bellman_value = hv
                    node.value_sum = hv
                    node.visit_count = 1
                    node.legal_mask = np.zeros(NUM_ACTIONS, dtype=bool)
                    node.priors = np.zeros(NUM_ACTIONS, dtype=np.float32)
                    q_ratio = min(node.state.quality / max(self.ctx.recipe.quality, 1), 1.0)
                    ps = float(hard_p_succ) if hard_p_succ is not None else hv
                    node.aux_pred = np.array([ps, q_ratio], dtype=np.float32)
                    node.expanded = True
                    continue

            raw_mask = legal_action_mask(node.state, self.ctx, prune_noop=self.config.prune_noop)
            raw_mask = self._apply_policy_restrictions(node.state, raw_mask)
            if not raw_mask.any():
                node.terminal = True
                node.terminal_value = float(self.reward_fn(node.state, self.ctx))
                node.raw_value = node.terminal_value
                node.bellman_value = node.terminal_value
                node.value_sum = node.terminal_value
                node.visit_count = 1
                node.legal_mask = raw_mask
                node.priors = np.zeros(NUM_ACTIONS, dtype=np.float32)
                node.aux_pred = np.array([0.0, 0.0], dtype=np.float32)
                node.expanded = True
                continue

            node.legal_mask = raw_mask
            node.num_legal_actions = int(raw_mask.sum())
            node.safe_mask_applied = self.finish_solver is None
            to_eval.append(node)
            masks.append(raw_mask)

        if not to_eval:
            return

        states = [n.state for n in to_eval]
        ctxs = [self.ctx] * len(to_eval)
        mask_arr = np.stack(masks, axis=0)
        priors, values, aux = self.evaluator.evaluate_batch(states, ctxs, mask_arr)

        for idx, node in enumerate(to_eval):
            node.priors = priors[idx]
            node.raw_value = float(values[idx])
            node.aux_pred = aux[idx]
            node.bellman_value = node.raw_value
            node.value_sum = node.raw_value
            node.visit_count = 1
            node.expanded = True

    def _ensure_safe_mask(self, node: DecisionNode) -> None:
        if node.safe_mask_applied or self.finish_solver is None or node.terminal:
            node.safe_mask_applied = True
            return
        safe_mask, has_safe = self.finish_solver.safe_action_mask(
            node.state,
            prune_noop=self.config.prune_noop,
            legal_mask=node.legal_mask,
        )
        node.had_safe_actions = bool(has_safe)
        node.legal_mask = safe_mask
        node.num_legal_actions = int(safe_mask.sum())
        if node.priors is not None:
            masked_p = np.where(safe_mask, node.priors, 0.0)
            p_sum = float(masked_p.sum())
            if p_sum > 1e-12:
                node.priors = (masked_p / p_sum).astype(np.float32)
            else:
                cnt = int(safe_mask.sum())
                if cnt > 0:
                    node.priors = (safe_mask.astype(np.float32)) / float(cnt)
        node.safe_mask_applied = True

    def _make_chance_node(self, state: SimState, act_int: int) -> ChanceNode:
        act = Action(act_int)
        succ_rate = action_success_rate(state, act)
        if 0 < succ_rate < 100:
            s_succ = apply_action_outcome(state, self.ctx, act, True)
            s_fail = apply_action_outcome(state, self.ctx, act, False)
            if s_succ != s_fail:
                p_succ = succ_rate / 100.0
                p_fail = 1.0 - p_succ
                outcomes: list[tuple[float, SimState]] = []
                groups: list[int] = []
                for g_idx, (p_branch, s_mid) in enumerate(((p_succ, s_succ), (p_fail, s_fail))):
                    merged_g: dict[SimState, float] = {}
                    for cond, p_cond in next_condition_dist(
                        state.condition,
                        s_mid,
                        self.ctx,
                        act,
                        prev_miracle_seconds=state.material_miracle_remaining_seconds,
                    ):
                        ns = replace(s_mid, condition=int(cond))
                        merged_g[ns] = merged_g.get(ns, 0.0) + p_branch * p_cond
                    for ns, pr in merged_g.items():
                        outcomes.append((pr, ns))
                        groups.append(g_idx)
                return ChanceNode(
                    act_int,
                    outcomes,
                    outcome_groups=tuple(groups),
                    group_probs=(p_succ, p_fail),
                )
        return ChanceNode(act_int, chance_outcomes(state, self.ctx, act))

    def _select_puct_action(self, node: DecisionNode, priors: np.ndarray) -> int:
        assert node.legal_mask is not None
        legal_indices = np.flatnonzero(node.legal_mask)
        sqrt_n = math.sqrt(max(1, node.visit_count + node.virtual_loss_count))
        fpu_val = node.raw_value - self.config.fpu_reduction
        c_puct = self.config.c_puct

        best_score = -1e18
        best_act = int(legal_indices[0])
        for a in legal_indices:
            a_int = int(a)
            ch = node.children.get(a_int)
            if ch is None or (ch.visit_count == 0 and ch.virtual_loss_count == 0):
                q = fpu_val
                n_sa = 0
            elif ch.visit_count == 0:
                q = fpu_val - self.config.virtual_loss * ch.virtual_loss_count
                n_sa = ch.virtual_loss_count
            else:
                q = ch.expected_value - self.config.virtual_loss * ch.virtual_loss_count
                n_sa = ch.visit_count + ch.virtual_loss_count
            u = c_puct * float(priors[a_int]) * sqrt_n / (1.0 + n_sa)
            score = q + u
            if score > best_score:
                best_score = score
                best_act = a_int
        return best_act

    def _select_chance_outcome(
        self,
        ch: ChanceNode,
        rng: np.random.Generator,
    ) -> int:
        del rng
        if len(ch.outcomes) == 1:
            return 0

        # Ensure each gamble outcome group (success / failure) gets visited at least once first.
        if ch.outcome_groups is not None and ch.group_probs is not None:
            n_groups = len(ch.group_probs)
            g_visits = [0] * n_groups
            for i, g in enumerate(ch.outcome_groups):
                g_visits[g] += ch.child_visit_counts[i] + ch.child_virtual_losses[i]
            unvisited_groups = [g for g in range(n_groups) if g_visits[g] == 0]
            if unvisited_groups:
                target_g = max(unvisited_groups, key=lambda g: ch.group_probs[g])  # type: ignore[index]
                best_idx = max(
                    (i for i, g in enumerate(ch.outcome_groups) if g == target_g),
                    key=lambda i: ch.outcomes[i][0],
                )
                return best_idx

        # Stratified proportional selection: argmax_i (p_i * (N + 1) - n_i)
        n_total = ch.visit_count + ch.virtual_loss_count + 1
        best_deficit = -1e18
        best_idx = 0
        for i, (prob, _) in enumerate(ch.outcomes):
            n_i = ch.child_visit_counts[i] + ch.child_virtual_losses[i]
            deficit = prob * n_total - n_i
            if deficit > best_deficit:
                best_deficit = deficit
                best_idx = i
        return best_idx

    def _simulate_batch(
        self,
        root: DecisionNode,
        root_actions_override: list[int] | None,
        root_priors: np.ndarray,
        rng: np.random.Generator,
        batch_size: int,
    ) -> None:
        paths: list[tuple[list[tuple[DecisionNode, ChanceNode, int]], DecisionNode]] = []
        leaves: list[DecisionNode] = []
        seen_leaves: set[int] = set()

        count = len(root_actions_override) if root_actions_override is not None else batch_size
        for k in range(count):
            node = root
            path: list[tuple[DecisionNode, ChanceNode, int]] = []

            while node.expanded and not node.terminal:
                if node is root and root_actions_override is not None and not path:
                    act = root_actions_override[k]
                else:
                    if node is not root:
                        self._ensure_safe_mask(node)
                    p = root_priors if node is root else node.priors
                    assert p is not None
                    act = self._select_puct_action(node, p)

                ch = node.children.get(act)
                if ch is None:
                    ch = self._make_chance_node(node.state, act)
                    ch.expected_value = node.raw_value
                    node.children[act] = ch

                out_idx = self._select_chance_outcome(ch, rng)
                child = ch.children[out_idx]
                if child is None:
                    child = self._get_or_create_node(ch.outcomes[out_idx][1])
                    ch.children[out_idx] = child

                ch.virtual_loss_count += 1
                ch.child_virtual_losses[out_idx] += 1
                node.virtual_loss_count += 1
                path.append((node, ch, out_idx))
                node = child

            paths.append((path, node))
            if not node.expanded and id(node) not in seen_leaves:
                seen_leaves.add(id(node))
                leaves.append(node)

        if leaves:
            self._expand_batch(leaves)
            self._last_search_leaf_evals += len(leaves)
        self._last_sims_executed += count

        # Two-pass backpropagation to avoid virtual-loss contamination across shared DAG nodes.
        # Pass 1: revert all virtual losses across the entire batch.
        for path, _ in paths:
            for d_node, c_node, out_idx in reversed(path):
                c_node.virtual_loss_count -= 1
                c_node.child_virtual_losses[out_idx] -= 1
                d_node.virtual_loss_count -= 1

        # Pass 2: increment visit counts and recompute expected / Bellman values.
        for path, leaf in paths:
            for d_node, c_node, out_idx in reversed(path):
                c_node.visit_count += 1
                c_node.child_visit_counts[out_idx] += 1
                c_node.recompute_expected_value(fallback=leaf.raw_value)
                d_node.recompute_from_children()

    def search(
        self,
        state: SimState,
        rng: np.random.Generator,
        *,
        temperature: float = 1.0,
        add_noise: bool = True,
    ) -> SearchResult:
        self._last_search_leaf_evals = 0
        self._last_sims_executed = 0
        self._last_tt_hits = 0
        root_was_reused = (
            self.root is not None
            and self.root.state == state
            and self.root.expanded
            and not (self.root.terminal and not self._is_terminal_state(state))
        )
        self._last_tree_reused = root_was_reused
        root = self._ensure_root_expanded(state)
        self._ensure_safe_mask(root)
        assert root.legal_mask is not None and root.priors is not None
        legal_indices = np.flatnonzero(root.legal_mask)
        if len(legal_indices) == 0:
            raise RuntimeError("StochasticMCTS.search called on state with no legal actions")

        if len(legal_indices) == 1:
            only_a = int(legal_indices[0])
            pi = np.zeros(NUM_ACTIONS, dtype=np.float32)
            pi[only_a] = 1.0
            return SearchResult(
                action=only_a,
                policy=pi,
                root_value=root.q_value,
                aux_pred=root.aux_pred if root.aux_pred is not None else np.zeros(2, dtype=np.float32),
                top_actions=[
                    {
                        "action": only_a,
                        "name": ACTION_NAMES[Action(only_a)][0],
                        "zh": ACTION_NAMES[Action(only_a)][1],
                        "visits": 1,
                        "q_value": root.q_value,
                        "prior": 1.0,
                        "prob": 1.0,
                    }
                ],
                distinct_leaves=self._last_search_leaf_evals,
                action_mask=root.legal_mask.copy(),
                had_safe_actions=root.had_safe_actions,
                sims_executed=0,
                tt_hits=self._last_tt_hits,
                tree_reused=self._last_tree_reused,
            )

        return self._search_gumbel(
            root, legal_indices, rng, temperature=temperature, add_noise=add_noise
        )

    def _sigma_q_gain(self, ref_q: np.ndarray) -> float:
        if ref_q.size == 0:
            return 1.0
        cap = max(1.0, float(self.config.gumbel_q_scale_cap))
        tau = float(self.config.gumbel_q_low_threshold)
        q_max = float(np.max(ref_q))
        if tau > 0.0 and q_max >= tau:
            return 1.0
        if tau <= 0.0:
            denom = max(q_max, 1.0 / cap)
            return min(cap, max(1.0, 1.0 / denom))
        denom = max(q_max / tau, 1.0 / cap)
        return min(cap, 1.0 / denom)

    def _sigma_q(
        self,
        q_vals: np.ndarray,
        max_visits: int,
        ref_q: np.ndarray | None = None,
    ) -> np.ndarray:
        ref = q_vals if ref_q is None else ref_q
        gain = self._sigma_q_gain(ref)
        return (self.config.gumbel_c_visit + max_visits) * self.config.gumbel_c_scale * gain * q_vals

    def _search_gumbel(
        self,
        root: DecisionNode,
        legal_indices: np.ndarray,
        rng: np.random.Generator,
        *,
        temperature: float = 1.0,
        add_noise: bool,
    ) -> SearchResult:
        assert root.priors is not None and root.legal_mask is not None
        log_priors = np.full(NUM_ACTIONS, -1e9, dtype=np.float64)
        log_priors[legal_indices] = np.log(np.maximum(root.priors[legal_indices], 1e-8))

        use_noise = add_noise and temperature > 1e-6
        if use_noise:
            u = rng.uniform(1e-6, 1.0 - 1e-6, size=NUM_ACTIONS)
            gumbel = float(temperature) * (-np.log(-np.log(u)))
        else:
            gumbel = np.zeros(NUM_ACTIONS, dtype=np.float64)

        m = min(self.config.gumbel_max_considered, len(legal_indices))
        scores_init = gumbel[legal_indices] + log_priors[legal_indices]
        top_order = np.argsort(-scores_init)[:m]
        candidates = [int(legal_indices[i]) for i in top_order]

        total_sims = max(len(candidates), self.config.num_simulations)
        num_rounds = max(1, math.ceil(math.log2(max(2, len(candidates)))))
        sims_remaining = total_sims

        for r_idx in range(num_rounds):
            if len(candidates) <= 1 or sims_remaining <= 0:
                break
            rounds_left = num_rounds - r_idx
            round_budget = max(len(candidates), sims_remaining // rounds_left)
            round_budget = min(round_budget, sims_remaining)
            per_cand = max(1, round_budget // len(candidates))
            extra = round_budget - per_cand * len(candidates)

            action_schedule: list[int] = []
            max_reps = per_cand + (1 if extra > 0 else 0)
            for rep in range(max_reps):
                for idx_c, a in enumerate(candidates):
                    reps = per_cand + (1 if idx_c < extra else 0)
                    if rep < reps:
                        action_schedule.append(a)

            bs = max(1, self.config.eval_batch_size)
            for start in range(0, len(action_schedule), bs):
                chunk = action_schedule[start : start + bs]
                self._simulate_batch(root, chunk, root.priors, rng, len(chunk))
            sims_remaining -= len(action_schedule)

            if len(candidates) > 1 and r_idx < num_rounds - 1:
                max_n = max((root.children[a].visit_count if a in root.children else 0) for a in candidates)
                cand_q = np.array(
                    [
                        root.children[a].expected_value if a in root.children and root.children[a].visit_count > 0 else root.raw_value
                        for a in candidates
                    ],
                    dtype=np.float64,
                )
                visited_qs = [
                    float(root.children[int(a)].expected_value)
                    for a in legal_indices
                    if int(a) in root.children and root.children[int(a)].visit_count > 0
                ]
                ref_q = np.array(visited_qs, dtype=np.float64) if visited_qs else cand_q
                sig_q = self._sigma_q(cand_q, max_n, ref_q=ref_q)
                cand_scores = gumbel[candidates] + log_priors[candidates] + sig_q
                keep = max(1, len(candidates) // 2)
                keep_order = np.argsort(-cand_scores)[:keep]
                candidates = [candidates[i] for i in keep_order]

        # Build Completed-Q improved policy over ALL legal actions
        visited_prob_sum = 0.0
        visited_pq_sum = 0.0
        visited_qs: list[float] = []
        max_visits = 0
        for a in legal_indices:
            a_int = int(a)
            ch = root.children.get(a_int)
            if ch is not None and ch.visit_count > 0:
                p_a = float(root.priors[a_int])
                visited_prob_sum += p_a
                visited_pq_sum += p_a * ch.expected_value
                visited_qs.append(float(ch.expected_value))
                if ch.visit_count > max_visits:
                    max_visits = ch.visit_count

        v_mix = (root.raw_value + visited_pq_sum) / (1.0 + visited_prob_sum)
        completed_q = np.full(NUM_ACTIONS, v_mix, dtype=np.float64)
        for a in legal_indices:
            a_int = int(a)
            ch = root.children.get(a_int)
            if ch is not None and ch.visit_count > 0:
                completed_q[a_int] = ch.expected_value

        ref_q = (
            np.array(visited_qs, dtype=np.float64)
            if visited_qs
            else completed_q[legal_indices]
        )
        sig_all = self._sigma_q(completed_q, max_visits, ref_q=ref_q)
        improved_logits = (log_priors + sig_all).astype(np.float32)
        policy = masked_softmax(improved_logits, root.legal_mask)

        # Action selection: Gumbel argmax over remaining candidates (or deterministic argmax when no noise)
        if use_noise:
            final_scores = gumbel[candidates] + log_priors[candidates] + sig_all[candidates]
            chosen = candidates[int(np.argmax(final_scores))]
        else:
            final_scores = log_priors[candidates] + sig_all[candidates]
            chosen = candidates[int(np.argmax(final_scores))]

        return self._build_result(
            root,
            chosen,
            policy,
            legal_indices,
            distinct_leaves=self._last_search_leaf_evals,
            sims_executed=self._last_sims_executed,
            tt_hits=self._last_tt_hits,
            tree_reused=self._last_tree_reused,
        )

    @staticmethod
    def _build_result(
        root: DecisionNode,
        chosen: int,
        policy: np.ndarray,
        legal_indices: np.ndarray,
        distinct_leaves: int = 0,
        sims_executed: int = 0,
        tt_hits: int = 0,
        tree_reused: bool = False,
    ) -> SearchResult:
        assert root.priors is not None
        rows = []
        for a in legal_indices:
            a_int = int(a)
            ch = root.children.get(a_int)
            visits = ch.visit_count if ch is not None else 0
            q_val = ch.expected_value if (ch is not None and visits > 0) else root.raw_value
            rows.append(
                {
                    "action": a_int,
                    "name": ACTION_NAMES[Action(a_int)][0],
                    "zh": ACTION_NAMES[Action(a_int)][1],
                    "visits": visits,
                    "q_value": float(q_val),
                    "prior": float(root.priors[a_int]),
                    "prob": float(policy[a_int]),
                }
            )
        rows.sort(key=lambda r: (r["prob"], r["visits"], r["q_value"]), reverse=True)
        return SearchResult(
            action=chosen,
            policy=policy,
            root_value=float(root.q_value),
            aux_pred=root.aux_pred if root.aux_pred is not None else np.zeros(2, dtype=np.float32),
            top_actions=rows[:5],
            distinct_leaves=distinct_leaves,
            action_mask=root.legal_mask.copy() if root.legal_mask is not None else None,
            had_safe_actions=root.had_safe_actions,
            sims_executed=sims_executed,
            tt_hits=tt_hits,
            tree_reused=tree_reused,
        )
