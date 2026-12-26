use craftzero_core::{
    Action, Condition, NUM_ACTIONS, ScenarioOracle, SimContext, SimState, action_success_rate,
    apply_action_outcome, chance_outcomes, is_action_legal, legal_action_mask, next_condition_dist,
    preview_progress_gain,
};
use craftzero_nn::{NeuralBackend, NeuralEvaluator, masked_softmax_with_co_suppression};
use rand::Rng;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::config::SearchConfig;
use crate::nodes::{Arena, ChanceId, ChanceNode, DecId};

const HS_CONSUMERS: [Action; 3] = [
    Action::PreciseTouch,
    Action::IntensiveSynthesis,
    Action::TricksOfTheTrade,
];

const FA_THREAT_ACTIONS: [Action; 7] = [
    Action::BasicSynthesis,
    Action::CarefulSynthesis,
    Action::Groundwork,
    Action::PrudentSynthesis,
    Action::IntensiveSynthesis,
    Action::DelicateSynthesis,
    Action::RapidSynthesis,
];

#[derive(Debug, Clone)]
pub struct CandidateRow {
    pub action: Action,
    pub visits: u32,
    pub q_value: f64,
    pub prior: f32,
    pub prob: f32,
}

#[derive(Debug, Clone)]
pub struct SearchResult {
    pub action: Action,
    pub policy: [f32; NUM_ACTIONS],
    pub root_value: f64,
    pub aux_p_success: f32,
    pub aux_expected_q: f32,
    pub top_actions: Vec<CandidateRow>,
    pub distinct_leaves: usize,
    pub action_mask: [bool; NUM_ACTIONS],
    pub had_safe_actions: bool,
    pub sims_executed: usize,
    pub tt_hits: usize,
    pub tree_reused: bool,
}

/// Candidate count and simulation budget for each round of floor halving.
fn halving_rounds(limit: usize, mut remaining: usize) -> impl Iterator<Item = (usize, usize)> {
    let mut width = limit.min(remaining).max(1);
    std::iter::from_fn(move || {
        if remaining == 0 {
            return None;
        }
        let rounds = width.ilog2().max(1) as usize;
        let budget = (remaining / rounds).max(width).min(remaining);
        let round = (width, budget);
        remaining -= budget;
        width /= 2;
        Some(round)
    })
}

pub struct StochasticMCTS {
    pub ctx: SimContext,
    pub config: SearchConfig,
    pub arena: Arena,
    pub root: Option<DecId>,
    node_table: FxHashMap<SimState, DecId>,
    last_search_leaf_evals: usize,
    last_sims_executed: usize,
    last_tt_hits: usize,
    last_tree_reused: bool,
}

type SimPath = (Vec<(DecId, ChanceId, usize)>, DecId);

impl StochasticMCTS {
    #[must_use]
    pub fn new(ctx: SimContext, config: SearchConfig) -> Self {
        Self {
            ctx,
            config,
            arena: Arena::default(),
            root: None,
            node_table: FxHashMap::default(),
            last_search_leaf_evals: 0,
            last_sims_executed: 0,
            last_tt_hits: 0,
            last_tree_reused: false,
        }
    }

    pub fn reset(&mut self) {
        self.root = None;
        self.arena.clear();
        self.node_table.clear();
    }

    #[inline]
    fn terminal_reward(&self, state: &SimState) -> f64 {
        if state.is_completed(&self.ctx) && state.quality >= self.ctx.target_quality {
            (1.0 - self.config.step_penalty * state.step as f64).max(0.0)
        } else {
            0.0
        }
    }

    fn get_or_create_node(&mut self, state: SimState) -> DecId {
        if self.config.use_transposition_table {
            if let Some(&id) = self.node_table.get(&state) {
                self.last_tt_hits += 1;
                return id;
            }
            let id = self.arena.alloc_decision(state);
            if self.node_table.len() < self.config.transposition_table_max_size {
                self.node_table.insert(state, id);
            }
            id
        } else {
            self.arena.alloc_decision(state)
        }
    }

    pub fn prune_node_table(&mut self, roots: &[DecId]) {
        if !self.config.use_transposition_table {
            self.node_table.clear();
            return;
        }
        let max_size = self.config.transposition_table_max_size;
        let mut new_table = FxHashMap::default();
        let mut visited: FxHashSet<DecId> = FxHashSet::default();
        let mut stack = Vec::new();
        for &r in roots {
            if visited.insert(r) {
                stack.push(r);
            }
        }
        while let Some(cur) = stack.pop() {
            let st = self.arena.decisions[cur].state;
            if new_table.len() < max_size {
                new_table.insert(st, cur);
            }
            for &c_id in self.arena.decisions[cur].children.values() {
                for &child_opt in &self.arena.chances[c_id].children {
                    if let Some(child_id) = child_opt
                        && visited.insert(child_id)
                    {
                        stack.push(child_id);
                    }
                }
            }
        }
        self.node_table = new_table;
    }

    pub fn advance_root_any(
        &mut self,
        observed_next_state: SimState,
        preferred_action: Option<Action>,
        from_node: Option<DecId>,
        prune_table: bool,
    ) -> bool {
        if !self.config.reuse_tree {
            self.reset();
            return false;
        }
        let Some(base) = from_node.or(self.root) else {
            self.reset();
            return false;
        };

        let mut found: Option<DecId> = None;
        if let Some(pref) = preferred_action
            && let Some(&c_id) = self.arena.decisions[base].children.get(&pref)
        {
            let ch = &self.arena.chances[c_id];
            for (idx, &(_, st)) in ch.outcomes.iter().enumerate() {
                if st == observed_next_state
                    && let Some(child_id) = ch.children[idx]
                {
                    let child = &self.arena.decisions[child_id];
                    if child.expanded && !child.terminal {
                        found = Some(child_id);
                        break;
                    }
                }
            }
        }
        if found.is_none() {
            let keys: Vec<(Action, ChanceId)> = self.arena.decisions[base]
                .children
                .iter()
                .map(|(&a, &c)| (a, c))
                .collect();
            for (act, c_id) in keys {
                if Some(act) == preferred_action {
                    continue;
                }
                let ch = &self.arena.chances[c_id];
                for (idx, &(_, st)) in ch.outcomes.iter().enumerate() {
                    if st == observed_next_state
                        && let Some(child_id) = ch.children[idx]
                    {
                        let child = &self.arena.decisions[child_id];
                        if child.expanded && !child.terminal {
                            found = Some(child_id);
                            break;
                        }
                    }
                }
                if found.is_some() {
                    break;
                }
            }
        }

        if let Some(child_id) = found {
            self.root = Some(child_id);
            if prune_table {
                self.prune_node_table(&[child_id]);
            }
            return true;
        }
        if from_node.is_none() {
            self.reset();
        }
        false
    }

    fn apply_policy_restrictions(
        &self,
        state: &SimState,
        mut mask: [bool; NUM_ACTIONS],
    ) -> [bool; NUM_ACTIONS] {
        if self.config.enforce_hs_consume
            && state.heart_and_soul_active
            && !matches!(
                Condition::from_u8(state.condition),
                Some(Condition::Good | Condition::Excellent)
            )
            && mask.iter().any(|&b| b)
        {
            let mut hs_mask = [false; NUM_ACTIONS];
            let mut any_hs = false;
            for act in HS_CONSUMERS {
                let idx = act as usize;
                if mask[idx] {
                    hs_mask[idx] = true;
                    any_hs = true;
                }
            }
            if any_hs {
                mask = hs_mask;
            }
        }

        let fa_idx = Action::FinalAppraisal as usize;
        let legal_cnt = mask.iter().filter(|&&b| b).count();
        if self.config.prune_irrelevant_fa && mask[fa_idx] && legal_cnt > 1 {
            let mut fa_relevant = false;
            if state.quality < self.ctx.target_quality
                && state.progress > 0
                && state.final_appraisal == 0
            {
                let rem_prog = self.ctx.recipe.progress - state.progress;
                if rem_prog > 0 {
                    for act in FA_THREAT_ACTIONS {
                        if is_action_legal(state, &self.ctx, act, false)
                            && preview_progress_gain(state, &self.ctx, act) >= rem_prog
                        {
                            fa_relevant = true;
                            break;
                        }
                    }
                }
            }
            if !fa_relevant {
                mask[fa_idx] = false;
            }
        }
        mask
    }

    fn expand_batch(
        &mut self,
        node_ids: &[DecId],
        oracle: &ScenarioOracle,
        backend: &dyn NeuralBackend,
        allow_hard_bounds: bool,
    ) {
        let mut to_eval_ids = Vec::with_capacity(node_ids.len());
        let mut to_eval_states = Vec::with_capacity(node_ids.len());
        let mut to_eval_masks = Vec::with_capacity(node_ids.len());

        for &id in node_ids {
            if self.arena.decisions[id].expanded {
                continue;
            }
            let st = self.arena.decisions[id].state;
            if st.is_search_terminal(&self.ctx) {
                let tv = self.terminal_reward(&st);
                let comp = if st.is_completed(&self.ctx) {
                    1.0_f32
                } else {
                    0.0_f32
                };
                let q_ratio = (st.quality.max(0) as f32 / self.ctx.recipe.quality.max(1) as f32)
                    .min(1.0);
                let n = &mut self.arena.decisions[id];
                n.terminal = true;
                n.terminal_value = tv;
                n.raw_value = tv;
                n.bellman_value = tv;
                n.value_sum = tv;
                n.visit_count = 1;
                n.legal_mask = [false; NUM_ACTIONS];
                n.priors = [0.0; NUM_ACTIONS];
                n.aux_p_success = comp;
                n.aux_expected_q = comp * q_ratio;
                n.expanded = true;
                continue;
            }

            if allow_hard_bounds && let Some((hv, hp)) = oracle.hard_bounds(&st) {
                let q_ratio =
                    (st.quality.max(0) as f32 / self.ctx.recipe.quality.max(1) as f32).min(1.0);
                let n = &mut self.arena.decisions[id];
                n.terminal = true;
                n.terminal_value = hv;
                n.raw_value = hv;
                n.bellman_value = hv;
                n.value_sum = hv;
                n.visit_count = 1;
                n.legal_mask = [false; NUM_ACTIONS];
                n.priors = [0.0; NUM_ACTIONS];
                n.aux_p_success = hp as f32;
                n.aux_expected_q = q_ratio;
                n.expanded = true;
                continue;
            }

            let raw_mask = legal_action_mask(&st, &self.ctx, self.config.prune_noop);
            let mask = self.apply_policy_restrictions(&st, raw_mask);
            let num_legal = mask.iter().filter(|&&b| b).count();
            if num_legal == 0 {
                let tv = self.terminal_reward(&st);
                let n = &mut self.arena.decisions[id];
                n.terminal = true;
                n.terminal_value = tv;
                n.raw_value = tv;
                n.bellman_value = tv;
                n.value_sum = tv;
                n.visit_count = 1;
                n.legal_mask = mask;
                n.priors = [0.0; NUM_ACTIONS];
                n.aux_p_success = 0.0;
                n.aux_expected_q = 0.0;
                n.expanded = true;
                continue;
            }

            let n = &mut self.arena.decisions[id];
            n.legal_mask = mask;
            n.num_legal_actions = num_legal;
            n.safe_mask_applied = !self.config.use_finish_solver;

            to_eval_ids.push(id);
            to_eval_states.push(st);
            to_eval_masks.push(mask);
        }

        if to_eval_ids.is_empty() {
            return;
        }

        let mut evaluator = NeuralEvaluator::new(backend);
        evaluator.step_penalty = self.config.step_penalty;
        let evals = evaluator.evaluate_batch(oracle, &to_eval_states, &to_eval_masks);

        for (id, ev) in to_eval_ids.into_iter().zip(evals) {
            let n = &mut self.arena.decisions[id];
            n.priors = ev.priors;
            n.raw_value = f64::from(ev.value);
            n.bellman_value = n.raw_value;
            n.value_sum = n.raw_value;
            n.visit_count = 1;
            n.aux_p_success = ev.p_success;
            n.aux_expected_q = ev.expected_quality_ratio;
            n.expanded = true;
        }
    }

    fn ensure_safe_mask(&mut self, id: DecId, oracle: &ScenarioOracle) {
        if self.arena.decisions[id].safe_mask_applied
            || !self.config.use_finish_solver
            || self.arena.decisions[id].terminal
        {
            self.arena.decisions[id].safe_mask_applied = true;
            return;
        }
        let st = self.arena.decisions[id].state;
        let legal_mask = self.arena.decisions[id].legal_mask;
        let (safe_mask, has_safe) =
            oracle.finish_safe_mask(&st, self.config.prune_noop, Some(&legal_mask), true);
        let n = &mut self.arena.decisions[id];
        n.had_safe_actions = has_safe;
        n.legal_mask = safe_mask;
        n.num_legal_actions = safe_mask.iter().filter(|&&b| b).count();
        let mut p_sum = 0.0_f32;
        for i in 0..NUM_ACTIONS {
            if safe_mask[i] {
                p_sum += n.priors[i];
            } else {
                n.priors[i] = 0.0;
            }
        }
        if p_sum > 1e-12 {
            let inv = 1.0_f32 / p_sum;
            for i in 0..NUM_ACTIONS {
                if safe_mask[i] {
                    n.priors[i] *= inv;
                }
            }
        } else if n.num_legal_actions > 0 {
            let u = 1.0_f32 / n.num_legal_actions as f32;
            for i in 0..NUM_ACTIONS {
                if safe_mask[i] {
                    n.priors[i] = u;
                }
            }
        }
        n.safe_mask_applied = true;
    }

    fn make_chance_node(&self, state: &SimState, act: Action, fallback_value: f64) -> ChanceNode {
        let succ_rate = action_success_rate(state, act);
        if succ_rate > 0 && succ_rate < 100 {
            let s_succ = apply_action_outcome(state, &self.ctx, act, true);
            let s_fail = apply_action_outcome(state, &self.ctx, act, false);
            if s_succ != s_fail {
                let p_succ = succ_rate as f64 / 100.0;
                let p_fail = 1.0 - p_succ;
                let mut outcomes = Vec::new();
                let mut groups = Vec::new();
                for (g_idx, (p_branch, s_mid)) in [(p_succ, s_succ), (p_fail, s_fail)]
                    .into_iter()
                    .enumerate()
                {
                    let mut merged: FxHashMap<SimState, f64> = FxHashMap::default();
                    for (cond, p_cond) in next_condition_dist(
                        state.condition,
                        &s_mid,
                        &self.ctx,
                        act,
                        Some(state.material_miracle_remaining_us),
                    ) {
                        let ns = s_mid.with_condition(cond as u8);
                        *merged.entry(ns).or_insert(0.0) += p_branch * p_cond;
                    }
                    for (ns, pr) in merged {
                        outcomes.push((pr, ns));
                        groups.push(g_idx as u8);
                    }
                }
                return ChanceNode::new(
                    act,
                    outcomes,
                    Some(groups),
                    Some([p_succ, p_fail]),
                    fallback_value,
                );
            }
        }
        let outcomes = chance_outcomes(state, &self.ctx, act);
        ChanceNode::new(act, outcomes, None, None, fallback_value)
    }

    fn select_puct_action(&self, d_id: DecId, priors: &[f32; NUM_ACTIONS]) -> Action {
        let node = &self.arena.decisions[d_id];
        let sqrt_n = f64::from((node.visit_count + node.virtual_loss_count).max(1)).sqrt();
        let fpu_val = node.raw_value - self.config.fpu_reduction;
        let c_puct = self.config.c_puct;
        let vloss = self.config.virtual_loss;

        let mut best_score = f64::NEG_INFINITY;
        let mut best_act = Action::BasicSynthesis;
        let mut first = true;

        for (i, &legal) in node.legal_mask.iter().enumerate() {
            if !legal {
                continue;
            }
            let act = Action::from_u8(i as u8).unwrap();
            let (q, n_sa) = match node.children.get(&act) {
                None => (fpu_val, 0.0),
                Some(&c_id) => {
                    let ch = &self.arena.chances[c_id];
                    if ch.visit_count == 0 && ch.virtual_loss_count == 0 {
                        (fpu_val, 0.0)
                    } else if ch.visit_count == 0 {
                        (
                            fpu_val - vloss * f64::from(ch.virtual_loss_count),
                            f64::from(ch.virtual_loss_count),
                        )
                    } else {
                        (
                            ch.expected_value - vloss * f64::from(ch.virtual_loss_count),
                            f64::from(ch.visit_count + ch.virtual_loss_count),
                        )
                    }
                }
            };
            let u = c_puct * f64::from(priors[i]) * sqrt_n / (1.0 + n_sa);
            let score = q + u;
            if first || score > best_score {
                best_score = score;
                best_act = act;
                first = false;
            }
        }
        best_act
    }

    fn select_chance_outcome(&self, c_id: ChanceId) -> usize {
        let ch = &self.arena.chances[c_id];
        if ch.outcomes.len() <= 1 {
            return 0;
        }
        if let (Some(groups), Some(g_probs)) = (ch.outcome_groups.as_ref(), ch.group_probs) {
            let mut g_visits = [0u32; 2];
            for (i, &g) in groups.iter().enumerate() {
                g_visits[g as usize] += ch.child_visit_counts[i] + ch.child_virtual_losses[i];
            }
            let mut target_g: Option<u8> = None;
            let mut best_gp = f64::NEG_INFINITY;
            for g in 0..2 {
                if g_visits[g] == 0 && g_probs[g] > best_gp {
                    best_gp = g_probs[g];
                    target_g = Some(g as u8);
                }
            }
            if let Some(tg) = target_g {
                let mut best_idx = 0;
                let mut best_p = f64::NEG_INFINITY;
                for (i, &g) in groups.iter().enumerate() {
                    if g == tg && ch.outcomes[i].0 > best_p {
                        best_p = ch.outcomes[i].0;
                        best_idx = i;
                    }
                }
                return best_idx;
            }
        }
        let n_total = f64::from(ch.visit_count + ch.virtual_loss_count + 1);
        let mut best_deficit = f64::NEG_INFINITY;
        let mut best_idx = 0;
        for (i, &(prob, _)) in ch.outcomes.iter().enumerate() {
            let n_i = f64::from(ch.child_visit_counts[i] + ch.child_virtual_losses[i]);
            let deficit = prob * n_total - n_i;
            if deficit > best_deficit {
                best_deficit = deficit;
                best_idx = i;
            }
        }
        best_idx
    }

    fn simulate_batch(
        &mut self,
        root_id: DecId,
        root_actions: &[Action],
        root_priors: &[f32; NUM_ACTIONS],
        oracle: &ScenarioOracle,
        backend: &dyn NeuralBackend,
    ) {
        let mut paths: Vec<SimPath> = Vec::with_capacity(root_actions.len());
        let mut leaves: Vec<DecId> = Vec::new();
        let mut seen_leaves: FxHashSet<DecId> = FxHashSet::default();

        for &root_act in root_actions {
            let mut cur_id = root_id;
            let mut path: Vec<(DecId, ChanceId, usize)> = Vec::new();

            while self.arena.decisions[cur_id].expanded && !self.arena.decisions[cur_id].terminal {
                let act = if cur_id == root_id && path.is_empty() {
                    root_act
                } else {
                    self.ensure_safe_mask(cur_id, oracle);
                    let priors = self.arena.decisions[cur_id].priors;
                    self.select_puct_action(cur_id, &priors)
                };

                let c_id = match self.arena.decisions[cur_id].children.get(&act) {
                    Some(&id) => id,
                    None => {
                        let st = self.arena.decisions[cur_id].state;
                        let raw_v = self.arena.decisions[cur_id].raw_value;
                        let ch = self.make_chance_node(&st, act, raw_v);
                        let id = self.arena.alloc_chance(ch);
                        self.arena.decisions[cur_id].children.insert(act, id);
                        id
                    }
                };
                let _ = root_priors;

                let out_idx = self.select_chance_outcome(c_id);
                let child_id = match self.arena.chances[c_id].children[out_idx] {
                    Some(id) => id,
                    None => {
                        let next_st = self.arena.chances[c_id].outcomes[out_idx].1;
                        let id = self.get_or_create_node(next_st);
                        self.arena.chances[c_id].children[out_idx] = Some(id);
                        id
                    }
                };

                self.arena.chances[c_id].virtual_loss_count += 1;
                self.arena.chances[c_id].child_virtual_losses[out_idx] += 1;
                self.arena.decisions[cur_id].virtual_loss_count += 1;
                path.push((cur_id, c_id, out_idx));
                cur_id = child_id;
            }

            if !self.arena.decisions[cur_id].expanded && seen_leaves.insert(cur_id) {
                leaves.push(cur_id);
            }
            paths.push((path, cur_id));
        }

        if !leaves.is_empty() {
            self.expand_batch(&leaves, oracle, backend, true);
            self.last_search_leaf_evals += leaves.len();
        }
        self.last_sims_executed += root_actions.len();

        // Two-pass backprop (Track 2): revert all virtual losses first.
        for (path, _) in &paths {
            for &(d_id, c_id, out_idx) in path.iter().rev() {
                self.arena.chances[c_id].virtual_loss_count -= 1;
                self.arena.chances[c_id].child_virtual_losses[out_idx] -= 1;
                self.arena.decisions[d_id].virtual_loss_count -= 1;
            }
        }
        // Pass 2: increment visit counts and recompute expected / Bellman values.
        for (path, leaf_id) in paths {
            let leaf_raw = self.arena.decisions[leaf_id].raw_value;
            for (d_id, c_id, out_idx) in path.into_iter().rev() {
                self.arena.chances[c_id].visit_count += 1;
                self.arena.chances[c_id].child_visit_counts[out_idx] += 1;
                self.arena.recompute_chance(c_id, leaf_raw);
                self.arena.recompute_decision(d_id);
            }
        }
    }

    #[inline]
    fn sigma_q_gain(&self, ref_q: &[f64]) -> f64 {
        if ref_q.is_empty() {
            return 1.0;
        }
        let cap = self.config.gumbel_q_scale_cap.max(1.0);
        let tau = self.config.gumbel_q_low_threshold;
        let q_max = ref_q.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if tau > 0.0 && q_max >= tau {
            return 1.0;
        }
        if tau <= 0.0 {
            let denom = q_max.max(1.0 / cap);
            return (1.0 / denom).clamp(1.0, cap);
        }
        let denom = (q_max / tau).max(1.0 / cap);
        (1.0 / denom).min(cap)
    }

    #[inline]
    fn sigma_q(&self, q: f64, max_visits: u32, gain: f64) -> f64 {
        (self.config.gumbel_c_visit + f64::from(max_visits)) * self.config.gumbel_c_scale * gain * q
    }

    /// Search a playable state. Use `try_search` if the root may have no legal actions.
    pub fn search<R: Rng + ?Sized>(
        &mut self,
        state: SimState,
        oracle: &ScenarioOracle,
        backend: &dyn NeuralBackend,
        rng: &mut R,
        temperature: f64,
        add_noise: bool,
    ) -> SearchResult {
        self.try_search(state, oracle, backend, rng, temperature, add_noise)
            .expect("search requires a playable state")
    }

    pub fn try_search<R: Rng + ?Sized>(
        &mut self,
        state: SimState,
        oracle: &ScenarioOracle,
        backend: &dyn NeuralBackend,
        rng: &mut R,
        temperature: f64,
        add_noise: bool,
    ) -> Result<SearchResult, &'static str> {
        self.last_search_leaf_evals = 0;
        self.last_sims_executed = 0;
        self.last_tt_hits = 0;

        let reused = self.root.is_some_and(|r| {
            let n = &self.arena.decisions[r];
            n.state == state && n.expanded && (!n.terminal || state.is_search_terminal(&self.ctx))
        });
        self.last_tree_reused = reused;

        let root_id = if reused {
            self.root.unwrap()
        } else {
            self.arena.clear();
            self.node_table.clear();
            let id = self.arena.alloc_decision(state);
            if self.config.use_transposition_table {
                self.node_table.insert(state, id);
            }
            self.root = Some(id);
            id
        };

        if !self.arena.decisions[root_id].expanded {
            self.expand_batch(&[root_id], oracle, backend, false);
        }
        self.ensure_safe_mask(root_id, oracle);

        let root_mask = self.arena.decisions[root_id].legal_mask;
        let root_priors = self.arena.decisions[root_id].priors;
        let legal_actions: Vec<Action> = (0..NUM_ACTIONS)
            .filter(|&i| root_mask[i])
            .map(|i| Action::from_u8(i as u8).unwrap())
            .collect();
        if legal_actions.is_empty() {
            return Err("no legal actions at the search root");
        }

        if legal_actions.len() == 1 {
            let only_a = legal_actions[0];
            let mut pi = [0.0_f32; NUM_ACTIONS];
            pi[only_a as usize] = 1.0;
            let root = &self.arena.decisions[root_id];
            return Ok(SearchResult {
                action: only_a,
                policy: pi,
                root_value: root.q_value(),
                aux_p_success: root.aux_p_success,
                aux_expected_q: root.aux_expected_q,
                top_actions: vec![CandidateRow {
                    action: only_a,
                    visits: 1,
                    q_value: root.q_value(),
                    prior: 1.0,
                    prob: 1.0,
                }],
                distinct_leaves: self.last_search_leaf_evals,
                action_mask: root_mask,
                had_safe_actions: root.had_safe_actions,
                sims_executed: 0,
                tt_hits: self.last_tt_hits,
                tree_reused: self.last_tree_reused,
            });
        }

        let mut log_priors = [-1e9_f64; NUM_ACTIONS];
        for &a in &legal_actions {
            let idx = a as usize;
            log_priors[idx] = f64::from(root_priors[idx]).max(1e-8).ln();
        }

        let use_noise = add_noise && temperature > 1e-6;
        let mut gumbel = [0.0_f64; NUM_ACTIONS];
        if use_noise {
            for slot in &mut gumbel {
                let u: f64 = rng.random_range(1e-6..1.0 - 1e-6);
                *slot = temperature * (-(-u.ln()).ln());
            }
        }

        let limit = self.config.gumbel_max_considered.min(legal_actions.len());
        let mut candidates = legal_actions.clone();
        candidates.sort_by(|&a, &b| {
            let sa = gumbel[a as usize] + log_priors[a as usize];
            let sb = gumbel[b as usize] + log_priors[b as usize];
            sb.total_cmp(&sa)
        });
        let bs = self.config.eval_batch_size.max(1);

        for (index, (width, budget)) in
            halving_rounds(limit, self.config.num_simulations).enumerate()
        {
            if index > 0 {
                let root = &self.arena.decisions[root_id];
                let max_n = candidates
                    .iter()
                    .map(|a| {
                        root.children
                            .get(a)
                            .map_or(0, |&c_id| self.arena.chances[c_id].visit_count)
                    })
                    .max()
                    .unwrap_or(0);
                let cand_q: Vec<f64> = candidates
                    .iter()
                    .map(|a| {
                        root.children
                            .get(a)
                            .map(|&c_id| &self.arena.chances[c_id])
                            .filter(|ch| ch.visit_count > 0)
                            .map_or(root.raw_value, |ch| ch.expected_value)
                    })
                    .collect();
                let visited_qs: Vec<f64> = legal_actions
                    .iter()
                    .filter_map(|a| {
                        root.children
                            .get(a)
                            .map(|&c_id| &self.arena.chances[c_id])
                            .filter(|ch| ch.visit_count > 0)
                            .map(|ch| ch.expected_value)
                    })
                    .collect();
                let gain = if visited_qs.is_empty() {
                    self.sigma_q_gain(&cand_q)
                } else {
                    self.sigma_q_gain(&visited_qs)
                };
                let mut scored: Vec<(Action, f64)> = candidates
                    .iter()
                    .zip(cand_q.iter())
                    .map(|(&a, &q)| {
                        let s = gumbel[a as usize]
                            + log_priors[a as usize]
                            + self.sigma_q(q, max_n, gain);
                        (a, s)
                    })
                    .collect();
                scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                candidates = scored.into_iter().map(|(a, _)| a).collect();
            }

            candidates.truncate(width);
            let schedule: Vec<_> = candidates.iter().copied().cycle().take(budget).collect();
            for chunk in schedule.chunks(bs) {
                self.simulate_batch(root_id, chunk, &root_priors, oracle, backend);
            }
        }

        // Build Completed-Q improved policy over ALL legal actions
        let root = &self.arena.decisions[root_id];
        let mut visited_prob_sum = 0.0_f64;
        let mut visited_pq_sum = 0.0_f64;
        let mut visited_qs = Vec::new();
        let mut max_visits = 0u32;
        for &a in &legal_actions {
            if let Some(&c_id) = root.children.get(&a) {
                let ch = &self.arena.chances[c_id];
                if ch.visit_count > 0 {
                    let p_a = f64::from(root_priors[a as usize]);
                    visited_prob_sum += p_a;
                    visited_pq_sum += p_a * ch.expected_value;
                    visited_qs.push(ch.expected_value);
                    if ch.visit_count > max_visits {
                        max_visits = ch.visit_count;
                    }
                }
            }
        }
        let v_mix = (root.raw_value + visited_pq_sum) / (1.0 + visited_prob_sum);
        let mut completed_q = [v_mix; NUM_ACTIONS];
        for &a in &legal_actions {
            if let Some(&c_id) = root.children.get(&a) {
                let ch = &self.arena.chances[c_id];
                if ch.visit_count > 0 {
                    completed_q[a as usize] = ch.expected_value;
                }
            }
        }
        let gain = if visited_qs.is_empty() {
            let legal_q: Vec<f64> = legal_actions.iter().map(|a| completed_q[*a as usize]).collect();
            self.sigma_q_gain(&legal_q)
        } else {
            self.sigma_q_gain(&visited_qs)
        };
        let mut improved_logits = [0.0_f32; NUM_ACTIONS];
        for i in 0..NUM_ACTIONS {
            improved_logits[i] =
                (log_priors[i] + self.sigma_q(completed_q[i], max_visits, gain)) as f32;
        }
        let policy = masked_softmax_with_co_suppression(&improved_logits, &root_mask, true);

        let mut chosen = candidates[0];
        let mut best_final = f64::NEG_INFINITY;
        for &a in &candidates {
            let idx = a as usize;
            let s = (if use_noise { gumbel[idx] } else { 0.0 })
                + log_priors[idx]
                + self.sigma_q(completed_q[idx], max_visits, gain);
            if s > best_final {
                best_final = s;
                chosen = a;
            }
        }

        let mut rows: Vec<CandidateRow> = legal_actions
            .iter()
            .map(|&a| {
                let (visits, q_val) = match root.children.get(&a) {
                    Some(&c_id) if self.arena.chances[c_id].visit_count > 0 => (
                        self.arena.chances[c_id].visit_count,
                        self.arena.chances[c_id].expected_value,
                    ),
                    _ => (0, root.raw_value),
                };
                CandidateRow {
                    action: a,
                    visits,
                    q_value: q_val,
                    prior: root_priors[a as usize],
                    prob: policy[a as usize],
                }
            })
            .collect();
        rows.sort_by(|a, b| {
            b.prob
                .total_cmp(&a.prob)
                .then_with(|| b.visits.cmp(&a.visits))
                .then_with(|| b.q_value.total_cmp(&a.q_value))
        });

        Ok(SearchResult {
            action: chosen,
            policy,
            root_value: root.q_value(),
            aux_p_success: root.aux_p_success,
            aux_expected_q: root.aux_expected_q,
            top_actions: rows,
            distinct_leaves: self.last_search_leaf_evals,
            action_mask: root_mask,
            had_safe_actions: root.had_safe_actions,
            sims_executed: self.last_sims_executed,
            tt_hits: self.last_tt_hits,
            tree_reused: self.last_tree_reused,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halving_rounds_spend_exactly_the_requested_budget() {
        assert!(halving_rounds(12, 192).eq([(12, 64), (6, 64), (3, 64)]));
        assert!(halving_rounds(8, 9).eq([(8, 8), (4, 1)]));
        for limit in 1..=NUM_ACTIONS {
            for budget in 1..=2048 {
                let mut width = limit.min(budget);
                let mut remaining = budget;
                for (count, size) in halving_rounds(limit, budget) {
                    assert_eq!(count, width);
                    assert!((1..=remaining).contains(&size));
                    width /= 2;
                    remaining -= size;
                }
                assert_eq!(remaining, 0);
            }
        }
    }
}
