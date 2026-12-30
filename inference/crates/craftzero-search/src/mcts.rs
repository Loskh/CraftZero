use craftzero_core::{
    Action, Condition, NUM_ACTIONS, ScenarioOracle, SimContext, SimState, action_success_rate,
    apply_action_outcome, chance_outcomes, count_game_steps, is_action_legal, legal_action_mask,
    next_condition_dist, preview_progress_gain,
};
use craftzero_nn::{
    NeuralBackend, NeuralEvaluator, effective_rem_steps, horizon_gate,
    masked_softmax_with_co_suppression,
};
use rand::Rng;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::config::{RootPolicy, SearchConfig, SearchTuning};
use crate::nodes::{Arena, ChanceId, ChanceNode, DecId};
use crate::table_free::{TableFreeBounds, plan_leaf};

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
    /// The move before optional prior protection.
    pub proposed_action: Action,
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

fn protect_prior(
    rows: &[CandidateRow],
    prior_move: Action,
    proposed: Action,
    tuning: SearchTuning,
) -> Action {
    if tuning.guard_margin > 0.
        && proposed != prior_move
        && let Some(a) = rows.iter().find(|r| r.action == prior_move)
        && let Some(b) = rows.iter().find(|r| r.action == proposed)
        && a.prior >= tuning.guard_min_prior
        && a.visits > 0
        && b.visits > 0
        && b.q_value < a.q_value + tuning.guard_margin
    {
        return prior_move;
    }
    proposed
}

/// Priors of the legal actions raised to `1 / temp` and renormalized.
fn temper_priors(
    priors: &[f32; NUM_ACTIONS],
    legal: &[bool; NUM_ACTIONS],
    temp: f64,
) -> [f32; NUM_ACTIONS] {
    let exponent = temp.recip();
    let raised: [f64; NUM_ACTIONS] = std::array::from_fn(|i| {
        if legal[i] {
            f64::from(priors[i]).powf(exponent)
        } else {
            0.0
        }
    });
    let sum: f64 = raised.iter().sum();
    if sum > 0.0 {
        std::array::from_fn(|i| (raised[i] / sum) as f32)
    } else {
        *priors
    }
}

const LEAF_CERT_CACHE_CAP: usize = 16_384;
/// Leaves estimated to be further from the goal are not certified.
const LEAF_CERT_MAX_SLB: i32 = 8;

/// Table-free win certificates for search leaves.
struct LeafCert {
    bounds: TableFreeBounds,
    /// Game steps of the verified suffix, or `None` if none was found.
    cache: FxHashMap<SimState, Option<i32>>,
    max_nodes: u64,
}

impl LeafCert {
    fn new(ctx: SimContext, max_nodes: u64) -> Self {
        Self {
            bounds: TableFreeBounds::new(ctx),
            cache: FxHashMap::default(),
            max_nodes,
        }
    }

    fn steps(&mut self, state: &SimState, ctx: &SimContext, max_nodes: u64) -> Option<i32> {
        if self.max_nodes != max_nodes {
            self.max_nodes = max_nodes;
            self.cache.clear();
        }
        if let Some(&cached) = self.cache.get(state) {
            return cached;
        }
        let bounds = &mut self.bounds;
        let steps = (bounds.can_finish(state)
            && bounds.slb_fast(state) <= LEAF_CERT_MAX_SLB
            && bounds.qub_fast(state) >= ctx.target_quality)
            .then(|| plan_leaf(state, ctx, bounds, max_nodes))
            .flatten()
            .map(|plan| count_game_steps(&plan));
        if self.cache.len() < LEAF_CERT_CACHE_CAP {
            self.cache.insert(*state, steps);
        }
        steps
    }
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
    /// Built on first use; only with `tuning.leaf_cert_nodes`.
    leaf_cert: Option<Box<LeafCert>>,
    /// Whether gated prior-escape controls (`interior_prior_temp`, `fpu_reduction`,
    /// `gumbel_max_considered`) are active for the current search root.
    active_uncertain: bool,
}

type SimPath = (Vec<(DecId, ChanceId, usize)>, DecId);

/// State of the opt-in early stop across halving round boundaries.
struct EarlyStop {
    kappa: f64,
    min_new_visits: u32,
    /// Root visits before round 0, so tree-reuse visits never count as new.
    initial_visits: [u32; NUM_ACTIONS],
    prev_leader: Option<usize>,
}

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
            leaf_cert: None,
            active_uncertain: true,
        }
    }

    pub fn reset(&mut self) {
        self.root = None;
        self.arena.clear();
        self.node_table.clear();
        self.leaf_cert = None;
    }

    /// Raise a leaf that provably wins to at least the reward of that win.
    fn floor_certified_leaf(&mut self, id: DecId, max_nodes: u64, step_penalty: f64) {
        let node = &self.arena.decisions[id];
        if node.aux_p_success >= 0.999 {
            return;
        }
        let state = node.state;
        let cert = self
            .leaf_cert
            .get_or_insert_with(|| Box::new(LeafCert::new(self.ctx.clone(), max_nodes)));
        if let Some(steps) = cert.steps(&state, &self.ctx, max_nodes) {
            // `terminal_reward` of the latest step at which the suffix can end.
            let floor = (1.0 - step_penalty * f64::from(state.step + steps)).clamp(0.0, 1.0);
            let n = &mut self.arena.decisions[id];
            n.raw_value = n.raw_value.max(floor);
            n.bellman_value = n.raw_value;
            n.value_sum = n.raw_value;
            n.aux_p_success = 1.0;
        }
    }

    #[inline]
    fn effective_step_penalty(&self) -> f64 {
        self.config
            .tuning
            .step_penalty
            .unwrap_or(self.config.step_penalty)
    }

    #[inline]
    fn terminal_reward(ctx: &SimContext, step_penalty: f64, state: &SimState) -> f64 {
        if state.is_completed(ctx) && state.quality >= ctx.target_quality {
            (1.0 - step_penalty * state.step as f64).max(0.0)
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
        if (self.config.enforce_hs_consume || self.config.tuning.enforce_hs_consume)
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
                // Quick Innovation preserves Heart and Soul and does not tick
                // other buffs. Never re-enable a spent or otherwise illegal move.
                if self.config.tuning.allow_hs_quick_innovation {
                    let quick = Action::QuickInnovation as usize;
                    hs_mask[quick] = mask[quick];
                }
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

        let step_penalty = self.effective_step_penalty();
        for &id in node_ids {
            if self.arena.decisions[id].expanded {
                continue;
            }
            let st = self.arena.decisions[id].state;
            if st.is_search_terminal(&self.ctx) {
                let tv = Self::terminal_reward(&self.ctx, step_penalty, &st);
                let comp = if st.is_completed(&self.ctx) {
                    1.0_f32
                } else {
                    0.0_f32
                };
                let q_ratio =
                    (st.quality.max(0) as f32 / self.ctx.recipe.quality.max(1) as f32).min(1.0);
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

            if allow_hard_bounds && let Some(hb) = oracle.hard_bounds(&st) {
                let (hv, hp) =
                    craftzero_nn::reweight_hard_bound(hb, oracle.step_penalty, step_penalty);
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
                let tv = Self::terminal_reward(&self.ctx, step_penalty, &st);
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
        evaluator.step_penalty = step_penalty;
        evaluator.allow_careful_observation = self.config.tuning.allow_careful_observation;
        evaluator.calibration = (
            self.config.tuning.value_slope,
            self.config.tuning.value_intercept,
        );
        evaluator.horizon_scale = self.config.tuning.horizon_scale.map(|s| s as f32);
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
            // `allow_hard_bounds` marks a simulation leaf rather than the root.
            if allow_hard_bounds && let Some(max_nodes) = self.config.tuning.leaf_cert_nodes {
                self.floor_certified_leaf(id, max_nodes, step_penalty);
            }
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
                for (g_idx, (p_branch, s_mid)) in
                    [(p_succ, s_succ), (p_fail, s_fail)].into_iter().enumerate()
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
        let fpu_red = if self.active_uncertain {
            self.config
                .tuning
                .fpu_reduction
                .unwrap_or(self.config.fpu_reduction)
        } else {
            self.config.fpu_reduction
        };
        let fpu_val = node.raw_value - fpu_red;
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
        root_actions: impl ExactSizeIterator<Item = Option<Action>>,
        oracle: &ScenarioOracle,
        backend: &dyn NeuralBackend,
    ) {
        let count = root_actions.len();
        let mut paths: Vec<SimPath> = Vec::with_capacity(count);
        let mut leaves: Vec<DecId> = Vec::new();
        let mut seen_leaves: FxHashSet<DecId> = FxHashSet::default();

        for root_act in root_actions {
            let mut cur_id = root_id;
            let mut path: Vec<(DecId, ChanceId, usize)> = Vec::new();

            while self.arena.decisions[cur_id].expanded && !self.arena.decisions[cur_id].terminal {
                let act = if path.is_empty()
                    && let Some(fixed) = root_act
                {
                    fixed
                } else {
                    self.ensure_safe_mask(cur_id, oracle);
                    let node = &self.arena.decisions[cur_id];
                    let mut priors = node.priors;
                    // An empty path means `cur_id` is the root.
                    if !path.is_empty()
                        && self.active_uncertain
                        && let Some(temp) = self.config.tuning.interior_prior_temp
                        && (temp - 1.0).abs() > 1e-6
                    {
                        priors = temper_priors(&priors, &node.legal_mask, temp);
                    }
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
        self.last_sims_executed += count;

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
                if self.config.tuning.fill_unseen_branches {
                    let before = self.arena.decisions[d_id].raw_value;
                    let sp = self.effective_step_penalty();
                    let estimate = |state: &SimState| {
                        if state.is_search_terminal(&self.ctx) {
                            Self::terminal_reward(&self.ctx, sp, state)
                        } else {
                            before
                        }
                    };
                    self.arena.backup_chance(c_id, leaf_raw, Some(&estimate));
                } else {
                    self.arena.recompute_chance(c_id, leaf_raw);
                }
                self.arena
                    .backup_decision(d_id, self.config.tuning.mean_backup);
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
        let c_scale = self
            .config
            .tuning
            .gumbel_c_scale
            .unwrap_or(self.config.gumbel_c_scale);
        (self.config.gumbel_c_visit + f64::from(max_visits)) * c_scale * gain * q
    }

    fn root_visits(&self, root_id: DecId, action: Action) -> u32 {
        self.arena.decisions[root_id]
            .children
            .get(&action)
            .map_or(0, |&c_id| self.arena.chances[c_id].visit_count)
    }

    /// Records this halving boundary's leader and returns whether the later
    /// rounds can be skipped.
    fn halving_settled(
        &self,
        root_id: DecId,
        legal_actions: &[Action],
        survivors: &[Action],
        log_priors: &[f64; NUM_ACTIONS],
        later_rounds: impl Iterator<Item = (usize, usize)>,
        stop: &mut EarlyStop,
    ) -> bool {
        // Visits one survivor can still gain if every later round runs.
        let later: u32 = later_rounds
            .map(|(width, budget)| budget.div_ceil(width) as u32)
            .sum();
        if later == 0 {
            return false;
        }
        let root = &self.arena.decisions[root_id];
        let visits = |a: Action| self.root_visits(root_id, a);
        let visited_q = |a: Action| {
            root.children
                .get(&a)
                .map(|&c_id| &self.arena.chances[c_id])
                .filter(|ch| ch.visit_count > 0)
                .map(|ch| ch.expected_value)
        };
        let q = |a: Action| visited_q(a).unwrap_or(root.raw_value);
        let visited_qs: Vec<f64> = legal_actions.iter().filter_map(|&a| visited_q(a)).collect();
        let gain = self.sigma_q_gain(&visited_qs);
        let score =
            |a: Action, q: f64, max_n: u32| log_priors[a as usize] + self.sigma_q(q, max_n, gain);

        let max_n = legal_actions.iter().map(|&a| visits(a)).max().unwrap_or(0);
        let proj_max_n = survivors
            .iter()
            .map(|&a| visits(a) + later)
            .fold(max_n, u32::max);
        // Ties keep the earlier candidate, as the final pick does.
        let lead = survivors
            .iter()
            .copied()
            .reduce(|best, a| {
                if score(a, q(a), proj_max_n) > score(best, q(best), proj_max_n) {
                    a
                } else {
                    best
                }
            })
            .expect("halving keeps a candidate");

        if stop.prev_leader.replace(lead as usize) != Some(lead as usize) {
            return false;
        }
        if survivors.iter().any(|&a| {
            visits(a).saturating_sub(stop.initial_visits[a as usize]) < stop.min_new_visits
        }) {
            return false;
        }
        let unvisited_mass: f64 = legal_actions
            .iter()
            .filter(|&&a| visits(a) == 0)
            .map(|&a| f64::from(root.priors[a as usize]))
            .sum();
        if unvisited_mass >= 0.02 {
            return false;
        }
        let radius = |a: Action| stop.kappa / f64::from(visits(a).max(1)).sqrt();
        let lead_lcb = score(lead, q(lead) - radius(lead), proj_max_n);
        survivors.iter().filter(|&&b| b != lead).all(|&b| {
            lead_lcb > score(b, q(b) + radius(b), proj_max_n)
                // The final pick scales Q by the visits actually made, so the
                // leader must also be ahead there to be the move returned.
                && score(lead, q(lead), max_n) > score(b, q(b), max_n)
        })
    }

    /// The result for a root move chosen without running any simulation.
    fn forced_result(
        &self,
        root_id: DecId,
        action: Action,
        action_mask: [bool; NUM_ACTIONS],
    ) -> SearchResult {
        let mut policy = [0.0_f32; NUM_ACTIONS];
        policy[action as usize] = 1.0;
        let root = &self.arena.decisions[root_id];
        SearchResult {
            action,
            proposed_action: action,
            policy,
            root_value: root.q_value(),
            aux_p_success: root.aux_p_success,
            aux_expected_q: root.aux_expected_q,
            top_actions: vec![CandidateRow {
                action,
                visits: 1,
                q_value: root.q_value(),
                prior: 1.0,
                prob: 1.0,
            }],
            distinct_leaves: self.last_search_leaf_evals,
            action_mask,
            had_safe_actions: root.had_safe_actions,
            sims_executed: 0,
            tt_hits: self.last_tt_hits,
            tree_reused: self.last_tree_reused,
        }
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
        let tuning = self.config.tuning;
        tuning.validate()?;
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
            if let Some(cert) = &mut self.leaf_cert {
                cert.cache.clear();
            }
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
            return Ok(self.forced_result(root_id, legal_actions[0], root_mask));
        }

        let co = Action::CarefulObservation;
        if tuning.co_root_passthrough && !tuning.allow_careful_observation && root_mask[co as usize]
        {
            // The priors already carry the suppression, so rank the raw logits.
            let logits = NeuralEvaluator::new(backend)
                .raw_output(oracle, &state)
                .policy_logits;
            let raw_argmax = legal_actions.iter().copied().max_by(|&a, &b| {
                logits[a as usize]
                    .total_cmp(&logits[b as usize])
                    .then((b as u8).cmp(&(a as u8)))
            });
            if raw_argmax == Some(co) {
                return Ok(self.forced_result(root_id, co, root_mask));
            }
        }

        let prior_move = legal_actions
            .iter()
            .copied()
            .max_by(|&a, &b| {
                root_priors[a as usize]
                    .total_cmp(&root_priors[b as usize])
                    .then((b as u8).cmp(&(a as u8)))
            })
            .unwrap();
        self.active_uncertain = tuning
            .uncertain_root_threshold
            .is_none_or(|t| self.arena.decisions[root_id].aux_p_success < t);
        let mut budget = tuning.budget(
            self.config.num_simulations,
            root_priors[prior_move as usize],
            self.arena.decisions[root_id].aux_p_success,
        );
        if tuning.reuse_counts_toward_budget {
            // No simulation has run yet, so these visits were all inherited.
            let existing_visits: usize = self.arena.decisions[root_id]
                .children
                .values()
                .map(|&c_id| self.arena.chances[c_id].visit_count as usize)
                .sum();
            if existing_visits > 0 {
                // Keep enough new simulations to refresh the candidate estimates.
                let floor = (budget / 8).max(32).min(budget);
                budget = budget.saturating_sub(existing_visits).max(floor);
            }
        }
        let bs = self.config.eval_batch_size.max(1);
        let puct = tuning.root == RootPolicy::Puct;
        if puct && add_noise && temperature > 1e-6 {
            return Err("PUCT root supports deterministic inference only");
        }
        if puct {
            let mut left = budget;
            while left > 0 {
                let n = left.min(bs);
                // Select each root action after reserving the preceding path's
                // virtual loss, just as at deeper PUCT nodes.
                self.simulate_batch(root_id, std::iter::repeat_n(None, n), oracle, backend);
                left -= n;
            }
        }
        let mut log_priors = [-1e9_f64; NUM_ACTIONS];
        for &a in &legal_actions {
            let idx = a as usize;
            log_priors[idx] = f64::from(root_priors[idx]).max(1e-8).ln();
        }
        let root_gate = tuning
            .horizon_scale
            .filter(|_| {
                tuning.horizon_prior_min.is_some() || tuning.adaptive_halving_kappa.is_some()
            })
            .map(|scale| {
                let rem_steps = NeuralEvaluator::new(backend)
                    .raw_output(oracle, &state)
                    .rem_steps[0];
                horizon_gate(
                    state.step,
                    self.ctx.max_steps,
                    effective_rem_steps(rem_steps, oracle.query_metrics(&state).step_lb),
                    scale as f32,
                )
            });
        if let (Some(gate), Some(floor)) = (root_gate, tuning.horizon_prior_min) {
            let alpha = f64::from(gate).clamp(floor, 1.0);
            // Flatten the priors only when the deadline is actually close.
            if alpha < 0.9999 {
                for &a in &legal_actions {
                    log_priors[a as usize] *= alpha;
                }
            }
        }

        let use_noise = add_noise && temperature > 1e-6;
        let mut gumbel = [0.0_f64; NUM_ACTIONS];
        if use_noise {
            for slot in &mut gumbel {
                let u: f64 = rng.random_range(1e-6..1.0 - 1e-6);
                *slot = temperature * (-(-u.ln()).ln());
            }
        }

        let limit = if self.active_uncertain {
            self.config
                .tuning
                .gumbel_max_considered
                .unwrap_or(self.config.gumbel_max_considered)
        } else {
            self.config.gumbel_max_considered
        }
        .min(legal_actions.len());
        let mut candidates = legal_actions.clone();
        candidates.sort_by(|&a, &b| {
            let sa = gumbel[a as usize] + log_priors[a as usize];
            let sb = gumbel[b as usize] + log_priors[b as usize];
            sb.total_cmp(&sa)
        });
        let halving_budget = if puct { 0 } else { budget };
        // Early stopping is for deterministic decisions on a safe root with
        // ample step slack.
        let mut early_stop = tuning
            .adaptive_halving_kappa
            .filter(|_| {
                temperature == 0.0
                    && !add_noise
                    && self.config.use_finish_solver
                    && self.arena.decisions[root_id].had_safe_actions
                    && root_gate.is_none_or(|gate| gate >= 0.99)
            })
            .map(|kappa| EarlyStop {
                kappa,
                min_new_visits: tuning.adaptive_min_new_visits.unwrap_or(8),
                initial_visits: std::array::from_fn(|i| {
                    Action::from_u8(i as u8).map_or(0, |a| self.root_visits(root_id, a))
                }),
                prev_leader: None,
            });
        for (index, (width, budget)) in halving_rounds(limit, halving_budget).enumerate() {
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
                self.simulate_batch(root_id, chunk.iter().copied().map(Some), oracle, backend);
            }
            if let Some(stop) = &mut early_stop
                && self.halving_settled(
                    root_id,
                    &legal_actions,
                    &candidates,
                    &log_priors,
                    halving_rounds(limit, halving_budget).skip(index + 1),
                    stop,
                )
            {
                break;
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
            let legal_q: Vec<f64> = legal_actions
                .iter()
                .map(|a| completed_q[*a as usize])
                .collect();
            self.sigma_q_gain(&legal_q)
        } else {
            self.sigma_q_gain(&visited_qs)
        };
        let mut improved_logits = [0.0_f32; NUM_ACTIONS];
        for i in 0..NUM_ACTIONS {
            improved_logits[i] =
                (log_priors[i] + self.sigma_q(completed_q[i], max_visits, gain)) as f32;
        }
        let mut policy = masked_softmax_with_co_suppression(&improved_logits, &root_mask, true);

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
        if budget == 0 {
            policy = root_priors;
            chosen = prior_move;
        } else if puct {
            let total = rows.iter().map(|r| r.visits as f64).sum::<f64>();
            policy.fill(0.);
            for row in &rows {
                policy[row.action as usize] = (f64::from(row.visits) / total) as f32;
            }
            chosen = rows
                .iter()
                .max_by(|a, b| {
                    a.visits
                        .cmp(&b.visits)
                        .then(a.q_value.total_cmp(&b.q_value))
                        .then(a.prior.total_cmp(&b.prior))
                        .then((b.action as u8).cmp(&(a.action as u8)))
                })
                .unwrap()
                .action;
        }
        for row in &mut rows {
            row.prob = policy[row.action as usize];
        }
        let proposed_action = chosen;
        chosen = protect_prior(&rows, prior_move, chosen, tuning);
        rows.sort_by(|a, b| {
            b.prob
                .total_cmp(&a.prob)
                .then_with(|| b.visits.cmp(&a.visits))
                .then_with(|| b.q_value.total_cmp(&a.q_value))
        });

        Ok(SearchResult {
            action: chosen,
            proposed_action,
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

#[cfg(test)]
mod protection_tests {
    use super::*;

    #[test]
    fn require_visited_moves_and_preserve_strong_improvements() {
        let a = Action::BasicSynthesis;
        let b = Action::BasicTouch;
        let mut rows = [
            CandidateRow {
                action: a,
                visits: 5,
                q_value: 0.7,
                prior: 0.85,
                prob: 0.2,
            },
            CandidateRow {
                action: b,
                visits: 10,
                q_value: 0.71,
                prior: 0.15,
                prob: 0.8,
            },
        ];
        assert_eq!(protect_prior(&rows, a, b, SearchTuning::default()), b);
        let t = SearchTuning {
            guard_margin: 0.02,
            ..Default::default()
        };
        assert_eq!(protect_prior(&rows, a, b, t), a);
        rows[0].visits = 0;
        assert_eq!(protect_prior(&rows, a, b, t), b);
        rows[0].visits = 5;
        rows[1].q_value = 0.75;
        assert_eq!(protect_prior(&rows, a, b, t), b);
        rows[1].q_value = 0.71;
        rows[0].prior = 0.65;
        assert_eq!(protect_prior(&rows, a, b, t), b);
    }
}

#[cfg(test)]
mod opt_in_tests {
    use super::*;
    use craftzero_core::CrafterStats;
    use craftzero_data::RaphaelCatalog;
    use craftzero_nn::{BatchOutput, ModelInfo};
    use rand::{SeedableRng, rngs::StdRng};

    struct TestNet {
        info: ModelInfo,
        co_logit: f32,
    }

    impl NeuralBackend for TestNet {
        fn model_info(&self) -> &ModelInfo {
            &self.info
        }
        fn forward_batch(&self, _: &[f32], n: usize) -> BatchOutput {
            let mut policy_logits = vec![0.; n * NUM_ACTIONS];
            for row in policy_logits.chunks_mut(NUM_ACTIONS) {
                row[Action::BasicSynthesis as usize] = 3.;
                row[Action::BasicTouch as usize] = 2.5;
                row[Action::CarefulObservation as usize] = self.co_logit;
            }
            BatchOutput {
                policy_logits,
                p_success: vec![0.7; n],
                rem_steps: vec![4.; n],
                expected_quality_ratio: vec![0.6; n],
            }
        }
    }

    fn net(co_logit: f32) -> TestNet {
        TestNet {
            info: ModelInfo {
                model_name: "test".into(),
                schema: craftzero_nn::policy::POLICY_SCHEMA.into(),
                encoder: "policy128".into(),
                input_dim: 128,
                hidden_dim: 1,
                num_blocks: 0,
                num_actions: NUM_ACTIONS,
                step_penalty: 0.001,
                max_remaining_steps_scale: 40.,
                rules_version: String::new(),
                sha256: String::new(),
                source_path: String::new(),
                backend: "test".into(),
            },
            co_logit,
        }
    }

    fn scenario(specialist: bool) -> (SimContext, ScenarioOracle) {
        let recipe = RaphaelCatalog::global_embedded()
            .to_recipe_spec(35584, 100)
            .unwrap();
        let stats = CrafterStats {
            specialist,
            craftsmanship: 3500,
            control: 3000,
            cp: 140,
            ..Default::default()
        };
        let ctx = SimContext::create(recipe, stats, 0, Some(5000), 128);
        let oracle = ScenarioOracle::new(ctx.clone(), 0.001, 1).unwrap();
        (ctx, oracle)
    }

    fn run(
        (ctx, oracle): &(SimContext, ScenarioOracle),
        model: &impl NeuralBackend,
        state: SimState,
        budget: usize,
        tuning: SearchTuning,
    ) -> SearchResult {
        let mut cfg = SearchConfig::for_serve(budget, 0.001);
        cfg.tuning = tuning;
        StochasticMCTS::new(ctx.clone(), cfg).search(
            state,
            oracle,
            model,
            &mut StdRng::seed_from_u64(17),
            0.,
            false,
        )
    }

    /// Every observable field, so equality means an identical decision.
    fn fingerprint(r: &SearchResult) -> String {
        format!("{r:?}")
    }

    const PASSTHROUGH: fn() -> SearchTuning = || SearchTuning {
        co_root_passthrough: true,
        ..Default::default()
    };

    #[test]
    fn co_passthrough_plays_a_raw_argmax_co_without_search() {
        let env = scenario(true);
        let model = net(9.);
        let start = SimState::initial(&env.0);
        let co = Action::CarefulObservation;
        for budget in [0, 32] {
            let default = run(&env, &model, start, budget, SearchTuning::default());
            assert!(default.action_mask[co as usize]);
            let r = run(&env, &model, start, budget, PASSTHROUGH());
            assert_eq!((r.action, r.proposed_action), (co, co));
            assert_eq!(r.sims_executed, 0);
            assert_eq!(r.policy[co as usize], 1.0);
            assert_eq!(r.policy.iter().sum::<f32>(), 1.0);
            assert_eq!(r.action_mask, default.action_mask);
            assert_eq!(r.had_safe_actions, default.had_safe_actions);
            assert_eq!(r.root_value, f64::from(0.7_f32 * (1.0 - 0.001 * 4.0)));
            assert_eq!(r.aux_p_success, 0.7);
            assert_eq!(r.top_actions.len(), 1);
            assert_eq!(r.top_actions[0].action, co);
        }
    }

    #[test]
    fn co_passthrough_otherwise_matches_the_default() {
        let start_of = |env: &(SimContext, ScenarioOracle)| SimState::initial(&env.0);
        // Legal CO that is not the argmax, including a tie that a lower index wins.
        let specialist = scenario(true);
        // Illegal CO: an exact no-op even when the network prefers it.
        let generalist = scenario(false);
        for (env, co_logit) in [(&specialist, 2.), (&specialist, 3.), (&generalist, 9.)] {
            let model = net(co_logit);
            for budget in [0, 32] {
                let state = start_of(env);
                let default = run(env, &model, state, budget, SearchTuning::default());
                let r = run(env, &model, state, budget, PASSTHROUGH());
                assert_eq!(fingerprint(&r), fingerprint(&default));
                assert_ne!(r.action, Action::CarefulObservation);
            }
        }
    }

    #[test]
    fn horizon_controls_soften_root_priors_only_near_the_deadline() {
        let env = scenario(true);
        let model = net(0.);
        let start = SimState::initial(&env.0);
        let late = SimState { step: 120, ..start };
        let tuned = |scale, floor| SearchTuning {
            horizon_scale: Some(scale),
            horizon_prior_min: floor,
            ..Default::default()
        };

        // A saturated gate is an exact identity, for value and priors.
        let default = run(&env, &model, start, 32, SearchTuning::default());
        let early = run(&env, &model, start, 32, tuned(1.0, Some(0.25)));
        assert_eq!(fingerprint(&early), fingerprint(&default));

        let value_only = run(&env, &model, late, 32, tuned(8.0, None));
        let both = run(&env, &model, late, 32, tuned(8.0, Some(0.25)));
        assert_eq!(both.sims_executed, 32);
        assert!(both.action_mask[both.action as usize]);
        assert!((both.policy.iter().sum::<f32>() - 1.).abs() < 1e-5);
        assert_ne!(both.policy, value_only.policy);
        // A floor of one disables the softening.
        let floored = run(&env, &model, late, 32, tuned(8.0, Some(1.0)));
        assert_eq!(fingerprint(&floored), fingerprint(&value_only));
    }

    /// Fixed priors on chosen actions. With `value_gap`, success is high only
    /// while Muscle Memory is up, which only a first-step cast can provide.
    struct GapNet {
        info: ModelInfo,
        logits: &'static [(Action, f32)],
        value_gap: bool,
    }

    impl NeuralBackend for GapNet {
        fn model_info(&self) -> &ModelInfo {
            &self.info
        }
        fn forward_batch(&self, x: &[f32], n: usize) -> BatchOutput {
            let mut policy_logits = vec![0.; n * NUM_ACTIONS];
            for row in policy_logits.chunks_mut(NUM_ACTIONS) {
                for &(action, logit) in self.logits {
                    row[action as usize] = logit;
                }
            }
            let p_success = x
                .chunks(x.len() / n)
                .map(|row| match (self.value_gap, row[16] > 0.) {
                    (false, _) => 0.7,
                    (true, true) => 0.9,
                    (true, false) => 0.2,
                })
                .collect();
            BatchOutput {
                policy_logits,
                p_success,
                rem_steps: vec![4.; n],
                expected_quality_ratio: vec![0.6; n],
            }
        }
    }

    const BUDGET: usize = 512;

    fn decisive() -> GapNet {
        GapNet {
            info: net(0.).info,
            logits: &[(Action::MuscleMemory, 12.)],
            value_gap: true,
        }
    }

    fn roomy() -> (SimContext, ScenarioOracle) {
        let recipe = RaphaelCatalog::global_embedded()
            .to_recipe_spec(35584, 100)
            .unwrap();
        let stats = CrafterStats {
            craftsmanship: 5000,
            control: 4800,
            cp: 600,
            ..Default::default()
        };
        let ctx = SimContext::create(recipe, stats, 0, Some(5000), 128);
        let oracle = ScenarioOracle::new(ctx.clone(), 0.001, 1).unwrap();
        (ctx, oracle)
    }

    fn adaptive(kappa: f64) -> SearchTuning {
        SearchTuning {
            adaptive_halving_kappa: Some(kappa),
            ..Default::default()
        }
    }

    fn total_visits(r: &SearchResult) -> usize {
        r.top_actions.iter().map(|row| row.visits as usize).sum()
    }

    #[test]
    fn adaptive_halving_stops_a_decisive_root_early() {
        let env = roomy();
        let model = decisive();
        let start = SimState::initial(&env.0);
        let fixed = run(&env, &model, start, BUDGET, SearchTuning::default());
        assert!(fixed.had_safe_actions);
        assert_eq!(fixed.sims_executed, BUDGET);
        let r = run(&env, &model, start, BUDGET, adaptive(0.5));
        assert!(r.sims_executed > 0 && r.sims_executed < BUDGET);
        assert_eq!(r.action, fixed.action);
        assert_eq!(r.action, Action::MuscleMemory);
        assert_eq!(total_visits(&r), r.sims_executed);
        assert!((r.policy.iter().sum::<f32>() - 1.).abs() < 1e-5);
    }

    #[test]
    fn adaptive_halving_counts_only_new_visits_on_a_reused_root() {
        let (ctx, oracle) = roomy();
        let model = decisive();
        let start = SimState::initial(&ctx);
        // The same first search, then a second one on the inherited tree.
        let second = |min_new_visits| {
            let mut cfg = SearchConfig::for_serve(BUDGET, 0.001);
            cfg.tuning = adaptive(0.5);
            let mut mcts = StochasticMCTS::new(ctx.clone(), cfg);
            let mut rng = StdRng::seed_from_u64(17);
            let first = mcts.search(start, &oracle, &model, &mut rng, 0., false);
            mcts.config.tuning.adaptive_min_new_visits = Some(min_new_visits);
            let next = mcts.search(start, &oracle, &model, &mut rng, 0., false);
            assert!(next.tree_reused);
            assert_eq!(
                total_visits(&next) - total_visits(&first),
                next.sims_executed
            );
            next.sims_executed
        };
        let early = second(8);
        assert!(early > 0 && early < BUDGET);
        // Survivors gain about 42 new visits by the last boundary and inherit as
        // many again, so only new visits fall short of 64.
        assert_eq!(second(64), BUDGET);
    }

    #[test]
    fn adaptive_halving_spends_the_budget_on_a_tied_root() {
        let env = roomy();
        let model = GapNet {
            info: net(0.).info,
            logits: &[(Action::MuscleMemory, 12.), (Action::Reflect, 12.)],
            value_gap: false,
        };
        let start = SimState::initial(&env.0);
        let r = run(&env, &model, start, BUDGET, adaptive(1.0));
        assert!(r.had_safe_actions);
        assert_eq!(r.sims_executed, BUDGET);
        let fixed = run(&env, &model, start, BUDGET, SearchTuning::default());
        assert_eq!(fingerprint(&r), fingerprint(&fixed));
    }

    /// One synthesis and half a base-quality touch short of the goal.
    fn certifiable_state(ctx: &SimContext) -> SimState {
        SimState {
            step: 10,
            progress: ctx.recipe.progress - ctx.base_progress,
            quality: ctx.target_quality - ctx.base_quality / 2,
            durability: 30,
            cp: 120,
            ..SimState::initial(ctx)
        }
    }

    #[test]
    fn leaf_certificate_floors_only_certified_leaves() {
        let (ctx, oracle) = roomy();
        let model = net(0.);
        let good = certifiable_state(&ctx);
        let bad = SimState {
            quality: 0,
            cp: 0,
            durability: 10,
            ..good
        };
        let mut bounds = TableFreeBounds::new(ctx.clone());
        let plan = plan_leaf(&good, &ctx, &mut bounds, 5_000).expect("certificate");
        assert!(crate::robust_dominated(&good, &ctx, &plan, 4096, None));
        assert!(plan_leaf(&bad, &ctx, &mut bounds, 5_000).is_none());

        let expand = |leaf_cert_nodes, allow_hard_bounds| {
            let mut cfg = SearchConfig::for_serve(8, 0.001);
            cfg.tuning.leaf_cert_nodes = leaf_cert_nodes;
            let mut mcts = StochasticMCTS::new(ctx.clone(), cfg);
            let ids = [good, bad].map(|s| mcts.arena.alloc_decision(s));
            mcts.expand_batch(&ids, &oracle, &model, allow_hard_bounds);
            assert_eq!(mcts.leaf_cert.is_some(), leaf_cert_nodes.is_some() && allow_hard_bounds);
            ids.map(|id| {
                let n = &mcts.arena.decisions[id];
                assert!(!n.terminal && n.visit_count == 1);
                assert_eq!((n.value_sum, n.bellman_value), (n.raw_value, n.raw_value));
                assert_eq!(n.q_value(), n.raw_value);
                (n.raw_value, n.aux_p_success, n.priors)
            })
        };
        let off = expand(None, true);
        let on = expand(Some(5_000), true);
        let floor = 1.0 - 0.001 * f64::from(good.step + count_game_steps(&plan));
        assert!(off[0].0 < floor && off[0].1 < 0.999);
        assert_eq!((on[0].0, on[0].1), (floor, 1.0));
        assert_eq!(on[0].2, off[0].2);
        assert_eq!(on[1], off[1]);
        // The root is not a simulation leaf.
        assert_eq!(expand(Some(5_000), false), expand(None, false));
    }

    #[test]
    fn leaf_certificate_is_dropped_with_the_tree() {
        let (ctx, oracle) = roomy();
        let mut cfg = SearchConfig::for_serve(64, 0.001);
        cfg.tuning.leaf_cert_nodes = Some(2_000);
        let mut mcts = StochasticMCTS::new(ctx.clone(), cfg);
        let state = SimState {
            quality: ctx.target_quality - 2 * ctx.base_quality,
            ..certifiable_state(&ctx)
        };
        let mut rng = StdRng::seed_from_u64(17);
        let result = mcts.search(state, &oracle, &net(0.), &mut rng, 0., false);
        assert!(result.action_mask[result.action as usize]);
        let cached = &mcts.leaf_cert.as_ref().expect("leaves were checked").cache;
        assert!(cached.values().any(Option::is_some));
        mcts.reset();
        assert!(mcts.leaf_cert.is_none());
    }

    #[test]
    fn tempered_priors_soften_legal_actions_only() {
        let mut legal = [false; NUM_ACTIONS];
        legal[0] = true;
        legal[1] = true;
        let mut priors = [0.0; NUM_ACTIONS];
        priors[0] = 0.9;
        priors[1] = 0.1;
        let soft = temper_priors(&priors, &legal, 2.0);
        assert!((soft[0] - 0.75).abs() < 1e-6 && (soft[1] - 0.25).abs() < 1e-6);
        assert!(soft[2..].iter().all(|&p| p == 0.0));
        let sharp = temper_priors(&priors, &legal, 0.5);
        assert!(sharp[0] > priors[0]);
        assert_eq!(temper_priors(&[0.0; NUM_ACTIONS], &legal, 2.0), [0.0; NUM_ACTIONS]);
    }

    #[test]
    fn interior_prior_temperature_leaves_the_root_alone() {
        let (ctx, oracle) = roomy();
        let model = GapNet {
            info: net(0.).info,
            logits: &[(Action::MuscleMemory, 8.), (Action::Veneration, 8.)],
            value_gap: false,
        };
        // The result and the share of visits below the root that follow the
        // favored prior, Veneration.
        let play = |interior_prior_temp| {
            let mut cfg = SearchConfig::for_serve(256, 0.001);
            cfg.tuning.interior_prior_temp = interior_prior_temp;
            let mut mcts = StochasticMCTS::new(ctx.clone(), cfg);
            let result = mcts.search(
                SimState::initial(&ctx),
                &oracle,
                &model,
                &mut StdRng::seed_from_u64(17),
                0.,
                false,
            );
            let root = mcts.root.unwrap();
            let (mut favored, mut total) = (0, 0);
            for (id, node) in mcts.arena.decisions.iter().enumerate() {
                if id == root {
                    continue;
                }
                for (&action, &chance) in &node.children {
                    let visits = mcts.arena.chances[chance].visit_count;
                    total += visits;
                    favored += visits * u32::from(action == Action::Veneration);
                }
            }
            let share = f64::from(favored) / f64::from(total);
            (result, share, mcts.arena.decisions[root].priors)
        };
        let (none, peaked, root_priors) = play(None);
        let (one, _, _) = play(Some(1.0));
        assert_eq!(fingerprint(&one), fingerprint(&none));
        let (soft, softest, soft_root_priors) = play(Some(4.0));
        let (two, softer, two_root_priors) = play(Some(2.0));
        assert_eq!(soft_root_priors, root_priors);
        assert_eq!(two_root_priors, root_priors);
        for r in [&soft, &two] {
            for row in &r.top_actions {
                assert_eq!(row.prior, root_priors[row.action as usize]);
            }
        }
        assert!(softer < peaked && softest < softer, "{peaked} {softer} {softest}");
    }

    #[test]
    fn reuse_counts_toward_budget_only_when_opted_in() {
        let (ctx, oracle) = roomy();
        let model = net(0.);
        let start = SimState::initial(&ctx);
        let floor = (BUDGET / 8).max(32).min(BUDGET);
        let inherited = |mcts: &StochasticMCTS| -> usize {
            mcts.arena.decisions[mcts.root.unwrap()]
                .children
                .values()
                .map(|&c_id| mcts.arena.chances[c_id].visit_count as usize)
                .sum()
        };
        for reuse_counts in [false, true] {
            let mut cfg = SearchConfig::for_serve(BUDGET, 0.001);
            cfg.tuning = SearchTuning::default();
            cfg.tuning.reuse_counts_toward_budget = reuse_counts;
            let mut mcts = StochasticMCTS::new(ctx.clone(), cfg);
            let mut rng = StdRng::seed_from_u64(17);
            // A fresh root has no visits to deduct.
            let first = mcts.search(start, &oracle, &model, &mut rng, 0., false);
            assert!(!first.tree_reused);
            assert_eq!(first.sims_executed, BUDGET);

            // The whole budget is inherited, so only the floor remains.
            let second = mcts.search(start, &oracle, &model, &mut rng, 0., false);
            assert!(second.tree_reused);
            if reuse_counts {
                assert!(second.sims_executed < BUDGET);
                assert_eq!(second.sims_executed, floor);
            } else {
                assert_eq!(second.sims_executed, BUDGET);
            }

            // A child root inherits part of the budget.
            let next = chance_outcomes(&start, &ctx, second.action)[0].1;
            assert!(mcts.advance_root_any(next, Some(second.action), None, true));
            let existing = inherited(&mcts);
            assert!(existing > 0 && existing < BUDGET - floor, "{existing}");
            let third = mcts.search(next, &oracle, &model, &mut rng, 0., false);
            assert!(third.tree_reused);
            let expected = if reuse_counts {
                BUDGET - existing
            } else {
                BUDGET
            };
            assert_eq!(third.sims_executed, expected);
        }
    }

    #[test]
    fn adaptive_halving_off_spends_the_budget() {
        let env = roomy();
        let start = SimState::initial(&env.0);
        let r = run(&env, &decisive(), start, BUDGET, SearchTuning::default());
        assert_eq!(r.sims_executed, BUDGET);
    }

    #[test]
    fn adaptive_halving_respects_the_safety_gates() {
        let (ctx, oracle) = roomy();
        let model = decisive();
        let start = SimState::initial(&ctx);
        let sims = |tuning, temperature, add_noise, use_finish_solver| {
            let mut cfg = SearchConfig::for_serve(BUDGET, 0.001);
            cfg.tuning = tuning;
            cfg.use_finish_solver = use_finish_solver;
            StochasticMCTS::new(ctx.clone(), cfg)
                .search(
                    start,
                    &oracle,
                    &model,
                    &mut StdRng::seed_from_u64(17),
                    temperature,
                    add_noise,
                )
                .sims_executed
        };
        let horizon = |scale| SearchTuning {
            horizon_scale: Some(scale),
            ..adaptive(0.5)
        };
        assert!(sims(adaptive(0.5), 0., false, true) < BUDGET);
        assert_eq!(sims(adaptive(0.5), 1., false, true), BUDGET);
        assert_eq!(sims(adaptive(0.5), 0., true, true), BUDGET);
        assert_eq!(sims(adaptive(0.5), 0., false, false), BUDGET);
        // A saturated horizon gate permits stopping; a gate below 0.99 does not.
        assert!(sims(horizon(1.0), 0., false, true) < BUDGET);
        assert_eq!(sims(horizon(64.0), 0., false, true), BUDGET);
    }
}
