use craftzero_core::{Action, NUM_ACTIONS, SimState};
use rustc_hash::FxHashMap;

pub type DecId = usize;
pub type ChanceId = usize;

#[derive(Debug, Clone)]
pub struct DecisionNode {
    pub state: SimState,
    pub legal_mask: [bool; NUM_ACTIONS],
    pub priors: [f32; NUM_ACTIONS],
    pub raw_value: f64,
    pub bellman_value: f64,
    pub aux_p_success: f32,
    pub aux_expected_q: f32,
    pub visit_count: u32,
    pub value_sum: f64,
    pub children: FxHashMap<Action, ChanceId>,
    pub expanded: bool,
    pub terminal: bool,
    pub terminal_value: f64,
    pub virtual_loss_count: u32,
    pub safe_mask_applied: bool,
    pub had_safe_actions: bool,
    pub num_legal_actions: usize,
}

impl DecisionNode {
    #[must_use]
    pub fn new(state: SimState) -> Self {
        Self {
            state,
            legal_mask: [false; NUM_ACTIONS],
            priors: [0.0; NUM_ACTIONS],
            raw_value: 0.0,
            bellman_value: 0.0,
            aux_p_success: 0.0,
            aux_expected_q: 0.0,
            visit_count: 0,
            value_sum: 0.0,
            children: FxHashMap::default(),
            expanded: false,
            terminal: false,
            terminal_value: 0.0,
            virtual_loss_count: 0,
            safe_mask_applied: false,
            had_safe_actions: true,
            num_legal_actions: 0,
        }
    }

    #[inline]
    #[must_use]
    pub fn q_value(&self) -> f64 {
        if self.terminal {
            return self.terminal_value;
        }
        if self.visit_count > 1 && self.virtual_loss_count == 0 {
            return self.bellman_value;
        }
        let denom = self.visit_count + self.virtual_loss_count;
        if denom == 0 {
            self.raw_value
        } else {
            self.value_sum / f64::from(denom)
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChanceNode {
    pub action: Action,
    pub outcomes: Vec<(f64, SimState)>,
    pub outcome_groups: Option<Vec<u8>>,
    pub group_probs: Option<[f64; 2]>,
    pub children: Vec<Option<DecId>>,
    pub visit_count: u32,
    pub expected_value: f64,
    pub virtual_loss_count: u32,
    pub child_virtual_losses: Vec<u32>,
    pub child_visit_counts: Vec<u32>,
}

impl ChanceNode {
    #[must_use]
    pub fn new(
        action: Action,
        outcomes: Vec<(f64, SimState)>,
        outcome_groups: Option<Vec<u8>>,
        group_probs: Option<[f64; 2]>,
        fallback_value: f64,
    ) -> Self {
        let len = outcomes.len();
        Self {
            action,
            outcomes,
            outcome_groups,
            group_probs,
            children: vec![None; len],
            visit_count: 0,
            expected_value: fallback_value,
            virtual_loss_count: 0,
            child_virtual_losses: vec![0; len],
            child_visit_counts: vec![0; len],
        }
    }
}

/// Arena-indexed DAG storage avoiding Rc/RefCell overhead completely.
#[derive(Debug, Default)]
pub struct Arena {
    pub decisions: Vec<DecisionNode>,
    pub chances: Vec<ChanceNode>,
}

impl Arena {
    #[inline]
    pub fn clear(&mut self) {
        self.decisions.clear();
        self.chances.clear();
    }

    #[inline]
    pub fn alloc_decision(&mut self, state: SimState) -> DecId {
        let id = self.decisions.len();
        self.decisions.push(DecisionNode::new(state));
        id
    }

    #[inline]
    pub fn alloc_chance(&mut self, node: ChanceNode) -> ChanceId {
        let id = self.chances.len();
        self.chances.push(node);
        id
    }

    #[inline]
    pub fn recompute_chance(&mut self, c_id: ChanceId, fallback: f64) {
        let (weighted_val, has_any) = {
            let ch = &self.chances[c_id];
            if let (Some(groups), Some(g_probs)) = (ch.outcome_groups.as_ref(), ch.group_probs) {
                let mut g_wsum = [0.0_f64; 2];
                let mut g_psum = [0.0_f64; 2];
                for i in 0..ch.outcomes.len() {
                    if let Some(child_id) = ch.children[i] {
                        let child = &self.decisions[child_id];
                        if child.visit_count > 0 {
                            let g = groups[i] as usize;
                            let prob = ch.outcomes[i].0;
                            g_wsum[g] += prob * child.q_value();
                            g_psum[g] += prob;
                        }
                    }
                }
                let mut total_gp = 0.0_f64;
                let mut total_val = 0.0_f64;
                for g in 0..2 {
                    if g_psum[g] > 0.0 {
                        total_val += g_probs[g] * (g_wsum[g] / g_psum[g]);
                        total_gp += g_probs[g];
                    }
                }
                if total_gp > 0.0 {
                    (total_val / total_gp, true)
                } else {
                    (fallback, false)
                }
            } else {
                let mut wsum = 0.0_f64;
                let mut psum = 0.0_f64;
                for i in 0..ch.outcomes.len() {
                    if let Some(child_id) = ch.children[i] {
                        let child = &self.decisions[child_id];
                        if child.visit_count > 0 {
                            let prob = ch.outcomes[i].0;
                            wsum += prob * child.q_value();
                            psum += prob;
                        }
                    }
                }
                if psum > 0.0 {
                    (wsum / psum, true)
                } else {
                    (fallback, false)
                }
            }
        };
        let _ = has_any;
        self.chances[c_id].expected_value = weighted_val;
    }

    #[inline]
    pub fn recompute_decision(&mut self, d_id: DecId) {
        if self.decisions[d_id].terminal {
            return;
        }
        let raw_v = self.decisions[d_id].raw_value;
        let num_legal = self.decisions[d_id].num_legal_actions;
        let mut v_sum = raw_v;
        let mut v_cnt = 1u32;
        let mut best_q = f64::NEG_INFINITY;
        let mut visited_actions = 0usize;

        for &c_id in self.decisions[d_id].children.values() {
            let ch = &self.chances[c_id];
            if ch.visit_count > 0 {
                let ev = ch.expected_value;
                v_sum += f64::from(ch.visit_count) * ev;
                v_cnt += ch.visit_count;
                visited_actions += 1;
                if ev > best_q {
                    best_q = ev;
                }
            }
        }
        let node = &mut self.decisions[d_id];
        node.value_sum = v_sum;
        node.visit_count = v_cnt;
        if visited_actions > 0 {
            let mean_q = v_sum / f64::from(v_cnt);
            if num_legal > 0 && visited_actions >= num_legal {
                node.bellman_value = best_q;
            } else {
                node.bellman_value = best_q.max(mean_q);
            }
        } else {
            node.bellman_value = raw_v;
        }
    }
}
