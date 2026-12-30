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
        self.backup_chance(c_id, fallback, None);
    }

    #[inline]
    pub(crate) fn backup_chance(
        &mut self,
        c_id: ChanceId,
        fallback: f64,
        unseen: Option<&dyn Fn(&SimState) -> f64>,
    ) {
        let weighted_val = {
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
                    } else if let Some(estimate) = unseen {
                        // Outcome probabilities already include the branch probability.
                        // Keep the original condition weights within each observed branch.
                        for ((prob, state), &branch) in ch.outcomes.iter().zip(groups) {
                            if usize::from(branch) == g {
                                total_val += prob * estimate(state);
                            }
                        }
                        total_gp += g_probs[g];
                    }
                }
                if total_gp > 0.0 {
                    total_val / total_gp
                } else {
                    fallback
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
                if psum > 0.0 { wsum / psum } else { fallback }
            }
        };
        self.chances[c_id].expected_value = weighted_val;
    }

    #[inline]
    pub fn recompute_decision(&mut self, d_id: DecId) {
        self.backup_decision(d_id, false);
    }

    #[inline]
    pub(crate) fn backup_decision(&mut self, d_id: DecId, mean_backup: bool) {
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
            if mean_backup {
                node.bellman_value = mean_q;
            } else if num_legal > 0 && visited_actions >= num_legal {
                node.bellman_value = best_q;
            } else {
                node.bellman_value = best_q.max(mean_q);
            }
        } else {
            node.bellman_value = raw_v;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserve_branch_mass_until_both_outcomes_are_visited() {
        let mut arena = Arena::default();
        let st = SimState::default();
        let id = arena.alloc_chance(ChanceNode::new(
            Action::RapidSynthesis,
            vec![(0.5, st), (0.4, st), (0.1, st)],
            Some(vec![0, 1, 1]),
            Some([0.5, 0.5]),
            0.3,
        ));
        let win = arena.alloc_decision(st);
        let fail = arena.alloc_decision(st);
        for (i, value) in [(win, 1.), (fail, 0.1)] {
            let child = &mut arena.decisions[i];
            child.visit_count = 1;
            child.value_sum = value;
        }
        arena.chances[id].children[0] = Some(win);
        arena.recompute_chance(id, 1.);
        assert_eq!(arena.chances[id].expected_value, 1.);
        arena.backup_chance(id, 1., Some(&|_| 0.3));
        assert!((arena.chances[id].expected_value - 0.65).abs() < 1e-10);
        arena.backup_chance(id, 1., Some(&|_| 0.));
        assert_eq!(arena.chances[id].expected_value, 0.5);
        arena.chances[id].children[1] = Some(fail);
        arena.backup_chance(id, 0.1, Some(&|_| panic!("Both branches already visited")));
        assert!((arena.chances[id].expected_value - 0.55).abs() < 1e-10);
        arena.recompute_chance(id, 0.1);
        assert!((arena.chances[id].expected_value - 0.55).abs() < 1e-10);
    }

    #[test]
    fn visit_weighted_backup_does_not_change_visit_counts() {
        let mut arena = Arena::default();
        let d = arena.alloc_decision(SimState::default());
        arena.decisions[d].raw_value = 0.5;
        arena.decisions[d].num_legal_actions = 2;
        for (act, visits, value) in [(Action::BasicTouch, 1, 1.), (Action::BasicSynthesis, 3, 0.)] {
            let c = arena.alloc_chance(ChanceNode::new(act, vec![], None, None, value));
            arena.chances[c].visit_count = visits;
            arena.decisions[d].children.insert(act, c);
        }
        arena.recompute_decision(d);
        assert_eq!(arena.decisions[d].q_value(), 1.);
        assert_eq!(arena.decisions[d].visit_count, 5);
        arena.backup_decision(d, true);
        assert_eq!(arena.decisions[d].q_value(), 0.3);
        assert_eq!(arena.decisions[d].visit_count, 5);
    }
}
