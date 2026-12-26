pub mod safetensors_mlp;

use craftzero_core::{Action, FEATURE_DIM, NUM_ACTIONS, ScenarioOracle, SimState, encode_state};
use serde::Serialize;

pub use safetensors_mlp::SafetensorsMlp;

#[derive(Debug, Clone, Serialize)]
pub struct ModelInfo {
    pub model_name: String,
    pub schema: String,
    pub encoder: String,
    pub input_dim: usize,
    pub hidden_dim: usize,
    pub num_blocks: usize,
    pub num_actions: usize,
    pub step_penalty: f64,
    pub max_remaining_steps_scale: f64,
    pub rules_version: String,
    pub sha256: String,
    pub source_path: String,
    pub backend: String,
}

#[derive(Debug, Clone)]
pub struct BatchOutput {
    pub policy_logits: Vec<f32>,
    pub p_success: Vec<f32>,
    pub rem_steps: Vec<f32>,
    pub expected_quality_ratio: Vec<f32>,
}

/// Pluggable neural inference backend trait (pure-Rust SIMD MLP default for v1;
/// future backends such as optional `ort` can implement this trait without touching search).
pub trait NeuralBackend: Send + Sync {
    fn model_info(&self) -> &ModelInfo;
    fn forward_batch(&self, features: &[f32], batch_size: usize) -> BatchOutput;
}

/// Apply `CarefulObservation` logit suppression (`-25.0`) when another legal action exists,
/// then compute numerically stable masked softmax over legal actions.
#[must_use]
pub fn masked_softmax_with_co_suppression(
    logits: &[f32],
    mask: &[bool; NUM_ACTIONS],
    allow_careful_observation: bool,
) -> [f32; NUM_ACTIONS] {
    debug_assert_eq!(logits.len(), NUM_ACTIONS);
    let mut legal_count = 0usize;
    for &b in mask {
        if b {
            legal_count += 1;
        }
    }
    let mut probs = [0.0_f32; NUM_ACTIONS];
    if legal_count == 0 {
        return probs;
    }

    let co_idx = Action::CarefulObservation as usize;
    let suppress_co = !allow_careful_observation && mask[co_idx] && legal_count > 1;

    let mut row_max = f32::NEG_INFINITY;
    for i in 0..NUM_ACTIONS {
        if !mask[i] {
            continue;
        }
        let v = if suppress_co && i == co_idx {
            -25.0
        } else {
            logits[i]
        };
        if v > row_max {
            row_max = v;
        }
    }

    let mut sum = 0.0_f32;
    for i in 0..NUM_ACTIONS {
        if !mask[i] {
            continue;
        }
        let v = if suppress_co && i == co_idx {
            -25.0
        } else {
            logits[i]
        };
        let e = (v - row_max).exp();
        probs[i] = e;
        sum += e;
    }

    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0_f32 / sum;
        for i in 0..NUM_ACTIONS {
            if mask[i] {
                probs[i] *= inv;
            }
        }
    } else {
        let uniform = 1.0_f32 / legal_count as f32;
        for i in 0..NUM_ACTIONS {
            if mask[i] {
                probs[i] = uniform;
            }
        }
    }
    probs
}

/// Exact decomposed value composition matching `CraftResNetMLP.compose_target_value`.
#[inline]
#[must_use]
pub fn compose_target_value(
    p_success: f32,
    rem_steps: f32,
    current_step: i32,
    slb: i32,
    step_penalty: f64,
) -> f32 {
    let eff_rem = if (1..255).contains(&slb) {
        rem_steps.max(slb as f32)
    } else {
        rem_steps
    };
    let step_factor = (1.0_f32 - (step_penalty as f32) * (current_step as f32 + eff_rem))
        .clamp(0.0, 1.0);
    (p_success * step_factor).clamp(0.0, 1.0)
}

#[derive(Debug, Clone, Copy)]
pub struct EvaluatedLeaf {
    pub priors: [f32; NUM_ACTIONS],
    pub value: f32,
    pub p_success: f32,
    pub expected_quality_ratio: f32,
}

/// High-level evaluator combining `ScenarioOracle` O(1) lookups, 131-dim encoding,
/// `NeuralBackend`, `CarefulObservation` suppression, and sound `hard_bounds`.
pub struct NeuralEvaluator<'a> {
    pub backend: &'a dyn NeuralBackend,
    pub step_penalty: f64,
    pub allow_careful_observation: bool,
}

impl<'a> NeuralEvaluator<'a> {
    #[must_use]
    pub fn new(backend: &'a dyn NeuralBackend) -> Self {
        Self {
            step_penalty: backend.model_info().step_penalty,
            allow_careful_observation: false,
            backend,
        }
    }

    pub fn evaluate_batch(
        &self,
        oracle: &ScenarioOracle,
        states: &[SimState],
        masks: &[[bool; NUM_ACTIONS]],
    ) -> Vec<EvaluatedLeaf> {
        let n = states.len();
        if n == 0 {
            return Vec::new();
        }
        debug_assert_eq!(n, masks.len());

        let mut features = vec![0.0_f32; n * FEATURE_DIM];
        let mut slbs = Vec::with_capacity(n);
        for (i, st) in states.iter().enumerate() {
            let m = oracle.query_metrics(st);
            slbs.push(m.step_lb);
            let encoded = encode_state(st, &oracle.ctx, Some(m));
            features[i * FEATURE_DIM..(i + 1) * FEATURE_DIM].copy_from_slice(&encoded);
        }

        let out = self.backend.forward_batch(&features, n);
        let tq = oracle.ctx.target_quality.max(1) as f32;
        let mut results = Vec::with_capacity(n);
        for i in 0..n {
            let logits = &out.policy_logits[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS];
            let priors = masked_softmax_with_co_suppression(
                logits,
                &masks[i],
                self.allow_careful_observation,
            );
            let p_succ = out.p_success[i].clamp(0.0, 1.0);
            let exp_q = out.expected_quality_ratio[i].clamp(0.0, 1.0);
            let mut val = compose_target_value(
                p_succ,
                out.rem_steps[i],
                states[i].step,
                slbs[i],
                self.step_penalty,
            );
            let mut out_ps = p_succ;
            let mut out_eq = exp_q;

            if let Some((hb_val, hb_ps)) = oracle.hard_bounds(&states[i]) {
                val = hb_val as f32;
                out_ps = hb_ps as f32;
                out_eq = ((states[i].quality.max(0) as f32) / tq).min(1.0);
            }

            results.push(EvaluatedLeaf {
                priors,
                value: val,
                p_success: out_ps,
                expected_quality_ratio: out_eq,
            });
        }
        results
    }
}
