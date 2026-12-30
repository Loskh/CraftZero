pub mod policy;
pub mod safetensors_mlp;

use craftzero_core::{Action, FEATURE_DIM, NUM_ACTIONS, ScenarioOracle, SimState, encode_state};
use policy::{POLICY_DIM, POLICY_SCHEMA, POLICY_SCHEMA_V2, encode_policy, encode_policy_v2};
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

/// Reweight a proven `ScenarioOracle::hard_bounds` value from `oracle.step_penalty`
/// to an ablated `target_penalty` without modifying `craftzero-core`.
#[inline]
#[must_use]
pub fn reweight_hard_bound(
    hb: (f64, f64),
    base_penalty: f64,
    target_penalty: f64,
) -> (f64, f64) {
    let (val, ps) = hb;
    if ps > 0.0 && base_penalty > 0.0 && (target_penalty - base_penalty).abs() > 1e-12 {
        let total_steps = ((1.0 - val) / base_penalty).max(0.0);
        ((1.0 - target_penalty * total_steps).max(0.0), ps)
    } else {
        hb
    }
}

/// Predicted remaining steps, floored by the solver's step lower bound when known.
#[inline]
#[must_use]
pub fn effective_rem_steps(rem_steps: f32, slb: i32) -> f32 {
    if (1..255).contains(&slb) {
        rem_steps.max(slb as f32)
    } else {
        rem_steps
    }
}

/// Logistic gate on the step slack left before `max_steps`: near 1 with ample
/// slack, 0.5 when the slack is zero, near 0 when the deadline will be missed.
#[inline]
#[must_use]
pub fn horizon_gate(current_step: i32, max_steps: i32, eff_rem: f32, scale: f32) -> f32 {
    let left = (max_steps - current_step).max(0) as f32;
    // A tiny positive `f64` scale can round to zero as `f32`.
    let z = (left - eff_rem) / scale.max(f32::MIN_POSITIVE);
    if z >= 20.0 {
        1.0
    } else if z <= -20.0 {
        0.0
    } else {
        1.0 / (1.0 + (-z).exp())
    }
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
    let eff_rem = effective_rem_steps(rem_steps, slb);
    let step_factor =
        (1.0_f32 - (step_penalty as f32) * (current_step as f32 + eff_rem)).clamp(0.0, 1.0);
    (p_success * step_factor).clamp(0.0, 1.0)
}

#[derive(Debug, Clone, Copy)]
pub struct EvaluatedLeaf {
    pub priors: [f32; NUM_ACTIONS],
    pub value: f32,
    pub p_success: f32,
    pub expected_quality_ratio: f32,
}

/// High-level evaluator combining `ScenarioOracle` O(1) lookups, model-specific encoding,
/// `NeuralBackend`, `CarefulObservation` suppression, and sound `hard_bounds`.
pub struct NeuralEvaluator<'a> {
    pub backend: &'a dyn NeuralBackend,
    pub step_penalty: f64,
    pub allow_careful_observation: bool,
    /// Optional logit calibration (slope, intercept) applied before hard bounds.
    pub calibration: (f32, f32),
    /// Optional [`horizon_gate`] scale applied to value and success before hard bounds.
    pub horizon_scale: Option<f32>,
}

impl<'a> NeuralEvaluator<'a> {
    #[must_use]
    pub fn new(backend: &'a dyn NeuralBackend) -> Self {
        Self {
            step_penalty: backend.model_info().step_penalty,
            allow_careful_observation: false,
            calibration: (1., 0.),
            horizon_scale: None,
            backend,
        }
    }

    pub fn raw_output(&self, oracle: &ScenarioOracle, state: &SimState) -> BatchOutput {
        let schema = self.backend.model_info().schema.as_str();
        if schema == POLICY_SCHEMA_V2 {
            self.backend
                .forward_batch(&encode_policy_v2(state, &oracle.ctx), 1)
        } else if schema == POLICY_SCHEMA {
            self.backend
                .forward_batch(&encode_policy(state, &oracle.ctx), 1)
        } else {
            let encoded = encode_state(state, &oracle.ctx, Some(oracle.query_metrics(state)));
            self.backend.forward_batch(&encoded, 1)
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

        let schema = self.backend.model_info().schema.as_str();
        let online_v2 = schema == POLICY_SCHEMA_V2;
        let online = online_v2 || schema == POLICY_SCHEMA;
        let width = if online { POLICY_DIM } else { FEATURE_DIM };
        let mut features = vec![0.0_f32; n * width];
        let mut slbs = Vec::with_capacity(n);
        for (i, st) in states.iter().enumerate() {
            let m = oracle.query_metrics(st);
            slbs.push(m.step_lb);
            let row = &mut features[i * width..(i + 1) * width];
            if online_v2 {
                row.copy_from_slice(&encode_policy_v2(st, &oracle.ctx));
            } else if online {
                row.copy_from_slice(&encode_policy(st, &oracle.ctx));
            } else {
                row.copy_from_slice(&encode_state(st, &oracle.ctx, Some(m)));
            }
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
            let p_succ = calibrate_probability(out.p_success[i], self.calibration);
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

            if let Some(scale) = self.horizon_scale {
                let gate = horizon_gate(
                    states[i].step,
                    oracle.ctx.max_steps,
                    effective_rem_steps(out.rem_steps[i], slbs[i]),
                    scale,
                );
                val *= gate;
                out_ps *= gate;
            }

            if let Some(hb) = oracle.hard_bounds(&states[i]) {
                let (hb_val, hb_ps) =
                    reweight_hard_bound(hb, oracle.step_penalty, self.step_penalty);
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

fn calibrate_probability(prob: f32, (slope, intercept): (f32, f32)) -> f32 {
    let p = prob.clamp(0., 1.);
    if (slope, intercept) == (1., 0.) || p == 0. || p == 1. {
        return p;
    }
    let logit = (p / (1. - p)).ln();
    1. / (1. + (-slope * logit - intercept).exp())
}

#[cfg(test)]
mod horizon_tests {
    use super::*;
    use craftzero_core::{CrafterStats, RecipeSpec, SimContext};

    #[test]
    fn gate_is_monotonic_and_clamped() {
        // Zero slack is the midpoint; a passed deadline leaves no slack.
        assert_eq!(horizon_gate(60, 80, 20.0, 4.0), 0.5);
        assert_eq!(horizon_gate(90, 80, 0.0, 4.0), 0.5);
        // z = +-20 and beyond saturate exactly.
        assert_eq!(horizon_gate(0, 80, 0.0, 4.0), 1.0);
        assert_eq!(horizon_gate(0, 80, 1.0, 1e-3), 1.0);
        assert_eq!(horizon_gate(80, 80, 80.0, 4.0), 0.0);
        assert_eq!(horizon_gate(80, 80, 20.0, f32::MIN_POSITIVE), 0.0);
        assert_eq!(horizon_gate(60, 80, 20.0, 0.0), 0.5);

        for scale in [0.5, 4.0, 64.0] {
            let by_step: Vec<_> = (0..=90).map(|s| horizon_gate(s, 80, 20.0, scale)).collect();
            assert!(by_step.windows(2).all(|w| w[1] <= w[0]));
            let by_rem: Vec<_> = (0..=90)
                .map(|r| horizon_gate(40, 80, r as f32, scale))
                .collect();
            assert!(by_rem.windows(2).all(|w| w[1] <= w[0]));
            assert!(
                by_step
                    .iter()
                    .chain(&by_rem)
                    .all(|g| (0.0..=1.0).contains(g))
            );
        }
    }

    struct Fixed(ModelInfo);
    impl NeuralBackend for Fixed {
        fn model_info(&self) -> &ModelInfo {
            &self.0
        }
        fn forward_batch(&self, _: &[f32], n: usize) -> BatchOutput {
            BatchOutput {
                policy_logits: vec![0.0; n * NUM_ACTIONS],
                p_success: vec![0.8; n],
                rem_steps: vec![40.0; n],
                expected_quality_ratio: vec![0.5; n],
            }
        }
    }

    #[test]
    fn gate_scales_network_heads_but_never_hard_bounds() {
        let mut condition_probs = [0.0; craftzero_core::NUM_CONDITIONS];
        condition_probs[0] = 1.0;
        let recipe = RecipeSpec {
            name: "test".into(),
            rlvl: 710,
            progress: 1000,
            quality: 2000,
            durability: 40,
            progress_divider: 170,
            quality_divider: 150,
            progress_modifier: 90,
            quality_modifier: 75,
            conditions_flag: 1,
            is_expert: false,
            condition_probs,
            stellar_steady_hand_charges: 0,
            job_level: 100,
            recipe_id: Some(1),
            force_normal: true,
            condition_version: String::new(),
            condition_source: String::new(),
            condition_samples: None,
            condition_note: String::new(),
        };
        let stats = CrafterStats {
            cp: 100,
            ..Default::default()
        };
        let ctx = SimContext::create(recipe, stats, 0, Some(2000), 80);
        let open = SimState {
            step: 40,
            ..SimState::initial(&ctx)
        };
        let done = SimState {
            step: 79,
            progress: 1000,
            quality: 2000,
            ..open
        };
        let broken = SimState {
            durability: 0,
            ..open
        };
        let states = [open, done, broken];
        let oracle = ScenarioOracle::new(ctx, 0.001, 1).unwrap();
        assert!(oracle.hard_bounds(&open).is_none());

        let model = Fixed(ModelInfo {
            model_name: "test".into(),
            schema: POLICY_SCHEMA.into(),
            encoder: "policy128".into(),
            input_dim: POLICY_DIM,
            hidden_dim: 1,
            num_blocks: 0,
            num_actions: NUM_ACTIONS,
            step_penalty: 0.001,
            max_remaining_steps_scale: 40.,
            rules_version: String::new(),
            sha256: String::new(),
            source_path: String::new(),
            backend: "test".into(),
        });
        let masks = [[true; NUM_ACTIONS]; 3];
        let mut evaluator = NeuralEvaluator::new(&model);
        assert!(evaluator.horizon_scale.is_none());
        let plain = evaluator.evaluate_batch(&oracle, &states, &masks);
        evaluator.horizon_scale = Some(8.0);
        let gated = evaluator.evaluate_batch(&oracle, &states, &masks);

        // 40 steps left and 40 predicted: the gate is exactly one half.
        assert_eq!(gated[0].value, plain[0].value * 0.5);
        assert_eq!(gated[0].p_success, plain[0].p_success * 0.5);
        assert_eq!(gated[0].priors, plain[0].priors);
        assert_eq!(
            gated[0].expected_quality_ratio,
            plain[0].expected_quality_ratio
        );
        for i in [1, 2] {
            let (value, p_success) = oracle.hard_bounds(&states[i]).unwrap();
            for leaf in [plain[i], gated[i]] {
                assert_eq!(leaf.value, value as f32);
                assert_eq!(leaf.p_success, p_success as f32);
            }
        }
        assert_eq!(gated[1].p_success, 1.0);
    }
}

#[cfg(test)]
mod calibration_tests {
    use super::calibrate_probability;
    #[test]
    fn calibration_preserves_identity_and_endpoints() {
        for p in [0., 0.0001, 0.2, 0.5, 0.98, 1.] {
            assert_eq!(calibrate_probability(p, (1., 0.)), p);
        }
        let c = (2., 0.);
        assert_eq!(calibrate_probability(1., c), 1.);
        assert_eq!(calibrate_probability(0., c), 0.);
        assert!((calibrate_probability(0.75, c) - 0.9).abs() < 1e-6);
        assert!((calibrate_probability(0.5, (1., 3f32.ln())) - 0.75).abs() < 1e-6);
    }
}
