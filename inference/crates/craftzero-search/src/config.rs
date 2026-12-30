use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RootPolicy {
    #[default]
    Halving,
    Puct,
}

/// Explicit, model-independent controls for paired search trials.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct SearchTuning {
    pub root: RootPolicy,
    /// Keep the learned Careful Observation logit on states where it is legal.
    pub allow_careful_observation: bool,
    /// Force immediate consumption of Heart and Soul on non-Good/Excellent conditions.
    pub enforce_hs_consume: bool,
    /// Let a legal Quick Innovation precede the forced Heart and Soul consumer.
    pub allow_hs_quick_innovation: bool,
    /// Retain success and failure probabilities before both have been sampled.
    pub fill_unseen_branches: bool,
    /// Back up the visit-weighted mean instead of the best visited action.
    pub mean_backup: bool,
    /// Optional override for Gumbel sequential-halving candidate width.
    pub gumbel_max_considered: Option<usize>,
    /// Optional override for Gumbel sigma Q scale.
    pub gumbel_c_scale: Option<f64>,
    /// Optional override for search & hard-bounds step penalty (default uses model metadata).
    pub step_penalty: Option<f64>,
    pub value_slope: f32,
    pub value_intercept: f32,
    /// Keep the most likely safe move when a challenger lacks this Q advantage.
    pub guard_margin: f64,
    pub guard_min_prior: f32,
    /// Optional per-decision cap when both confidence thresholds are met.
    pub confident_budget: Option<usize>,
    pub confident_prior: f32,
    pub confident_value: f32,
    /// Play Careful Observation immediately when it is the raw policy argmax over
    /// the safe root mask; otherwise keep it suppressed as usual.
    pub co_root_passthrough: bool,
    /// Let the strict handoff plan as if an active Heart and Soul were absent.
    /// Candidates are still verified against the real state.
    pub handoff_hs_probe: bool,
    /// Bound the handoff probe by this many solver nodes and drop every
    /// wall-clock limit, so handoff decisions do not depend on machine load.
    #[serde(default)]
    pub handoff_probe_nodes: Option<u64>,
    /// On `force_normal` recipes, re-plan on Excellent branches when a fixed
    /// suffix cannot be verified, and lock the certified state-to-plan map.
    #[serde(default)]
    pub handoff_reactive_excellent: bool,
    /// Also try the adversarial handle on `force_normal` recipes.
    #[serde(default)]
    pub handoff_adv_force_normal: bool,
    /// Gate leaf value and success by a logistic of the step slack before
    /// `max_steps`, with this many steps as the scale.
    pub horizon_scale: Option<f64>,
    /// Scale root log priors by the horizon gate, but never below this value.
    /// Requires `horizon_scale`.
    pub horizon_prior_min: Option<f64>,
    /// Confidence radius multiplier (kappa / sqrt(visits)) that lets Gumbel
    /// sequential halving stop at a round boundary once the leader is separated.
    /// Deterministic serving only; Halving root only.
    #[serde(default)]
    pub adaptive_halving_kappa: Option<f64>,
    /// New visits (tree-reuse visits excluded) each surviving candidate needs
    /// before an early stop. Defaults to 8; requires `adaptive_halving_kappa`.
    #[serde(default)]
    pub adaptive_min_new_visits: Option<u32>,
    /// Study arms drop the Raphael tables: the oracle has no solver handles. With
    /// `table_free_handoff_nodes` they use the table-free opening certificate.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub table_free: bool,
    /// Hand off with the table-free finisher, bounded by this many simulated
    /// outcomes per probe, instead of the solver-backed handoff.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub table_free_handoff_nodes: Option<u64>,
    /// Never hand off.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub disable_handoff: bool,
    /// Floor the value of leaves for which the table-free finisher certifies a
    /// win within this many simulated outcomes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_cert_nodes: Option<u64>,
    /// Temper the priors of interior PUCT nodes by `p^(1/t)`. The root keeps its
    /// priors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interior_prior_temp: Option<f64>,
    /// Deduct the visits a reused root already has from the simulation budget,
    /// keeping at least `max(32, budget / 8)` new simulations (capped at the
    /// budget).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub reuse_counts_toward_budget: bool,
    /// Also apply `confident_budget` when root `p_success <= low_value_threshold`
    /// (avoids spending full budget on already-lost positions).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub low_value_threshold: Option<f32>,
    /// Optional override for PUCT FPU reduction (gated by `uncertain_root_threshold` if set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fpu_reduction: Option<f64>,
    /// When set, `interior_prior_temp`, `fpu_reduction`, and `gumbel_max_considered`
    /// only activate on roots with `raw p_success < threshold`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertain_root_threshold: Option<f32>,
}

impl Default for SearchTuning {
    fn default() -> Self {
        Self {
            root: RootPolicy::Halving,
            allow_careful_observation: false,
            enforce_hs_consume: false,
            allow_hs_quick_innovation: false,
            fill_unseen_branches: false,
            mean_backup: false,
            gumbel_max_considered: None,
            gumbel_c_scale: None,
            step_penalty: None,
            value_slope: 1.,
            value_intercept: 0.,
            guard_margin: 0.,
            guard_min_prior: 0.8,
            confident_budget: None,
            confident_prior: 0.8,
            confident_value: 0.95,
            co_root_passthrough: false,
            handoff_hs_probe: false,
            handoff_probe_nodes: None,
            handoff_reactive_excellent: false,
            handoff_adv_force_normal: false,
            horizon_scale: None,
            horizon_prior_min: None,
            adaptive_halving_kappa: None,
            adaptive_min_new_visits: None,
            table_free: false,
            table_free_handoff_nodes: None,
            disable_handoff: false,
            leaf_cert_nodes: None,
            interior_prior_temp: None,
            reuse_counts_toward_budget: false,
            low_value_threshold: None,
            fpu_reduction: None,
            uncertain_root_threshold: None,
        }
    }
}

impl SearchTuning {
    pub fn validate(self) -> Result<(), &'static str> {
        if !(0.25..=4.).contains(&self.value_slope)
            || !(-4.0..=4.).contains(&self.value_intercept)
            || !(0.0..=1.).contains(&self.guard_margin)
            || self
                .gumbel_max_considered
                .is_some_and(|w| !(1..=craftzero_core::NUM_ACTIONS).contains(&w))
            || self
                .gumbel_c_scale
                .is_some_and(|s| !s.is_finite() || !(0.05..=20.0).contains(&s))
            || self
                .step_penalty
                .is_some_and(|p| !p.is_finite() || !(0.0..=0.05).contains(&p))
            || [
                self.guard_min_prior,
                self.confident_prior,
                self.confident_value,
            ]
            .iter()
            .any(|p| !(0.0..=1.).contains(p))
        {
            return Err("Invalid search thresholds or value calibration");
        }
        if self
            .handoff_probe_nodes
            .is_some_and(|n| !(1_000..=2_000_000).contains(&n))
        {
            return Err("handoff_probe_nodes must be in [1000, 2000000]");
        }
        if self
            .table_free_handoff_nodes
            .is_some_and(|n| !(1_000..=2_000_000).contains(&n))
        {
            return Err("table_free_handoff_nodes must be in [1000, 2000000]");
        }
        if self
            .leaf_cert_nodes
            .is_some_and(|n| !(100..=50_000).contains(&n))
        {
            return Err("leaf_cert_nodes must be in [100, 50000]");
        }
        if self
            .interior_prior_temp
            .is_some_and(|t| !(0.25..=4.0).contains(&t))
        {
            return Err("interior_prior_temp must be in [0.25, 4]");
        }
        if self
            .low_value_threshold
            .is_some_and(|v| !v.is_finite() || !(0.0..=0.5).contains(&v))
        {
            return Err("low_value_threshold must be in [0, 0.5]");
        }
        if self
            .fpu_reduction
            .is_some_and(|f| !f.is_finite() || !(0.0..=1.0).contains(&f))
        {
            return Err("fpu_reduction must be in [0, 1]");
        }
        if self
            .uncertain_root_threshold
            .is_some_and(|t| !t.is_finite() || !(0.0..=1.0).contains(&t) || t <= 0.0)
        {
            return Err("uncertain_root_threshold must be in (0, 1]");
        }
        if self.disable_handoff
            && (self.table_free_handoff_nodes.is_some()
                || self.handoff_probe_nodes.is_some()
                || self.handoff_reactive_excellent
                || self.handoff_adv_force_normal
                || self.handoff_hs_probe)
        {
            return Err("disable_handoff cannot be combined with handoff controls");
        }
        if self.table_free_handoff_nodes.is_some()
            && (self.handoff_probe_nodes.is_some() || self.handoff_adv_force_normal)
        {
            return Err(
                "table_free_handoff_nodes excludes handoff_probe_nodes and handoff_adv_force_normal",
            );
        }
        if self.co_root_passthrough && self.allow_careful_observation {
            return Err("co_root_passthrough and allow_careful_observation are mutually exclusive");
        }
        if self
            .horizon_scale
            .is_some_and(|s| !s.is_finite() || s <= 0.0 || s > 64.0)
        {
            return Err("horizon_scale must be in (0, 64]");
        }
        if self
            .horizon_prior_min
            .is_some_and(|t| !t.is_finite() || t <= 0.0 || t > 1.0 || self.horizon_scale.is_none())
        {
            return Err("horizon_prior_min must be in (0, 1] and requires horizon_scale");
        }
        if self
            .adaptive_halving_kappa
            .is_some_and(|k| !k.is_finite() || k <= 0.0 || k > 10.0)
        {
            return Err("adaptive_halving_kappa must be in (0, 10]");
        }
        if self.adaptive_halving_kappa.is_some() && self.root == RootPolicy::Puct {
            return Err("adaptive_halving_kappa requires the Halving root");
        }
        if self
            .adaptive_min_new_visits
            .is_some_and(|n| !(1..=256).contains(&n) || self.adaptive_halving_kappa.is_none())
        {
            return Err(
                "adaptive_min_new_visits must be in [1, 256] and requires adaptive_halving_kappa",
            );
        }
        Ok(())
    }

    #[must_use]
    pub fn for_serve() -> Self {
        #[cfg(feature = "v8-tablefree-default")]
        {
            Self {
                co_root_passthrough: true,
                table_free: true,
                table_free_handoff_nodes: Some(200_000),
                handoff_reactive_excellent: true,
                horizon_scale: Some(4.0),
                horizon_prior_min: Some(0.3),
                uncertain_root_threshold: Some(0.75),
                interior_prior_temp: Some(1.6),
                fpu_reduction: Some(0.05),
                gumbel_max_considered: Some(24),
                ..Self::default()
            }
        }
        #[cfg(all(feature = "v6-default", not(feature = "v8-tablefree-default")))]
        {
            Self {
                co_root_passthrough: true,
                handoff_probe_nodes: Some(25_000),
                handoff_reactive_excellent: true,
                horizon_scale: Some(4.0),
                horizon_prior_min: Some(0.3),
                ..Self::default()
            }
        }
        #[cfg(not(any(feature = "v6-default", feature = "v8-tablefree-default")))]
        {
            Self::default()
        }
    }

    pub(crate) fn budget(self, maximum: usize, prior: f32, chance: f32) -> usize {
        if (prior >= self.confident_prior && chance >= self.confident_value)
            || self.low_value_threshold.is_some_and(|lo| chance <= lo)
        {
            self.confident_budget.unwrap_or(maximum).min(maximum)
        } else {
            maximum
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SearchConfig {
    pub tuning: SearchTuning,
    pub num_simulations: usize,
    pub gumbel_max_considered: usize,
    pub gumbel_c_visit: f64,
    pub gumbel_c_scale: f64,
    pub gumbel_q_low_threshold: f64,
    pub gumbel_q_scale_cap: f64,
    pub c_puct: f64,
    pub fpu_reduction: f64,
    pub eval_batch_size: usize,
    pub virtual_loss: f64,
    pub reuse_tree: bool,
    pub use_transposition_table: bool,
    pub transposition_table_max_size: usize,
    pub prune_noop: bool,
    pub use_finish_solver: bool,
    pub step_penalty: f64,
    pub enforce_hs_consume: bool,
    pub prune_irrelevant_fa: bool,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            tuning: SearchTuning::default(),
            num_simulations: 192,
            gumbel_max_considered: 12,
            gumbel_c_visit: 50.0,
            gumbel_c_scale: 1.0,
            gumbel_q_low_threshold: 0.10,
            gumbel_q_scale_cap: 10.0,
            c_puct: 1.5,
            fpu_reduction: 0.2,
            eval_batch_size: 8,
            virtual_loss: 0.15,
            reuse_tree: true,
            use_transposition_table: true,
            transposition_table_max_size: 65_536,
            prune_noop: true,
            use_finish_solver: true,
            step_penalty: 1e-3,
            enforce_hs_consume: false,
            prune_irrelevant_fa: true,
        }
    }
}

impl SearchConfig {
    #[must_use]
    pub fn for_serve(sims: usize, step_penalty: f64) -> Self {
        Self {
            tuning: SearchTuning::for_serve(),
            num_simulations: sims,
            gumbel_max_considered: if sims >= 128 { 12 } else { 8 },
            step_penalty,
            ..Self::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cap_requires_both_confidence_thresholds() {
        let mut t = SearchTuning {
            confident_budget: Some(32),
            ..Default::default()
        };
        assert_eq!(t.budget(512, 0.99, 0.99), 32);
        assert_eq!(t.budget(512, 0.7, 0.99), 512);
        assert_eq!(t.budget(512, 0.99, 0.94), 512);
        assert_eq!(t.budget(8, 0.99, 0.99), 8);
        assert!(t.validate().is_ok());
        t.value_slope = f32::NAN;
        assert!(t.validate().is_err());
    }

    #[test]
    fn opt_in_controls_default_off() {
        let t: SearchTuning = SearchTuning::default();
        assert!(!t.co_root_passthrough && !t.handoff_hs_probe);
        assert!(t.horizon_scale.is_none() && t.horizon_prior_min.is_none());
    }

    #[test]
    fn serve_tuning_matches_feature_preset() {
        let t = SearchTuning::for_serve();
        assert!(t.validate().is_ok());
        #[cfg(feature = "v8-tablefree-default")]
        {
            assert!(t.co_root_passthrough && t.table_free && t.handoff_reactive_excellent);
            assert_eq!(t.table_free_handoff_nodes, Some(200_000));
            assert_eq!(t.horizon_scale, Some(4.0));
            assert_eq!(t.uncertain_root_threshold, Some(0.75));
            assert_eq!(t.interior_prior_temp, Some(1.6));
            assert_eq!(t.fpu_reduction, Some(0.05));
            assert_eq!(t.gumbel_max_considered, Some(24));
        }
        #[cfg(all(feature = "v6-default", not(feature = "v8-tablefree-default")))]
        {
            assert!(t.co_root_passthrough);
            assert_eq!(t.handoff_probe_nodes, Some(25_000));
            assert!(t.handoff_reactive_excellent);
            assert_eq!(t.horizon_scale, Some(4.0));
            assert_eq!(t.horizon_prior_min, Some(0.3));
        }
        #[cfg(not(any(feature = "v6-default", feature = "v8-tablefree-default")))]
        assert_eq!(t, SearchTuning::default());
    }

    #[test]
    fn handoff_controls_default_off_and_bound_probe_nodes() {
        let default = SearchTuning::default();
        assert!(default.handoff_probe_nodes.is_none());
        assert!(!default.handoff_reactive_excellent && !default.handoff_adv_force_normal);
        assert!(default.validate().is_ok());

        let with = |handoff_probe_nodes| SearchTuning {
            handoff_probe_nodes,
            ..Default::default()
        };
        for n in [1_000, 25_000, 2_000_000] {
            assert!(with(Some(n)).validate().is_ok(), "nodes {n}");
        }
        for n in [0, 999, 2_000_001, u64::MAX] {
            assert!(with(Some(n)).validate().is_err(), "nodes {n}");
        }
    }

    #[test]
    fn table_free_and_search_controls_default_off() {
        let default = SearchTuning::default();
        assert!(!default.table_free && !default.disable_handoff);
        assert!(default.table_free_handoff_nodes.is_none());
        assert!(default.leaf_cert_nodes.is_none() && default.interior_prior_temp.is_none());
        assert!(!default.reuse_counts_toward_budget);
        assert!(default.validate().is_ok());
    }

    #[test]
    fn table_free_and_search_control_ranges() {
        let d = SearchTuning::default();
        for n in [1_000, 2_000_000] {
            let t = SearchTuning {
                table_free_handoff_nodes: Some(n),
                ..d
            };
            assert!(t.validate().is_ok(), "handoff nodes {n}");
        }
        for n in [0, 999, 2_000_001] {
            let t = SearchTuning {
                table_free_handoff_nodes: Some(n),
                ..d
            };
            assert!(t.validate().is_err(), "handoff nodes {n}");
        }
        for n in [100, 50_000] {
            let t = SearchTuning {
                leaf_cert_nodes: Some(n),
                ..d
            };
            assert!(t.validate().is_ok(), "leaf nodes {n}");
        }
        for n in [0, 99, 50_001] {
            let t = SearchTuning {
                leaf_cert_nodes: Some(n),
                ..d
            };
            assert!(t.validate().is_err(), "leaf nodes {n}");
        }
        for temp in [0.25, 1.0, 4.0] {
            let t = SearchTuning {
                interior_prior_temp: Some(temp),
                ..d
            };
            assert!(t.validate().is_ok(), "temp {temp}");
        }
        for temp in [0.0, 0.249, 4.001, -1.0, f64::NAN, f64::INFINITY] {
            let t = SearchTuning {
                interior_prior_temp: Some(temp),
                ..d
            };
            assert!(t.validate().is_err(), "temp {temp}");
        }
    }

    #[test]
    fn handoff_modes_are_mutually_exclusive() {
        let off = SearchTuning {
            disable_handoff: true,
            ..Default::default()
        };
        assert!(off.validate().is_ok());
        let free = SearchTuning {
            table_free_handoff_nodes: Some(10_000),
            ..Default::default()
        };
        for conflicting in [
            SearchTuning {
                table_free_handoff_nodes: Some(10_000),
                ..off
            },
            SearchTuning {
                handoff_probe_nodes: Some(10_000),
                ..off
            },
            SearchTuning {
                handoff_reactive_excellent: true,
                ..off
            },
            SearchTuning {
                handoff_adv_force_normal: true,
                ..off
            },
            SearchTuning {
                handoff_hs_probe: true,
                ..off
            },
            SearchTuning {
                handoff_probe_nodes: Some(10_000),
                ..free
            },
            SearchTuning {
                handoff_adv_force_normal: true,
                ..free
            },
        ] {
            assert!(conflicting.validate().is_err(), "{conflicting:?}");
        }
        let reactive = SearchTuning {
            handoff_reactive_excellent: true,
            table_free: true,
            ..free
        };
        assert!(reactive.validate().is_ok());
    }

    #[test]
    fn careful_observation_controls_are_exclusive() {
        let mut t = SearchTuning {
            co_root_passthrough: true,
            ..Default::default()
        };
        assert!(t.validate().is_ok());
        t.allow_careful_observation = true;
        assert!(t.validate().is_err());
    }

    #[test]
    fn horizon_ranges_and_dependency() {
        let with = |horizon_scale, horizon_prior_min| SearchTuning {
            horizon_scale,
            horizon_prior_min,
            ..Default::default()
        };
        for s in [1e-3, 1.0, 64.0] {
            assert!(with(Some(s), None).validate().is_ok());
            assert!(with(Some(s), Some(1.0)).validate().is_ok());
            assert!(with(Some(s), Some(0.25)).validate().is_ok());
        }
        for s in [0.0, -1.0, 64.001, f64::NAN, f64::INFINITY] {
            assert!(with(Some(s), None).validate().is_err(), "scale {s}");
        }
        for t in [0.0, -0.5, 1.001, f64::NAN, f64::INFINITY] {
            assert!(with(Some(4.0), Some(t)).validate().is_err(), "min {t}");
        }
        assert!(with(None, Some(0.5)).validate().is_err());
    }

    #[test]
    fn adaptive_halving_defaults_ranges_and_dependencies() {
        let default = SearchTuning::default();
        assert!(default.adaptive_halving_kappa.is_none());
        assert!(default.adaptive_min_new_visits.is_none());

        let with = |adaptive_halving_kappa, adaptive_min_new_visits| SearchTuning {
            adaptive_halving_kappa,
            adaptive_min_new_visits,
            ..Default::default()
        };
        for k in [1e-3, 0.5, 10.0] {
            assert!(with(Some(k), None).validate().is_ok(), "kappa {k}");
        }
        for k in [0.0, -1.0, 10.001, f64::NAN, f64::INFINITY] {
            assert!(with(Some(k), None).validate().is_err(), "kappa {k}");
        }
        for n in [1, 8, 256] {
            assert!(with(Some(1.0), Some(n)).validate().is_ok(), "visits {n}");
        }
        for n in [0, 257] {
            assert!(with(Some(1.0), Some(n)).validate().is_err(), "visits {n}");
        }
        assert!(with(None, Some(8)).validate().is_err());
        let puct = SearchTuning {
            root: RootPolicy::Puct,
            ..with(Some(1.0), None)
        };
        assert!(puct.validate().is_err());
    }
}
