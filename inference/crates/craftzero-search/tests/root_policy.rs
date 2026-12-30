use craftzero_core::{Action, CrafterStats, NUM_ACTIONS, ScenarioOracle, SimContext, SimState};
use craftzero_data::RaphaelCatalog;
use craftzero_nn::{BatchOutput, ModelInfo, NeuralBackend};
use craftzero_search::{RootPolicy, SearchConfig, SearchTuning, StochasticMCTS};
use rand::{SeedableRng, rngs::StdRng};

struct TestNet(ModelInfo);
impl NeuralBackend for TestNet {
    fn model_info(&self) -> &ModelInfo {
        &self.0
    }

    fn forward_batch(&self, _: &[f32], n: usize) -> BatchOutput {
        let mut policy_logits = vec![0.; n * NUM_ACTIONS];
        for row in policy_logits.chunks_exact_mut(NUM_ACTIONS) {
            row[Action::BasicSynthesis as usize] = 3.;
            row[Action::CarefulObservation as usize] = 9.;
        }
        BatchOutput {
            policy_logits,
            p_success: vec![0.7; n],
            rem_steps: vec![4.; n],
            expected_quality_ratio: vec![0.6; n],
        }
    }
}

#[test]
fn equal_budgets_and_optional_caps_for_both_root_methods() {
    let model = TestNet(ModelInfo {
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
    });
    let recipe = RaphaelCatalog::global_embedded()
        .to_recipe_spec(35584, 100)
        .unwrap();
    let stats = CrafterStats {
        specialist: true,
        craftsmanship: 3500,
        control: 3000,
        cp: 140,
        ..Default::default()
    };
    let ctx = SimContext::create(recipe, stats, 0, Some(5000), 128);
    let st = SimState::initial(&ctx);
    let oracle = ScenarioOracle::new(ctx.clone(), 0.001, 1).unwrap();
    let active = SimState {
        heart_and_soul_used: true,
        heart_and_soul_active: true,
        ..st
    };
    for enabled in [false, true] {
        let mut cfg = SearchConfig::for_serve(0, 0.001);
        cfg.tuning.enforce_hs_consume = true;
        cfg.tuning.allow_hs_quick_innovation = enabled;
        cfg.use_finish_solver = false;
        let mut search = StochasticMCTS::new(ctx.clone(), cfg);
        let mut rng = StdRng::seed_from_u64(17);
        let r = search.search(active, &oracle, &model, &mut rng, 0., false);
        assert_eq!(r.action_mask[Action::QuickInnovation as usize], enabled);
        assert!(r.action_mask[Action::PreciseTouch as usize]);
        assert!(!r.action_mask[Action::BasicTouch as usize]);
        let spent = SimState {
            quick_innovation_used: true,
            ..active
        };
        let r = search.search(spent, &oracle, &model, &mut rng, 0., false);
        assert!(!r.action_mask[Action::QuickInnovation as usize]);
    }
    {
        let mut cfg = SearchConfig::for_serve(0, 0.001);
        assert!(!cfg.enforce_hs_consume && !cfg.tuning.enforce_hs_consume);
        cfg.use_finish_solver = false;
        let mut search = StochasticMCTS::new(ctx.clone(), cfg);
        let mut rng = StdRng::seed_from_u64(17);
        let r = search.search(active, &oracle, &model, &mut rng, 0., false);
        assert!(r.action_mask[Action::BasicTouch as usize]);
        assert!(r.action_mask[Action::Reflect as usize]);
        assert!(r.action_mask[Action::CarefulObservation as usize]);
        assert!(r.action_mask[Action::QuickInnovation as usize]);
    }
    {
        let mut cfg = SearchConfig::for_serve(16, 0.001);
        cfg.tuning.gumbel_max_considered = Some(2);
        let mut search = StochasticMCTS::new(ctx.clone(), cfg);
        let mut rng = StdRng::seed_from_u64(17);
        let r = search.search(st, &oracle, &model, &mut rng, 0., false);
        let visited = r.top_actions.iter().filter(|row| row.visits > 0).count();
        assert_eq!(visited, 2);
        assert_eq!(r.sims_executed, 16);
    }
    for enabled in [false, true] {
        let mut cfg = SearchConfig::for_serve(0, 0.001);
        cfg.tuning.allow_careful_observation = enabled;
        let mut search = StochasticMCTS::new(ctx.clone(), cfg);
        let mut rng = StdRng::seed_from_u64(17);
        let r = search.search(st, &oracle, &model, &mut rng, 0., false);
        assert!(r.action_mask[Action::CarefulObservation as usize]);
        assert_eq!(r.action == Action::CarefulObservation, enabled);
        let exhausted = SimState {
            careful_obs_used: 3,
            ..st
        };
        let r = search.search(exhausted, &oracle, &model, &mut rng, 0., false);
        assert!(!r.action_mask[Action::CarefulObservation as usize]);
        assert_ne!(r.action, Action::CarefulObservation);
    }
    for root in [RootPolicy::Halving, RootPolicy::Puct] {
        for (cap, expected) in [(None, 33), (Some(7), 7), (Some(0), 0), (Some(64), 33)] {
            let mut cfg = SearchConfig::for_serve(33, 0.001);
            cfg.tuning = SearchTuning {
                root,
                confident_budget: cap,
                confident_prior: 0.,
                confident_value: 0.,
                ..Default::default()
            };
            let mut search = StochasticMCTS::new(ctx.clone(), cfg);
            let mut rng = StdRng::seed_from_u64(17);
            let result = search.search(st, &oracle, &model, &mut rng, 0., false);
            assert!(result.top_actions.len() > 1);
            assert_eq!(result.sims_executed, expected);
            assert!(result.action_mask[result.action as usize]);
            assert_eq!(result.action, result.proposed_action);
            assert_eq!(
                result
                    .top_actions
                    .iter()
                    .map(|r| r.visits as usize)
                    .sum::<usize>(),
                expected
            );
            assert!((result.policy.iter().sum::<f32>() - 1.).abs() < 1e-5);
            for row in &result.top_actions {
                assert_eq!(row.prob, result.policy[row.action as usize]);
                if root == RootPolicy::Puct && expected > 0 {
                    assert!((row.prob - row.visits as f32 / expected as f32).abs() < 1e-5);
                }
            }
            if root == RootPolicy::Puct && expected > 0 {
                assert_eq!(result.action, result.top_actions[0].action);
            }
        }
    }
}
