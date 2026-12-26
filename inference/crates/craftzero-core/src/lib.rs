pub mod catalog;
pub mod conditions;
pub mod constants;
pub mod encoder;
pub mod finish_solver;
pub mod identity;
pub mod oracle;
pub mod recipe;
pub mod rules;
pub mod state;

pub use catalog::{CatalogRecipe, CatalogRlvl, RaphaelCatalog, RecipeSignature};
pub use conditions::{
    MIRACLE_DIST, RULES_VERSION, calibrated, has_poor_condition, supports_adversarial,
};
pub use constants::{
    ALL_ACTIONS, Action, ComboState, Condition, FEATURE_DIM, NUM_ACTIONS, NUM_CONDITIONS,
};
pub use encoder::{O1LookupMetrics, encode_state};
pub use finish_solver::{CoreFinishSolver, FinishKey, FinishSolver};
pub use identity::{RecipeInput, RecipeMatch, build_context, identify};
pub use oracle::{
    MidstateSolution, MidstateSolver, ScenarioOracle, SolveOptions, SolveStatus, SolverDiskCache,
    count_game_steps, is_one_step_endgame_hopeless,
};
pub use recipe::{
    CrafterStats, RecipeSpec, SimContext, SimContextKey, fround, hq_percent_from_quality,
};
pub use rules::{
    action_base_cp_cost, action_base_durability_cost, action_cp_cost, action_durability_cost,
    action_success_rate, apply_action_outcome, chance_outcomes, is_action_legal, legal_action_mask,
    next_condition_dist, preview_progress_gain, preview_quality_gain,
};
pub use state::SimState;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_catalog_loads_and_finds_cosmic_recipe() {
        let cat = RaphaelCatalog::load_embedded().expect("embedded catalog should load");
        assert!(cat.recipes.len() > 10_000);
        let spec = cat
            .to_recipe_spec(37391, 100)
            .expect("cosmic recipe 37391 should exist");
        assert!(spec.progress > 0);
        assert!(spec.quality > 0);
    }

    #[test]
    fn sim_state_is_small_copy_and_hashable() {
        assert!(std::mem::size_of::<SimState>() <= 64);
        let mut set = rustc_hash::FxHashSet::default();
        let s = SimState::default();
        set.insert(s);
        assert!(set.contains(&s));
    }

    #[test]
    fn finish_solver_handles_basic_completion() {
        let cat = RaphaelCatalog::load_embedded().unwrap();
        let recipe = cat.to_recipe_spec(37391, 100).unwrap();
        let stats = CrafterStats {
            craftsmanship: 5400,
            control: 4900,
            cp: 640,
            level: 100,
            specialist: true,
            delineations: 3,
            manipulation: true,
            splendorous_buff: false,
        };
        let ctx = SimContext::create(recipe, stats, 0, None, 60);
        let init = SimState::initial(&ctx);
        let mut fs = FinishSolver::new(ctx.clone());
        assert!(fs.can_finish(&init));
        let seq = fs.find_finish_sequence(&init).expect("should find finish seq");
        assert!(!seq.is_empty());
        let mut cur = init;
        for act in seq {
            cur = apply_action_outcome(&cur, &ctx, act, true);
        }
        assert!(cur.is_completed(&ctx));
    }

    #[test]
    fn heart_and_soul_metrics_are_independent_of_condition_order() {
        let recipe = RaphaelCatalog::global_embedded()
            .to_recipe_spec(36208, 100)
            .unwrap();
        let stats = CrafterStats {
            cp: 120,
            specialist: true,
            manipulation: false,
            ..CrafterStats::default()
        };
        let ctx = SimContext::create(recipe, stats, 0, None, 80);
        let oracle = ScenarioOracle::new(ctx, 0.001, 1).unwrap();
        let normal = SimState {
            step: 30,
            progress: 8000,
            quality: 21000,
            durability: 5,
            cp: 6,
            trained_perfection_used: true,
            heart_and_soul_active: true,
            heart_and_soul_used: true,
            ..SimState::default()
        };
        let malleable = normal.with_condition(Condition::Malleable as u8);
        for (first, second) in [(normal, malleable), (malleable, normal)] {
            let worker = oracle.fork_worker();
            for state in [first, second, first] {
                let expected = if state == normal {
                    (false, 0, 255)
                } else {
                    (true, 21000, 1)
                };
                assert_eq!(worker.query_norm_metrics(&state), expected);
            }
        }
        // Tricks of the Trade preserves HS on Good, but cannot repeat Good indefinitely.
        let good = normal.with_condition(Condition::Good as u8);
        assert_eq!(oracle.query_norm_metrics(&good), (false, 0, 255));
    }
}
