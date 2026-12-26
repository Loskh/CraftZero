use craftzero_core::{Action, CrafterStats, RaphaelCatalog, ScenarioOracle, SimContext, SimState};
use craftzero_search::fixed_advice;

#[test]
fn trained_eye_must_preserve_a_guaranteed_finish() {
    let recipe = RaphaelCatalog::load_embedded()
        .unwrap()
        .to_recipe_spec(35584, 100)
        .unwrap();
    let stats = CrafterStats {
        craftsmanship: 3950,
        control: 3660,
        cp: 300,
        ..Default::default()
    };
    let mut ctx = SimContext::create(recipe, stats, 0, Some(1000), 80);
    let state = SimState::initial(&ctx);
    let oracle = ScenarioOracle::new(ctx.clone(), 0.001, 1).unwrap();
    assert!(oracle.finish_can_finish(&state));
    assert!(!oracle.finish_safe_mask(&state, true, None, true).0[Action::TrainedEye as usize]);
    assert_eq!(fixed_advice(&state, &ctx, &oracle), None);
    ctx.recipe.progress = 1;
    let easy = ScenarioOracle::new(ctx.clone(), 0.001, 1).unwrap();
    assert_eq!(
        fixed_advice(&state, &ctx, &easy),
        Some((Action::TrainedEye, "opener"))
    );
}
