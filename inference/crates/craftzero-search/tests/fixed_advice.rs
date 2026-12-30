use craftzero_data::RaphaelCatalog;
use craftzero_core::{
    Action, CrafterStats, ScenarioOracle, SimContext, SimState,
    apply_action_outcome, is_action_legal,
};
use craftzero_search::fixed_advice;

fn user_stats() -> CrafterStats {
    CrafterStats {
        craftsmanship: 5140,
        control: 4585,
        cp: 565,
        ..Default::default()
    }
}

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

#[test]
fn finish_advice_uses_shortest_repair_route_after_quality_target() {
    let recipe = RaphaelCatalog::load_embedded()
        .unwrap()
        .to_recipe_spec(37355, 100)
        .unwrap();
    let ctx = SimContext::create(recipe, user_stats(), 0, Some(480), 80);
    let state = SimState {
        step: 12,
        progress: 6961,
        quality: 480,
        durability: 5,
        cp: 357,
        inner_quiet: 2,
        veneration: 3,
        trained_perfection_used: true,
        ..SimState::initial(&ctx)
    };
    let oracle = ScenarioOracle::new(ctx.clone(), 0.001, 1).unwrap();

    assert!(oracle.finish_can_finish(&state));
    assert_eq!(
        oracle.find_finish_sequence(&state),
        Some(vec![Action::ImmaculateMend, Action::Groundwork])
    );
    assert_eq!(
        fixed_advice(&state, &ctx, &oracle),
        Some((Action::ImmaculateMend, "finish"))
    );
}

#[test]
fn finish_advice_does_not_repair_when_durability_is_already_sufficient() {
    let recipe = RaphaelCatalog::load_embedded()
        .unwrap()
        .to_recipe_spec(37355, 100)
        .unwrap();
    let ctx = SimContext::create(recipe, user_stats(), 0, Some(480), 80);
    // dur=40 satisfies dur + 30 < max_dur (80), and cp=250 can afford ImmaculateMend,
    // yet 2 buffed Groundworks (2 * 1474 = 2948) finish directly with zero repairs.
    let state = SimState {
        step: 10,
        progress: 6250,
        quality: 480,
        durability: 40,
        cp: 250,
        veneration: 3,
        trained_perfection_used: true,
        ..SimState::initial(&ctx)
    };
    let oracle = ScenarioOracle::new(ctx.clone(), 0.001, 1).unwrap();

    assert_eq!(
        oracle.find_finish_sequence(&state),
        Some(vec![Action::Groundwork, Action::Groundwork])
    );
    assert_eq!(
        fixed_advice(&state, &ctx, &oracle),
        Some((Action::Groundwork, "finish"))
    );
}

#[test]
fn finish_advice_uses_masters_mend_when_immaculate_mend_unavailable_or_pruned() {
    // Subcase A: cp=106 (< 112) cannot afford ImmaculateMend on recipe 37355.
    let recipe_37355 = RaphaelCatalog::load_embedded()
        .unwrap()
        .to_recipe_spec(37355, 100)
        .unwrap();
    let ctx_a = SimContext::create(recipe_37355, user_stats(), 0, Some(480), 80);
    let state_a = SimState {
        step: 12,
        progress: 6961,
        quality: 480,
        durability: 5,
        cp: 106,
        veneration: 3,
        trained_perfection_used: true,
        ..SimState::initial(&ctx_a)
    };
    let oracle_a = ScenarioOracle::new(ctx_a.clone(), 0.001, 1).unwrap();
    assert_eq!(
        oracle_a.find_finish_sequence(&state_a),
        Some(vec![Action::MastersMend, Action::Groundwork])
    );
    assert_eq!(
        fixed_advice(&state_a, &ctx_a, &oracle_a),
        Some((Action::MastersMend, "finish"))
    );

    // Subcase B: 40-durability recipe 36165 at dur=10 (10 + 30 >= 40 prunes ImmaculateMend)
    // with waste_not=1 (PrudentSynthesis illegal) and veneration=3. Remaining 2500 requires
    // two buffed Groundworks (2 * 1474 = 2948), so MastersMend must go first in 3 steps.
    let recipe_36165 = RaphaelCatalog::load_embedded()
        .unwrap()
        .to_recipe_spec(36165, 100)
        .unwrap();
    let ctx_b = SimContext::create(recipe_36165, user_stats(), 0, Some(5760), 80);
    let state_b = SimState {
        step: 10,
        progress: ctx_b.recipe.progress - 2500,
        quality: 5760,
        durability: 10,
        cp: 300,
        waste_not: 1,
        veneration: 3,
        trained_perfection_used: true,
        ..SimState::initial(&ctx_b)
    };
    let oracle_b = ScenarioOracle::new(ctx_b.clone(), 0.001, 1).unwrap();
    assert_eq!(
        oracle_b.find_finish_sequence(&state_b),
        Some(vec![
            Action::MastersMend,
            Action::Groundwork,
            Action::Groundwork,
        ])
    );
    assert_eq!(
        fixed_advice(&state_b, &ctx_b, &oracle_b),
        Some((Action::MastersMend, "finish"))
    );

    // Subcase C: 35-durability recipe 35584 at dur=5 (5 + 30 >= 35 prunes ImmaculateMend)
    // with veneration=3.
    let recipe_35584 = RaphaelCatalog::load_embedded()
        .unwrap()
        .to_recipe_spec(35584, 100)
        .unwrap();
    let ctx_c = SimContext::create(recipe_35584, user_stats(), 0, Some(9090), 80);
    let gw_gain = apply_action_outcome(
        &SimState {
            step: 1,
            durability: 35,
            cp: 300,
            veneration: 3,
            ..SimState::initial(&ctx_c)
        },
        &ctx_c,
        Action::Groundwork,
        true,
    )
    .progress;
    let state_c = SimState {
        step: 10,
        progress: ctx_c.recipe.progress - (gw_gain - 100),
        quality: 9090,
        durability: 5,
        cp: 300,
        veneration: 3,
        trained_perfection_used: true,
        ..SimState::initial(&ctx_c)
    };
    let oracle_c = ScenarioOracle::new(ctx_c.clone(), 0.001, 1).unwrap();
    assert_eq!(
        oracle_c.find_finish_sequence(&state_c),
        Some(vec![Action::MastersMend, Action::Groundwork])
    );
    assert_eq!(
        fixed_advice(&state_c, &ctx_c, &oracle_c),
        Some((Action::MastersMend, "finish"))
    );
}

#[test]
fn find_finish_sequence_picks_one_step_completion_over_repair() {
    let recipe = RaphaelCatalog::load_embedded()
        .unwrap()
        .to_recipe_spec(37355, 100)
        .unwrap();
    let ctx = SimContext::create(recipe, user_stats(), 0, Some(480), 80);
    let state = SimState {
        step: 10,
        progress: 7500,
        quality: 480,
        durability: 40,
        cp: 250,
        veneration: 3,
        trained_perfection_used: true,
        ..SimState::initial(&ctx)
    };
    let oracle = ScenarioOracle::new(ctx.clone(), 0.001, 1).unwrap();
    assert_eq!(
        oracle.find_finish_sequence(&state),
        Some(vec![Action::Groundwork])
    );
}

#[test]
fn finish_sequence_avoids_spending_delineation_when_unnecessary() {
    let recipe = RaphaelCatalog::load_embedded()
        .unwrap()
        .to_recipe_spec(37355, 100)
        .unwrap();
    let stats = CrafterStats {
        specialist: true,
        delineations: 3,
        ..user_stats()
    };
    let ctx = SimContext::create(recipe, stats, 0, Some(480), 80);
    // Remaining progress is 1550: HeartAndSoul + IntensiveSynthesis (1638) could finish in
    // 1 step, while Groundwork (1474) + BasicSynthesis (491) finishes in 2 steps without a
    // delineation.
    let state = SimState {
        step: 10,
        progress: ctx.recipe.progress - 1550,
        quality: 480,
        durability: 40,
        cp: 250,
        veneration: 3,
        trained_perfection_used: true,
        ..SimState::initial(&ctx)
    };
    let oracle = ScenarioOracle::new(ctx.clone(), 0.001, 1).unwrap();
    let seq = oracle.find_finish_sequence(&state).unwrap();
    assert!(!seq.contains(&Action::HeartAndSoul));
    assert_eq!(seq.len(), 2);
    let mut cur = state;
    for act in seq {
        assert!(is_action_legal(&cur, &ctx, act, true));
        cur = apply_action_outcome(&cur, &ctx, act, true);
    }
    assert!(cur.is_completed(&ctx));
}

#[test]
fn finish_keeps_stellar_steady_hand_for_later_crafts() {
    let recipe = RaphaelCatalog::load_embedded()
        .unwrap()
        .to_recipe_spec(37968, 100)
        .unwrap();
    let stats = CrafterStats {
        craftsmanship: 5807,
        control: 5416,
        cp: 649,
        ..Default::default()
    };
    let ctx = SimContext::create(recipe, stats, 0, None, 128);
    assert!(ctx.recipe.stellar_steady_hand_charges > 0);
    // Steady Hand, Rapid and Rapid finish here, but so do three steps that spend
    // only CP, which every craft refills.
    let state = SimState {
        step: 14,
        progress: 3906,
        quality: ctx.recipe.quality,
        durability: 30,
        cp: 86,
        ..SimState::initial(&ctx)
    };
    let oracle = ScenarioOracle::new(ctx.clone(), 0.001, 1).unwrap();
    let seq = oracle.find_finish_sequence(&state).unwrap();
    assert!(!seq.contains(&Action::StellarSteadyHand));
    let mut cur = state;
    for &act in &seq {
        assert!(is_action_legal(&cur, &ctx, act, true));
        cur = apply_action_outcome(&cur, &ctx, act, true);
    }
    assert!(cur.is_completed(&ctx));
    assert_ne!(
        fixed_advice(&state, &ctx, &oracle).map(|a| a.0),
        Some(Action::StellarSteadyHand)
    );

    // With too little CP for that line, a charge is still worth spending.
    let poor = SimState { cp: 0, ..state };
    assert_eq!(
        fixed_advice(&poor, &ctx, &oracle),
        Some((Action::StellarSteadyHand, "finish"))
    );
}
