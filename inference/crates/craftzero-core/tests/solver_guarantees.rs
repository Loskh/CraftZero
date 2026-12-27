use craftzero_data::RaphaelCatalog;
use craftzero_core::{
    Action, Condition, CoreFinishSolver, CrafterStats, FinishSolver, MidstateSolver,
    SimContext, SimState, SolveOptions, SolveStatus, apply_action_outcome,
    chance_outcomes, is_action_legal, is_one_step_endgame_hopeless,
};
use raphael_sim::Effects;

fn context(specialist: bool, manipulation: bool) -> SimContext {
    let recipe = RaphaelCatalog::load_embedded()
        .unwrap()
        .to_recipe_spec(36208, 100)
        .unwrap();
    let stats = CrafterStats {
        cp: 640,
        specialist,
        manipulation,
        ..Default::default()
    };
    SimContext::create(recipe, stats, 0, None, 80)
}

#[test]
fn sturdy_preserves_a_winning_second_action() {
    let ctx = context(false, true);
    let state = SimState {
        step: 30,
        progress: 9200,
        quality: 22400,
        durability: 5,
        cp: 25,
        condition: Condition::Sturdy as u8,
        trained_perfection_used: true,
        ..Default::default()
    };
    assert!(!is_one_step_endgame_hopeless(&state, &ctx));
    assert!(is_one_step_endgame_hopeless(
        &SimState { step: 79, ..state },
        &ctx
    ));
    let outcomes = chance_outcomes(&state, &ctx, Action::PrudentTouch);
    assert_eq!(outcomes.len(), 7);
    for (_, next) in outcomes {
        assert_eq!(next.durability, 2);
        let end = apply_action_outcome(&next, &ctx, Action::BasicSynthesis, true);
        assert!(end.is_completed(&ctx) && end.quality >= ctx.target_quality);
    }
}

#[test]
fn finish_requires_unlocked_manipulation() {
    let state = SimState {
        step: 10,
        progress: 6294,
        quality: 22500,
        durability: 15,
        cp: 96,
        waste_not: 8,
        trained_perfection_used: true,
        ..Default::default()
    };
    for unlocked in [false, true] {
        let mut solver = FinishSolver::new(context(false, unlocked));
        assert_eq!(solver.can_finish(&state), unlocked);
        assert_eq!(solver.find_finish_sequence(&state).is_some(), unlocked);
        for fast in [false, true] {
            assert_eq!(
                solver.safe_action_mask(&state, true, None, fast).1,
                unlocked
            );
        }
    }
}

#[test]
fn bounded_finish_keeps_exact_step_limits_after_a_cache_hit() {
    let mut solver = CoreFinishSolver::new(352, 80, 180, 10, 7, 0);
    // Eighteen Basic Synthesis actions require four Master's Mends.
    assert!(solver.can_reach(80, 352, Effects::new(), 180));
    for left in [22, 20, 19, 21, 23, 20, 22] {
        assert_eq!(
            solver.can_reach_bounded(80, 352, Effects::new(), 180, left),
            left >= 22
        );
    }
}

#[test]
fn specialist_finish_uses_only_available_delineations() {
    let ctx = context(true, true);
    let mut solver = FinishSolver::new(ctx.clone());
    let state = SimState {
        step: 30,
        progress: 8400,
        quality: 22400,
        durability: 15,
        cp: 24,
        trained_perfection_used: true,
        ..Default::default()
    };
    for fast in [false, true] {
        for used in [0, 3, 0] {
            let s = SimState {
                careful_obs_used: used,
                ..state
            };
            let (mask, safe) = solver.safe_action_mask(&s, true, None, fast);
            assert!(safe);
            assert_eq!(mask[Action::BasicTouch as usize], used == 0);
        }
    }
    let last = SimState {
        step: 79,
        durability: 5,
        cp: 6,
        ..state
    };
    assert_eq!(
        solver.find_finish_sequence(&last).unwrap(),
        [Action::HeartAndSoul, Action::IntensiveSynthesis]
    );
    let spent = SimState {
        heart_and_soul_used: true,
        ..last
    };
    assert!(!solver.can_finish(&spent));
    assert!(solver.can_finish(&SimState {
        heart_and_soul_active: true,
        ..spent
    }));
}

fn midstate_solver(specialist: bool) -> (MidstateSolver, SimContext) {
    let mut ctx = context(specialist, true);
    ctx.recipe.progress = 3000;
    ctx.recipe.quality = 20000;
    ctx.target_quality = 20000;
    ctx.stats.cp = 120;
    ctx.base_progress = 100;
    ctx.base_quality = 133;
    let solver = MidstateSolver::create(ctx.clone(), false, false, true, Some(0), 1).unwrap();
    (solver, ctx)
}

#[test]
fn interrupted_delineation_branch_does_not_prove_optimality() {
    let (solver, _) = midstate_solver(true);
    let state = SimState {
        step: 29,
        progress: 2840,
        quality: 19750,
        cp: 67,
        durability: 5,
        trained_perfection_used: true,
        careful_obs_used: 2,
        ..Default::default()
    };
    let limited = solver.solve_from(
        &state,
        &SolveOptions {
            max_nodes: 9,
            ..Default::default()
        },
        None,
        0,
    );
    assert!(limited.solved && !limited.optimal);
    assert_eq!(limited.final_quality, 19949);
    let retry = solver.solve_from(
        &state,
        &SolveOptions {
            min_quality: 20000,
            ..Default::default()
        },
        None,
        0,
    );
    assert!(retry.solved && retry.optimal);
    assert_eq!(retry.final_quality, 20016);
}

#[test]
fn final_appraisal_preserves_uncertainty_and_compares_the_entire_sequence() {
    let (solver, ctx) = midstate_solver(false);
    let state = SimState {
        step: 29,
        progress: 2950,
        quality: 20000,
        cp: 35,
        durability: 5,
        trained_perfection_used: true,
        final_appraisal: 5,
        ..Default::default()
    };
    let result = solver.solve_from(&state, &SolveOptions::default(), None, 0);
    assert!(result.solved && !result.optimal);
    let mut cur = state;
    for action in result.actions {
        assert!(is_action_legal(&cur, &ctx, action, true));
        cur = apply_action_outcome(&cur, &ctx, action, true);
    }
    assert!(cur.is_completed(&ctx));
    let incomplete = solver.solve_from(
        &SimState { cp: 28, ..state },
        &SolveOptions::default(),
        None,
        0,
    );
    assert!(!incomplete.optimal && incomplete.status == SolveStatus::Interrupted);
    let buff = SimState {
        cp: 18,
        final_appraisal: 1,
        ..state
    };
    let bound = SolveOptions {
        min_quality: 20000,
        max_steps: 2,
        max_duration: 5,
        ..Default::default()
    };
    let fast = solver.solve_from(&buff, &bound, None, 0);
    assert_eq!(fast.actions, [Action::Veneration, Action::BasicSynthesis]);
    assert_eq!((fast.steps, fast.duration), (2, 5));
    let short = SimState {
        final_appraisal: 1,
        cp: 0,
        durability: 15,
        ..state
    };
    for (steps, duration, strict, accept) in [
        (2, 5, true, false),
        (2, 6, true, false),
        (2, 6, false, true),
        (2, 7, true, true),
        (3, 1, true, true),
        (1, 10, false, false),
    ] {
        let opts = SolveOptions {
            min_quality: 20000,
            max_steps: steps,
            max_duration: duration,
            strict_better: strict,
            ..Default::default()
        };
        let sol = solver.solve_from(&short, &opts, None, 0);
        assert_eq!(sol.solved, accept);
        if accept {
            assert_eq!((sol.steps, sol.duration), (2, 6));
        }
    }
}
