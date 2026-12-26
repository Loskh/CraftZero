use craftzero_core::{Action, ScenarioOracle, SimContext, SimState, action_success_rate, apply_action_outcome, is_action_legal};

#[must_use]
pub fn fixed_advice(
    state: &SimState,
    ctx: &SimContext,
    oracle: &ScenarioOracle,
) -> Option<(Action, &'static str)> {
    if state.quality < ctx.target_quality
        && is_action_legal(state, ctx, Action::TrainedEye, true)
        && oracle.finish_can_finish(&apply_action_outcome(state, ctx, Action::TrainedEye, true))
    {
        return Some((Action::TrainedEye, "opener"));
    }
    if state.quality >= ctx.target_quality {
        for act in [
            Action::BasicSynthesis,
            Action::CarefulSynthesis,
            Action::IntensiveSynthesis,
            Action::Groundwork,
            Action::MuscleMemory,
            Action::RapidSynthesis,
        ] {
            if is_action_legal(state, ctx, act, true)
                && action_success_rate(state, act) == 100
                && apply_action_outcome(state, ctx, act, true).is_completed(ctx)
            {
                return Some((act, "finish"));
            }
        }
        if let Some(seq) = oracle.find_finish_sequence(state)
            && let Some(&first) = seq.first()
            && is_action_legal(state, ctx, first, true)
        {
            return Some((first, "finish"));
        }
    }
    None
}
