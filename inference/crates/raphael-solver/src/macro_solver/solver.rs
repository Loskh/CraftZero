use std::sync::atomic::{AtomicU64, Ordering};
use std::vec::Vec;

use bump_scope::BumpPool;
use raphael_sim::*;
use rayon::prelude::*;
use web_time::{Duration, Instant};

use super::search_queue::{SearchQueueStats, SearchScore};
use crate::actions::{ActionCombo, FULL_SEARCH_ACTIONS, extra_midstate_actions, use_action_combo};
use crate::finish_solver::{FinishSolverShard, FinishSolverStats, LazyFinishCache};
use crate::macro_solver::search_queue::{Batch, Candidate, SearchQueue};
use crate::quality_upper_bound_solver::{
    QualityUbSolverShard, QualityUbSolverStats, QualityUbStates,
};
use crate::step_lower_bound_solver::{StepLbSolverShard, StepLbSolverStats};
use crate::utils::AtomicFlag;
use crate::utils::ScopedTimer;
use crate::{FinishSolver, QualityUbSolver, SolverException, SolverSettings, StepLbSolver};

#[derive(Clone)]
struct Solution {
    score: (SearchScore, u16),
    solver_actions: Vec<ActionCombo>,
}

impl Solution {
    fn actions(&self) -> Vec<Action> {
        let mut actions = Vec::new();
        for solver_action in &self.solver_actions {
            actions.extend_from_slice(solver_action.actions());
        }
        actions
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SolveOptions {
    pub min_accepted_score: SearchScore,
    pub allow_non_max_quality_override: Option<bool>,
    pub max_nodes: u64,
    pub timeout_ms: u64,
}

impl Default for SolveOptions {
    fn default() -> Self {
        Self {
            min_accepted_score: SearchScore::MIN,
            allow_non_max_quality_override: None,
            max_nodes: 0,
            timeout_ms: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SolveOutcome {
    pub actions: Vec<Action>,
    pub final_quality: u16,
    pub capped_quality: u16,
    pub steps: u16,
    pub duration: u16,
    pub optimal: bool,
    pub stats: SearchQueueStats,
}

/// Chunks per thread for the main search loop node expansion and filtering.
/// A lower number reduces the number of worker shards but deteriorates load balancing.
const CHUNKS_PER_THREAD: usize = 16;

type SolutionCallback<'a> = dyn Fn(&[Action]) + 'a;
type ProgressCallback<'a> = dyn Fn(usize) + 'a;

#[derive(Debug, Default, Clone, Copy)]
pub struct MacroSolverStats {
    pub search_queue_stats: SearchQueueStats,
    pub finish_solver_stats: FinishSolverStats,
    pub quality_ub_stats: QualityUbSolverStats,
    pub step_lb_stats: StepLbSolverStats,
}

pub struct MacroSolver<'a> {
    settings: SolverSettings,
    solution_callback: Box<SolutionCallback<'a>>,
    progress_callback: Box<ProgressCallback<'a>>,
    finish_solver: FinishSolver,
    interrupt_signal: AtomicFlag,
    last_solve_runtime_stats: MacroSolverStats,
}

impl<'a> MacroSolver<'a> {
    pub fn new(
        settings: SolverSettings,
        solution_callback: Box<SolutionCallback<'a>>,
        progress_callback: Box<ProgressCallback<'a>>,
        interrupt_signal: AtomicFlag,
    ) -> Self {
        Self {
            settings,
            solution_callback,
            progress_callback,
            finish_solver: FinishSolver::new(settings),
            interrupt_signal,
            last_solve_runtime_stats: MacroSolverStats::default(),
        }
    }

    pub fn solve(&mut self) -> Result<Vec<Action>, SolverException> {
        log::debug!(
            "rayon::current_num_threads() = {}",
            rayon::current_num_threads()
        );

        self.last_solve_runtime_stats = MacroSolverStats::default();
        let allocator = BumpPool::default();
        let mut quality_ub_solver =
            QualityUbSolver::new(self.settings, self.interrupt_signal.clone(), &allocator);
        let mut step_lb_solver =
            StepLbSolver::new(self.settings, self.interrupt_signal.clone(), &allocator);

        let _total_time = ScopedTimer::new("Total Time");

        let initial_state = SimulationState::new(&self.settings.simulator_settings);

        let timer = ScopedTimer::new("Finish Solver");
        self.finish_solver.precompute()?;
        if !self.finish_solver.can_finish_mut(&initial_state)? {
            self.last_solve_runtime_stats.finish_solver_stats = self.finish_solver.runtime_stats();
            return Err(SolverException::NoSolution);
        }
        drop(timer);

        let timer = ScopedTimer::new("Quality UB Solver");
        quality_ub_solver.precompute()?;
        drop(timer);

        // The StepLbSolver is only queried when a state has the potential to reach max_quality.
        // If the quality upper-bound of the initial state is less than max_quality, then no
        // subsequent state can reach max_quality, which in turn means the StepLbSolver is not needed.
        let mut quality_ub_solver_shard = quality_ub_solver.create_shard();
        let initial_state_quality_ub =
            quality_ub_solver_shard.quality_upper_bound(initial_state)?;
        quality_ub_solver.extend_solved_states(quality_ub_solver_shard.solved_states());
        if initial_state_quality_ub >= self.settings.max_quality() {
            let _timer = ScopedTimer::new("Step LB Solver");
            step_lb_solver.precompute()?;
        }

        let timer = ScopedTimer::new("Search");
        let outcome = do_solve_internal(
            self.settings,
            &mut self.finish_solver,
            &mut quality_ub_solver,
            &mut step_lb_solver,
            &self.interrupt_signal,
            initial_state,
            SolveOptions::default(),
            None,
            &*self.solution_callback,
            &*self.progress_callback,
            &mut self.last_solve_runtime_stats,
        )?;
        drop(timer);

        log::debug!("{:?}", self.runtime_stats());

        Ok(outcome.actions)
    }

    pub fn runtime_stats(&self) -> MacroSolverStats {
        self.last_solve_runtime_stats
    }
}

struct InterruptClearGuard<'a>(&'a AtomicFlag);
impl Drop for InterruptClearGuard<'_> {
    fn drop(&mut self) {
        self.0.clear();
    }
}

#[allow(clippy::too_many_arguments)]
pub fn solve_from_with_solvers<'alloc>(
    base_settings: SolverSettings,
    finish_solver: &mut FinishSolver,
    quality_ub_solver: &mut QualityUbSolver<'alloc>,
    step_lb_solver: &mut StepLbSolver<'alloc>,
    interrupt_signal: &AtomicFlag,
    root_state: SimulationState,
    options: SolveOptions,
    last_stats: &mut MacroSolverStats,
) -> Result<SolveOutcome, SolverException> {
    interrupt_signal.clear();
    let _clear_guard = InterruptClearGuard(interrupt_signal);

    let effective_settings = SolverSettings {
        allow_non_max_quality_solutions: options
            .allow_non_max_quality_override
            .unwrap_or(base_settings.allow_non_max_quality_solutions),
        ..base_settings
    };

    if root_state.progress >= effective_settings.max_progress() {
        let capped = std::cmp::min(effective_settings.max_quality(), root_state.quality);
        if (!effective_settings.allow_non_max_quality_solutions
            && capped < effective_settings.max_quality())
            || capped < options.min_accepted_score.quality_upper_bound
        {
            return Err(SolverException::NoSolution);
        }
        return Ok(SolveOutcome {
            actions: Vec::new(),
            final_quality: root_state.quality,
            capped_quality: capped,
            steps: 0,
            duration: 0,
            optimal: true,
            stats: SearchQueueStats::default(),
        });
    }
    if root_state.durability == 0 {
        return Err(SolverException::NoSolution);
    }

    if !finish_solver.can_finish_mut(&root_state)? {
        return Err(SolverException::NoSolution);
    }

    let mut q_shard = quality_ub_solver.create_shard();
    let root_quality_ub = q_shard.quality_upper_bound(root_state)?;
    let q_solved = q_shard.solved_states();
    quality_ub_solver.extend_solved_states(q_solved);

    if !effective_settings.allow_non_max_quality_solutions
        && root_quality_ub < effective_settings.max_quality()
    {
        return Err(SolverException::NoSolution);
    }
    if root_quality_ub < options.min_accepted_score.quality_upper_bound {
        return Err(SolverException::NoSolution);
    }

    let deadline = (options.timeout_ms > 0)
        .then(|| Instant::now() + Duration::from_millis(options.timeout_ms));

    if root_quality_ub >= effective_settings.max_quality() {
        step_lb_solver.precompute_from_with_deadline(root_state, deadline)?;
    }

    do_solve_internal(
        effective_settings,
        finish_solver,
        quality_ub_solver,
        step_lb_solver,
        interrupt_signal,
        root_state,
        options,
        deadline,
        &|_| {},
        &|_| {},
        last_stats,
    )
}

#[allow(clippy::too_many_arguments)]
fn do_solve_internal<'alloc>(
    settings: SolverSettings,
    finish_solver: &mut FinishSolver,
    quality_ub_solver: &mut QualityUbSolver<'alloc>,
    step_lb_solver: &mut StepLbSolver<'alloc>,
    interrupt_signal: &AtomicFlag,
    root_state: SimulationState,
    options: SolveOptions,
    deadline: Option<Instant>,
    solution_callback: &SolutionCallback<'_>,
    progress_callback: &ProgressCallback<'_>,
    last_stats: &mut MacroSolverStats,
) -> Result<SolveOutcome, SolverException> {
    let mut search_queue = SearchQueue::new(settings, root_state);
    let mut solution: Option<Solution> = None;
    let mut min_accepted_score = options.min_accepted_score;
    let max_nodes = options.max_nodes;
    let node_counter = AtomicU64::new(0);
    let mut was_interrupted = false;

    while let Some(Batch {
        score,
        nodes: batch,
    }) = search_queue.pop_batch()?
        && score >= min_accepted_score
    {
        if interrupt_signal.is_set()
            || deadline.is_some_and(|d| Instant::now() >= d)
            || (max_nodes > 0 && node_counter.load(Ordering::Relaxed) >= max_nodes)
        {
            interrupt_signal.set();
            was_interrupted = true;
            break;
        }

        if score.quality_upper_bound >= settings.max_quality()
            && score.steps_lower_bound != u8::MAX
        {
            let budget = score.steps_lower_bound.saturating_add(1);
            match step_lb_solver.extend_precompute_with_deadline(budget, deadline) {
                Ok(()) => {}
                Err(SolverException::Interrupted) => {
                    was_interrupted = true;
                    break;
                }
                Err(e) => return Err(e),
            }
        }

        let create_worker_data = || WorkerData {
            settings: &settings,
            finish_solver_shard: finish_solver.create_shard(),
            quality_ub_solver_shard: quality_ub_solver.create_shard(),
            step_lb_solver_shard: step_lb_solver.create_shard(),
            search_queue: &search_queue,
            interrupt_signal,
            deadline,
            max_nodes,
            node_counter: &node_counter,
            min_accepted_score,
            candidate_states: Vec::new(),
            best_intermediate_solution: None,
        };

        let num_chunks = CHUNKS_PER_THREAD * rayon::current_num_threads().max(1);
        let chunk_len = std::cmp::max(1, batch.len().div_ceil(num_chunks));
        let worker_results = batch
            .par_chunks(chunk_len)
            .map(|chunk| {
                let mut worker_data = create_worker_data();
                for (i, &(state, backtrack_id)) in chunk.iter().enumerate() {
                    if (i & 255) == 0 {
                        let count = worker_data
                            .node_counter
                            .fetch_add(256.min((chunk.len() - i) as u64), Ordering::Relaxed);
                        if worker_data.interrupt_signal.is_set()
                            || (worker_data.max_nodes > 0 && count >= worker_data.max_nodes)
                            || worker_data.deadline.is_some_and(|d| Instant::now() >= d)
                        {
                            worker_data.interrupt_signal.set();
                            return Err(SolverException::Interrupted);
                        }
                    }
                    worker_data.process_state(state, score, backtrack_id)?;
                }
                Ok(worker_data)
            })
            .collect::<Result<Vec<_>, SolverException>>();

        let worker_results = match worker_results {
            Ok(res) => res,
            Err(SolverException::Interrupted) => {
                was_interrupted = true;
                break;
            }
            Err(e) => return Err(e),
        };

        // Finalize the workers to drop all shared references to `search_queue` to satisfy the borrow checker.
        let worker_results = worker_results
            .into_par_iter()
            .map(WorkerData::finalize)
            .collect::<Vec<_>>();

        // Update the current best intermediate solution.
        for worker_data in &worker_results {
            if let Some(worker_solution) = worker_data.best_intermediate_solution.as_ref()
                && worker_solution.score.0 >= min_accepted_score
                && Some(worker_solution.score) > solution.as_ref().map(|s| s.score)
            {
                solution = Some(worker_solution.clone());
                solution_callback(&solution.as_ref().unwrap().actions());
            }
        }

        min_accepted_score = worker_results
            .iter()
            .map(|result| result.min_accepted_score)
            .max()
            .unwrap_or(min_accepted_score);
        search_queue.drop_nodes_below_score(min_accepted_score);

        // Add all eligible candidate states to the search queue.
        let candidate_lists: Vec<&[Candidate]> = worker_results
            .iter()
            .map(|worker_data| {
                let candidates = &worker_data.candidate_states;
                let first_eligible =
                    candidates.partition_point(|candidate| candidate.score < min_accepted_score);
                &candidates[first_eligible..]
            })
            .collect();
        search_queue.push_sorted(&candidate_lists);

        // Extend inner solvers with local states from all workers.
        for worker_result in worker_results {
            quality_ub_solver.extend_solved_states(worker_result.quality_ub_states);
            finish_solver.extend_lazy_cache(worker_result.lazy_finish_cache);
        }

        progress_callback(search_queue.runtime_stats().processed_nodes);
    }

    let queue_stats = search_queue.runtime_stats();
    *last_stats = MacroSolverStats {
        search_queue_stats: queue_stats,
        finish_solver_stats: finish_solver.runtime_stats(),
        quality_ub_stats: quality_ub_solver.runtime_stats(),
        step_lb_stats: step_lb_solver.runtime_stats(),
    };

    if let Some(sol) = &solution {
        if sol.score.0.quality_upper_bound < settings.max_quality()
            && !settings.allow_non_max_quality_solutions
        {
            if was_interrupted {
                return Err(SolverException::Interrupted);
            }
            return Err(SolverException::NoSolution);
        }
        let actions = sol.actions();
        let steps = u16::try_from(actions.len()).unwrap_or(u16::MAX);
        let duration: u16 = actions.iter().map(|a| u16::from(a.time_cost())).sum();
        return Ok(SolveOutcome {
            actions,
            final_quality: sol.score.1,
            capped_quality: sol.score.0.quality_upper_bound,
            steps,
            duration,
            optimal: !was_interrupted,
            stats: queue_stats,
        });
    }

    if was_interrupted {
        Err(SolverException::Interrupted)
    } else {
        Err(SolverException::NoSolution)
    }
}

struct WorkerResult<'alloc> {
    quality_ub_states: QualityUbStates<'alloc>,
    lazy_finish_cache: LazyFinishCache,
    min_accepted_score: SearchScore,
    candidate_states: Vec<Candidate>,
    best_intermediate_solution: Option<Solution>,
}

struct WorkerData<'main, 'alloc> {
    settings: &'main SolverSettings,
    finish_solver_shard: FinishSolverShard<'main>,
    quality_ub_solver_shard: QualityUbSolverShard<'main, 'alloc>,
    step_lb_solver_shard: StepLbSolverShard<'main, 'alloc>,
    search_queue: &'main SearchQueue,
    interrupt_signal: &'main AtomicFlag,
    deadline: Option<Instant>,
    max_nodes: u64,
    node_counter: &'main AtomicU64,
    min_accepted_score: SearchScore,
    candidate_states: Vec<Candidate>,
    best_intermediate_solution: Option<Solution>,
}

impl<'main, 'alloc> WorkerData<'main, 'alloc> {
    fn finalize(mut self) -> WorkerResult<'alloc> {
        self.candidate_states
            .sort_by_key(|candidate| candidate.score);
        WorkerResult {
            quality_ub_states: self.quality_ub_solver_shard.solved_states(),
            lazy_finish_cache: self.finish_solver_shard.into_lazy_cache(),
            min_accepted_score: self.min_accepted_score,
            candidate_states: self.candidate_states,
            best_intermediate_solution: self.best_intermediate_solution,
        }
    }

    fn update_min_score(&mut self, score: SearchScore) {
        self.min_accepted_score = std::cmp::max(self.min_accepted_score, score);
    }

    fn add_candidate_state(
        &mut self,
        state: SimulationState,
        score: SearchScore,
        action: ActionCombo,
        parent_id: usize,
    ) -> Result<(), SolverException> {
        if state.progress >= self.settings.max_progress() {
            if score >= self.min_accepted_score
                && self
                    .best_intermediate_solution
                    .as_ref()
                    .is_none_or(|solution| solution.score < (score, state.quality))
            {
                let mut actions = self.search_queue.get_actions_from_node_idx(parent_id);
                actions.push(action);
                self.best_intermediate_solution = Some(Solution {
                    score: (score, state.quality),
                    solver_actions: actions.into_vec(),
                });
            }
        } else if score >= self.min_accepted_score {
            self.candidate_states
                .push(Candidate::try_new(score, action, parent_id)?);
        }
        Ok(())
    }

    fn process_state(
        &mut self,
        state: SimulationState,
        score: SearchScore,
        backtrack_id: usize,
    ) -> Result<(), SolverException> {
        for action in FULL_SEARCH_ACTIONS
            .into_iter()
            .chain(extra_midstate_actions(state.effects))
        {
            if let Ok(state) = use_action_combo(self.settings, state, action) {
                if !state.is_final(&self.settings.simulator_settings) {
                    if !self.finish_solver_shard.can_finish(&state)? {
                        continue;
                    }

                    self.update_min_score(SearchScore {
                        quality_upper_bound: std::cmp::min(
                            state.quality,
                            self.settings.max_quality(),
                        ),
                        ..SearchScore::MIN
                    });

                    let quality_upper_bound = if state.quality >= self.settings.max_quality() {
                        self.settings.max_quality()
                    } else {
                        std::cmp::min(
                            score.quality_upper_bound,
                            self.quality_ub_solver_shard.quality_upper_bound(state)?,
                        )
                    };

                    if !self.settings.allow_non_max_quality_solutions
                        && quality_upper_bound < self.settings.max_quality()
                    {
                        continue;
                    }
                    if quality_upper_bound < self.min_accepted_score.quality_upper_bound {
                        continue;
                    }

                    let next_steps = score.current_steps.saturating_add(action.steps());
                    let next_duration = score.current_duration.saturating_add(action.duration());
                    let step_lb_hint = score.steps_lower_bound.saturating_sub(next_steps);
                    let steps_lower_bound = match quality_upper_bound >= self.settings.max_quality()
                    {
                        true => self
                            .step_lb_solver_shard
                            .step_lower_bound(state, step_lb_hint)?
                            .saturating_add(next_steps),
                        false => next_steps,
                    };

                    let child_score = SearchScore {
                        quality_upper_bound,
                        steps_lower_bound,
                        duration_lower_bound: next_duration.saturating_add(3),
                        current_steps: next_steps,
                        current_duration: next_duration,
                    };
                    self.add_candidate_state(state, child_score, action, backtrack_id)?;
                } else if state.progress >= self.settings.max_progress() {
                    let next_steps = score.current_steps.saturating_add(action.steps());
                    let next_duration = score.current_duration.saturating_add(action.duration());
                    let solution_score = SearchScore {
                        quality_upper_bound: std::cmp::min(
                            state.quality,
                            self.settings.max_quality(),
                        ),
                        steps_lower_bound: next_steps,
                        duration_lower_bound: next_duration,
                        current_steps: next_steps,
                        current_duration: next_duration,
                    };
                    if solution_score >= self.min_accepted_score {
                        self.update_min_score(solution_score);
                        self.add_candidate_state(state, solution_score, action, backtrack_id)?;
                    }
                }
            }
        }
        Ok(())
    }
}
