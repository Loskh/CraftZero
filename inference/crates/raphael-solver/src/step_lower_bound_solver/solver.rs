use std::num::{NonZero, NonZeroU8};

use crate::{
    SolverException, SolverSettings,
    actions::{FULL_SEARCH_ACTIONS, extra_midstate_actions, use_action_combo},
    macros::internal_error,
    utils::{self, ParetoFrontBuilder, ParetoValue, compute_iq_quality_lut},
};

use bump_scope::{BumpPool, BumpPoolGuard};
use raphael_sim::*;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use web_time::Instant;

use super::state::ReducedState;

pub type ParetoFront = nunny::Slice<ParetoValue>;
pub type SolvedStates<'alloc> = FxHashMap<ReducedState, &'alloc ParetoFront>;

#[derive(Default, Debug, Clone, Copy)]
pub struct StepLbSolverStats {
    pub states: usize,
    pub values: usize,
}

#[derive(Clone)]
struct StepLbSolverContext<'alloc> {
    allocator: &'alloc BumpPool,
    settings: SolverSettings,
    interrupt_signal: utils::AtomicFlag,
    iq_quality_lut: [u16; 11],
    largest_progress_increase: u16,
}

pub struct StepLbSolver<'alloc> {
    context: StepLbSolverContext<'alloc>,
    solved_states: SolvedStates<'alloc>,
    precomputed_budget: Option<u8>,
    precomputed_root: Option<SimulationState>,
}

pub struct StepLbSolverShard<'main, 'alloc> {
    context: &'main StepLbSolverContext<'alloc>,
    shared_states: &'main SolvedStates<'alloc>,
}

impl<'alloc> StepLbSolver<'alloc> {
    pub fn new(
        settings: SolverSettings,
        interrupt_signal: utils::AtomicFlag,
        allocator: &'alloc BumpPool,
    ) -> Self {
        Self::new_midstate(settings, interrupt_signal, allocator, false)
    }

    pub fn new_midstate(
        mut settings: SolverSettings,
        interrupt_signal: utils::AtomicFlag,
        allocator: &'alloc BumpPool,
        disable_iq_quality_lut: bool,
    ) -> Self {
        let iq_quality_lut = if disable_iq_quality_lut {
            [0; 11]
        } else {
            compute_iq_quality_lut(&settings)
        };
        settings.simulator_settings.adversarial = false;
        ReducedState::optimize_action_mask(&mut settings.simulator_settings);
        Self {
            context: StepLbSolverContext {
                allocator,
                settings,
                interrupt_signal,
                iq_quality_lut,
                largest_progress_increase: utils::maximum_muscle_memory_utilization(
                    &settings.simulator_settings,
                ),
            },
            solved_states: SolvedStates::default(),
            precomputed_budget: None,
            precomputed_root: None,
        }
    }

    pub fn save_cache<W: std::io::Write>(&self, w: &mut W) -> std::io::Result<()> {
        use crate::cache_io::*;
        write_opt_u8(w, self.precomputed_budget)?;
        write_opt_sim_state(w, self.precomputed_root)?;
        let mut total_pvs = 0u64;
        for pf in self.solved_states.values() {
            total_pvs += pf.len() as u64;
        }
        write_u64(w, total_pvs)?;
        let len = u32::try_from(self.solved_states.len()).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "slb states overflow")
        })?;
        write_u32(w, len)?;
        let mut scratch = Vec::new();
        for pf in self.solved_states.values() {
            write_pareto_bulk(w, pf, &mut scratch)?;
        }
        for (st, pf) in &self.solved_states {
            write_u8(w, st.steps_budget.get())?;
            write_u16(w, st.durability)?;
            write_u64(w, st.effects.into_bits())?;
            let plen = u32::try_from(pf.len()).map_err(|_| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "slb pf len overflow")
            })?;
            write_u32(w, plen)?;
        }
        Ok(())
    }

    pub fn load_cache<R: std::io::Read>(&mut self, r: &mut R) -> std::io::Result<()> {
        use crate::cache_io::*;
        self.precomputed_budget = read_opt_u8(r)?;
        self.precomputed_root = read_opt_sim_state(r)?;
        let total_pvs = read_u64(r)? as usize;
        if total_pvs > 500_000_000 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "implausible slb total_pvs",
            ));
        }
        let len = read_u32(r)? as usize;
        if len > 10_000_000 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "implausible slb states len",
            ));
        }
        let all_pvs: &'alloc [ParetoValue] = if total_pvs > 0 {
            let alloc = self.context.allocator.get();
            let slab = alloc
                .alloc_slice_fill(total_pvs, ParetoValue::default())
                .into_mut();
            read_pareto_bulk(r, slab)?;
            &*slab
        } else {
            &[]
        };
        let mut cursor = 0usize;
        self.solved_states.clear();
        self.solved_states.reserve(len);
        for _ in 0..len {
            let sb = NonZeroU8::new(read_u8(r)?).ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "zero steps_budget in slb cache")
            })?;
            let durability = read_u16(r)?;
            let effects = Effects::from_bits(read_u64(r)?);
            let plen = read_u32(r)? as usize;
            let end = cursor.checked_add(plen).ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "slb cursor overflow")
            })?;
            if end > all_pvs.len() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "slb slab underflow",
                ));
            }
            let slice: &'alloc ParetoFront = all_pvs[cursor..end]
                .try_into()
                .map_err(|_| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "empty pareto front in slb cache",
                    )
                })?;
            cursor = end;
            self.solved_states.insert(
                ReducedState {
                    steps_budget: sb,
                    durability,
                    effects,
                },
                slice,
            );
        }
        Ok(())
    }

    pub fn create_shard<'main>(&'main self) -> StepLbSolverShard<'main, 'alloc> {
        StepLbSolverShard {
            context: &self.context,
            shared_states: &self.solved_states,
        }
    }

    pub fn precompute(&mut self) -> Result<(), SolverException> {
        let initial_state = SimulationState::new(&self.context.settings.simulator_settings);
        self.precompute_from(initial_state)?;
        Ok(())
    }

    pub fn precompute_from(&mut self, root_state: SimulationState) -> Result<u8, SolverException> {
        self.precompute_from_with_deadline(root_state, None)
    }

    pub fn precompute_from_with_deadline(
        &mut self,
        root_state: SimulationState,
        deadline: Option<Instant>,
    ) -> Result<u8, SolverException> {
        self.precomputed_root = Some(root_state);
        self.precomputed_budget = None;
        let step_lb = self.step_lower_bound_with_deadline(root_state, 0, deadline)?;
        self.precomputed_budget = Some(step_lb);
        Ok(step_lb)
    }

    /// Extends the precomputed state space so that all states reachable within `total_budget`
    /// steps from the active root state are solved.
    #[allow(dead_code)]
    pub fn extend_precompute(&mut self, total_budget: u8) -> Result<(), SolverException> {
        self.extend_precompute_with_deadline(total_budget, None)
    }

    pub fn extend_precompute_with_deadline(
        &mut self,
        total_budget: u8,
        deadline: Option<Instant>,
    ) -> Result<(), SolverException> {
        let Some(precomputed_budget) = self.precomputed_budget else {
            return Ok(());
        };
        if precomputed_budget == u8::MAX || total_budget == u8::MAX {
            return Ok(());
        }
        let root_state = self
            .precomputed_root
            .unwrap_or_else(|| SimulationState::new(&self.context.settings.simulator_settings));
        for budget in precomputed_budget.saturating_add(1)..=total_budget {
            if self.context.interrupt_signal.is_set()
                || deadline.is_some_and(|d| Instant::now() >= d)
            {
                self.context.interrupt_signal.set();
                return Err(SolverException::Interrupted);
            }
            self.quality_upper_bound_with_deadline(
                root_state,
                NonZeroU8::new(budget).unwrap(),
                deadline,
            )?;
            self.precomputed_budget = Some(budget);
        }
        Ok(())
    }

    pub fn step_lower_bound(
        &mut self,
        state: SimulationState,
        hint: u8,
    ) -> Result<u8, SolverException> {
        self.step_lower_bound_with_deadline(state, hint, None)
    }

    pub fn step_lower_bound_with_deadline(
        &mut self,
        state: SimulationState,
        hint: u8,
        deadline: Option<Instant>,
    ) -> Result<u8, SolverException> {
        if self.context.interrupt_signal.is_set()
            || deadline.is_some_and(|d| Instant::now() >= d)
        {
            self.context.interrupt_signal.set();
            return Err(SolverException::Interrupted);
        }
        if state.progress >= self.context.settings.max_progress() {
            return Ok(if state.quality >= self.context.settings.max_quality() {
                0
            } else {
                u8::MAX
            });
        }
        if state.durability == 0 {
            return Ok(u8::MAX);
        }
        if !state.effects.quality_actions_allowed()
            && state.quality < self.context.settings.max_quality()
        {
            return Ok(u8::MAX);
        }
        let mut hint = NonZeroU8::try_from(std::cmp::max(hint, 1)).unwrap();
        while self
            .quality_upper_bound_with_deadline(state, hint, deadline)?
            .is_none_or(|quality_ub| quality_ub < self.context.settings.max_quality())
        {
            match hint.checked_add(1) {
                Some(new_hint) => hint = new_hint,
                None => return Ok(u8::MAX),
            }
        }
        Ok(hint.get())
    }

    fn quality_upper_bound_with_deadline(
        &mut self,
        mut state: SimulationState,
        step_budget: NonZeroU8,
        deadline: Option<Instant>,
    ) -> Result<Option<u16>, SolverException> {
        if state.progress >= self.context.settings.max_progress() {
            return Ok(Some(std::cmp::min(
                self.context.settings.max_quality(),
                state.quality,
            )));
        }
        if state.durability == 0 {
            return Ok(None);
        }
        let mut required_progress = self
            .context
            .settings
            .max_progress()
            .saturating_sub(state.progress);
        if state.effects.muscle_memory() != 0 {
            // Assume MuscleMemory can be used to its max potential and remove the effect
            // to reduce the number of states that need to be solved.
            required_progress =
                required_progress.saturating_sub(self.context.largest_progress_increase);
            state.effects.set_muscle_memory(0);
        }
        let reduced_state = ReducedState::from_state(state, step_budget);
        let pareto_front = if let Some(solution) = self.solved_states.get(&reduced_state).copied() {
            solution
        } else {
            solve_state_parallel(
                reduced_state,
                &self.context,
                &mut self.solved_states,
                deadline,
            )?
        };
        let idx = pareto_front.partition_point(|value| value.progress < required_progress);
        let quality_ub = pareto_front
            .get(idx)
            .map(|v| state.quality.saturating_add(v.quality));
        Ok(quality_ub)
    }

    pub fn runtime_stats(&self) -> StepLbSolverStats {
        StepLbSolverStats {
            states: self.solved_states.len(),
            values: self.solved_states.values().map(|value| value.len()).sum(),
        }
    }
}

impl<'main, 'alloc> StepLbSolverShard<'main, 'alloc> {
    /// Looks up already-solved states. In case a state is missing from the shared solved states,
    /// attempts sound durability/combo relaxation and falls back explicitly to an O(1) admissible step lower bound.
    pub fn step_lower_bound(
        &self,
        mut state: SimulationState,
        hint: u8,
    ) -> Result<u8, SolverException> {
        if self.context.interrupt_signal.is_set() {
            return Err(SolverException::Interrupted);
        }
        if state.progress >= self.context.settings.max_progress() {
            return Ok(if state.quality >= self.context.settings.max_quality() {
                0
            } else {
                u8::MAX
            });
        }
        if state.durability == 0 {
            return Ok(u8::MAX);
        }
        if !state.effects.quality_actions_allowed()
            && state.quality < self.context.settings.max_quality()
        {
            return Ok(u8::MAX);
        }
        let trivial_lb = trivial_step_lb(&self.context.settings, &state);
        let mut required_progress = self
            .context
            .settings
            .max_progress()
            .saturating_sub(state.progress);
        if state.effects.muscle_memory() != 0 {
            // Assume MuscleMemory can be used to its max potential and remove the effect
            // to reduce the number of states that need to be solved.
            required_progress =
                required_progress.saturating_sub(self.context.largest_progress_increase);
            state.effects.set_muscle_memory(0);
        }
        let mut step_budget = NonZeroU8::try_from(std::cmp::max(hint, trivial_lb.max(1))).unwrap();
        loop {
            let reduced_state = ReducedState::from_state(state, step_budget);
            let pareto_front = if let Some(pf) = self.shared_states.get(&reduced_state) {
                pf
            } else if let Some(relaxed) =
                relax_for_lookup(state, &self.context.settings, step_budget)
                && let Some(pf) = self.shared_states.get(&relaxed)
            {
                pf
            } else {
                return Ok(std::cmp::max(step_budget.get(), trivial_lb));
            };
            let idx = pareto_front.partition_point(|value| value.progress < required_progress);
            let quality_ub = pareto_front
                .get(idx)
                .map(|value| state.quality.saturating_add(value.quality));
            if quality_ub
                .is_some_and(|quality_ub| quality_ub >= self.context.settings.max_quality())
            {
                return Ok(std::cmp::max(step_budget.get(), trivial_lb));
            }
            match step_budget.checked_add(1) {
                Some(new_step_budget) => step_budget = new_step_budget,
                None => return Ok(u8::MAX),
            }
        }
    }
}

#[inline]
fn relax_for_lookup(
    mut state: SimulationState,
    settings: &SolverSettings,
    step_budget: NonZeroU8,
) -> Option<ReducedState> {
    if state.effects.heart_and_soul_active() {
        return None;
    }
    let mut changed = false;
    if state.durability % 5 != 0 {
        let rounded = state.durability.next_multiple_of(5).max(5);
        state.durability = std::cmp::min(settings.max_durability(), rounded);
        changed = true;
    }
    if state.effects.combo() == Combo::StandardTouch {
        state.effects.set_combo(Combo::None);
        changed = true;
    }
    changed.then(|| ReducedState::from_state(state, step_budget))
}

#[inline]
fn trivial_step_lb(settings: &SolverSettings, state: &SimulationState) -> u8 {
    let rem_prog = settings.max_progress().saturating_sub(state.progress);
    if rem_prog == 0 {
        return 0;
    }
    let sim = &settings.simulator_settings;
    let mut max_action_mod: u32 = 120;
    if sim.is_action_allowed::<CarefulSynthesis>() {
        max_action_mod = max_action_mod.max(if sim.job_level >= 82 { 180 } else { 150 });
    }
    if sim.is_action_allowed::<Groundwork>() {
        max_action_mod = max_action_mod.max(if sim.job_level >= 86 { 360 } else { 300 });
    }
    if state.effects.combo() == Combo::SynthesisBegin && sim.is_action_allowed::<MuscleMemory>() {
        max_action_mod = max_action_mod.max(300);
    }
    if (state.effects.heart_and_soul_active()
        || (state.effects.heart_and_soul_available() && sim.is_action_allowed::<HeartAndSoul>()))
        && sim.is_action_allowed::<IntensiveSynthesis>()
    {
        max_action_mod = max_action_mod.max(400);
    }
    if (state.effects.stellar_steady_hand() > 0 || state.effects.stellar_steady_hand_charges() > 0)
        && sim.is_action_allowed::<RapidSynthesis>()
    {
        max_action_mod = max_action_mod.max(if sim.job_level >= 63 { 500 } else { 250 });
    }
    let mm_mod: u32 = if state.effects.muscle_memory() != 0
        || (state.effects.combo() == Combo::SynthesisBegin
            && sim.is_action_allowed::<MuscleMemory>())
    {
        10
    } else {
        0
    };
    let ven_mod: u32 = if state.effects.veneration() != 0 || sim.is_action_allowed::<Veneration>() {
        5
    } else {
        0
    };
    let max_single = (u32::from(sim.base_progress) * max_action_mod * (10 + mm_mod + ven_mod)
        / 1000)
        .max(1);
    let min_steps = u32::from(rem_prog).div_ceil(max_single).max(1);
    u8::try_from(min_steps).unwrap_or(u8::MAX - 1)
}

/// Sharded hash set for parallel deduplication of discovered states.
struct ShardedStateSet {
    shards: Vec<std::sync::Mutex<FxHashSet<ReducedState>>>,
}

impl ShardedStateSet {
    /// Must be a power of two.
    const NUM_SHARDS: usize = 256;

    fn new() -> Self {
        Self {
            shards: (0..Self::NUM_SHARDS)
                .map(|_| std::sync::Mutex::new(FxHashSet::default()))
                .collect(),
        }
    }

    /// Returns `true` if the state was not yet in the set.
    fn insert(&self, state: ReducedState) -> bool {
        use std::hash::{BuildHasher, Hasher};
        let mut hasher = rustc_hash::FxBuildHasher.build_hasher();
        std::hash::Hash::hash(&state, &mut hasher);
        // Need to remix the hash to avoid bucket collisions in the inner hash sets.
        let remixed = hasher.finish().wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let shard = (remixed >> (64 - Self::NUM_SHARDS.trailing_zeros())) as usize;
        self.shards[shard].lock().unwrap().insert(state)
    }
}

fn discover_unsolved_states_parallel(
    seed_state: ReducedState,
    settings: &SolverSettings,
    interrupt_signal: &utils::AtomicFlag,
    deadline: Option<Instant>,
    has_solution: impl Fn(ReducedState) -> bool + Sync,
) -> Result<Vec<ReducedState>, SolverException> {
    let max_budget = usize::from(seed_state.steps_budget.get());
    let mut pending: Vec<Vec<ReducedState>> = vec![Vec::new(); max_budget + 1];
    let mut layers: Vec<Vec<ReducedState>> = Vec::new();
    let discovered = ShardedStateSet::new();
    if has_solution(seed_state) {
        return Ok(Vec::new());
    }
    pending[max_budget].push(seed_state);
    for budget in (1..=max_budget).rev() {
        if interrupt_signal.is_set() || deadline.is_some_and(|d| Instant::now() >= d) {
            interrupt_signal.set();
            return Err(SolverException::Interrupted);
        }
        let mut layer = std::mem::take(&mut pending[budget]);
        if layer.is_empty() {
            continue;
        }
        // Make the order of states within a layer independent of thread scheduling.
        layer.par_sort_unstable_by_key(|state| (state.durability, state.effects));
        let has_solution = &has_solution;
        let discovered = &discovered;
        let children: Vec<ReducedState> = layer
            .par_iter()
            .with_min_len(64)
            .flat_map_iter(|parent| {
                let full_parent = parent.to_state();
                let parent_budget = parent.steps_budget;
                let extra = extra_midstate_actions(full_parent.effects);
                FULL_SEARCH_ACTIONS
                    .into_iter()
                    .chain(extra)
                    .filter_map(move |action| {
                        let step_budget =
                            NonZero::try_from(parent_budget.get().saturating_sub(action.steps()))
                                .ok()?;
                        let full_child = use_action_combo(settings, full_parent, action).ok()?;
                        if full_child.is_final(&settings.simulator_settings) {
                            return None;
                        }
                        let child = ReducedState::from_state(full_child, step_budget);
                        (!has_solution(child) && discovered.insert(child)).then_some(child)
                    })
            })
            .collect();
        for child in children {
            pending[usize::from(child.steps_budget.get())].push(child);
        }
        layers.push(layer);
    }
    Ok(layers.into_iter().rev().flatten().collect())
}

fn construct_solution<'alloc>(
    state: ReducedState,
    context: &StepLbSolverContext<'alloc>,
    pf_builder: &mut ParetoFrontBuilder,
    get_solution: impl Fn(ReducedState) -> Option<&'alloc ParetoFront>,
    allocator: &BumpPoolGuard<'alloc>,
) -> Result<&'alloc ParetoFront, SolverException> {
    let min_quality = context.iq_quality_lut[usize::from(state.effects.inner_quiet())];
    let cutoff = ParetoValue::new(
        context.settings.max_progress(),
        context.settings.max_quality().saturating_sub(min_quality),
    );
    pf_builder.initialize_with_cutoff(cutoff);
    for action in FULL_SEARCH_ACTIONS
        .into_iter()
        .chain(extra_midstate_actions(state.effects))
    {
        if state.steps_budget.get() < action.steps() {
            continue;
        }
        let new_step_budget = state.steps_budget.get() - action.steps();
        if let Ok(child_state) = use_action_combo(&context.settings, state.to_state(), action) {
            let action_value = ParetoValue::new(child_state.progress, child_state.quality);
            if let Ok(new_step_budget) = NonZeroU8::try_from(new_step_budget)
                && !child_state.is_final(&context.settings.simulator_settings)
            {
                let child_state = ReducedState::from_state(child_state, new_step_budget);
                if let Some(pareto_front) = get_solution(child_state) {
                    pf_builder.push_slice(
                        pareto_front
                            .iter()
                            .map(|value| value.saturating_add(action_value)),
                    );
                } else {
                    return Err(internal_error!(
                        "Required child state does not exist.",
                        context.settings,
                        action,
                        state,
                        child_state
                    ));
                }
            } else if action_value.progress != 0 {
                pf_builder.push(action_value);
            }
        }
    }
    allocator
        .alloc_slice_copy(pf_builder.result_as_slice())
        .into_ref()
        .try_into()
        .map_err(|_| {
            internal_error!(
                "Solver produced empty Pareto front.",
                context.settings,
                state
            )
        })
}

fn solve_state_parallel<'alloc>(
    seed_state: ReducedState,
    context: &StepLbSolverContext<'alloc>,
    solved_states: &mut SolvedStates<'alloc>,
    deadline: Option<Instant>,
) -> Result<&'alloc ParetoFront, SolverException> {
    let unsolved_states = {
        let has_solution = |state| solved_states.contains_key(&state);
        discover_unsolved_states_parallel(
            seed_state,
            &context.settings,
            &context.interrupt_signal,
            deadline,
            has_solution,
        )?
    };
    solved_states.reserve(unsolved_states.len());
    let mut idx_begin = 0;
    let mut idx_end = 0;
    while idx_begin < unsolved_states.len() {
        if context.interrupt_signal.is_set() || deadline.is_some_and(|d| Instant::now() >= d) {
            context.interrupt_signal.set();
            return Err(SolverException::Interrupted);
        }
        let current_step_budget = unsolved_states[idx_begin].steps_budget;
        while idx_end < unsolved_states.len()
            && unsolved_states[idx_end].steps_budget == current_step_budget
        {
            idx_end += 1;
        }
        let current_batch = &unsolved_states[idx_begin..idx_end];
        let current_batch_solutions = {
            let get_solution = |state| solved_states.get(&state).copied();
            current_batch
                .par_iter()
                .map_init(
                    || (ParetoFrontBuilder::new(), context.allocator.get()),
                    |(pf_builder, allocator), state| -> Result<_, SolverException> {
                        let solution = construct_solution(
                            *state,
                            context,
                            pf_builder,
                            get_solution,
                            allocator,
                        )?;
                        Ok((*state, solution))
                    },
                )
                .collect::<Result<Vec<_>, SolverException>>()?
        };
        solved_states.extend(current_batch_solutions);
        idx_begin = idx_end;
    }
    solved_states.get(&seed_state).copied().ok_or_else(|| {
        internal_error!(
            "State not found in memoization table after solving.",
            context.settings,
            seed_state
        )
    })
}
