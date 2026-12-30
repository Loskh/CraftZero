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

// Keep the precomputed table in place for inference. Search can extend its own
// table without copying the initial map or changing a later seed's features.
struct InitialTable<'alloc> {
    states: SolvedStates<'alloc>,
    budget: Option<u8>,
    root: Option<SimulationState>,
}

pub struct StepLbSolver<'alloc> {
    initial: Option<InitialTable<'alloc>>,
    context: StepLbSolverContext<'alloc>,
    solved_states: SolvedStates<'alloc>,
    precomputed_budget: Option<u8>,
    precomputed_root: Option<SimulationState>,
}

pub struct StepLbSolverShard<'main, 'alloc> {
    context: &'main StepLbSolverContext<'alloc>,
    shared_states: &'main SolvedStates<'alloc>,
    initial: Option<&'main InitialTable<'alloc>>,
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
            initial: None,
            solved_states: SolvedStates::default(),
            precomputed_budget: None,
            precomputed_root: None,
        }
    }

    /// Called once after either precomputation or disk loading, even when
    /// no quality solution was found and the initial table is empty.
    pub(crate) fn freeze_for_inference(&mut self) {
        assert!(self.initial.is_none());
        self.initial = Some(InitialTable {
            states: std::mem::take(&mut self.solved_states),
            budget: self.precomputed_budget,
            root: self.precomputed_root,
        });
    }

    pub(crate) fn inference_shard(&self) -> StepLbSolverShard<'_, 'alloc> {
        let initial = self
            .initial
            .as_ref()
            .expect("persistent solver not initialized");
        StepLbSolverShard {
            context: &self.context,
            shared_states: &initial.states,
            initial: None,
        }
    }

    pub fn save_cache<W: std::io::Write>(&self, w: &mut W) -> std::io::Result<()> {
        use crate::cache_io::*;
        // A snapshot saved after probes must have the same inference view as
        // the cold solver, including the original precomputation metadata.
        let states = if let Some(initial) = &self.initial {
            write_opt_u8(w, initial.budget)?;
            write_opt_sim_state(w, initial.root)?;
            &initial.states
        } else {
            write_opt_u8(w, self.precomputed_budget)?;
            write_opt_sim_state(w, self.precomputed_root)?;
            &self.solved_states
        };
        let len = u32::try_from(states.len()).map_err(|_| invalid_data("slb states overflow"))?;
        write_u32(w, len)?;
        if states.is_empty() {
            return Ok(());
        }

        let mut max_p = 0u16;
        for pf in states.values() {
            if let Some(last) = pf.as_slice().last() {
                max_p = max_p.max(last.progress);
            }
        }
        let mut seen_p = vec![false; usize::from(max_p) + 1];
        for pf in states.values() {
            for &pv in pf.as_slice() {
                seen_p[usize::from(pv.progress)] = true;
            }
        }
        let mut idx_to_prog = Vec::new();
        let mut prog_to_idx = vec![0u16; usize::from(max_p) + 1];
        for (p, &seen) in seen_p.iter().enumerate() {
            if seen {
                prog_to_idx[p] = idx_to_prog.len() as u16;
                idx_to_prog.push(p as u16);
            }
        }
        write_u16_dict(w, &idx_to_prog)?;

        let mut entries: Vec<(&ReducedState, &&'alloc ParetoFront)> = states.iter().collect();
        entries.sort_unstable_by_key(|(st, _)| {
            (st.steps_budget.get(), st.durability, st.effects.into_bits())
        });

        const BLOCK_STATES: usize = 4096;
        let blocks: Vec<std::io::Result<(u32, Vec<u8>)>> = entries
            .par_chunks(BLOCK_STATES)
            .map(|chunk| encode_slb_block(chunk, &prog_to_idx))
            .collect();

        let num_blocks =
            u32::try_from(blocks.len()).map_err(|_| invalid_data("slb blocks overflow"))?;
        write_u32(w, num_blocks)?;
        for blk in blocks {
            let (ulen, comp) = blk?;
            let clen =
                u32::try_from(comp.len()).map_err(|_| invalid_data("slb block len overflow"))?;
            write_u32(w, ulen)?;
            write_u32(w, clen)?;
            w.write_all(&comp)?;
        }
        Ok(())
    }

    pub fn load_cache<R: std::io::Read>(&mut self, r: &mut R) -> std::io::Result<()> {
        use crate::cache_io::*;
        self.precomputed_budget = read_opt_u8(r)?;
        self.precomputed_root = read_opt_sim_state(r)?;
        let len = read_u32(r)? as usize;
        if len > 10_000_000 {
            return Err(invalid_data("implausible slb states len"));
        }
        self.initial = None;
        self.solved_states.clear();
        if len == 0 {
            return Ok(());
        }

        let idx_to_prog = read_u16_dict(r)?;
        let num_blocks = read_u32(r)? as usize;
        if num_blocks > 1_000_000 {
            return Err(invalid_data("implausible slb num_blocks"));
        }
        let mut comp_blocks = Vec::with_capacity(num_blocks);
        for _ in 0..num_blocks {
            comp_blocks.push(read_zstd_block_raw(r)?);
        }

        let allocator = self.context.allocator;
        let decoded_blocks: Vec<std::io::Result<Vec<(ReducedState, &'alloc ParetoFront)>>> =
            comp_blocks
                .par_iter()
                .map(|(ulen, comp)| decode_slb_block(*ulen, comp, &idx_to_prog, allocator))
                .collect();

        self.solved_states.reserve(len);
        for blk in decoded_blocks {
            for (st, pf) in blk? {
                self.solved_states.insert(st, pf);
            }
        }
        Ok(())
    }

    pub fn create_shard<'main>(&'main self) -> StepLbSolverShard<'main, 'alloc> {
        StepLbSolverShard {
            context: &self.context,
            shared_states: &self.solved_states,
            initial: self.initial.as_ref(),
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
        let pareto_front = if let Some(solution) =
            lookup(&self.solved_states, self.initial.as_ref(), &reduced_state)
        {
            solution
        } else {
            solve_state_parallel(
                reduced_state,
                &self.context,
                &mut self.solved_states,
                self.initial.as_ref(),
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
        let mut stats = StepLbSolverStats::default();
        for states in
            std::iter::once(&self.solved_states).chain(self.initial.as_ref().map(|i| &i.states))
        {
            stats.states += states.len();
            stats.values += states.values().map(|value| value.len()).sum::<usize>();
        }
        stats
    }
}

fn encode_slb_block(
    chunk: &[(&ReducedState, &&ParetoFront)],
    prog_to_idx: &[u16],
) -> std::io::Result<(u32, Vec<u8>)> {
    use crate::cache_io::*;

    let mut block_pvs = 0usize;
    let mut meta = Vec::with_capacity(chunk.len() * 14);
    let mut dp_stream = Vec::with_capacity(chunk.len() * 32);
    let mut dq_stream = Vec::with_capacity(chunk.len() * 32);

    let n_states = u32::try_from(chunk.len()).map_err(|_| invalid_data("slb chunk overflow"))?;
    put_varint(&mut meta, n_states);
    for (st, pf) in chunk {
        let cur = pf.as_slice();
        block_pvs += cur.len();
        meta.push(st.steps_budget.get());
        meta.extend_from_slice(&st.durability.to_le_bytes());
        meta.extend_from_slice(&st.effects.into_bits().to_le_bytes());
        let plen = u32::try_from(cur.len()).map_err(|_| invalid_data("slb pf len overflow"))?;
        put_varint(&mut meta, plen);

        let mut last_p_idx = 0u16;
        let mut last_q = 0u16;
        for (j, &pv) in cur.iter().enumerate() {
            let p_idx = prog_to_idx[usize::from(pv.progress)];
            if j == 0 {
                put_u16_fast(&mut dp_stream, p_idx);
                put_u16_fast(&mut dq_stream, pv.quality);
            } else {
                put_u16_fast(&mut dp_stream, p_idx - last_p_idx);
                put_u16_fast(&mut dq_stream, last_q - pv.quality);
            }
            last_p_idx = p_idx;
            last_q = pv.quality;
        }
    }

    let mut raw = Vec::with_capacity(16 + meta.len() + dp_stream.len() + dq_stream.len());
    raw.extend_from_slice(
        &u32::try_from(block_pvs)
            .map_err(|_| invalid_data("slb block_pvs overflow"))?
            .to_le_bytes(),
    );
    raw.extend_from_slice(
        &u32::try_from(meta.len())
            .map_err(|_| invalid_data("slb meta overflow"))?
            .to_le_bytes(),
    );
    raw.extend_from_slice(
        &u32::try_from(dp_stream.len())
            .map_err(|_| invalid_data("slb dp overflow"))?
            .to_le_bytes(),
    );
    raw.extend_from_slice(
        &u32::try_from(dq_stream.len())
            .map_err(|_| invalid_data("slb dq overflow"))?
            .to_le_bytes(),
    );
    raw.extend_from_slice(&meta);
    raw.extend_from_slice(&dp_stream);
    raw.extend_from_slice(&dq_stream);

    let ulen = u32::try_from(raw.len()).map_err(|_| invalid_data("slb raw block overflow"))?;
    let comp = zstd::bulk::compress(&raw, CACHE_ZSTD_LEVEL)?;
    Ok((ulen, comp))
}

fn decode_slb_block<'alloc>(
    ulen: usize,
    comp: &[u8],
    idx_to_prog: &[u16],
    allocator: &'alloc BumpPool,
) -> std::io::Result<Vec<(ReducedState, &'alloc ParetoFront)>> {
    use crate::cache_io::*;

    let raw = zstd::bulk::decompress(comp, ulen)?;
    if raw.len() != ulen || raw.len() < 16 {
        return Err(invalid_data("slb block decompressed size mismatch"));
    }

    let mut hdr = 0usize;
    let block_pvs = get_u32_slice(&raw, &mut hdr)? as usize;
    let meta_len = get_u32_slice(&raw, &mut hdr)? as usize;
    let dp_len = get_u32_slice(&raw, &mut hdr)? as usize;
    let dq_len = get_u32_slice(&raw, &mut hdr)? as usize;

    let expected_end = 16usize
        .checked_add(meta_len)
        .and_then(|x| x.checked_add(dp_len))
        .and_then(|x| x.checked_add(dq_len))
        .ok_or_else(|| invalid_data("slb block section overflow"))?;
    if expected_end != raw.len() {
        return Err(invalid_data("slb block section length mismatch"));
    }
    if block_pvs > 50_000_000 {
        return Err(invalid_data("implausible slb block_pvs"));
    }

    let mut off = 16usize;
    let meta = &raw[off..off + meta_len];
    off += meta_len;
    let dp_stream = &raw[off..off + dp_len];
    off += dp_len;
    let dq_stream = &raw[off..off + dq_len];

    let mut m_pos = 0usize;
    let mut p_pos = 0usize;
    let mut q_pos = 0usize;

    let alloc = allocator.get();
    let slab_mut: &'alloc mut [ParetoValue] = if block_pvs > 0 {
        alloc
            .alloc_slice_fill(block_pvs, ParetoValue::default())
            .into_mut()
    } else {
        &mut []
    };
    let mut cursor = 0usize;

    let n_states = get_varint(meta, &mut m_pos)? as usize;
    let mut parsed: Vec<(ReducedState, usize, usize)> = Vec::with_capacity(n_states);

    for _ in 0..n_states {
        let sb = NonZeroU8::new(get_u8_slice(meta, &mut m_pos)?)
            .ok_or_else(|| invalid_data("zero steps_budget in slb cache"))?;
        let durability = get_u16_slice(meta, &mut m_pos)?;
        let effects = Effects::from_bits(get_u64_slice(meta, &mut m_pos)?);
        let plen = get_varint(meta, &mut m_pos)? as usize;
        if plen == 0 {
            return Err(invalid_data("empty pareto front in slb cache"));
        }
        let start = cursor;
        let end = start
            .checked_add(plen)
            .ok_or_else(|| invalid_data("slb cursor overflow"))?;
        if end > slab_mut.len() {
            return Err(invalid_data("slb block slab underflow"));
        }
        let mut last_p_idx = 0u16;
        let mut last_q = 0u16;
        for j in 0..plen {
            let dp = get_u16_fast(dp_stream, &mut p_pos)?;
            let dq = get_u16_fast(dq_stream, &mut q_pos)?;
            let (p_idx, q) = if j == 0 {
                (dp, dq)
            } else {
                let pi = last_p_idx
                    .checked_add(dp)
                    .ok_or_else(|| invalid_data("slb p_idx overflow"))?;
                let qv = last_q
                    .checked_sub(dq)
                    .ok_or_else(|| invalid_data("slb quality sub underflow"))?;
                (pi, qv)
            };
            let &p = idx_to_prog
                .get(usize::from(p_idx))
                .ok_or_else(|| invalid_data("slb p_idx out of bounds"))?;
            slab_mut[start + j] = ParetoValue::new(p, q);
            last_p_idx = p_idx;
            last_q = q;
        }
        cursor = end;
        parsed.push((
            ReducedState {
                steps_budget: sb,
                durability,
                effects,
            },
            start,
            plen,
        ));
    }

    let slab: &'alloc [ParetoValue] = &*slab_mut;
    let mut out = Vec::with_capacity(parsed.len());
    for (st, start, len) in parsed {
        let slice: &'alloc ParetoFront = slab[start..start + len]
            .try_into()
            .map_err(|_| invalid_data("empty pareto front in slb cache"))?;
        out.push((st, slice));
    }
    Ok(out)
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
            let pareto_front =
                if let Some(pf) = lookup(self.shared_states, self.initial, &reduced_state) {
                    pf
                } else if let Some(relaxed) =
                    relax_for_lookup(state, &self.context.settings, step_budget)
                    && let Some(pf) = lookup(self.shared_states, self.initial, &relaxed)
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

#[inline]
fn lookup<'alloc>(
    working: &SolvedStates<'alloc>,
    initial: Option<&InitialTable<'alloc>>,
    key: &ReducedState,
) -> Option<&'alloc ParetoFront> {
    working
        .get(key)
        .or_else(|| initial?.states.get(key))
        .copied()
}

fn solve_state_parallel<'alloc>(
    seed_state: ReducedState,
    context: &StepLbSolverContext<'alloc>,
    solved_states: &mut SolvedStates<'alloc>,
    initial: Option<&InitialTable<'alloc>>,
    deadline: Option<Instant>,
) -> Result<&'alloc ParetoFront, SolverException> {
    let unsolved_states = {
        let has_solution = |state| lookup(solved_states, initial, &state).is_some();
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
            let get_solution = |state| lookup(solved_states, initial, &state);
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
