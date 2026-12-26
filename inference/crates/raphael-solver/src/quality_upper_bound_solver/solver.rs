use crate::{
    SolverException, SolverSettings,
    actions::{FULL_SEARCH_ACTIONS, extra_midstate_actions},
    macros::internal_error,
    utils::{self, ParetoFrontBuilder, ParetoValue},
};

use bump_scope::{BumpPool, BumpPoolGuard};
use raphael_sim::*;
use rayon::iter::{IntoParallelRefMutIterator, ParallelIterator};
use rustc_hash::FxHashMap;

use super::state::ReducedState;

pub type ParetoFront = nunny::Slice<ParetoValue>;
pub type SolvedStates<'alloc> = FxHashMap<ReducedState, &'alloc ParetoFront>;

#[derive(Default, Debug, Clone, Copy)]
pub struct QualityUbSolverStats {
    pub states_on_main: usize,
    pub states_on_shards: usize,
    pub values: usize,
}

#[derive(Clone)]
struct QualityUbSolverContext<'alloc> {
    allocator: &'alloc BumpPool,
    settings: SolverSettings,
    interrupt_signal: utils::AtomicFlag,
    iq_quality_lut: [u16; 11],
    durability_cost: u16,
    largest_progress_increase: u16,
    max_precompute_ssh_charges: u8,
}

#[derive(Debug, Clone, Default)]
struct TemplateRecord<'alloc> {
    /// Indexed by `(cp - min_solved_cp) / 2`
    slots: Vec<Option<&'alloc ParetoFront>>,
    /// Minimum CP at which the template reaches max Progress and max Quality,
    /// or `None` if it never does.
    required_cp_for_max: Option<u16>,
}

pub struct QualityUbSolver<'alloc> {
    context: QualityUbSolverContext<'alloc>,
    templates: FxHashMap<TemplateData, TemplateRecord<'alloc>>,
    stats: QualityUbSolverStats,
}

pub struct QualityUbSolverShard<'main, 'alloc> {
    context: &'main QualityUbSolverContext<'alloc>,
    templates: &'main FxHashMap<TemplateData, TemplateRecord<'alloc>>,
    local_states: SolvedStates<'alloc>,
}

impl<'alloc> QualityUbSolver<'alloc> {
    pub fn new(
        settings: SolverSettings,
        interrupt_signal: utils::AtomicFlag,
        allocator: &'alloc BumpPool,
    ) -> Self {
        Self::new_midstate(settings, interrupt_signal, allocator, 0, false)
    }

    pub fn new_midstate(
        mut settings: SolverSettings,
        interrupt_signal: utils::AtomicFlag,
        allocator: &'alloc BumpPool,
        extra_cp_headroom: u16,
        disable_iq_quality_lut: bool,
    ) -> Self {
        let durability_cost = durability_cost(&settings.simulator_settings);
        let base_max_cp = {
            let initial_state = SimulationState::new(&settings.simulator_settings);
            ReducedState::from_state(initial_state, &settings, durability_cost).cp
        };
        settings.simulator_settings.max_cp = base_max_cp
            .saturating_add(extra_cp_headroom)
            .next_multiple_of(2);
        let iq_quality_lut = if disable_iq_quality_lut {
            [0; 11]
        } else {
            utils::compute_iq_quality_lut(&settings)
        };
        let max_precompute_ssh_charges = if extra_cp_headroom == 0 && !disable_iq_quality_lut {
            // Preserve upstream precompute range (0..=2) for MacroSolver::new snapshot tests.
            2
        } else {
            settings.simulator_settings.stellar_steady_hand_charges
        };
        Self {
            context: QualityUbSolverContext {
                allocator,
                settings,
                interrupt_signal,
                iq_quality_lut,
                durability_cost,
                largest_progress_increase: utils::maximum_muscle_memory_utilization(
                    &settings.simulator_settings,
                ),
                max_precompute_ssh_charges,
            },
            templates: FxHashMap::default(),
            stats: QualityUbSolverStats::default(),
        }
    }

    pub fn save_cache<W: std::io::Write>(&self, w: &mut W) -> std::io::Result<()> {
        use crate::cache_io::*;
        write_u64(w, self.stats.states_on_main as u64)?;
        write_u64(w, self.stats.states_on_shards as u64)?;
        write_u64(w, self.stats.values as u64)?;

        // Flat bulk layout: count total ParetoValues, write contiguous block once,
        // then write template metadata & slot lengths (0 = None, len > 0 = next slice).
        let mut total_pvs = 0u64;
        for rec in self.templates.values() {
            for pf in rec.slots.iter().flatten() {
                total_pvs += pf.len() as u64;
            }
        }
        write_u64(w, total_pvs)?;
        let tlen = u32::try_from(self.templates.len()).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "qub templates overflow")
        })?;
        write_u32(w, tlen)?;

        let mut scratch = Vec::new();
        for rec in self.templates.values() {
            for pf in rec.slots.iter().flatten() {
                write_pareto_bulk(w, pf, &mut scratch)?;
            }
        }
        for (td, rec) in &self.templates {
            write_u64(w, td.effects.into_bits())?;
            write_u8(w, td.compressed_unreliable_quality)?;
            write_opt_u16(w, rec.required_cp_for_max)?;
            let slen = u32::try_from(rec.slots.len()).map_err(|_| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "qub slots overflow")
            })?;
            write_u32(w, slen)?;
            for slot in &rec.slots {
                match slot {
                    None => write_u32(w, 0)?,
                    Some(pf) => {
                        let plen = u32::try_from(pf.len()).map_err(|_| {
                            std::io::Error::new(std::io::ErrorKind::InvalidData, "pf len overflow")
                        })?;
                        write_u32(w, plen)?;
                    }
                }
            }
        }
        Ok(())
    }

    pub fn load_cache<R: std::io::Read>(&mut self, r: &mut R) -> std::io::Result<()> {
        use crate::cache_io::*;
        let states_on_main = read_u64(r)? as usize;
        let states_on_shards = read_u64(r)? as usize;
        let values = read_u64(r)? as usize;
        let total_pvs = read_u64(r)? as usize;
        if total_pvs > 500_000_000 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "implausible qub total_pvs",
            ));
        }
        let tlen = read_u32(r)? as usize;
        if tlen > 10_000_000 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "implausible qub templates len",
            ));
        }

        // Allocate ONE contiguous slab inside BumpPool (ZERO per-slot heap allocs).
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
        self.templates.clear();
        self.templates.reserve(tlen);
        for _ in 0..tlen {
            let eff = Effects::from_bits(read_u64(r)?);
            let cuq = read_u8(r)?;
            let required_cp_for_max = read_opt_u16(r)?;
            let slen = read_u32(r)? as usize;
            if slen > 10_000 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "implausible qub slots len",
                ));
            }
            let mut slots = Vec::with_capacity(slen);
            for _ in 0..slen {
                let plen = read_u32(r)? as usize;
                if plen == 0 {
                    slots.push(None);
                } else {
                    let end = cursor.checked_add(plen).ok_or_else(|| {
                        std::io::Error::new(std::io::ErrorKind::InvalidData, "qub cursor overflow")
                    })?;
                    if end > all_pvs.len() {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "qub slab underflow",
                        ));
                    }
                    let slice: &'alloc ParetoFront = all_pvs[cursor..end]
                        .try_into()
                        .map_err(|_| {
                            std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                "empty pareto front in qub cache",
                            )
                        })?;
                    cursor = end;
                    slots.push(Some(slice));
                }
            }
            self.templates.insert(
                TemplateData::new(eff, cuq),
                TemplateRecord {
                    slots,
                    required_cp_for_max,
                },
            );
        }
        self.stats = QualityUbSolverStats {
            states_on_main,
            states_on_shards,
            values,
        };
        Ok(())
    }

    pub fn durability_cost(&self) -> u16 {
        self.context.durability_cost
    }

    pub fn precomputed_max_cp(&self) -> u16 {
        self.context.settings.max_cp()
    }

    pub fn extend_solved_states(&mut self, new_solved_states: SolvedStates<'alloc>) {
        self.extend_solved_states_capped(new_solved_states, usize::MAX);
    }

    pub fn extend_solved_states_capped(
        &mut self,
        new_solved_states: SolvedStates<'alloc>,
        max_shard_states: usize,
    ) {
        let min_solved_cp = self.min_solved_cp();
        for (state, pareto_front) in new_solved_states {
            if self.stats.states_on_shards >= max_shard_states {
                break;
            }
            let Some(cp_diff) = state.cp.checked_sub(min_solved_cp) else {
                continue;
            };
            let key = TemplateData::new(state.effects, state.compressed_unreliable_quality);
            let slots = &mut self.templates.entry(key).or_default().slots;
            let index = usize::from(cp_diff / 2);
            if slots.len() <= index {
                slots.resize_with(index + 1, Default::default);
            }
            if slots[index].is_none() {
                slots[index] = Some(pareto_front);
                self.stats.states_on_shards += 1;
                self.stats.values += pareto_front.len();
            }
        }
    }

    pub fn quality_upper_bound_readonly(&self, mut state: SimulationState) -> Option<u16> {
        if state.progress >= self.context.settings.max_progress() {
            return Some(std::cmp::min(
                self.context.settings.max_quality(),
                state.quality,
            ));
        }
        if state.durability == 0 {
            return Some(0);
        }
        let mut required_progress = self
            .context
            .settings
            .max_progress()
            .saturating_sub(state.progress);
        if state.effects.muscle_memory() != 0 {
            required_progress =
                required_progress.saturating_sub(self.context.largest_progress_increase);
            state.effects.set_muscle_memory(0);
        }
        let reduced_state =
            ReducedState::from_state(state, &self.context.settings, self.context.durability_cost);
        let template_data = TemplateData::new(
            reduced_state.effects,
            reduced_state.compressed_unreliable_quality,
        );
        if let Some(record) = self.templates.get(&template_data)
            && let Some(required_cp_for_max) = record.required_cp_for_max
            && reduced_state.cp >= required_cp_for_max
        {
            let max_reduced = ReducedState {
                cp: required_cp_for_max,
                ..reduced_state
            };
            if let Some(pareto_front) = self.lookup_slot(&max_reduced)
                && pareto_front.first().progress >= required_progress
                && pareto_front.first().quality.saturating_add(state.quality)
                    >= self.context.settings.max_quality()
            {
                return Some(self.context.settings.max_quality());
            }
        }
        let pareto_front = self.lookup_slot(&reduced_state)?;
        let i = pareto_front.partition_point(|value| value.progress < required_progress);
        let quality = pareto_front
            .get(i)
            .map_or(0, |value| state.quality.saturating_add(value.quality));
        Some(std::cmp::min(self.context.settings.max_quality(), quality))
    }

    pub fn create_shard<'main>(&'main self) -> QualityUbSolverShard<'main, 'alloc> {
        QualityUbSolverShard {
            context: &self.context,
            templates: &self.templates,
            local_states: SolvedStates::default(),
        }
    }

    fn generate_precompute_templates(&self) -> Box<[Template]> {
        let mut templates = rustc_hash::FxHashMap::<TemplateData, u16>::default();
        let mut heap = std::collections::BinaryHeap::<Template>::default();

        let seed_template = {
            let seed_effects = Effects::initial(&self.context.settings.simulator_settings)
                .with_special_quality_state(SpecialQualityState::Normal)
                .with_trained_perfection_available(false)
                .with_combo(Combo::None);
            Template::new(
                self.context.settings.max_cp(),
                TemplateData::new(seed_effects, 0),
            )
        };
        heap.push(seed_template);

        while let Some(template) = heap.pop() {
            let entry = templates.entry(template.data).or_default();
            if template.max_instantiated_cp > *entry {
                *entry = template.max_instantiated_cp;
                let state = template.instantiate(template.max_instantiated_cp).unwrap();
                for action in FULL_SEARCH_ACTIONS
            .into_iter()
            .chain(extra_midstate_actions(state.effects))
        {
                    if let Some((new_state, _, _)) = state.use_action(
                        action,
                        &self.context.settings,
                        self.context.durability_cost,
                        self.context.largest_progress_increase,
                    ) {
                        let new_template_data = TemplateData {
                            effects: new_state.effects,
                            compressed_unreliable_quality: new_state.compressed_unreliable_quality,
                        };
                        let new_template = Template::new(
                            new_state.cp,
                            TemplateData::new(
                                new_state.effects,
                                new_state.compressed_unreliable_quality,
                            ),
                        );
                        let new_entry = templates.entry(new_template_data).or_default();
                        if new_template.max_instantiated_cp > *new_entry {
                            heap.push(new_template);
                        }
                    }
                }
            }
        }

        templates
            .into_iter()
            .map(|(template_data, max_cp)| Template::new(max_cp, template_data))
            .collect()
    }

    fn min_solved_cp(&self) -> u16 {
        2 * self.context.durability_cost
    }

    fn lookup_slot(&self, state: &ReducedState) -> Option<&'alloc ParetoFront> {
        lookup_slot(&self.templates, self.min_solved_cp(), state)
    }

    pub fn precompute(&mut self) -> Result<(), SolverException> {
        let min_solved_cp = self.min_solved_cp();
        let all_templates = self.generate_precompute_templates();

        self.templates = all_templates
            .iter()
            .map(|template| {
                let num_slots = 1 + template
                    .max_instantiated_cp
                    .saturating_sub(min_solved_cp)
                    .div_ceil(2);
                let record = TemplateRecord {
                    slots: vec![None; usize::from(num_slots)],
                    required_cp_for_max: None,
                };
                (template.data, record)
            })
            .collect();

        let allocator = self.context.allocator.get();

        // States are computed in order of less CP to more CP.
        // States currently being computed assume that child states have already been computed.
        // This is the reason why states with HeartAndSoul and QuickInnovation available must be computed separately.
        // HeartAndSoul enables the use of TricksOfTrade, which restores CP.
        // QuickInnovation requires no CP (and no durability, so durability cost in terms of CP is 0).
        // States are computed in dependency order:
        // 1. (hs_active=false, hs_avail=false): cannot gain CP via TricksOfTheTrade.
        // 2. (hs_active=true,  hs_avail=false): single-step TricksOfTheTrade jumps to higher CP with hs_active=false.
        // 3. (hs_active=false, hs_avail=true):  HeartAndSoul+Tricks jumps to higher CP with hs_avail=false.
        // Within each, quick_innovation=false precedes quick_innovation=true (0-CP transition).
        for (heart_and_soul_active, heart_and_soul, quick_innovation) in [
            (false, false, false),
            (false, false, true),
            (true, false, false),
            (true, false, true),
            (false, true, false),
            (false, true, true),
            (true, true, false),
            (true, true, true),
        ] {
            for stellar_steady_hand in 0..=self.context.max_precompute_ssh_charges {
                let mut templates: Vec<_> = all_templates
                    .iter()
                    .filter(|template| {
                        template.data.effects.heart_and_soul_active() == heart_and_soul_active
                            && template.data.effects.heart_and_soul_available() == heart_and_soul
                            && template.data.effects.quick_innovation_available()
                                == quick_innovation
                            && template.data.effects.stellar_steady_hand_charges()
                                == stellar_steady_hand
                    })
                    .copied()
                    .collect();
                // 2 * durability_cost is the minimum CP a state must have to not be considered "final".
                // See `ReducedState::is_final` for details.
                for cp in (min_solved_cp..=self.context.settings.max_cp()).step_by(2) {
                    if self.context.interrupt_signal.is_set() {
                        return Err(SolverException::Interrupted);
                    }
                    let solved_states = templates
                        .par_iter_mut()
                        .filter_map(|template| {
                            template.instantiate(cp).map(|state| (template, state))
                        })
                        .map_init(
                            ParetoFrontBuilder::new,
                            |pf_builder, (template, state)| -> Result<_, SolverException> {
                                let pareto_front =
                                    self.solve_precompute_state(pf_builder, state)?;
                                let template_is_maximal = {
                                    // A template is "maximal" if there is no benefit of solving it with higher CP
                                    let required_progress = self.context.settings.max_progress();
                                    let required_quality =
                                        self.context.settings.max_quality().saturating_sub(
                                            self.context.iq_quality_lut
                                                [usize::from(state.effects.inner_quiet())],
                                        );
                                    pareto_front[0].progress >= required_progress
                                        && pareto_front[0].quality >= required_quality
                                };
                                if template_is_maximal {
                                    template.required_cp_for_max_progress_and_quality = Some(cp);
                                }
                                Ok((template.data, pareto_front, template_is_maximal))
                            },
                        )
                        .collect::<Result<Vec<_>, SolverException>>()?;
                    self.stats.states_on_main += solved_states.len();
                    for (template_data, pareto_front, is_maximal) in solved_states {
                        let allocated = allocator.alloc_slice_copy(&pareto_front).into_ref();
                        let length_checked = allocated.try_into().map_err(|_| {
                            internal_error!(
                                "QualityUbSolver::precompute produced empty Pareto front.",
                                self.context.settings
                            )
                        })?;
                        let record = self.templates.get_mut(&template_data).unwrap();
                        let index = usize::from((cp - min_solved_cp) / 2);
                        record.slots[index] = Some(length_checked);
                        if is_maximal && record.required_cp_for_max.is_none() {
                            record.required_cp_for_max = Some(cp);
                        }
                        self.stats.values += pareto_front.len();
                    }
                }
                for template in templates {
                    if let Some(required_cp) = template.required_cp_for_max_progress_and_quality {
                        self.templates
                            .get_mut(&template.data)
                            .unwrap()
                            .required_cp_for_max = Some(required_cp);
                    }
                }
            }
        }
        Ok(())
    }

    fn solve_precompute_state(
        &self,
        pf_builder: &mut ParetoFrontBuilder,
        state: ReducedState,
    ) -> Result<Vec<ParetoValue>, SolverException> {
        let cutoff = ParetoValue::new(
            self.context.settings.max_progress(),
            self.context.settings.max_quality().saturating_sub(
                self.context.iq_quality_lut[usize::from(state.effects.inner_quiet())],
            ),
        );
        pf_builder.initialize_with_cutoff(cutoff);
        for action in FULL_SEARCH_ACTIONS
            .into_iter()
            .chain(extra_midstate_actions(state.effects))
        {
            if let Some((new_state, progress, quality)) = state.use_action(
                action,
                &self.context.settings,
                self.context.durability_cost,
                self.context.largest_progress_increase,
            ) {
                let action_value = ParetoValue::new(progress, quality);
                if !new_state.is_final(self.context.durability_cost) {
                    if let Some(pareto_front) = self.lookup_slot(&new_state) {
                        pf_builder.push_slice(
                            pareto_front
                                .iter()
                                .map(|value| value.saturating_add(action_value)),
                        );
                    } else {
                        return Err(internal_error!(
                            "Required precompute state does not exist.",
                            self.context.settings,
                            action,
                            state,
                            new_state
                        ));
                    }
                } else if progress != 0 {
                    pf_builder.push(action_value);
                }
                if pf_builder.is_maximal(cutoff) {
                    break;
                }
            }
        }
        let pareto_front = pf_builder.result_as_slice();
        if pareto_front.is_empty() {
            return Err(internal_error!(
                "Empty precompute Pareto front.",
                self.context.settings,
                state
            ));
        }
        Ok(pareto_front.to_vec())
    }

    pub fn runtime_stats(&self) -> QualityUbSolverStats {
        self.stats
    }
}

impl<'main, 'alloc> QualityUbSolverShard<'main, 'alloc> {
    pub fn solved_states(self) -> SolvedStates<'alloc> {
        self.local_states
    }

    fn lookup_shared(&self, state: &ReducedState) -> Option<&'alloc ParetoFront> {
        lookup_slot(self.templates, 2 * self.context.durability_cost, state)
    }

    pub fn quality_upper_bound(
        &mut self,
        mut state: SimulationState,
    ) -> Result<u16, SolverException> {
        if state.progress >= self.context.settings.max_progress() {
            return Ok(std::cmp::min(
                self.context.settings.max_quality(),
                state.quality,
            ));
        }
        if state.durability == 0 {
            return Ok(0);
        }
        let mut required_progress = self
            .context
            .settings
            .max_progress()
            .saturating_sub(state.progress);
        if state.effects.muscle_memory() != 0 {
            // Assume MuscleMemory can be used to its max potential and remove the effect to reduce the number of states that need to be solved.
            required_progress =
                required_progress.saturating_sub(self.context.largest_progress_increase);
            state.effects.set_muscle_memory(0);
        }

        let reduced_state =
            ReducedState::from_state(state, &self.context.settings, self.context.durability_cost);

        let template_data = TemplateData::new(
            reduced_state.effects,
            reduced_state.compressed_unreliable_quality,
        );
        if let Some(record) = self.templates.get(&template_data)
            && let Some(required_cp_for_max) = record.required_cp_for_max
            && reduced_state.cp >= required_cp_for_max
        {
            let reduced_state = ReducedState {
                cp: required_cp_for_max,
                ..reduced_state
            };
            if let Some(pareto_front) = self.lookup_shared(&reduced_state)
                && pareto_front.first().progress >= required_progress
                && pareto_front.first().quality.saturating_add(state.quality)
                    >= self.context.settings.max_quality()
            {
                return Ok(self.context.settings.max_quality());
            } else {
                return Err(internal_error!(
                    "Maximal template list is inconsistent with actual solved states.",
                    self.context.settings,
                    reduced_state
                ));
            }
        }

        let pareto_front = if let Some(pareto_front) = self.lookup_shared(&reduced_state) {
            pareto_front
        } else if let Some(pareto_front) = self.local_states.get(&reduced_state).copied() {
            pareto_front
        } else {
            let allocator = self.context.allocator.get();
            self.solve_state(reduced_state, &allocator)?;
            if let Some(pareto_front) = self.local_states.get(&reduced_state).copied() {
                pareto_front
            } else {
                return Err(internal_error!(
                    "State not found in memoization table after solve.",
                    self.context.settings,
                    reduced_state
                ));
            }
        };
        let i = pareto_front.partition_point(|value| value.progress < required_progress);
        let quality = pareto_front
            .get(i)
            .map_or(0, |value| state.quality.saturating_add(value.quality));
        Ok(std::cmp::min(self.context.settings.max_quality(), quality))
    }

    fn solve_state(
        &mut self,
        state: ReducedState,
        allocator: &BumpPoolGuard<'alloc>,
    ) -> Result<(), SolverException> {
        if self.context.interrupt_signal.is_set() {
            return Err(SolverException::Interrupted);
        }

        let cutoff = ParetoValue::new(
            self.context.settings.max_progress(),
            self.context.settings.max_quality().saturating_sub(
                self.context.iq_quality_lut[usize::from(state.effects.inner_quiet())],
            ),
        );
        let mut pareto_front_builder = ParetoFrontBuilder::new();
        pareto_front_builder.initialize_with_cutoff(cutoff);

        for action in FULL_SEARCH_ACTIONS
            .into_iter()
            .chain(extra_midstate_actions(state.effects))
        {
            if let Some((child_state, progress, quality)) = state.use_action(
                action,
                &self.context.settings,
                self.context.durability_cost,
                self.context.largest_progress_increase,
            ) {
                let action_value = ParetoValue::new(progress, quality);
                if !child_state.is_final(self.context.durability_cost) {
                    let child_pareto_front =
                        if let Some(child_pareto_front) = self.lookup_shared(&child_state) {
                            child_pareto_front
                        } else if let Some(child_pareto_front) =
                            self.local_states.get(&child_state).copied()
                        {
                            child_pareto_front
                        } else {
                            self.solve_state(child_state, allocator)?;
                            self.local_states
                                .get(&child_state)
                                .copied()
                                .ok_or_else(|| {
                                    internal_error!(
                                        "State not found in memoization table after solving.",
                                        self.context.settings,
                                        child_state
                                    )
                                })?
                        };
                    pareto_front_builder.push_slice(
                        child_pareto_front
                            .iter()
                            .map(|value| value.saturating_add(action_value)),
                    );
                    if pareto_front_builder.is_maximal(cutoff) {
                        break;
                    }
                } else if action_value.progress != 0 {
                    pareto_front_builder.push(action_value);
                }
            }
        }
        let pareto_front = allocator
            .alloc_slice_copy(pareto_front_builder.result_as_slice())
            .into_ref();
        let pareto_front = pareto_front.try_into().map_err(|_| {
            internal_error!(
                "Solver produced empty Pareto front.",
                self.context.settings,
                state
            )
        })?;
        self.local_states.insert(state, pareto_front);
        Ok(())
    }
}

fn lookup_slot<'alloc>(
    templates: &FxHashMap<TemplateData, TemplateRecord<'alloc>>,
    min_solved_cp: u16,
    state: &ReducedState,
) -> Option<&'alloc ParetoFront> {
    let data = TemplateData::new(state.effects, state.compressed_unreliable_quality);
    let record = templates.get(&data)?;
    let eff_cp = match record.required_cp_for_max {
        Some(req_cp) if state.cp > req_cp => req_cp,
        _ => state.cp,
    };
    let index = usize::from(eff_cp.checked_sub(min_solved_cp)? / 2);
    *record.slots.get(index)?
}

/// Calculates the CP cost to "magically" restore 5 durability
fn durability_cost(settings: &Settings) -> u16 {
    let mut cost = 100;
    let max_dur_steps = (settings.max_durability / 5).saturating_sub(1).max(1);
    if settings.is_action_allowed::<MasterMend>() {
        let cost_per_five = MasterMend::CP_COST / std::cmp::min(6, max_dur_steps);
        cost = std::cmp::min(cost, cost_per_five);
    }
    if settings.is_action_allowed::<Manipulation>() {
        let cost_per_five = Manipulation::CP_COST / 8;
        cost = std::cmp::min(cost, cost_per_five);
    }
    if settings.is_action_allowed::<ImmaculateMend>() {
        let cost_per_five = ImmaculateMend::CP_COST / max_dur_steps;
        cost = std::cmp::min(cost, cost_per_five);
    }
    cost
}

#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Ord, Eq, Hash)]
struct TemplateData {
    effects: Effects,
    compressed_unreliable_quality: u8,
}

impl TemplateData {
    pub fn new(effects: Effects, compressed_unreliable_quality: u8) -> Self {
        Self {
            effects,
            compressed_unreliable_quality,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Template {
    /// The maximum amount of CP the template can be instantiated with.
    ///
    /// The purpose of this limit is to avoid instantiating unreachable states.
    /// For example, if the solve configuration has a max CP of 500, then instantiating a template with Waste Not II at 450 CP is not useful as the instantiated state cannot be reached from the initial state using any action sequence.
    max_instantiated_cp: u16,

    /// Minimum amount of CP required for the instantiated state to reach max Progress and max Quality.
    ///
    /// This also takes into account the minimum existing Quality of the state (e.g. a template with 10 Inner Quiet must already have some Quality, so it's not necessary for the template to reach max Quality on its own).
    required_cp_for_max_progress_and_quality: Option<u16>,

    data: TemplateData,
}

impl Template {
    pub fn new(max_cp: u16, data: TemplateData) -> Self {
        Self {
            max_instantiated_cp: max_cp,
            required_cp_for_max_progress_and_quality: None,
            data,
        }
    }

    pub fn instantiate(&self, cp: u16) -> Option<ReducedState> {
        if cp > self.max_instantiated_cp {
            return None;
        }
        if let Some(max_cp) = self.required_cp_for_max_progress_and_quality
            && cp > max_cp
        {
            return None;
        }
        Some(ReducedState {
            cp,
            compressed_unreliable_quality: self.data.compressed_unreliable_quality,
            effects: self.data.effects,
        })
    }
}
