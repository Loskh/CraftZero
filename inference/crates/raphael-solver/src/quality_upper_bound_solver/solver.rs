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
        use rayon::prelude::*;

        write_u64(w, self.stats.states_on_main as u64)?;
        write_u64(w, self.stats.states_on_shards as u64)?;
        write_u64(w, self.stats.values as u64)?;

        let tlen = u32::try_from(self.templates.len())
            .map_err(|_| invalid_data("qub templates overflow"))?;
        write_u32(w, tlen)?;
        if self.templates.is_empty() {
            return Ok(());
        }

        // 1. Build global sorted progress dictionary + O(1) lookup table.
        let mut max_p = 0u16;
        for rec in self.templates.values() {
            for pf in rec.slots.iter().flatten() {
                if let Some(last) = pf.as_slice().last() {
                    max_p = max_p.max(last.progress);
                }
            }
        }
        let mut seen_p = vec![false; usize::from(max_p) + 1];
        for rec in self.templates.values() {
            for pf in rec.slots.iter().flatten() {
                for &pv in pf.as_slice() {
                    seen_p[usize::from(pv.progress)] = true;
                }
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

        // 2. Sort templates grouping identical buff states (specialist bits lowest) for better compression.
        let mut entries: Vec<(&TemplateData, &TemplateRecord<'alloc>)> =
            self.templates.iter().collect();
        entries.sort_unstable_by_key(|(td, _)| {
            let e = td.effects;
            let base = e
                .with_heart_and_soul_active(false)
                .with_heart_and_soul_available(false)
                .with_quick_innovation_available(false)
                .into_bits();
            let spec = (u8::from(e.heart_and_soul_active()) << 2)
                | (u8::from(e.heart_and_soul_available()) << 1)
                | u8::from(e.quick_innovation_available());
            (td.compressed_unreliable_quality, base, spec)
        });

        const BLOCK_TEMPLATES: usize = 128;
        let blocks: Vec<std::io::Result<(u32, Vec<u8>)>> = entries
            .par_chunks(BLOCK_TEMPLATES)
            .map(|chunk| encode_qub_block(chunk, &prog_to_idx))
            .collect();

        let num_blocks =
            u32::try_from(blocks.len()).map_err(|_| invalid_data("qub blocks overflow"))?;
        write_u32(w, num_blocks)?;
        for blk in blocks {
            let (ulen, comp) = blk?;
            let clen =
                u32::try_from(comp.len()).map_err(|_| invalid_data("qub block len overflow"))?;
            write_u32(w, ulen)?;
            write_u32(w, clen)?;
            w.write_all(&comp)?;
        }
        Ok(())
    }

    pub fn load_cache<R: std::io::Read>(&mut self, r: &mut R) -> std::io::Result<()> {
        use crate::cache_io::*;
        use rayon::prelude::*;

        let states_on_main = read_u64(r)? as usize;
        let states_on_shards = read_u64(r)? as usize;
        let values = read_u64(r)? as usize;
        let tlen = read_u32(r)? as usize;
        if tlen > 10_000_000 {
            return Err(invalid_data("implausible qub templates len"));
        }

        self.templates.clear();
        if tlen == 0 {
            self.stats = QualityUbSolverStats {
                states_on_main,
                states_on_shards,
                values,
            };
            return Ok(());
        }

        let idx_to_prog = read_u16_dict(r)?;
        let max_p = idx_to_prog.iter().copied().max().unwrap_or(0);
        let mut prog_to_idx = vec![0u16; usize::from(max_p) + 1];
        for (idx, &p) in idx_to_prog.iter().enumerate() {
            prog_to_idx[usize::from(p)] = idx as u16;
        }

        let num_blocks = read_u32(r)? as usize;
        if num_blocks > 1_000_000 {
            return Err(invalid_data("implausible qub num_blocks"));
        }
        let mut comp_blocks = Vec::with_capacity(num_blocks);
        for _ in 0..num_blocks {
            comp_blocks.push(read_zstd_block_raw(r)?);
        }

        let allocator = self.context.allocator;
        let decoded_blocks: Vec<std::io::Result<Vec<(TemplateData, TemplateRecord<'alloc>)>>> =
            comp_blocks
                .par_iter()
                .map(|(ulen, comp)| {
                    decode_qub_block(*ulen, comp, &idx_to_prog, &prog_to_idx, allocator)
                })
                .collect();

        self.templates.reserve(tlen);
        for blk in decoded_blocks {
            for (td, rec) in blk? {
                self.templates.insert(td, rec);
            }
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

fn encode_qub_block<'alloc>(
    chunk: &[(&TemplateData, &TemplateRecord<'alloc>)],
    prog_to_idx: &[u16],
) -> std::io::Result<(u32, Vec<u8>)> {
    use crate::cache_io::*;

    let mut block_pvs = 0usize;
    let mut meta = Vec::with_capacity(chunk.len() * 64);
    let mut ops = Vec::with_capacity(chunk.len() * 512);
    let mut dq_up = Vec::with_capacity(chunk.len() * 512);
    let mut new_dp = Vec::with_capacity(chunk.len() * 512);
    let mut new_dq = Vec::with_capacity(chunk.len() * 512);

    let mut op_byte = 0u8;
    let mut op_shift = 0u8;
    let mut push_op = |ops: &mut Vec<u8>, code: u8| {
        op_byte |= code << op_shift;
        op_shift += 2;
        if op_shift == 8 {
            ops.push(op_byte);
            op_byte = 0;
            op_shift = 0;
        }
    };

    let n_templates =
        u32::try_from(chunk.len()).map_err(|_| invalid_data("qub chunk len overflow"))?;
    put_varint(&mut meta, n_templates);

    for (td, rec) in chunk {
        meta.extend_from_slice(&td.effects.into_bits().to_le_bytes());
        meta.push(td.compressed_unreliable_quality);
        match rec.required_cp_for_max {
            None => meta.push(0),
            Some(v) => {
                meta.push(1);
                meta.extend_from_slice(&v.to_le_bytes());
            }
        }
        // Trim trailing None slots (lookup_slot treats out-of-bounds identically to None).
        let mut end = rec.slots.len();
        while end > 0 && rec.slots[end - 1].is_none() {
            end -= 1;
        }
        let slen = u32::try_from(end).map_err(|_| invalid_data("qub slots len overflow"))?;
        put_varint(&mut meta, slen);

        let mut prev: &[ParetoValue] = &[];
        for slot in &rec.slots[..end] {
            let Some(pf) = slot else {
                put_varint(&mut meta, 0);
                prev = &[];
                continue;
            };
            let cur = pf.as_slice();
            if cur == prev {
                put_varint(&mut meta, 1);
                continue;
            }
            block_pvs += cur.len();
            let tag = u32::try_from(cur.len())
                .and_then(|n| n.checked_add(1).ok_or_else(|| unreachable!()))
                .map_err(|_| invalid_data("qub pf len overflow"))?;
            put_varint(&mut meta, tag);

            let (mut i, mut j) = (0usize, 0usize);
            let mut last_p_idx = 0u16;
            let mut last_q = 0u16;
            while j < cur.len() {
                if i < prev.len() {
                    if prev[i].progress == cur[j].progress {
                        if prev[i].quality == cur[j].quality {
                            push_op(&mut ops, 0); // KEEP
                            last_p_idx = prog_to_idx[usize::from(cur[j].progress)];
                            last_q = cur[j].quality;
                            i += 1;
                            j += 1;
                        } else if cur[j].quality > prev[i].quality {
                            push_op(&mut ops, 2); // UPDATE_Q
                            put_u16_fast(&mut dq_up, cur[j].quality - prev[i].quality);
                            last_p_idx = prog_to_idx[usize::from(cur[j].progress)];
                            last_q = cur[j].quality;
                            i += 1;
                            j += 1;
                        } else {
                            // Defensive fallback if quality ever decreases at same progress: DROP then INSERT_NEW.
                            push_op(&mut ops, 1); // DROP
                            i += 1;
                        }
                    } else if prev[i].progress < cur[j].progress {
                        push_op(&mut ops, 1); // DROP
                        i += 1;
                    } else {
                        push_op(&mut ops, 3); // INSERT_NEW
                        let p_idx = prog_to_idx[usize::from(cur[j].progress)];
                        if j == 0 {
                            put_u16_fast(&mut new_dp, p_idx);
                            put_u16_fast(&mut new_dq, cur[j].quality);
                        } else {
                            put_u16_fast(&mut new_dp, p_idx - last_p_idx);
                            put_u16_fast(&mut new_dq, last_q - cur[j].quality);
                        }
                        last_p_idx = p_idx;
                        last_q = cur[j].quality;
                        j += 1;
                    }
                } else {
                    // Past end of prev: remaining cur points are implicitly INSERT_NEW.
                    let p_idx = prog_to_idx[usize::from(cur[j].progress)];
                    if j == 0 {
                        put_u16_fast(&mut new_dp, p_idx);
                        put_u16_fast(&mut new_dq, cur[j].quality);
                    } else {
                        put_u16_fast(&mut new_dp, p_idx - last_p_idx);
                        put_u16_fast(&mut new_dq, last_q - cur[j].quality);
                    }
                    last_p_idx = p_idx;
                    last_q = cur[j].quality;
                    j += 1;
                }
            }
            prev = cur;
        }
    }
    if op_shift > 0 {
        ops.push(op_byte);
    }

    let raw_len = 24 + meta.len() + ops.len() + dq_up.len() + new_dp.len() + new_dq.len();
    let mut raw = Vec::with_capacity(raw_len);
    let bp = u32::try_from(block_pvs).map_err(|_| invalid_data("qub block_pvs overflow"))?;
    raw.extend_from_slice(&bp.to_le_bytes());
    raw.extend_from_slice(
        &u32::try_from(meta.len())
            .map_err(|_| invalid_data("qub meta overflow"))?
            .to_le_bytes(),
    );
    raw.extend_from_slice(
        &u32::try_from(ops.len())
            .map_err(|_| invalid_data("qub ops overflow"))?
            .to_le_bytes(),
    );
    raw.extend_from_slice(
        &u32::try_from(dq_up.len())
            .map_err(|_| invalid_data("qub dq_up overflow"))?
            .to_le_bytes(),
    );
    raw.extend_from_slice(
        &u32::try_from(new_dp.len())
            .map_err(|_| invalid_data("qub new_dp overflow"))?
            .to_le_bytes(),
    );
    raw.extend_from_slice(
        &u32::try_from(new_dq.len())
            .map_err(|_| invalid_data("qub new_dq overflow"))?
            .to_le_bytes(),
    );
    raw.extend_from_slice(&meta);
    raw.extend_from_slice(&ops);
    raw.extend_from_slice(&dq_up);
    raw.extend_from_slice(&new_dp);
    raw.extend_from_slice(&new_dq);

    let ulen = u32::try_from(raw.len()).map_err(|_| invalid_data("qub raw block overflow"))?;
    let comp = zstd::bulk::compress(&raw, CACHE_ZSTD_LEVEL)?;
    Ok((ulen, comp))
}

fn decode_qub_block<'alloc>(
    ulen: usize,
    comp: &[u8],
    idx_to_prog: &[u16],
    prog_to_idx: &[u16],
    allocator: &'alloc BumpPool,
) -> std::io::Result<Vec<(TemplateData, TemplateRecord<'alloc>)>> {
    use crate::cache_io::*;

    let raw = zstd::bulk::decompress(comp, ulen)?;
    if raw.len() != ulen || raw.len() < 24 {
        return Err(invalid_data("qub block decompressed size mismatch"));
    }

    let mut hdr = 0usize;
    let block_pvs = get_u32_slice(&raw, &mut hdr)? as usize;
    let meta_len = get_u32_slice(&raw, &mut hdr)? as usize;
    let ops_len = get_u32_slice(&raw, &mut hdr)? as usize;
    let dq_up_len = get_u32_slice(&raw, &mut hdr)? as usize;
    let new_dp_len = get_u32_slice(&raw, &mut hdr)? as usize;
    let new_dq_len = get_u32_slice(&raw, &mut hdr)? as usize;

    let expected_end = 24usize
        .checked_add(meta_len)
        .and_then(|x| x.checked_add(ops_len))
        .and_then(|x| x.checked_add(dq_up_len))
        .and_then(|x| x.checked_add(new_dp_len))
        .and_then(|x| x.checked_add(new_dq_len))
        .ok_or_else(|| invalid_data("qub block section overflow"))?;
    if expected_end != raw.len() {
        return Err(invalid_data("qub block section length mismatch"));
    }
    if block_pvs > 50_000_000 {
        return Err(invalid_data("implausible qub block_pvs"));
    }

    let mut off = 24usize;
    let meta = &raw[off..off + meta_len];
    off += meta_len;
    let ops = &raw[off..off + ops_len];
    off += ops_len;
    let dq_up = &raw[off..off + dq_up_len];
    off += dq_up_len;
    let new_dp = &raw[off..off + new_dp_len];
    off += new_dp_len;
    let new_dq = &raw[off..off + new_dq_len];

    let mut m_pos = 0usize;
    let mut o_bit = 0usize;
    let mut u_pos = 0usize;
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

    type ParsedTemplate = (TemplateData, Option<u16>, Vec<Option<(usize, usize)>>);

    let n_templates = get_varint(meta, &mut m_pos)? as usize;
    let mut parsed: Vec<ParsedTemplate> = Vec::with_capacity(n_templates);

    for _ in 0..n_templates {
        let eff = Effects::from_bits(get_u64_slice(meta, &mut m_pos)?);
        let cuq = get_u8_slice(meta, &mut m_pos)?;
        let required_cp_for_max = match get_u8_slice(meta, &mut m_pos)? {
            0 => None,
            1 => Some(get_u16_slice(meta, &mut m_pos)?),
            _ => return Err(invalid_data("invalid required_cp_for_max tag")),
        };
        let slen = get_varint(meta, &mut m_pos)? as usize;
        if slen > 10_000 {
            return Err(invalid_data("implausible qub slots len"));
        }

        let mut slot_ranges: Vec<Option<(usize, usize)>> = Vec::with_capacity(slen);
        let mut prev_start = 0usize;
        let mut prev_len = 0usize;

        for _ in 0..slen {
            let tag = get_varint(meta, &mut m_pos)? as usize;
            if tag == 0 {
                prev_len = 0;
                slot_ranges.push(None);
                continue;
            }
            if tag == 1 {
                if prev_len == 0 {
                    return Err(invalid_data("qub same-as-prev tag with empty prev"));
                }
                slot_ranges.push(Some((prev_start, prev_len)));
                continue;
            }
            let cur_len = tag - 1;
            let start = cursor;
            let end = start
                .checked_add(cur_len)
                .ok_or_else(|| invalid_data("qub cursor overflow"))?;
            if end > slab_mut.len() {
                return Err(invalid_data("qub block slab underflow"));
            }

            let (before, after) = slab_mut.split_at_mut(start);
            let prev_slice = &before[prev_start..prev_start + prev_len];
            let cur_slice = &mut after[..cur_len];

            let (mut i, mut j) = (0usize, 0usize);
            let mut last_p = 0u16;
            let mut last_q = 0u16;
            while j < cur_len && i < prev_len {
                let byte_idx = o_bit >> 2;
                let Some(&ob) = ops.get(byte_idx) else {
                    return Err(invalid_data("qub ops stream underflow"));
                };
                let code = (ob >> ((o_bit & 3) * 2)) & 3;
                o_bit += 1;
                match code {
                    0 => {
                        let pv = prev_slice[i];
                        cur_slice[j] = pv;
                        last_p = pv.progress;
                        last_q = pv.quality;
                        i += 1;
                        j += 1;
                    }
                    1 => {
                        i += 1;
                    }
                    2 => {
                        let pv = prev_slice[i];
                        let d = get_u16_fast(dq_up, &mut u_pos)?;
                        let q = pv
                            .quality
                            .checked_add(d)
                            .ok_or_else(|| invalid_data("qub quality add overflow"))?;
                        cur_slice[j] = ParetoValue::new(pv.progress, q);
                        last_p = pv.progress;
                        last_q = q;
                        i += 1;
                        j += 1;
                    }
                    _ => {
                        let dp = get_u16_fast(new_dp, &mut p_pos)?;
                        let dq = get_u16_fast(new_dq, &mut q_pos)?;
                        let (p_idx, q) = if j == 0 {
                            (dp, dq)
                        } else {
                            let base_idx = *prog_to_idx
                                .get(usize::from(last_p))
                                .ok_or_else(|| invalid_data("qub last_p out of range"))?;
                            let pi = base_idx
                                .checked_add(dp)
                                .ok_or_else(|| invalid_data("qub p_idx overflow"))?;
                            let qv = last_q
                                .checked_sub(dq)
                                .ok_or_else(|| invalid_data("qub quality sub underflow"))?;
                            (pi, qv)
                        };
                        let &p = idx_to_prog
                            .get(usize::from(p_idx))
                            .ok_or_else(|| invalid_data("qub p_idx out of bounds"))?;
                        cur_slice[j] = ParetoValue::new(p, q);
                        last_p = p;
                        last_q = q;
                        j += 1;
                    }
                }
            }
            if j < cur_len {
                let mut last_p_idx = if j == 0 {
                    0u16
                } else {
                    *prog_to_idx
                        .get(usize::from(last_p))
                        .ok_or_else(|| invalid_data("qub last_p out of range"))?
                };
                while j < cur_len {
                    let dp = get_u16_fast(new_dp, &mut p_pos)?;
                    let dq = get_u16_fast(new_dq, &mut q_pos)?;
                    let (p_idx, q) = if j == 0 {
                        (dp, dq)
                    } else {
                        let pi = last_p_idx
                            .checked_add(dp)
                            .ok_or_else(|| invalid_data("qub p_idx overflow"))?;
                        let qv = last_q
                            .checked_sub(dq)
                            .ok_or_else(|| invalid_data("qub quality sub underflow"))?;
                        (pi, qv)
                    };
                    let &p = idx_to_prog
                        .get(usize::from(p_idx))
                        .ok_or_else(|| invalid_data("qub p_idx out of bounds"))?;
                    cur_slice[j] = ParetoValue::new(p, q);
                    last_p_idx = p_idx;
                    last_q = q;
                    j += 1;
                }
            }
            prev_start = start;
            prev_len = cur_len;
            cursor = end;
            slot_ranges.push(Some((start, cur_len)));
        }

        parsed.push((TemplateData::new(eff, cuq), required_cp_for_max, slot_ranges));
    }

    let slab: &'alloc [ParetoValue] = &*slab_mut;
    let mut out = Vec::with_capacity(parsed.len());
    for (td, required_cp_for_max, slot_ranges) in parsed {
        let mut slots = Vec::with_capacity(slot_ranges.len());
        for range in slot_ranges {
            match range {
                None => slots.push(None),
                Some((start, len)) => {
                    let slice: &'alloc ParetoFront = slab[start..start + len]
                        .try_into()
                        .map_err(|_| invalid_data("empty pareto front in qub cache"))?;
                    slots.push(Some(slice));
                }
            }
        }
        out.push((
            td,
            TemplateRecord {
                slots,
                required_cp_for_max,
            },
        ));
    }
    Ok(out)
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
