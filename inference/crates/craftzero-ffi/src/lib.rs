#![allow(clippy::missing_safety_doc)]

use std::ffi::{c_char, c_void};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Instant;

use craftzero_core::{CoreFinishSolver, FinishKey};
use raphael_sim::{
    Action, ActionError, ActionMask, Combo, Condition, Effects, HeartAndSoul, ImmaculateMend,
    Manipulation, MasterMend, QuickInnovation, Settings, SimulationState, SpecialQualityState,
    TrainedPerfection,
};
use raphael_solver::{
    PersistentSolver, SearchScore, SolveOptions, SolverException, SolverSettings,
};
use rayon::ThreadPool;
use rustc_hash::FxHashMap;

static THREAD_POOL_CACHE: OnceLock<Mutex<FxHashMap<usize, Arc<ThreadPool>>>> = OnceLock::new();

fn get_thread_pool(num_threads: usize) -> Result<Option<Arc<ThreadPool>>, String> {
    if num_threads == 0 {
        return Ok(None);
    }
    let cache = THREAD_POOL_CACHE.get_or_init(|| Mutex::new(FxHashMap::default()));
    let mut map = cache
        .lock()
        .map_err(|_| "ThreadPool cache mutex poisoned".to_string())?;
    if let Some(pool) = map.get(&num_threads) {
        return Ok(Some(Arc::clone(pool)));
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build()
        .map_err(|e| format!("Failed to build Rayon ThreadPool ({num_threads} threads): {e}"))?;
    let arc = Arc::new(pool);
    map.insert(num_threads, Arc::clone(&arc));
    Ok(Some(arc))
}

fn with_pool<F, R>(pool: Option<&Arc<ThreadPool>>, f: F) -> R
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    match pool {
        Some(p) => p.install(f),
        None => f(),
    }
}

pub struct SolverHandle {
    solver: RwLock<PersistentSolver>,
    thread_pool: Option<Arc<ThreadPool>>,
    last_error: Mutex<String>,
}

impl SolverHandle {
    fn set_error(&self, msg: impl Into<String>) {
        if let Ok(mut guard) = self.last_error.lock() {
            *guard = msg.into();
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SolverConfigC {
    pub max_cp: u16,
    pub max_durability: u16,
    pub max_progress: u16,
    pub target_quality: u16,
    pub base_progress: u16,
    pub base_quality: u16,
    pub extra_cp_headroom: u16,
    pub job_level: u8,
    pub allow_manipulation: u8,
    pub allow_trained_eye: u8,
    pub allow_heart_and_soul: u8,
    pub allow_quick_innovation: u8,
    pub is_expert: u8,
    pub adversarial: u8,
    pub backload_progress: u8,
    pub allow_non_max_quality: u8,
    pub stellar_steady_hand_charges: u8,
    pub num_threads: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MidstateInputC {
    pub progress: u16,
    pub quality: u16,
    pub unreliable_quality: u16,
    pub durability: u16,
    pub cp: u16,
    pub inner_quiet: u8,
    pub muscle_memory: u8,
    pub waste_not: u8,
    pub veneration: u8,
    pub innovation: u8,
    pub great_strides: u8,
    pub manipulation: u8,
    pub stellar_steady_hand: u8,
    pub stellar_steady_hand_charges: u8,
    pub tp_active: u8,
    pub tp_available: u8,
    pub hs_active: u8,
    pub hs_available: u8,
    pub qi_available: u8,
    pub expedience: u8,
    pub combo: u8,
    pub adversarial_guard: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SolveOptionsC {
    pub min_quality: u16,
    pub max_steps: u8,
    pub max_duration: u8,
    pub strict_better: u8,
    pub allow_non_max_quality_override: i8,
    pub max_nodes: u64,
    pub timeout_ms: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SolveResultC {
    pub status: i32,
    pub optimal: u8,
    pub action_len: u16,
    pub final_quality: u16,
    pub capped_quality: u16,
    pub steps: u16,
    pub duration: u16,
    pub solve_us: u64,
    pub inserted_nodes: u64,
    pub processed_nodes: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct HandleStatsC {
    pub finish_states: u64,
    pub finish_values: u64,
    pub qub_states_main: u64,
    pub qub_states_shards: u64,
    pub qub_values: u64,
    pub slb_states: u64,
    pub slb_values: u64,
    pub precompute_finish_us: u64,
    pub precompute_qub_us: u64,
    pub precompute_slb_us: u64,
    pub precompute_total_us: u64,
    pub durability_cost: u16,
    pub precomputed_max_cp: u16,
}

fn raphael_action_to_craftzero(action: Action) -> u8 {
    match action {
        Action::BasicSynthesis => 0,
        Action::CarefulSynthesis => 1,
        Action::RapidSynthesis => 2,
        Action::Groundwork => 3,
        Action::PrudentSynthesis => 4,
        Action::IntensiveSynthesis => 5,
        Action::BasicTouch => 6,
        Action::StandardTouch => 7,
        Action::AdvancedTouch => 8,
        Action::HastyTouch => 9,
        Action::DaringTouch => 10,
        Action::ByregotsBlessing => 11,
        Action::PreciseTouch => 12,
        Action::PrudentTouch => 13,
        Action::PreparatoryTouch => 14,
        Action::TrainedFinesse => 15,
        Action::RefinedTouch => 16,
        Action::DelicateSynthesis => 17,
        Action::MuscleMemory => 18,
        Action::Reflect => 19,
        Action::MasterMend => 20,
        Action::ImmaculateMend => 21,
        Action::Manipulation => 22,
        Action::TricksOfTheTrade => 23,
        Action::WasteNot => 24,
        Action::WasteNot2 => 25,
        Action::Veneration => 26,
        Action::Innovation => 27,
        Action::GreatStrides => 28,
        Action::TrainedPerfection => 30,
        Action::Observe => 31,
        Action::HeartAndSoul => 32,
        Action::QuickInnovation => 34,
        Action::StellarSteadyHand => 35,
        Action::TrainedEye => 36,
    }
}

fn craftzero_action_to_raphael(action_id: u8) -> Option<Action> {
    match action_id {
        0 => Some(Action::BasicSynthesis),
        1 => Some(Action::CarefulSynthesis),
        2 => Some(Action::RapidSynthesis),
        3 => Some(Action::Groundwork),
        4 => Some(Action::PrudentSynthesis),
        5 => Some(Action::IntensiveSynthesis),
        6 => Some(Action::BasicTouch),
        7 => Some(Action::StandardTouch),
        8 => Some(Action::AdvancedTouch),
        9 => Some(Action::HastyTouch),
        10 => Some(Action::DaringTouch),
        11 => Some(Action::ByregotsBlessing),
        12 => Some(Action::PreciseTouch),
        13 => Some(Action::PrudentTouch),
        14 => Some(Action::PreparatoryTouch),
        15 => Some(Action::TrainedFinesse),
        16 => Some(Action::RefinedTouch),
        17 => Some(Action::DelicateSynthesis),
        18 => Some(Action::MuscleMemory),
        19 => Some(Action::Reflect),
        20 => Some(Action::MasterMend),
        21 => Some(Action::ImmaculateMend),
        22 => Some(Action::Manipulation),
        23 => Some(Action::TricksOfTheTrade),
        24 => Some(Action::WasteNot),
        25 => Some(Action::WasteNot2),
        26 => Some(Action::Veneration),
        27 => Some(Action::Innovation),
        28 => Some(Action::GreatStrides),
        30 => Some(Action::TrainedPerfection),
        31 => Some(Action::Observe),
        32 => Some(Action::HeartAndSoul),
        34 => Some(Action::QuickInnovation),
        35 => Some(Action::StellarSteadyHand),
        36 => Some(Action::TrainedEye),
        _ => None,
    }
}

fn compute_auto_headroom(sim: &Settings) -> u16 {
    if !sim.is_action_allowed::<Manipulation>() {
        return 0;
    }
    let mut cost = 100u16;
    let max_dur_steps = (sim.max_durability / 5).saturating_sub(1).max(1);
    if sim.is_action_allowed::<MasterMend>() {
        cost = cost.min(MasterMend::CP_COST / max_dur_steps.min(6));
    }
    cost = cost.min(Manipulation::CP_COST / 8);
    if sim.is_action_allowed::<ImmaculateMend>() {
        cost = cost.min(ImmaculateMend::CP_COST / max_dur_steps);
    }
    (10u16.saturating_mul(cost)).next_multiple_of(2)
}

fn build_solver_settings(cfg: &SolverConfigC) -> Result<(SolverSettings, u16), String> {
    if cfg.max_durability == 0 || cfg.max_progress == 0 {
        return Err("max_durability and max_progress must be positive".to_string());
    }
    if cfg.is_expert != 0 && cfg.adversarial != 0 {
        return Err("adversarial=true is forbidden for expert recipes".to_string());
    }
    if cfg.is_expert != 0 && cfg.allow_trained_eye != 0 {
        return Err("TrainedEye is forbidden for expert recipes".to_string());
    }
    let mut allowed = ActionMask::all();
    if cfg.allow_manipulation == 0 {
        allowed = allowed.remove(Action::Manipulation);
    }
    if cfg.allow_trained_eye == 0 {
        allowed = allowed.remove(Action::TrainedEye);
    }
    if cfg.allow_heart_and_soul == 0 {
        allowed = allowed.remove(Action::HeartAndSoul);
    }
    if cfg.allow_quick_innovation == 0 {
        allowed = allowed.remove(Action::QuickInnovation);
    }
    let sim = Settings {
        max_cp: cfg.max_cp,
        max_durability: cfg.max_durability,
        max_progress: cfg.max_progress,
        max_quality: cfg.target_quality,
        base_progress: cfg.base_progress,
        base_quality: cfg.base_quality,
        job_level: cfg.job_level,
        allowed_actions: allowed,
        adversarial: cfg.adversarial != 0,
        backload_progress: cfg.backload_progress != 0,
        stellar_steady_hand_charges: cfg.stellar_steady_hand_charges,
    };
    let headroom = if cfg.extra_cp_headroom == u16::MAX {
        compute_auto_headroom(&sim)
    } else {
        cfg.extra_cp_headroom
    };
    Ok((
        SolverSettings {
            simulator_settings: sim,
            allow_non_max_quality_solutions: cfg.allow_non_max_quality != 0,
        },
        headroom,
    ))
}

fn map_midstate(settings: &SolverSettings, inp: &MidstateInputC) -> SimulationState {
    let sim = &settings.simulator_settings;
    let combo = match inp.combo {
        1 => Combo::BasicTouch,
        2 => Combo::StandardTouch,
        3 => Combo::SynthesisBegin,
        _ => Combo::None,
    };
    let tp_available = inp.tp_available != 0 && sim.is_action_allowed::<TrainedPerfection>();
    let hs_active = inp.hs_active != 0 && sim.is_action_allowed::<HeartAndSoul>();
    let hs_available =
        !hs_active && inp.hs_available != 0 && sim.is_action_allowed::<HeartAndSoul>();
    let qi_available = inp.qi_available != 0 && sim.is_action_allowed::<QuickInnovation>();
    let special_quality_state = if sim.backload_progress && inp.progress > 0 {
        SpecialQualityState::Forbidden
    } else if sim.adversarial {
        match inp.adversarial_guard {
            0 => SpecialQualityState::Normal,
            1 => SpecialQualityState::AdversarialGuard,
            _ => SpecialQualityState::AdversarialGuard2,
        }
    } else {
        SpecialQualityState::Normal
    };
    let mut eff = Effects::new()
        .with_inner_quiet(inp.inner_quiet.min(10))
        .with_muscle_memory(inp.muscle_memory.min(7))
        .with_waste_not(inp.waste_not.min(15))
        .with_veneration(inp.veneration.min(7))
        .with_innovation(inp.innovation.min(7))
        .with_great_strides(inp.great_strides.min(7))
        .with_manipulation(inp.manipulation.min(15))
        .with_stellar_steady_hand(inp.stellar_steady_hand.min(7))
        .with_stellar_steady_hand_charges(inp.stellar_steady_hand_charges)
        .with_trained_perfection_active(inp.tp_active != 0)
        .with_trained_perfection_available(tp_available)
        .with_heart_and_soul_active(hs_active)
        .with_heart_and_soul_available(hs_available)
        .with_quick_innovation_available(qi_available)
        .with_expedience(inp.expedience != 0)
        .with_special_quality_state(special_quality_state)
        .with_combo(combo);
    if sim.backload_progress && inp.progress > 0 {
        eff = eff.strip_quality_effects();
    }
    SimulationState {
        cp: inp.cp,
        durability: inp.durability,
        progress: inp.progress,
        quality: inp.quality,
        unreliable_quality: if sim.adversarial {
            inp.unreliable_quality
        } else {
            0
        },
        effects: eff,
    }
}

fn map_solve_options(opts: &SolveOptionsC) -> SolveOptions {
    let min_accepted_score =
        if opts.min_quality == 0 && opts.max_steps == u8::MAX && opts.max_duration == u8::MAX {
            SearchScore::MIN
        } else if opts.strict_better != 0 {
            SearchScore {
                quality_upper_bound: opts.min_quality,
                steps_lower_bound: opts.max_steps,
                duration_lower_bound: opts.max_duration,
                current_steps: 0,
                current_duration: 0,
            }
        } else {
            SearchScore {
                quality_upper_bound: opts.min_quality,
                steps_lower_bound: opts.max_steps,
                duration_lower_bound: opts.max_duration,
                current_steps: u8::MAX,
                current_duration: u8::MAX,
            }
        };
    let allow_non_max_quality_override = match opts.allow_non_max_quality_override {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    };
    SolveOptions {
        min_accepted_score,
        allow_non_max_quality_override,
        max_nodes: opts.max_nodes,
        timeout_ms: opts.timeout_ms,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cz_solver_create(config: *const SolverConfigC) -> *mut c_void {
    if config.is_null() {
        return std::ptr::null_mut();
    }
    let cfg = unsafe { *config };
    let Ok((solver_settings, headroom)) = build_solver_settings(&cfg) else {
        return std::ptr::null_mut();
    };
    let Ok(pool) = get_thread_pool(usize::from(cfg.num_threads)) else {
        return std::ptr::null_mut();
    };
    let created = with_pool(pool.as_ref(), || {
        PersistentSolver::create(solver_settings, headroom, true)
    });
    match created {
        Ok(solver) => Box::into_raw(Box::new(SolverHandle {
            solver: RwLock::new(solver),
            thread_pool: pool,
            last_error: Mutex::new(String::new()),
        }))
        .cast::<c_void>(),
        Err(_) => std::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cz_solver_free(ptr: *mut c_void) {
    if !ptr.is_null() {
        unsafe {
            drop(Box::from_raw(ptr.cast::<SolverHandle>()));
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cz_solver_stats(ptr: *const c_void, out_stats: *mut HandleStatsC) -> i32 {
    if ptr.is_null() || out_stats.is_null() {
        return -1;
    }
    let handle = unsafe { &*ptr.cast::<SolverHandle>() };
    let Ok(guard) = handle.solver.read() else {
        return -2;
    };
    let st = guard.stats();
    unsafe {
        *out_stats = HandleStatsC {
            finish_states: st.finish_solver_stats.states as u64,
            finish_values: st.finish_solver_stats.values as u64,
            qub_states_main: st.quality_ub_stats.states_on_main as u64,
            qub_states_shards: st.quality_ub_stats.states_on_shards as u64,
            qub_values: st.quality_ub_stats.values as u64,
            slb_states: st.step_lb_stats.states as u64,
            slb_values: st.step_lb_stats.values as u64,
            precompute_finish_us: st.precompute_finish_us,
            precompute_qub_us: st.precompute_qub_us,
            precompute_slb_us: st.precompute_slb_us,
            precompute_total_us: st.precompute_total_us,
            durability_cost: st.durability_cost,
            precomputed_max_cp: st.precomputed_max_cp,
        };
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cz_solver_last_error(
    ptr: *const c_void,
    out_buf: *mut c_char,
    buf_cap: usize,
) -> usize {
    if ptr.is_null() || out_buf.is_null() || buf_cap == 0 {
        return 0;
    }
    let handle = unsafe { &*ptr.cast::<SolverHandle>() };
    let msg = handle
        .last_error
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    let bytes = msg.as_bytes();
    let copy_len = bytes.len().min(buf_cap - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf.cast::<u8>(), copy_len);
        *out_buf.add(copy_len) = 0;
    }
    copy_len
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cz_solver_can_finish(
    ptr: *const c_void,
    input: *const MidstateInputC,
) -> i32 {
    if ptr.is_null() || input.is_null() {
        return -1;
    }
    let handle = unsafe { &*ptr.cast::<SolverHandle>() };
    let inp = unsafe { *input };
    {
        let Ok(guard) = handle.solver.read() else {
            return -2;
        };
        let state = map_midstate(guard.settings(), &inp);
        if let Some(ans) = guard.can_finish_readonly(&state) {
            return i32::from(ans);
        }
    }
    let Ok(mut guard) = handle.solver.write() else {
        return -2;
    };
    let state = map_midstate(guard.settings(), &inp);
    match guard.can_finish(&state) {
        Ok(ans) => i32::from(ans),
        Err(err) => {
            handle.set_error(format!("{err:?}"));
            -3
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cz_solver_quality_ub(
    ptr: *const c_void,
    input: *const MidstateInputC,
    out_ub: *mut u16,
) -> i32 {
    if ptr.is_null() || input.is_null() || out_ub.is_null() {
        return -1;
    }
    let handle = unsafe { &*ptr.cast::<SolverHandle>() };
    let inp = unsafe { *input };
    {
        let Ok(guard) = handle.solver.read() else {
            return -2;
        };
        let state = map_midstate(guard.settings(), &inp);
        if let Some(ub) = guard.quality_upper_bound_readonly(state) {
            unsafe {
                *out_ub = ub;
            }
            return 0;
        }
    }
    let Ok(mut guard) = handle.solver.write() else {
        return -2;
    };
    let solver: &mut PersistentSolver = &mut guard;
    let state = map_midstate(solver.settings(), &inp);
    match with_pool(handle.thread_pool.as_ref(), || solver.quality_upper_bound(state)) {
        Ok(ub) => {
            unsafe {
                *out_ub = ub;
            }
            0
        }
        Err(err) => {
            handle.set_error(format!("{err:?}"));
            -3
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cz_solver_step_lb(
    ptr: *const c_void,
    input: *const MidstateInputC,
    allow_extend: u8,
    out_lb: *mut u8,
) -> i32 {
    if ptr.is_null() || input.is_null() || out_lb.is_null() {
        return -1;
    }
    let handle = unsafe { &*ptr.cast::<SolverHandle>() };
    let inp = unsafe { *input };
    if allow_extend == 0 {
        let Ok(guard) = handle.solver.read() else {
            return -2;
        };
        let state = map_midstate(guard.settings(), &inp);
        match guard.step_lower_bound_readonly(state) {
            Ok(lb) => {
                unsafe {
                    *out_lb = lb;
                }
                0
            }
            Err(err) => {
                handle.set_error(format!("{err:?}"));
                -3
            }
        }
    } else {
        let Ok(mut guard) = handle.solver.write() else {
            return -2;
        };
        let solver: &mut PersistentSolver = &mut guard;
        let state = map_midstate(solver.settings(), &inp);
        match with_pool(handle.thread_pool.as_ref(), || solver.step_lower_bound_exact(state)) {
            Ok(lb) => {
                unsafe {
                    *out_lb = lb;
                }
                0
            }
            Err(err) => {
                handle.set_error(format!("{err:?}"));
                -3
            }
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cz_solver_solve_from(
    ptr: *const c_void,
    input: *const MidstateInputC,
    options: *const SolveOptionsC,
    out_actions: *mut u8,
    actions_cap: usize,
    out_result: *mut SolveResultC,
) -> i32 {
    if ptr.is_null() || input.is_null() || out_result.is_null() {
        return -1;
    }
    let handle = unsafe { &*ptr.cast::<SolverHandle>() };
    let inp = unsafe { *input };
    let opts = if options.is_null() {
        SolveOptions::default()
    } else {
        map_solve_options(unsafe { &*options })
    };
    let Ok(mut guard) = handle.solver.write() else {
        return -2;
    };
    let solver: &mut PersistentSolver = &mut guard;
    let state = map_midstate(solver.settings(), &inp);
    let t0 = Instant::now();
    let res = with_pool(handle.thread_pool.as_ref(), || solver.solve_from(state, opts));
    let elapsed_us = t0.elapsed().as_micros() as u64;
    match res {
        Ok(outcome) => {
            if outcome.actions.len() > actions_cap
                || (out_actions.is_null() && !outcome.actions.is_empty())
            {
                handle.set_error("Action output buffer too small");
                unsafe {
                    *out_result = SolveResultC {
                        status: -4,
                        optimal: u8::from(outcome.optimal),
                        action_len: u16::try_from(outcome.actions.len()).unwrap_or(u16::MAX),
                        final_quality: outcome.final_quality,
                        capped_quality: outcome.capped_quality,
                        steps: outcome.steps,
                        duration: outcome.duration,
                        solve_us: elapsed_us,
                        inserted_nodes: outcome.stats.inserted_nodes as u64,
                        processed_nodes: outcome.stats.processed_nodes as u64,
                    };
                }
                return -4;
            }
            if !out_actions.is_null() {
                for (idx, &act) in outcome.actions.iter().enumerate() {
                    unsafe {
                        *out_actions.add(idx) = raphael_action_to_craftzero(act);
                    }
                }
            }
            unsafe {
                *out_result = SolveResultC {
                    status: 0,
                    optimal: u8::from(outcome.optimal),
                    action_len: u16::try_from(outcome.actions.len()).unwrap_or(u16::MAX),
                    final_quality: outcome.final_quality,
                    capped_quality: outcome.capped_quality,
                    steps: outcome.steps,
                    duration: outcome.duration,
                    solve_us: elapsed_us,
                    inserted_nodes: outcome.stats.inserted_nodes as u64,
                    processed_nodes: outcome.stats.processed_nodes as u64,
                };
            }
            0
        }
        Err(SolverException::NoSolution) => {
            unsafe {
                *out_result = SolveResultC {
                    status: 1,
                    solve_us: elapsed_us,
                    ..SolveResultC::default()
                };
            }
            1
        }
        Err(SolverException::Interrupted) => {
            unsafe {
                *out_result = SolveResultC {
                    status: 2,
                    solve_us: elapsed_us,
                    ..SolveResultC::default()
                };
            }
            2
        }
        Err(err) => {
            handle.set_error(format!("{err:?}"));
            unsafe {
                *out_result = SolveResultC {
                    status: -3,
                    solve_us: elapsed_us,
                    ..SolveResultC::default()
                };
            }
            -3
        }
    }
}

// Re-export finish_solver_* C-ABI backed by craftzero-core::CoreFinishSolver
#[unsafe(no_mangle)]
pub extern "C" fn finish_solver_new(
    max_cp: u16,
    max_durability: u16,
    max_progress: u16,
    base_progress: u16,
    job_level: u8,
    ssh_charges: u8,
) -> *mut CoreFinishSolver {
    finish_solver_new_v2(
        max_cp,
        max_durability,
        max_progress,
        base_progress,
        job_level,
        ssh_charges,
        1,
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn finish_solver_new_v2(
    max_cp: u16,
    max_durability: u16,
    max_progress: u16,
    base_progress: u16,
    job_level: u8,
    ssh_charges: u8,
    allow_manipulation: u8,
) -> *mut CoreFinishSolver {
    Box::into_raw(Box::new(CoreFinishSolver::new_with_manipulation(
        max_cp,
        max_durability,
        max_progress,
        base_progress,
        job_level,
        ssh_charges,
        allow_manipulation != 0,
    )))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn finish_solver_free(ptr: *mut CoreFinishSolver) {
    if !ptr.is_null() {
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn finish_solver_can_reach(
    ptr: *mut CoreFinishSolver,
    durability: u16,
    cp: u16,
    needed_progress: u16,
    muscle_memory: u8,
    waste_not: u8,
    veneration: u8,
    manipulation: u8,
    stellar_steady_hand: u8,
    tp_active: u8,
    tp_used: u8,
    ssh_charges: u8,
    is_step_zero: u8,
    steps_left: u8,
) -> u8 {
    unsafe {
        finish_solver_can_reach_v2(
            ptr,
            durability,
            cp,
            needed_progress,
            muscle_memory,
            waste_not,
            veneration,
            manipulation,
            stellar_steady_hand,
            tp_active,
            tp_used,
            ssh_charges,
            is_step_zero,
            u32::from(steps_left),
            0,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn finish_solver_can_reach_v2(
    ptr: *mut CoreFinishSolver,
    durability: u16,
    cp: u16,
    needed_progress: u16,
    muscle_memory: u8,
    waste_not: u8,
    veneration: u8,
    manipulation: u8,
    stellar_steady_hand: u8,
    tp_active: u8,
    tp_used: u8,
    ssh_charges: u8,
    is_step_zero: u8,
    steps_left: u32,
    intensive: u8,
) -> u8 {
    if ptr.is_null() {
        return 0;
    }
    let solver = unsafe { &mut *ptr };
    let key = FinishKey {
        dur: i32::from(durability),
        cp: i32::from(cp),
        muscle_memory,
        waste_not,
        veneration,
        manipulation,
        stellar_steady_hand,
        tp_active: tp_active != 0,
        tp_used: tp_used != 0,
        ssh_charges,
        step0: is_step_zero != 0,
    };
    u8::from(solver.can_reach_key(key, needed_progress, steps_left, intensive != 0))
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RaphaelSimStateC {
    pub progress: u16,
    pub quality: u16,
    pub durability: u16,
    pub cp: u16,
    pub inner_quiet: u8,
    pub muscle_memory: u8,
    pub waste_not: u8,
    pub veneration: u8,
    pub innovation: u8,
    pub great_strides: u8,
    pub manipulation: u8,
    pub stellar_steady_hand: u8,
    pub stellar_steady_hand_charges: u8,
    pub tp_active: u8,
    pub tp_available: u8,
    pub hs_active: u8,
    pub hs_available: u8,
    pub qi_available: u8,
    pub expedience: u8,
    pub combo: u8,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn raphael_sim_step(
    max_cp: u16,
    max_durability: u16,
    max_progress: u16,
    max_quality: u16,
    base_progress: u16,
    base_quality: u16,
    job_level: u8,
    allow_specialist: u8,
    allow_trained_eye: u8,
    action_id: u8,
    condition_id: u8,
    in_state: *const RaphaelSimStateC,
    out_state: *mut RaphaelSimStateC,
) -> i32 {
    if in_state.is_null() || out_state.is_null() {
        return -1;
    }
    let Some(rs_action) = craftzero_action_to_raphael(action_id) else {
        return -1;
    };
    let rs_cond = match condition_id {
        0 => Condition::Normal,
        1 => Condition::Good,
        2 => Condition::Excellent,
        3 => Condition::Poor,
        _ => return -1,
    };
    let st_in = unsafe { *in_state };
    let mut allowed = ActionMask::all();
    if allow_specialist == 0 {
        allowed = allowed
            .remove(Action::HeartAndSoul)
            .remove(Action::QuickInnovation);
    }
    if allow_trained_eye == 0 {
        allowed = allowed.remove(Action::TrainedEye);
    }
    let settings = Settings {
        max_cp,
        max_durability,
        max_progress,
        max_quality,
        base_progress,
        base_quality,
        job_level,
        allowed_actions: allowed,
        adversarial: false,
        backload_progress: false,
        stellar_steady_hand_charges: st_in.stellar_steady_hand_charges,
    };
    let combo = match st_in.combo {
        1 => Combo::BasicTouch,
        2 => Combo::StandardTouch,
        3 => Combo::SynthesisBegin,
        _ => Combo::None,
    };
    let effects = Effects::new()
        .with_inner_quiet(st_in.inner_quiet.min(10))
        .with_muscle_memory(st_in.muscle_memory.min(7))
        .with_waste_not(st_in.waste_not.min(15))
        .with_veneration(st_in.veneration.min(7))
        .with_innovation(st_in.innovation.min(7))
        .with_great_strides(st_in.great_strides.min(3))
        .with_manipulation(st_in.manipulation.min(15))
        .with_stellar_steady_hand(st_in.stellar_steady_hand.min(3))
        .with_stellar_steady_hand_charges(st_in.stellar_steady_hand_charges)
        .with_trained_perfection_active(st_in.tp_active != 0)
        .with_trained_perfection_available(st_in.tp_available != 0)
        .with_heart_and_soul_active(st_in.hs_active != 0)
        .with_heart_and_soul_available(st_in.hs_available != 0)
        .with_quick_innovation_available(st_in.qi_available != 0)
        .with_expedience(st_in.expedience != 0)
        .with_special_quality_state(SpecialQualityState::Normal)
        .with_combo(combo);
    let sim_state = SimulationState {
        cp: st_in.cp,
        durability: st_in.durability,
        progress: st_in.progress,
        quality: st_in.quality,
        unreliable_quality: 0,
        effects,
    };
    match sim_state.use_action(rs_action, rs_cond, &settings) {
        Ok(ns) => {
            let combo_out = match ns.effects.combo() {
                Combo::None => 0,
                Combo::BasicTouch => 1,
                Combo::StandardTouch => 2,
                Combo::SynthesisBegin => 3,
            };
            unsafe {
                *out_state = RaphaelSimStateC {
                    progress: ns.progress,
                    quality: ns.quality,
                    durability: ns.durability,
                    cp: ns.cp,
                    inner_quiet: ns.effects.inner_quiet(),
                    muscle_memory: ns.effects.muscle_memory(),
                    waste_not: ns.effects.waste_not(),
                    veneration: ns.effects.veneration(),
                    innovation: ns.effects.innovation(),
                    great_strides: ns.effects.great_strides(),
                    manipulation: ns.effects.manipulation(),
                    stellar_steady_hand: ns.effects.stellar_steady_hand(),
                    stellar_steady_hand_charges: ns.effects.stellar_steady_hand_charges(),
                    tp_active: u8::from(ns.effects.trained_perfection_active()),
                    tp_available: u8::from(ns.effects.trained_perfection_available()),
                    hs_active: u8::from(ns.effects.heart_and_soul_active()),
                    hs_available: u8::from(ns.effects.heart_and_soul_available()),
                    qi_available: u8::from(ns.effects.quick_innovation_available()),
                    expedience: u8::from(ns.effects.expedience()),
                    combo: combo_out,
                };
            }
            0
        }
        Err(err) => match err {
            ActionError::Disabled => 1,
            ActionError::StateIsFinal => 2,
            ActionError::InsufficientLevels => 3,
            ActionError::InsufficientCP => 4,
            ActionError::UnreliableAction => 5,
            ActionError::NoRemainingUses => 6,
            ActionError::QualityAfterProgress => 7,
            ActionError::ComboRequirementNotMet => 8,
            ActionError::SpecialConditionNotMet => 9,
            _ => 10,
        },
    }
}
