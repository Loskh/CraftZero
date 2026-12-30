use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Instant, SystemTime};

use raphael_sim::{
    Action as RAction, ActionMask, Combo, Effects, HeartAndSoul, ImmaculateMend, Manipulation,
    MasterMend, QuickInnovation, Settings, SimulationState, SpecialQualityState, TrainedPerfection,
};
use raphael_solver::{
    PersistentSolver, SearchScore, SolveOptions as RSolveOptions, SolverException, SolverSettings,
};
use rayon::ThreadPool;
use rustc_hash::{FxHashMap, FxHashSet};
use sha2::{Digest, Sha256};

use crate::constants::{Action, ComboState, Condition};
use crate::encoder::O1LookupMetrics;
use crate::finish_solver::FinishSolver;
use crate::recipe::{RecipeSpec, SimContext};
use crate::rules::{
    apply_action_outcome, is_action_legal, preview_progress_gain, preview_quality_gain,
};
use crate::state::SimState;

const HEADROOM_AUTO: u16 = 0xFFFF;
const DEFAULT_METRICS_CACHE_CAP: usize = 65_536;

const HS_CONSUMERS: [Action; 3] = [
    Action::PreciseTouch,
    Action::IntensiveSynthesis,
    Action::TricksOfTheTrade,
];

const FA_WAIT_OR_PROGRESS_ACTIONS: [Action; 15] = [
    Action::BasicSynthesis,
    Action::CarefulSynthesis,
    Action::Groundwork,
    Action::PrudentSynthesis,
    Action::IntensiveSynthesis,
    Action::DelicateSynthesis,
    Action::RapidSynthesis,
    Action::Observe,
    Action::Veneration,
    Action::MastersMend,
    Action::ImmaculateMend,
    Action::Manipulation,
    Action::WasteNot,
    Action::WasteNot2,
    Action::TrainedPerfection,
];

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
        .map_err(|e| format!("Failed to build Rayon ThreadPool ({num_threads}): {e}"))?;
    let arc = Arc::new(pool);
    map.insert(num_threads, Arc::clone(&arc));
    Ok(Some(arc))
}

fn with_pool<F, R>(pool: &Option<Arc<ThreadPool>>, f: F) -> R
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    match pool {
        Some(p) => p.install(f),
        None => f(),
    }
}

#[inline]
#[must_use]
pub const fn supports_adversarial(recipe: &RecipeSpec) -> bool {
    (!recipe.is_expert)
        && (recipe.force_normal || (recipe.conditions_flag & (1u32 << Condition::Poor as u8)) != 0)
}

#[inline]
#[must_use]
pub fn count_game_steps(actions: &[Action]) -> i32 {
    actions.iter().filter(|a| !a.is_zero_step()).count() as i32
}

#[inline]
#[must_use]
pub fn raphael_action_to_craftzero(action: RAction) -> Action {
    match action {
        RAction::BasicSynthesis => Action::BasicSynthesis,
        RAction::CarefulSynthesis => Action::CarefulSynthesis,
        RAction::RapidSynthesis => Action::RapidSynthesis,
        RAction::Groundwork => Action::Groundwork,
        RAction::PrudentSynthesis => Action::PrudentSynthesis,
        RAction::IntensiveSynthesis => Action::IntensiveSynthesis,
        RAction::BasicTouch => Action::BasicTouch,
        RAction::StandardTouch => Action::StandardTouch,
        RAction::AdvancedTouch => Action::AdvancedTouch,
        RAction::HastyTouch => Action::HastyTouch,
        RAction::DaringTouch => Action::DaringTouch,
        RAction::ByregotsBlessing => Action::ByregotsBlessing,
        RAction::PreciseTouch => Action::PreciseTouch,
        RAction::PrudentTouch => Action::PrudentTouch,
        RAction::PreparatoryTouch => Action::PreparatoryTouch,
        RAction::TrainedFinesse => Action::TrainedFinesse,
        RAction::RefinedTouch => Action::RefinedTouch,
        RAction::DelicateSynthesis => Action::DelicateSynthesis,
        RAction::MuscleMemory => Action::MuscleMemory,
        RAction::Reflect => Action::Reflect,
        RAction::MasterMend => Action::MastersMend,
        RAction::ImmaculateMend => Action::ImmaculateMend,
        RAction::Manipulation => Action::Manipulation,
        RAction::TricksOfTheTrade => Action::TricksOfTheTrade,
        RAction::WasteNot => Action::WasteNot,
        RAction::WasteNot2 => Action::WasteNot2,
        RAction::Veneration => Action::Veneration,
        RAction::Innovation => Action::Innovation,
        RAction::GreatStrides => Action::GreatStrides,
        RAction::TrainedPerfection => Action::TrainedPerfection,
        RAction::Observe => Action::Observe,
        RAction::HeartAndSoul => Action::HeartAndSoul,
        RAction::QuickInnovation => Action::QuickInnovation,
        RAction::StellarSteadyHand => Action::StellarSteadyHand,
        RAction::TrainedEye => Action::TrainedEye,
    }
}

#[must_use]
pub fn compute_auto_headroom(sim: &Settings) -> u16 {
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

#[inline]
fn resolve_extra_cp_headroom(ctx: &SimContext, extra_cp_headroom: Option<u16>) -> u16 {
    if let Some(h) = extra_cp_headroom {
        return h;
    }
    let cp_mask = (1u32 << Condition::Pliant as u8) | (1u32 << Condition::Primed as u8);
    if (ctx.recipe.conditions_flag & cp_mask) != 0 {
        HEADROOM_AUTO
    } else {
        0
    }
}

#[inline]
fn build_solver_settings(
    ctx: &SimContext,
    adversarial: bool,
    backload_progress: bool,
    allow_non_max_quality: bool,
    extra_cp_headroom: Option<u16>,
) -> Result<(SolverSettings, u16), String> {
    if adversarial && !supports_adversarial(&ctx.recipe) {
        return Err(format!(
            "adversarial=true is not allowed for recipe '{}' (is_expert={}, conditions_flag={})",
            ctx.recipe.name, ctx.recipe.is_expert, ctx.recipe.conditions_flag
        ));
    }
    let allow_trained_eye = (!ctx.recipe.is_expert)
        && (i32::from(ctx.stats.level) - i32::from(ctx.recipe.job_level)) >= 10;
    let mut allowed = ActionMask::all();
    if ctx.stats.level < 65 || !ctx.stats.manipulation {
        allowed = allowed.remove(RAction::Manipulation);
    }
    if !allow_trained_eye {
        allowed = allowed.remove(RAction::TrainedEye);
    }
    if !(ctx.stats.specialist && ctx.stats.level >= 86) {
        allowed = allowed.remove(RAction::HeartAndSoul);
    }
    if !(ctx.stats.specialist && ctx.stats.level >= 96) {
        allowed = allowed.remove(RAction::QuickInnovation);
    }
    let sim = Settings {
        max_cp: ctx.stats.cp.clamp(0, 65535) as u16,
        max_durability: ctx.recipe.durability.clamp(0, 65535) as u16,
        max_progress: ctx.recipe.progress.clamp(0, 65535) as u16,
        max_quality: ctx.target_quality.clamp(0, 65535) as u16,
        base_progress: ctx.base_progress.clamp(0, 65535) as u16,
        base_quality: ctx.base_quality.clamp(0, 65535) as u16,
        job_level: ctx.stats.level,
        allowed_actions: allowed,
        adversarial,
        backload_progress,
        stellar_steady_hand_charges: ctx.recipe.stellar_steady_hand_charges,
    };
    let raw_hr = resolve_extra_cp_headroom(ctx, extra_cp_headroom);
    let headroom = if raw_hr == HEADROOM_AUTO {
        compute_auto_headroom(&sim)
    } else {
        raw_hr
    };
    Ok((
        SolverSettings {
            simulator_settings: sim,
            allow_non_max_quality_solutions: allow_non_max_quality,
        },
        headroom,
    ))
}

#[inline]
fn availability_flags(state: &SimState, ctx: &SimContext) -> (bool, bool, bool, bool, bool) {
    let tp_avail = (!state.trained_perfection_used) && ctx.stats.level >= 100;
    let hs_active = state.heart_and_soul_active;
    let rem_delin = (ctx.stats.delineations - state.delineations_used()).max(0);
    let can_hs = (!hs_active)
        && (!state.heart_and_soul_used)
        && ctx.stats.specialist
        && ctx.stats.level >= 86
        && rem_delin >= 1;
    let can_qi = (!state.quick_innovation_used)
        && ctx.stats.specialist
        && ctx.stats.level >= 96
        && rem_delin >= 1;
    let needs_split = rem_delin == 1 && can_hs && can_qi;
    (tp_avail, hs_active, can_hs, can_qi, needs_split)
}

#[inline]
fn to_rs_combo(state: &SimState) -> Combo {
    if state.step == 0 {
        Combo::SynthesisBegin
    } else {
        match ComboState::from_u8(state.combo) {
            ComboState::BasicTouch => Combo::BasicTouch,
            ComboState::StandardTouch | ComboState::Observe => Combo::StandardTouch,
            ComboState::None => Combo::None,
        }
    }
}

#[inline]
fn default_adversarial_guard(state: &SimState) -> u8 {
    if state.step == 0 {
        return 2;
    }
    match Condition::from_u8(state.condition) {
        Some(Condition::Normal | Condition::Good) => 2,
        _ => 0,
    }
}

fn map_midstate(
    settings: &SolverSettings,
    state: &SimState,
    ctx: &SimContext,
    adversarial_guard: Option<u8>,
    unreliable_quality: u16,
    hs_avail_override: Option<bool>,
    qi_avail_override: Option<bool>,
) -> SimulationState {
    let sim = &settings.simulator_settings;
    let (tp_avail_raw, hs_active_raw, mut hs_avail, mut qi_avail, _) =
        availability_flags(state, ctx);
    if let Some(v) = hs_avail_override {
        hs_avail = v;
    }
    if let Some(v) = qi_avail_override {
        qi_avail = v;
    }
    let tp_available = tp_avail_raw && sim.is_action_allowed::<TrainedPerfection>();
    let hs_active = hs_active_raw && sim.is_action_allowed::<HeartAndSoul>();
    let hs_available = !hs_active && hs_avail && sim.is_action_allowed::<HeartAndSoul>();
    let qi_available = qi_avail && sim.is_action_allowed::<QuickInnovation>();

    let guard = adversarial_guard
        .unwrap_or_else(|| default_adversarial_guard(state))
        .min(2);
    let special_quality_state = if sim.backload_progress && state.progress > 0 {
        SpecialQualityState::Forbidden
    } else if sim.adversarial {
        match guard {
            0 => SpecialQualityState::Normal,
            1 => SpecialQualityState::AdversarialGuard,
            _ => SpecialQualityState::AdversarialGuard2,
        }
    } else {
        SpecialQualityState::Normal
    };

    let mut eff = Effects::new()
        .with_inner_quiet(state.inner_quiet.min(10))
        .with_muscle_memory(state.muscle_memory.min(7))
        .with_waste_not(state.waste_not.min(15))
        .with_veneration(state.veneration.min(7))
        .with_innovation(state.innovation.min(7))
        .with_great_strides(state.great_strides.min(7))
        .with_manipulation(state.manipulation.min(15))
        .with_stellar_steady_hand(state.stellar_steady_hand.min(7))
        .with_stellar_steady_hand_charges(state.stellar_steady_hand_charges)
        .with_trained_perfection_active(state.trained_perfection_active)
        .with_trained_perfection_available(tp_available)
        .with_heart_and_soul_active(hs_active)
        .with_heart_and_soul_available(hs_available)
        .with_quick_innovation_available(qi_available)
        .with_expedience(state.expedience_active)
        .with_special_quality_state(special_quality_state)
        .with_combo(to_rs_combo(state));

    if sim.backload_progress && state.progress > 0 {
        eff = eff.strip_quality_effects();
    }

    SimulationState {
        cp: state.cp.clamp(0, 65535) as u16,
        durability: state.durability.clamp(0, 65535) as u16,
        progress: state.progress.clamp(0, 65535) as u16,
        quality: state.quality.clamp(0, 65535) as u16,
        unreliable_quality: if sim.adversarial {
            unreliable_quality
        } else {
            0
        },
        effects: eff,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolveStatus {
    Solved,
    NoSolution,
    Interrupted,
    Error,
}

#[derive(Debug, Clone)]
pub struct SolveOptions {
    pub min_quality: u16,
    pub max_steps: u8,
    pub max_duration: u8,
    pub strict_better: bool,
    pub allow_non_max_quality_override: Option<bool>,
    pub max_nodes: u64,
    pub timeout_ms: u64,
}

impl Default for SolveOptions {
    fn default() -> Self {
        Self {
            min_quality: 0,
            max_steps: u8::MAX,
            max_duration: u8::MAX,
            strict_better: false,
            allow_non_max_quality_override: None,
            max_nodes: 0,
            timeout_ms: 0,
        }
    }
}

impl SolveOptions {
    fn accepts(&self, quality: i32, steps: i32, duration: i32) -> bool {
        let score = (quality, -steps, -duration);
        let bound = (
            i32::from(self.min_quality),
            -i32::from(self.max_steps),
            -i32::from(self.max_duration),
        );
        score > bound || (!self.strict_better && score == bound)
    }

    fn to_rs(&self) -> RSolveOptions {
        let min_accepted_score = if self.min_quality == 0
            && self.max_steps == u8::MAX
            && self.max_duration == u8::MAX
        {
            SearchScore::MIN
        } else if self.strict_better {
            SearchScore {
                quality_upper_bound: self.min_quality,
                steps_lower_bound: self.max_steps,
                duration_lower_bound: self.max_duration,
                current_steps: 0,
                current_duration: 0,
            }
        } else {
            SearchScore {
                quality_upper_bound: self.min_quality,
                steps_lower_bound: self.max_steps,
                duration_lower_bound: self.max_duration,
                current_steps: u8::MAX,
                current_duration: u8::MAX,
            }
        };
        RSolveOptions {
            min_accepted_score,
            allow_non_max_quality_override: self.allow_non_max_quality_override,
            max_nodes: self.max_nodes,
            timeout_ms: self.timeout_ms,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MidstateSolution {
    pub solved: bool,
    pub actions: Vec<Action>,
    pub final_quality: i32,
    pub capped_quality: i32,
    pub steps: i32,
    pub duration: i32,
    pub optimal: bool,
    pub solve_ms: f64,
    pub inserted_nodes: u64,
    pub processed_nodes: u64,
    pub status: SolveStatus,
    pub error: Option<String>,
}

impl MidstateSolution {
    #[inline]
    #[must_use]
    pub const fn reaches_target(&self, target_quality: i32) -> bool {
        self.solved && self.final_quality >= target_quality
    }

    #[must_use]
    pub fn is_better_than(&self, other: &Self) -> bool {
        if !self.solved {
            return false;
        }
        if !other.solved {
            return true;
        }
        if self.capped_quality != other.capped_quality {
            return self.capped_quality > other.capped_quality;
        }
        if self.steps != other.steps {
            return self.steps < other.steps;
        }
        if self.duration != other.duration {
            return self.duration < other.duration;
        }
        self.final_quality > other.final_quality
    }

    fn no_solution(solve_ms: f64) -> Self {
        Self {
            solved: false,
            actions: Vec::new(),
            final_quality: 0,
            capped_quality: 0,
            steps: 0,
            duration: 0,
            optimal: true,
            solve_ms,
            inserted_nodes: 0,
            processed_nodes: 0,
            status: SolveStatus::NoSolution,
            error: Some("NoSolution".to_string()),
        }
    }

    fn interrupted(solve_ms: f64) -> Self {
        Self {
            solved: false,
            actions: Vec::new(),
            final_quality: 0,
            capped_quality: 0,
            steps: 0,
            duration: 0,
            optimal: false,
            solve_ms,
            inserted_nodes: 0,
            processed_nodes: 0,
            status: SolveStatus::Interrupted,
            error: Some("Interrupted".to_string()),
        }
    }

    fn err(msg: String, solve_ms: f64) -> Self {
        Self {
            solved: false,
            actions: Vec::new(),
            final_quality: 0,
            capped_quality: 0,
            steps: 0,
            duration: 0,
            optimal: false,
            solve_ms,
            inserted_nodes: 0,
            processed_nodes: 0,
            status: SolveStatus::Error,
            error: Some(msg),
        }
    }
}

#[inline]
#[must_use]
pub fn with_normal_condition(state: &SimState) -> SimState {
    if state.condition == Condition::Normal as u8 {
        *state
    } else {
        state.with_condition(Condition::Normal as u8)
    }
}

// Use Raphael's macro score, including three-second Observe and specialist actions.
fn prefix_duration(actions: &[Action]) -> i32 {
    actions
        .iter()
        .map(|act| match act {
            Action::WasteNot
            | Action::WasteNot2
            | Action::Veneration
            | Action::GreatStrides
            | Action::Innovation
            | Action::Manipulation
            | Action::StellarSteadyHand => 2,
            _ => 3,
        })
        .sum()
}

fn replay_normal_completion(
    ctx: &SimContext,
    state: &SimState,
    actions: &[Action],
) -> (bool, i32, Option<(Vec<Action>, SimState)>) {
    let mut cur = with_normal_condition(state);
    let mut fa_snap: Option<(Vec<Action>, SimState)> = None;
    for (idx, &act) in actions.iter().enumerate() {
        if cur.is_terminal(ctx) || cur.step >= ctx.max_steps {
            break;
        }
        if !is_action_legal(&cur, ctx, act, false) {
            return (false, cur.quality, fa_snap);
        }
        let prev_fa = cur.final_appraisal;
        cur = apply_action_outcome(&cur, ctx, act, true);
        if prev_fa > 0
            && cur.final_appraisal == 0
            && fa_snap.is_none()
            && !cur.is_terminal(ctx)
        {
            fa_snap = Some((actions[..=idx].to_vec(), cur));
        }
    }
    (cur.is_completed(ctx), cur.quality, fa_snap)
}

type FaRecKey = (SimState, usize, i32);

/// Persistent on-disk cache for precomputed `PersistentSolver` tables.
///
/// Keyed strictly by `SHA-256("CZSC0004" || SolverSettings || extra_cp_headroom || disable_iq_lut)`,
/// never by recipe name, so gear/food/target changes never collide and equivalent recipes share entries.
#[derive(Debug, Clone)]
pub struct SolverDiskCache {
    pub dir: PathBuf,
    pub max_bytes: u64,
    pub async_write: bool,
}

impl SolverDiskCache {
    #[must_use]
    pub fn new(dir: PathBuf, max_mb: u64) -> Self {
        Self {
            dir,
            max_bytes: max_mb.saturating_mul(1024 * 1024),
            async_write: false,
        }
    }

    #[must_use]
    pub fn with_async_write(mut self, enabled: bool) -> Self {
        self.async_write = enabled;
        self
    }

    #[must_use]
    pub fn cache_key(
        settings: SolverSettings,
        extra_cp_headroom: u16,
        disable_iq_quality_lut: bool,
    ) -> String {
        let mut h = Sha256::new();
        h.update(raphael_solver::CACHE_MAGIC);
        let s = settings.simulator_settings;
        h.update(s.max_cp.to_le_bytes());
        h.update(s.max_durability.to_le_bytes());
        h.update(s.max_progress.to_le_bytes());
        h.update(s.max_quality.to_le_bytes());
        h.update(s.base_progress.to_le_bytes());
        h.update(s.base_quality.to_le_bytes());
        h.update([s.job_level]);
        h.update(s.allowed_actions.to_bits().to_le_bytes());
        h.update([
            u8::from(s.adversarial),
            u8::from(s.backload_progress),
            s.stellar_steady_hand_charges,
            u8::from(settings.allow_non_max_quality_solutions),
        ]);
        h.update(extra_cp_headroom.to_le_bytes());
        h.update([u8::from(disable_iq_quality_lut)]);
        format!("{:x}", h.finalize())
    }

    fn path_for(&self, key: &str) -> PathBuf {
        self.dir.join(format!("{key}.czcache"))
    }

    fn load(
        &self,
        settings: SolverSettings,
        headroom: u16,
        disable_iq_quality_lut: bool,
    ) -> Option<PersistentSolver> {
        let key = Self::cache_key(settings, headroom, disable_iq_quality_lut);
        let path = self.path_for(&key);
        let file = std::fs::File::open(&path).ok()?;
        match PersistentSolver::load_from_reader(settings, headroom, disable_iq_quality_lut, file) {
            Ok(solver) => {
                // Best-effort mtime touch for LRU eviction.
                let _ = touch_file_mtime(&path);
                Some(solver)
            }
            Err(_) => {
                let _ = std::fs::remove_file(&path);
                None
            }
        }
    }

    fn save(
        &self,
        solver: &PersistentSolver,
        settings: SolverSettings,
        headroom: u16,
        disable_iq_quality_lut: bool,
    ) {
        if std::fs::create_dir_all(&self.dir).is_err() {
            return;
        }
        let key = Self::cache_key(settings, headroom, disable_iq_quality_lut);
        let final_path = self.path_for(&key);
        let tmp_name = format!(
            "{key}.czcache.tmp.{}.{:p}",
            std::process::id(),
            solver as *const PersistentSolver
        );
        let tmp_path = self.dir.join(tmp_name);

        if self.async_write {
            // Serialize flat bytes in-memory (~20-40ms), then flush/rename/evict on a background thread
            // so the live HTTP turn never blocks on SSD write latency.
            let mut buf = Vec::new();
            if let Err(err) = solver.save_to_writer(&mut buf) {
                eprintln!("WARN: solver disk cache serialize failed: {err}");
                return;
            }
            let dir = self.dir.clone();
            let max_bytes = self.max_bytes;
            let _ = std::thread::Builder::new()
                .name("craftzero-cache-write".to_string())
                .spawn(move || {
                    let _ = std::fs::create_dir_all(&dir);
                    write_and_commit_bytes(&tmp_path, &final_path, &buf);
                    enforce_size_limit(&dir, max_bytes);
                });
            return;
        }

        let res = std::fs::File::create(&tmp_path).and_then(|f| solver.save_to_writer(f));
        match res {
            Ok(()) => {
                commit_tmp_file(&tmp_path, &final_path);
                enforce_size_limit(&self.dir, self.max_bytes);
            }
            Err(err) => {
                eprintln!("WARN: solver disk cache save failed: {err}");
                let _ = std::fs::remove_file(&tmp_path);
            }
        }
    }
}

fn commit_tmp_file(tmp_path: &Path, final_path: &Path) {
    if let Err(err) = std::fs::rename(tmp_path, final_path) {
        if final_path.exists() {
            let _ = std::fs::remove_file(tmp_path);
        } else {
            let _ = std::fs::remove_file(final_path);
            if let Err(e2) = std::fs::rename(tmp_path, final_path) {
                eprintln!("WARN: solver disk cache rename failed: {err} / {e2}");
            }
        }
    }
}

fn write_and_commit_bytes(tmp_path: &Path, final_path: &Path, buf: &[u8]) {
    use std::io::Write;
    let res = std::fs::File::create(tmp_path).and_then(|mut f| {
        f.write_all(buf)?;
        f.flush()
    });
    match res {
        Ok(()) => commit_tmp_file(tmp_path, final_path),
        Err(err) => {
            eprintln!("WARN: async solver disk cache write failed: {err}");
            let _ = std::fs::remove_file(tmp_path);
        }
    }
}

fn enforce_size_limit(dir: &Path, max_bytes: u64) {
    if max_bytes == 0 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut files: Vec<(SystemTime, u64, PathBuf)> = Vec::new();
    let mut total = 0u64;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) != Some("czcache") {
            continue;
        }
        if let Ok(meta) = entry.metadata()
            && meta.is_file()
        {
            let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            let len = meta.len();
            total = total.saturating_add(len);
            files.push((mtime, len, p));
        }
    }
    if total <= max_bytes {
        return;
    }
    files.sort_by_key(|(m, _, _)| *m);
    for (_, len, path) in files {
        if total <= max_bytes {
            break;
        }
        if std::fs::remove_file(&path).is_ok() {
            total = total.saturating_sub(len);
        }
    }
}

fn touch_file_mtime(path: &Path) -> std::io::Result<()> {
    let f = std::fs::OpenOptions::new().write(true).open(path)?;
    f.set_modified(SystemTime::now())
}

/// In-process wrapper around `raphael_solver::PersistentSolver` (zero FFI).
pub struct MidstateSolver {
    ctx: SimContext,
    settings: SolverSettings,
    headroom: u16,
    solver: RwLock<PersistentSolver>,
    thread_pool: Option<Arc<ThreadPool>>,
    fa_finish_solver: Mutex<Option<FinishSolver>>,
    pub adversarial: bool,
    pub backload_progress: bool,
    pub allow_non_max_quality: bool,
}

impl MidstateSolver {
    pub fn create(
        ctx: SimContext,
        adversarial: bool,
        backload_progress: bool,
        allow_non_max_quality: bool,
        extra_cp_headroom: Option<u16>,
        num_threads: usize,
    ) -> Result<Self, String> {
        let (solver, _) = Self::create_with_cache(
            ctx,
            adversarial,
            backload_progress,
            allow_non_max_quality,
            extra_cp_headroom,
            num_threads,
            None,
        )?;
        Ok(solver)
    }

    pub fn create_with_cache(
        ctx: SimContext,
        adversarial: bool,
        backload_progress: bool,
        allow_non_max_quality: bool,
        extra_cp_headroom: Option<u16>,
        num_threads: usize,
        disk_cache: Option<&SolverDiskCache>,
    ) -> Result<(Self, bool), String> {
        let (settings, headroom) = build_solver_settings(
            &ctx,
            adversarial,
            backload_progress,
            allow_non_max_quality,
            extra_cp_headroom,
        )?;
        let pool = get_thread_pool(num_threads)?;
        let (solver, hit) = if let Some(cache) = disk_cache
            && let Some(loaded) = with_pool(&pool, || cache.load(settings, headroom, true))
        {
            (loaded, true)
        } else {
            let built = with_pool(&pool, || {
                PersistentSolver::create(settings, headroom, true)
                    .map_err(|e| format!("PersistentSolver::create failed: {e:?}"))
            })?;
            if let Some(cache) = disk_cache {
                with_pool(&pool, || cache.save(&built, settings, headroom, true));
            }
            (built, false)
        };
        Ok((
            Self {
                ctx,
                settings,
                headroom,
                solver: RwLock::new(solver),
                thread_pool: pool,
                fa_finish_solver: Mutex::new(None),
                adversarial,
                backload_progress,
                allow_non_max_quality,
            },
            hit,
        ))
    }

    /// Spawn a completely isolated single-threaded `PersistentSolver` sharing the same config.
    /// Used by `AsyncCertificateProbe` so background solves never contend with the live oracle.
    pub fn spawn_isolated(&self, num_threads: usize) -> Result<Self, String> {
        let pool = get_thread_pool(num_threads)?;
        let solver = with_pool(&pool, || {
            PersistentSolver::create(self.settings, self.headroom, true)
                .map_err(|e| format!("PersistentSolver::create (isolated) failed: {e:?}"))
        })?;
        Ok(Self {
            ctx: self.ctx.clone(),
            settings: self.settings,
            headroom: self.headroom,
            solver: RwLock::new(solver),
            thread_pool: pool,
            fa_finish_solver: Mutex::new(None),
            adversarial: self.adversarial,
            backload_progress: self.backload_progress,
            allow_non_max_quality: self.allow_non_max_quality,
        })
    }

    pub fn can_finish(&self, state: &SimState) -> bool {
        if state.progress >= self.ctx.recipe.progress {
            return true;
        }
        if state.durability <= 0 || state.step >= self.ctx.max_steps {
            return false;
        }
        if state.final_appraisal > 0 {
            let mut guard = self.fa_finish_solver.lock().unwrap();
            let fs = guard.get_or_insert_with(|| FinishSolver::new(self.ctx.clone()));
            return fs.can_finish(state);
        }
        let rs = map_midstate(&self.settings, state, &self.ctx, None, 0, None, None);
        if let Some(ans) = self.solver.read().unwrap().can_finish_readonly(&rs) {
            return ans;
        }
        self.solver
            .write()
            .unwrap()
            .can_finish(&rs)
            .unwrap_or(false)
    }

    fn query_qub_single(
        &self,
        state: &SimState,
        adversarial_guard: Option<u8>,
        unreliable_quality: u16,
        hs_avail_override: Option<bool>,
        qi_avail_override: Option<bool>,
    ) -> i32 {
        let rs = map_midstate(
            &self.settings,
            state,
            &self.ctx,
            adversarial_guard,
            unreliable_quality,
            hs_avail_override,
            qi_avail_override,
        );
        if let Some(ub) = self.solver.read().unwrap().quality_upper_bound_readonly(rs) {
            return i32::from(ub);
        }
        let mut guard = self.solver.write().unwrap();
        let solver: &mut PersistentSolver = &mut guard;
        i32::from(
            with_pool(&self.thread_pool, || solver.quality_upper_bound(rs)).unwrap_or(0),
        )
    }

    pub fn quality_upper_bound(
        &self,
        state: &SimState,
        adversarial_guard: Option<u8>,
        unreliable_quality: u16,
    ) -> i32 {
        if state.progress >= self.ctx.recipe.progress {
            return self.ctx.target_quality.min(state.quality);
        }
        if state.durability <= 0 {
            return 0;
        }
        let (_, _, _, _, needs_split) = availability_flags(state, &self.ctx);
        if needs_split {
            let q_hs = self.query_qub_single(
                state,
                adversarial_guard,
                unreliable_quality,
                Some(true),
                Some(false),
            );
            let q_qi = self.query_qub_single(
                state,
                adversarial_guard,
                unreliable_quality,
                Some(false),
                Some(true),
            );
            q_hs.max(q_qi)
        } else {
            self.query_qub_single(state, adversarial_guard, unreliable_quality, None, None)
        }
    }

    fn query_slb_single(
        &self,
        state: &SimState,
        allow_extend: bool,
        adversarial_guard: Option<u8>,
        unreliable_quality: u16,
        hs_avail_override: Option<bool>,
        qi_avail_override: Option<bool>,
    ) -> i32 {
        let rs = map_midstate(
            &self.settings,
            state,
            &self.ctx,
            adversarial_guard,
            unreliable_quality,
            hs_avail_override,
            qi_avail_override,
        );
        if !allow_extend {
            return i32::from(
                self.solver
                    .read()
                    .unwrap()
                    .step_lower_bound_readonly(rs)
                    .unwrap_or(255),
            );
        }
        let mut guard = self.solver.write().unwrap();
        let solver: &mut PersistentSolver = &mut guard;
        i32::from(
            with_pool(&self.thread_pool, || solver.step_lower_bound_exact(rs)).unwrap_or(255),
        )
    }

    pub fn step_lower_bound(
        &self,
        state: &SimState,
        allow_extend: bool,
        adversarial_guard: Option<u8>,
        unreliable_quality: u16,
    ) -> i32 {
        if state.progress >= self.ctx.recipe.progress {
            return if state.quality >= self.ctx.target_quality {
                0
            } else {
                255
            };
        }
        if state.durability <= 0 {
            return 255;
        }
        let (_, _, _, _, needs_split) = availability_flags(state, &self.ctx);
        if needs_split {
            let s_hs = self.query_slb_single(
                state,
                allow_extend,
                adversarial_guard,
                unreliable_quality,
                Some(true),
                Some(false),
            );
            let s_qi = self.query_slb_single(
                state,
                allow_extend,
                adversarial_guard,
                unreliable_quality,
                Some(false),
                Some(true),
            );
            s_hs.min(s_qi)
        } else {
            self.query_slb_single(
                state,
                allow_extend,
                adversarial_guard,
                unreliable_quality,
                None,
                None,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_single(
        &self,
        state: &SimState,
        opts: &SolveOptions,
        adversarial_guard: Option<u8>,
        unreliable_quality: u16,
        hs_avail_override: Option<bool>,
        qi_avail_override: Option<bool>,
    ) -> MidstateSolution {
        let rs = map_midstate(
            &self.settings,
            state,
            &self.ctx,
            adversarial_guard,
            unreliable_quality,
            hs_avail_override,
            qi_avail_override,
        );
        let rs_opts = opts.to_rs();
        let mut guard = self.solver.write().unwrap();
        let solver: &mut PersistentSolver = &mut guard;
        let t0 = Instant::now();
        let res = with_pool(&self.thread_pool, || solver.solve_from(rs, rs_opts));
        let solve_ms = t0.elapsed().as_secs_f64() * 1000.0;
        match res {
            Ok(outcome) => MidstateSolution {
                solved: true,
                actions: outcome
                    .actions
                    .into_iter()
                    .map(raphael_action_to_craftzero)
                    .collect(),
                final_quality: i32::from(outcome.final_quality),
                capped_quality: i32::from(outcome.capped_quality),
                steps: i32::from(outcome.steps),
                duration: i32::from(outcome.duration),
                optimal: outcome.optimal,
                solve_ms,
                inserted_nodes: outcome.stats.inserted_nodes as u64,
                processed_nodes: outcome.stats.processed_nodes as u64,
                status: SolveStatus::Solved,
                error: None,
            },
            Err(SolverException::NoSolution) => MidstateSolution::no_solution(solve_ms),
            Err(SolverException::Interrupted) => MidstateSolution::interrupted(solve_ms),
            Err(e) => MidstateSolution::err(format!("{e:?}"), solve_ms),
        }
    }

    fn solve_split_delin(
        &self,
        state: &SimState,
        opts: &SolveOptions,
        adversarial_guard: Option<u8>,
        unreliable_quality: u16,
    ) -> MidstateSolution {
        let (_, _, _, _, needs_split) = availability_flags(state, &self.ctx);
        if !needs_split {
            return self.solve_single(
                state,
                opts,
                adversarial_guard,
                unreliable_quality,
                None,
                None,
            );
        }
        let sol_hs = self.solve_single(
            state,
            opts,
            adversarial_guard,
            unreliable_quality,
            Some(true),
            Some(false),
        );
        let qi_opts = if sol_hs.solved {
            SolveOptions {
                min_quality: sol_hs.capped_quality.clamp(0, 65535) as u16,
                max_steps: sol_hs.steps.clamp(0, 255) as u8,
                max_duration: sol_hs.duration.clamp(0, 255) as u8,
                strict_better: true,
                ..*opts
            }
        } else {
            opts.clone()
        };
        let sol_qi = self.solve_single(
            state,
            &qi_opts,
            adversarial_guard,
            unreliable_quality,
            Some(false),
            Some(true),
        );
        let optimal = sol_hs.optimal && sol_qi.optimal;
        let mut best = if sol_qi.is_better_than(&sol_hs) {
            sol_qi
        } else if sol_hs.solved {
            sol_hs
        } else if sol_qi.status != SolveStatus::NoSolution {
            sol_qi
        } else {
            sol_hs
        };
        best.optimal = optimal;
        best
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_with_final_appraisal(
        &self,
        state: &SimState,
        opts: &SolveOptions,
        adversarial_guard: Option<u8>,
        unreliable_quality: u16,
    ) -> MidstateSolution {
        let norm_root = with_normal_condition(state);
        let direct =
            self.solve_split_delin(&norm_root, opts, adversarial_guard, unreliable_quality);
        let fa_snap = if direct.solved {
            let (ok, rep_q, snap) =
                replay_normal_completion(&self.ctx, &norm_root, &direct.actions);
            if ok
                && (self.adversarial || rep_q >= direct.capped_quality)
                && opts.accepts(direct.capped_quality, direct.steps, direct.duration)
            {
                return direct;
            }
            snap
        } else {
            None
        };

        let allow_non_max = opts
            .allow_non_max_quality_override
            .unwrap_or(self.allow_non_max_quality);
        let mut best: Option<MidstateSolution> = None;
        let mut seen: FxHashSet<FaRecKey> = FxHashSet::default();
        let mut sub_calls = 0usize;
        let max_sub_calls = 24usize;

        let try_suffix = |prefix: &[Action],
                          cur: &SimState,
                          best: &mut Option<MidstateSolution>,
                          sub_calls: &mut usize| {
            if *sub_calls >= max_sub_calls || cur.step >= self.ctx.max_steps {
                return;
            }
            *sub_calls += 1;
            let duration = prefix_duration(prefix);
            let (quality, steps, seconds) = best.as_ref().map_or(
                (
                    opts.min_quality,
                    i32::from(opts.max_steps),
                    i32::from(opts.max_duration),
                ),
                |b| (b.capped_quality as u16, b.steps, b.duration),
            );
            let sub_opts = SolveOptions {
                min_quality: quality,
                max_steps: (steps - prefix.len() as i32).clamp(0, 255) as u8,
                max_duration: (seconds - duration).clamp(0, 255) as u8,
                strict_better: best.is_some() || opts.strict_better,
                ..*opts
            };
            let sub = self.solve_split_delin(
                cur,
                &sub_opts,
                if self.adversarial { Some(0) } else { None },
                0,
            );
            if sub.solved {
                let (ok, quality, _) = replay_normal_completion(&self.ctx, cur, &sub.actions);
                if !ok || (!self.adversarial && quality < sub.capped_quality) {
                    return;
                }
                let mut full_actions = prefix.to_vec();
                full_actions.extend_from_slice(&sub.actions);
                let cand = MidstateSolution {
                    solved: true,
                    steps: full_actions.len() as i32,
                    duration: duration + sub.duration,
                    actions: full_actions,
                    final_quality: sub.final_quality,
                    capped_quality: sub.capped_quality,
                    optimal: false,
                    solve_ms: sub.solve_ms,
                    inserted_nodes: sub.inserted_nodes,
                    processed_nodes: sub.processed_nodes,
                    status: SolveStatus::Solved,
                    error: None,
                };
                if opts.accepts(cand.capped_quality, cand.steps, cand.duration)
                    && (allow_non_max || cand.capped_quality >= self.ctx.target_quality)
                    && best.as_ref().is_none_or(|b| cand.is_better_than(b))
                {
                    *best = Some(cand);
                }
            }
        };

        if let Some((prefix, cur)) = fa_snap {
            try_suffix(&prefix, &cur, &mut best, &mut sub_calls);
        }

        #[allow(clippy::too_many_arguments)]
        fn rec(
            this: &MidstateSolver,
            opts: &SolveOptions,
            allow_non_max: bool,
            cur: &SimState,
            prefix: &mut Vec<Action>,
            depth: u8,
            best: &mut Option<MidstateSolution>,
            seen: &mut FxHashSet<FaRecKey>,
            sub_calls: &mut usize,
            try_suffix: &dyn Fn(&[Action], &SimState, &mut Option<MidstateSolution>, &mut usize),
        ) {
            if *sub_calls >= 24 {
                return;
            }
            if cur.is_completed(&this.ctx) {
                let capped = this.ctx.target_quality.min(cur.quality);
                let duration = prefix_duration(prefix);
                if (!allow_non_max && capped < this.ctx.target_quality)
                    || !opts.accepts(capped, prefix.len() as i32, duration)
                {
                    return;
                }
                let cand = MidstateSolution {
                    solved: true,
                    actions: prefix.clone(),
                    final_quality: cur.quality,
                    capped_quality: capped,
                    steps: prefix.len() as i32,
                    duration,
                    optimal: false,
                    solve_ms: 0.0,
                    inserted_nodes: 0,
                    processed_nodes: 0,
                    status: SolveStatus::Solved,
                    error: None,
                };
                if best.as_ref().is_none_or(|b| cand.is_better_than(b)) {
                    *best = Some(cand);
                }
                return;
            }
            if cur.durability <= 0 || cur.step >= this.ctx.max_steps {
                return;
            }
            if cur.final_appraisal == 0 {
                try_suffix(prefix, cur, best, sub_calls);
                return;
            }
            if depth >= 2 {
                return;
            }
            let key = (*cur, prefix.len(), prefix_duration(prefix));
            if !seen.insert(key) {
                return;
            }
            let cands: &[Action] = if cur.final_appraisal == 1 {
                &crate::constants::ALL_ACTIONS
            } else {
                &FA_WAIT_OR_PROGRESS_ACTIONS
            };
            let mut next_states: Vec<(u8, Action, SimState)> = Vec::new();
            for &act in cands {
                if matches!(
                    act,
                    Action::FinalAppraisal
                        | Action::CarefulObservation
                        | Action::HastyTouch
                        | Action::DaringTouch
                ) {
                    continue;
                }
                if act == Action::RapidSynthesis && cur.stellar_steady_hand == 0 {
                    continue;
                }
                if !is_action_legal(cur, &this.ctx, act, true) {
                    continue;
                }
                let nxt = apply_action_outcome(cur, &this.ctx, act, true);
                if nxt.durability <= 0 && !nxt.is_completed(&this.ctx) {
                    continue;
                }
                let prio = if nxt.is_completed(&this.ctx) || nxt.final_appraisal == 0 {
                    0
                } else {
                    1
                };
                next_states.push((prio, act, nxt));
            }
            next_states.sort_by_key(|item| item.0);
            for (_, act, nxt) in next_states {
                if *sub_calls >= 24 {
                    break;
                }
                prefix.push(act);
                rec(
                    this,
                    opts,
                    allow_non_max,
                    &nxt,
                    prefix,
                    depth + 1,
                    best,
                    seen,
                    sub_calls,
                    try_suffix,
                );
                prefix.pop();
            }
        }

        let mut prefix = Vec::new();
        rec(
            self,
            opts,
            allow_non_max,
            &norm_root,
            &mut prefix,
            0,
            &mut best,
            &mut seen,
            &mut sub_calls,
            &try_suffix,
        );

        if best.is_none() && norm_root.final_appraisal > 2 {
            let mut cur = norm_root;
            while cur.final_appraisal > 0 && is_action_legal(&cur, &self.ctx, Action::Observe, true)
            {
                cur = apply_action_outcome(&cur, &self.ctx, Action::Observe, true);
                prefix.push(Action::Observe);
            }
            if cur.final_appraisal == 0 {
                try_suffix(&prefix, &cur, &mut best, &mut sub_calls);
            }
        }
        if let Some(b) = best {
            b
        } else if direct.status == SolveStatus::Error {
            direct
        } else {
            // The restricted prefix search cannot prove that no continuation exists.
            MidstateSolution::interrupted(direct.solve_ms)
        }
    }

    pub fn solve_from(
        &self,
        state: &SimState,
        opts: &SolveOptions,
        adversarial_guard: Option<u8>,
        unreliable_quality: u16,
    ) -> MidstateSolution {
        if state.progress >= self.ctx.recipe.progress {
            let capped = self.ctx.target_quality.min(state.quality);
            let allow_nm = opts
                .allow_non_max_quality_override
                .unwrap_or(self.allow_non_max_quality);
            if (!allow_nm && capped < self.ctx.target_quality)
                || !opts.accepts(capped, 0, 0)
            {
                return MidstateSolution::no_solution(0.0);
            }
            return MidstateSolution {
                solved: true,
                actions: Vec::new(),
                final_quality: state.quality,
                capped_quality: capped,
                steps: 0,
                duration: 0,
                optimal: true,
                solve_ms: 0.0,
                inserted_nodes: 0,
                processed_nodes: 0,
                status: SolveStatus::Solved,
                error: None,
            };
        }
        if state.final_appraisal > 0 {
            return self.solve_with_final_appraisal(
                state,
                opts,
                adversarial_guard,
                unreliable_quality,
            );
        }
        self.solve_split_delin(state, opts, adversarial_guard, unreliable_quality)
    }
}

/// Sound provable upper bound for 1-step-left endgames (zero false zeros).
#[must_use]
pub fn is_one_step_endgame_hopeless(state: &SimState, ctx: &SimContext) -> bool {
    let tq = ctx.target_quality;
    if state.quality >= tq || state.progress >= ctx.recipe.progress {
        return false;
    }
    // Zero-step actions can still improve the final touch or reroll the condition.
    if state.step < ctx.max_steps - 1
        || is_action_legal(state, ctx, Action::QuickInnovation, true)
        || is_action_legal(state, ctx, Action::CarefulObservation, true)
    {
        return false;
    }
    let rem_prog = ctx.recipe.progress - state.progress;
    let mut max_gain = 0i32;
    if is_action_legal(state, ctx, Action::DelicateSynthesis, false)
        && preview_progress_gain(state, ctx, Action::DelicateSynthesis) >= rem_prog
    {
        max_gain = preview_quality_gain(state, ctx, Action::DelicateSynthesis);
    }
    (state.quality + max_gain) < tq
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SolverStateKey {
    progress: i32,
    quality: i32,
    durability: i32,
    cp: i32,
    condition: u8,
    inner_quiet: u8,
    muscle_memory: u8,
    waste_not: u8,
    veneration: u8,
    innovation: u8,
    great_strides: u8,
    manipulation: u8,
    final_appraisal: u8,
    stellar_steady_hand: u8,
    tp_active: bool,
    tp_used: bool,
    hs_active: bool,
    hs_used: bool,
    qi_used: bool,
    careful_obs_used: u8,
    ssh_charges: u8,
    expedience_active: bool,
    combo: u8,
    step0: bool,
    steps_left: i32,
}

impl SolverStateKey {
    #[inline]
    fn from_state(s: &SimState, max_steps: i32) -> Self {
        Self {
            progress: s.progress,
            quality: s.quality,
            durability: s.durability,
            cp: s.cp,
            condition: s.condition,
            inner_quiet: s.inner_quiet,
            muscle_memory: s.muscle_memory,
            waste_not: s.waste_not,
            veneration: s.veneration,
            innovation: s.innovation,
            great_strides: s.great_strides,
            manipulation: s.manipulation,
            final_appraisal: s.final_appraisal,
            stellar_steady_hand: s.stellar_steady_hand,
            tp_active: s.trained_perfection_active,
            tp_used: s.trained_perfection_used,
            hs_active: s.heart_and_soul_active,
            hs_used: s.heart_and_soul_used,
            qi_used: s.quick_innovation_used,
            careful_obs_used: s.careful_obs_used,
            ssh_charges: s.stellar_steady_hand_charges,
            expedience_active: s.expedience_active,
            combo: s.combo,
            step0: s.step == 0,
            steps_left: max_steps - s.step,
        }
    }
}

/// Complete per-scenario in-process oracle bundling `MidstateSolver` (normal & optional adversarial),
/// `FinishSolver`, and `O1OracleMetricsCache`.
pub struct ScenarioOracle {
    pub ctx: SimContext,
    pub handle_norm: Option<Arc<MidstateSolver>>,
    pub handle_adv: Option<Arc<MidstateSolver>>,
    pub adv_eligible: bool,
    pub step_penalty: f64,
    pub disk_cache_hit: bool,
    finish_solver: Mutex<FinishSolver>,
    metrics_cache: Mutex<FxHashMap<SolverStateKey, (bool, i32, i32)>>,
}

impl ScenarioOracle {
    pub fn new(ctx: SimContext, step_penalty: f64, num_threads: usize) -> Result<Self, String> {
        Self::new_with_cache(ctx, step_penalty, num_threads, None)
    }

    pub fn new_with_cache(
        ctx: SimContext,
        step_penalty: f64,
        num_threads: usize,
        disk_cache: Option<&SolverDiskCache>,
    ) -> Result<Self, String> {
        let adv_eligible = supports_adversarial(&ctx.recipe);
        let fits_u16 = ctx.recipe.progress <= 65535
            && ctx.target_quality <= 65535
            && ctx.recipe.durability <= 65535
            && ctx.stats.cp <= 65535;
        let (handle_norm, disk_cache_hit) = if fits_u16 {
            let (s, hit) = MidstateSolver::create_with_cache(
                ctx.clone(),
                false,
                false,
                true,
                None,
                num_threads,
                disk_cache,
            )?;
            (Some(Arc::new(s)), hit)
        } else {
            (None, false)
        };
        let handle_adv = None;
        let finish_solver = FinishSolver::new(ctx.clone());
        Ok(Self {
            ctx,
            handle_norm,
            handle_adv,
            adv_eligible,
            step_penalty,
            disk_cache_hit,
            finish_solver: Mutex::new(finish_solver),
            metrics_cache: Mutex::new(FxHashMap::default()),
        })
    }

    /// Clone sharing the precomputed `Arc<MidstateSolver>` with fresh lock-free local
    /// `FinishSolver` and `metrics_cache` (ideal for parallel benchmark workers).
    #[must_use]
    pub fn fork_worker(&self) -> Self {
        Self {
            ctx: self.ctx.clone(),
            handle_norm: self.handle_norm.clone(),
            handle_adv: self.handle_adv.clone(),
            adv_eligible: self.adv_eligible,
            step_penalty: self.step_penalty,
            disk_cache_hit: self.disk_cache_hit,
            finish_solver: Mutex::new(FinishSolver::new(self.ctx.clone())),
            metrics_cache: Mutex::new(FxHashMap::default()),
        }
    }

    /// Spawn an isolated single-threaded `MidstateSolver` for background `AsyncCertificateProbe`.
    pub fn spawn_isolated_solver(&self, adversarial: bool) -> Result<Option<MidstateSolver>, String> {
        let base = if adversarial {
            self.handle_adv.as_ref()
        } else {
            self.handle_norm.as_ref()
        };
        match base {
            Some(h) => Ok(Some(h.spawn_isolated(1)?)),
            None => Ok(None),
        }
    }

    #[inline]
    pub fn finish_can_finish(&self, state: &SimState) -> bool {
        self.finish_solver.lock().unwrap().can_finish(state)
    }

    #[inline]
    pub fn finish_upper_bound(&self, state: &SimState) -> i32 {
        self.finish_solver.lock().unwrap().upper_bound(state)
    }

    pub fn finish_safe_mask(
        &self,
        state: &SimState,
        prune_noop: bool,
        legal_mask: Option<&[bool; crate::constants::NUM_ACTIONS]>,
        use_fast_paths: bool,
    ) -> ([bool; crate::constants::NUM_ACTIONS], bool) {
        self.finish_solver
            .lock()
            .unwrap()
            .safe_action_mask(state, prune_noop, legal_mask, use_fast_paths)
    }

    pub fn find_finish_sequence(&self, state: &SimState) -> Option<Vec<Action>> {
        self.finish_solver.lock().unwrap().find_finish_sequence(state)
    }

    /// Strictly O(1) precomputed Raphael metrics query with HS-active guard.
    pub fn query_norm_metrics(&self, state: &SimState) -> (bool, i32, i32) {
        if state.is_completed(&self.ctx) {
            return (true, self.ctx.target_quality.min(state.quality), 0);
        }
        if state.durability <= 0 || state.step >= self.ctx.max_steps {
            return (false, 0, 255);
        }
        // Only the first HS action uses the observed condition.
        let norm_s = with_normal_condition(state);
        let key_state = if state.heart_and_soul_active {
            state
        } else {
            &norm_s
        };
        let key = SolverStateKey::from_state(key_state, self.ctx.max_steps);
        if let Some(&cached) = self.metrics_cache.lock().unwrap().get(&key) {
            return cached;
        }

        let Some(handle) = self.handle_norm.as_ref() else {
            let can_fin = self.finish_can_finish(state);
            return (can_fin, state.quality, 255);
        };

        let res = if state.heart_and_soul_active {
            let mut best_fin = false;
            let mut best_qub = -1i32;
            let mut best_slb = 255i32;
            for act in HS_CONSUMERS {
                if !is_action_legal(state, &self.ctx, act, false) {
                    continue;
                }
                let s_after = apply_action_outcome(state, &self.ctx, act, true);
                if s_after.is_completed(&self.ctx) {
                    best_fin = true;
                    best_qub = best_qub.max(self.ctx.target_quality.min(s_after.quality));
                    best_slb = best_slb.min(1);
                    continue;
                }
                if s_after.durability <= 0 || s_after.step >= self.ctx.max_steps {
                    continue;
                }
                let (sub_fin, sub_qub, sub_slb) =
                    self.query_norm_metrics(&with_normal_condition(&s_after));
                if sub_fin {
                    best_fin = true;
                    if sub_qub > best_qub {
                        best_qub = sub_qub;
                    }
                    if sub_slb < 255 && sub_slb + 1 < best_slb {
                        best_slb = sub_slb + 1;
                    }
                }
            }
            if best_qub < 0 {
                let mut stripped = *state;
                stripped.heart_and_soul_active = false;
                best_fin = handle.can_finish(&stripped);
                if best_fin {
                    best_qub = if stripped.quality >= self.ctx.target_quality {
                        self.ctx.target_quality
                    } else {
                        handle.quality_upper_bound(&stripped, None, 0)
                    };
                    best_slb = handle.step_lower_bound(&stripped, false, None, 0);
                } else {
                    best_qub = 0;
                    best_slb = 255;
                }
            }
            (best_fin, best_qub, best_slb)
        } else {
            let can_fin = handle.can_finish(&norm_s);
            if !can_fin {
                (false, 0, 255)
            } else {
                let qub = if norm_s.quality >= self.ctx.target_quality {
                    self.ctx.target_quality
                } else {
                    handle.quality_upper_bound(&norm_s, None, 0)
                };
                let slb = handle.step_lower_bound(&norm_s, false, None, 0);
                (true, qub, slb)
            }
        };

        let mut cache = self.metrics_cache.lock().unwrap();
        if cache.len() >= DEFAULT_METRICS_CACHE_CAP {
            cache.clear();
        }
        cache.insert(key, res);
        res
    }

    pub fn query_metrics(&self, state: &SimState) -> O1LookupMetrics {
        let (can_finish, quality_ub, step_lb) = self.query_norm_metrics(state);
        let finish_progress_ub = self.finish_upper_bound(state) as f64;
        O1LookupMetrics {
            can_finish,
            quality_ub,
            step_lb,
            finish_progress_ub,
        }
    }

    /// Strictly sound mathematical bounds returning `Some((value, p_succ))` or `None`.
    /// Never returns 0 merely because `can_finish == false`.
    pub fn hard_bounds(&self, state: &SimState) -> Option<(f64, f64)> {
        let tq = self.ctx.target_quality;
        if state.is_completed(&self.ctx) {
            let v = if state.quality >= tq {
                (1.0 - self.step_penalty * state.step as f64).max(0.0)
            } else {
                0.0
            };
            return Some((v, if state.quality >= tq { 1.0 } else { 0.0 }));
        }
        if state.durability <= 0 || state.step >= self.ctx.max_steps {
            return Some((0.0, 0.0));
        }
        if is_one_step_endgame_hopeless(state, &self.ctx) {
            return Some((0.0, 0.0));
        }
        if state.quality >= tq && self.finish_can_finish(state) {
            let (_, _, slb) = self.query_norm_metrics(state);
            let est_slb = if (1..255).contains(&slb) {
                slb
            } else {
                let rem_prog = (self.ctx.recipe.progress - state.progress).max(0) as f64;
                let denom = (self.ctx.base_progress as f64 * 1.8).max(1.0);
                (rem_prog / denom).ceil().max(1.0) as i32
            };
            let val = (1.0 - self.step_penalty * (state.step + est_slb) as f64).max(0.0);
            return Some((val, 1.0));
        }
        None
    }
}
