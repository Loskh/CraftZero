//! Vector environments for policy learning. Each lane has its own random
//! stream, so scheduling does not affect trajectories. No solver is loaded.
mod context;

use std::slice;

use context::{CtxJson, sample_cond};
use craftzero_core::{
    Action, NUM_ACTIONS, SimContext, SimState, action_success_rate, apply_action_outcome,
    is_action_legal, legal_action_mask, next_condition_dist,
};
use craftzero_nn::policy::{POLICY_DIM, encode_policy, encode_policy_v2};
use rand::{Rng, SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use serde::Deserialize;

const STATS: usize = POLICY_DIM + NUM_ACTIONS;
const STRIDE: usize = STATS + 10;

const fn default_quality_ceiling() -> f32 {
    1.18
}

const fn default_feature_version() -> u8 {
    1
}

#[derive(Deserialize)]
struct Case {
    axis: String,
    ctx: CtxJson,
    miracle: String,
}
#[derive(Clone)]
struct Template {
    ctx: SimContext,
    miracle: bool,
}

#[derive(Deserialize)]
struct Curriculum {
    cases: Vec<Case>,
    #[serde(default)]
    long_progress: f32,
    #[serde(default)]
    leveling: f32,
    #[serde(default = "default_quality_ceiling")]
    quality_ceiling: f32,
    #[serde(default)]
    replay: Replay,
    #[serde(default = "default_feature_version")]
    feature_version: u8,
    #[serde(default)]
    condition_dropout: f32,
    /// Probability of redrawing Good and Excellent rates on regular 4-orb
    /// synthetic episodes.
    #[serde(default)]
    normal_jitter: f32,
}

#[derive(Default, Deserialize)]
struct Replay {
    /// Fraction of non-synthetic resets. Indices refer only to this Train pool.
    share: f32,
    indices: Vec<usize>,
}

struct Pool {
    cases: Vec<Template>,
    cap: Vec<usize>,
    high: Vec<usize>,
    short_durability: Vec<usize>,
    lower: Vec<usize>,
    early: Vec<usize>,
    long_progress: f32,
    leveling: f32,
    quality_ceiling: f32,
    replay: Replay,
    feature_version: u8,
    condition_dropout: f32,
    normal_jitter: f32,
}

struct Lane {
    rng: StdRng,
    game: Template,
    state: SimState,
    original: bool,
    long_task: bool,
    long_completed: u64,
    level_task: bool,
    level_completed: u64,
    replay_task: bool,
    replay_completed: u64,
}
struct Batch {
    workers: Option<rayon::ThreadPool>,
    pool: Pool,
    lanes: Vec<Lane>,
    training: bool,
}

impl Pool {
    fn from_json(json: &[u8], training: bool) -> Option<Self> {
        let (
            data,
            long_progress,
            leveling,
            quality_ceiling,
            replay,
            feature_version,
            condition_dropout,
            normal_jitter,
        ) = if json.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'{') {
            let cfg = serde_json::from_slice::<Curriculum>(json).ok()?;
            let has_curriculum = cfg.long_progress != 0.0
                || cfg.leveling != 0.0
                || cfg.quality_ceiling != default_quality_ceiling()
                || cfg.replay.share != 0.0
                || !cfg.replay.indices.is_empty()
                || cfg.condition_dropout != 0.0
                || cfg.normal_jitter != 0.0;
            if !(cfg.feature_version == 1 || cfg.feature_version == 2)
                || (!training && has_curriculum)
                || !(0.0..=1.0).contains(&cfg.long_progress)
                || !(0.0..=1.0).contains(&cfg.leveling)
                || cfg.long_progress + cfg.leveling > 1.0
                || !cfg.quality_ceiling.is_finite()
                || cfg.quality_ceiling <= 0.6
                || !(0.0..=1.0).contains(&cfg.replay.share)
                || !(0.0..=1.0).contains(&cfg.condition_dropout)
                || !(0.0..=1.0).contains(&cfg.normal_jitter)
                || (cfg.replay.share > 0.) == cfg.replay.indices.is_empty()
                || cfg.replay.indices.iter().any(|&i| i >= cfg.cases.len())
                || cfg.replay.indices.windows(2).any(|w| w[0] >= w[1])
            {
                return None;
            }
            (
                cfg.cases,
                cfg.long_progress,
                cfg.leveling,
                cfg.quality_ceiling,
                cfg.replay,
                cfg.feature_version,
                cfg.condition_dropout,
                cfg.normal_jitter,
            )
        } else {
            (
                serde_json::from_slice::<Vec<Case>>(json).ok()?,
                0.0,
                0.0,
                default_quality_ceiling(),
                Replay::default(),
                1,
                0.0,
                0.0,
            )
        };
        if data.is_empty() || training && data.iter().any(|x| x.axis != "train") {
            return None;
        }
        let mut cases = Vec::new();
        let mut cap = Vec::new();
        let mut high = Vec::new();
        let mut short_durability = Vec::new();
        let mut lower = Vec::new();
        let mut early = Vec::new();
        for row in data {
            let ctx = row.ctx.to_sim_context();
            if ctx.base_progress <= 0
                || ctx.base_quality <= 0
                || ctx.recipe.progress <= 0
                || ctx.recipe.durability <= 0
                || ctx.max_steps <= 0
                || ctx.target_quality <= 0
            {
                return None;
            }
            if ctx.stats.level == 100 && (ctx.recipe.is_expert || ctx.recipe.job_level >= 91) {
                cap.push(cases.len());
                if ctx.recipe.durability <= 40 {
                    short_durability.push(cases.len());
                }
                if ctx.stats.cp >= 670 {
                    high.push(cases.len());
                }
            }
            if ctx.stats.level < 100 {
                lower.push(cases.len());
                if ctx.stats.level < 50 {
                    early.push(cases.len());
                }
            }
            cases.push(Template {
                ctx,
                miracle: row.miracle == "start",
            });
        }
        if (leveling > 0. && (lower.is_empty() || leveling < 1. && cap.is_empty()))
            || (long_progress > 0. && cap.is_empty())
        {
            return None;
        }
        Some(Self {
            lower,
            early,
            leveling,
            cases,
            cap,
            high,
            short_durability,
            long_progress,
            quality_ceiling,
            replay,
            feature_version,
            condition_dropout,
            normal_jitter,
        })
    }
}

/// Match `SimContext::create` after changing `condition_probs`, so that
/// `next_condition_dist` samples what the observation reports.
fn rebuild_active_conditions(c: &mut SimContext) {
    c.active_conditions = c
        .recipe
        .condition_probs
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| {
            if p > 1e-9 {
                craftzero_core::Condition::from_u8(i as u8).map(|cond| (cond, p))
            } else {
                None
            }
        })
        .collect();
}

impl Lane {
    fn reset(&mut self, pool: &Pool, difficulty: f32, synthetic: f32) {
        let rng = &mut self.rng;
        let augment =
            (!pool.cap.is_empty() || pool.leveling == 1.) && rng.random::<f32>() < synthetic;
        // Keep the RNG stream identical for existing curricula.
        let choice = if augment && (pool.long_progress > 0. || pool.leveling > 0.) {
            rng.random::<f32>()
        } else {
            1.
        };
        self.long_task = choice < pool.long_progress;
        self.level_task = !self.long_task && choice < pool.long_progress + pool.leveling;
        self.replay_task =
            !augment && pool.replay.share > 0. && rng.random::<f32>() < pool.replay.share;
        let idx = if self.replay_task {
            let indices = &pool.replay.indices;
            indices[rng.random_range(0..indices.len())]
        } else if self.level_task {
            let group = if !pool.early.is_empty() && rng.random_bool(0.60) {
                &pool.early
            } else {
                &pool.lower
            };
            group[rng.random_range(0..group.len())]
        } else if augment {
            let bucket =
                if self.long_task && !pool.short_durability.is_empty() && rng.random_bool(0.7) {
                    &pool.short_durability
                } else if !pool.high.is_empty() && rng.random_bool(0.45) {
                    &pool.high
                } else {
                    &pool.cap
                };
            bucket[rng.random_range(0..bucket.len())]
        } else {
            rng.random_range(0..pool.cases.len())
        };
        self.game.clone_from(&pool.cases[idx]);
        self.original = !augment;
        let c = &mut self.game.ctx;
        if self.level_task {
            // Sample near a Train job. Never scale the stats, skill unlocks or
            // conditions. A synthetic recipe has no catalog identity.
            let scale = 0.55 + 0.45 * difficulty;
            let work = (c.recipe.progress as f32 * rng.random_range(0.7..1.55) * scale).round();
            let need = (c.target_quality - c.starting_quality).max(c.base_quality);
            let quality = (need as f32 * rng.random_range(0.65..1.8) * scale).round();
            c.recipe.recipe_id = None;
            c.recipe.progress = (work as i32).max(1);
            c.starting_quality = 0;
            c.target_quality = (quality as i32).max(1);
            c.recipe.quality = c.target_quality;
        } else if augment {
            // Synthetic tasks vary the required work in base-action units.
            // Keep the actual crafter, durability, unlocks and orb distribution
            // of a train template. They have no catalog identity.
            let p = if self.long_task {
                rng.random_range(39.0..95.0)
            } else if rng.random_bool(0.16) {
                rng.random_range(0.35..9.0)
            } else {
                rng.random_range(9.0..39.0)
            } * (0.35 + 0.65 * difficulty);
            let budget = c.stats.cp as f32 * 0.1
                + c.recipe.durability as f32 * 0.27
                + 8.
                + (c.stats.specialist as u8 as f32) * 4.
                - 0.9 * p;
            let q = if self.long_task {
                rng.random_range(0.5..17.0)
            } else {
                budget.max(10.)
                    * rng.random_range(0.6..pool.quality_ceiling)
                    * (0.24 + 0.76 * difficulty)
            };
            c.recipe.recipe_id = None;
            c.recipe.progress = (p * c.base_progress as f32).round().max(1.) as i32;
            c.starting_quality = 0;
            c.target_quality = (q * c.base_quality as f32).round().max(1.) as i32;
            c.recipe.quality = (c.target_quality as f32 * rng.random_range(1.0..1.25)) as i32;
            if pool.condition_dropout > 0.0
                && !c.recipe.force_normal
                && rng.random::<f32>() < pool.condition_dropout
            {
                let mut specials: Vec<usize> = (4..craftzero_core::NUM_CONDITIONS)
                    .filter(|&k| c.recipe.condition_probs[k] > 0.0)
                    .collect();
                if specials.len() >= 2 {
                    let drop_cnt = rng.random_range(1..specials.len());
                    for _ in 0..drop_cnt {
                        let pick = rng.random_range(0..specials.len());
                        let slot = specials.swap_remove(pick);
                        c.recipe.condition_probs[slot] = 0.0;
                        c.recipe.conditions_flag &= !(1u32 << slot);
                    }
                }
                // Reweight Good (slot 1) and active special conditions (4..11) on a continuous simplex,
                // keeping Excellent/Poor (slots 2..4) at their realistic base shares.
                let fixed_other = c.recipe.condition_probs[2] + c.recipe.condition_probs[3];
                let active_flex: Vec<usize> = std::iter::once(1usize)
                    .chain(4..craftzero_core::NUM_CONDITIONS)
                    .filter(|&k| c.recipe.condition_probs[k] > 0.0)
                    .collect();
                if !active_flex.is_empty() && c.recipe.condition_probs[0] > 0.0 {
                    let max_normal = (0.75_f64).min((1.0 - fixed_other - 0.05).max(0.30));
                    let normal_share = rng.random_range(0.30_f64..=max_normal);
                    let rem = (1.0 - fixed_other - normal_share).max(0.0);
                    let mut wsum = 0.0_f64;
                    let mut weights = Vec::with_capacity(active_flex.len());
                    for _ in &active_flex {
                        let w = rng.random_range(0.05_f64..1.0_f64);
                        weights.push(w);
                        wsum += w;
                    }
                    c.recipe.condition_probs[0] = normal_share;
                    for (&k, w) in active_flex.iter().zip(weights) {
                        c.recipe.condition_probs[k] = rem * (w / wsum);
                    }
                    // Frequent Good lets Observe + Tricks of the Trade farm CP, so cap its
                    // share and hand the excess to the active specials in proportion.
                    let excess = c.recipe.condition_probs[1] - 0.25;
                    let special: f64 = active_flex
                        .iter()
                        .filter(|&&k| k >= 4)
                        .map(|&k| c.recipe.condition_probs[k])
                        .sum();
                    if excess > 0.0 && special > 0.0 {
                        for &k in active_flex.iter().filter(|&&k| k >= 4) {
                            c.recipe.condition_probs[k] +=
                                excess * (c.recipe.condition_probs[k] / special);
                        }
                        c.recipe.condition_probs[1] = 0.25;
                    }
                } else {
                    let sum: f64 = c.recipe.condition_probs.iter().sum();
                    if sum > 1e-12 {
                        for p in &mut c.recipe.condition_probs {
                            *p /= sum;
                        }
                    }
                }
                // Rebuild active_conditions so next_condition_dist dynamics match x[71..82] exactly.
                rebuild_active_conditions(c);
            } else if pool.normal_jitter > 0.0
                && c.recipe.force_normal
                && c.recipe.condition_probs[1] > 0.0
                && c.recipe.condition_probs[2] > 0.0
                && c.recipe.condition_probs[3] == 0.0
                && (4..craftzero_core::NUM_CONDITIONS).all(|k| c.recipe.condition_probs[k] == 0.0)
                && rng.random::<f32>() < pool.normal_jitter
            {
                let good = rng.random_range(0.08_f64..=0.28);
                let exc = (good * rng.random_range(0.10_f64..=0.22)).clamp(0.01, 0.05);
                let mut p = [0.0_f64; craftzero_core::NUM_CONDITIONS];
                p[0] = 1.0 - good - exc;
                p[1] = good;
                p[2] = exc;
                c.recipe.condition_probs = p;
                rebuild_active_conditions(c);
            }
        }
        self.state = SimState::initial(c);
        self.state.material_miracle_available = self.game.miracle;
    }

    fn describe(&self, out: &mut [f32], feature_version: u8) {
        let c = &self.game.ctx;
        let enc = if feature_version == 2 {
            encode_policy_v2(&self.state, c)
        } else {
            encode_policy(&self.state, c)
        };
        out[..POLICY_DIM].copy_from_slice(&enc);
        for (y, legal) in
            out[POLICY_DIM..STATS]
                .iter_mut()
                .zip(legal_action_mask(&self.state, c, true))
        {
            *y = f32::from(u8::from(legal));
        }
    }

    fn step(&mut self, action: u8, out: &mut [f32]) -> Result<bool, ()> {
        let c = &self.game.ctx;
        let prev = self.state;
        let Some(a) = Action::from_u8(action) else {
            return Err(());
        };
        if !is_action_legal(&prev, c, a, true) {
            return Err(());
        }
        let ok = 100.0 * self.rng.random::<f64>() < action_success_rate(&prev, a) as f64;
        let after = apply_action_outcome(&prev, c, a, ok);
        let dist = next_condition_dist(
            prev.condition,
            &after,
            c,
            a,
            Some(prev.material_miracle_remaining_us),
        );
        self.state = after.with_condition(sample_cond(self.rng.random::<f64>(), &dist));
        let done = after.is_search_terminal(c);
        let completed = after.is_completed(c);
        let success = completed && after.quality >= c.target_quality;
        let q = (after.quality as f32 / c.target_quality as f32).min(1.);
        let p = (after.progress as f32 / c.recipe.progress as f32).min(1.);
        let potential = |s: &SimState| {
            0.16 * (s.progress as f32 / c.recipe.progress as f32).min(1.)
                + 0.48 * (s.quality as f32 / c.target_quality as f32).min(1.)
        };
        // Potential differences telescope over each episode (gamma=1).
        // Only terminal utility and the decision cost change the optimum.
        let delta = if done { 0. } else { potential(&after) } - potential(&prev);
        let terminal = if success {
            1.
        } else if completed {
            0.06 + 0.24 * q + 0.35 * q * q
        } else if done {
            -0.20 + 0.10 * p + 0.05 * q
        } else {
            0.
        };
        out[STATS..].copy_from_slice(&[
            terminal + delta,
            done as u8 as f32,
            success as u8 as f32,
            completed as u8 as f32,
            q,
            after.step as f32,
            self.original as u8 as f32,
            after.cp as f32,
            (after.step - prev.step) as f32,
            p,
        ]);
        self.long_completed += u64::from(self.long_task && done);
        self.level_completed += u64::from(self.level_task && done);
        self.replay_completed += u64::from(self.replay_task && done);
        Ok(done)
    }
}

impl Batch {
    fn new(
        pool: Pool,
        n: usize,
        seed: u64,
        training: bool,
        difficulty: f32,
        synthetic: f32,
    ) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let lanes = (0..n)
            .map(|i| {
                let game = pool.cases[i % pool.cases.len()].clone();
                let mut state = SimState::initial(&game.ctx);
                state.material_miracle_available = game.miracle;
                let mut lane = Lane {
                    rng: StdRng::seed_from_u64(if training {
                        rng.random()
                    } else {
                        seed + (i / pool.cases.len()) as u64
                    }),
                    game,
                    state,
                    original: true,
                    long_task: false,
                    long_completed: 0,
                    level_task: false,
                    level_completed: 0,
                    replay_task: false,
                    replay_completed: 0,
                };
                if training {
                    lane.reset(&pool, difficulty, synthetic)
                }
                lane
            })
            .collect();
        // Own and release worker threads with the batch. In particular, a
        // Windows DLL cannot leave global workers running at interpreter exit.
        let workers = if n < 128 || std::env::var("RAYON_NUM_THREADS").as_deref() == Ok("1") {
            None
        } else {
            rayon::ThreadPoolBuilder::new().build().ok()
        };
        Self {
            workers,
            pool,
            lanes,
            training,
        }
    }

    fn tick(
        &mut self,
        actions: Option<&[u8]>,
        out: &mut [f32],
        difficulty: f32,
        synthetic: f32,
    ) -> Result<(), ()> {
        let fv = self.pool.feature_version;
        let run = |(i, (lane, row)): (usize, (&mut Lane, &mut [f32]))| -> Result<(), ()> {
            if let Some(a) = actions {
                // Frozen validation lanes stop at their first terminal outcome.
                if !self.training && lane.state.is_search_terminal(&lane.game.ctx) {
                    return Ok(());
                }
                if lane.step(a[i], row)? {
                    if !self.training {
                        return Ok(());
                    }
                    lane.reset(&self.pool, difficulty, synthetic)
                }
            } else {
                row[STATS..].fill(0.);
            }
            lane.describe(row, fv);
            Ok(())
        };
        if let Some(workers) = &self.workers {
            workers.install(|| {
                self.lanes
                    .par_iter_mut()
                    .zip(out.par_chunks_exact_mut(STRIDE))
                    .enumerate()
                    .with_min_len(64)
                    .try_for_each(run)
            })
        } else {
            self.lanes
                .iter_mut()
                .zip(out.chunks_exact_mut(STRIDE))
                .enumerate()
                .try_for_each(run)
        }
    }
}

/// # Safety
/// `json` must be valid for `len` bytes. The caller owns the returned handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cz_env_create(
    json: *const u8,
    len: usize,
    n: usize,
    seed: u64,
    training: bool,
    difficulty: f32,
    synthetic: f32,
) -> *mut std::ffi::c_void {
    if json.is_null() || n == 0 || n > 1_000_000 {
        return std::ptr::null_mut();
    }
    let Some(pool) = Pool::from_json(unsafe { slice::from_raw_parts(json, len) }, training) else {
        return std::ptr::null_mut();
    };
    Box::into_raw(Box::new(Batch::new(
        pool, n, seed, training, difficulty, synthetic,
    )))
    .cast()
}

/// # Safety
/// A live, exclusively borrowed handle, a nullable actions array of N bytes
/// and a separate writable output of N * stride floats are required. The same
/// output buffer must be retained between calls for frozen validation lanes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cz_env_tick(
    handle: *mut std::ffi::c_void,
    actions: *const u8,
    out: *mut f32,
    n: usize,
    stride: usize,
    difficulty: f32,
    synthetic: f32,
) -> i32 {
    if handle.is_null() || out.is_null() || stride != STRIDE {
        return -1;
    }
    let batch = unsafe { &mut *handle.cast::<Batch>() };
    if batch.lanes.len() != n {
        return -1;
    }
    let out = unsafe { slice::from_raw_parts_mut(out, n * STRIDE) };
    let actions = (!actions.is_null()).then(|| unsafe { slice::from_raw_parts(actions, n) });
    if batch.tick(actions, out, difficulty, synthetic).is_ok() {
        0
    } else {
        -2
    }
}

/// Read back the configured upper multiplier for synthetic quality demands.
///
/// # Safety
/// The handle must be live and not concurrently stepped or freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cz_env_quality_ceiling(handle: *const std::ffi::c_void) -> f32 {
    let batch = unsafe { &*handle.cast::<Batch>() };
    batch.pool.quality_ceiling
}

/// Number of completed progress-heavy synthetic tasks across this batch.
///
/// # Safety
/// The handle must be live and not concurrently stepped or freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cz_env_long_completed(handle: *const std::ffi::c_void) -> u64 {
    let batch = unsafe { &*handle.cast::<Batch>() };
    batch.lanes.iter().map(|l| l.long_completed).sum()
}

/// Number of completed synthetic leveling tasks.
///
/// # Safety
/// The handle must be live and not concurrently stepped or freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cz_env_level_completed(handle: *const std::ffi::c_void) -> u64 {
    let batch = unsafe { &*handle.cast::<Batch>() };
    batch.lanes.iter().map(|l| l.level_completed).sum()
}

/// Completed games drawn from the additional Train subset.
///
/// # Safety
/// The handle must be live and not concurrently stepped or freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cz_env_replay_completed(handle: *const std::ffi::c_void) -> u64 {
    let batch = unsafe { &*handle.cast::<Batch>() };
    batch.lanes.iter().map(|l| l.replay_completed).sum()
}

/// # Safety
/// The handle must be null or uniquely owned and returned by cz_env_create.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cz_env_free(handle: *mut std::ffi::c_void) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle.cast::<Batch>()) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn fixture(axis: &str) -> Vec<u8> {
        serde_json::to_vec(&json!([{
            "axis":axis, "miracle":"off",
            "ctx":{
                "recipe":{
                    "name":"fixture", "rlvl":710, "progress":120, "quality":1000,
                    "durability":60, "progress_divider":100, "quality_divider":100,
                    "progress_modifier":100,"quality_modifier":100, "conditions_flag":15,
                    "is_expert":false, "condition_probs":[1.0,0.0,0.0,0.0],
                    "stellar_steady_hand_charges":0, "job_level":100
                },
                "stats":{
                    "craftsmanship":1000,"control":1000,"cp":600,"level":100,
                    "specialist":false,"delineations":0,"manipulation":true,"splendorous_buff":false
                },
                "starting_quality":0,"target_quality":200,"max_steps":80,
                "base_progress":100,"base_quality":100
            }
        }]))
        .unwrap()
    }

    #[test]
    fn remaining_time_and_observe_use_the_same_horizon() {
        for limit in [80, 128] {
            let mut data: serde_json::Value = serde_json::from_slice(&fixture("train")).unwrap();
            data[0]["ctx"]["max_steps"] = json!(limit);
            let pool = Pool::from_json(&serde_json::to_vec(&data).unwrap(), true).unwrap();
            let mut env = Batch::new(pool, 1, 100, false, 1., 0.);
            let mut out = [0.; STRIDE];
            for t in 0..limit {
                env.lanes[0].state.step = t;
                env.tick(None, &mut out, 1., 0.).unwrap();
                assert_eq!(out[15], (limit - t) as f32 / limit as f32);
                assert_eq!(
                    out[POLICY_DIM + Action::Observe as usize] > 0.,
                    t < limit - 1
                );
            }
        }
    }

    #[test]
    fn quality_ceiling_changes_only_ordinary_synthetic_quality() {
        let data = serde_json::from_slice::<serde_json::Value>(&fixture("train")).unwrap();
        let mut obj = json!({"cases": data, "long_progress": 0., "quality_ceiling": 1.55});
        let make = |obj: &serde_json::Value, synthetic| {
            let raw = serde_json::to_vec(obj).unwrap();
            let pool = Pool::from_json(&raw, true).unwrap();
            Batch::new(pool, 32, 123, true, 1., synthetic)
        };
        assert!(Pool::from_json(&serde_json::to_vec(&obj).unwrap(), false).is_none());
        let harder = make(&obj, 1.);
        let original = make(&obj, 0.);
        let baseline = make(&json!({"cases": data, "long_progress": 0.}), 1.);
        assert_eq!(baseline.pool.quality_ceiling, 1.18);
        assert_eq!(harder.pool.quality_ceiling, 1.55);
        let mut above = false;
        for ((base, hard), real) in baseline
            .lanes
            .iter()
            .zip(&harder.lanes)
            .zip(&original.lanes)
        {
            let a = &base.game.ctx;
            let b = &hard.game.ctx;
            assert_eq!(a.recipe.progress, b.recipe.progress);
            assert_eq!(a.stats.cp, b.stats.cp);
            assert_eq!(a.recipe.durability, b.recipe.durability);
            assert!(a.target_quality <= b.target_quality);
            assert_eq!(real.game.ctx.target_quality, 200);
            let budget = 60. + 60. * 0.27 + 8. - 0.9 * b.recipe.progress as f32 / 100.;
            above |= b.target_quality as f32 > budget * 118. + 2.;
        }
        assert!(above);
        obj["long_progress"] = json!(1.);
        let long = make(&obj, 1.);
        obj["quality_ceiling"] = json!(1.18);
        let control = make(&obj, 1.);
        for (a, b) in long.lanes.iter().zip(&control.lanes) {
            assert_eq!(a.game.ctx.target_quality, b.game.ctx.target_quality);
        }
        obj["quality_ceiling"] = json!(0.6);
        assert!(Pool::from_json(&serde_json::to_vec(&obj).unwrap(), true).is_none());
    }

    #[test]
    fn extra_progress_tasks_are_train_only_and_keep_the_template_stats() {
        let mut obj = json!({"cases":serde_json::from_slice::<serde_json::Value>(&fixture("train")).unwrap(),"long_progress":1.0});
        let data = serde_json::to_vec(&obj).unwrap();
        assert!(Pool::from_json(&data, false).is_none());
        let pool = Pool::from_json(&data, true).unwrap();
        let env = Batch::new(pool, 1, 17, true, 1., 1.);
        let lane = &env.lanes[0];
        let ctx = &lane.game.ctx;
        assert!(lane.long_task && !lane.original);
        assert!(ctx.recipe.progress >= 39 * ctx.base_progress);
        assert!(ctx.target_quality <= 17 * ctx.base_quality);
        assert_eq!(ctx.stats.cp, 600);
        assert_eq!(ctx.recipe.durability, 60);
        assert!(ctx.recipe.recipe_id.is_none());
        obj["long_progress"] = json!(1.01);
        assert!(Pool::from_json(&serde_json::to_vec(&obj).unwrap(), true).is_none());
    }

    #[test]
    fn leveling_curriculum_keeps_unlocks_and_rejects_missing_buckets() {
        let mut obj = json!({"cases":serde_json::from_slice::<serde_json::Value>(&fixture("train")).unwrap(),"long_progress":0.0, "leveling":1.0});
        assert!(Pool::from_json(&serde_json::to_vec(&obj).unwrap(), true).is_none());
        obj["cases"][0]["ctx"]["stats"]["level"] = json!(14);
        obj["cases"][0]["ctx"]["recipe"]["job_level"] = json!(13);
        let data = serde_json::to_vec(&obj).unwrap();
        assert!(Pool::from_json(&data, false).is_none());
        let env = Batch::new(Pool::from_json(&data, true).unwrap(), 8, 7, true, 1., 1.);
        for lane in &env.lanes {
            let ctx = &lane.game.ctx;
            assert!(lane.level_task && !lane.long_task && !lane.original);
            assert_eq!(ctx.stats.level, 14);
            assert_eq!(ctx.recipe.job_level, 13);
            assert_eq!(ctx.stats.cp, 600);
            assert_eq!(ctx.recipe.durability, 60);
            assert!(ctx.recipe.recipe_id.is_none());
        }
        obj["long_progress"] = json!(0.1);
        assert!(Pool::from_json(&serde_json::to_vec(&obj).unwrap(), true).is_none());
    }

    #[test]
    fn replay_only_resamples_real_train_cases_and_checks_indices() {
        let mut rows = serde_json::from_slice::<Vec<serde_json::Value>>(&fixture("train")).unwrap();
        rows.push(rows[0].clone());
        rows[1]["ctx"]["target_quality"] = json!(345);
        let mut cfg =
            json!({"cases":rows, "long_progress":0.0, "replay":{"share":1., "indices":[1]}});
        let data = serde_json::to_vec(&cfg).unwrap();
        assert!(Pool::from_json(&data, false).is_none());
        for augment in [0., 1.] {
            let pool = Pool::from_json(&data, true).unwrap();
            let env = Batch::new(pool, 32, 42, true, 1., augment);
            for lane in env.lanes {
                assert_eq!(lane.replay_task, augment == 0.);
                if lane.replay_task {
                    assert!(lane.original);
                    assert_eq!(lane.game.ctx.target_quality, 345);
                }
            }
        }
        for indices in [json!([]), json!([2]), json!([0, 0]), json!([1, 0])] {
            cfg["replay"]["indices"] = indices;
            assert!(Pool::from_json(&serde_json::to_vec(&cfg).unwrap(), true).is_none());
        }
        cfg["replay"]["indices"] = json!([1]);
        cfg["cases"][1]["axis"] = json!("unseen");
        assert!(Pool::from_json(&serde_json::to_vec(&cfg).unwrap(), true).is_none());
    }

    #[test]
    fn no_held_out_training_and_no_silent_action_substitution() {
        assert!(Pool::from_json(&fixture("gear"), true).is_none());
        let pool = Pool::from_json(&fixture("gear"), false).unwrap();
        let mut env = Batch::new(pool, 1, 17, false, 1., 0.);
        let mut out = [0.; STRIDE];
        env.tick(None, &mut out, 1., 0.).unwrap();
        assert_eq!(out[POLICY_DIM + Action::HeartAndSoul as usize], 0.);
        assert!(
            env.tick(Some(&[Action::HeartAndSoul as u8]), &mut out, 1., 0.)
                .is_err()
        );
        assert_eq!(env.lanes[0].state.step, 0);
    }

    #[test]
    fn threshold_features_are_not_action_filters() {
        let pool = Pool::from_json(&fixture("train"), true).unwrap();
        let mut env = Batch::new(pool, 2, 100, false, 1., 0.);
        let mut out = [0.; 2 * STRIDE];
        env.tick(None, &mut out, 1., 0.).unwrap();
        assert_eq!(out[82], 1.); // Basic synthesis finishes even below goal
        assert_eq!(out[10], 0.);
        assert_eq!(out[POLICY_DIM], 1.);
        let a = [Action::BasicSynthesis as u8, Action::Reflect as u8];
        env.tick(Some(&a), &mut out, 1., 0.).unwrap();
        assert_eq!(&out[STATS + 1..STATS + 4], &[1., 0., 1.]);
        assert_eq!(out[STRIDE + 10], 1.);
        let reward = out[STRIDE + STATS];
        env.tick(Some(&[0, 0]), &mut out, 1., 0.).unwrap();
        assert_eq!(&out[STATS + 1..STATS + 4], &[1., 0., 1.]);
        assert_eq!(&out[STRIDE + STATS + 1..STRIDE + STATS + 4], &[1., 1., 1.]);
        assert!((reward + out[STRIDE + STATS] - 1.).abs() < 1e-6);
    }

    #[test]
    fn condition_dropout_is_train_only_and_renormalizes_specials() {
        let mut rows = serde_json::from_slice::<Vec<serde_json::Value>>(&fixture("train")).unwrap();
        rows[0]["ctx"]["recipe"]["conditions_flag"] = json!((1u32 << 0) | (1u32 << 1) | (1u32 << 4) | (1u32 << 6) | (1u32 << 9) | (1u32 << 10));
        rows[0]["ctx"]["recipe"]["condition_probs"] = json!([0.4, 0.1, 0.0, 0.0, 0.15, 0.0, 0.15, 0.0, 0.0, 0.1, 0.1]);
        let mut obj = json!({"cases": rows, "condition_dropout": 1.0, "feature_version": 2});
        let data = serde_json::to_vec(&obj).unwrap();
        assert!(Pool::from_json(&data, false).is_none());
        let env = Batch::new(Pool::from_json(&data, true).unwrap(), 16, 123, true, 1., 1.);
        for lane in &env.lanes {
            let r = &lane.game.ctx.recipe;
            let active: Vec<usize> = (4..craftzero_core::NUM_CONDITIONS)
                .filter(|&k| r.condition_probs[k] > 0.0)
                .collect();
            assert!((1..=3).contains(&active.len()), "active specials: {active:?}");
            assert!((0.30..=0.75).contains(&r.condition_probs[0]));
            let sum: f64 = r.condition_probs.iter().sum();
            assert!((sum - 1.0).abs() < 1e-9, "sum={sum}");
            assert!(r.condition_probs[1] <= 0.25 + 1e-9, "Good={}", r.condition_probs[1]);
            for k in 4..craftzero_core::NUM_CONDITIONS {
                assert_eq!(r.condition_probs[k] > 0.0, (r.conditions_flag & (1u32 << k)) != 0);
            }
            // Verify simulator dynamics (active_conditions) match condition_probs exactly.
            let ac = &lane.game.ctx.active_conditions;
            let ac_sum: f64 = ac.iter().map(|&(_, p)| p).sum();
            assert!((ac_sum - 1.0).abs() < 1e-9, "active_conditions sum={ac_sum}");
            for &(cond, p) in ac {
                let k = cond as usize;
                assert!(
                    (r.condition_probs[k] - p).abs() < 1e-9,
                    "mismatch at slot {k}: {} vs {p}",
                    r.condition_probs[k]
                );
            }
            let expected_nonzero = r.condition_probs.iter().filter(|&&p| p > 1e-9).count();
            assert_eq!(ac.len(), expected_nonzero);
        }
        // Non-synthetic episodes must never mutate condition_probs
        let orig = Batch::new(Pool::from_json(&data, true).unwrap(), 8, 123, true, 1., 0.);
        for lane in &orig.lanes {
            let active = (4..craftzero_core::NUM_CONDITIONS)
                .filter(|&k| lane.game.ctx.recipe.condition_probs[k] > 0.0)
                .count();
            assert_eq!(active, 4);
        }
        obj["condition_dropout"] = json!(1.1);
        assert!(Pool::from_json(&serde_json::to_vec(&obj).unwrap(), true).is_none());
    }

    fn four_orb_rows() -> Vec<serde_json::Value> {
        let mut rows = serde_json::from_slice::<Vec<serde_json::Value>>(&fixture("train")).unwrap();
        rows[0]["ctx"]["recipe"]["force_normal"] = json!(true);
        rows[0]["ctx"]["recipe"]["condition_probs"] = json!([0.71, 0.25, 0.04, 0.0]);
        rows
    }

    #[test]
    fn normal_jitter_redraws_four_orb_rates_on_synthetic_training_tasks() {
        let mut obj = json!({"cases": four_orb_rows(), "normal_jitter": 1.0});
        let data = serde_json::to_vec(&obj).unwrap();
        assert!(Pool::from_json(&data, false).is_none());

        let env = Batch::new(Pool::from_json(&data, true).unwrap(), 64, 123, true, 1., 1.);
        let mut rates = Vec::new();
        for lane in &env.lanes {
            let r = &lane.game.ctx.recipe;
            let (good, exc) = (r.condition_probs[1], r.condition_probs[2]);
            assert!((0.08..=0.28).contains(&good), "Good={good}");
            assert!((0.01..=0.05).contains(&exc), "Excellent={exc}");
            assert!(r.condition_probs[3..].iter().all(|&p| p == 0.0));
            let sum: f64 = r.condition_probs.iter().sum();
            assert!((sum - 1.0).abs() < 1e-12, "sum={sum}");
            assert_eq!(r.conditions_flag, 15);
            let active: Vec<(usize, f64)> = lane
                .game
                .ctx
                .active_conditions
                .iter()
                .map(|&(cond, p)| (cond as usize, p))
                .collect();
            let expected: Vec<(usize, f64)> = r
                .condition_probs
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, p)| p > 1e-9)
                .collect();
            assert_eq!(active, expected);
            rates.push(good.to_bits());
        }
        rates.dedup();
        assert!(rates.len() > 1, "rates must vary between lanes");

        let original = Batch::new(Pool::from_json(&data, true).unwrap(), 8, 123, true, 1., 0.);
        for lane in &original.lanes {
            assert_eq!(
                lane.game.ctx.recipe.condition_probs[..3],
                [0.71, 0.25, 0.04]
            );
        }
        for invalid in [-0.1, 1.1] {
            obj["normal_jitter"] = json!(invalid);
            assert!(Pool::from_json(&serde_json::to_vec(&obj).unwrap(), true).is_none());
        }
    }

    #[test]
    fn disabled_or_ineligible_normal_jitter_leaves_the_rng_stream_alone() {
        let rollout = |obj: serde_json::Value| {
            let data = serde_json::to_vec(&obj).unwrap();
            let pool = Pool::from_json(&data, true).unwrap();
            let mut env = Batch::new(pool, 16, 5, true, 1., 1.);
            let mut out = vec![0.; 16 * STRIDE];
            let mut frames = Vec::new();
            for _ in 0..12 {
                env.tick(Some(&[Action::BasicSynthesis as u8; 16]), &mut out, 1., 1.)
                    .unwrap();
                frames.extend(out.iter().map(|x| x.to_bits()));
            }
            let next: Vec<u64> = env.lanes.iter_mut().map(|l| l.rng.random()).collect();
            (frames, next)
        };
        let four_orb = rollout(json!({"cases": four_orb_rows()}));
        assert_eq!(
            four_orb,
            rollout(json!({"cases": four_orb_rows(), "normal_jitter": 0.0}))
        );
        assert_ne!(
            four_orb,
            rollout(json!({"cases": four_orb_rows(), "normal_jitter": 1.0}))
        );

        let mut plain = four_orb_rows();
        plain[0]["ctx"]["recipe"]["force_normal"] = json!(false);
        assert_eq!(
            rollout(json!({"cases": plain})),
            rollout(json!({"cases": plain, "normal_jitter": 1.0}))
        );
    }

    #[test]
    fn terminal_reward_and_reset_observation_share_one_row() {
        let pool = Pool::from_json(&fixture("train"), true).unwrap();
        let mut env = Batch::new(pool, 1, 100, true, 1., 0.);
        let mut out = [0.; STRIDE];
        env.tick(Some(&[0]), &mut out, 1., 0.).unwrap();
        assert_eq!(&out[STATS + 1..STATS + 4], &[1., 0., 1.]);
        assert_eq!(out[11], 1.);
        assert_eq!(env.lanes[0].state.step, 0);
    }
}
