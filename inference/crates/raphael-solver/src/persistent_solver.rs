use std::mem::ManuallyDrop;

use bump_scope::BumpPool;
use raphael_sim::SimulationState;
use web_time::Instant;

use crate::finish_solver::FinishSolverStats;
use crate::macro_solver::{MacroSolverStats, SolveOptions, SolveOutcome, solve_from_with_solvers};
use crate::quality_upper_bound_solver::QualityUbSolverStats;
use crate::step_lower_bound_solver::StepLbSolverStats;
use crate::utils::AtomicFlag;
use crate::{FinishSolver, QualityUbSolver, SolverException, SolverSettings, StepLbSolver};

#[derive(Debug, Clone, Copy, Default)]
pub struct PersistentSolverStats {
    pub finish_solver_stats: FinishSolverStats,
    pub quality_ub_stats: QualityUbSolverStats,
    pub step_lb_stats: StepLbSolverStats,
    pub precompute_finish_us: u64,
    pub precompute_qub_us: u64,
    pub precompute_slb_us: u64,
    pub precompute_total_us: u64,
    pub durability_cost: u16,
    pub precomputed_max_cp: u16,
}

pub struct PersistentSolver {
    settings: SolverSettings,
    finish_solver: FinishSolver,
    quality_ub_solver: ManuallyDrop<QualityUbSolver<'static>>,
    step_lb_solver: ManuallyDrop<StepLbSolver<'static>>,
    interrupt_signal: AtomicFlag,
    last_stats: MacroSolverStats,
    precompute_finish_us: u64,
    precompute_qub_us: u64,
    precompute_slb_us: u64,
    precompute_total_us: u64,
    // Dropped last in Drop impl after quality_ub_solver and step_lb_solver.
    allocator_raw: *mut BumpPool,
    extra_cp_headroom: u16,
    disable_iq_quality_lut: bool,
}

// Safety: BumpPool, QualityUbSolver, StepLbSolver, and FinishSolver are Send + Sync;
// `allocator_raw` is uniquely owned by `PersistentSolver` and dropped after all references.
unsafe impl Send for PersistentSolver {}
unsafe impl Sync for PersistentSolver {}

impl Drop for PersistentSolver {
    fn drop(&mut self) {
        unsafe {
            ManuallyDrop::drop(&mut self.step_lb_solver);
            ManuallyDrop::drop(&mut self.quality_ub_solver);
            drop(Box::from_raw(self.allocator_raw));
        }
    }
}

impl PersistentSolver {
    pub fn create(
        settings: SolverSettings,
        extra_cp_headroom: u16,
        disable_iq_quality_lut: bool,
    ) -> Result<Self, SolverException> {
        let total_t0 = Instant::now();
        let allocator_raw = Box::into_raw(Box::new(BumpPool::default()));
        let allocator_ref: &'static BumpPool = unsafe { &*allocator_raw };
        let interrupt_signal = AtomicFlag::new();

        let finish_solver = FinishSolver::new(settings);
        let quality_ub_solver = ManuallyDrop::new(QualityUbSolver::new_midstate(
            settings,
            interrupt_signal.clone(),
            allocator_ref,
            extra_cp_headroom,
            disable_iq_quality_lut,
        ));
        let step_lb_solver = ManuallyDrop::new(StepLbSolver::new_midstate(
            settings,
            interrupt_signal.clone(),
            allocator_ref,
            disable_iq_quality_lut,
        ));

        let mut solver = Self {
            settings,
            finish_solver,
            quality_ub_solver,
            step_lb_solver,
            interrupt_signal,
            last_stats: MacroSolverStats::default(),
            precompute_finish_us: 0,
            precompute_qub_us: 0,
            precompute_slb_us: 0,
            precompute_total_us: 0,
            allocator_raw,
            extra_cp_headroom,
            disable_iq_quality_lut,
        };

        let t_fin = Instant::now();
        solver.finish_solver.precompute()?;
        solver.precompute_finish_us = t_fin.elapsed().as_micros() as u64;

        let t_qub = Instant::now();
        solver.quality_ub_solver.precompute()?;
        solver.precompute_qub_us = t_qub.elapsed().as_micros() as u64;

        let initial_state = SimulationState::new(&solver.settings.simulator_settings);
        let mut q_shard = solver.quality_ub_solver.create_shard();
        let initial_qub = q_shard.quality_upper_bound(initial_state)?;
        let q_solved = q_shard.solved_states();
        solver.quality_ub_solver.extend_solved_states(q_solved);

        let t_slb = Instant::now();
        if initial_qub >= solver.settings.max_quality() {
            solver.step_lb_solver.precompute()?;
        }
        solver.step_lb_solver.freeze_for_inference();
        solver.precompute_slb_us = t_slb.elapsed().as_micros() as u64;
        solver.precompute_total_us = total_t0.elapsed().as_micros() as u64;

        Ok(solver)
    }

    pub fn save_to_writer<W: std::io::Write>(&self, writer: W) -> std::io::Result<()> {
        use std::io::{BufWriter, Write};
        let mut enc = BufWriter::with_capacity(1024 * 1024, writer);
        crate::cache_io::write_header(
            &mut enc,
            self.settings,
            self.extra_cp_headroom,
            self.disable_iq_quality_lut,
        )?;
        self.finish_solver.save_cache(&mut enc)?;
        self.quality_ub_solver.save_cache(&mut enc)?;
        self.step_lb_solver.save_cache(&mut enc)?;
        enc.flush()
    }

    pub fn load_from_reader<R: std::io::Read>(
        settings: SolverSettings,
        extra_cp_headroom: u16,
        disable_iq_quality_lut: bool,
        reader: R,
    ) -> Result<Self, String> {
        use std::io::BufReader;
        let t0 = Instant::now();
        let mut dec = BufReader::with_capacity(1024 * 1024, reader);
        crate::cache_io::read_and_verify_header(
            &mut dec,
            settings,
            extra_cp_headroom,
            disable_iq_quality_lut,
        )?;

        let allocator_raw = Box::into_raw(Box::new(BumpPool::default()));
        let allocator_ref: &'static BumpPool = unsafe { &*allocator_raw };
        let interrupt_signal = AtomicFlag::new();

        let finish_solver = FinishSolver::new(settings);
        let quality_ub_solver = ManuallyDrop::new(QualityUbSolver::new_midstate(
            settings,
            interrupt_signal.clone(),
            allocator_ref,
            extra_cp_headroom,
            disable_iq_quality_lut,
        ));
        let step_lb_solver = ManuallyDrop::new(StepLbSolver::new_midstate(
            settings,
            interrupt_signal.clone(),
            allocator_ref,
            disable_iq_quality_lut,
        ));

        let mut solver = Self {
            settings,
            finish_solver,
            quality_ub_solver,
            step_lb_solver,
            interrupt_signal,
            last_stats: MacroSolverStats::default(),
            precompute_finish_us: 0,
            precompute_qub_us: 0,
            precompute_slb_us: 0,
            precompute_total_us: 0,
            allocator_raw,
            extra_cp_headroom,
            disable_iq_quality_lut,
        };

        let t_f = Instant::now();
        solver
            .finish_solver
            .load_cache(&mut dec)
            .map_err(|e| format!("failed to load finish cache: {e}"))?;
        solver.precompute_finish_us = t_f.elapsed().as_micros() as u64;

        let t_q = Instant::now();
        solver
            .quality_ub_solver
            .load_cache(&mut dec)
            .map_err(|e| format!("failed to load qub cache: {e}"))?;
        solver.precompute_qub_us = t_q.elapsed().as_micros() as u64;

        let t_s = Instant::now();
        solver
            .step_lb_solver
            .load_cache(&mut dec)
            .map_err(|e| format!("failed to load slb cache: {e}"))?;
        solver.step_lb_solver.freeze_for_inference();
        solver.precompute_slb_us = t_s.elapsed().as_micros() as u64;
        solver.precompute_total_us = t0.elapsed().as_micros() as u64;
        Ok(solver)
    }

    pub fn settings(&self) -> &SolverSettings {
        &self.settings
    }

    pub fn durability_cost(&self) -> u16 {
        self.quality_ub_solver.durability_cost()
    }

    pub fn can_finish_readonly(&self, state: &SimulationState) -> Option<bool> {
        self.finish_solver.can_finish_readonly(state)
    }

    pub fn can_finish(&mut self, state: &SimulationState) -> Result<bool, SolverException> {
        self.finish_solver.can_finish_mut(state)
    }

    pub fn quality_upper_bound_readonly(&self, state: SimulationState) -> Option<u16> {
        self.quality_ub_solver.quality_upper_bound_readonly(state)
    }

    pub fn quality_upper_bound(&mut self, state: SimulationState) -> Result<u16, SolverException> {
        let mut shard = self.quality_ub_solver.create_shard();
        let val = shard.quality_upper_bound(state)?;
        let solved = shard.solved_states();
        self.quality_ub_solver.extend_solved_states(solved);
        Ok(val)
    }

    /// Stable across probes, exact queries and concurrent games sharing this solver.
    pub fn step_lower_bound_readonly(&self, state: SimulationState) -> Result<u8, SolverException> {
        let shard = self.step_lb_solver.inference_shard();
        shard.step_lower_bound(state, 0)
    }

    pub fn step_lower_bound_exact(&mut self, state: SimulationState) -> Result<u8, SolverException> {
        self.step_lb_solver.step_lower_bound(state, 0)
    }

    pub fn solve_from(
        &mut self,
        state: SimulationState,
        options: SolveOptions,
    ) -> Result<SolveOutcome, SolverException> {
        solve_from_with_solvers(
            self.settings,
            &mut self.finish_solver,
            &mut self.quality_ub_solver,
            &mut self.step_lb_solver,
            &self.interrupt_signal,
            state,
            options,
            &mut self.last_stats,
        )
    }

    pub fn stats(&self) -> PersistentSolverStats {
        PersistentSolverStats {
            finish_solver_stats: self.finish_solver.runtime_stats(),
            quality_ub_stats: self.quality_ub_solver.runtime_stats(),
            step_lb_stats: self.step_lb_solver.runtime_stats(),
            precompute_finish_us: self.precompute_finish_us,
            precompute_qub_us: self.precompute_qub_us,
            precompute_slb_us: self.precompute_slb_us,
            precompute_total_us: self.precompute_total_us,
            durability_cost: self.quality_ub_solver.durability_cost(),
            precomputed_max_cp: self.quality_ub_solver.precomputed_max_cp(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use raphael_sim::{Action, ActionMask, Settings};

    #[test]
    fn persistent_solver_disk_cache_roundtrip_matches_fresh() {
        let settings = SolverSettings {
            simulator_settings: Settings {
                max_cp: 620,
                max_durability: 70,
                max_progress: 5000,
                max_quality: 12000,
                base_progress: 300,
                base_quality: 280,
                job_level: 100,
                allowed_actions: ActionMask::all().remove(Action::TrainedEye),
                adversarial: false,
                backload_progress: false,
                stellar_steady_hand_charges: 0,
            },
            allow_non_max_quality_solutions: true,
        };
        let fresh = PersistentSolver::create(settings, 0, true).expect("create fresh");
        let mut buf = Vec::new();
        fresh.save_to_writer(&mut buf).expect("save cache");
        assert!(!buf.is_empty());

        let mut loaded =
            PersistentSolver::load_from_reader(settings, 0, true, buf.as_slice())
                .expect("load cache");

        let init = SimulationState::new(&settings.simulator_settings);
        assert_eq!(
            fresh.can_finish_readonly(&init),
            loaded.can_finish_readonly(&init)
        );
        assert_eq!(
            fresh.quality_upper_bound_readonly(init),
            loaded.quality_upper_bound_readonly(init)
        );
        assert_eq!(
            fresh.step_lower_bound_readonly(init).unwrap(),
            loaded.step_lower_bound_readonly(init).unwrap()
        );
        let sol = loaded
            .solve_from(init, SolveOptions::default())
            .expect("solve from loaded cache");
        assert!(sol.optimal);
        assert!(!sol.actions.is_empty());

        assert_eq!(
            fresh.step_lower_bound_readonly(init).unwrap(),
            loaded.step_lower_bound_readonly(init).unwrap()
        );
        let mut old = buf.clone();
        old[..8].copy_from_slice(b"CZSC0003");
        assert!(PersistentSolver::load_from_reader(settings, 0, true, old.as_slice()).is_err());

        // Verify truncated/corrupted buffers fail cleanly without panicking.
        assert!(
            PersistentSolver::load_from_reader(settings, 0, true, &buf[..buf.len() / 2]).is_err()
        );
        assert!(PersistentSolver::load_from_reader(settings, 0, true, &buf[..16]).is_err());
    }

    #[test]
    #[ignore]
    fn bench_cache_breakdown() {
        let cases: [(&str, Settings, u16); 3] = [
            (
                "37391 (Cosmic)",
                Settings {
                    max_cp: 749,
                    max_durability: 80,
                    max_progress: 7200,
                    max_quality: 21690,
                    base_progress: 309,
                    base_quality: 286,
                    job_level: 100,
                    allowed_actions: ActionMask::all()
                        .remove(Action::TrainedEye)
                        .remove(Action::HeartAndSoul)
                        .remove(Action::QuickInnovation),
                    adversarial: false,
                    backload_progress: false,
                    stellar_steady_hand_charges: 0,
                },
                100,
            ),
            (
                "36208 (Expert)",
                Settings {
                    max_cp: 728,
                    max_durability: 60,
                    max_progress: 9300,
                    max_quality: 21375,
                    base_progress: 314,
                    base_quality: 323,
                    job_level: 100,
                    allowed_actions: ActionMask::all()
                        .remove(Action::TrainedEye)
                        .remove(Action::HeartAndSoul)
                        .remove(Action::QuickInnovation),
                    adversarial: false,
                    backload_progress: false,
                    stellar_steady_hand_charges: 0,
                },
                110,
            ),
            (
                "37002 (Heavy Expert)",
                Settings {
                    max_cp: 791,
                    max_durability: 55,
                    max_progress: 10200,
                    max_quality: 25110,
                    base_progress: 322,
                    base_quality: 337,
                    job_level: 100,
                    allowed_actions: ActionMask::all().remove(Action::TrainedEye),
                    adversarial: false,
                    backload_progress: false,
                    stellar_steady_hand_charges: 0,
                },
                110,
            ),
        ];

        for (name, sim, headroom) in cases {
            let settings = SolverSettings {
                simulator_settings: sim,
                allow_non_max_quality_solutions: true,
            };
            let t0 = Instant::now();
            let solver = PersistentSolver::create(settings, headroom, true).unwrap();
            let build_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let tmp_path = std::env::temp_dir().join(format!(
                "craftzero_czsc3_bench_{}.czcache",
                sim.max_progress
            ));

            let t_save = Instant::now();
            let mut mem_buf = Vec::new();
            solver.save_to_writer(&mut mem_buf).unwrap();
            let save_mem_ms = t_save.elapsed().as_secs_f64() * 1000.0;

            std::fs::write(&tmp_path, &mem_buf).unwrap();

            let t_load_mem = Instant::now();
            let loaded_mem =
                PersistentSolver::load_from_reader(settings, headroom, true, mem_buf.as_slice())
                    .unwrap();
            let load_mem_ms = t_load_mem.elapsed().as_secs_f64() * 1000.0;

            let t_load_disk = Instant::now();
            let file = std::fs::File::open(&tmp_path).unwrap();
            let loaded_disk =
                PersistentSolver::load_from_reader(settings, headroom, true, file).unwrap();
            let load_disk_ms = t_load_disk.elapsed().as_secs_f64() * 1000.0;

            let _ = std::fs::remove_file(&tmp_path);

            // Verify exact parity on initial state & midstates
            let init = SimulationState::new(&sim);
            assert_eq!(
                solver.can_finish_readonly(&init),
                loaded_mem.can_finish_readonly(&init)
            );
            assert_eq!(
                solver.quality_upper_bound_readonly(init),
                loaded_mem.quality_upper_bound_readonly(init)
            );
            assert_eq!(
                solver.quality_upper_bound_readonly(init),
                loaded_disk.quality_upper_bound_readonly(init)
            );
            assert_eq!(
                solver.step_lower_bound_readonly(init).unwrap(),
                loaded_disk.step_lower_bound_readonly(init).unwrap()
            );

            eprintln!(
                "=== {name} ===\n  size={:.1}MB  cold_build={build_ms:.1}ms  save_mem={save_mem_ms:.1}ms  load_mem={load_mem_ms:.1}ms  load_disk={load_disk_ms:.1}ms  speedup={:.1}x",
                mem_buf.len() as f64 / 1048576.0,
                build_ms / load_disk_ms.max(0.1),
            );
        }
    }
}
