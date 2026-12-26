#[derive(Debug, Clone, Copy)]
pub struct SearchConfig {
    pub num_simulations: usize,
    pub gumbel_max_considered: usize,
    pub gumbel_c_visit: f64,
    pub gumbel_c_scale: f64,
    pub gumbel_q_low_threshold: f64,
    pub gumbel_q_scale_cap: f64,
    pub c_puct: f64,
    pub fpu_reduction: f64,
    pub eval_batch_size: usize,
    pub virtual_loss: f64,
    pub reuse_tree: bool,
    pub use_transposition_table: bool,
    pub transposition_table_max_size: usize,
    pub prune_noop: bool,
    pub use_finish_solver: bool,
    pub step_penalty: f64,
    pub enforce_hs_consume: bool,
    pub prune_irrelevant_fa: bool,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            num_simulations: 192,
            gumbel_max_considered: 12,
            gumbel_c_visit: 50.0,
            gumbel_c_scale: 1.0,
            gumbel_q_low_threshold: 0.10,
            gumbel_q_scale_cap: 10.0,
            c_puct: 1.5,
            fpu_reduction: 0.2,
            eval_batch_size: 8,
            virtual_loss: 0.15,
            reuse_tree: true,
            use_transposition_table: true,
            transposition_table_max_size: 65_536,
            prune_noop: true,
            use_finish_solver: true,
            step_penalty: 1e-3,
            enforce_hs_consume: true,
            prune_irrelevant_fa: true,
        }
    }
}

impl SearchConfig {
    #[must_use]
    pub fn for_serve(sims: usize, step_penalty: f64) -> Self {
        Self {
            num_simulations: sims,
            gumbel_max_considered: if sims >= 128 { 12 } else { 8 },
            step_penalty,
            ..Self::default()
        }
    }
}
