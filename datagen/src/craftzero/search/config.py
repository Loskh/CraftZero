from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SearchConfig:
    """Canonical Gumbel-Max DAG MCTS configuration (Track 1 + Track 2 baked in)."""

    num_simulations: int = 192
    gumbel_max_considered: int = 12
    gumbel_c_visit: float = 50.0
    gumbel_c_scale: float = 1.0
    gumbel_q_low_threshold: float = 0.10
    gumbel_q_scale_cap: float = 10.0
    c_puct: float = 1.5
    fpu_reduction: float = 0.2
    eval_batch_size: int = 8
    virtual_loss: float = 0.15
    reuse_tree: bool = True
    use_transposition_table: bool = True
    transposition_table_max_size: int = 65_536
    prune_noop: bool = True
    use_finish_solver: bool = True
