from dataclasses import replace

from craftzero.search import LowGearSearchConfig, MPCConfig


class NodeBudgetConfig(LowGearSearchConfig):
    """Keep all MPC handoffs, but compare the same amount of solver work."""

    def to_mpc_config(self) -> MPCConfig:
        return replace(
            super().to_mpc_config(),
            initial_max_nodes=200_000,
            initial_timeout_ms=0,
            initial_adv_timeout_ms=0,
            midstate_timeout_ms=0,
            improve_timeout_ms=0,
            low_gear_timeout_ms=0,
            normal_adv_upgrade_timeout_ms=0,
            turn_budget_ms=float("inf"),
            improve_turn_budget_ms=float("inf"),
            low_gear_turn_budget_ms=float("inf"),
        )
