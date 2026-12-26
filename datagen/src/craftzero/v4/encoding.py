"""Canonical `cz-v4.1` (`kind=C`, 131-dim, 38-action) feature schema."""

from functools import lru_cache

import numpy as np

from craftzero.model.encoder import ENCODER_KIND, SCHEMA, StateEncoder
from craftzero.sim.conditions import VERSION
from craftzero.sim.constants import ACTION_NAMES, Action, Condition

ACTIONS = tuple(ACTION_NAMES[a][0] for a in Action)
TIMERS = "muscle_memory waste_not veneration innovation great_strides manipulation final_appraisal steady_hand".split()


@lru_cache(maxsize=1)
def names() -> tuple[str, ...]:
    n = """progress missing_progress progress_units quality missing_quality quality_units
        durability dur80 cp cp800 step opening base_progress base_quality max_dur max_cp
        log_progress log_quality miracle_available specialist miracle_time mission_charges""".split()
    n += ["current_" + c.name for c in Condition]
    n += ["base_" + c.name for c in Condition]
    n += ["iq", "max_iq", *TIMERS, *["has_" + k for k in TIMERS]]
    n += """perfection perfection_used heart heart_used quick_used observations_left charges expedience
        combo_none combo_basic combo_standard combo_observe effective_dur effective_dur80 progress_mult quality_mult
        dur_margin cp_margin one_shot pliant sturdy malleable favorable centered primed forced_next
        player_level level_gap trained_eye start_quality objective_quality objective_hq objective_fast objective_tiers
        tier1 tier2 tier3 basic_syn careful_syn groundwork rapid basic_touch prep_touch byregot delicate_p delicate_q
        metrics can_finish target_ratio quality_target target_gap qub qub_gap qub_units qub_reaches slb slb_valid finish_ub""".split()
    n += ["next_" + c.name for c in Condition]
    assert len(n) == 131
    return tuple(n)


def schema() -> dict[str, object]:
    return dict(
        version=SCHEMA,
        kind=ENCODER_KIND,
        inputs=list(names()),
        actions=list(ACTIONS),
        conditions=VERSION,
    )


def compatible_schema(saved) -> bool:
    """Check tensor/action compatibility while allowing condition table updates."""
    if not isinstance(saved, dict):
        return False
    expected = schema()
    return (
        all(saved.get(k) == expected[k] for k in ("version", "kind", "inputs", "actions"))
        and isinstance(saved.get("conditions"), str)
        and bool(saved["conditions"])
    )


def encode(state, ctx, metrics) -> np.ndarray:
    return StateEncoder.encode(state, ctx, metrics)
