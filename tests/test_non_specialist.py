import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from craftzero.search.low_gear import O1OracleMetricsCache
from craftzero.search.mpc import MidstateContinuationOracle, MPCConfig
from craftzero.sim.constants import Action
from craftzero.sim.rules import is_action_legal
from craftzero.sim.state import SimState
from craftzero.v4.encoding import encode
from craftzero.v4.identity import context


def test_non_specialist_request_matches_training_features():
    path = Path(__file__).parent / "fixtures" / "non_specialist.json"
    fixture = json.loads(path.read_text(encoding="utf-8"))
    raw = fixture["request"]
    req = SimpleNamespace(
        recipe=SimpleNamespace(**raw["recipe"]),
        stats=SimpleNamespace(**{"manipulation": True, "splendorous_buff": False, **raw["stats"]}),
        starting_quality=raw.get("starting_quality", 0),
        target_quality=raw.get("target_quality"),
    )
    ctx = context(req)
    state = SimState(**raw["state"])
    with MidstateContinuationOracle(MPCConfig(threads=1, use_adversarial=False)) as oracle:
        oracle.prepare_scenario(ctx)
        metrics = O1OracleMetricsCache(oracle).query_metrics(state, ctx)
        features = encode(state, ctx, metrics)
    np.testing.assert_array_equal(features, np.asarray(fixture["features"], dtype=np.float32))
    assert features[67] == 1
    for action in (Action.HEART_AND_SOUL, Action.CAREFUL_OBSERVATION, Action.QUICK_INNOVATION):
        assert not is_action_legal(state, ctx, action)
