from pathlib import Path

import pytest
import yaml

from craftzero.v4.cycle import build_commands, compute_frontier_weights, evaluate_promotion


def test_v4_cycle_plan_and_gating():
    cfg = yaml.safe_load(Path("configs/train_v4.yaml").read_text())
    plan = build_commands(cfg, 1, cfg["initial"], [], 4)
    assert plan["train"][0] == "train"
    assert plan["train"][1] == f"{cfg['prefix']}01"
    assert "--warm" in plan["train"]
    assert plan["arena"][0] == "arena"
    assert "val_7x" in plan["arena"]

    with pytest.raises(ValueError):
        build_commands(cfg, 9, cfg["initial"], [], 4)

    cov = {
        "strata": {
            "train/mix/mechanism/production/hard": {"hit": 50, "games": 100},
            "train/mix/mechanism/cosmic/easy": {"hit": 95, "games": 100},
        }
    }
    w = compute_frontier_weights(cov, floor=0.85)
    assert w["production"] > w["cosmic"]

    champ = {
        "serve/recipe": {"macro": 0.84, "bust": 0.0, "steps": 30.0, "lost_guarantees": 0, "guaranteed_games": 100, "games": 100},
        "net/recipe": {"macro": 0.48, "bust": 0.0, "steps": 30.0, "lost_guarantees": 0, "guaranteed_games": 0, "games": 100},
    }
    better = {
        "serve/recipe": {"macro": 0.86, "bust": 0.0, "steps": 29.8, "lost_guarantees": 0, "guaranteed_games": 100, "games": 100},
        "net/recipe": {"macro": 0.49, "bust": 0.0, "steps": 29.8, "lost_guarantees": 0, "guaranteed_games": 0, "games": 100},
    }
    ok, _, _ = evaluate_promotion(better, champ, cfg["gating"])
    assert ok is True
