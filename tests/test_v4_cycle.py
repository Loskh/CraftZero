from pathlib import Path

import pytest
import yaml

from craftzero.cli.main import main
from craftzero.pipeline.artifacts import load, sha, training_model
from craftzero.v4 import cycle


def test_external_checkpoint_boundary(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(cycle, "execute", lambda cmd, opts: calls.append((cmd, opts)))
    assert main(["run", "--config", "configs/bootstrap.yaml"]) == 0
    assert [cmd for cmd, _ in calls] == [
        "prepare",
        "scenarios",
        "generate",
        "dataset",
        "train",
        "report",
    ]
    assert calls[2][1]["mode"] == "heuristic" and calls[4][1]["scratch"]
    for cfg in ["configs/train_v4.yaml", "configs/teacher.yaml"]:
        calls.clear()
        main(["run", "--config", cfg])
        assert [cmd for cmd, _ in calls] == ["prepare", "scenarios"]
        assert "Awaiting external" in capsys.readouterr().out
        with pytest.raises(ValueError, match="checkpoint"):
            cycle.run("generate", cfg, {})
        main(["generate", "--config", cfg, "--model", "parent.pt", "--budget", "17"])
        assert calls[-1][1]["model"] == "parent.pt"
        assert calls[-1][1]["budget"] == 17
        assert not any("best.pt" in str(x) for x in yaml.safe_load(Path(cfg).read_text())["steps"])


def test_fresh_training_resume_and_checkpoint_provenance(tmp_path):
    from craftzero.model.network import CraftResNetMLP
    from craftzero.v4.dataset import compile_data
    from craftzero.v4.sampling import generate_cases
    from craftzero.v4.teacher import generate

    folder, raw, data, trained = [tmp_path / k for k in ("cases", "raw", "data", "trained")]
    generate_cases(folder, 1, 2026)
    generate(folder, raw, dev=1, games=1, budget=3, solve_nodes=100)
    assert load(raw / "config.json")["model"] is None
    assert compile_data(raw, data) == compile_data(raw, data)
    args = [
        "train",
        "--scratch",
        "--out",
        str(trained),
        "--data",
        str(data),
        "--epochs",
        "1",
        "--device",
        "cpu",
    ]
    main(args)
    path = trained / "epoch-001.pt"
    before = sha(path)
    main(args)
    assert sha(path) == before
    assert not (trained / "best.pt").exists()
    assert [m["epoch"] for m in load(trained / "metrics.json")["history"]] == [0, 1]
    assert isinstance(training_model(path), CraftResNetMLP)
    old = tmp_path / "old.pt"
    CraftResNetMLP().save_checkpoint(old)
    with pytest.raises(ValueError, match="evaluation only"):
        training_model(old)
    shard = raw / "000000.json.gz"
    shard.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="changed"):
        compile_data(raw, data)
    with pytest.raises(ValueError, match="Damaged"):
        generate(folder, raw, dev=1, games=1, budget=3, solve_nodes=100)


def test_acceptance_uses_only_external_models_and_paired_512():
    cfg = yaml.safe_load(Path("configs/acceptance.yaml").read_text())
    steps = [x for x in cfg["steps"] if x["command"] == "evaluate"]
    assert {x["panel"] for x in steps} == {"val_7x", "test", "test_eye", "history"}
    assert all(x["seeds"] == 300 and x["sims"] == 512 for x in steps)
    assert all(cycle.needs_checkpoint("evaluate", x) for x in steps)
