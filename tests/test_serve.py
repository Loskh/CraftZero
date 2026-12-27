import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from fastapi.testclient import TestClient

from craftzero import serve
from craftzero.cli.main import build_parser
from craftzero.model.network import CraftResNetMLP, NetworkConfig
from craftzero.search.low_gear import O1OracleMetricsCache
from craftzero.search.mpc import MidstateContinuationOracle, MPCConfig
from craftzero.sim.conditions import VERSION as RULES_VERSION
from craftzero.sim.constants import Action, ComboState, Condition
from craftzero.sim.recipe import CrafterStats, SimContext
from craftzero.sim.rules import apply_observed_transition, is_action_legal
from craftzero.sim.state import SimState
from craftzero.v4 import handoff as handoff_mod
from craftzero.v4.encoding import encode
from craftzero.v4.identity import catalog, context


def _tiny_ckpt(tmp_path, name="tiny_v4.pt", extra_meta=None):
    model = CraftResNetMLP(NetworkConfig(hidden_dim=32, num_blocks=1))
    ckpt = tmp_path / name
    model.save_checkpoint(ckpt, extra_meta=extra_meta or {"training": {"name": "exit44_test"}, "epoch": 4})
    return ckpt


def test_non_specialist_request_matches_training_features():
    path = Path(__file__).parent / "fixtures" / "non_specialist.json"
    fixture = json.loads(path.read_text(encoding="utf-8"))
    req = serve.AdviseRequest.model_validate(fixture["request"])
    ctx = context(req)
    state = SimState(**req.state.model_dump())
    with MidstateContinuationOracle(MPCConfig(threads=1, use_adversarial=False)) as oracle:
        oracle.prepare_scenario(ctx)
        metrics = O1OracleMetricsCache(oracle).query_metrics(state, ctx)
        features = encode(state, ctx, metrics)
    np.testing.assert_array_equal(features, np.asarray(fixture["features"], dtype=np.float32))
    assert features[67] == 1
    for action in (Action.HEART_AND_SOUL, Action.CAREFUL_OBSERVATION, Action.QUICK_INNOVATION):
        assert not is_action_legal(state, ctx, action)


def test_advise_separates_quality_targets_and_specialist_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(serve.CraftResNetMLP, "load_checkpoint", Mock(return_value=(Mock(), {})))
    oracle = Mock()
    monkeypatch.setattr(serve, "MidstateContinuationOracle", Mock(return_value=oracle))
    monkeypatch.setattr(serve, "NeuralRaphaelEvaluator", Mock())
    app = serve.create_serve_app("unused.pt", log_dir=tmp_path)
    advise = next(route.endpoint for route in app.routes if route.path == "/advise")
    recipe = serve.RecipePayload(
        is_expert=True, durability=70, quality=12000, progress=5000,
        quality_modifier=100, quality_divider=180, progress_modifier=100, progress_divider=170,
    )
    stats = serve.StatsPayload(craftsmanship=5000, control=4900, cp=600)
    req = serve.AdviseRequest(recipe=recipe, stats=stats, state=serve.StatePayload(progress=5000))
    advise(req)
    req.target_quality = 7500
    advise(req)
    req.stats.specialist = True
    advise(req)
    req.stats.specialist = False
    advise(req)
    contexts = [call.args[0] for call in oracle.prepare_scenario.call_args_list]
    assert [(ctx.target_quality, ctx.stats.specialist) for ctx in contexts] == [
        (12000, False), (7500, False), (7500, True),
    ]
    req.state = serve.StatePayload(step=12, progress=4800, quality=7500)
    response = advise(req)
    assert response.action == int(Action.BASIC_SYNTHESIS)
    assert response.sims == 0
    assert response.sims_executed == 0
    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.post("/advise", json={}).status_code == 422
        oracle.prepare_scenario.side_effect = RuntimeError("solver failed")
        req.target_quality = 8000
        assert client.post("/advise", json=req.model_dump()).status_code == 500
    records = [
        json.loads(line)
        for file in sorted(tmp_path.glob("*.jsonl"))
        for line in file.read_text(encoding="utf-8").splitlines()
    ]
    assert [r["status"] for r in records] == [200] * 5 + [422, 500]
    assert records[4]["decision_source"] == "finish"
    assert records[6]["error"] == "solver failed"


def test_http_422_and_health_and_v4_logs(tmp_path):
    ckpt = _tiny_ckpt(tmp_path)
    app = serve.create_serve_app(ckpt, default_sims=8, oracle_threads=1, log_dir=tmp_path / "logs")
    spec = catalog().to_recipe_spec(37391)
    payload = {
        "schema_version": 4,
        "craft_id": "craft-1",
        "state_source": "readback",
        "action_count": 1,
        "observed_action": "Observe",
        "recipe": asdict(spec),
        "stats": {"craftsmanship": 5140, "control": 4585, "cp": 565, "level": 100, "specialist": False},
        "starting_quality": 2410,
        "target_quality": 16870,
        "state": {
            "step": 1,
            "progress": 0,
            "quality": 2410,
            "durability": spec.durability,
            "cp": 558,
            "condition": 0,
            "combo": int(ComboState.OBSERVE),
            "material_miracle_available": True,
            "material_miracle_remaining_seconds": 0.0,
        },
        "sims": 8,
    }
    with TestClient(app, raise_server_exceptions=False) as client:
        health = client.get("/health").json()
        assert health["status"] == "ok"
        assert health["model"]["encoder"] == "C"
        assert health["model"]["input_dim"] == 131
        assert health["model"]["num_actions"] == 38
        assert health["server"]["rules_version"] == RULES_VERSION

        r1 = client.post("/advise", json=payload)
        assert r1.status_code == 200, r1.text
        assert r1.json()["meta"]["cache_hit"] is False
        assert r1.json()["meta"]["miracle_available_effective"] is True

        for step, source in ((80, "preview"), (81, "readback")):
            capped = dict(payload, state_source=source, state=dict(payload["state"], step=step))
            result = client.post("/advise", json=capped)
            assert result.status_code == 200, result.text
            body = result.json()
            assert body["terminal"] and not body["can_finish"]
            assert body["action"] is None and body["sims"] == 0
            assert body["meta"]["decision_source"] == "terminal"

        r2 = client.post("/advise", json=payload)
        assert r2.status_code == 200
        assert r2.json()["action"] is not None
        assert r2.json()["meta"]["cache_hit"] is True

        bad = dict(payload, schema_version=1)
        assert client.post("/advise", json=bad).status_code == 422
        for field, invalid in (("state", {"cp": -1}), ("stats", {"level": 0})):
            bad = {**payload, field: {**payload[field], **invalid}}
            assert client.post("/advise", json=bad).status_code == 422


def test_logging_disabled_or_unwritable_does_not_block_advice(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(serve.CraftResNetMLP, "load_checkpoint", Mock(return_value=(Mock(), {})))
    monkeypatch.setattr(serve, "MidstateContinuationOracle", Mock())
    monkeypatch.setattr(serve, "NeuralRaphaelEvaluator", Mock())
    blocked = tmp_path / "file"
    blocked.touch()
    for directory in (None, blocked):
        app = serve.create_serve_app("unused.pt", log_dir=directory)
        with TestClient(app) as client:
            result = client.post("/advise", json={
                "recipe": dict(durability=70, quality=12000, progress=5000, quality_modifier=100,
                               quality_divider=180, progress_modifier=100, progress_divider=170),
                "stats": dict(craftsmanship=5000, control=4900, cp=600),
                "state": dict(progress=5000),
            })
            assert result.json()["terminal"]
    assert not (tmp_path / "logs").exists()


def test_serve_tree_reuse_preview_isolation_and_handoff(tmp_path, monkeypatch):
    cli_parser = build_parser()
    assert cli_parser.parse_args(["serve"]).sims == 512
    assert serve._resolve_action_name("WasteNot2") == Action.WASTE_NOT_2
    assert serve._resolve_action_name("WasteNotII") == Action.WASTE_NOT_2
    assert serve._resolve_action_name(int(Action.WASTE_NOT_2)) == Action.WASTE_NOT_2
    assert serve._resolve_action_name(99) is None
    assert serve._resolve_action_name(True) is None

    ckpt = _tiny_ckpt(tmp_path, "v4_reuse.pt")
    spec = catalog().to_recipe_spec(37391)
    stats_dict = {"craftsmanship": 5140, "control": 4585, "cp": 565, "level": 100, "specialist": False}
    ctx = SimContext.create(spec, CrafterStats(**stats_dict), starting_quality=2410, target_quality=16870)
    s0 = SimState.initial(ctx)

    def _payload(st: SimState, *, state_source: str, observed_action: int | str | None = None):
        return {
            "schema_version": 4,
            "craft_id": "live-1",
            "state_source": state_source,
            "observed_action": observed_action,
            "recipe": asdict(spec),
            "stats": stats_dict,
            "starting_quality": 2410,
            "target_quality": 16870,
            "state": asdict(st),
            "sims": 16,
        }

    advise_calls = []

    def _fake_advise(self, st):
        advise_calls.append(st)
        return Action.OBSERVE if st.step >= 2 else None

    monkeypatch.setattr(handoff_mod.StrictHandoffController, "advise", _fake_advise)

    log_dir = tmp_path / "logs"
    app = serve.create_serve_app(ckpt, default_sims=16, oracle_threads=1, log_dir=log_dir)
    with TestClient(app) as client:
        r0 = client.post("/advise", json=_payload(s0, state_source="readback"))
        assert r0.status_code == 200
        r0_body = r0.json()
        assert r0_body["sims_executed"] == r0_body["sims"] == 16
        assert isinstance(r0_body["action"], int)
        assert 0 <= r0_body["action"] < len(Action)
        assert all(isinstance(c["action"], int) for c in r0_body["candidates"])
        a0 = serve._resolve_action_name(r0_body["action"])
        assert a0 is not None

        s_preview = apply_observed_transition(s0, ctx, Action.OBSERVE, True, Condition.NORMAL)
        rp = client.post("/advise", json=_payload(s_preview, state_source="editor", observed_action="Observe"))
        assert rp.status_code == 200
        assert len(advise_calls) == 1

        s1 = apply_observed_transition(s0, ctx, a0, True, Condition.NORMAL)
        r1 = client.post("/advise", json=_payload(s1, state_source="prediction", observed_action=r0.json()["action"]))
        assert r1.status_code == 200
        assert r1.json()["sims_executed"] == 16

        s2 = SimState(step=2, progress=1000, quality=5000, durability=60, cp=400, condition=0)
        r2 = client.post("/advise", json=_payload(s2, state_source="readback"))
        assert r2.status_code == 200
        assert r2.json()["meta"]["decision_source"] == "mpc_handoff"
        assert r2.json()["sims_executed"] == 0
        assert r2.json()["action"] == int(Action.OBSERVE)

        forced = SimState(
            step=30,
            progress=spec.progress - 1,
            quality=0,
            durability=5,
            cp=0,
            condition=0,
            trained_perfection_used=True,
        )
        single = client.post("/advise", json=_payload(forced, state_source="preview")).json()
        assert single["meta"]["decision_source"] == "search"
        assert single["sims"] == 16 and single["sims_executed"] == 0

    records = [
        json.loads(line)
        for file in sorted(log_dir.glob("*.jsonl"))
        for line in file.read_text(encoding="utf-8").splitlines()
    ]
    assert records[0]["search"]["tree_reused"] is False
    assert records[1]["search"]["tree_reused"] is False
    assert records[2]["search"]["tree_reused"] is True
    assert records[3]["decision_source"] == "mpc_handoff"
