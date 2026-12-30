import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location("sign_model", "inference/scripts/sign_model.py")
sign_model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sign_model)

CLASSIC = dict(
    schema="cz-v4.1",
    encoder="C",
    input_dim="131",
    num_actions="38",
    value_mode="decomposed",
    rules_version="7.x-20261226.1",
)
POLICY_V2 = dict(
    schema="cz-policy-v2",
    encoder="policy128_v2",
    input_dim="128",
    num_actions="38",
    hidden_dim="512",
    num_blocks="4",
    value_hidden="256",
    rules_version="7.x-20261226.1",
)


def sign(tmp_path, monkeypatch, header):
    """Run the CLI on a header-only file, replacing the OpenSSL call."""
    raw = json.dumps(header).encode()
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(len(raw).to_bytes(8, "little") + raw)
    output = tmp_path / "manifest.json"
    monkeypatch.setattr(
        sign_model.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=b"sig")
    )
    monkeypatch.setattr(
        sys, "argv", ["sign_model", str(weights), "--version", "45", "--output", str(output)]
    )
    sign_model.main()
    return json.loads(Path(output).read_bytes())


@pytest.mark.parametrize("metadata", [CLASSIC, POLICY_V2], ids=["classic", "policy-v2"])
def test_supported_schemas_are_signed(tmp_path, monkeypatch, metadata):
    manifest = sign(tmp_path, monkeypatch, {"__metadata__": metadata})
    assert manifest["schema"] == metadata["schema"]
    assert manifest["encoder"] == metadata["encoder"]
    assert manifest["input_dim"] == int(metadata["input_dim"])
    assert manifest["num_actions"] == 38
    assert manifest["signature"]


@pytest.mark.parametrize(
    "header",
    [
        {},
        [],
        {"__metadata__": None},
        {"__metadata__": {**CLASSIC, "schema": "cz-policy-v1"}},
        {"__metadata__": {**CLASSIC, "input_dim": "128"}},
        {"__metadata__": {k: v for k, v in CLASSIC.items() if k != "value_mode"}},
        {"__metadata__": {**POLICY_V2, "schema": "cz-policy-v3"}},
        {"__metadata__": {**POLICY_V2, "encoder": "policy128"}},
        {"__metadata__": {**POLICY_V2, "input_dim": "131"}},
        {"__metadata__": {**POLICY_V2, "num_actions": "37"}},
        {"__metadata__": {**POLICY_V2, "value_hidden": "0"}},
        {"__metadata__": {**POLICY_V2, "value_hidden": "2049"}},
        {"__metadata__": {**POLICY_V2, "value_hidden": "-1"}},
        {"__metadata__": {**POLICY_V2, "value_hidden": 256}},
        {"__metadata__": {**POLICY_V2, "hidden_dim": "0"}},
        {"__metadata__": {**POLICY_V2, "num_blocks": "65"}},
        {"__metadata__": {k: v for k, v in POLICY_V2.items() if k != "rules_version"}},
        {"__metadata__": {**POLICY_V2, "rules_version": "7.x\ninjected"}},
    ],
)
def test_malformed_metadata_is_rejected(tmp_path, monkeypatch, header):
    with pytest.raises(SystemExit) as exit_info:
        sign(tmp_path, monkeypatch, header)
    assert exit_info.value.code == 2
    assert not (tmp_path / "manifest.json").exists()
