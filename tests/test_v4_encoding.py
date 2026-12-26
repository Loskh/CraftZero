from dataclasses import replace

import pytest

from craftzero.model.encoder import FEATURE_DIM, StateEncoder
from craftzero.model.network import CraftResNetMLP, NetworkConfig
from craftzero.sim.state import SimState
from craftzero.v4.encoding import encode, names
from craftzero.v4.panels import panel


def test_canonical_131_features():
    c, _ = panel("history")[0].contexts()
    s = replace(SimState.initial(c), condition=2, material_miracle_available=True)
    x = encode(s, c, None)
    assert x.shape == (FEATURE_DIM,) == (131,)
    assert len(set(names())) == 131
    assert (x == StateEncoder.encode(s, c, None)).all()
    assert x[18] == 1.0 and x[20] == 0.0
    assert x[33:37] == pytest.approx([0.86, 0.12, 0.02, 0.0])
    assert x[92:99] == pytest.approx([0.0, 1.0, 0.0, 0.0, 0.50, 0.75, 1.00])
    assert x[123] == 1.0  # Excellent -> Poor forced next
    exp = replace(s, condition=9, material_miracle_available=False, material_miracle_remaining_seconds=0.4)
    assert encode(exp, c, None)[121] == 1.0
    assert encode(replace(exp, material_miracle_remaining_seconds=0.5), c, None)[121] == pytest.approx(0.15)


def test_checkpoint_loads_exit44_soup():
    from pathlib import Path

    soup = Path("runs/v4/exit44_soup/best.pt")
    if not soup.is_file():
        pytest.skip("exit44_soup checkpoint not present")
    model, _ = CraftResNetMLP.load_checkpoint(soup)
    assert model.config == NetworkConfig()
