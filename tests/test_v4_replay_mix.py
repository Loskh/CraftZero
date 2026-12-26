import json

import numpy as np
import pytest

from craftzero.v4 import replay_mix as mix


def test_fraction_and_unique_sampling():
    assert mix.fraction(1) == 0.4
    assert mix.fraction(8) == pytest.approx(0.15)
    sample = mix.sample_rows(60, 100, 0.4, 123)
    assert len(set(sample)) == 40
    np.testing.assert_array_equal(sample, mix.sample_rows(60, 100, 0.4, 123))
    with pytest.raises(ValueError):
        mix.sample_rows(60, 39, 0.4, 123)
    with pytest.raises(ValueError):
        mix.fraction(0)


def test_build_retains_dev_and_rejects_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(mix, "ROOT", tmp_path)
    monkeypatch.setattr(mix, "tables", lambda: (None, "hq"))
    monkeypatch.setattr(
        mix,
        "partitions",
        lambda: {
            (m, dev): ([3] if dev else [1, 2]) for m in mix.MECHANISMS for dev in (True, False)
        },
    )
    old, current, model = (tmp_path / x for x in ("teacher", "current", "warm"))
    for path in (old, current, model):
        path.mkdir()
    ckpt = model / "best.pt"
    ckpt.write_bytes(b"example")
    meta = dict(
        schema=mix.SCHEMA,
        version=mix.VERSION,
        actions=mix.ACTIONS,
        design=3,
        generation=1,
        materials="hq",
        sha256=mix.fingerprint(ckpt),
    )
    for path, rid, n in ((old, 1, 40), (current, 2, 60)):
        (path / "coverage.json").write_text(json.dumps(dict(config=meta)))
        np.savez(path / "train-mix.npz", rid=np.full(n, rid), y=np.arange(n))
    dev = old / "dev-mix.npz"
    np.savez(dev, rid=np.full(10, 1))

    def run():
        return mix.build("out", "current", "teacher", "warm", 1)

    with pytest.raises(ValueError, match="partition"):
        run()
    assert not (tmp_path / "out").exists()
    np.savez(dev, rid=np.full(10, 3))
    with pytest.raises(ValueError, match="generation"):
        mix.build("out", "current", "teacher", "warm", 2)
    a = run()
    assert a == run()
    assert a["counts"] == dict(fresh=60, teacher=40, share=0.4)
    assert (tmp_path / "out" / dev.name).read_bytes() == dev.read_bytes()
    with np.load(tmp_path / "out" / "train-mix.npz") as z:
        assert np.count_nonzero(z["rid"] == 2) == 60
    ckpt.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint"):
        run()


def test_eight_generations_are_disjoint_and_train_only():
    from craftzero.v4.sampling import generation_indices, scenario

    indices = [i for g in range(1, 9) for i in generation_indices(g)]
    assert len(indices) == len(set(indices)) == 384
    assert min(indices) >= 1000
    assert all(scenario(i).axis == "train" for i in indices)
    with pytest.raises(ValueError):
        generation_indices(0)
