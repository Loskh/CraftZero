import numpy as np
import pytest

from craftzero.pipeline.artifacts import load, save, sha, verify_data, version
from craftzero.v4.replay_mix import mix


def compiled(folder, rid, n, dev=99, dtype=np.float32):
    folder.mkdir()
    for side, ids in [("train", [rid] * n), ("dev", [dev])]:
        np.savez(folder / f"{side}-mix.npz", rid=ids, y=np.arange(len(ids), dtype=dtype))
    files = {p.name: sha(p) for p in folder.glob("*.npz")}
    save(
        folder / "manifest.json",
        dict(version=version(), files=files, raw=folder.name, partition="a" * 64),
    )
    return folder


def test_age_weighted_window_static_dev_and_unique_teacher(tmp_path):
    teacher = compiled(tmp_path / "teacher", 1, 60)
    sources = [compiled(tmp_path / "older", 2, 20), compiled(tmp_path / "current", 3, 40)]
    out = tmp_path / "combined"

    def run(dest):
        return mix(sources, teacher, dest, share=0.4, decay=0.5, seed=123)

    counts = run(out)
    assert counts == run(out) == run(tmp_path / "copy")
    assert verify_data(out)["partition"] == "a" * 64
    assert counts == dict(selfplay_rows=60, per_source=[20, 40], teacher=40, share=0.4, decay=0.5)
    assert sha(out / "dev-mix.npz") == sha(teacher / "dev-mix.npz")
    with np.load(out / "train-mix.npz") as z, np.load(tmp_path / "copy" / "train-mix.npz") as other:
        assert z["rid"].tolist() == [2] * 20 + [3] * 40 + [1] * 40
        assert z["sample_weight"].tolist() == [0.5] * 20 + [1.0] * 80
        assert len(set(z["y"][-40:])) == 40
        np.testing.assert_array_equal(z["y"], other["y"])
    with pytest.raises(ValueError, match="Incompatible"):
        mix(sources, teacher, out, share=0.1)
    with pytest.raises(ValueError, match="distinct"):
        mix([out], teacher, tmp_path / "recursive")
    with pytest.raises(ValueError, match="distinct"):
        mix(sources * 2, teacher, tmp_path / "duplicate")


def test_reject_contaminated_or_invalid_inputs(tmp_path):
    teacher = compiled(tmp_path / "teacher", 1, 10)
    current = compiled(tmp_path / "current", 2, 30)
    with pytest.raises(ValueError, match="unique"):
        mix([current], teacher, tmp_path / "short", share=0.5)
    with pytest.raises(ValueError, match="verlapping"):
        mix([compiled(tmp_path / "bad", 99, 10)], teacher, tmp_path / "leak")
    with pytest.raises(ValueError, match="dtype"):
        mix([compiled(tmp_path / "wrong", 3, 10, dtype=np.float64)], teacher, tmp_path / "dtype")
    assert mix([current], teacher, tmp_path / "zero", share=0.0)["teacher"] == 0
    meta = load(teacher / "manifest.json")
    save(teacher / "manifest.json", dict(meta, version="before-rule-fix"))
    with pytest.raises(ValueError, match="Foreign"):
        mix([current], teacher, tmp_path / "stale")
    save(teacher / "manifest.json", dict(meta, files={}))
    with pytest.raises(ValueError, match="Foreign"):
        verify_data(teacher)
    (current / "train-mix.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="changed"):
        verify_data(current)


def test_no_cross_partition_replay_even_if_recipe_ids_are_disjoint(tmp_path):
    teacher = compiled(tmp_path / "teacher", 1, 60)
    other = compiled(tmp_path / "other", 2, 20)
    out = tmp_path / "combined"
    path = other / "manifest.json"
    meta = load(path)
    for key in (None, "1", "g" * 64, "b" * 64):
        save(path, dict(meta, partition=key))
        with pytest.raises(ValueError, match="partition"):
            mix([other], teacher, out)
        assert not out.exists()
