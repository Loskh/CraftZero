import argparse
import json
from pathlib import Path

import pytest

from craftzero.pipeline.artifacts import digest, load, save, sha


def test_two_phases_resume_and_verify(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import policy_paired_benchmark as paired

    bench = tmp_path / "bench03.exe"
    model = tmp_path / "dummy.safetensors"
    bench.write_bytes(b"fake")
    model.write_bytes(b"sample")
    cases = [{"label": str(i)} for i in range(2)]
    monkeypatch.setattr(paired, "cases_for", lambda *a, **kwargs: cases)
    calls = []

    def fake(opts, folder, data, ids, plan, cfg, work):
        work.mkdir()
        spec, raw = work / "cases.json", work / "stream.partial"
        frozen = [bench.resolve(), "val7x", "--model", model.resolve()]
        frozen += ["--cases", spec, "--jsonl", raw, "--threads", 8, "--profile"]
        frozen += ["--solver-threads", 2, "--cache-mb", 512, "--nn-cache-mb", 256]
        frozen += ["--seeds", 300, "--sims", "0,512", "--serial-lat-seeds", 0]
        assert paired.fast.command(opts, spec, raw) == [str(x) for x in frozen]
        assert cfg["max_steps"] == 128 and cfg["model"] == sha(model) and cfg["bench"] == sha(bench)
        calls.append(list(ids))
        for i in ids:
            key = folder / f"{i:04}"
            save(key.with_suffix(".case"), [data[i]])
            result = key.with_suffix(".jsonl")
            with result.open("w") as f:
                for budget in opts.budgets:
                    for seed in range(opts.seeds):
                        print(
                            json.dumps(dict(label=str(i), budget=budget, result=dict(seed=seed))),
                            file=f,
                        )
            save(
                key.with_suffix(".json"),
                dict(
                    index=i,
                    case=digest(data[i]),
                    config=digest(cfg),
                    cache_hit=False,
                    result=sha(result),
                ),
            )

    monkeypatch.setattr(paired.fast, "worker", fake)
    a = argparse.Namespace(
        out=tmp_path / "B03",
        model=model,
        bench=bench,
        scenarios=tmp_path,
        only=["val_7x"],
        expect=None,
        verify=False,
    )
    paired.run(a)
    paired.run(a)
    assert calls == [[0, 1]]
    assert len(load(a.out / "frozen.json")["panels"]) == 4
    a.verify = True
    a.only = ["test"]
    with pytest.raises(ValueError, match="Incomplete"):
        paired.run(a)
    assert not (a.out / "test").exists()
    a.verify = False
    a.only = paired.PANELS
    paired.run(a)
    assert len(calls) == 4
    a.verify = True
    paired.run(a)
    (a.out / "test/0001.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="Wrong shard"):
        paired.run(a)
    model.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="frozen"):
        paired.run(a)
