import io
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

from craftzero.pipeline.artifacts import load


@pytest.fixture(autouse=True)
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))


def test_binary_pipe():
    import torch_bench_worker as gpu

    class ShortPipe(io.BytesIO):
        def write(self, data):
            return super().write(data[:7])

        def readinto(self, buf):
            return super().readinto(buf[:3])

    sink = ShortPipe()
    frame = struct.pack("<Iff", 2, 5.0, 8.0)
    gpu.serve(ShortPipe(frame), sink, 1, lambda x: np.repeat(x, 41, axis=1))
    assert sink.getvalue() == gpu.MAGIC + struct.pack("<I82f", 2, *([5.0] * 41 + [8.0] * 41))
    with pytest.raises(EOFError):
        gpu.serve(ShortPipe(frame[:-1]), sink, 1, None)
    with pytest.raises(ValueError):
        gpu.serve(ShortPipe(frame), sink, 1, lambda x: np.full((2, 41), np.nan))
    with pytest.raises(ValueError):
        gpu.serve(ShortPipe(struct.pack("<I", 8193)), sink, 1, None)


def test_heads():
    import torch
    import torch_bench_worker as gpu

    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        model = gpu.build(dict(schema=gpu.SCHEMA, hidden_dim=16, num_blocks=1))
        x = torch.randn(3, model.proj.in_features)
        y = model(x)
        out = gpu.forward(model, x)
        torch.testing.assert_close(out[:, :38], y[:, :38])
        torch.testing.assert_close(out[:, 38], y[:, 39].sigmoid())
        torch.testing.assert_close(out[:, 39], (40 * y[:, 41]).clamp(0, 80))
        torch.testing.assert_close(out[:, 40], y[:, 40].clamp(0, 1))
        classic = gpu.build(
            dict(
                schema="cz-v4.1",
                hidden_dim=16,
                num_blocks=1,
                input_dim=131,
                num_actions=38,
                encoder="C",
            )
        )
        x = torch.randn(3, 131)
        y = classic.forward_heads(x)
        out = gpu.forward(classic, x)
        torch.testing.assert_close(out[:, :38], y.policy_logits)
        torch.testing.assert_close(out[:, 38], y.p_success)
        torch.testing.assert_close(out[:, 39], y.rem_steps)
        torch.testing.assert_close(out[:, 40], y.expected_quality_ratio)


def test_schedule():
    import fast_benchmark as b

    assert b.schedule(range(4), {0: 1, 1: 10, 2: 5, 3: 4}, 2) == [[1], [2, 3, 0]]


def test_gpu_requires_device(monkeypatch):
    import torch_bench_worker as gpu

    monkeypatch.setattr(gpu.torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="unavailable"):
        gpu.check_device("cuda")


def test_profile(tmp_path):
    import fast_benchmark as b

    worker = tmp_path / "worker-0"
    worker.mkdir()
    (worker / "stderr.log").write_text(
        "CZ_CHECK request=0 rows=8 logits=0.1 success=0.3 steps=0.4 quality=0.01\n"
        "CZ_CHECK request=1 rows=2 logits=0.2 success=0.2 steps=0.3 quality=0.02\n"
        "CZ_NN backend=torch-gpu-fp32 calls=2 batches=1 rows=10 caller_us=28 gpu_pipe_us=12\n"
    )
    result = b.profile(tmp_path)
    assert result["checked_rows"] == result["rows_per_batch"] == 10
    assert result["max_abs_error"] == dict(logits=0.2, success=0.3, steps=0.4, quality=0.02)


def test_cache_and_graph_options(tmp_path):
    import fast_benchmark as b

    args = b.parser().parse_args(
        "--bench dummy --model m --scenarios v --out a --nn-cache-mb 256".split()
    )
    b.parameters(args)
    assert "--nn-cache-mb" in b.command(args, tmp_path, tmp_path)
    args.gpu = True
    with pytest.raises(ValueError, match="requires CPU"):
        b.parameters(args)
    args.nn_cache_mb = 0
    args.gpu_graphs = True
    assert "--gpu-graphs" in b.command(args, tmp_path, tmp_path)
    args.gpu = False
    with pytest.raises(ValueError, match="requires --gpu"):
        b.parameters(args)
    w = tmp_path / "worker-0"
    w.mkdir()
    (w / "stderr.log").write_text(
        "CZ_NN backend=cpu calls=8 batches=4 rows=64 cached_rows=32 caller_us=10 gpu_pipe_us=0\n"
    )
    assert b.profile(tmp_path)["rows_per_batch"] == 8


def test_graph_buckets_keep_input_order_and_ignore_padding(monkeypatch):
    import torch
    import torch_bench_worker as gpu

    predictor = gpu.GraphPredictor(None, 3)
    captured = []

    def capture(size):
        captured.append(size)
        inputs = torch.zeros((size, 3))
        outputs = torch.zeros((size, 41))

        class Graph:
            def replay(self):
                outputs.copy_(inputs.sum(dim=1, keepdim=True).expand(-1, 41))

        return Graph(), inputs, outputs

    monkeypatch.setattr(predictor, "capture", capture)
    for rows in (8, 1, 12, 9, 16, 3, 17, 512):
        x = np.arange(rows * 3, dtype=np.float32).reshape(rows, 3) + rows
        expected = np.repeat(x.sum(1, keepdims=True), 41, axis=1)
        np.testing.assert_array_equal(predictor(x), expected)
    assert captured == [8, 16, 32, 512]
