"""FP32 CUDA/ROCm worker for craftzero-bench. Stdout is reserved for the binary pipe."""

import argparse
import struct
import sys
from pathlib import Path

import numpy as np
import torch

from craftzero.model.network import CraftResNetMLP, NetworkConfig
from craftzero.pipeline.artifacts import sha
from craftzero.rl.env import ACTIONS
from craftzero.rl.learn import check_device
from craftzero.rl.network import SCHEMA, Policy
from craftzero.v4.export_weights import read_safetensors

MAGIC = b"CZGPU01\n"
MAX_ROWS = 8192


def build(meta):
    width, blocks = int(meta["hidden_dim"]), int(meta["num_blocks"])
    if meta["schema"] == SCHEMA:
        return Policy(width, blocks)
    if meta["schema"] != "cz-v4.1":
        raise ValueError("Unsupported benchmark schema")
    return CraftResNetMLP(
        NetworkConfig(
            hidden_dim=width,
            num_blocks=blocks,
            input_dim=int(meta["input_dim"]),
            num_actions=int(meta["num_actions"]),
            encoder=meta["encoder"],
            max_remaining_steps_scale=float(meta.get("max_remaining_steps_scale", 60)),
        )
    )


def forward(model, x):
    # Preserve Rust's wire order and head transforms. Column 38 is a PPO training target.
    if isinstance(model, Policy):
        y = model(x)
        return torch.cat(
            (
                y[:, :ACTIONS],
                y[:, ACTIONS + 1 : ACTIONS + 2].sigmoid(),
                (40 * y[:, ACTIONS + 3 : ACTIONS + 4]).clamp(0, 80),
                y[:, ACTIONS + 2 : ACTIONS + 3].clamp(0, 1),
            ),
            dim=1,
        )
    result = model.forward_heads(x)
    return torch.cat(
        (
            result.policy_logits,
            result.p_success[:, None],
            result.rem_steps[:, None],
            result.expected_quality_ratio[:, None],
        ),
        dim=1,
    )


class GraphPredictor:
    """Cache FP32 graphs by padded batch size. Both networks normalize rows independently."""

    def __init__(self, model, cols):
        self.model = model
        self.cols = cols
        self.graphs = {}

    def capture(self, size):
        inputs = torch.zeros((size, self.cols), device="cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                forward(self.model, inputs)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = forward(self.model, inputs)
        print(f"Captured FP32 graph for {size} rows", file=sys.stderr)
        return graph, inputs, outputs

    def __call__(self, x):
        n = len(x)
        size = max(8, 1 << (n - 1).bit_length())
        if size not in self.graphs:
            self.graphs[size] = self.capture(size)
        graph, inputs, outputs = self.graphs[size]
        # Ignore padded rows. A synchronous copy back completes before the next request.
        inputs[:n].copy_(torch.from_numpy(x))
        graph.replay()
        return outputs[:n].cpu().numpy()


def read_exact(stream, size):
    buf = bytearray(size)
    view = memoryview(buf)
    while view:
        n = stream.readinto(view)
        if not n:
            raise EOFError("Short inference request")
        view = view[n:]
    return buf


def write_all(sink, data):
    view = memoryview(data)
    while view:
        n = sink.write(view)
        if not n:
            raise BrokenPipeError("Short inference response")
        view = view[n:]
    sink.flush()


def serve(source, sink, cols, predict):
    write_all(sink, MAGIC)
    while True:
        header = source.read(1)
        if not header:
            return
        (n,) = struct.unpack("<I", header + read_exact(source, 3))
        if not 1 <= n <= MAX_ROWS:
            raise ValueError("Invalid batch size")
        x = np.frombuffer(read_exact(source, 4 * n * cols), dtype="<f4").reshape(n, cols)
        y = np.ascontiguousarray(predict(x), dtype="<f4")
        if y.shape != (n, ACTIONS + 3) or not np.isfinite(y).all():
            raise ValueError("Invalid inference output")
        write_all(sink, struct.pack("<I", n) + y.tobytes())


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("digest")
    p.add_argument("--graphs", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    name = check_device("cuda")
    meta, data = read_safetensors(args.model)
    if sha(args.model) != args.digest:
        raise ValueError("Rust and GPU worker loaded different model files")
    model = build(meta)
    model.load_state_dict({k: torch.from_numpy(v) for k, v in data.items()}, strict=True)
    model.eval().to("cuda")
    cols = int(meta["input_dim"])

    def predict(x):
        return forward(model, torch.from_numpy(x).to("cuda")).cpu().numpy()

    if args.graphs:
        predict = GraphPredictor(model, cols)
    predict(np.zeros((1, cols), np.float32))
    print(f"GPU {name}, torch {torch.__version__}, FP32, {meta['schema']}", file=sys.stderr)
    serve(sys.stdin.buffer, sys.stdout.buffer, cols, predict)


if __name__ == "__main__":
    main()
