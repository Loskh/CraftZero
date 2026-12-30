"""Actor and four critics share a residual MLP with no running statistics."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from craftzero.pipeline.artifacts import load, sha
from craftzero.sim.conditions import VERSION
from craftzero.v4.export_weights import write_safetensors

from .env import ACTIONS, INPUTS, STATS

SCHEMA = "cz-policy-v1"
SCHEMA_V2 = "cz-policy-v2"


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )

    def forward(self, x):
        return x + self.fc(x)


class Policy(nn.Module):
    schema = SCHEMA
    feature_version = 1

    def __init__(self, width=256, blocks=2):
        super().__init__()
        if not (1 <= width <= 4096 and 0 <= blocks <= 64):
            raise ValueError("Width or block count outside the Rust policy format")
        self.config = dict(width=width, blocks=blocks)
        self.proj = nn.Linear(INPUTS, width)
        self.blocks = nn.Sequential(*(Block(width) for _ in range(blocks)))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, 48))
        nn.init.orthogonal_(self.head[-1].weight, 0.1)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        return self.head(self.blocks(self.proj(x)))

    def extend(self, count):
        """Append identity residual blocks before constructing the optimizer."""
        if count < 0 or len(self.blocks) + count > 64:
            raise ValueError("Block count outside the Rust policy format")
        # Initialize new layers on the host without advancing the rollout RNG.
        with torch.random.fork_rng(devices=[]):
            for _ in range(count):
                block = Block(self.config["width"])
                nn.init.zeros_(block.fc[-1].weight)
                nn.init.zeros_(block.fc[-1].bias)
                self.blocks.append(block.to(self.proj.weight).train(self.training))
        self.config["blocks"] = len(self.blocks)

    def infer(self, obs):
        y = self(obs[:, :INPUTS]).float()
        logits = y[:, :ACTIONS].masked_fill(obs[:, INPUTS:STATS] == 0, -1e8)
        return logits, y[:, ACTIONS : ACTIONS + 4]


class PolicyV2(nn.Module):
    """Decoupled policy head + nonlinear value MLP with raw pure-MDP state skip connection.
    Uses pure-MDP `policy128_v2` features (x[57] == 0.0, no `recipe.is_expert`).
    """

    schema = SCHEMA_V2
    feature_version = 2

    def __init__(self, width=384, blocks=4, value_hidden=192):
        super().__init__()
        if not (1 <= width <= 4096 and 0 <= blocks <= 64 and 1 <= value_hidden <= 2048):
            raise ValueError("Dimensions outside the Rust policy-v2 format")
        self.config = dict(width=width, blocks=blocks, value_hidden=value_hidden)
        self.proj = nn.Linear(INPUTS, width)
        self.blocks = nn.Sequential(*(Block(width) for _ in range(blocks)))
        self.p_head = nn.Sequential(nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, ACTIONS))
        self.v_norm = nn.LayerNorm(width)
        self.v_mlp = nn.Sequential(
            nn.Linear(width + INPUTS, value_hidden),
            nn.SiLU(),
            nn.Linear(value_hidden, 4),
        )
        nn.init.orthogonal_(self.p_head[-1].weight, 0.1)
        nn.init.zeros_(self.p_head[-1].bias)
        nn.init.orthogonal_(self.v_mlp[-1].weight, 0.1)
        nn.init.zeros_(self.v_mlp[-1].bias)

    def forward_trunk(self, x):
        return self.blocks(self.proj(x))

    def forward(self, x):
        h = self.forward_trunk(x)
        # bf16 spacing near 1 (0.0039) is coarser than the step cost, so the
        # output projections stay in fp32 even when the trunk runs under autocast.
        with torch.autocast(device_type=x.device.type, enabled=False):
            h, x = h.float(), x.float()
            logits = self.p_head(h)
            hv = F.silu(self.v_norm(h))
            vals = self.v_mlp(torch.cat((hv, x), dim=-1))
        return logits, vals

    def extend(self, count):
        if count < 0 or len(self.blocks) + count > 64:
            raise ValueError("Block count outside the Rust policy-v2 format")
        with torch.random.fork_rng(devices=[]):
            for _ in range(count):
                block = Block(self.config["width"])
                nn.init.zeros_(block.fc[-1].weight)
                nn.init.zeros_(block.fc[-1].bias)
                self.blocks.append(block.to(self.proj.weight).train(self.training))
        self.config["blocks"] = len(self.blocks)

    def infer(self, obs):
        x = obs[:, :INPUTS]
        logits, vals = self(x)
        logits = logits.float().masked_fill(obs[:, INPUTS:STATS] == 0, -1e8)
        return logits, vals.float()


def load_policy(path, device, *, training_cases=None, expected_schema=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    schema = state.get("schema")
    if schema not in (SCHEMA, SCHEMA_V2) or state.get("rules") != VERSION:
        raise ValueError("Expected a compatible simulator-trained policy")
    if expected_schema is not None and schema != expected_schema:
        raise ValueError(f"Expected schema {expected_schema!r}, got {schema!r}")
    if training_cases and load(training_cases / "manifest.json").get("dataset") == "v2":
        from craftzero.v4.freeze import LOCK

        # Nine former Train groups are now held out. A V1 checkpoint is
        # compatible for inference but would expose them during V2 training.
        source = path.parent / "manifest.json"
        if not source.is_file() or state.get("manifest") != sha(source):
            raise ValueError("Expected a verified training manifest for a V2 parent")
        # PPO and value calibration hash expanded inputs. Opening calibration
        # hashes the scenario file before constructing additional opening pairs.
        if load(source).get("train") not in (
            load(LOCK)["panels"]["train"]["contexts"],
            sha(training_cases / "train.json"),
        ):
            raise ValueError("V2 training requires a parent trained on the frozen V2 split")
    cls = PolicyV2 if schema == SCHEMA_V2 else Policy
    model = cls(**state["config"])
    model.load_state_dict(state["model"])
    return model.to(device)


def export(path: Path, output: Path):
    model = load_policy(path, "cpu")
    meta = {
        "schema": model.schema,
        "encoder": "policy128_v2" if model.schema == SCHEMA_V2 else "policy128",
        "model_name": f"{path.parent.name}-{path.stem}",
        "input_dim": INPUTS,
        "num_actions": ACTIONS,
        "rules_version": VERSION,
        "num_blocks": model.config["blocks"],
        "hidden_dim": model.config["width"],
        "step_penalty": 0.001,
        "max_remaining_steps_scale": 40.0,
        "source_sha256": sha(path),
    }
    if model.schema == SCHEMA_V2:
        meta["value_hidden"] = model.config["value_hidden"]
    write_safetensors(
        output,
        {k: v.numpy() for k, v in model.state_dict().items()},
        meta,
    )
