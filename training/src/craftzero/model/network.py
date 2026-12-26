from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, BinaryIO

import torch
import torch.nn as nn
import torch.nn.functional as F

from craftzero.model.encoder import ENCODER_KIND, FEATURE_DIM
from craftzero.sim.constants import NUM_ACTIONS


@dataclass(frozen=True, slots=True)
class NetworkConfig:
    input_dim: int = FEATURE_DIM
    hidden_dim: int = 512
    num_blocks: int = 6
    num_actions: int = NUM_ACTIONS
    dropout: float = 0.0
    step_penalty: float = 1e-3
    max_remaining_steps_scale: float = 60.0
    encoder: str = ENCODER_KIND

    @classmethod
    def from_preset(cls, preset: str, **overrides: Any) -> NetworkConfig:
        presets = {
            "tiny": dict(hidden_dim=128, num_blocks=3),
            "small": dict(hidden_dim=256, num_blocks=4),
            "base": dict(hidden_dim=384, num_blocks=6),
            "large": dict(hidden_dim=512, num_blocks=6),
        }
        if preset not in presets:
            raise ValueError(f"Unknown network preset '{preset}', expected one of {list(presets)}")
        return cls(**{**presets[preset], **overrides})


@dataclass(slots=True)
class ModelOutput:
    policy_logits: torch.Tensor
    value: torch.Tensor
    aux: torch.Tensor
    p_success_logits: torch.Tensor
    p_success: torch.Tensor
    rem_steps: torch.Tensor
    expected_quality_ratio: torch.Tensor


class ResMLPBlock(nn.Module):
    """Pre-Activation Residual MLP block (LayerNorm -> Linear -> SiLU -> Linear + skip)."""

    def __init__(self, dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.act(self.fc1(h))
        h = self.drop(h)
        h = self.fc2(h)
        return x + h


class CraftResNetMLP(nn.Module):
    """Multi-recipe ResNet-MLP with decomposed (p_success, rem_steps, expected_quality_ratio) heads."""

    def __init__(self, config: NetworkConfig | None = None) -> None:
        super().__init__()
        self.config = config or NetworkConfig()
        if (
            self.config.encoder != ENCODER_KIND
            or self.config.input_dim != FEATURE_DIM
            or self.config.num_actions != NUM_ACTIONS
        ):
            raise ValueError(
                f"Only canonical cz-v4.1 ({ENCODER_KIND}, {FEATURE_DIM} dims, {NUM_ACTIONS} actions) is supported"
            )
        d = self.config.hidden_dim

        self.input_proj = nn.Sequential(
            nn.Linear(self.config.input_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [ResMLPBlock(d, dropout=self.config.dropout) for _ in range(self.config.num_blocks)]
        )
        self.final_norm = nn.LayerNorm(d)

        self.policy_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, self.config.num_actions),
        )
        self.value_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 1),
        )
        # Aux head predicts [unused_slot, expected_quality_ratio]
        self.aux_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 2),
        )
        self.rem_steps_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 1),
        )
        # Initialize bias so softplus(raw) starts near ~15 remaining steps.
        nn.init.constant_(self.rem_steps_head[-1].bias, 15.0)

    @staticmethod
    def compose_target_value(
        p_success: torch.Tensor,
        rem_steps: torch.Tensor,
        current_steps: torch.Tensor,
        step_penalty: float,
        slb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        eff_rem = rem_steps
        if slb is not None:
            valid = (slb > 0) & (slb < 255)
            eff_rem = torch.where(valid, torch.maximum(rem_steps, slb.float()), rem_steps)
        step_factor = torch.clamp(1.0 - step_penalty * (current_steps.float() + eff_rem), 0.0, 1.0)
        return torch.clamp(p_success * step_factor, 0.0, 1.0)

    def _encode_trunk(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.final_norm(h)

    def forward_heads(self, x: torch.Tensor) -> ModelOutput:
        h = self._encode_trunk(x)
        logits = self.policy_head(h)
        aux = torch.sigmoid(self.aux_head(h))
        exp_q = aux[:, 1]
        p_logits = self.value_head(h).squeeze(-1)
        p_succ = torch.sigmoid(p_logits)
        rem_steps = F.softplus(self.rem_steps_head(h)).squeeze(-1).clamp(
            0.0, self.config.max_remaining_steps_scale * 2.0
        )
        out_aux = torch.stack((p_succ, exp_q), dim=-1)
        step_factor = torch.clamp(1.0 - self.config.step_penalty * rem_steps, 0.0, 1.0)
        value = torch.clamp(p_succ * step_factor, 0.0, 1.0)
        return ModelOutput(
            policy_logits=logits,
            value=value,
            aux=out_aux,
            p_success_logits=p_logits,
            p_success=p_succ,
            rem_steps=rem_steps,
            expected_quality_ratio=exp_q,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.forward_heads(x)
        return out.policy_logits, out.value, out.aux

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save_checkpoint(self, path: str | Path, extra_meta: dict[str, Any] | None = None) -> None:
        from craftzero.v4.encoding import schema

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        cfg_dict = asdict(self.config)
        cfg_dict["value_mode"] = "decomposed"
        payload = {
            "config": cfg_dict,
            "schema": schema(),
            "state_dict": self.state_dict(),
            "meta": extra_meta or {},
        }
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path | BinaryIO,
        device: str | torch.device = "cpu",
    ) -> tuple[CraftResNetMLP, dict[str, Any]]:
        from craftzero.v4.encoding import compatible_schema

        payload = torch.load(path, map_location=device, weights_only=False)
        raw_cfg = dict(payload["config"])
        vmode = raw_cfg.pop("value_mode", "decomposed")
        if vmode != "decomposed":
            raise ValueError(f"Unsupported value_mode={vmode!r}; only 'decomposed' is supported")
        raw_cfg.pop("num_value_bins", None)
        cfg = NetworkConfig(**raw_cfg)
        if not compatible_schema(payload.get("schema")):
            raise ValueError("V4 schema mismatch")
        model = cls(cfg).to(device)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model, payload.get("meta", {})
