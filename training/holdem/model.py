"""Pre-Norm Residual SwiGLU Policy+Value Network for 2–10P No-Limit Texas Hold'em (R-NaD).

Inputs canonical 279-dim viewer-isolated observation from `crates/games/holdem/encoding.rs`:
  - Own hole cards (34) + Community board (85) + Global pot/position (16)
  - 10 relative seat summaries (80) + 16 recent betting actions (64)

Outputs `(logits [B, 8], value [B, 1])` and exports cleanly with ONNX opset-17 primitives
for pure-Rust `tract-onnx` mixed-strategy policy sampling (`inference_mode: "policy_sample"`).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_TRAINING_ROOT = str(Path(__file__).resolve().parent.parent)
if _TRAINING_ROOT not in sys.path:
    sys.path.insert(0, _TRAINING_ROOT)

from common import (  # noqa: E402
    detect_hardware_profile as _detect_hardware_profile,
    format_param_size,
    resolve_run_dir as _resolve_run_dir,
    select_device,
)

OBS_DIM = 279
ACTION_DIM = 8
MAX_PLAYERS = 10


@dataclass(frozen=True)
class ModelPreset:
    d_model: int
    num_blocks: int
    ffn_dim: int


MODEL_PRESETS: dict[str, ModelPreset] = {
    # ~1.0M params (~4 MB ONNX): fast 2h training on Apple M5 16GB MPS
    "1m": ModelPreset(d_model=192, num_blocks=4, ffn_dim=384),
    # ~3.1M params (~12 MB ONNX): balanced GPU training
    "3m": ModelPreset(d_model=288, num_blocks=6, ffn_dim=576),
    # ~7.9M params (~31 MB ONNX): high-capacity 16GB GPU (RTX 5070 Ti / 4070 Ti)
    "8m": ModelPreset(d_model=384, num_blocks=8, ffn_dim=832),
}


def _init_linear(layer: nn.Linear, std: float = 0.02) -> nn.Linear:
    nn.init.normal_(layer.weight, mean=0.0, std=std)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class ResSwiGLUBlock(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.gate_up = _init_linear(nn.Linear(d_model, 2 * ffn_dim, bias=False))
        self.down = _init_linear(nn.Linear(ffn_dim, d_model, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln(x)
        gate, up = self.gate_up(h).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)


class HoldemNet(nn.Module):
    """Residual SwiGLU network outputting `(logits [B, 8], value [B, 1])`."""

    def __init__(
        self,
        d_model: int = 256,
        num_blocks: int = 4,
        ffn_dim: int = 640,
        obs_dim: int = OBS_DIM,
        action_dim: int = ACTION_DIM,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.d_model = d_model
        self.num_blocks = num_blocks
        self.ffn_dim = ffn_dim

        self.in_proj = _init_linear(nn.Linear(obs_dim, d_model))
        self.blocks = nn.ModuleList([ResSwiGLUBlock(d_model, ffn_dim) for _ in range(num_blocks)])
        self.final_ln = nn.LayerNorm(d_model)

        hid = max(128, d_model // 2)
        self.policy_head = nn.Sequential(
            _init_linear(nn.Linear(d_model, hid)),
            nn.SiLU(),
            _init_linear(nn.Linear(hid, action_dim), std=0.01),
        )
        self.value_head = nn.Sequential(
            _init_linear(nn.Linear(d_model, hid)),
            nn.SiLU(),
            _init_linear(nn.Linear(hid, 1), std=0.01),
        )

    @classmethod
    def from_preset(cls, preset_name: str) -> "HoldemNet":
        p = MODEL_PRESETS[preset_name]
        return cls(d_model=p.d_model, num_blocks=p.num_blocks, ffn_dim=p.ffn_dim)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.in_proj(obs)
        for blk in self.blocks:
            x = blk(x)
        x = self.final_ln(x)
        return self.policy_head(x), self.value_head(x)

    @staticmethod
    def mask_logits(logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
        return torch.where(legal_mask, logits, torch.tensor(-1e9, dtype=logits.dtype, device=logits.device))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class OnnxExportWrapper(nn.Module):
    """Exports `(logits [B, 8], value [B, 1])` for pure-Rust `tract-onnx` policy sampling."""

    def __init__(self, core: HoldemNet) -> None:
        super().__init__()
        self.core = core

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.core(obs)


def save_checkpoint(
    path: str | Path,
    model: HoldemNet,
    num_players: int,
    stage: str = "rnad",
    **extra: Any,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": "rnad_res_swiglu",
        "model_state": model.state_dict(),
        "config": {
            "obs_dim": model.obs_dim,
            "action_dim": model.action_dim,
            "d_model": model.d_model,
            "num_blocks": model.num_blocks,
            "ffn_dim": model.ffn_dim,
            "num_players": num_players,
        },
        "stage": stage,
        **extra,
    }
    torch.save(payload, out)
    return out


def load_checkpoint(path: str | Path, device: torch.device) -> Tuple[HoldemNet, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = HoldemNet(
        d_model=cfg.get("d_model", 256),
        num_blocks=cfg.get("num_blocks", 4),
        ffn_dim=cfg.get("ffn_dim", 640),
        obs_dim=cfg.get("obs_dim", OBS_DIM),
        action_dim=cfg.get("action_dim", ACTION_DIM),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    return model, ckpt


def default_onnx_filename(num_players: int, num_params: int) -> str:
    return f"holdem_rnad_p{num_players}_{format_param_size(num_params)}.onnx"


def resolve_run_dir(
    checkpoints_root: str | Path,
    num_players: int,
    resume: str | None = None,
) -> Tuple[Path, int, bool]:
    return _resolve_run_dir(
        checkpoints_root,
        f"rnad_p{num_players}_",
        resume,
        require_existing_on_latest=True,
    )


def detect_hardware_profile(requested: str = "auto") -> str:
    return _detect_hardware_profile(requested, MODEL_PRESETS)
