"""Entity Transformer Policy+Value Network for Splendor (Gumbel AlphaZero, 2-4P).

Tokenizes the canonical 541-dim Rust observation into 39 structured entity tokens:
  - 1 global/bank token
  - 12 board card tokens + 3 self-reserved card tokens (shared card projection)
  - 5 noble tokens
  - 1 self player token + 3 opponent player tokens + 9 opponent reserved card tokens
  - 5 raw gem color tokens

Backbone: standard Pre-Norm Transformer with Multi-Head Self-Attention and SwiGLU FFN.
Action heads read directly from their corresponding contextualized entity tokens.
Exports strictly using standard ONNX opset-17 primitives for pure-Rust `tract-onnx`.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

OBS_DIM = 541
ACTION_DIM = 72
AUX_DIM = 2  # [final_score_margin_norm, remaining_turns_norm]
MAX_PLAYERS = 4
VALUE_DIM = MAX_PLAYERS

# Canonical 541-dim observation offsets (mirrors `crates/engine/src/splendor/ai.rs`)
SL_GLOB = slice(0, 22)
SL_BOARD = slice(22, 238)       # 12 x 18
SL_NOBLES = slice(238, 278)     # 5 x 8
SL_SELF_SUM = slice(278, 298)   # 20
SL_SELF_RES = slice(298, 352)   # 3 x 18
OPP_OFFSETS = (352, 415, 478)   # 3 x (18 summary + 3x15 reserved = 63)

TRIPLES: Tuple[Tuple[int, int, int], ...] = (
    (0, 1, 2), (0, 1, 3), (0, 1, 4), (0, 2, 3), (0, 2, 4),
    (0, 3, 4), (1, 2, 3), (1, 2, 4), (1, 3, 4), (2, 3, 4),
)
PAIRS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (0, 2), (0, 3), (0, 4), (1, 2),
    (1, 3), (1, 4), (2, 3), (2, 4), (3, 4),
)


@dataclass(frozen=True)
class ModelPreset:
    d_model: int
    num_layers: int
    num_heads: int
    ffn_dim: int


MODEL_PRESETS: dict[str, ModelPreset] = {
    # ~0.96M params (~3.7 MB ONNX): fast 2h training on Apple M5 16GB MPS
    "1m": ModelPreset(d_model=128, num_layers=4, num_heads=4, ffn_dim=352),
    # ~3.00M params (~11.6 MB ONNX): balanced GPU training (~4 GB VRAM), ~60 ms MCTS on M5
    "3m": ModelPreset(d_model=192, num_layers=6, num_heads=6, ffn_dim=512),
    # ~8.1M params (~32 MB ONNX): high-capacity 16GB GPU training (5070 Ti / 4070 Ti), ~160 ms MCTS on M5
    "8m": ModelPreset(d_model=256, num_layers=9, num_heads=8, ffn_dim=768),
}


def _init_linear(layer: nn.Linear, std: float = 0.02) -> nn.Linear:
    nn.init.normal_(layer.weight, mean=0.0, std=std)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


def _mlp_head(in_dim: int, hid: int, out_dim: int = 1, tanh: bool = False) -> nn.Sequential:
    mods: list[nn.Module] = [
        _init_linear(nn.Linear(in_dim, hid)),
        nn.SiLU(),
        _init_linear(nn.Linear(hid, out_dim), std=0.01),
    ]
    if tanh:
        mods.append(nn.Tanh())
    return nn.Sequential(*mods)


class MultiHeadSelfAttention(nn.Module):
    """Explicit MatMul+Softmax MHSA (no fused SDPA op) for clean ONNX opset-17 / tract-onnx export."""

    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.qkv = _init_linear(nn.Linear(d_model, 3 * d_model, bias=False))
        self.proj = _init_linear(nn.Linear(d_model, d_model, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, seq_len, d_model)
        return self.proj(out)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int) -> None:
        super().__init__()
        self.gate_up = _init_linear(nn.Linear(d_model, 2 * ffn_dim, bias=False))
        self.down = _init_linear(nn.Linear(ffn_dim, d_model, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, num_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class SplendorTransformer(nn.Module):
    """Entity Transformer outputting `(logits [B, 72], value [B, 4], aux [B, 2])`."""

    def __init__(
        self,
        d_model: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        ffn_dim: int | None = None,
        obs_dim: int = OBS_DIM,
        action_dim: int = ACTION_DIM,
        value_dim: int = VALUE_DIM,
    ) -> None:
        super().__init__()
        assert obs_dim == OBS_DIM and action_dim == ACTION_DIM
        if ffn_dim is None:
            ffn_dim = ((int(d_model * 8 / 3) + 31) // 32) * 32

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.value_dim = value_dim
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim

        # Static structural buffers (no learnable color bias; 5! augmentation enforces exact symmetry)
        slot_meta = torch.zeros(15, 4)
        for t in range(3):
            slot_meta[t * 4 : (t + 1) * 4, t] = 1.0
        slot_meta[12:15, 3] = 1.0
        self.register_buffer("slot_meta", slot_meta)
        self.register_buffer("opp_seat_eye", torch.eye(3))
        self.register_buffer("opp_res_seat_eye", torch.eye(3).repeat_interleave(3, dim=0))
        self.register_buffer("color_eye", torch.eye(5))

        triple_mat = torch.zeros(10, 5)
        for i, (a, b, c) in enumerate(TRIPLES):
            triple_mat[i, [a, b, c]] = 1.0
        self.register_buffer("triple_mat", triple_mat)

        pair_mat = torch.zeros(10, 5)
        for i, (a, b) in enumerate(PAIRS):
            pair_mat[i, [a, b]] = 1.0
        self.register_buffer("pair_mat", pair_mat)

        # Entity token projections (raw obs slices -> d_model)
        self.global_proj = _init_linear(nn.Linear(22, d_model))
        self.card_proj = _init_linear(nn.Linear(18 + 4, d_model))
        self.noble_proj = _init_linear(nn.Linear(8, d_model))
        self.self_proj = _init_linear(nn.Linear(20, d_model))
        self.opp_proj = _init_linear(nn.Linear(18 + 3, d_model))
        self.opp_res_proj = _init_linear(nn.Linear(15 + 3, d_model))
        self.color_proj = _init_linear(nn.Linear(4 + 5, d_model))

        # 8 entity-group type embeddings (broadcast per group; no per-slot/per-color bias)
        self.type_emb = nn.Parameter(torch.randn(8, d_model) * 0.02)

        # Pre-Norm Transformer backbone
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, num_heads, ffn_dim) for _ in range(num_layers)]
        )
        self.final_ln = nn.LayerNorm(d_model)

        # Action-aligned policy heads (total 72 logits)
        hid = max(64, d_model // 2)
        self.buy_board_head = _mlp_head(d_model, hid, 1)
        self.buy_reserved_head = _mlp_head(d_model, hid, 1)
        self.reserve_board_head = _mlp_head(d_model, hid, 1)
        self.misc_head = _mlp_head(d_model * 2, hid, 5)  # 3 blind reserve + pass + discard_gold
        self.take2_same_head = _mlp_head(d_model, hid, 1)
        self.take3_diff_head = _mlp_head(d_model, hid, 1)
        self.take2_diff_head = _mlp_head(d_model, hid, 1)
        self.take1_head = _mlp_head(d_model, hid, 1)
        self.discard_color_head = _mlp_head(d_model, hid, 1)
        self.noble_head = _mlp_head(d_model, hid, 1)

        # 4-seat clockwise value head + KataGo-style game-end auxiliary head
        self.value_head = _mlp_head(d_model * 2, d_model, value_dim, tanh=True)
        self.aux_head = _mlp_head(d_model * 2, hid, AUX_DIM, tanh=False)

    @classmethod
    def from_preset(cls, preset_name: str) -> "SplendorTransformer":
        p = MODEL_PRESETS[preset_name]
        return cls(
            d_model=p.d_model,
            num_layers=p.num_layers,
            num_heads=p.num_heads,
            ffn_dim=p.ffn_dim,
        )

    def _tokenize(self, obs: torch.Tensor) -> torch.Tensor:
        bsz = obs.shape[0]
        t_glob = self.global_proj(obs[:, SL_GLOB]).unsqueeze(1) + self.type_emb[0]

        board_raw = obs[:, SL_BOARD].reshape(bsz, 12, 18)
        res_raw = obs[:, SL_SELF_RES].reshape(bsz, 3, 18)
        cards_in = torch.cat(
            [torch.cat([board_raw, res_raw], dim=1), self.slot_meta.unsqueeze(0).expand(bsz, -1, -1)],
            dim=-1,
        )
        cards_tok = self.card_proj(cards_in)
        t_board = cards_tok[:, :12] + self.type_emb[1]
        t_self_res = cards_tok[:, 12:] + self.type_emb[2]

        t_nobles = self.noble_proj(obs[:, SL_NOBLES].reshape(bsz, 5, 8)) + self.type_emb[3]
        t_self = self.self_proj(obs[:, SL_SELF_SUM]).unsqueeze(1) + self.type_emb[4]

        opps_raw = torch.stack([obs[:, o : o + 18] for o in OPP_OFFSETS], dim=1)
        t_opps = (
            self.opp_proj(torch.cat([opps_raw, self.opp_seat_eye.unsqueeze(0).expand(bsz, -1, -1)], dim=-1))
            + self.type_emb[5]
        )

        opp_res_raw = torch.cat(
            [obs[:, o + 18 : o + 63].reshape(bsz, 3, 15) for o in OPP_OFFSETS], dim=1
        )
        t_opp_res = (
            self.opp_res_proj(
                torch.cat([opp_res_raw, self.opp_res_seat_eye.unsqueeze(0).expand(bsz, -1, -1)], dim=-1)
            )
            + self.type_emb[6]
        )

        color_raw = torch.stack(
            [obs[:, 0:5], obs[:, 5:10], obs[:, 280:285], obs[:, 287:292]], dim=-1
        )
        t_colors = (
            self.color_proj(torch.cat([color_raw, self.color_eye.unsqueeze(0).expand(bsz, -1, -1)], dim=-1))
            + self.type_emb[7]
        )

        # Total: 1 + 12 + 3 + 5 + 1 + 3 + 9 + 5 = 39 tokens
        return torch.cat([t_glob, t_board, t_self_res, t_nobles, t_self, t_opps, t_opp_res, t_colors], dim=1)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self._tokenize(obs)
        for blk in self.blocks:
            x = blk(x)
        x = self.final_ln(x)

        h_glob = x[:, 0]
        h_board = x[:, 1:13]
        h_self_res = x[:, 13:16]
        h_nobles = x[:, 16:21]
        h_self = x[:, 21]
        h_colors = x[:, 34:39]

        ctx = torch.cat([h_glob, h_self], dim=-1)
        misc = self.misc_head(ctx)

        logits = torch.cat(
            [
                self.buy_board_head(h_board).squeeze(-1),
                self.buy_reserved_head(h_self_res).squeeze(-1),
                self.reserve_board_head(h_board).squeeze(-1),
                misc[:, 0:3],
                self.take2_same_head(h_colors).squeeze(-1),
                self.take3_diff_head(torch.matmul(self.triple_mat, h_colors)).squeeze(-1),
                self.take2_diff_head(torch.matmul(self.pair_mat, h_colors)).squeeze(-1),
                self.take1_head(h_colors).squeeze(-1),
                misc[:, 3:4],
                self.discard_color_head(h_colors).squeeze(-1),
                misc[:, 4:5],
                self.noble_head(h_nobles).squeeze(-1),
            ],
            dim=-1,
        )
        return logits, self.value_head(ctx), self.aux_head(ctx)

    @staticmethod
    def mask_logits(logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
        return torch.where(legal_mask, logits, torch.tensor(-1e9, dtype=logits.dtype, device=logits.device))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class OnnxExportWrapper(nn.Module):
    """Exports `(logits [1, 72], value [1, 4])` for pure-Rust `tract-onnx` inference."""

    def __init__(self, core: SplendorTransformer) -> None:
        super().__init__()
        self.core = core

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits, value_vec, _aux = self.core(obs)
        return logits, value_vec


def save_checkpoint(
    path: str | Path,
    model: SplendorTransformer,
    num_players: int,
    stage: str = "gumbel_az",
    **extra: Any,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": "entity_transformer",
        "model_state": model.state_dict(),
        "config": {
            "obs_dim": model.obs_dim,
            "action_dim": model.action_dim,
            "value_dim": model.value_dim,
            "d_model": model.d_model,
            "num_layers": model.num_layers,
            "num_heads": model.num_heads,
            "ffn_dim": model.ffn_dim,
            "num_players": num_players,
        },
        "stage": stage,
        **extra,
    }
    torch.save(payload, out)
    return out


def load_checkpoint(path: str | Path, device: torch.device) -> Tuple[SplendorTransformer, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = SplendorTransformer(
        d_model=cfg.get("d_model", 128),
        num_layers=cfg.get("num_layers", 4),
        num_heads=cfg.get("num_heads", 4),
        ffn_dim=cfg.get("ffn_dim"),
        obs_dim=cfg.get("obs_dim", OBS_DIM),
        action_dim=cfg.get("action_dim", ACTION_DIM),
        value_dim=cfg.get("value_dim", VALUE_DIM),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def select_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def detect_hardware_profile(preferred: str = "auto") -> str:
    if preferred != "auto":
        return preferred
    if torch.cuda.is_available():
        return "3m"
    return "1m"


def format_param_size(num_params: int) -> str:
    """Format parameter count as integer + unit (e.g., 964k, 3m, 8b)."""
    if num_params >= 1_000_000_000:
        return f"{round(num_params / 1_000_000_000)}b"
    if num_params >= 1_000_000:
        return f"{round(num_params / 1_000_000)}m"
    if num_params >= 1_000:
        return f"{round(num_params / 1_000)}k"
    return str(num_params)


def default_onnx_filename(num_players: int, num_params: int) -> str:
    return f"splendor_az_p{num_players}_{format_param_size(num_params)}.onnx"


def resolve_run_dir(
    checkpoints_root: str | Path,
    num_players: int,
    resume: str | int | None = None,
) -> tuple[Path, int, bool]:
    """Resolve `checkpoints/az_p{N}_{id}` directory.

    - `resume=None`: creates next sequential run id (`max_existing + 1`, starting at 1).
    - `resume="latest"` (i.e. `--resume` with no id): picks highest existing id.
    - `resume=<int>` (e.g. `--resume 2`): picks `az_p{N}_2`.
    Returns `(run_dir, run_id, is_resuming)`.
    """
    root = Path(checkpoints_root)
    prefix = f"az_p{num_players}_"
    pat = re.compile(rf"^{re.escape(prefix)}(\d+)$")
    existing_ids: list[int] = []
    if root.is_dir():
        for child in root.iterdir():
            if child.is_dir():
                m = pat.match(child.name)
                if m:
                    existing_ids.append(int(m.group(1)))
    existing_ids.sort()

    if resume is None:
        next_id = (existing_ids[-1] + 1) if existing_ids else 1
        return root / f"{prefix}{next_id}", next_id, False

    if str(resume).lower() in ("latest", "true"):
        if not existing_ids:
            return root / f"{prefix}1", 1, False
        latest_id = existing_ids[-1]
        return root / f"{prefix}{latest_id}", latest_id, True

    try:
        target_id = int(resume)
    except ValueError as exc:
        raise ValueError(f"--resume expects an integer run id or no value (got '{resume}')") from exc
    if target_id < 1:
        raise ValueError(f"--resume run id must be >= 1 (got {target_id})")
    return root / f"{prefix}{target_id}", target_id, True

