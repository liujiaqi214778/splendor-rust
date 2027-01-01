"""Entity Transformer Policy+Value Network for Splendor (Gumbel AlphaZero, 2-4P).

All game/observation/action dimensions are read directly from Rust's minimal
`boardgame_engine_py.SPLENDOR_SPEC`. Reusable neural building blocks live in `training/common/model.py`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Tuple

import torch
import torch.nn as nn

from common.model import (
    BaseGameNet,
    TransformerBlock,
    TransformerPreset,
    init_linear,
    mlp_head,
)
from common.utils import (
    atomic_torch_save,
    detect_hardware_profile as _detect_hardware_profile,
    format_param_size,
    resolve_run_dir as _resolve_run_dir,
    select_device,
)

ModelPreset = TransformerPreset

MODEL_PRESETS: dict[str, ModelPreset] = {
    # ~0.96M params (~3.7 MB ONNX): fast 2h training on Apple M5 16GB MPS
    "1m": ModelPreset(d_model=128, num_layers=4, num_heads=4, ffn_dim=352),
    # ~3.00M params (~11.6 MB ONNX): balanced GPU training (~4 GB VRAM), ~60 ms MCTS on M5
    "3m": ModelPreset(d_model=192, num_layers=6, num_heads=6, ffn_dim=512),
    # ~8.1M params (~32 MB ONNX): high-capacity 16GB GPU training (5070 Ti / 4070 Ti), ~160 ms MCTS on M5
    "8m": ModelPreset(d_model=256, num_layers=9, num_heads=8, ffn_dim=768),
}

_CACHED_SPEC: Any | None = None


def get_splendor_spec() -> Any:
    """Return the frozen Rust `SplendorSpec` struct exposed by `boardgame_engine_py`."""
    global _CACHED_SPEC
    if _CACHED_SPEC is None:
        try:
            import boardgame_engine_py as engine
        except ImportError as exc:
            raise ImportError(
                "boardgame_engine_py is not built yet. Run `maturin develop --uv --release "
                "--manifest-path ../../crates/engine-py/Cargo.toml` or launch `train.py` without `--skip-build`."
            ) from exc
        _CACHED_SPEC = engine.SPLENDOR_SPEC
    return _CACHED_SPEC


class SplendorTransformer(BaseGameNet):
    """Entity Transformer outputting `(logits [B, action_dim], value [B, value_dim], aux [B, aux_dim])`."""

    def __init__(
        self,
        d_model: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        ffn_dim: int | None = None,
        obs_dim: int | None = None,
        action_dim: int | None = None,
        value_dim: int | None = None,
        spec: Any | None = None,
    ) -> None:
        super().__init__()
        s = spec if spec is not None else get_splendor_spec()

        resolved_obs_dim = s.obs_dim if obs_dim is None else obs_dim
        resolved_action_dim = s.action_dim if action_dim is None else action_dim
        resolved_value_dim = s.value_dim if value_dim is None else value_dim
        assert resolved_obs_dim == s.obs_dim and resolved_action_dim == s.action_dim, (
            f"Spec mismatch: expected obs_dim={s.obs_dim}, action_dim={s.action_dim}; "
            f"got obs_dim={resolved_obs_dim}, action_dim={resolved_action_dim}"
        )
        if ffn_dim is None:
            ffn_dim = ((int(d_model * 8 / 3) + 31) // 32) * 32

        self.spec = s
        self.obs_dim = resolved_obs_dim
        self.action_dim = resolved_action_dim
        self.value_dim = resolved_value_dim
        self.aux_dim = s.aux_dim
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim

        # Derive sequential observation slices from section widths
        num_board_cards = s.num_tiers * s.board_slots_per_tier
        max_opponents = s.max_players - 1
        opp_stride = s.opp_summary_dim + s.max_reserved * s.opp_reserved_dim
        self._num_board_cards = num_board_cards
        self._opp_stride = opp_stride

        cur = 0
        self._sl_glob = slice(cur, cur + s.global_dim)
        cur += s.global_dim
        self._sl_board = slice(cur, cur + num_board_cards * s.card_dim)
        cur += num_board_cards * s.card_dim
        self._sl_nobles = slice(cur, cur + s.max_nobles_board * s.noble_dim)
        cur += s.max_nobles_board * s.noble_dim
        self._sl_self_sum = slice(cur, cur + s.self_summary_dim)
        cur += s.self_summary_dim
        self._sl_self_res = slice(cur, cur + s.max_reserved * s.card_dim)
        cur += s.max_reserved * s.card_dim
        self._opp_offsets = tuple(cur + i * opp_stride for i in range(max_opponents))
        assert cur + max_opponents * opp_stride == s.obs_dim
        self._color_feature_starts = tuple(s.color_feature_starts)

        # Derive token index slices sequentially
        self._tok_glob = 0
        self._tok_board = slice(1, 1 + num_board_cards)
        self._tok_self_res = slice(self._tok_board.stop, self._tok_board.stop + s.max_reserved)
        self._tok_nobles = slice(self._tok_self_res.stop, self._tok_self_res.stop + s.max_nobles_board)
        self._tok_self = self._tok_nobles.stop
        opp_end = self._tok_self + 1 + max_opponents + max_opponents * s.max_reserved
        self._tok_colors = slice(opp_end, opp_end + s.num_colors)

        # Static structural buffers (no learnable color bias; 5! augmentation enforces exact symmetry)
        num_cards = num_board_cards + s.max_reserved
        slot_meta_dim = s.num_tiers + 1
        slot_meta = torch.zeros(num_cards, slot_meta_dim)
        for t in range(s.num_tiers):
            s0 = t * s.board_slots_per_tier
            slot_meta[s0 : s0 + s.board_slots_per_tier, t] = 1.0
        slot_meta[num_board_cards:, s.num_tiers] = 1.0
        self.register_buffer("slot_meta", slot_meta)
        self.register_buffer("opp_seat_eye", torch.eye(max_opponents))
        self.register_buffer(
            "opp_res_seat_eye",
            torch.eye(max_opponents).repeat_interleave(s.max_reserved, dim=0),
        )
        self.register_buffer("color_eye", torch.eye(s.num_colors))

        triple_mat = torch.zeros(len(s.triples), s.num_colors)
        for i, (a, b, c) in enumerate(s.triples):
            triple_mat[i, [a, b, c]] = 1.0
        self.register_buffer("triple_mat", triple_mat)

        pair_mat = torch.zeros(len(s.pairs), s.num_colors)
        for i, (a, b) in enumerate(s.pairs):
            pair_mat[i, [a, b]] = 1.0
        self.register_buffer("pair_mat", pair_mat)

        # Entity token projections (raw obs slices -> d_model)
        self.global_proj = init_linear(nn.Linear(s.global_dim, d_model))
        self.card_proj = init_linear(nn.Linear(s.card_dim + slot_meta_dim, d_model))
        self.noble_proj = init_linear(nn.Linear(s.noble_dim, d_model))
        self.self_proj = init_linear(nn.Linear(s.self_summary_dim, d_model))
        self.opp_proj = init_linear(nn.Linear(s.opp_summary_dim + max_opponents, d_model))
        self.opp_res_proj = init_linear(nn.Linear(s.opp_reserved_dim + max_opponents, d_model))
        self.color_proj = init_linear(nn.Linear(len(self._color_feature_starts) + s.num_colors, d_model))

        # 8 entity-group type embeddings (broadcast per group; no per-slot/per-color bias)
        self.type_emb = nn.Parameter(torch.randn(8, d_model) * 0.02)

        # Pre-Norm Transformer backbone
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, num_heads, ffn_dim) for _ in range(num_layers)]
        )
        self.final_ln = nn.LayerNorm(d_model)

        # Action-aligned policy heads (total `action_dim` logits)
        hid = max(64, d_model // 2)
        self.buy_board_head = mlp_head(d_model, hid, 1)
        self.buy_reserved_head = mlp_head(d_model, hid, 1)
        self.reserve_board_head = mlp_head(d_model, hid, 1)
        self.misc_head = mlp_head(d_model * 2, hid, s.num_tiers + 2)  # blind reserves + pass + discard_gold
        self.take2_same_head = mlp_head(d_model, hid, 1)
        self.take3_diff_head = mlp_head(d_model, hid, 1)
        self.take2_diff_head = mlp_head(d_model, hid, 1)
        self.take1_head = mlp_head(d_model, hid, 1)
        self.discard_color_head = mlp_head(d_model, hid, 1)
        self.noble_head = mlp_head(d_model, hid, 1)

        # Multi-seat clockwise value head + KataGo-style game-end auxiliary head
        self.value_head = mlp_head(d_model * 2, d_model, resolved_value_dim, tanh=True)
        self.aux_head = mlp_head(d_model * 2, hid, s.aux_dim, tanh=False)

    @classmethod
    def from_preset(cls, preset_name: str, spec: Any | None = None) -> "SplendorTransformer":
        p = MODEL_PRESETS[preset_name]
        return cls(
            d_model=p.d_model,
            num_layers=p.num_layers,
            num_heads=p.num_heads,
            ffn_dim=p.ffn_dim,
            spec=spec,
        )

    def _tokenize(self, obs: torch.Tensor) -> torch.Tensor:
        bsz = obs.shape[0]
        s = self.spec

        t_glob = self.global_proj(obs[:, self._sl_glob]).unsqueeze(1) + self.type_emb[0]

        board_raw = obs[:, self._sl_board].reshape(bsz, self._num_board_cards, s.card_dim)
        res_raw = obs[:, self._sl_self_res].reshape(bsz, s.max_reserved, s.card_dim)
        cards_in = torch.cat(
            [torch.cat([board_raw, res_raw], dim=1), self.slot_meta.unsqueeze(0).expand(bsz, -1, -1)],
            dim=-1,
        )
        cards_tok = self.card_proj(cards_in)
        t_board = cards_tok[:, : self._num_board_cards] + self.type_emb[1]
        t_self_res = cards_tok[:, self._num_board_cards :] + self.type_emb[2]

        t_nobles = (
            self.noble_proj(obs[:, self._sl_nobles].reshape(bsz, s.max_nobles_board, s.noble_dim))
            + self.type_emb[3]
        )
        t_self = self.self_proj(obs[:, self._sl_self_sum]).unsqueeze(1) + self.type_emb[4]

        opps_raw = torch.stack([obs[:, o : o + s.opp_summary_dim] for o in self._opp_offsets], dim=1)
        t_opps = (
            self.opp_proj(torch.cat([opps_raw, self.opp_seat_eye.unsqueeze(0).expand(bsz, -1, -1)], dim=-1))
            + self.type_emb[5]
        )

        opp_res_raw = torch.cat(
            [
                obs[:, o + s.opp_summary_dim : o + self._opp_stride].reshape(
                    bsz, s.max_reserved, s.opp_reserved_dim
                )
                for o in self._opp_offsets
            ],
            dim=1,
        )
        t_opp_res = (
            self.opp_res_proj(
                torch.cat([opp_res_raw, self.opp_res_seat_eye.unsqueeze(0).expand(bsz, -1, -1)], dim=-1)
            )
            + self.type_emb[6]
        )

        color_raw = torch.stack(
            [obs[:, st : st + s.num_colors] for st in self._color_feature_starts], dim=-1
        )
        t_colors = (
            self.color_proj(torch.cat([color_raw, self.color_eye.unsqueeze(0).expand(bsz, -1, -1)], dim=-1))
            + self.type_emb[7]
        )

        return torch.cat([t_glob, t_board, t_self_res, t_nobles, t_self, t_opps, t_opp_res, t_colors], dim=1)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self._tokenize(obs)
        for blk in self.blocks:
            x = blk(x)
        x = self.final_ln(x)

        h_glob = x[:, self._tok_glob]
        h_board = x[:, self._tok_board]
        h_self_res = x[:, self._tok_self_res]
        h_nobles = x[:, self._tok_nobles]
        h_self = x[:, self._tok_self]
        h_colors = x[:, self._tok_colors]

        ctx = torch.cat([h_glob, h_self], dim=-1)
        misc = self.misc_head(ctx)
        n_tiers = self.spec.num_tiers

        logits = torch.cat(
            [
                self.buy_board_head(h_board).squeeze(-1),
                self.buy_reserved_head(h_self_res).squeeze(-1),
                self.reserve_board_head(h_board).squeeze(-1),
                misc[:, 0:n_tiers],
                self.take2_same_head(h_colors).squeeze(-1),
                self.take3_diff_head(torch.matmul(self.triple_mat, h_colors)).squeeze(-1),
                self.take2_diff_head(torch.matmul(self.pair_mat, h_colors)).squeeze(-1),
                self.take1_head(h_colors).squeeze(-1),
                misc[:, n_tiers : n_tiers + 1],
                self.discard_color_head(h_colors).squeeze(-1),
                misc[:, n_tiers + 1 : n_tiers + 2],
                self.noble_head(h_nobles).squeeze(-1),
            ],
            dim=-1,
        )
        return logits, self.value_head(ctx), self.aux_head(ctx)


class OnnxExportWrapper(nn.Module):
    """Exports `(logits [B, action_dim], value [B, value_dim])` for pure-Rust `tract-onnx` inference."""

    def __init__(self, core: SplendorTransformer) -> None:
        super().__init__()
        self.core = core
        # Force explicit opset-17 MatMul+Softmax graph so pure-Rust `tract-onnx` loads cleanly.
        self.core.set_use_sdpa(False)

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
    return atomic_torch_save(payload, out)


def load_checkpoint(
    path: str | Path,
    device: torch.device,
    spec: Any | None = None,
) -> Tuple[SplendorTransformer, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = SplendorTransformer(
        d_model=cfg.get("d_model", 128),
        num_layers=cfg.get("num_layers", 4),
        num_heads=cfg.get("num_heads", 4),
        ffn_dim=cfg.get("ffn_dim"),
        obs_dim=cfg.get("obs_dim"),
        action_dim=cfg.get("action_dim"),
        value_dim=cfg.get("value_dim"),
        spec=spec,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def detect_hardware_profile(preferred: str = "auto") -> str:
    return _detect_hardware_profile(preferred, MODEL_PRESETS)


def default_onnx_filename(num_players: int, num_params: int) -> str:
    return f"splendor_az_p{num_players}_{format_param_size(num_params)}.onnx"


def resolve_run_dir(
    checkpoints_root: str | Path,
    num_players: int,
    resume: str | int | None = None,
) -> tuple[Path, int, bool]:
    """Resolve `checkpoints/az_p{N}_{id}` directory."""
    return _resolve_run_dir(checkpoints_root, f"az_p{num_players}_", resume)
