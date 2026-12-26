"""Entity-Aligned, Color-Equivariant Actor-Critic for Splendor (2-4 Players).

Slices the canonical 541-dim observation into structured entities and shares weights across:
  - 15 cards (12 board + 3 self-reserved) via `card_enc`
  - 5 nobles via `noble_enc`
  - 3 opponent seats via `opp_enc` + DeepSets masked mean/max pooling
  - 5 gem colors via `color_enc` + incidence matrices for pairs/triples (color-equivariant)
  - 4-seat clockwise value head `[v_self, v_opp1, v_opp2, v_opp3]` for multi-player MCTS

All ops use standard ONNX opset-17 primitives for zero-dependency Rust `tract-onnx` serving.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Tuple

import torch
import torch.nn as nn
from torch.distributions import Categorical

OBS_DIM = 541
ACTION_DIM = 72
AUX_DIM = 2  # [final_score_margin_norm, remaining_turns_norm]
MAX_PLAYERS = 4
VALUE_DIM = MAX_PLAYERS

# Canonical 541-dim observation block offsets (mirrors `crates/engine/src/splendor/ai.rs`)
SL_GLOB = slice(0, 22)
SL_BOARD = slice(22, 238)       # 12 x 18
SL_NOBLES = slice(238, 278)     # 5 x 8
SL_SELF_SUM = slice(278, 298)   # 20
SL_SELF_RES = slice(298, 352)   # 3 x 18
OPP_OFFSETS = (352, 415, 478)   # each opponent = 18 summary + 3x15 reserved = 63

TRIPLES: Tuple[Tuple[int, int, int], ...] = (
    (0, 1, 2), (0, 1, 3), (0, 1, 4), (0, 2, 3), (0, 2, 4),
    (0, 3, 4), (1, 2, 3), (1, 2, 4), (1, 3, 4), (2, 3, 4),
)
PAIRS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (0, 2), (0, 3), (0, 4), (1, 2),
    (1, 3), (1, 4), (2, 3), (2, 4), (3, 4),
)


def _ortho(layer: nn.Linear, gain: float = math.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


def _encoder(in_dim: int, out_dim: int, layers: int = 2) -> nn.Sequential:
    mods: list[nn.Module] = [_ortho(nn.Linear(in_dim, out_dim)), nn.LayerNorm(out_dim), nn.SiLU()]
    for _ in range(layers - 1):
        mods += [_ortho(nn.Linear(out_dim, out_dim)), nn.LayerNorm(out_dim), nn.SiLU()]
    return nn.Sequential(*mods)


def _head(
    in_dim: int, hid: int, out_dim: int = 1, gain: float = 0.01, tanh: bool = False
) -> nn.Sequential:
    mods: list[nn.Module] = [
        _ortho(nn.Linear(in_dim, hid)),
        nn.SiLU(),
        _ortho(nn.Linear(hid, out_dim), gain=gain),
    ]
    if tanh:
        mods.append(nn.Tanh())
    return nn.Sequential(*mods)


class PreNormResBlock(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.fc1 = _ortho(nn.Linear(hidden_dim, hidden_dim))
        self.act = nn.SiLU()
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.fc2 = _ortho(nn.Linear(hidden_dim, hidden_dim), gain=0.7)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.norm2(self.fc1(self.act(self.norm1(x))))))


class SplendorActorCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        action_dim: int = ACTION_DIM,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        value_dim: int = VALUE_DIM,
    ) -> None:
        super().__init__()
        assert obs_dim == OBS_DIM and action_dim == ACTION_DIM
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.value_dim = value_dim

        card_dim, noble_dim, opp_dim, color_dim = 128, 64, 64, 96

        # Static slot markers & color-combination incidence matrices
        slot_meta = torch.zeros(15, 4)
        for t in range(3):
            slot_meta[t * 4 : (t + 1) * 4, t] = 1.0
        slot_meta[12:15, 3] = 1.0
        self.register_buffer("slot_meta", slot_meta)
        self.register_buffer("opp_slot_meta", torch.eye(3))

        triple_mat = torch.zeros(10, 5)
        for i, (a, b, c) in enumerate(TRIPLES):
            triple_mat[i, [a, b, c]] = 1.0
        self.register_buffer("triple_mat", triple_mat)

        pair_mat = torch.zeros(10, 5)
        for i, (a, b) in enumerate(PAIRS):
            pair_mat[i, [a, b]] = 1.0
        self.register_buffer("pair_mat", pair_mat)

        # Shared entity encoders
        self.card_enc = _encoder(18 + 4, card_dim, layers=2)
        self.noble_enc = _encoder(8, noble_dim, layers=2)
        self.opp_enc = _encoder(18 + 3, opp_dim, layers=2)
        self.opp_res_enc = _encoder(15, 48, layers=1)

        # Global strategic trunk (858 -> hidden_dim)
        global_in = 42 + opp_dim * 2 + card_dim * 4 + noble_dim * 2 + 48
        self.global_proj = _encoder(global_in, hidden_dim, layers=1)
        self.blocks = nn.ModuleList([PreNormResBlock(hidden_dim) for _ in range(num_blocks)])
        self.trunk_norm = nn.LayerNorm(hidden_dim)

        # Per-color equivariant encoder (18 color features + trunk -> color_dim)
        self.color_enc = _encoder(18 + hidden_dim, color_dim, layers=2)

        # Action-aligned policy heads (total 72 logits)
        self.buy_board_head = _head(card_dim + hidden_dim, 96)
        self.buy_reserved_head = _head(card_dim + hidden_dim, 96)
        self.reserve_board_head = _head(card_dim + hidden_dim, 96)
        self.misc_head = _head(hidden_dim, 64, out_dim=5)  # 3 blind reserve + pass + discard_gold
        self.take2_same_head = _head(color_dim, 64)
        self.take3_diff_head = _head(color_dim + hidden_dim, 96)
        self.take2_diff_head = _head(color_dim + hidden_dim, 64)
        self.take1_head = _head(color_dim, 48)
        self.discard_color_head = _head(color_dim, 48)
        self.noble_head = _head(noble_dim + hidden_dim, 64)

        # 4-seat value vector & auxiliary heads
        self.value_head = _head(hidden_dim, 128, out_dim=value_dim, gain=1.0, tanh=True)
        self.aux_head = _head(hidden_dim, 64, out_dim=AUX_DIM, gain=1.0)

    def _extract_color_features(
        self,
        obs: torch.Tensor,
        board_raw: torch.Tensor,
        res_raw: torch.Tensor,
        nobles_raw: torch.Tensor,
    ) -> torch.Tensor:
        """Build [B, 5, 18] color-equivariant features for each gem color 0..5."""
        bank_gems, bank_ge4 = obs[:, 0:5], obs[:, 5:10]
        my_gems, my_bonuses = obs[:, 280:285], obs[:, 287:292]

        opp_present = torch.stack([obs[:, o] for o in OPP_OFFSETS], dim=1)
        opp_cnt = opp_present.sum(dim=1, keepdim=True).clamp(min=1.0)
        opp_gems = torch.stack([obs[:, o + 3 : o + 8] for o in OPP_OFFSETS], dim=1)
        opp_bonuses = torch.stack([obs[:, o + 10 : o + 15] for o in OPP_OFFSETS], dim=1)

        def _card_demand(raw: torch.Tensor, base_w: float, scale: float) -> Tuple[torch.Tensor, torch.Tensor]:
            sf = raw[:, :, 12:17]
            urgency = raw[:, :, 0:1] * (base_w + raw[:, :, 1:2]) / (0.15 + sf.sum(dim=-1, keepdim=True))
            urgent = ((sf > 0.001).to(obs.dtype) * urgency).sum(dim=1) / scale
            return urgent, sf.sum(dim=1) / scale

        board_urgent, board_sf = _card_demand(board_raw, 0.4, 4.0)
        res_urgent, res_sf = _card_demand(res_raw, 0.6, 2.0)

        n_cost = nobles_raw[:, :, 2:7]
        n_sf = torch.clamp(n_cost * 4.0 - my_bonuses.unsqueeze(1) * 7.0, min=0.0) / 4.0

        return torch.stack(
            [
                bank_gems,
                bank_ge4,
                my_gems,
                my_bonuses,
                opp_gems.max(dim=1).values,
                opp_gems.sum(dim=1) / opp_cnt,
                opp_bonuses.max(dim=1).values,
                opp_bonuses.sum(dim=1) / opp_cnt,
                opp_gems[:, 0],
                opp_bonuses[:, 0],
                board_urgent,
                board_sf,
                board_raw[:, :, 2:7].sum(dim=1) / 4.0,
                board_raw[:, :, 7:12].sum(dim=1) / 4.0,
                res_urgent,
                res_sf,
                n_cost.sum(dim=1) / 3.0,
                (n_sf * nobles_raw[:, :, 0:1]).sum(dim=1) / 3.0,
            ],
            dim=-1,
        )

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = obs.shape[0]
        glob_bank = obs[:, SL_GLOB]
        board_raw = obs[:, SL_BOARD].reshape(B, 12, 18)
        nobles_raw = obs[:, SL_NOBLES].reshape(B, 5, 8)
        self_sum = obs[:, SL_SELF_SUM]
        res_raw = obs[:, SL_SELF_RES].reshape(B, 3, 18)

        opps_raw = torch.stack([obs[:, o : o + 18] for o in OPP_OFFSETS], dim=1)
        opp_res_all = torch.cat(
            [obs[:, o + 18 : o + 63].reshape(B, 3, 15) for o in OPP_OFFSETS], dim=1
        )

        # 1. Shared entity embeddings
        cards_raw = torch.cat([board_raw, res_raw], dim=1)
        cards_emb = self.card_enc(
            torch.cat([cards_raw, self.slot_meta.unsqueeze(0).expand(B, -1, -1)], dim=-1)
        )
        board_emb, res_emb = cards_emb[:, :12], cards_emb[:, 12:]
        nobles_emb = self.noble_enc(nobles_raw)

        opp_present = opps_raw[:, :, 0:1]
        opps_emb = self.opp_enc(
            torch.cat([opps_raw, self.opp_slot_meta.unsqueeze(0).expand(B, -1, -1)], dim=-1)
        )
        opp_mean = (opps_emb * opp_present).sum(dim=1) / opp_present.sum(dim=1).clamp(min=1.0)
        opp_max = torch.where(opp_present > 0.5, opps_emb, torch.full_like(opps_emb, -1e4)).max(dim=1).values
        opp_res_max = self.opp_res_enc(opp_res_all).max(dim=1).values

        # 2. Global residual trunk
        global_cat = torch.cat(
            [
                glob_bank,
                self_sum,
                opp_mean,
                opp_max,
                board_emb.mean(dim=1),
                board_emb.max(dim=1).values,
                res_emb.mean(dim=1),
                res_emb.max(dim=1).values,
                nobles_emb.mean(dim=1),
                nobles_emb.max(dim=1).values,
                opp_res_max,
            ],
            dim=-1,
        )
        h = self.global_proj(global_cat)
        for blk in self.blocks:
            h = blk(h)
        h = self.trunk_norm(h)

        # 3. Color-equivariant embeddings & action-aligned logits
        def _expand_h(k: int) -> torch.Tensor:
            return h.unsqueeze(1).expand(-1, k, -1)

        color_raw = self._extract_color_features(obs, board_raw, res_raw, nobles_raw)
        color_emb = self.color_enc(torch.cat([color_raw, _expand_h(5)], dim=-1))
        misc = self.misc_head(h)

        logits = torch.cat(
            [
                self.buy_board_head(torch.cat([board_emb, _expand_h(12)], dim=-1)).squeeze(-1),
                self.buy_reserved_head(torch.cat([res_emb, _expand_h(3)], dim=-1)).squeeze(-1),
                self.reserve_board_head(torch.cat([board_emb, _expand_h(12)], dim=-1)).squeeze(-1),
                misc[:, 0:3],
                self.take2_same_head(color_emb).squeeze(-1),
                self.take3_diff_head(torch.cat([torch.matmul(self.triple_mat, color_emb), _expand_h(10)], dim=-1)).squeeze(-1),
                self.take2_diff_head(torch.cat([torch.matmul(self.pair_mat, color_emb), _expand_h(10)], dim=-1)).squeeze(-1),
                self.take1_head(color_emb).squeeze(-1),
                misc[:, 3:4],
                self.discard_color_head(color_emb).squeeze(-1),
                misc[:, 4:5],
                self.noble_head(torch.cat([nobles_emb, _expand_h(5)], dim=-1)).squeeze(-1),
            ],
            dim=-1,
        )
        return logits, self.value_head(h), self.aux_head(h)

    @staticmethod
    def mask_logits(logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
        """Mask illegal logits to -1e9 before softmax (Huang & Ontanon, 2022)."""
        return torch.where(legal_mask, logits, torch.tensor(-1e9, dtype=logits.dtype, device=logits.device))

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        legal_mask: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value_vec, aux = self.forward(obs)
        masked = self.mask_logits(logits, legal_mask)
        dist = Categorical(logits=masked)
        if action is None:
            action = masked.argmax(dim=-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value_vec, aux

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class OnnxExportWrapper(nn.Module):
    """Exports `(logits [1, 72], value [1, 4])` for pure-Rust `tract-onnx` inference."""

    def __init__(self, core: SplendorActorCritic) -> None:
        super().__init__()
        self.core = core

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits, value_vec, _aux = self.core(obs)
        return logits, value_vec


def save_checkpoint(
    path: str | Path,
    model: SplendorActorCritic,
    num_players: int,
    stage: str,
    **extra: Any,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "config": {
            "obs_dim": model.obs_dim,
            "action_dim": model.action_dim,
            "hidden_dim": model.hidden_dim,
            "num_blocks": model.num_blocks,
            "value_dim": model.value_dim,
            "num_players": num_players,
        },
        "stage": stage,
        **extra,
    }
    torch.save(payload, out)
    return out


def load_checkpoint(path: str | Path, device: torch.device) -> Tuple[SplendorActorCritic, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = ckpt.get("config", {})
    model = SplendorActorCritic(
        obs_dim=cfg.get("obs_dim", OBS_DIM),
        action_dim=cfg.get("action_dim", ACTION_DIM),
        hidden_dim=cfg.get("hidden_dim", 256),
        num_blocks=cfg.get("num_blocks", 2),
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
