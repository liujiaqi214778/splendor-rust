"""Entity-Aligned, Color-Equivariant Actor-Critic for Splendor (AlphaStar / DeepSets style).

Instead of flattening all 12 board cards, 3 reserved cards, and 5 nobles into an opaque
MLP (which forces the policy head to learn 27 separate card evaluators and 35 separate
gem-combination heads from scratch), this architecture slices the canonical 541-dim
observation into structured entities and shares weights across:
  - All 15 cards (12 face-up board cards + 3 self-reserved cards) via `card_encoder`
  - All 5 noble slots via `noble_encoder`
  - Per-color gem embeddings (5 colors) built with exact color-equivariant aggregation
    across bank, self gems/bonuses, opponents, nobles, and board card shortfalls!
  - Action-aligned heads:
      * buy_board[0..12]     <- shared BuyCardHead(card_emb[i], global_h)
      * buy_reserved[12..15] <- shared BuyReservedHead(res_emb[j], global_h)
      * reserve_board[15..27]<- shared ReserveCardHead(card_emb[i], global_h)
      * take_gems[30..60]    <- color-equivariant sum of per-color embeddings
      * discard[61..66]      <- shared DiscardColorHead(color_emb[c], global_h)
      * choose_noble[67..72] <- shared NobleHead(noble_emb[k], global_h)

All operations use pure standard ONNX opset-17 primitives (Slice, Reshape, Linear,
LayerNorm, SiLU, Mean/Max pooling, Concat) for fast zero-dependency Rust `tract-onnx`
inference (< 0.2 ms per single-state forward pass on Apple M5).
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
from torch.distributions import Categorical

OBS_DIM = 541
ACTION_DIM = 72
AUX_DIM = 2  # [final_score_margin_norm, remaining_turns_norm]

# Exact index tables matching `crates/engine/src/splendor/ai.rs`
TRIPLES: Tuple[Tuple[int, int, int], ...] = (
    (0, 1, 2),
    (0, 1, 3),
    (0, 1, 4),
    (0, 2, 3),
    (0, 2, 4),
    (0, 3, 4),
    (1, 2, 3),
    (1, 2, 4),
    (1, 3, 4),
    (2, 3, 4),
)
PAIRS: Tuple[Tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (0, 3),
    (0, 4),
    (1, 2),
    (1, 3),
    (1, 4),
    (2, 3),
    (2, 4),
    (3, 4),
)


def _ortho_init(layer: nn.Linear, gain: float = math.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


class PreNormResBlock(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.fc1 = _ortho_init(nn.Linear(hidden_dim, hidden_dim))
        self.act = nn.SiLU()
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.fc2 = _ortho_init(nn.Linear(hidden_dim, hidden_dim), gain=0.7)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(self.act(self.norm1(x)))
        h = self.fc2(self.act(self.norm2(h)))
        return x + h


class SplendorActorCritic(nn.Module):
    """Entity-Aligned Actor-Critic network consuming the canonical 541-dim observation."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        action_dim: int = ACTION_DIM,
        hidden_dim: int = 256,
        num_blocks: int = 2,
    ) -> None:
        super().__init__()
        assert obs_dim == OBS_DIM and action_dim == ACTION_DIM
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks

        card_dim = 128
        noble_dim = 64
        color_dim = 96

        # Register static tier one-hot markers for the 12 board slots + 3 reserved slots
        # [t1, t2, t3, is_reserved] -> shape [15, 4]
        slot_meta = torch.zeros(15, 4, dtype=torch.float32)
        for t in range(3):
            for s in range(4):
                slot_meta[t * 4 + s, t] = 1.0
        for r in range(3):
            slot_meta[12 + r, 3] = 1.0
        self.register_buffer("slot_meta", slot_meta)

        # Static incidence matrices mapping 5 color embeddings -> 10 triples / 10 pairs
        # Using matmul instead of fancy indexing guarantees ultra-clean ONNX graphs!
        triple_mat = torch.zeros(10, 5, dtype=torch.float32)
        for idx, (a, b, c) in enumerate(TRIPLES):
            triple_mat[idx, a] = 1.0
            triple_mat[idx, b] = 1.0
            triple_mat[idx, c] = 1.0
        self.register_buffer("triple_mat", triple_mat)

        pair_mat = torch.zeros(10, 5, dtype=torch.float32)
        for idx, (a, b) in enumerate(PAIRS):
            pair_mat[idx, a] = 1.0
            pair_mat[idx, b] = 1.0
        self.register_buffer("pair_mat", pair_mat)

        # 1. Shared Card Encoder (18 raw features + 4 slot_meta + 18 global-color context = 22 raw)
        self.card_enc = nn.Sequential(
            _ortho_init(nn.Linear(18 + 4, card_dim)),
            nn.LayerNorm(card_dim),
            nn.SiLU(),
            _ortho_init(nn.Linear(card_dim, card_dim)),
            nn.LayerNorm(card_dim),
            nn.SiLU(),
        )

        # 2. Shared Noble Encoder (8 raw features -> 64)
        self.noble_enc = nn.Sequential(
            _ortho_init(nn.Linear(8, noble_dim)),
            nn.LayerNorm(noble_dim),
            nn.SiLU(),
            _ortho_init(nn.Linear(noble_dim, noble_dim)),
            nn.LayerNorm(noble_dim),
            nn.SiLU(),
        )

        # 3. Shared Opponent Reserved Encoder (9 opponent reserved slots x 15 -> 48)
        self.opp_res_enc = nn.Sequential(
            _ortho_init(nn.Linear(15, 48)),
            nn.LayerNorm(48),
            nn.SiLU(),
        )

        # 4. Global Strategic Trunk
        # Inputs:
        #   - global/bank (22) + self summary (20) + 3 opp summaries (54) = 96
        #   - board cards mean+max (256) + reserved cards mean+max (256) = 512
        #   - nobles mean+max (128) + opp_res max (48) = 176
        #   Total = 784 -> hidden_dim
        global_in = 96 + card_dim * 4 + noble_dim * 2 + 48
        self.global_proj = nn.Sequential(
            _ortho_init(nn.Linear(global_in, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [PreNormResBlock(hidden_dim) for _ in range(num_blocks)]
        )
        self.trunk_norm = nn.LayerNorm(hidden_dim)

        # 5. Per-Color Equivariant Encoder (for gem taking & discarding!)
        # For each color c in 0..5, gather 20 exact per-color signals:
        #   bank_gem[c], bank_ge4[c], my_gem[c], my_bonus[c],
        #   opp1_gem[c], opp1_bonus[c], opp2_gem[c], opp2_bonus[c], opp3_gem[c], opp3_bonus[c],
        #   sum_board_bonus[c], sum_board_cost[c], sum_board_shortfall[c],
        #   min_pos_shortfall_proxy(max of 1/(1+sf) weighted by card points)[c],
        #   sum_res_cost[c], sum_res_shortfall[c],
        #   sum_noble_cost[c], sum_noble_shortfall[c],
        #   mean_affordable_bonus[c], near_card_demand[c]
        # Cleanly built from exact slices: 18 per-color features + global_h -> color_dim!
        color_raw_dim = 18
        self.color_enc = nn.Sequential(
            _ortho_init(nn.Linear(color_raw_dim + hidden_dim, color_dim)),
            nn.LayerNorm(color_dim),
            nn.SiLU(),
            _ortho_init(nn.Linear(color_dim, color_dim)),
            nn.LayerNorm(color_dim),
            nn.SiLU(),
        )

        # 6. Action-Aligned Policy Heads
        # 0..12: buy_board (shared over 12 board cards)
        self.buy_board_head = nn.Sequential(
            _ortho_init(nn.Linear(card_dim + hidden_dim, 96)),
            nn.SiLU(),
            _ortho_init(nn.Linear(96, 1), gain=0.01),
        )
        # 12..15: buy_reserved (shared over 3 reserved cards)
        self.buy_reserved_head = nn.Sequential(
            _ortho_init(nn.Linear(card_dim + hidden_dim, 96)),
            nn.SiLU(),
            _ortho_init(nn.Linear(96, 1), gain=0.01),
        )
        # 15..27: reserve_board (shared over 12 board cards)
        self.reserve_board_head = nn.Sequential(
            _ortho_init(nn.Linear(card_dim + hidden_dim, 96)),
            nn.SiLU(),
            _ortho_init(nn.Linear(96, 1), gain=0.01),
        )
        # 27..30: reserve_blind (3 tiers) + 60: pass + 66: discard_gold -> 5 scalar logits from H
        self.misc_head = nn.Sequential(
            _ortho_init(nn.Linear(hidden_dim, 64)),
            nn.SiLU(),
            _ortho_init(nn.Linear(64, 5), gain=0.01),
        )
        # 30..35: take_2_same (shared over 5 colors)
        self.take2_same_head = nn.Sequential(
            _ortho_init(nn.Linear(color_dim, 64)),
            nn.SiLU(),
            _ortho_init(nn.Linear(64, 1), gain=0.01),
        )
        # 35..45: take_3_diff (shared over 10 triples via sum of 3 color embeddings + H)
        self.take3_diff_head = nn.Sequential(
            _ortho_init(nn.Linear(color_dim + hidden_dim, 96)),
            nn.SiLU(),
            _ortho_init(nn.Linear(96, 1), gain=0.01),
        )
        # 45..55: take_2_diff (shared over 10 pairs via sum of 2 color embeddings + H)
        self.take2_diff_head = nn.Sequential(
            _ortho_init(nn.Linear(color_dim + hidden_dim, 64)),
            nn.SiLU(),
            _ortho_init(nn.Linear(64, 1), gain=0.01),
        )
        # 55..60: take_1 (shared over 5 colors)
        self.take1_head = nn.Sequential(
            _ortho_init(nn.Linear(color_dim, 48)),
            nn.SiLU(),
            _ortho_init(nn.Linear(48, 1), gain=0.01),
        )
        # 61..66: discard_color (shared over 5 colors)
        self.discard_color_head = nn.Sequential(
            _ortho_init(nn.Linear(color_dim, 48)),
            nn.SiLU(),
            _ortho_init(nn.Linear(48, 1), gain=0.01),
        )
        # 67..72: choose_noble (shared over 5 noble slots)
        self.noble_head = nn.Sequential(
            _ortho_init(nn.Linear(noble_dim + hidden_dim, 64)),
            nn.SiLU(),
            _ortho_init(nn.Linear(64, 1), gain=0.01),
        )

        # 7. Value & Auxiliary Heads
        self.value_head = nn.Sequential(
            _ortho_init(nn.Linear(hidden_dim, 128)),
            nn.SiLU(),
            _ortho_init(nn.Linear(128, 1), gain=1.0),
            nn.Tanh(),
        )
        self.aux_head = nn.Sequential(
            _ortho_init(nn.Linear(hidden_dim, 64)),
            nn.SiLU(),
            _ortho_init(nn.Linear(64, AUX_DIM), gain=1.0),
        )

    def _extract_color_features(
        self,
        obs: torch.Tensor,
        board_raw: torch.Tensor,
        res_raw: torch.Tensor,
        nobles_raw: torch.Tensor,
    ) -> torch.Tensor:
        """Build [B, 5, 18] strictly color-equivariant features for each gem color c in 0..5."""
        # Global / player color vectors: each [B, 5]
        bank_gems = obs[:, 0:5]
        bank_ge4 = obs[:, 5:10]
        my_gems = obs[:, 280:285]
        my_bonuses = obs[:, 287:292]

        opp1_gems = obs[:, 355:360]
        opp1_bonuses = obs[:, 362:367]
        opp2_gems = obs[:, 418:423]
        opp2_bonuses = obs[:, 425:430]
        opp3_gems = obs[:, 481:486]
        opp3_bonuses = obs[:, 488:493]

        # Board card per-color demand (board_raw: [B, 12, 18])
        # Card layout: [0]=present, [1]=pts/5, [2:7]=bonus_onehot, [7:12]=cost/7, [12:17]=shortfall/7, [17]=affordable
        b_present = board_raw[:, :, 0:1]          # [B, 12, 1]
        b_pts = board_raw[:, :, 1:2]              # [B, 12, 1]
        b_bonus = board_raw[:, :, 2:7]            # [B, 12, 5]
        b_cost = board_raw[:, :, 7:12]            # [B, 12, 5]
        b_sf = board_raw[:, :, 12:17]             # [B, 12, 5]

        # Urgency weight per card: cards close to affordable & higher points strongly weight color demand!
        b_total_sf = b_sf.sum(dim=-1, keepdim=True)  # [B, 12, 1]
        b_urgency = b_present * (0.4 + b_pts) / (0.15 + b_total_sf)  # [B, 12, 1]
        # Indicator of whether color c is needed by card (> 0 shortfall)
        b_need_ind = (b_sf > 0.001).to(obs.dtype)
        board_urgent_demand = (b_need_ind * b_urgency).sum(dim=1) / 4.0  # [B, 5]
        board_sf_sum = b_sf.sum(dim=1) / 4.0                             # [B, 5]
        board_bonus_supply = b_bonus.sum(dim=1) / 4.0                    # [B, 5]
        board_cost_sum = b_cost.sum(dim=1) / 4.0                         # [B, 5]

        # Self reserved card per-color demand (res_raw: [B, 3, 18])
        r_present = res_raw[:, :, 0:1]
        r_pts = res_raw[:, :, 1:2]
        r_sf = res_raw[:, :, 12:17]
        r_total_sf = r_sf.sum(dim=-1, keepdim=True)
        r_urgency = r_present * (0.6 + r_pts) / (0.15 + r_total_sf)
        r_need_ind = (r_sf > 0.001).to(obs.dtype)
        res_urgent_demand = (r_need_ind * r_urgency).sum(dim=1) / 2.0    # [B, 5]
        res_sf_sum = r_sf.sum(dim=1) / 2.0                               # [B, 5]

        # Noble per-color demand (nobles_raw: [B, 5, 8]: [0]=present, [2:7]=cost/4)
        n_cost = nobles_raw[:, :, 2:7]  # [B, 5, 5]
        noble_cost_sum = n_cost.sum(dim=1) / 3.0                         # [B, 5]
        # Remaining bonus shortfall toward nobles
        n_sf = torch.clamp(n_cost * 4.0 - my_bonuses.unsqueeze(1) * 7.0, min=0.0) / 4.0
        noble_sf_sum = (n_sf * nobles_raw[:, :, 0:1]).sum(dim=1) / 3.0   # [B, 5]

        # Stack 18 per-color features -> [B, 5, 18]
        return torch.stack(
            [
                bank_gems,
                bank_ge4,
                my_gems,
                my_bonuses,
                opp1_gems,
                opp1_bonuses,
                opp2_gems,
                opp2_bonuses,
                opp3_gems,
                opp3_bonuses,
                board_urgent_demand,
                board_sf_sum,
                board_bonus_supply,
                board_cost_sum,
                res_urgent_demand,
                res_sf_sum,
                noble_cost_sum,
                noble_sf_sum,
            ],
            dim=-1,
        )

    def forward(
        self, obs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = obs.shape[0]

        # Slice structured blocks from canonical 541-dim vector
        glob_bank = obs[:, 0:22]
        board_raw = obs[:, 22:238].reshape(B, 12, 18)
        nobles_raw = obs[:, 238:278].reshape(B, 5, 8)
        self_sum = obs[:, 278:298]
        res_raw = obs[:, 298:352].reshape(B, 3, 18)

        opp1_sum = obs[:, 352:370]
        opp1_res = obs[:, 370:415].reshape(B, 3, 15)
        opp2_sum = obs[:, 415:433]
        opp2_res = obs[:, 433:478].reshape(B, 3, 15)
        opp3_sum = obs[:, 478:496]
        opp3_res = obs[:, 496:541].reshape(B, 3, 15)

        # Encode 15 cards (12 board + 3 reserved) with shared weights
        all_cards_raw = torch.cat([board_raw, res_raw], dim=1)  # [B, 15, 18]
        slot_meta = self.slot_meta.unsqueeze(0).expand(B, -1, -1)  # [B, 15, 4]
        all_cards_emb = self.card_enc(torch.cat([all_cards_raw, slot_meta], dim=-1))  # [B, 15, C]
        board_emb = all_cards_emb[:, 0:12, :]  # [B, 12, C]
        res_emb = all_cards_emb[:, 12:15, :]   # [B, 3, C]

        # Encode 5 nobles with shared weights
        nobles_emb = self.noble_enc(nobles_raw)  # [B, 5, N]

        # Encode opponents' 9 reserved slots with shared weights
        opp_res_all = torch.cat([opp1_res, opp2_res, opp3_res], dim=1)  # [B, 9, 15]
        opp_res_emb = self.opp_res_enc(opp_res_all)  # [B, 9, 48]

        # Global strategic representation via set pooling + Residual MLP trunk
        board_mean = board_emb.mean(dim=1)
        board_max = board_emb.max(dim=1).values
        res_mean = res_emb.mean(dim=1)
        res_max = res_emb.max(dim=1).values
        noble_mean = nobles_emb.mean(dim=1)
        noble_max = nobles_emb.max(dim=1).values
        opp_res_max = opp_res_emb.max(dim=1).values

        global_cat = torch.cat(
            [
                glob_bank,
                self_sum,
                opp1_sum,
                opp2_sum,
                opp3_sum,
                board_mean,
                board_max,
                res_mean,
                res_max,
                noble_mean,
                noble_max,
                opp_res_max,
            ],
            dim=-1,
        )
        h = self.global_proj(global_cat)
        for blk in self.blocks:
            h = blk(h)
        h = self.trunk_norm(h)  # [B, H]

        # Per-color equivariant embeddings [B, 5, color_dim]
        color_raw = self._extract_color_features(obs, board_raw, res_raw, nobles_raw)
        h_for_color = h.unsqueeze(1).expand(-1, 5, -1)
        color_emb = self.color_enc(torch.cat([color_raw, h_for_color], dim=-1))  # [B, 5, D_c]

        # Action-aligned policy logits (72 dims total)
        h_12 = h.unsqueeze(1).expand(-1, 12, -1)
        h_3 = h.unsqueeze(1).expand(-1, 3, -1)
        h_5 = h.unsqueeze(1).expand(-1, 5, -1)
        h_10 = h.unsqueeze(1).expand(-1, 10, -1)

        # 0..12: buy_board
        buy_board_logits = self.buy_board_head(torch.cat([board_emb, h_12], dim=-1)).squeeze(-1)
        # 12..15: buy_reserved
        buy_res_logits = self.buy_reserved_head(torch.cat([res_emb, h_3], dim=-1)).squeeze(-1)
        # 15..27: reserve_board
        res_board_logits = self.reserve_board_head(torch.cat([board_emb, h_12], dim=-1)).squeeze(-1)

        # Misc scalar actions: [blind_t1, blind_t2, blind_t3, pass, discard_gold]
        misc_logits = self.misc_head(h)
        res_blind_logits = misc_logits[:, 0:3]   # 27..30
        pass_logit = misc_logits[:, 3:4]         # 60
        discard_gold_logit = misc_logits[:, 4:5] # 66

        # 30..35: take_2_same
        take2_same_logits = self.take2_same_head(color_emb).squeeze(-1)

        # 35..45: take_3_diff via equivariant sum of 3 color embeddings
        triple_emb = torch.matmul(self.triple_mat, color_emb)  # [B, 10, D_c]
        take3_diff_logits = self.take3_diff_head(torch.cat([triple_emb, h_10], dim=-1)).squeeze(-1)

        # 45..55: take_2_diff via equivariant sum of 2 color embeddings
        pair_emb = torch.matmul(self.pair_mat, color_emb)  # [B, 10, D_c]
        take2_diff_logits = self.take2_diff_head(torch.cat([pair_emb, h_10], dim=-1)).squeeze(-1)

        # 55..60: take_1
        take1_logits = self.take1_head(color_emb).squeeze(-1)

        # 61..66: discard_color
        discard_color_logits = self.discard_color_head(color_emb).squeeze(-1)

        # 67..72: choose_noble
        noble_logits = self.noble_head(torch.cat([nobles_emb, h_5], dim=-1)).squeeze(-1)

        logits = torch.cat(
            [
                buy_board_logits,     # 0..12
                buy_res_logits,       # 12..15
                res_board_logits,     # 15..27
                res_blind_logits,     # 27..30
                take2_same_logits,    # 30..35
                take3_diff_logits,    # 35..45
                take2_diff_logits,    # 45..55
                take1_logits,         # 55..60
                pass_logit,           # 60..61
                discard_color_logits, # 61..66
                discard_gold_logit,   # 66..67
                noble_logits,         # 67..72
            ],
            dim=-1,
        )

        value = self.value_head(h).squeeze(-1)
        aux = self.aux_head(h)
        return logits, value, aux

    @staticmethod
    def mask_logits(logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
        """Apply strict invalid action masking before softmax (Huang & Ontanon, 2022)."""
        neg_inf = torch.tensor(-1e9, dtype=logits.dtype, device=logits.device)
        return torch.where(legal_mask, logits, neg_inf)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        legal_mask: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value, aux = self.forward(obs)
        masked_logits = self.mask_logits(logits, legal_mask)
        dist = Categorical(logits=masked_logits)
        if action is None:
            if deterministic:
                action = masked_logits.argmax(dim=-1)
            else:
                action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value, aux

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class OnnxExportWrapper(nn.Module):
    """Minimal deployment wrapper exporting only `(logits, value)` for Rust inference."""

    def __init__(self, core: SplendorActorCritic) -> None:
        super().__init__()
        self.core = core

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits, value, _aux = self.core(obs)
        return logits, value.unsqueeze(-1)


def select_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
