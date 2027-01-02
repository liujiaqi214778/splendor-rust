"""Game-agnostic neural network building blocks shared across board game RL pipelines.

All modules here export cleanly using standard ONNX opset-17 primitives for pure-Rust
`tract-onnx` serving while accelerating PyTorch GPU training/inference via fused SDPA.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class TransformerPreset:
    d_model: int
    num_layers: int
    num_heads: int
    ffn_dim: int


def init_linear(layer: nn.Linear, std: float = 0.02) -> nn.Linear:
    """Initialize linear layer weights from N(0, std^2) and zero bias."""
    nn.init.normal_(layer.weight, mean=0.0, std=std)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


def mlp_head(in_dim: int, hid: int, out_dim: int = 1, tanh: bool = False) -> nn.Sequential:
    """Standard 2-layer SiLU MLP readout head with small output initialization."""
    mods: list[nn.Module] = [
        init_linear(nn.Linear(in_dim, hid)),
        nn.SiLU(),
        init_linear(nn.Linear(hid, out_dim), std=0.01),
    ]
    if tanh:
        mods.append(nn.Tanh())
    return nn.Sequential(*mods)


def mask_logits(logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    """Mask illegal action logits with a dtype-safe finite floor prior to softmax/log_softmax."""
    neg_val = -1e9 if logits.dtype == torch.float32 else -1e4
    return logits.masked_fill(~legal_mask, neg_val)


class MultiHeadSelfAttention(nn.Module):
    """Multi-Head Self-Attention using PyTorch fused SDPA (Flash/cuDNN/MemEfficient) during
    training & GPU inference, automatically falling back to explicit MatMul+Softmax during
    ONNX export for clean opset-17 / pure-Rust `tract-onnx` compatibility."""

    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.qkv = init_linear(nn.Linear(d_model, 3 * d_model, bias=False))
        self.proj = init_linear(nn.Linear(d_model, d_model, bias=False))
        self.use_sdpa: bool = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        if self.use_sdpa and not torch.onnx.is_in_onnx_export():
            out = F.scaled_dot_product_attention(q, k, v)
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            attn = F.softmax(scores, dim=-1)
            out = torch.matmul(attn, v)

        out = out.transpose(1, 2).reshape(bsz, seq_len, d_model)
        return self.proj(out)


class SwiGLU(nn.Module):
    """SwiGLU gated feed-forward block (`down(silu(gate) * up)`)."""

    def __init__(self, d_model: int, ffn_dim: int) -> None:
        super().__init__()
        self.gate_up = init_linear(nn.Linear(d_model, 2 * ffn_dim, bias=False))
        self.down = init_linear(nn.Linear(ffn_dim, d_model, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class TransformerBlock(nn.Module):
    """Pre-Norm Transformer block: LayerNorm -> Multi-Head Self-Attention -> LayerNorm -> SwiGLU."""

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


class ResSwiGLUBlock(nn.Module):
    """Pre-Norm residual SwiGLU MLP block (`x + down(silu(gate) * up)`)."""

    def __init__(self, d_model: int, ffn_dim: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.gate_up = init_linear(nn.Linear(d_model, 2 * ffn_dim, bias=False))
        self.down = init_linear(nn.Linear(ffn_dim, d_model, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln(x)
        gate, up = self.gate_up(h).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)


class BaseGameNet(nn.Module):
    """Common base class for game policy/value networks."""

    @staticmethod
    def mask_logits(logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
        return mask_logits(logits, legal_mask)

    def set_use_sdpa(self, enabled: bool) -> None:
        """Toggle fused SDPA across all attention submodules (disabled for ONNX opset-17 export)."""
        for mod in self.modules():
            if isinstance(mod, MultiHeadSelfAttention):
                mod.use_sdpa = enabled

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
