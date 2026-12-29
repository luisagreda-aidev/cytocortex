"""
Fair parameter-matched homogeneous baselines for CytoCortex benchmarks:
  1. StandardTransformer (RoPE + Softmax + SwiGLU)
  2. HomogeneousDeltaNet (Unshunted DendronM2 / Gated DeltaNet)
  3. ResNetMLP (Standard point-neuron residual MLP)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .cells import RMSNorm, SparsemaxPointerAttn, DendronShuntMemory


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, mult: float = 2.5):
        super().__init__()
        hid = max(32, int((d_model * mult + 15) // 16 * 16))
        self.norm = RMSNorm(d_model)
        self.w_g = nn.Linear(d_model, hid, bias=False)
        self.w_u = nn.Linear(d_model, hid, bias=False)
        self.w_d = nn.Linear(hid, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.norm(x)
        return x + self.w_d(F.silu(self.w_g(xn)) * self.w_u(xn))


class StandardTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4, causal: bool = True, max_seq_len: int = 4096):
        super().__init__()
        self.attn = SparsemaxPointerAttn(d_model, n_heads=n_heads, use_sparsemax=False, causal=causal, max_seq_len=max_seq_len)
        self.ffn = SwiGLUFFN(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ffn(self.attn(x))


class StandardTransformer(nn.Module):
    """Parameter-matched modern RoPE + Softmax + SwiGLU Transformer baseline."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        out_dim: int = 16,
        causal: bool = True,
        max_seq_len: int = 4096,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([StandardTransformerBlock(d_model, n_heads, causal, max_seq_len) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, out_dim)

    def forward(self, tokens: torch.Tensor, pool_last: bool = True):
        h = self.embed(tokens)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm_f(h)
        return self.head(h[:, -1]) if pool_last else self.head(h)


class HomogeneousDeltaNet(nn.Module):
    """Parameter-matched unshunted Gated DeltaNet / DendronM2 baseline (use_shunt=False)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        out_dim: int = 16,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                DendronShuntMemory(d_model, n_heads=n_heads, use_shunt=False, use_dcaap=True),
                SwiGLUFFN(d_model, mult=2.0),
            )
            for _ in range(n_layers)
        ])
        self.norm_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, out_dim)

    def forward(self, tokens: torch.Tensor, pool_last: bool = True):
        h = self.embed(tokens)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm_f(h)
        return self.head(h[:, -1]) if pool_last else self.head(h)


class ResNetMLP(nn.Module):
    """Standard point-neuron Residual MLP baseline for continuous / tabular / arithmetic tasks."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 64, depth: int = 3):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.layers = nn.ModuleList([
            nn.Sequential(RMSNorm(hidden), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
            for _ in range(depth)
        ])
        self.norm_f = RMSNorm(hidden)
        self.out = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.inp(x))
        for lay in self.layers:
            h = h + lay(h)
        return self.out(self.norm_f(h))
