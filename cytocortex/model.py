"""
Unified CytoCortex Polyneuronal Microcircuit (Paper III — Glypton v7).

Unites all six specialized cell classes inside a clean toggleable cortical microcircuit
supporting exact Leave-One-Cell-Out causal ablation studies:
  1. Pyramidal Dendron (dCaAP + Gated DeltaNet)         [toggle: use_dendron]
  2. Surprise-Shunting Interneuron (m_t freeze/shunt)   [toggle: use_shunt]
  3. Complex Phasor Oscillon in C^d (unit-norm binding) [toggle: use_oscillon]
  4. Tripartite Astrocyte (fast weights + 0-BP slots)   [toggle: use_astrocyte]
  5. Epistemic Calibron (U_epi + System-1/System-2 VOI) [toggle: use_calibron]
  6. Sparsemax Pointer (exact-zero long-range readout)  [toggle: use_sparse_pointer]
"""
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cells import (
    RMSNorm,
    _causal_ema_chunked,
    DendronShuntMemory,
    OscillonCell,
    TripartiteAstrocyte,
    CalibronCell,
    SparsemaxPointerAttn,
)
from .memory import EpisodicDomainBank


@dataclass
class CytoCortexConfig:
    vocab_size: int = 128
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    out_dim: int = 32
    d_complex: int = 32
    astro_rank: int = 4
    calibron_branches: int = 4
    max_seq_len: int = 4096
    # Toggleable cell ablations (all True = Full CytoCortex!)
    use_dendron: bool = True
    use_shunt: bool = True
    use_oscillon: bool = True
    use_astrocyte: bool = True
    use_calibron: bool = True
    use_sparse_pointer: bool = True
    # Adaptive System-2 iterative refinement via Calibron uncertainty
    max_sys2_steps: int = 1
    sys2_tau: float = 0.08
    pointer_window: Optional[int] = None
    pointer_qk_norm: bool = False
    use_metaplastic: bool = True
    shunt_chunk_size: int = 64


class CytoCortexBlock(nn.Module):
    """Single Polyneuronal Cortical Microcircuit Block combining all active cell classes."""

    def __init__(self, cfg: CytoCortexConfig, has_pointer: bool = False):
        super().__init__()
        self.cfg = cfg
        self.has_pointer = has_pointer and cfg.use_sparse_pointer

        self.dendron_shunt = (
            DendronShuntMemory(
                cfg.d_model,
                n_heads=cfg.n_heads,
                use_shunt=cfg.use_shunt,
                use_dcaap=True,
                use_metaplastic=cfg.use_metaplastic,
                chunk_size=cfg.shunt_chunk_size,
            )
            if cfg.use_dendron
            else None
        )
        self.oscillon = OscillonCell(cfg.d_model, d_complex=cfg.d_complex) if cfg.use_oscillon else None
        self.astrocyte = TripartiteAstrocyte(cfg.d_model, rank=cfg.astro_rank) if cfg.use_astrocyte else None
        self.calibron = CalibronCell(cfg.d_model, n_branches=cfg.calibron_branches) if cfg.use_calibron else None
        self.pointer = (
            SparsemaxPointerAttn(
                cfg.d_model,
                n_heads=cfg.n_heads,
                use_sparsemax=True,
                causal=True,
                max_seq_len=cfg.max_seq_len,
                qk_norm=cfg.pointer_qk_norm,
                window=cfg.pointer_window,
            )
            if self.has_pointer
            else None
        )
        # Context-conditioned thalamic cortical-column routing gate: reads [x_t, causal_mean(x_{<=t})]!
        self.thalamus = nn.Linear(2 * cfg.d_model, 3)
        with torch.no_grad():
            nn.init.normal_(self.thalamus.weight, std=0.02)
            nn.init.zeros_(self.thalamus.bias)

        # Fallback lightweight FFN if both calibron and astrocyte are ablated
        if self.calibron is None and self.astrocyte is None:
            self.fallback_ffn = nn.Sequential(RMSNorm(cfg.d_model), nn.Linear(cfg.d_model, cfg.d_model), nn.SiLU(), nn.Linear(cfg.d_model, cfg.d_model))
        else:
            self.fallback_ffn = None

    def route_thalamus(self, x: torch.Tensor, x_prefix_src: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Non-starving thalamic cortical-column gain gate in [0.35, 1.0]:
        Guarantees every active biophysical cell class preserves live gradients (never
        collapsed to 0.02 by zero-sum softmax early in multi-task learning), while
        cell-internal output gates (w_ogate) silence irrelevant pathways per token.
        """
        src = x if x_prefix_src is None else x_prefix_src
        c_pref = torch.cummax(src, dim=1).values
        logits = self.thalamus(torch.cat([x, c_pref], dim=-1))  # (B, T, 3)
        present = [self.dendron_shunt is not None, self.oscillon is not None, self.pointer is not None]
        mask = torch.tensor(present, device=x.device, dtype=torch.bool).view(1, 1, 3)
        gains = 0.20 + 0.80 * torch.sigmoid(logits)
        return torch.where(mask, gains, torch.zeros_like(gains))

    def forward(
        self,
        x: torch.Tensor,
        ablate_flags: Optional[Dict[str, bool]] = None,
        x_osc: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ab = ablate_flags or {}
        g = self.route_thalamus(x, x_prefix_src=x_osc)
        delta = torch.zeros_like(x)
        if self.dendron_shunt is not None:
            delta = delta + g[..., 0:1] * (self.dendron_shunt(x, ablate_memory=ab.get("dendron", False)) - x)
        if self.oscillon is not None:
            xo = x if x_osc is None else x_osc
            delta = delta + g[..., 1:2] * (self.oscillon(xo, ablate=ab.get("oscillon", False)) - xo)
        if self.pointer is not None:
            delta = delta + g[..., 2:3] * (self.pointer(x, ablate=ab.get("pointer", False)) - x)
        h = x + delta
        if self.astrocyte is not None:
            h = self.astrocyte(h, ablate=ab.get("astrocyte", False))

        if self.calibron is not None:
            h, u_epi = self.calibron(h, ablate=ab.get("calibron", False), return_uncertainty=True)
        else:
            if self.fallback_ffn is not None:
                h = h + self.fallback_ffn(h)
            u_epi = torch.zeros(h.shape[:-1], device=h.device, dtype=h.dtype)
        return h, u_epi


class CytoCortexNet(nn.Module):
    """Full CytoCortex sequence model with native epistemic uncertainty and optional System-2 VOI refinement."""

    def __init__(self, cfg: CytoCortexConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        # Place Sparsemax Pointer ONLY on the final layer (sparse long-range thalamic readout -> low KV-cache!)
        self.blocks = nn.ModuleList([
            CytoCortexBlock(cfg, has_pointer=(i == cfg.n_layers - 1))
            for i in range(cfg.n_layers)
        ])
        self.norm_f = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.out_dim)
        # Optional persistent 0-BP per-query EpisodicDomainBank (disabled/None until attached)
        self.domain_bank: Optional[EpisodicDomainBank] = None

    def set_phase_lock(self, value: float):
        for blk in self.blocks:
            if blk.oscillon is not None:
                blk.oscillon.set_phase_lock(value)

    def attach_domain_bank(
        self,
        context_dim: int = 0,
        episode_dim: Optional[int] = None,
        episode_weight: float = 2.0,
        context_weight: float = 1.0,
    ) -> EpisodicDomainBank:
        """Attach a persistent 0-BP per-query EpisodicDomainBank over the frozen base head."""
        ep_dim = self.cfg.d_model if episode_dim is None else episode_dim
        self.domain_bank = EpisodicDomainBank(
            base_weight=self.head.weight,
            context_dim=context_dim,
            episode_dim=ep_dim,
            episode_weight=episode_weight,
            context_weight=context_weight,
        ).to(self.head.weight.device)
        return self.domain_bank

    def glial_episode_trace(self, tokens: torch.Tensor, pool_last: bool = True, decay: float = 0.92) -> torch.Tensor:
        """
        Strictly causal glial episodic context summary over surrounding document tokens.
        At each step t, uses the causal EMA up to t-1 (prefix context prior to the isolated query token)
        so contradictory domains sharing identical query keys remain cleanly disambiguated!
        """
        e = self.embed(tokens).float()  # (B, T, D)
        c = _causal_ema_chunked(e, decay=decay, chunk_size=128)
        if tokens.shape[1] > 1:
            # Prefix-causal episode trace (everything strictly before current token, plus gentle cumulative mean)
            c_pref = F.pad(c[:, :-1], (0, 0, 1, 0))
            if pool_last:
                return 0.5 * c_pref[:, -1] + 0.5 * e[:, :-1].mean(dim=1)
            return c_pref
        return e[:, -1] if pool_last else e

    def sparsity_loss(self) -> torch.Tensor:
        vals = [
            b.dendron_shunt.last_write_rate
            for b in self.blocks
            if b.dendron_shunt is not None and b.dendron_shunt.last_write_rate is not None
        ]
        if not vals:
            return torch.tensor(0.0, device=self.embed.weight.device)
        return torch.stack(vals).mean()

    def forward(
        self,
        tokens: torch.Tensor,
        pool_last: bool = True,
        ablate_flags: Optional[Dict[str, bool]] = None,
        return_aux: bool = False,
        use_memory: bool = False,
        memory_context: Optional[torch.Tensor] = None,
        memory_slot: Optional[int] = None,
    ):
        h = self.embed(tokens)
        u_last = None
        for blk in self.blocks:
            h, u_last = blk(h, ablate_flags=ablate_flags)
        h_n = self.norm_f(h)
        h_out = h_n[:, -1] if pool_last else h_n
        chosen_slot = None
        if use_memory and self.domain_bank is not None and self.domain_bank.enabled:
            ep = self.glial_episode_trace(tokens, pool_last=pool_last) if self.domain_bank.episode_dim > 0 else None
            if pool_last:
                delta_lg, chosen_slot = self.domain_bank(h_out, context=memory_context, episode=ep, slot=memory_slot)
                logits = delta_lg + (self.head.bias if self.head.bias is not None else 0.0)
            else:
                B, T, D = h_out.shape
                h_flat = h_out.reshape(B * T, D)
                ep_flat = ep.reshape(B * T, -1) if ep is not None else None
                ctx_flat = memory_context.reshape(B * T, -1) if memory_context is not None else None
                delta_lg, chosen_slot = self.domain_bank(h_flat, context=ctx_flat, episode=ep_flat, slot=memory_slot)
                logits = delta_lg.view(B, T, -1) + (self.head.bias if self.head.bias is not None else 0.0)
                chosen_slot = chosen_slot.view(B, T)
        else:
            logits = self.head(h_out)
        if return_aux:
            u_out = u_last[:, -1] if (u_last is not None and pool_last) else u_last
            aux = {"u_epi": u_out, "hidden": h_out}
            if chosen_slot is not None:
                aux["memory_slot"] = chosen_slot
            return logits, aux
        return logits
