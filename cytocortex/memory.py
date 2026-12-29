"""
Persistent Per-Query EpisodicDomainBank (0-BP Continual Consolidation) for CytoCortex v1.1.

Fixes batch-averaged slot routing and resolves overlapping-key contradictory domains:
  - Every query is routed INDEPENDENTLY in mixed batches (zero cross-query leakage!).
  - Base readout weights `W_base` remain 100% immutable (strictly 0-BP local normalized delta).
  - Routes each query using three purely causal, zero-task-ID signals:
      1. Query hidden representation prototype similarity (`means`)
      2. Glial Episodic Context prototype similarity (`ep_means`, e.g. causal EMA over surrounding
         document/filler tokens -> cleanly disambiguates contradictory rules sharing identical keys!)
      3. Optional categorical key/context log-likelihood (`ctx_logp`, backwards-compatible with P6 S5)
  - Supports clean persistence via PyTorch `state_dict()` and reversible enable/disable toggle.
"""
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cells import TripartiteAstrocyte


class EpisodicDomainBank(nn.Module):
    """Per-query 0-BP Astrocyte slot bank with episodic glial context disambiguation."""

    def __init__(
        self,
        base_weight: torch.Tensor,
        context_dim: int = 0,
        episode_dim: int = 0,
        alpha: float = 0.25,
        episode_weight: float = 2.0,
        context_weight: float = 1.0,
    ):
        super().__init__()
        if context_dim < 0 or episode_dim < 0 or alpha <= 0:
            raise ValueError("Invalid EpisodicDomainBank configuration")
        self.context_dim = context_dim
        self.episode_dim = episode_dim
        self.alpha = alpha
        self.episode_weight = episode_weight
        self.context_weight = context_weight
        self.enabled = True

        n_classes, d_hidden = base_weight.shape
        self.n_classes = n_classes
        self.d_hidden = d_hidden
        self.d_feat = d_hidden + context_dim

        # Strictly frozen base readout padded with zeros for optional context dims
        self.register_buffer("base_w", F.pad(base_weight.detach().float().clone(), (0, context_dim)))
        self.register_buffer("means", base_weight.new_empty((0, d_hidden), dtype=torch.float32))
        self.register_buffer("ep_means", base_weight.new_empty((0, episode_dim), dtype=torch.float32))
        self.register_buffer("ctx_logp", base_weight.new_empty((0, context_dim), dtype=torch.float32))
        self.register_buffer("updates", base_weight.new_empty((0, n_classes, self.d_feat), dtype=torch.float32))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        for name in ("means", "ep_means", "ctx_logp", "updates"):
            src = state_dict.get(prefix + name)
            if src is not None and src.shape[1:] == getattr(self, name).shape[1:]:
                setattr(self, name, getattr(self, name).new_empty(src.shape))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _build_features(self, h: torch.Tensor, context: Optional[torch.Tensor]) -> torch.Tensor:
        hf = h.float()
        if self.context_dim == 0:
            return hf
        if context is None or context.shape != (hf.shape[0], self.context_dim):
            raise ValueError(f"Expected context of shape ({hf.shape[0]}, {self.context_dim})")
        return torch.cat([hf, context.float()], dim=-1)

    @torch.no_grad()
    def learn_domain_0bp(
        self,
        h_supp: torch.Tensor,
        y_supp: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        episode: Optional[torch.Tensor] = None,
        n_passes: int = 8,
        eta: float = 0.85,
        ridge: float = 0.10,
        target_scale: float = 4.0,
    ) -> int:
        """
        Consolidate a novel domain into a new frozen slot using strictly 0-BP local normalized delta.
        Leaves `self.base_w` and all previously consolidated slots bit-for-bit untouched!
        """
        if h_supp.shape[0] == 0:
            raise ValueError("Support set cannot be empty")
        feat = self._build_features(h_supp, context)
        targets = F.one_hot(y_supp.long(), num_classes=self.n_classes).float() * target_scale

        # Purely local biological 1-example-at-a-time normalized delta update (0 backprop!)
        dw = TripartiteAstrocyte.adapt_fast_weights_0bp(
            self, feat, targets, self.base_w, ridge=ridge, n_passes=n_passes, eta=eta
        )
        if not torch.isfinite(dw).all():
            raise FloatingPointError("Non-finite 0-BP Astrocyte delta weights")

        self.updates = torch.cat([self.updates, dw.unsqueeze(0)], dim=0)
        h_proto = F.normalize(h_supp.float().mean(dim=0, keepdim=True), dim=-1, eps=1e-6)
        self.means = torch.cat([self.means, h_proto], dim=0)

        if self.episode_dim > 0:
            if episode is None or episode.shape != (h_supp.shape[0], self.episode_dim):
                raise ValueError(f"Expected episode trace of shape ({h_supp.shape[0]}, {self.episode_dim})")
            ep_proto = F.normalize(episode.float().mean(dim=0, keepdim=True), dim=-1, eps=1e-6)
            self.ep_means = torch.cat([self.ep_means, ep_proto], dim=0)
        else:
            self.ep_means = torch.cat([self.ep_means, h_supp.new_empty((1, 0), dtype=torch.float32)], dim=0)

        if self.context_dim > 0:
            counts = context.float().clamp(min=0.0).sum(dim=0, keepdim=True) + self.alpha
            logp = (counts / counts.sum()).log()
            self.ctx_logp = torch.cat([self.ctx_logp, logp], dim=0)
        else:
            self.ctx_logp = torch.cat([self.ctx_logp, h_supp.new_empty((1, 0), dtype=torch.float32)], dim=0)

        return int(self.updates.shape[0] - 1)

    @torch.no_grad()
    def route_per_query(
        self,
        h: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        episode: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (chosen_slot_idx (B,), best_scores (B,)) strictly per query with 0 cross-row mixing."""
        n_slots = self.updates.shape[0]
        if n_slots == 0:
            neg = torch.full((h.shape[0],), -1, device=h.device, dtype=torch.long)
            return neg, torch.zeros(h.shape[0], device=h.device, dtype=torch.float32)

        scores = F.normalize(h.float(), dim=-1, eps=1e-6) @ self.means.T  # (B, n_slots)
        if self.episode_dim > 0 and episode is not None:
            ep_sim = F.normalize(episode.float(), dim=-1, eps=1e-6) @ self.ep_means.T
            scores = scores + self.episode_weight * ep_sim
        if self.context_dim > 0 and context is not None:
            scores = scores + self.context_weight * (context.float() @ self.ctx_logp.T)
        best_scores, chosen = scores.max(dim=-1)
        return chosen, best_scores

    def forward(
        self,
        h: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        episode: Optional[torch.Tensor] = None,
        slot: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate base + routed 0-BP slot delta independently for every query in `h`.
        Setting `self.enabled = False` restores exact base logits bit-for-bit!
        """
        feat = self._build_features(h, context)
        base_logits = feat @ self.base_w.T
        if (not self.enabled) or self.updates.shape[0] == 0:
            return base_logits, torch.full((h.shape[0],), -1, device=h.device, dtype=torch.long)

        if slot is not None:
            if not (0 <= slot < self.updates.shape[0]):
                raise IndexError(f"Slot index {slot} out of bounds")
            chosen = torch.full((h.shape[0],), slot, device=h.device, dtype=torch.long)
            active = torch.ones(h.shape[0], device=h.device, dtype=torch.bool)
        else:
            chosen, best_scores = self.route_per_query(h, context=context, episode=episode)
            active = torch.ones_like(chosen, dtype=torch.bool) if min_score is None else (best_scores >= min_score)

        dw_sel = self.updates[chosen]  # (B, C, D_feat)
        delta_logits = torch.einsum("bcd,bd->bc", dw_sel, feat)
        out = torch.where(active.unsqueeze(-1), base_logits + delta_logits, base_logits)
        chosen_out = torch.where(active, chosen, torch.full_like(chosen, -1))
        return out, chosen_out
