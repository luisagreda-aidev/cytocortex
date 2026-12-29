"""
Decoupled Per-Cell-Class Optimizer (`DecoupledAdam`) for CytoCortex v1.1.

Solves multi-task gradient competition across heterogeneous biophysical cell classes
WITHOUT duplicating token embeddings: each cell family maintains independent AdamW
moments, learning-rate multipliers, cosine schedules, and local gradient clip norms.
"""
import math
from typing import Dict, Iterable, List, Optional, Tuple
import torch
import torch.nn as nn


DEFAULT_CELL_LR_MULT: Dict[str, float] = {
    "embed": 1.00,
    "thalamus": 0.90,  # Smooth non-jittery thalamic modulation
    "dendron": 1.15,   # Crisp metaplastic associative recall
    "oscillon": 1.25,  # Fast escape to exact group harmonics before late rational-phase lock
    "pointer": 1.20,   # Fast Sparsemax copy convergence alongside recurrent cells
    "astrocyte": 0.85,
    "calibron": 0.90,
    "head": 1.10,
    "other": 1.00,
}


def classify_param_cell(param_name: str) -> str:
    n = param_name.lower()
    if "thalamus" in n or "router" in n:
        return "thalamus"
    if "oscillon" in n or ".osc." in n:
        return "oscillon"
    if "dendron" in n or "shunt" in n or ".mixer." in n:
        return "dendron"
    if "pointer" in n or "sparsemax" in n:
        return "pointer"
    if "astro" in n:
        return "astrocyte"
    if "calibron" in n or "cal_branch" in n or ".ffn." in n:
        return "calibron"
    if "embed" in n or "pair_conv" in n:
        return "embed"
    if "head" in n or "lm_head" in n or "norm_f" in n:
        return "head"
    return "other"


class DecoupledAdam:
    """
    Per-cell-class AdamW with independent moments, learning rates, local gradient clipping,
    and cosine annealing schedules. Setting `decoupled=False` recovers a single joint AdamW
    control for clean paired ablations.
    """

    def __init__(
        self,
        model: nn.Module,
        base_lr: float = 3.5e-3,
        total_steps: int = 1200,
        weight_decay: float = 1e-4,
        max_grad_norm: float = 1.0,
        min_lr_ratio: float = 0.04,
        decoupled: bool = True,
        lr_multipliers: Optional[Dict[str, float]] = None,
    ):
        self.base_lr = base_lr
        self.total_steps = max(1, total_steps)
        self.max_grad_norm = max_grad_norm
        self.min_lr_ratio = min_lr_ratio
        self.decoupled = decoupled
        mults = dict(DEFAULT_CELL_LR_MULT)
        if lr_multipliers:
            mults.update(lr_multipliers)

        buckets: Dict[str, List[nn.Parameter]] = {}
        seen_ids = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen_ids:
                continue
            seen_ids.add(id(p))
            key = classify_param_cell(name) if decoupled else "joint"
            buckets.setdefault(key, []).append(p)

        self.optimizers: Dict[str, torch.optim.AdamW] = {}
        self.base_lrs: Dict[str, float] = {}
        self.step_counts: Dict[str, int] = {}
        for key, params in buckets.items():
            lr = base_lr * (mults.get(key, 1.0) if decoupled else 1.0)
            self.optimizers[key] = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
            self.base_lrs[key] = lr
            self.step_counts[key] = 0

    def zero_grad(self, set_to_none: bool = True):
        for opt in self.optimizers.values():
            opt.zero_grad(set_to_none=set_to_none)

    def step(self):
        for key, opt in self.optimizers.items():
            params = [p for p in opt.param_groups[0]["params"] if p.grad is not None]
            if not params:
                continue
            torch.nn.utils.clip_grad_norm_(params, self.max_grad_norm)
            prog = min(1.0, self.step_counts[key] / float(self.total_steps))
            cos_mult = self.min_lr_ratio + (1.0 - self.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt.param_groups[0]["lr"] = self.base_lrs[key] * cos_mult
            opt.step()
            self.step_counts[key] += 1

    @property
    def groups(self) -> List[str]:
        return sorted(self.optimizers.keys())
