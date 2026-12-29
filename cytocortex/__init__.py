"""CytoCortex (Paper III — Glypton v7): Polyneuronal Cortical Microcircuits."""
from .cells import (
    dendron_dcaap,
    sparsemax,
    DendronShuntMemory,
    OscillonCell,
    TripartiteAstrocyte,
    CalibronCell,
    SparsemaxPointerAttn,
    NeuralALUCell,
)
from .model import CytoCortexConfig, CytoCortexBlock, CytoCortexNet
from .optim import DecoupledAdam, DEFAULT_CELL_LR_MULT
from .memory import EpisodicDomainBank
from .baselines import StandardTransformer, HomogeneousDeltaNet, ResNetMLP
from .stats import paired_bootstrap_ci, compute_ece, compute_auroc, count_params

__all__ = [
    "dendron_dcaap",
    "sparsemax",
    "DendronShuntMemory",
    "OscillonCell",
    "TripartiteAstrocyte",
    "CalibronCell",
    "SparsemaxPointerAttn",
    "NeuralALUCell",
    "CytoCortexConfig",
    "CytoCortexBlock",
    "CytoCortexNet",
    "DecoupledAdam",
    "DEFAULT_CELL_LR_MULT",
    "EpisodicDomainBank",
    "StandardTransformer",
    "HomogeneousDeltaNet",
    "ResNetMLP",
    "paired_bootstrap_ci",
    "compute_ece",
    "compute_auroc",
    "count_params",
]
