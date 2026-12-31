---
license: mit
language:
- en
tags:
- cytocortex
- deltanet
- transformer
- fineweb-edu
- continual-learning
- zero-backprop
- scaling-laws
- triton
datasets:
- HuggingFaceFW/fineweb-edu
---

# CytoCortex v1.2 — 50M Iso-Parameter 3-Way FineWeb-Edu Scaling Suite

Open-source, parameter-matched (`<= 0.30%` diff) comparison of **CytoCortex v1.2** (6-cell polyneuronal cortical microcircuit with `Flash-Metaplastic-DeltaNet` Triton BF16 kernels, `QK-Norm Flash-SDPA` sparse pointers, `Astrocyte SwiGLU`, detached `Epistemic Calibron`, and low-rank 0-BP `LoRAEpisodicBank`) against **Transformer (Flash-SDPA)** and **DeltaNet (Triton WY)** trained on identical **250.1M tokens** of `HuggingFaceFW/fineweb-edu` (`sample-10BT`, `ctx=2048`, `global_batch=262,144`, `DecoupledMuonAdamW`, `lr=6e-4`, RTX 4090).

- **GitHub Repository:** https://github.com/luisagreda-aidev/cytocortex
- **Paper III (Zenodo DOI):** https://doi.org/10.5281/zenodo.25764814
- **Author:** Luis Eduardo Agreda Gonzalez (ORCID: `0009-0005-0761-9337`)

## 1. Audited Results (250.1M FineWeb-Edu Tokens, `ctx=2048` + 4× Zero-Shot Length Extrapolation)

| Architecture | Params | KV-Cache | `val_ce @ 2K` ↓ | `PPL @ 2K` ↓ | `PPL @ 4K` (2× OOD) ↓ | `PPL @ 8K` (4× OOD) ↓ | Train Speed (`RTX 4090`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`CytoCortex v1.2`** | 54.61M | **4,096 B/tok (4× smaller)** | **4.5246** *(4.4916)* | **89.27** | **89.15** | **89.28** (`Δ=+0.01`!) | 70,554 tok/s |
| **`DeltaNet (Triton WY)`** | 54.45M | **0 B/tok** | **4.4538** *(4.4208)* | **83.17** | **82.84** | **82.59** | 89,739 tok/s |
| **`Transformer (Flash-SDPA)`** | 54.60M | 16,384 B/tok | 4.7313 *(4.7041)* | 110.40 | 113.55 | 124.43 (`+14.0` PPL!) | 146,667 tok/s |

*(Training-loop `best_val_ce` on 8 val batches vs. deterministic 16-sequence held-out eval in parentheses; full raw JSON in `phase1_50m_deep_eval.json`.)*

## 2. Unique Cortical Capabilities of Trained `CytoCortex-50M` (Unavailable in Vanilla Transformer / DeltaNet)

- **Zero-Forgetting Phase-2 0-BP Continual Learning (`LoRAEpisodicBank`, rank=24, zero gradient steps):**
  - `W_base` SHA-256 immutability: **`True`** across 3 sequential unseen domains (`D1_aerospace`, `D2_clinical`, `D3_corporate`)
  - Held-out `FineWeb-Edu` forgetting: `4.60158 -> 4.60158` (**`Δ = 0.00000` — exact 0.00% catastrophic forgetting**)
  - Reversible disable delta: **`0.000000`**
  - Instant 0-BP acquisition drop: `D1_aerospace` `7.22 -> 5.19` (`-2.02` nats), `D2_clinical` `6.21 -> 4.19` (`-2.02` nats), `D3_corporate` `7.93 -> 5.82` (`-2.11` nats)
- **Single-Pass Epistemic Far-OOD Calibration (`FinalEpistemicCalibronHead`):**
  - Random-token OOD AUROC: **`1.0000`**
  - Degenerate rare-token repetition loop OOD AUROC: **`0.9549`**

## 3. Repository Contents

- `cytocortex_50m_ctx2048/`: `model_bf16.pt` (163 MB), resumable `ckpt_best.pt` (658 MB), `metrics.jsonl`, `run_summary.json`
- `deltanet_50m_ctx2048/`: `model_bf16.pt` (160 MB), resumable `ckpt_best.pt` (642 MB), `metrics.jsonl`, `run_summary.json`
- `transformer_50m_ctx2048/`: `model_bf16.pt` (161 MB), resumable `ckpt_best.pt` (643 MB), `metrics.jsonl`, `run_summary.json`
- `phase0/`: RTX 4090 Gate-1 speed & Triton parity benchmarks (`50M @ 2K`, `150M @ 2K`, `50M @ 8K`)
- `phase1_50m_deep_eval.json`: Full 4-axis evaluation report across all 3 checkpoints
