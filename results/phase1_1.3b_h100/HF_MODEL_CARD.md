---
license: mit
language:
- en
tags:
- cytocortex
- polyneuronal
- billion-scale
- proof-of-concept
- fineweb-edu
- continual-learning
- zero-backprop
- triton
- h100
datasets:
- HuggingFaceFW/fineweb-edu
---

# CytoCortex-1.3B v1.2 — Billion-Scale Proof-of-Trainability Sample (`FineWeb-Edu`)

> **IMPORTANT RESEARCH & FUNDRAISING NOTICE / AVISO IMPORTANTE DE INVESTIGACIÓN Y LEVANTAMIENTO DE CAPITAL**
>
> **EN:** This `1.30B`-parameter checkpoint is published strictly as an **open-source Proof-of-Trainability & Engineering Sample** trained for only **32.24M tokens** (`123` steps, `75` minutes on a single `NVIDIA H100 NVL 94 GB`, **~0.12% of a Chinchilla-optimal budget**). Its purpose is to demonstrate that **CytoCortex** — a 6-cell polyneuronal cortical microcircuit architecture (`Pyramidal Dendron + Metaplastic Shunt-Gate + Complex Phasor Oscillon + Tripartite Astrocyte + Sparse QK-SDPA Pointers + Epistemic Calibron + 0-BP LoRAEpisodicBank`) — trains cleanly, stably, and end-to-end above **1 billion parameters** with zero NaNs, **6.0× smaller KV-cache**, zero-shot 4× length extrapolation (`8192` tokens), **0.00%-forgetting 0-BP continual learning**, and single-pass epistemic OOD detection.
>
> **We are actively raising research capital and compute partnerships** to pre-train **CytoCortex-1.3B+** across **multi-billion and trillion-token corpora** (e.g., 26B–1T+ tokens) to unlock frontier-level language modeling and reasoning performance.
>
> **ES:** Este checkpoint de **`1.30B` parámetros** se publica estrictamente como una **muestra abierta de prueba de entrenabilidad (Proof-of-Concept)** entrenada durante solo **32.24M tokens** (`123` pasos, `75` minutos en una sola `NVIDIA H100 NVL 94 GB`, **~0.12% del presupuesto óptimo de Chinchilla**). Su objetivo es demostrar con total reproducibilidad que **CytoCortex** entrena de forma estable de extremo a extremo por encima de **1,000 millones de parámetros** sin NaNs, con **6.0× menos KV-cache**, extrapolación intacta a `8K`, aprendizaje continuo **0-BP con 0.00% de olvido** y calibración epistémica en una sola pasada.
>
> **Actualmente estamos levantando capital de investigación y alianzas de cómputo (GPU/TPU)** para entrenar modelos `CytoCortex` a gran escala con **decenas de miles de millones / trillones de tokens** y así alcanzar rendimiento competitivo de frontera.
>
> - **Researcher / Contacto:** Luis Eduardo Agreda Gonzalez — `luisagreda.ai@gmail.com` · ORCID: [`0009-0005-0761-9337`](https://orcid.org/0009-0005-0761-9337)
> - **GitHub Code & Verification Suite:** https://github.com/luisagreda-aidev/cytocortex
> - **Paper III (Zenodo DOI):** https://doi.org/10.5281/zenodo.25764814
> - **50M Iso-Parameter 3-Way Race (`CytoCortex` vs `Transformer` vs `DeltaNet`, 250M tok):** https://huggingface.co/luisagreda-aidev/cytocortex-v12-50m-fineweb

---

## 1. Architecture & Scale Specification (`CytoCortex-1.3B v1.2`)

| Property | Value |
|---|---|
| **Total Parameters** | **`1,299,429,544` (`1.299B`)** |
| **Geometry** | `d_model = 2048`, `n_layers = 24`, `n_heads = 16` (`d_head = 128`), `d_complex = 128`, `ffn_hidden = 3840`, `vocab = 50,304` (GPT-2 BPE) |
| **Layer Topology** | `20` Fused Cortical Recurrent columns (`Flash-Metaplastic-DeltaNet` Triton BF16 + `Shunt-Gate` + `Oscillon` + `Astrocyte SwiGLU`) + `4` Sparse Global `QK-Norm Flash-SDPA` Pointers (`L5, L11, L17, L23`) |
| **KV-Cache Footprint** | **`32,768 B/tok`** vs. `196,608 B/tok` for a 24-layer Transformer (**`6.0×` smaller KV-cache**) |
| **Hardware & Precision** | `1× NVIDIA H100 NVL (94 GB HBM3)`, `BF16` Tensor Cores + FP32 Master Weights + `DecoupledMuonAdamW` (`lr = 3.5e-4`, `grad_ckpt = True`, `52.5 GB` peak VRAM) |
| **Training Sample Budget** | **`32,243,712` tokens** (`123` steps × `262,144` tok/step, `ctx = 2048`, `75 min`, `7,298 tok/s`, **~0.12% of Chinchilla**, total GPU cost ~\$4.40 USD) |

---

## 2. Audited Proof-of-Trainability Metrics (`1.30B` Parameters)

### A. Clean Billion-Scale Convergence (`0 NaN`, `0 OOM`, `0 Spikes`)
- `step 1` (`0.26M` tok): `train_ce = 11.2320` · `grad_norm = 25.22`
- `step 30` (`7.86M` tok): `val_ce = 8.5301`
- `step 60` (`15.73M` tok): `val_ce = 7.5057` · `grad_norm = 8.45`
- `step 90` (`23.59M` tok): `val_ce = 7.0590` · `grad_norm = 3.02`
- `step 120` (`31.46M` tok): **`val_ce = 6.5719`** · **`grad_norm = 1.74`** (`−4.66 nats` in 31.5M tokens, still descending steeply!)

### B. Zero-Shot 4× Length Extrapolation (`ctx = 2048 → 4096 → 8192`)
Evaluated on held-out `FineWeb-Edu` (`val_0000.bin`) directly at `2×` and `4×` the training context length with **zero degradation**:

| Context Length | Held-Out `val_ce` ↓ | Perplexity ↓ | Delta vs. `2K` |
|---|---:|---:|---:|
| **`2048` (1× ID)** | `6.50162` | `666.22` | baseline |
| **`4096` (2× OOD)** | `6.50214` | `666.56` | `+0.00052 nats` |
| **`8192` (4× OOD)** | **`6.50242`** | **`666.75`** | **`+0.00080 nats` (flat!)** |

### C. Zero-Forgetting Phase-2 `0-BP` Continual Learning at `1.3B` Scale (`LoRAEpisodicBank`, rank=32)
Three unseen real English technical domains consolidated sequentially with **zero gradient steps (`0-BP`)**:
- **`W_base` SHA-256 immutability:** **`True`** across all 3 domains
- **Held-out `FineWeb-Edu` forgetting:** `6.74068 → 6.74068` (**`Δ = 0.00000` — exact `0.00%` catastrophic forgetting**)
- **Reversible disable delta:** **`0.000000`**
- **Instant `0-BP` domain acquisition:**
  - `D1_aerospace`: `9.1729 → 7.0918` (**`−2.0811` nats / `−87.5%` PPL**)
  - `D2_clinical`: `8.9281 → 6.6167` (**`−2.3114` nats / `−90.1%` PPL**)
  - `D3_corporate`: `9.6720 → 7.4701` (**`−2.2019` nats / `−88.9%` PPL**)

### D. Single-Pass Detached Epistemic Calibration (`FinalEpistemicCalibronHead`)
- **Degenerate rare-token repetition loop OOD AUROC:** **`1.0000`**
- **Uniform random-token OOD AUROC:** **`0.9670`**

---

## 3. Repository Contents

- `cytocortex_1.3b_ctx2048/model_bf16.pt` (~2.6 GB): Compact BF16 weights + config for inspection, evaluation, and transfer
- `cytocortex_1.3b_ctx2048/metrics.jsonl`: Complete step-by-step training & validation telemetry (`steps 1..123`)
- `cytocortex_1.3b_ctx2048/run_summary.json`: Hardware, hyperparameters, throughput, and parameter audit
- `cytocortex_1.3b_ctx2048/deep_eval_1.3b.json`: Full 4-axis evaluation JSON (extrapolation, needle, 0-BP continual learning, Calibron OOD, and early raw text samples)

*Disclaimer: Because this POC sample only observed `32.24M` tokens (~0.12% of Chinchilla for a 1.3B model), raw free-form text generation is still early-stage. Full multi-billion/trillion-token pre-training is the direct goal of our current compute fundraising effort.*
