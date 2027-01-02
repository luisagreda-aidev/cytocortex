# CytoCortex v2.0: Polyneuronal Cortical Microcircuits, Causal Metabolic Shunt-FFN Skipping & 71 Lean 4 Proofs

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25764813.svg)](https://doi.org/10.5281/zenodo.25764813)
[![Lean 4.36.0 Verified](https://img.shields.io/badge/Lean%204.36.0-71%20Theorems%20%7C%207%2F7%20NegControls-brightgreen)](lean/CytoCortex.lean)
[![Pure Rust Crate](https://img.shields.io/badge/Rust-cytocortex__rs%20(8%2F8%20tests%2C%200%20deps)-orange)](crates/cytocortex_rs/src/lib.rs)
[![Rust-PyTorch Parity](https://img.shields.io/badge/Parity-Max%20Err%20%3C%206.1e--8-blue)](scripts/verify_parity.py)
[![Triton v2 Crossover](https://img.shields.io/badge/RTX%204090%2032K-73.0k%20tok%2Fs%20(1.05x%20FlashAttn2)-purple)](gpu/exp_p13_v2_metabolic.py)
[![HF Collection](https://img.shields.io/badge/HuggingFace-50M%20Race%20%26%201.3B%20POC-yellow)](https://huggingface.co/collections/luisagreda-aidev/cytocortex-and-glypton-cortical-model-family-6b36b1dfb7650decf6caf836)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Glypton Research Program — Paper III (`v2.0.0` / TMLR Journal Edition)**
> **Author:** Luis Eduardo Agreda Gonzalez (Independent Researcher, Caracas, Venezuela · [ORCID: 0009-0005-0761-9337](https://orcid.org/0009-0005-0761-9337))
> **Companion Monographs:** [Paper I: Glypton-Dendron (`doi:10.5281/zenodo.25709170`)](https://doi.org/10.5281/zenodo.25709170) · [Paper II: Glypton-Dendron-H2 (`doi:10.5281/zenodo.25738856`)](https://doi.org/10.5281/zenodo.25738856) · [PWTP (`doi:10.5281/zenodo.25706322`)](https://doi.org/10.5281/zenodo.25706322)
> **Zenodo Concept DOI (Always Latest):** [`doi:10.5281/zenodo.25764813`](https://doi.org/10.5281/zenodo.25764813) *(v1.2.0 archival DOI: [`10.5281/zenodo.25889127`](https://doi.org/10.5281/zenodo.25889127))*
> **Hugging Face Open Checkpoints:** [CytoCortex & Glypton Cortical Model Family Collection](https://huggingface.co/collections/luisagreda-aidev/cytocortex-and-glypton-cortical-model-family-6b36b1dfb7650decf6caf836) · [50M `FineWeb-Edu` 3-Way Race](https://huggingface.co/luisagreda-aidev/cytocortex-v12-50m-fineweb) · [1.3B H100 Proof-of-Trainability POC](https://huggingface.co/luisagreda-aidev/cytocortex-v12-1.3b-fineweb-poc)
> **Manuscripts:** [TMLR Journal Preprint (`paper/tmlr/cytocortex_tmlr_preprint.pdf`)](paper/tmlr/cytocortex_tmlr_preprint.pdf) · [English Monograph (`paper/cytocortex_paper_en.pdf`)](paper/cytocortex_paper_en.pdf) · [Spanish Monograph (`paper/cytocortex_paper_es.pdf`)](paper/cytocortex_paper_es.pdf)

---

## Visual Overview: Why CytoCortex Differs from a Transformer

![CytoCortex v1.1 vs. Homogeneous Transformer — Hand-Drawn Architectural & Scaling Sketch](assets/cytocortex_vs_transformer_sketch_en.jpg)

![Six Biophysical Cell Classes of the CytoCortex v1.1 Cortical Microcircuit — Hand-Drawn Field Guide](assets/cytocortex_six_neurons_sketch_en.jpg)

---

## Core Architectural Breakthrough (v1.1)

Modern neural networks force a single homogeneous point neuron ($y = \sigma(w^\top x + b)$) to satisfy mutually antagonistic objectives. **CytoCortex v1.1** replaces homogeneous layers with a **parallel cortical column** over **one shared token embedding** uniting six specialized biophysical cell classes:

| Cell Class | Mathematical Operator (v1.1) | Structural Wall Dismantled | Lean 4 Verification |
|---|---|---|---|
| **1. Pyramidal Dendron** | $\mathrm{dCaAP}(z) = \tanh(z) + 0.25\, z\, e^{-z^2/2}$ + exact chunked triangular-solve $O(1)$ Gated DeltaNet | Single-compartment XOR & $O(1)$ streaming equivalence (`< 2e-5`) | `dendron_solves_xor_single_unit`, `delta_triangular_two_step_equiv` |
| **2. Metaplastic Shunt-Gate Interneuron** | Fast causal EMA surprise + exact $O(1)$ key occupancy $K_{\mathrm{occ}} = \sum_{j<t} m_j^{\mathrm{pre}} k_j k_j^\top$; $m_t=0 \Rightarrow S_t=S_{t-1}$ | Both disjoint **and same-vocabulary** adversarial distractors (`100.0%` @ `L=512`) | `shunt_multi_step_filler_invariance`, `metaplastic_occupied_key_exact_veto` |
| **3. Non-Commutative Phasor Oscillon ($\mathbb{C}^d$)** | Exact unit rotation $u_t = e^{i\omega_t}$, entorhinal multi-scale init, late narrow rational lock, $R(\pi)^2 = I$ | Infinite-horizon modular tracking ($\mathbb{Z}_5$) & multi-hop negation | `oscillon_unit_isometry`, `pi_negation_involution`, `oscillon_exact_bind_unbind` |
| **4. Tripartite Astrocyte & `EpisodicDomainBank`** | Causal glial EMA fast weights + persistent **per-query 0-BP** slots routed via glial episode trace | Orthogonal ICL & **overlapping-key contradictory domains** (`93.6%`, `0.00 pp` BWT) | `astrocyte_zero_forgetting`, `episodic_bank_disabled_restores_base` |
| **5. Prior-Anchored Epistemic Calibron** | $M=4$ randomized-prior basal branches $\Rightarrow$ single-pass $U_{\mathrm{epi}} \ge 0$ & active-subset VOI halting | Far-OOD overconfidence & real **`1.60x` CPU wall-clock speedup** | `calibron_uncertainty_nonneg_4`, `system1_easy_halts_in_one`, `system2_hard_bounded` |
| **6. QK-Norm Sparsemax Pointer & Neural ALU** | Exact Euclidean simplex projection ($p_{\mathrm{dist}} = 0.0$) + multilinear NAU+NMU | $64\times$ OOD Softmax dilution & $100\times$ OOD arithmetic collapse | `sparsemax_exact_zero_distractor`, `nmu_exact_mul_two` |

---

## Audited 5-Seed Empirical Summary (`results/*.json`)

All experiments run across 5 fixed seeds (`101, 202, 303, 404, 505`) with paired bootstrap 95% confidence intervals ($\mathrm{CI}_{95}$, $\mathrm{LCB}_{95}$) and zero test/OOD training leakage:

| Benchmark | Target Wall | CytoCortex v1.1 Result | Strongest Baseline | Paired $\Delta$ ($\mathrm{LCB}_{95}$, Wins) |
|---|---|---|---|---|
| **EXP-P1** (`ShuntGate`) | $32\times$ OOD dense filler ($L=1024$) | **62.50%** ($O(1)$, `91.6%` exact veto, `30.6k`) | Unshunted DeltaNet `11.09%` / Window Trf `5.63%` | **+51.41 pp** (`+34.53`, 5/5) |
| **EXP-P2a** (`Oscillon`) | $16\times$ OOD cyclic $\mathbb{Z}_5$ ($T=512$) | **84.45%** (`4/5` seeds `100.0%`, `35.7k`) | Transformer `19.06%` / DeltaNet `20.86%` | **+65.39 pp** (`+34.85`, 5/5) |
| **EXP-P2b** (`Oscillon`) | $10.7\times$ OOD $\pi$-negation ($H=64$) | **80.16%** (`4/5` seeds `100.0%`, `36.1k`) | Transformer `43.75%` / DeltaNet `50.86%` | **+36.41 pp** (`+9.61`, 4/5) |
| **EXP-P3** (`Astrocyte`) | 8 orthogonal unseen rules (0-BP) | **52.77%** (**`0.00 pp` BWT**, `W_base` immutable) | BP-FT `29.78%` (`-26.3 pp` BWT) / ICL-Trf `24.11%` | **+22.98 pp** (`+21.74`, 5/5) |
| **EXP-P4a** (`Calibron`) | Single-pass Far-OOD detection | **1.0000 AUROC** (`0.9225` combined, `1x` pass) | MLP `0.3476` (`97.1%` conf) / 4x MC-Drop `0.4321` | **+0.6523** (`+0.6447`, 5/5) |
| **EXP-P4b** (`Calibron-VOI`) | Mixed 1-hop / 5-hop active early exit | **100.0%** @ **3.02 steps** (**`1.60x` wall-clock**, `1.99x` steps) | Uniform 1-step `66.83%` / Uniform 6-step `100.0%` | **+33.17 pp** (`+31.07`, 5/5) |
| **EXP-P5a** (`Sparsemax`) | $64\times$ OOD QK-Norm dilution ($T=2048$) | **0.9854 cos** (**`99.86%` exact zeros**) | Softmax `0.0304 cos` (`0.0%` zeros) | **+0.9550** (`+0.9531`, 5/5) |
| **EXP-P5b** (`Neural ALU`) | $100\times$ OOD signed `a*b` & `(a+b)*c` | **`R^2 = 1.0000` / `0.9982`** (`8–20` params) | ResNet-MLP `R^2 ~ 0.00` (`9,841` params) | **`492x–1,230x` smaller** (5/5) |
| **EXP-P6 v1.1** (Unified 6-Cell) | 5-skill macro + `DecoupledAdam` + 6 ablations | **90.57% Macro** (`0.00 pp` BWT, `117.4k`, beats all 6 ablations!) | Transformer `46.53%` / DeltaNet `51.88%` / Joint AdamW `82.42%` | **+44.04 pp** vs Trf (`5/5`); **+38.69 pp** vs DeltaNet (`5/5`); **+8.15 pp** vs Joint |
| **EXP-P7a** (Wall 1 Stress) | $11.6\times$ OOD **same-vocab** distractors (`L=512`) | **100.00%** (**5/5 seeds `100%`**, `98.23%` exact veto) | Static Shunt v1.0 `37.13%` / DeltaNet `21.00%` / Trf `5.87%` | **+62.87 pp** vs Static (`+50.50`, 5/5) |
| **EXP-P7b** (Wall 2 Stress) | 4 contradictory rules on **identical keys** `K0..K3` | **93.59%** (`100%` per-query route, `0.00 pp` BWT) | Key-Only Bank `25.62%` / BP-FT `24.53%` (`-90.4 pp` BWT) / Sanity `25.63%` | **+67.97 pp** vs Key-Only (`5/5`) |
| **EXP-P8a** (23M Real LM) | 50M Spanish tokens (`2x T4`, Triton 3.6.0 + WY) | **1.9237 bpb** tech exp. (`1.501` wiki, `1.811` narr., **`4.0x` less KV**, `22.5k` tok/s) | Transformer-25M `2.0630` (`448 MB` KV) / DeltaNet-25M `2.0837` | **-0.139 bpb** vs Trf (`-0.160` vs DeltaNet); **`3.96x`** Triton speedup |
| **EXP-P8b** (23M Continual) | 4 unseen Spanish technical domains (`D1..D4`, 0-BP) | **0.7811 bpb** (`100%` auto-route, **`0.000` earlier forget**, `+0.004` Wiki drift) | Transformer BP-FT `1.3638` (**`+1.980` Wiki**, `+0.906` earlier) / DeltaNet `1.7115` (**`+2.297` Wiki**) | **`483x` less Wiki drift**; **-0.583 bpb** better on new domains (`W_base` immutable) |
| **EXP-P10** (50M `FineWeb-Edu`) | 250.1M English tok (`RTX 4090`, 3-way race) + 4× extrap. | **89.27 → 89.28 PPL** (`2K→8K`, **`4×` less KV**, **`0.00000`** 0-BP forgetting, `1.000` OOD) | Transformer-50M `110.40 → 124.43 PPL` / DeltaNet-50M `83.17 → 82.59` (no 0-BP/OOD) | **-28.2% PPL vs Trf @ 8K**; **-2.02 to -2.11 nats** 0-BP on 3 domains |
| **EXP-P11** (1.30B H100 POC) | Billion-scale end-to-end trainability (`1× H100 NVL`) | **`1,299.4M` params**, **`6×` less KV**, `0 NaN/OOM`, `11.23 → 6.57`, flat `8K` (`Δ=+0.0008`) | First billion-scale 6-cell cortical POC (`32.2M` tok ≈ `0.12%` Chinchilla) | **`0.00%`** 0-BP forgetting (`-2.08..-2.31` nats, `6.7 MB/slot`); **`1.000` loop OOD** |
| **EXP-P12** (Triton v1.3 Turbo) | Exact fused GPU kernels (`RTX 4090`, `2K → 32K`, `6/6` gates) | **`101,874 tok/s`** (`50M@2K`, **`+44.4%`**, `-3.58 GB`); **`61,544`** (`8K`, **`+57.3%`**); **`64,347`** (`32K`) | FlashAttention-2 Trf `152.8k` (`2K`) → **`67.6k` (`32K`)**; DeltaNet v1.3 **`98.95k` (`1.46×` Trf @ 32K)** | **`0.06 ms`** Schur-inv64 (**`11×`** vs cuSOLVER); **`0.952×` Trf @ 32K** |
| **EXP-P13a** (v2 32K Crossover) | Strictly causal Shunt-FFN compaction (`RTX 4090`, `2K → 32K`) | **`72,977 tok/s` @ `32K`** (**`1.050×` FlashAttn-2**, **`4.24×` fewer FFN FLOPs**); `106.4k` @ `2K` (`< v1.3` VRAM) | Transformer Flash-SDPA `69,528 tok/s` @ `32K` (`40.89 MF/tok`) | **Beats FlashAttention-2 @ 32K** + exact `0.000000` causality (`NegControl #7`) |
| **EXP-P13b** (v2 4-Way `FineWeb-Edu`) | Controlled `54.6M` 4-way race (`100M` tok, `2K→8K`) + token audit | **v1.3 Dense `139.7 PPL` (`8K: 134.9`)** · **v2 Shunt `151.0 PPL` (`8K: 145.7`, `56.7%` FFN OFF!)** | v2 Random-Skip `159.5 PPL` (`8K: 154.0`) · Transformer `183.5 PPL` (`8K: 199.6`) | **v2 beats Trf `-32.5 / -53.9 PPL`** & **beats Random `-8.5 PPL`** (`r_cur=-0.304` vs `r_next=+0.057`) |

![EXP-P13 CytoCortex v2 Strictly Causal Metabolic Shunt-FFN Compaction](paper/figs/fig10_v2_metabolic_shunt.png)

---

## Repository Structure

```text
cytocortex/
├── assets/                      # Visual architecture comparison & six-neuron field-guide infographics
├── cytocortex/                  # Core PyTorch library (cells, model, DecoupledAdam, EpisodicDomainBank, baselines, stats)
├── tests/                       # test_cytocortex_v11.py (triangular==streaming <2e-5, 0.0 causality, per-query bank)
├── crates/cytocortex_rs/        # Zero-dependency pure-Rust reference crate (8/8 tests) + parity_cli binary
├── lean/                        # Bare Lean 4.36.0 proofs (71 theorems + 7 falsified negative controls incl. MoD #7)
├── benchmarks/                  # Reproducible 5-seed scripts EXP-P1 .. EXP-P7
├── gpu/                         # Triton v1.3/v2 kernels, Flash-Metaplastic-DeltaNet, 50M-1.3B scaling & exp_p13_v2_metabolic.py
├── paper/                       # Official TMLR manuscript (paper/tmlr/), bilingual EN/ES monographs, 10 vector PDF/PNG figs
├── results/                     # Audited JSON experimental evidence (EXP-P1..P13) & parity/preflight reports
└── scripts/                     # verify_lean.py, verify_parity.py, verify_all.py
```

---

## Single-Command End-to-End Verification

```bash
python scripts/verify_all.py
```

Verifies: (1) Lean 4.36.0 compilation of all **71 theorems** + 7/7 rejected negative controls, (2) `cargo test --release` on `cytocortex_rs` (**8/8 tests**), (3) Rust $\leftrightarrow$ PyTorch numerical parity (`< 6.1e-8`), (4) `tests/test_cytocortex_v11.py` (triangular == streaming equivalence, strict causality, non-commutative Oscillon, per-query `EpisodicDomainBank`), (5) `CytoCortex-25M v1.1` DDP pre-flight audit (`0` unused params, `1.43e-6` streaming parity, live `PersistentPhase2Bank`), (6) all audited benchmark JSONs (`EXP-P1..P13`), and (7) all 10 figures & compiled PDFs (TMLR + bilingual EN/ES).

---

## Citation

See [CITATION.cff](CITATION.cff) or cite:

```bibtex
@misc{agreda2027cytocortex,
  author       = {Agreda Gonzalez, Luis Eduardo},
  title        = {CytoCortex: Polyneuronal Cortical Microcircuits with Formally Verified Memory Protection, Causal Metabolic Skipping, and Zero-Backprop Continual Learning},
  howpublished = {Zenodo (v2.0.0 / TMLR Edition), doi:10.5281/zenodo.25764813},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25764813},
  year         = {2027},
  version      = {2.0.0},
  license      = {MIT},
  url          = {https://github.com/luisagreda-aidev/cytocortex}
}
```
