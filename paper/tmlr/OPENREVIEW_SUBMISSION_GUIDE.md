# TMLR OpenReview Submission Checklist & Copy-Paste Fields

## 1. Files to Upload on OpenReview (`https://openreview.net/group?id=TMLR`)
- **Main Manuscript PDF (Double-Blind Anonymous):** `paper/tmlr/cytocortex_tmlr_submission.pdf`
  - Uses official `\usepackage{tmlr}` (`Under review as submission to TMLR`, `Anonymous authors / Paper under double-blind review`).
  - Zero author-identifying strings, ORCID, GitHub URLs, or Hugging Face links in body text; prior public preprints cited neutrally in third person per TMLR double-blind policy.
- **Supplementary Material ZIP (Anonymized Code + Lean 4 + Rust + Audited JSONs + Standalone LaTeX):** `paper/CytoCortex_TMLR_OpenReview_Submission.zip`

## 2. OpenReview Form Fields (Copy-Paste Ready)

- **Title:**
  `CytoCortex: Polyneuronal Cortical Microcircuits with Formally Verified Memory Protection, Causal Metabolic Skipping, and Zero-Backprop Continual Learning`

- **TL;DR (≤ 250 chars):**
  `We replace homogeneous point-neuron layers with a 6-cell parallel cortical microcircuit + causal metabolic Shunt-FFN skipping, verified with 71 Lean 4 theorems, 5-seed stress walls, 50M–1.3B FineWeb-Edu scaling, and a 32K FlashAttention-2 crossover.`

- **Keywords:**
  `polyneuronal microcircuits; linear attention; Gated DeltaNet; conditional computation; shunting inhibition; continual learning; formal verification; Lean 4; Triton kernels; epistemic uncertainty`

- **Abstract:**
  Copy verbatim from `paper/tmlr/cytocortex_tmlr_body.tex` (`\begin{abstract}...\end{abstract}`).

- **Broader Impact & Reproducibility:**
  Both dedicated sections are included directly in Section 8 of the manuscript (`\S 8`).

## 3. Zenodo `v2.0.0` Archival Release (New Version under Concept DOI `10.5281/zenodo.25764813`)
- **Archive Bundle:** `paper/CytoCortex_v2.0.0_Zenodo.zip`
- **Standalone PDFs to attach alongside ZIP:**
  - `paper/tmlr/cytocortex_tmlr_preprint.pdf` (Official TMLR Preprint, English)
  - `paper/cytocortex_paper_en.pdf` (Full Monograph, English)
  - `paper/cytocortex_paper_es.pdf` (Full Monograph, Spanish)
- **Metadata:** Copy from `paper/ZENODO_METADATA.json` (`version: 2.0.0`).
