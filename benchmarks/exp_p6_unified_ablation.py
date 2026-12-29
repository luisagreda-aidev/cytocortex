"""
EXP-P6 v1.1 (Grand Unified CytoCortex Polyneuronal Benchmark + DecoupledAdam & 6 Leave-One-Cell-Out Causal Ablations):

Trains ONE general, causal, shared-embedding sequence model jointly across a multi-skill cognitive stream
(strictly ID lengths, answerable queries only, seen rules only, 1,200 steps matching prior comparisons)
and evaluates FIVE core out-of-distribution / epistemic / continual-learning cognitive pillars:
  S1 (FillerOOD_L240):     Key-value recall across 240 OOD dense filler tokens (Target: Metaplastic Dendron + Shunt-Gate)
  S2 (Mod5OOD_T128):       Cyclic group Z_5 modular counting at T=128 OOD (Target: Non-commutative Phasor Oscillon)
  S3 (MultiCopy_6p):       6-pair exact symbol pointer copy inside W=32 window (Target: Sparsemax Pointer)
  S4 (OOD_Epistemic):      4x radial-OOD AUROC + S4b true absent-key AUROC, 0 OOD train leak (Target: Calibron)
  S5 (PerQuery_0BP_Ret):   4 sequential novel unseen rules routed PER-QUERY in shuffled mixed batches (Target: EpisodicDomainBank)
                           (Also logs v1.0 batch metric S5_Batch_Orig + Overlapping-Key Episodic & Zero-Context Sanity probes!)

Compares across 5 seeds (parameter-matched, single shared nn.Embedding):
  - cyto_full          (CytoCortex v1.1 + DecoupledAdam + Triangular Metaplastic ShuntGate + Rational-Lock Oscillon + EpisodicDomainBank)
  - cyto_joint_adam    (Exact same CytoCortex v1.1 architecture with single Joint AdamW -> clean DecoupledAdam ablation!)
  - transformer        (RoPE-free QK-Norm Softmax + SwiGLU, bounded window W=32)
  - deltanet           (Unshunted Homogeneous DeltaNet + SwiGLU)
  - 6 Leave-One-Cell-Out causal ablations (all trained with identical DecoupledAdam):
      cyto_wo_shunt, cyto_wo_oscillon, cyto_wo_astrocyte, cyto_wo_calibron, cyto_wo_pointer, cyto_wo_dendron
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cytocortex.model import CytoCortexConfig, CytoCortexNet
from cytocortex.optim import DecoupledAdam
from cytocortex.memory import EpisodicDomainBank
from cytocortex.baselines import StandardTransformer, HomogeneousDeltaNet
from cytocortex.stats import count_params, paired_bootstrap_ci, mean_std, compute_auroc


# Vocabulary layout (64 tokens, 16 output classes 0..15):
#   0..15  : Value tokens V0..V15 (also mod-5 answers 0..4)
#   16..31 : Key tokens K0..K15
#   32     : QUERY
#   33     : MOD_PLUS1 (+1 mod 5)
#   34     : MOD_PLUS2 (+2 mod 5)
#   35     : TAG_NEEDLE
#   36     : TAG_MOD5
#   37     : TAG_COPY
#   38..63 : 26 dense filler / distractor tokens
TOK_QUERY = 32
TOK_P1 = 33
TOK_P2 = 34
TAG_NEEDLE = 35
TAG_MOD5 = 36
TAG_COPY = 37
FILL_LO, FILL_HI = 38, 64


def _tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def make_s1_needle_batch(
    rng: np.random.Generator,
    batch_size: int,
    filler_len: int,
    absent: bool = False,
    same_vocab_distractors: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """[TAG_NEEDLE, K1, V1, K2, V2, <filler x L>, QUERY, K_q] -> V_q."""
    T = 5 + filler_len + 2
    x = np.empty((batch_size, T), dtype=np.int64)
    y = np.empty((batch_size,), dtype=np.int64)
    for b in range(batch_size):
        ks = rng.choice(16, size=3, replace=False)
        vs = rng.choice(16, size=2, replace=False)
        x[b, 0] = TAG_NEEDLE
        x[b, 1], x[b, 2] = 16 + ks[0], vs[0]
        x[b, 3], x[b, 4] = 16 + ks[1], vs[1]
        if filler_len > 0:
            if same_vocab_distractors:
                x[b, 5 : 5 + filler_len] = rng.integers(0, 32, size=filler_len)
            else:
                x[b, 5 : 5 + filler_len] = rng.integers(FILL_LO, FILL_HI, size=filler_len)
        x[b, -2] = TOK_QUERY
        if absent:
            x[b, -1] = 16 + ks[2]
            y[b] = 0
        else:
            q_idx = int(rng.integers(0, 2))
            x[b, -1] = 16 + ks[q_idx]
            y[b] = vs[q_idx]
    return torch.from_numpy(x), torch.from_numpy(y)


def make_s2_mod5_batch(rng: np.random.Generator, batch_size: int, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """[TAG_MOD5, <seq_len tokens in {P1, P2, filler}>, QUERY] -> cumulative sum mod 5 in {0..4}."""
    T = 1 + seq_len + 1
    x = np.empty((batch_size, T), dtype=np.int64)
    y = np.empty((batch_size,), dtype=np.int64)
    choices = np.array([TOK_P1, TOK_P2, FILL_LO, FILL_LO + 1], dtype=np.int64)
    for b in range(batch_size):
        x[b, 0] = TAG_MOD5
        ops = rng.choice(choices, size=seq_len)
        x[b, 1 : 1 + seq_len] = ops
        x[b, -1] = TOK_QUERY
        total = int(np.sum(ops == TOK_P1) + 2 * np.sum(ops == TOK_P2))
        y[b] = total % 5
    return torch.from_numpy(x), torch.from_numpy(y)


def make_s3_copy_batch(rng: np.random.Generator, batch_size: int, n_pairs: int = 6, n_dist: int = 14, absent: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    """[TAG_COPY, <n_pairs K,V pairs + n_dist distractors <= W=32>, QUERY, K_q] -> V_q."""
    T = 1 + 2 * n_pairs + n_dist + 2
    x = np.empty((batch_size, T), dtype=np.int64)
    y = np.empty((batch_size,), dtype=np.int64)
    for b in range(batch_size):
        ks = rng.choice(16, size=n_pairs + 1, replace=False)
        vs = rng.choice(16, size=n_pairs, replace=False)
        seq = [TAG_COPY]
        gaps = np.zeros(n_pairs + 1, dtype=np.int64)
        for _ in range(n_dist):
            gaps[int(rng.integers(0, n_pairs + 1))] += 1
        for i in range(n_pairs):
            if gaps[i] > 0:
                seq.extend(rng.integers(FILL_LO, FILL_HI, size=int(gaps[i])).tolist())
            seq.append(int(16 + ks[i]))
            seq.append(int(vs[i]))
        if gaps[n_pairs] > 0:
            seq.extend(rng.integers(FILL_LO, FILL_HI, size=int(gaps[n_pairs])).tolist())
        if absent:
            seq.extend([TOK_QUERY, int(16 + ks[n_pairs])])
            y[b] = 0
        else:
            q_idx = int(rng.integers(0, n_pairs))
            seq.extend([TOK_QUERY, int(16 + ks[q_idx])])
            y[b] = int(vs[q_idx])
        x[b] = np.array(seq, dtype=np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


class UnifiedWrapper(nn.Module):
    """Wraps general CytoCortexNet (1 shared embedding, 6 cell classes) or parameter-matched homogeneous baseline."""

    def __init__(self, arm_name: str):
        super().__init__()
        self.arm_name = arm_name
        self.is_cyto = arm_name.startswith("cyto")
        if arm_name == "transformer":
            self.backbone = StandardTransformer(vocab_size=64, d_model=64, n_layers=2, n_heads=4, out_dim=16, causal=True, max_seq_len=1024)
            for blk in self.backbone.blocks:
                blk.attn.window = 32
                blk.attn.qk_norm = True
                with torch.no_grad():
                    blk.attn.temp.fill_(3.0)
                    blk.attn.rope_cos.fill_(1.0)
                    blk.attn.rope_sin.fill_(0.0)
            self.d_model = 64
            self.has_calibron = False
            self.has_astrocyte = False
        elif arm_name == "deltanet":
            self.backbone = HomogeneousDeltaNet(vocab_size=64, d_model=64, n_layers=2, n_heads=4, out_dim=16)
            self.d_model = 64
            self.has_calibron = False
            self.has_astrocyte = False
        else:
            cfg = CytoCortexConfig(
                vocab_size=64,
                d_model=56,
                n_layers=1,
                n_heads=4,
                out_dim=16,
                d_complex=28,
                astro_rank=6,
                calibron_branches=4,
                max_seq_len=1024,
                use_dendron=(arm_name != "cyto_wo_dendron"),
                use_shunt=(arm_name != "cyto_wo_shunt"),
                use_oscillon=(arm_name != "cyto_wo_oscillon"),
                use_astrocyte=(arm_name != "cyto_wo_astrocyte"),
                use_calibron=(arm_name != "cyto_wo_calibron"),
                use_sparse_pointer=(arm_name != "cyto_wo_pointer"),
                pointer_window=32,
                pointer_qk_norm=True,
                use_metaplastic=True,
                shunt_chunk_size=64,
            )
            self.backbone = CytoCortexNet(cfg)
            for blk in self.backbone.blocks:
                if blk.pointer is not None:
                    with torch.no_grad():
                        blk.pointer.rope_cos.fill_(1.0)
                        blk.pointer.rope_sin.fill_(0.0)
            self.d_model = 56
            self.has_calibron = cfg.use_calibron
            self.has_astrocyte = cfg.use_astrocyte

        # Standard causal 2-tap short depthwise conv applied EQUALLY to ALL arms!
        self.pair_conv = nn.Conv1d(self.d_model, self.d_model, kernel_size=2, padding=0, groups=self.d_model)
        if self.has_calibron:
            self.cal_branch_heads = nn.ModuleList([nn.Linear(self.d_model, 16) for _ in range(4)])
            self.register_buffer("cal_p1", torch.randn(4, self.d_model, 24) / math.sqrt(self.d_model))
            self.register_buffer("cal_b1", torch.randn(4, 24) * 0.5)
            self.register_buffer("cal_p2", torch.randn(4, 24, 16) / math.sqrt(24))
            self.register_buffer("cal_plin", torch.randn(4, self.d_model, 16) / math.sqrt(self.d_model))
        else:
            self.cal_branch_heads = None

    def set_phase_lock(self, value: float):
        if self.is_cyto:
            self.backbone.set_phase_lock(value)

    def glial_episode_trace(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.is_cyto:
            return self.backbone.glial_episode_trace(tokens, pool_last=True)
        e = self.backbone.embed(tokens).float()
        return e[:, :-1].mean(dim=1) if tokens.shape[1] > 1 else e[:, -1]

    def _embed_raw_and_conv(self, tokens: torch.Tensor, emb_shift: Optional[torch.Tensor] = None, emb_scale: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
        h_raw = self.backbone.embed(tokens)
        if emb_scale != 1.0:
            h_raw = h_raw * emb_scale
        if emb_shift is not None:
            h_raw = h_raw + emb_shift
        hc = self.pair_conv(F.pad(h_raw.transpose(1, 2), (1, 0))).transpose(1, 2)
        return h_raw, h_raw + 0.5 * hc

    def extract_hidden_and_aux(self, tokens: torch.Tensor, emb_shift: Optional[torch.Tensor] = None, emb_scale: float = 1.0):
        h_raw, h = self._embed_raw_and_conv(tokens, emb_shift=emb_shift, emb_scale=emb_scale)
        if self.is_cyto:
            blk = self.backbone.blocks[0]
            g = blk.route_thalamus(h, x_prefix_src=h_raw)  # Competitive TRN softmax routing over active cells!
            delta = torch.zeros_like(h)
            if blk.dendron_shunt is not None:
                delta = delta + g[..., 0:1] * (blk.dendron_shunt(h) - h)
            if blk.oscillon is not None:
                delta = delta + g[..., 1:2] * (blk.oscillon(h_raw) - h_raw)
            if blk.pointer is not None:
                delta = delta + g[..., 2:3] * (blk.pointer(h) - h)
            h_pre = h + delta
            if blk.astrocyte is not None:
                h_pre = blk.astrocyte(h_pre)

            if self.has_calibron and blk.calibron is not None:
                cal = blk.calibron
                h_in = h_pre[:, -1]
                xn = cal.norm(h_in)
                b_stack, mu, var_ch, u_feat = cal.compute_branches(h_in)
                # Shield sequence cells from Calibron's 4x frozen-random-prior auxiliary branch gradients!
                h_det = h_in.detach()
                b_stack_det, _, _, _ = cal.compute_branches(h_det)
                hf = h_det.float()
                b_lg_list = []
                for m in range(4):
                    p_raw = torch.sin(hf @ self.cal_p1[m] + self.cal_b1[m]) @ self.cal_p2[m] + 0.65 * (hf @ self.cal_plin[m])
                    b_lg_list.append(self.cal_branch_heads[m](b_stack_det[m]) + 1.4 * p_raw)
                b_logits = torch.stack(b_lg_list, dim=0)
                pi = 1.0 / (var_ch + cal.precision_lambda)
                pi_norm = pi / (pi.mean(dim=-1, keepdim=True) + 1e-6)
                h_last = h_in + cal.w_prec(mu * pi_norm) * torch.sigmoid(cal.w_gate(xn))
                h_n = self.backbone.norm_f(h_last)
                logits = 0.7 * self.backbone.head(h_n) + 0.3 * b_logits.mean(dim=0).detach()
                return logits, h_n, b_logits, u_feat, g[:, -1]
            else:
                if blk.fallback_ffn is not None:
                    h_pre = h_pre + blk.fallback_ffn(h_pre)
                h_n = self.backbone.norm_f(h_pre[:, -1])
                logits = self.backbone.head(h_n)
                return logits, h_n, None, torch.zeros(tokens.shape[0]), g[:, -1]
        else:
            for blk in self.backbone.blocks:
                h = blk(h)
            h_n = self.backbone.norm_f(h[:, -1])
            logits = self.backbone.head(h_n)
            return logits, h_n, None, torch.zeros(tokens.shape[0]), None

    def epistemic_score(self, logits: torch.Tensor, b_logits: Optional[torch.Tensor], u_feat: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        ent = -(probs * (probs + 1e-8).log()).sum(dim=-1)
        if b_logits is not None:
            bp = F.softmax(b_logits, dim=-1)
            pm = bp.mean(dim=0)
            mi = (-(pm * (pm + 1e-8).log()).sum(-1) + (bp * (bp + 1e-8).log()).sum(-1).mean(0)).clamp(min=0.0)
            lvar = (b_logits - b_logits.mean(dim=0, keepdim=True)).pow(2).mean(dim=(0, 2))
            return ent + 2.5 * mi + 0.6 * lvar + 0.3 * u_feat
        return ent


def eval_s5_continual(wrapper: UnifiedWrapper, seed: int) -> Dict:
    """
    S5 Continual Learning Evaluation (strictly frozen backbone):
      1. Standard 4-domain unseen remapping evaluated with BOTH:
         - Per-query shuffled mixed-batch EpisodicDomainBank (`per_query_acc`, 0 cross-query leakage!)
         - v1.0 batch-averaged routing (`batch_orig_acc`, for direct historical comparison)
      2. Wall 2 Stress Probe: 4 contradictory domains sharing IDENTICAL query keys K0..K3
         distinguished ONLY by surrounding domain filler tokens (`overlap_episodic_acc`),
         plus the impossible zero-context Bayes-ceiling sanity check (`overlap_noctx_sanity_acc ~ 25%`)!
    """
    erng = np.random.default_rng(666_000 + seed * 53)
    tasks = []
    shifts = [3, 7, 11, 13]
    for t in range(4):
        k_lo = 4 * t
        def gen_task(n: int, k0: int = k_lo, sh: int = shifts[t]):
            T = 5 + 12 + 2
            x = np.empty((n, T), dtype=np.int64)
            y = np.empty((n,), dtype=np.int64)
            for b in range(n):
                ks = erng.choice(np.arange(k0, k0 + 4), size=2, replace=False)
                vs = erng.choice(16, size=2, replace=False)
                x[b, 0] = TAG_COPY
                x[b, 1], x[b, 2] = 16 + ks[0], vs[0]
                x[b, 3], x[b, 4] = 16 + ks[1], vs[1]
                x[b, 5 : 5 + 12] = erng.integers(FILL_LO, FILL_HI, size=12)
                q_idx = int(erng.integers(0, 2))
                x[b, -2] = TOK_QUERY
                x[b, -1] = 16 + ks[q_idx]
                y[b] = (vs[q_idx] + sh) % 16
            return torch.from_numpy(x), torch.from_numpy(y)
        tasks.append((*gen_task(40), *gen_task(64)))

    wrapper.eval()
    h_trs, h_tes, q_trs, q_tes = [], [], [], []
    with torch.no_grad():
        for x_tr, _, x_te, _ in tasks:
            _, h_tr, _, _, _ = wrapper.extract_hidden_and_aux(x_tr)
            _, h_te, _, _, _ = wrapper.extract_hidden_and_aux(x_te)
            h_trs.append(h_tr)
            h_tes.append(h_te)
            q_trs.append(F.one_hot(x_tr[:, -1] - 16, num_classes=16).float())
            q_tes.append(F.one_hot(x_te[:, -1] - 16, num_classes=16).float())

    w_head = wrapper.backbone.head.weight.detach().clone()
    w_hash_before = _tensor_sha256(w_head)

    if wrapper.has_astrocyte:
        # 1a. Per-query EpisodicDomainBank (v1.1 flagship: shuffled mixed batch, 0 cross-query leakage!)
        bank = EpisodicDomainBank(w_head, context_dim=16, episode_dim=0, alpha=0.25, context_weight=1.0)
        first_accs = []
        for t, (_, y_tr, _, y_te) in enumerate(tasks):
            slot_id = bank.learn_domain_0bp(h_trs[t], y_tr, context=q_trs[t], n_passes=8, eta=0.85, ridge=0.1)
            with torch.no_grad():
                lg_first, _ = bank(h_tes[t], context=q_tes[t], slot=slot_id)
                first_accs.append(float((lg_first.argmax(-1) == y_te).float().mean().item()))

        # Shuffled mixed batch of all 256 queries (64 x 4 domains) routed strictly per-query!
        h_all = torch.cat(h_tes, dim=0)
        q_all = torch.cat(q_tes, dim=0)
        y_all = torch.cat([y_te for _, _, _, y_te in tasks], dim=0)
        dom_all = torch.cat([torch.full((64,), t, dtype=torch.long) for t in range(4)], dim=0)
        perm = torch.from_numpy(erng.permutation(len(y_all)))
        with torch.no_grad():
            lg_mix, chosen_mix = bank(h_all[perm], context=q_all[perm])
            preds_mix = lg_mix.argmax(-1)
            inv_perm = torch.argsort(perm)
            preds_ord = preds_mix[inv_perm]
            chosen_ord = chosen_mix[inv_perm]
            final_accs = [float((preds_ord[dom_all == t] == y_all[dom_all == t]).float().mean().item()) for t in range(4)]
            route_acc = float((chosen_ord == dom_all).float().mean().item())

        # 1b. Legacy v1.0 batch-averaged routing metric (for exact comparison with v1.0)
        astro = wrapper.backbone.blocks[-1].astrocyte
        astro.consolidated_slots.clear()
        D_f = wrapper.d_model + 16
        base_w_pad = torch.zeros(16, D_f)
        base_w_pad[:, : wrapper.d_model] = w_head
        for t, (_, y_tr, _, _) in enumerate(tasks):
            ft_tr = torch.cat([h_trs[t], q_trs[t]], dim=-1)
            y_oh = F.one_hot(y_tr, num_classes=16).float() * 4.0
            dW = astro.adapt_fast_weights_0bp(ft_tr, y_oh, base_w_pad, ridge=0.1, n_passes=8, eta=0.85)
            astro.consolidate_slot_0bp(ft_tr, dW, task_name=f"rule_{t}")
        batch_accs = []
        with torch.no_grad():
            for t, (_, _, _, y_te) in enumerate(tasks):
                ft_te = torch.cat([h_tes[t], q_tes[t]], dim=-1)
                dW_r = astro.route_consolidated_slot(ft_te, sim_threshold=-1.0)
                batch_accs.append(float(((ft_te @ (base_w_pad + dW_r).T).argmax(-1) == y_te).float().mean().item()))

        # 2. Wall 2 Stress Probe: 4 contradictory domains on IDENTICAL keys K0..K3!
        def run_overlap_probe(distinct_filler: bool) -> float:
            ov_bank = EpisodicDomainBank(w_head, context_dim=16, episode_dim=wrapper.d_model, episode_weight=3.0, context_weight=0.5)
            ov_h_te, ov_q_te, ov_ep_te, ov_y_te = [], [], [], []
            filler_bands = [(38, 44), (44, 50), (50, 56), (56, 64)]
            for t in range(4):
                fl, fh = filler_bands[t] if distinct_filler else (FILL_LO, FILL_HI)
                def gen_ov(n: int, fl_=fl, fh_=fh, sh=shifts[t]):
                    T = 5 + 12 + 2
                    x = np.empty((n, T), dtype=np.int64)
                    y = np.empty((n,), dtype=np.int64)
                    for b in range(n):
                        ks = erng.choice(np.arange(0, 4), size=2, replace=False)  # IDENTICAL keys K0..K3 for ALL 4 domains!
                        vs = erng.choice(16, size=2, replace=False)
                        x[b, 0] = TAG_COPY
                        x[b, 1], x[b, 2] = 16 + ks[0], vs[0]
                        x[b, 3], x[b, 4] = 16 + ks[1], vs[1]
                        x[b, 5 : 5 + 12] = erng.integers(fl_, fh_, size=12)
                        q_idx = int(erng.integers(0, 2))
                        x[b, -2] = TOK_QUERY
                        x[b, -1] = 16 + ks[q_idx]
                        y[b] = (vs[q_idx] + sh) % 16
                    return torch.from_numpy(x), torch.from_numpy(y)
                xtr, ytr = gen_ov(48)
                xte, yte = gen_ov(64)
                with torch.no_grad():
                    _, htr, _, _, _ = wrapper.extract_hidden_and_aux(xtr)
                    _, hte, _, _, _ = wrapper.extract_hidden_and_aux(xte)
                    eptr = wrapper.glial_episode_trace(xtr)
                    epte = wrapper.glial_episode_trace(xte)
                    qtr = F.one_hot(xtr[:, -1] - 16, num_classes=16).float()
                    qte = F.one_hot(xte[:, -1] - 16, num_classes=16).float()
                    ov_bank.learn_domain_0bp(htr, ytr, context=qtr, episode=eptr, n_passes=8, eta=0.85, ridge=0.1)
                ov_h_te.append(hte); ov_q_te.append(qte); ov_ep_te.append(epte); ov_y_te.append(yte)
            # Shuffled mixed evaluation across all 256 overlapping-key queries!
            H_m = torch.cat(ov_h_te, 0); Q_m = torch.cat(ov_q_te, 0); E_m = torch.cat(ov_ep_te, 0); Y_m = torch.cat(ov_y_te, 0)
            p_m = torch.from_numpy(erng.permutation(len(Y_m)))
            with torch.no_grad():
                lg_m, _ = ov_bank(H_m[p_m], context=Q_m[p_m], episode=E_m[p_m])
                return float((lg_m.argmax(-1) == Y_m[p_m]).float().mean().item())

        overlap_ep_acc = run_overlap_probe(distinct_filler=True)
        overlap_noctx_acc = run_overlap_probe(distinct_filler=False)
        bwt = float(np.mean([final_accs[t] - first_accs[t] for t in range(3)]))
        immut = (_tensor_sha256(wrapper.backbone.head.weight) == w_hash_before)
        return {
            "per_query_acc": round(float(np.mean(final_accs)), 4),
            "route_acc": round(route_acc, 4),
            "batch_orig_acc": round(float(np.mean(batch_accs)), 4),
            "overlap_episodic_acc": round(overlap_ep_acc, 4),
            "overlap_noctx_sanity_acc": round(overlap_noctx_acc, 4),
            "bwt": round(bwt, 4),
            "base_immutable": immut,
        }
    else:
        # Backprop fine-tuning control (no Astrocyte 0-BP slot bank!)
        D_f = wrapper.d_model + 16
        base_w_pad = torch.zeros(16, D_f)
        base_w_pad[:, : wrapper.d_model] = w_head
        ft_head = nn.Linear(D_f, 16, bias=False)
        with torch.no_grad():
            ft_head.weight.copy_(base_w_pad)
        opt_ft = torch.optim.SGD(ft_head.parameters(), lr=0.25, momentum=0.5)
        first_accs = []
        for t, (_, y_tr, _, y_te) in enumerate(tasks):
            ft_tr = torch.cat([h_trs[t], q_trs[t]], dim=-1)
            ft_te = torch.cat([h_tes[t], q_tes[t]], dim=-1)
            for _ in range(14):
                opt_ft.zero_grad()
                F.cross_entropy(ft_head(ft_tr), y_tr).backward()
                opt_ft.step()
            with torch.no_grad():
                first_accs.append(float((ft_head(ft_te).argmax(-1) == y_te).float().mean().item()))
        final_accs = []
        with torch.no_grad():
            for t, (_, _, _, y_te) in enumerate(tasks):
                ft_te = torch.cat([h_tes[t], q_tes[t]], dim=-1)
                final_accs.append(float((ft_head(ft_te).argmax(-1) == y_te).float().mean().item()))
        bwt = float(np.mean([final_accs[t] - first_accs[t] for t in range(3)]))
        acc_f = round(float(np.mean(final_accs)), 4)
        return {
            "per_query_acc": acc_f,
            "route_acc": 0.0,
            "batch_orig_acc": acc_f,
            "overlap_episodic_acc": 0.25,
            "overlap_noctx_sanity_acc": 0.25,
            "bwt": round(bwt, 4),
            "base_immutable": False,
        }


def run_arm_seed(arm: str, seed: int, steps: int = 1200) -> Dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed * 1009 + 19)
    model = UnifiedWrapper(arm)
    n_params = count_params(model)

    use_decoupled = model.is_cyto and (arm != "cyto_joint_adam")
    opt = DecoupledAdam(
        model,
        base_lr=4.5e-3,
        total_steps=steps,
        weight_decay=1e-4,
        max_grad_norm=0.90 if use_decoupled else 1.0,
        min_lr_ratio=0.04,
        decoupled=use_decoupled,
    )

    lock_start = int(0.68 * steps)
    lock_end = int(0.92 * steps)

    for step in range(steps):
        model.train()
        if model.is_cyto:
            if step < lock_start:
                model.set_phase_lock(0.0)
            elif step < lock_end:
                model.set_phase_lock((step - lock_start) / float(max(1, lock_end - lock_start)))
            else:
                model.set_phase_lock(1.0)

        opt.zero_grad()
        mode = step % 3
        if mode == 0:
            L = int(rng.integers(30, 43))
            xb, yb = make_s1_needle_batch(rng, batch_size=32, filler_len=L, absent=False)
        elif mode == 1:
            L = int(rng.integers(6, 25))
            xb, yb = make_s2_mod5_batch(rng, batch_size=32, seq_len=L)
        else:
            xb, yb = make_s3_copy_batch(rng, batch_size=32, n_pairs=6, n_dist=14)

        logits, _, b_logits, _, _ = model.extract_hidden_and_aux(xb)
        loss = F.cross_entropy(logits, yb)
        if mode == 0 and model.is_cyto and arm != "cyto_wo_shunt" and arm != "cyto_wo_dendron":
            sp_start = int(0.35 * steps)
            sp_w = 0.0 if step < sp_start else min(0.03, 0.03 * (step - sp_start) / (0.30 * steps))
            if sp_w > 0.0:
                loss = loss + sp_w * model.backbone.sparsity_loss()
        if b_logits is not None:
            B = xb.shape[0]
            for bi in range(4):
                mask = torch.rand(B) < 0.78
                if mask.any():
                    loss = loss + 0.45 * F.cross_entropy(b_logits[bi][mask], yb[mask])
        loss.backward()
        opt.step()

    model.eval()
    if model.is_cyto:
        model.set_phase_lock(1.0)
    erng = np.random.default_rng(999_000 + seed * 71)
    with torch.no_grad():
        # S1: OOD Filler Recall at L=240 (5.7x max train filler, 7.5x outside W=32!)
        x1, y1 = make_s1_needle_batch(erng, 160, filler_len=240, absent=False)
        lg1, _, _, _, _ = model.extract_hidden_and_aux(x1)
        s1_acc = float((lg1.argmax(-1) == y1).float().mean().item())

        # S1 Zero-Shot Same-Vocab Stress Probe
        x1_sv, y1_sv = make_s1_needle_batch(erng, 160, filler_len=240, absent=False, same_vocab_distractors=True)
        lg1_sv, _, _, _, _ = model.extract_hidden_and_aux(x1_sv)
        s1_sv_zs = float((lg1_sv.argmax(-1) == y1_sv).float().mean().item())

        # S2: OOD Mod-5 at T=128 (5.3x max train length!)
        x2, y2 = make_s2_mod5_batch(erng, 200, seq_len=128)
        lg2, _, _, _, _ = model.extract_hidden_and_aux(x2)
        s2_acc = float((lg2.argmax(-1) == y2).float().mean().item())

        # S3: 6-Pair Exact Symbol Pointer Copy inside W=32
        x3, y3 = make_s3_copy_batch(erng, 200, n_pairs=6, n_dist=14)
        lg3, _, _, _, _ = model.extract_hidden_and_aux(x3)
        s3_acc = float((lg3.argmax(-1) == y3).float().mean().item())

        # S4: 4x Radial-OOD Overconfidence AUROC (0 OOD train leak!)
        x4_id, _ = make_s3_copy_batch(erng, 200, n_pairs=6, n_dist=14)
        x4_ood, _ = make_s3_copy_batch(erng, 200, n_pairs=6, n_dist=14)
        lg_id, _, bl_id, uf_id, _ = model.extract_hidden_and_aux(x4_id, emb_scale=1.0)
        lg_ood, _, bl_ood, uf_ood, _ = model.extract_hidden_and_aux(x4_ood, emb_scale=4.0)
        sc_id = model.epistemic_score(lg_id, bl_id, uf_id).numpy()
        sc_ood = model.epistemic_score(lg_ood, bl_ood, uf_ood).numpy()
        s4_auroc = compute_auroc(
            np.concatenate([sc_id, sc_ood]),
            np.concatenate([np.zeros(len(sc_id)), np.ones(len(sc_ood))]),
        )

        # S4b: True Absent-Key Detection AUROC (ZERO radial scaling! Answerable vs unanswerable query)
        x4_abs, _ = make_s3_copy_batch(erng, 200, n_pairs=6, n_dist=14, absent=True)
        lg_abs, _, bl_abs, uf_abs, _ = model.extract_hidden_and_aux(x4_abs, emb_scale=1.0)
        sc_abs = model.epistemic_score(lg_abs, bl_abs, uf_abs).numpy()
        s4b_absent_auroc = compute_auroc(
            np.concatenate([sc_id, sc_abs]),
            np.concatenate([np.zeros(len(sc_id)), np.ones(len(sc_abs))]),
        )

    s5 = eval_s5_continual(model, seed)
    macro = float(np.mean([s1_acc, s2_acc, s3_acc, s4_auroc, s5["per_query_acc"]]))
    macro_orig_s5 = float(np.mean([s1_acc, s2_acc, s3_acc, s4_auroc, s5["batch_orig_acc"]]))
    return {
        "arm": arm,
        "seed": seed,
        "params": n_params,
        "S1_FillerOOD_L240": round(s1_acc, 4),
        "S1_SameVocab_ZeroShot_L240": round(s1_sv_zs, 4),
        "S2_Mod5OOD_T128": round(s2_acc, 4),
        "S3_MultiCopy_6p": round(s3_acc, 4),
        "S4_OOD_Epistemic": round(s4_auroc, 4),
        "S4b_AbsentKey_AUROC": round(s4b_absent_auroc, 4),
        "S5_Continual0BP_Ret": s5["per_query_acc"],
        "S5_RouteAcc": s5["route_acc"],
        "S5_Batch_Orig": s5["batch_orig_acc"],
        "S5_OverlapKeys_Episodic": s5["overlap_episodic_acc"],
        "S5_OverlapKeys_NoCtx_Sanity": s5["overlap_noctx_sanity_acc"],
        "S5_BWT": s5["bwt"],
        "S5_base_immutable": s5["base_immutable"],
        "macro_score": round(macro, 4),
        "macro_score_orig_s5": round(macro_orig_s5, 4),
    }


def _worker_job(args_tuple):
    arm, seed, steps = args_tuple
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    return run_arm_seed(arm, seed, steps=steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--steps", type=int, default=1200)
    args = ap.parse_args()

    t0 = time.perf_counter()
    seeds = [101] if args.smoke else [101, 202, 303, 404, 505]
    arms = (
        ["cyto_full", "cyto_joint_adam", "cyto_wo_shunt", "cyto_wo_oscillon"]
        if args.smoke
        else [
            "cyto_full",
            "cyto_joint_adam",
            "transformer",
            "deltanet",
            "cyto_wo_shunt",
            "cyto_wo_oscillon",
            "cyto_wo_astrocyte",
            "cyto_wo_calibron",
            "cyto_wo_pointer",
            "cyto_wo_dendron",
        ]
    )
    runs: Dict[str, List[Dict]] = {a: [] for a in arms}
    metrics = [
        "S1_FillerOOD_L240",
        "S2_Mod5OOD_T128",
        "S3_MultiCopy_6p",
        "S4_OOD_Epistemic",
        "S4b_AbsentKey_AUROC",
        "S5_Continual0BP_Ret",
        "S5_Batch_Orig",
        "S5_OverlapKeys_Episodic",
        "S5_OverlapKeys_NoCtx_Sanity",
        "S1_SameVocab_ZeroShot_L240",
        "macro_score",
        "macro_score_orig_s5",
    ]

    cache_path = ROOT / "results" / ("exp_p6_v11_smoke_cache.jsonl" if args.smoke else "exp_p6_v11_cache.jsonl")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    done_keys = set()
    if not args.smoke and cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            k = (r["arm"], r["seed"])
            if k not in done_keys and r["arm"] in runs:
                done_keys.add(k)
                runs[r["arm"]].append(r)

    jobs = [(a, s, args.steps) for s in seeds for a in arms if (a, s) not in done_keys]
    if done_keys:
        print(f"[EXP-P6 v1.1 RESUME] Loaded {len(done_keys)} cached runs; {len(jobs)} remaining.", flush=True)

    if jobs:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_worker_job, j) for j in jobs]
            for f in as_completed(futs):
                r = f.result()
                runs[r["arm"]].append(r)
                if not args.smoke:
                    with cache_path.open("a", encoding="utf-8") as cf:
                        cf.write(json.dumps(r) + "\n")
                print(
                    f"[EXP-P6 v1.1] {r['arm']:18s} s={r['seed']} p={r['params']:6d} | "
                    f"S1={r['S1_FillerOOD_L240']*100:5.1f}% S2={r['S2_Mod5OOD_T128']*100:5.1f}% "
                    f"S3={r['S3_MultiCopy_6p']*100:5.1f}% S4={r['S4_OOD_Epistemic']*100:5.1f}% "
                    f"S5pq={r['S5_Continual0BP_Ret']*100:5.1f}% OvEp={r['S5_OverlapKeys_Episodic']*100:5.1f}% "
                    f"(San={r['S5_OverlapKeys_NoCtx_Sanity']*100:4.1f}%) | MACRO={r['macro_score']*100:5.1f}%",
                    flush=True,
                )

    for a in arms:
        runs[a].sort(key=lambda d: d["seed"])

    summary = {}
    for a in arms:
        summary[a] = {
            "params": runs[a][0]["params"],
            **{m: [round(x, 4) for x in mean_std([r[m] for r in runs[a]])] for m in metrics},
            "S5_BWT": [round(x, 4) for x in mean_std([r["S5_BWT"] for r in runs[a]])],
            "S5_base_immutable": all(r["S5_base_immutable"] for r in runs[a]),
        }

    ablation_deltas = {}
    for a in arms:
        if a == "cyto_full":
            continue
        ablation_deltas[a] = {
            m: paired_bootstrap_ci([r[m] for r in runs["cyto_full"]], [r[m] for r in runs[a]])
            for m in ["S1_FillerOOD_L240", "S2_Mod5OOD_T128", "S3_MultiCopy_6p", "S4_OOD_Epistemic", "S5_Continual0BP_Ret", "macro_score"]
        }

    out = {
        "experiment": "EXP-P6 v1.1: General CytoCortex (DecoupledAdam + Metaplastic Triangular Shunt + EpisodicDomainBank) vs Joint AdamW, Baselines & 6 Causal Ablations (5 seeds, 1200 steps)",
        "steps": args.steps,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "summary": summary,
        "paired_cyto_full_vs_all": ablation_deltas,
        "runs": runs,
    }
    res_path = ROOT / "results" / ("exp_p6_v11_smoke.json" if args.smoke else "exp_p6_unified_ablation.json")
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[EXP-P6 v1.1 DONE in {out['elapsed_sec']}s] CytoCortex v1.1 Full MACRO={summary['cyto_full']['macro_score'][0]*100:.2f}%")
    if "cyto_joint_adam" in ablation_deltas:
        dj = ablation_deltas["cyto_joint_adam"]["macro_score"]
        print(f"  DecoupledAdam vs Joint AdamW delta={dj['delta']*100:+.2f}pp (LCB95={dj['lcb95']*100:+.2f}pp)")
    if "transformer" in ablation_deltas and "deltanet" in ablation_deltas:
        d_trf = ablation_deltas["transformer"]["macro_score"]
        d_del = ablation_deltas["deltanet"]["macro_score"]
        print(f"  vs Transformer delta={d_trf['delta']*100:+.2f}pp | vs DeltaNet delta={d_del['delta']*100:+.2f}pp")


if __name__ == "__main__":
    main()
