"""
EXP-P8: Real Natural-Language Modeling at ~23M Scale on Kaggle 2x T4 DDP.

Strictly parameter-matched 3-way comparison (~22.8M parameters each, identical BPE-2048
tokenizer, identical Spanish Wikipedia + Narrative + Explanations corpus, identical context
T=512, identical 45M-token budget, identical data order & seed):
  1. CytoCortex-25M v1.1 (6+2 polyneuronal cortical topology, DecoupledAdam per cell class,
     chunked triangular-solve O(1) Metaplastic Shunt-Gate Dendron + chunked exact Complex
     Phasor Oscillon + Prior-Anchored Epistemic Calibron + 2 Sparsemax Pointer layers ->
     4.0x smaller KV-cache than Transformer! + PersistentPhase2Bank 0-BP continual learning)
  2. Transformer-25M (Standard Pre-RMSNorm RoPE + Flash/SDPA Global Attention + SwiGLU,
     100% KV-cache, AdamW)
  3. DeltaNet-25M (Homogeneous Unshunted Chunked Triangular-Solve Gated DeltaNet + SwiGLU,
     0% KV-cache, AdamW)

Evaluates:
  - Held-out natural-language bits-per-byte (bpb) and NLL across wiki_val, relatos_val,
    and explicaciones_val (strictly zero leakage).
  - Real-language sequential continual learning across 4 unseen technical Spanish domains
    (D1_aeroespacial -> D2_clinico -> D3_corporativo -> D4_energetico):
      * CytoCortex-25M + PersistentPhase2Bank (0-BP, W_base SHA-256 immutable, automatic
        per-sequence routing with Base Null Anchor -> zero task IDs & near-zero base drift!)
      * Transformer-25M & DeltaNet-25M + Sequential Backprop Fine-Tuning (measuring real
        catastrophic forgetting on wiki_val and earlier domains!).
  - Single-pass native epistemic OOD detection (Calibron U_epi AUROC vs Transformer entropy).
  - Trained-weight chunked triangular vs O(1) streaming inference parity check.
  - Unedited raw Spanish text generations (base & Phase-2 live domains).

Local CPU smoke test:
  python gpu/exp_p8_kaggle_2xt4.py --smoke
Kaggle 2x T4 DDP (auto-launches torchrun):
  python gpu/exp_p8_kaggle_2xt4.py
"""
import argparse
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False

USE_TRITON_DCAAP = HAS_TRITON
USE_TRITON_EMA = HAS_TRITON
USE_TRITON_OSCILLON = HAS_TRITON

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


# ============================================================================
# 1. Lossless BPE-2048 Tokenizer (100% compatible with bpe_2048.json)
# ============================================================================
_PUNCT_BYTES = set(b".,;:!?()[]{}\"'/-")
_NL_BYTES = {10, 13}
_SP_BYTES = {32, 9}


def _pretokenize_bytes(data: bytes) -> List[bytes]:
    n = len(data)
    if n == 0:
        return []
    out: List[bytes] = []
    i = 0
    while i < n:
        b = data[i]
        if b in _NL_BYTES:
            j = i + 1
            while j < n and data[j] in _NL_BYTES:
                j += 1
            out.append(data[i:j])
            i = j
        elif b in _SP_BYTES:
            j = i + 1
            if j < n and data[j] not in _SP_BYTES and data[j] not in _NL_BYTES and data[j] not in _PUNCT_BYTES:
                while j < n and data[j] not in _SP_BYTES and data[j] not in _NL_BYTES and data[j] not in _PUNCT_BYTES:
                    j += 1
            else:
                while j < n and data[j] in _SP_BYTES:
                    j += 1
            out.append(data[i:j])
            i = j
        elif b in _PUNCT_BYTES:
            out.append(data[i : i + 1])
            i += 1
        else:
            j = i + 1
            while j < n and data[j] not in _SP_BYTES and data[j] not in _NL_BYTES and data[j] not in _PUNCT_BYTES:
                j += 1
            out.append(data[i:j])
            i = j
    return out


class LosslessBPE2048:
    def __init__(self, json_path: Optional[Path] = None):
        if json_path is not None and json_path.exists():
            raw = json.loads(json_path.read_text(encoding="utf-8"))
            self.vocab_size = int(raw["vocab_size"])
            sp = raw.get("special_tokens", {})
            self.bos_id = int(sp.get("<BOS>", 256))
            self.eos_id = int(sp.get("<EOS>", 257))
            self.merges: List[Tuple[int, int, int]] = [tuple(m) for m in raw["merges"]]
            self.rank_map: Dict[Tuple[int, int], Tuple[int, int]] = {
                (a, b): (idx, nid) for idx, (a, b, nid) in enumerate(self.merges)
            }
            self.id_to_bytes: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
            for a, b, nid in self.merges:
                self.id_to_bytes[nid] = self.id_to_bytes[a] + self.id_to_bytes[b]
            for sid in (self.bos_id, self.eos_id, 258, 259):
                self.id_to_bytes.setdefault(sid, b"")
        else:
            # Byte fallback for --smoke without dataset
            self.vocab_size = 260
            self.bos_id = 256
            self.eos_id = 257
            self.merges = []
            self.rank_map = {}
            self.id_to_bytes = {i: bytes([i]) for i in range(256)}
            self.id_to_bytes[256] = b""
            self.id_to_bytes[257] = b""
            self.id_to_bytes[258] = b""
            self.id_to_bytes[259] = b""
        self._chunk_cache: Dict[bytes, Tuple[int, ...]] = {}

    def _encode_chunk(self, chunk: bytes) -> Tuple[int, ...]:
        hit = self._chunk_cache.get(chunk)
        if hit is not None:
            return hit
        if not self.rank_map or len(chunk) <= 1:
            res = tuple(chunk)
            if len(self._chunk_cache) < 200_000:
                self._chunk_cache[chunk] = res
            return res
        ids = list(chunk)
        rm = self.rank_map
        while len(ids) >= 2:
            best_rank = 10**9
            best_pair = None
            best_nid = -1
            for k in range(len(ids) - 1):
                pair = (ids[k], ids[k + 1])
                info = rm.get(pair)
                if info is not None and info[0] < best_rank:
                    best_rank, best_nid = info
                    best_pair = pair
            if best_pair is None:
                break
            pa, pb = best_pair
            new_ids = []
            k = 0
            L = len(ids)
            while k < L:
                if k + 1 < L and ids[k] == pa and ids[k + 1] == pb:
                    new_ids.append(best_nid)
                    k += 2
                else:
                    new_ids.append(ids[k])
                    k += 1
            ids = new_ids
        res = tuple(ids)
        if len(self._chunk_cache) < 200_000:
            self._chunk_cache[chunk] = res
        return res

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        out: List[int] = [self.bos_id] if add_bos else []
        for ch in _pretokenize_bytes(text.encode("utf-8")):
            out.extend(self._encode_chunk(ch))
        if add_eos:
            out.append(self.eos_id)
        return out

    def decode(self, ids: List[int]) -> str:
        buf = bytearray()
        for i in ids:
            if i in (self.bos_id, self.eos_id):
                continue
            buf.extend(self.id_to_bytes.get(int(i), b""))
        return bytes(buf).decode("utf-8", errors="replace")


_WORKER_TOK: Optional[LosslessBPE2048] = None


def _init_tok_worker(bpe_path_str: str):
    global _WORKER_TOK
    _WORKER_TOK = LosslessBPE2048(Path(bpe_path_str) if bpe_path_str else None)


def _encode_doc_batch(docs: List[str]) -> np.ndarray:
    assert _WORKER_TOK is not None
    tok = _WORKER_TOK
    ids: List[int] = []
    for d in docs:
        d = d.strip()
        if not d:
            continue
        ids.extend(tok.encode(d, add_bos=True, add_eos=True))
    return np.array(ids, dtype=np.uint16)


def tokenize_file_parallel(path: Path, bpe_path: Optional[Path], cache_path: Path, n_workers: int = 4) -> Tuple[np.ndarray, int]:
    text = path.read_text(encoding="utf-8", errors="replace")
    n_bytes = len(text.encode("utf-8"))
    if cache_path.exists():
        arr = np.load(cache_path)
        return arr, n_bytes
    docs = [d for d in text.split("\n\n") if d.strip()]
    if len(docs) < 8:
        docs = [d for d in text.splitlines() if d.strip()]
    bpe_str = str(bpe_path) if (bpe_path is not None and bpe_path.exists()) else ""
    if n_workers <= 1 or len(docs) < 64:
        tok = LosslessBPE2048(bpe_path)
        ids: List[int] = []
        for d in docs:
            ids.extend(tok.encode(d.strip(), add_bos=True, add_eos=True))
        arr = np.array(ids, dtype=np.uint16)
    else:
        chunk_sz = max(32, (len(docs) + n_workers * 8 - 1) // (n_workers * 8))
        batches = [docs[i : i + chunk_sz] for i in range(0, len(docs), chunk_sz)]
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_tok_worker, initargs=(bpe_str,)) as ex:
            parts = list(ex.map(_encode_doc_batch, batches))
        arr = np.concatenate(parts) if parts else np.zeros((0,), dtype=np.uint16)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, arr)
    return arr, n_bytes


# ============================================================================
# 2. Fused Triton Kernels (sm_75+ Safe) + Parallel-Chunk WY DeltaNet Solver
# ============================================================================
if HAS_TRITON:

    @triton.jit
    def _dcaap_fwd_kernel(X_ptr, Y_ptr, N, gamma, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        zc = tl.minimum(tl.maximum(x, -12.0), 12.0)
        e2z = tl.exp(-2.0 * tl.abs(zc))
        th = tl.where(zc >= 0.0, (1.0 - e2z) / (1.0 + e2z), (e2z - 1.0) / (1.0 + e2z))
        y = th + gamma * zc * tl.exp(-0.5 * zc * zc)
        tl.store(Y_ptr + offs, y.to(Y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _dcaap_bwd_kernel(X_ptr, DY_ptr, DX_ptr, N, gamma, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        in_range = (x > -12.0) & (x < 12.0)
        zc = tl.minimum(tl.maximum(x, -12.0), 12.0)
        e2z = tl.exp(-2.0 * tl.abs(zc))
        th = tl.where(zc >= 0.0, (1.0 - e2z) / (1.0 + e2z), (e2z - 1.0) / (1.0 + e2z))
        deriv = (1.0 - th * th) + gamma * (1.0 - zc * zc) * tl.exp(-0.5 * zc * zc)
        dx = tl.where(in_range, dy * deriv, 0.0)
        tl.store(DX_ptr + offs, dx.to(DX_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _causal_ema_fwd_kernel(X_ptr, Y_ptr, B, T, D, a, b_coef, BLOCK_D: tl.constexpr):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs_d < D
        base = pid_b * T * D + offs_d
        s = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for t in range(0, T):
            idx = base + t * D
            xt = tl.load(X_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            s = a * s + b_coef * xt
            tl.store(Y_ptr + idx, s.to(Y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _causal_ema_bwd_kernel(DY_ptr, DX_ptr, B, T, D, a, b_coef, BLOCK_D: tl.constexpr):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs_d < D
        base = pid_b * T * D + offs_d
        adj = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for rev in range(0, T):
            t = T - 1 - rev
            idx = base + t * D
            dyt = tl.load(DY_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            adj = dyt + a * adj
            tl.store(DX_ptr + idx, (b_coef * adj).to(DX_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _oscillon_fwd_kernel(
        OM_ptr, AL_ptr, BR_ptr, BI_ptr, QR_ptr, QI_ptr,
        Z0R_ptr, Z0I_ptr,
        ZR_ptr, ZI_ptr, OUTR_ptr, OUTI_ptr,
        B, T, DC, BLOCK_C: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = offs_c < DC
        zr = tl.load(Z0R_ptr + offs_c, mask=mask, other=1.0).to(tl.float32)
        zi = tl.load(Z0I_ptr + offs_c, mask=mask, other=0.0).to(tl.float32)
        base = pid_b * T * DC + offs_c
        for t in range(0, T):
            idx = base + t * DC
            om = tl.load(OM_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            al = tl.load(AL_ptr + idx, mask=mask, other=1.0).to(tl.float32)
            br = tl.load(BR_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            bi = tl.load(BI_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            qr = tl.load(QR_ptr + idx, mask=mask, other=1.0).to(tl.float32)
            qi = tl.load(QI_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            ur = tl.cos(om)
            ui = tl.sin(om)
            rr = ur * zr - ui * zi
            ri = ur * zi + ui * zr
            zr = al * rr + br
            zi = al * ri + bi
            tl.store(ZR_ptr + idx, zr, mask=mask)
            tl.store(ZI_ptr + idx, zi, mask=mask)
            inv_r = tl.rsqrt(zr * zr + zi * zi + 1.0)
            znr = zr * inv_r
            zni = zi * inv_r
            tl.store(OUTR_ptr + idx, znr * qr + zni * qi, mask=mask)
            tl.store(OUTI_ptr + idx, zni * qr - znr * qi, mask=mask)

    @triton.jit
    def _oscillon_bwd_kernel(
        OM_ptr, AL_ptr, QR_ptr, QI_ptr, Z0R_ptr, Z0I_ptr,
        ZR_ptr, ZI_ptr, DOR_ptr, DOI_ptr,
        DOM_ptr, DAL_ptr, DBR_ptr, DBI_ptr, DQR_ptr, DQI_ptr,
        DZ0R_ptr, DZ0I_ptr,
        B, T, DC, BLOCK_C: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = offs_c < DC
        z0r = tl.load(Z0R_ptr + offs_c, mask=mask, other=1.0).to(tl.float32)
        z0i = tl.load(Z0I_ptr + offs_c, mask=mask, other=0.0).to(tl.float32)
        base = pid_b * T * DC + offs_c
        adj_r = tl.zeros((BLOCK_C,), dtype=tl.float32)
        adj_i = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for rev in range(0, T):
            t = T - 1 - rev
            idx = base + t * DC
            om = tl.load(OM_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            al = tl.load(AL_ptr + idx, mask=mask, other=1.0).to(tl.float32)
            qr = tl.load(QR_ptr + idx, mask=mask, other=1.0).to(tl.float32)
            qi = tl.load(QI_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            zr = tl.load(ZR_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            zi = tl.load(ZI_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            dor = tl.load(DOR_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            doi = tl.load(DOI_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            inv_r = tl.rsqrt(zr * zr + zi * zi + 1.0)
            inv_r3 = inv_r * inv_r * inv_r
            znr = zr * inv_r
            zni = zi * inv_r
            tl.store(DQR_ptr + idx, dor * znr + doi * zni, mask=mask)
            tl.store(DQI_ptr + idx, dor * zni - doi * znr, mask=mask)
            d_znr = dor * qr - doi * qi
            d_zni = dor * qi + doi * qr
            dot = d_znr * zr + d_zni * zi
            gz_r = d_znr * inv_r - dot * zr * inv_r3 + adj_r
            gz_i = d_zni * inv_r - dot * zi * inv_r3 + adj_i
            tl.store(DBR_ptr + idx, gz_r, mask=mask)
            tl.store(DBI_ptr + idx, gz_i, mask=mask)
            has_prev = t > 0
            pidx = base + tl.maximum(t - 1, 0) * DC
            zpr_l = tl.load(ZR_ptr + pidx, mask=mask & has_prev, other=0.0).to(tl.float32)
            zpi_l = tl.load(ZI_ptr + pidx, mask=mask & has_prev, other=0.0).to(tl.float32)
            zpr = tl.where(has_prev, zpr_l, z0r)
            zpi = tl.where(has_prev, zpi_l, z0i)
            ur = tl.cos(om)
            ui = tl.sin(om)
            rr = ur * zpr - ui * zpi
            ri = ur * zpi + ui * zpr
            tl.store(DAL_ptr + idx, gz_r * rr + gz_i * ri, mask=mask)
            g_rr = gz_r * al
            g_ri = gz_i * al
            tl.store(DOM_ptr + idx, -g_rr * ri + g_ri * rr, mask=mask)
            adj_r = g_rr * ur + g_ri * ui
            adj_i = -g_rr * ui + g_ri * ur
        z0_off = pid_b * DC + offs_c
        tl.store(DZ0R_ptr + z0_off, adj_r, mask=mask)
        tl.store(DZ0I_ptr + z0_off, adj_i, mask=mask)


class _TritonDCaAPFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gamma: float = 0.25) -> torch.Tensor:
        xc = x.contiguous()
        y = torch.empty_like(xc)
        N = xc.numel()
        _dcaap_fwd_kernel[(triton.cdiv(N, 1024),)](xc, y, N, float(gamma), BLOCK=1024)
        ctx.save_for_backward(xc)
        ctx.gamma = float(gamma)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (xc,) = ctx.saved_tensors
        dyc = dy.contiguous()
        dx = torch.empty_like(xc)
        N = xc.numel()
        _dcaap_bwd_kernel[(triton.cdiv(N, 1024),)](xc, dyc, dx, N, ctx.gamma, BLOCK=1024)
        return dx, None


class _TritonCausalEMAFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, decay: float) -> torch.Tensor:
        xc = x.contiguous()
        B, T, D = xc.shape
        y = torch.empty_like(xc)
        a = float(decay)
        _causal_ema_fwd_kernel[(B, triton.cdiv(D, 64))](xc, y, B, T, D, a, 1.0 - a, BLOCK_D=64)
        ctx.decay = a
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        dyc = dy.contiguous()
        B, T, D = dyc.shape
        dx = torch.empty_like(dyc)
        a = ctx.decay
        _causal_ema_bwd_kernel[(B, triton.cdiv(D, 64))](dyc, dx, B, T, D, a, 1.0 - a, BLOCK_D=64)
        return dx, None


class _TritonOscillonScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, omega, alpha, br, bi, qr, qi, z0_re, z0_im):
        om = omega.float().contiguous()
        al = alpha.float().contiguous()
        br_c = br.float().contiguous()
        bi_c = bi.float().contiguous()
        qr_c = qr.float().contiguous()
        qi_c = qi.float().contiguous()
        z0r = z0_re.float().view(-1).contiguous()
        z0i = z0_im.float().view(-1).contiguous()
        B, T, DC = om.shape
        zr_buf = torch.empty((B, T, DC), device=om.device, dtype=torch.float32)
        zi_buf = torch.empty((B, T, DC), device=om.device, dtype=torch.float32)
        out_r = torch.empty((B, T, DC), device=om.device, dtype=torch.float32)
        out_i = torch.empty((B, T, DC), device=om.device, dtype=torch.float32)
        _oscillon_fwd_kernel[(B, triton.cdiv(DC, 32))](
            om, al, br_c, bi_c, qr_c, qi_c, z0r, z0i, zr_buf, zi_buf, out_r, out_i, B, T, DC, BLOCK_C=32
        )
        ctx.save_for_backward(om, al, qr_c, qi_c, z0r, z0i, zr_buf, zi_buf)
        return out_r, out_i

    @staticmethod
    def backward(ctx, do_r, do_i):
        om, al, qr_c, qi_c, z0r, z0i, zr_buf, zi_buf = ctx.saved_tensors
        B, T, DC = om.shape
        dor, doi = do_r.float().contiguous(), do_i.float().contiguous()
        d_om = torch.empty_like(om)
        d_al = torch.empty_like(al)
        d_br = torch.empty_like(om)
        d_bi = torch.empty_like(om)
        d_qr = torch.empty_like(qr_c)
        d_qi = torch.empty_like(qi_c)
        d_z0r_b = torch.empty((B, DC), device=om.device, dtype=torch.float32)
        d_z0i_b = torch.empty((B, DC), device=om.device, dtype=torch.float32)
        _oscillon_bwd_kernel[(B, triton.cdiv(DC, 32))](
            om, al, qr_c, qi_c, z0r, z0i, zr_buf, zi_buf, dor, doi,
            d_om, d_al, d_br, d_bi, d_qr, d_qi, d_z0r_b, d_z0i_b, B, T, DC, BLOCK_C=32,
        )
        return d_om, d_al, d_br, d_bi, d_qr, d_qi, d_z0r_b.sum(dim=0, keepdim=True), d_z0i_b.sum(dim=0, keepdim=True)


def dcaap(z: torch.Tensor, gamma: float = 0.25) -> torch.Tensor:
    if USE_TRITON_DCAAP and z.is_cuda:
        return _TritonDCaAPFn.apply(z, gamma)
    zc = z.clamp(-12.0, 12.0)
    return torch.tanh(zc) + gamma * zc * torch.exp(-0.5 * zc * zc)


class _SparsemaxFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z: torch.Tensor, dim: int = -1) -> torch.Tensor:
        orig = z.dtype
        zf = z.float()
        zf = zf - zf.max(dim=dim, keepdim=True).values
        zs, _ = torch.sort(zf, dim=dim, descending=True)
        K = zf.shape[dim]
        k_rng = torch.arange(1, K + 1, device=zf.device, dtype=torch.float32)
        cs = torch.cumsum(zs, dim=dim)
        supp = (1.0 + k_rng * zs) > cs
        kz = supp.sum(dim=dim, keepdim=True).clamp(min=1)
        tau = (torch.gather(cs, dim, kz - 1) - 1.0) / kz.float()
        out = torch.clamp(zf - tau, min=0.0)
        ctx.save_for_backward(out)
        ctx.dim = dim
        return out.to(orig)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (out,) = ctx.saved_tensors
        go = grad_output.float()
        supp = (out > 0).float()
        vhat = (go * supp).sum(dim=ctx.dim, keepdim=True) / supp.sum(dim=ctx.dim, keepdim=True).clamp(min=1.0)
        return (supp * (go - vhat)).to(grad_output.dtype), None


def sparsemax(z: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return _SparsemaxFn.apply(z, dim)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def _ste_gate(raw: torch.Tensor, training: bool) -> torch.Tensor:
    hard = torch.clamp(raw, 0.0, 1.0)
    if not training:
        return hard
    soft = torch.sigmoid(2.0 * (raw - 0.5))
    return hard + (soft - soft.detach()) * 0.25


def _causal_ema_chunked(x: torch.Tensor, decay: float, chunk_size: int = 128) -> torch.Tensor:
    if USE_TRITON_EMA and x.is_cuda:
        return _TritonCausalEMAFn.apply(x, decay)
    B, T, D = x.shape
    a = float(decay)
    b = 1.0 - a
    dev = x.device
    state = torch.zeros(B, D, device=dev, dtype=torch.float32)
    outs = []
    for start in range(0, T, chunk_size):
        end = min(T, start + chunk_size)
        L = end - start
        xc = x[:, start:end].float()
        idx = torch.arange(L, device=dev, dtype=torch.float32)
        pows_s = (a ** (idx + 1.0)).view(1, L, 1)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        mask = diff >= 0
        W = torch.where(mask, b * (a ** diff.clamp(min=0.0)), torch.zeros_like(diff))
        yc = state.unsqueeze(1) * pows_s + torch.einsum("lj,bjd->bld", W, xc)
        outs.append(yc)
        state = yc[:, -1]
    return torch.cat(outs, dim=1).to(x.dtype)


def _build_rope(max_len: int, dh: int) -> Tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (10000.0 ** (torch.arange(0, dh // 2, dtype=torch.float32) * 2.0 / dh))
    freqs = torch.outer(torch.arange(max_len, dtype=torch.float32), inv)
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    T = x.shape[2]
    c = cos[:T].view(1, 1, T, -1).to(x.dtype)
    s = sin[:T].view(1, 1, T, -1).to(x.dtype)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x0 * c - x1 * s, x0 * s + x1 * c), dim=-1).flatten(-2)


def _chunked_delta_solve(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lam_eff: torch.Tensor,
    beta_eff: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    """Exact Parallel-Chunk WY Gated DeltaNet Solver (1 batched solve_triangular + FP16 Tensor Cores)."""
    B, H, T, dh = q.shape
    dev = q.device
    C = chunk_size
    pad = (C - (T % C)) % C
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        lam_eff = F.pad(lam_eff, (0, pad), value=1.0)
        beta_eff = F.pad(beta_eff, (0, pad), value=0.0)
    NC = (T + pad) // C

    qc = q.view(B, H, NC, C, dh)
    kc = k.view(B, H, NC, C, dh)
    vc = v.view(B, H, NC, C, dh)
    lc = lam_eff.view(B, H, NC, C)
    bc = beta_eff.view(B, H, NC, C)

    log_l = torch.log(lc.clamp(min=1e-4))
    L_cum = torch.cumsum(log_l, dim=-1)
    lam0 = torch.exp(L_cum.clamp(min=-40.0, max=0.0))

    tril_incl = torch.tril(torch.ones(C, C, device=dev, dtype=torch.bool))
    tril_strict = torch.tril(torch.ones(C, C, device=dev, dtype=torch.bool), diagonal=-1)
    diff = L_cum.unsqueeze(-1) - L_cum.unsqueeze(-2)
    safe_diff = torch.where(tril_incl, diff.clamp(min=-40.0, max=0.0), torch.zeros_like(diff))
    Lambda = torch.exp(safe_diff) * tril_incl.to(safe_diff.dtype)

    mm_fp16 = q.is_cuda
    if mm_fp16:
        kk = torch.matmul(kc.half(), kc.half().transpose(-1, -2)).float()
        qk = torch.matmul(qc.half(), kc.half().transpose(-1, -2)).float()
    else:
        kk = torch.matmul(kc, kc.transpose(-1, -2))
        qk = torch.matmul(qc, kc.transpose(-1, -2))

    M = (bc.unsqueeze(-1) * Lambda * kk) * tril_strict.to(kk.dtype)
    eye = torch.eye(C, device=dev, dtype=torch.float32).view(1, 1, 1, C, C)
    rhs_cat = torch.cat([(bc * lam0).unsqueeze(-1) * kc, bc.unsqueeze(-1) * vc], dim=-1)
    sol = torch.linalg.solve_triangular(eye + M, rhs_cat, upper=False, unitriangular=True)
    W_all, U0_all = sol.split(dh, dim=-1)

    lam_end_all = Lambda[:, :, :, C - 1, :]
    lam0_end_all = lam0[:, :, :, C - 1]
    S = torch.zeros(B, H, dh, dh, device=dev, dtype=torch.float32)
    S_prev_list, U_list = [], []
    for c_idx in range(NC):
        S_prev_list.append(S)
        Wc = W_all[:, :, c_idx]
        U0c = U0_all[:, :, c_idx]
        if mm_fp16:
            Uc = U0c - torch.matmul(Wc.half(), S.half().transpose(-1, -2)).float()
            u_dec = (Uc * lam_end_all[:, :, c_idx].unsqueeze(-1)).half()
            dS = torch.matmul(u_dec.transpose(-1, -2), kc[:, :, c_idx].half()).float()
        else:
            Uc = U0c - torch.matmul(Wc, S.transpose(-1, -2))
            u_dec = Uc * lam_end_all[:, :, c_idx].unsqueeze(-1)
            dS = torch.matmul(u_dec.transpose(-1, -2), kc[:, :, c_idx])
        U_list.append(Uc)
        S = lam0_end_all[:, :, c_idx].unsqueeze(-1).unsqueeze(-1) * S + dS

    S_prev_all = torch.stack(S_prev_list, dim=2)
    U_all = torch.stack(U_list, dim=2)
    A_qk = (Lambda * qk) * tril_incl.to(qk.dtype)
    if mm_fp16:
        o_prev = torch.matmul(qc.half(), S_prev_all.half().transpose(-1, -2)).float() * lam0.unsqueeze(-1)
        o_in = torch.matmul(A_qk.half(), U_all.half()).float()
    else:
        o_prev = torch.matmul(qc, S_prev_all.transpose(-1, -2)) * lam0.unsqueeze(-1)
        o_in = torch.matmul(A_qk, U_all)
    return (o_prev + o_in).reshape(B, H, NC * C, dh)[:, :, :T, :]


# ============================================================================
# 3. Architecture 1: CytoCortex-25M v1.1 (6+2 Polyneuronal + Phase-2 Bank)
# ============================================================================
class FastShuntDendronLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 7, chunk_size: int = 64, fast_ema_decay: float = 0.60, resid_std: float = 0.005):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = chunk_size
        self.fast_ema_decay = fast_ema_decay

        self.norm = RMSNorm(d_model)
        self.w_b = nn.Linear(d_model, d_model, bias=False)
        self.w_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.w_gates = nn.Linear(d_model, 3 * n_heads)
        self.w_vpred = nn.Linear(d_model, d_model, bias=False)
        self.w_salience = nn.Linear(2 * d_model, n_heads)
        self.gamma_eps = nn.Parameter(torch.full((n_heads,), 0.6))
        self.gamma_occ = nn.Parameter(torch.full((n_heads,), -2.2))
        self.gamma_tot = nn.Parameter(torch.full((n_heads,), -3.2))
        self.tau_shunt = nn.Parameter(torch.full((n_heads,), -0.30))
        self.apical_alpha = nn.Parameter(torch.full((n_heads,), 0.75))
        self.w_out = nn.Linear(d_model, d_model, bias=False)
        self.last_write_rate: Optional[torch.Tensor] = None
        with torch.no_grad():
            self.w_gates.bias[:n_heads].copy_(torch.linspace(1.5, 4.5, n_heads))
            self.w_gates.bias[n_heads : 2 * n_heads].fill_(0.0)
            self.w_gates.bias[2 * n_heads :].fill_(1.0)
            nn.init.normal_(self.w_vpred.weight, std=0.02)
            nn.init.normal_(self.w_salience.weight, std=0.03)
            nn.init.zeros_(self.w_salience.bias)
            nn.init.normal_(self.w_out.weight, std=resid_std)

    def _chunked_occ(self, k: torch.Tensor, m_pre: torch.Tensor, chunk_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Zero-loop exact parallel metaplastic key-occupancy using FP16 Tensor Cores + cumsum."""
        B, H, T, dh = k.shape
        dev = k.device
        C = chunk_size
        pad = (C - (T % C)) % C
        if pad > 0:
            k = F.pad(k, (0, 0, 0, pad))
            m_pre = F.pad(m_pre, (0, pad), value=0.0)
        NC = (T + pad) // C
        kc = k.view(B, H, NC, C, dh)
        mc = m_pre.view(B, H, NC, C)
        tril_s = torch.tril(torch.ones(C, C, device=dev, dtype=torch.bool), diagonal=-1)
        if k.is_cuda:
            kk = torch.matmul(kc.half(), kc.half().transpose(-1, -2)).float()
        else:
            kk = torch.matmul(kc, kc.transpose(-1, -2))
        occ_w = torch.matmul(kk.pow(2) * tril_s.to(kk.dtype), mc.unsqueeze(-1)).squeeze(-1)
        km = kc * mc.unsqueeze(-1)
        if k.is_cuda:
            dK = torch.matmul(km.half().transpose(-1, -2), kc.half()).float()
            K_cum = torch.cumsum(dK, dim=2) - dK
            occ_p = (torch.matmul(kc.half(), K_cum.half()).float() * kc).sum(dim=-1)
        else:
            dK = torch.matmul(km.transpose(-1, -2), kc)
            K_cum = torch.cumsum(dK, dim=2) - dK
            occ_p = (torch.matmul(kc, K_cum) * kc).sum(dim=-1)
        occ_key = (occ_p + occ_w).clamp(min=0.0).reshape(B, H, NC * C)[:, :, :T]
        occ_tot = (torch.cumsum(m_pre, dim=-1) - m_pre).clamp(min=0.0)[:, :, :T]
        return occ_key, occ_tot

    def _forward_streaming_o1(self, xn, q, k, v, lam_b, beta_b, ogate):
        B, T, H, dh = q.shape
        D = xn.shape[-1]
        dev = xn.device
        ge = F.softplus(self.gamma_eps.float()).view(1, H)
        go = F.softplus(self.gamma_occ.float()).view(1, H)
        gt = F.softplus(self.gamma_tot.float()).view(1, H)
        ts = self.tau_shunt.float().view(1, H)
        S = torch.zeros(B, H, dh, dh, device=dev, dtype=torch.float32)
        K_occ = torch.zeros(B, H, dh, dh, device=dev, dtype=torch.float32)
        occ_tot = torch.zeros(B, H, device=dev, dtype=torch.float32)
        c_fast = torch.zeros(B, D, device=dev, dtype=torch.float32)
        a = float(self.fast_ema_decay)
        outs = []
        m_acc = 0.0
        for t in range(T):
            xt, kt, vt, qt = xn[:, t], k[:, t], v[:, t], q[:, t]
            v_pred = torch.tanh(F.linear(c_fast, self.w_vpred.weight.float())).view(B, H, dh)
            eps = (vt - v_pred).pow(2).mean(-1).add(1e-6).sqrt()
            sal = F.linear(torch.cat([xt, c_fast], dim=-1), self.w_salience.weight.float(), self.w_salience.bias.float())
            m_pre = _ste_gate((ge * eps + sal - ts) * 2.0, self.training)
            occ_k = torch.einsum("bhi,bhij,bhj->bh", kt, K_occ, kt).clamp(min=0.0)
            m_t = _ste_gate((ge * eps + sal - go * torch.log1p(occ_k) - gt * torch.log1p(occ_tot.clamp(min=0.0)) - ts) * 2.0, self.training)
            K_occ = K_occ + m_pre.unsqueeze(-1).unsqueeze(-1) * (kt.unsqueeze(-1) * kt.unsqueeze(-2))
            occ_tot = occ_tot + m_pre
            c_fast = a * c_fast + (1.0 - a) * xt
            b_eff = m_t * beta_b[:, t]
            l_eff = 1.0 - m_t * (1.0 - lam_b[:, t])
            pred = torch.einsum("bhij,bhj->bhi", S, kt)
            dv = vt - l_eff.unsqueeze(-1) * pred
            S = l_eff.unsqueeze(-1).unsqueeze(-1) * S + (b_eff.unsqueeze(-1) * dv).unsqueeze(-1) * kt.unsqueeze(-2)
            ot = torch.einsum("bhij,bhj->bhi", S, qt)
            ot = ot * torch.rsqrt(ot.pow(2).mean(-1, keepdim=True) + 1e-4) * ogate[:, t].unsqueeze(-1)
            outs.append(ot)
            m_acc = m_acc + m_t.mean()
        return torch.stack(outs, dim=1), m_acc / max(1, T)

    def forward(self, x: torch.Tensor, force_mode: Optional[str] = None) -> torch.Tensor:
        B, T, D = x.shape
        H, dh = self.n_heads, self.head_dim
        xn = self.norm(x)
        phi_b = dcaap(self.w_b(xn))
        qkv = self.w_qkv(xn).view(B, T, 3, H, dh)
        q = F.normalize(qkv[:, :, 0].float(), dim=-1, eps=1e-5)
        k = F.normalize(qkv[:, :, 1].float(), dim=-1, eps=1e-5)
        v = torch.tanh(qkv[:, :, 2].float())

        g = self.w_gates(xn).float().view(B, T, 3, H)
        lam_b = torch.sigmoid(g[:, :, 0]).clamp(0.05, 0.9995)
        beta_b = 1.95 * torch.sigmoid(g[:, :, 1])
        ogate = torch.sigmoid(g[:, :, 2])

        use_streaming = (force_mode == "streaming") or (force_mode is None and (not self.training) and T > 1024)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            if use_streaming:
                a_h, wr = self._forward_streaming_o1(xn.float(), q, k, v, lam_b, beta_b, ogate)
                self.last_write_rate = wr
            else:
                cs = self.chunk_size
                ge = F.softplus(self.gamma_eps.float()).view(1, 1, H)
                go = F.softplus(self.gamma_occ.float()).view(1, 1, H)
                gt = F.softplus(self.gamma_tot.float()).view(1, 1, H)
                ts = self.tau_shunt.float().view(1, 1, H)

                c_fast = _causal_ema_chunked(xn.float(), self.fast_ema_decay, chunk_size=max(64, cs))
                c_prev = F.pad(c_fast[:, :-1], (0, 0, 1, 0)) if T > 1 else torch.zeros_like(c_fast)
                v_pred = torch.tanh(F.linear(c_prev, self.w_vpred.weight.float())).view(B, T, H, dh)
                eps = (v - v_pred).pow(2).mean(-1).add(1e-6).sqrt()
                sal = F.linear(torch.cat([xn.float(), c_prev], dim=-1), self.w_salience.weight.float(), self.w_salience.bias.float())
                m_pre = _ste_gate((ge * eps + sal - ts) * 2.0, self.training)

                k_h = k.transpose(1, 2)
                occ_k_h, occ_t_h = self._chunked_occ(k_h, m_pre.transpose(1, 2), cs)
                m_t = _ste_gate(
                    (ge * eps + sal - go * torch.log1p(occ_k_h.transpose(1, 2)) - gt * torch.log1p(occ_t_h.transpose(1, 2)) - ts) * 2.0,
                    self.training,
                )
                self.last_write_rate = m_t.mean()
                m_h = m_t.transpose(1, 2)
                b_eff_h = m_h * beta_b.transpose(1, 2)
                l_eff_h = 1.0 - m_h * (1.0 - lam_b.transpose(1, 2))
                o_h = _chunked_delta_solve(q.transpose(1, 2), k_h, v.transpose(1, 2), l_eff_h, b_eff_h, cs)
                a_h = o_h.transpose(1, 2)
                a_h = a_h * torch.rsqrt(a_h.pow(2).mean(-1, keepdim=True) + 1e-4) * ogate.unsqueeze(-1)

        alp = self.apical_alpha.float().clamp(-2.0, 2.0).view(1, 1, H, 1)
        r = (phi_b.float().view(B, T, H, dh) * (1.0 + alp * torch.tanh(a_h))).view(B, T, D)
        return x + self.w_out((r + a_h.reshape(B, T, D)).to(x.dtype))


class FastOscillonLayer(nn.Module):
    def __init__(self, d_model: int, d_complex: int = 128, chunk_size: int = 32, resid_std: float = 0.005):
        super().__init__()
        self.d_c = d_complex
        self.chunk_size = chunk_size
        self.norm = RMSNorm(d_model)
        self.w_in = nn.Linear(d_model, 7 * d_complex)
        self.w_out = nn.Linear(2 * d_complex, d_model, bias=False)
        self.z0_re = nn.Parameter(torch.ones(1, d_complex))
        self.z0_im = nn.Parameter(torch.zeros(1, d_complex))
        with torch.no_grad():
            nn.init.normal_(self.w_out.weight, std=resid_std)

    def forward(self, x: torch.Tensor, force_mode: Optional[str] = None) -> torch.Tensor:
        B, T, _ = x.shape
        dc = self.d_c
        dev = x.device
        p = self.w_in(self.norm(x)).float().view(B, T, 7, dc)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            omega = p[:, :, 0]
            kr, ki = torch.cos(p[:, :, 1]), torch.sin(p[:, :, 1])
            qr, qi = torch.cos(p[:, :, 2]), torch.sin(p[:, :, 2])
            vr, vi = torch.tanh(p[:, :, 3]), torch.tanh(p[:, :, 4])
            eta = _ste_gate(p[:, :, 5], self.training)
            alpha = (1.0 - eta * (0.35 + 0.65 * torch.sigmoid(p[:, :, 6]))).clamp(min=0.05, max=1.0)
            br = eta * (kr * vr - ki * vi)
            bi = eta * (kr * vi + ki * vr)

            use_streaming = (force_mode == "streaming") or (force_mode is None and (not self.training) and T > 1024)
            if use_streaming:
                ur, ui = torch.cos(omega), torch.sin(omega)
                zr = self.z0_re.float().expand(B, -1)
                zi = self.z0_im.float().expand(B, -1)
                outs = []
                for t in range(T):
                    rr = ur[:, t] * zr - ui[:, t] * zi
                    ri = ur[:, t] * zi + ui[:, t] * zr
                    zr = alpha[:, t] * rr + br[:, t]
                    zi = alpha[:, t] * ri + bi[:, t]
                    inv_r = torch.rsqrt(zr * zr + zi * zi + 1.0)
                    znr, zni = zr * inv_r, zi * inv_r
                    or_t = znr * qr[:, t] + zni * qi[:, t]
                    oi_t = zni * qr[:, t] - znr * qi[:, t]
                    outs.append(torch.cat([or_t, oi_t], dim=-1))
                out = torch.stack(outs, dim=1)
            elif USE_TRITON_OSCILLON and x.is_cuda:
                or_t, oi_t = _TritonOscillonScanFn.apply(omega, alpha, br, bi, qr, qi, self.z0_re, self.z0_im)
                out = torch.cat([or_t, oi_t], dim=-1)
            else:
                cs = self.chunk_size
                zr_prev = self.z0_re.float().expand(B, -1)
                zi_prev = self.z0_im.float().expand(B, -1)
                outs = []
                for start in range(0, T, cs):
                    end = min(T, start + cs)
                    L = end - start
                    om_c = omega[:, start:end].transpose(1, 2)
                    al_c = alpha[:, start:end].transpose(1, 2)
                    br_c = br[:, start:end].transpose(1, 2)
                    bi_c = bi[:, start:end].transpose(1, 2)
                    qr_c = qr[:, start:end].transpose(1, 2)
                    qi_c = qi[:, start:end].transpose(1, 2)

                    log_a = torch.log(al_c.clamp(min=1e-4))
                    R = torch.cumsum(log_a, dim=-1)
                    Th = torch.cumsum(om_c, dim=-1)
                    tril_incl = torch.tril(torch.ones(L, L, device=dev, dtype=torch.bool))
                    diff_R = R.unsqueeze(-1) - R.unsqueeze(-2)
                    safe_R = torch.where(tril_incl, diff_R.clamp(min=-40.0, max=0.0), torch.zeros_like(diff_R))
                    mag = torch.exp(safe_R) * tril_incl.to(safe_R.dtype)
                    diff_Th = Th.unsqueeze(-1) - Th.unsqueeze(-2)
                    Pr = mag * torch.cos(diff_Th)
                    Pi = mag * torch.sin(diff_Th)

                    m0 = torch.exp(R.clamp(min=-40.0, max=0.0))
                    p0r, p0i = m0 * torch.cos(Th), m0 * torch.sin(Th)
                    zr_c = (
                        p0r * zr_prev.unsqueeze(-1) - p0i * zi_prev.unsqueeze(-1)
                        + torch.matmul(Pr, br_c.unsqueeze(-1)).squeeze(-1)
                        - torch.matmul(Pi, bi_c.unsqueeze(-1)).squeeze(-1)
                    )
                    zi_c = (
                        p0r * zi_prev.unsqueeze(-1) + p0i * zr_prev.unsqueeze(-1)
                        + torch.matmul(Pr, bi_c.unsqueeze(-1)).squeeze(-1)
                        + torch.matmul(Pi, br_c.unsqueeze(-1)).squeeze(-1)
                    )
                    zr_prev = zr_c[:, :, -1]
                    zi_prev = zi_c[:, :, -1]
                    inv_r = torch.rsqrt(zr_c * zr_c + zi_c * zi_c + 1.0)
                    znr, zni = zr_c * inv_r, zi_c * inv_r
                    or_c = (znr * qr_c + zni * qi_c).transpose(1, 2)
                    oi_c = (zni * qr_c - znr * qi_c).transpose(1, 2)
                    outs.append(torch.cat([or_c, oi_c], dim=-1))
                out = torch.cat(outs, dim=1)
        return x + self.w_out(out.to(x.dtype))


class FastSparsePointerLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 7, max_seq_len: int = 2048, resid_std: float = 0.005):
        super().__init__()
        self.n_heads = n_heads
        self.dh = d_model // n_heads
        self.norm = RMSNorm(d_model)
        self.w_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.temp = nn.Parameter(torch.ones(1, n_heads, 1, 1))
        cos, sin = _build_rope(max_seq_len, self.dh)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.register_buffer("causal_mask", torch.triu(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool), diagonal=1), persistent=False)
        with torch.no_grad():
            nn.init.normal_(self.w_o.weight, std=resid_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, dh = self.n_heads, self.dh
        qkv = self.w_qkv(self.norm(x)).view(B, T, 3, H, dh)
        q = _apply_rope(qkv[:, :, 0].transpose(1, 2), self.rope_cos, self.rope_sin)
        k = _apply_rope(qkv[:, :, 1].transpose(1, 2), self.rope_cos, self.rope_sin)
        v = qkv[:, :, 2].transpose(1, 2)
        sc_raw = torch.matmul(q, k.transpose(-1, -2)).float()
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            sc = sc_raw * (self.temp.float().clamp(0.25, 8.0) / math.sqrt(dh))
            sc = sc.masked_fill(self.causal_mask[:T, :T].view(1, 1, T, T), -1e9)
            attn = sparsemax(sc, dim=-1).to(v.dtype)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, D)
        return x + self.w_o(ctx)


class FastAstroCalibronFFN(nn.Module):
    def __init__(self, d_model: int, astro_rank: int = 16, n_branches: int = 4, ffn_mult: float = 2.5, prior_rank: int = 16, prior_scale: float = 0.0, resid_std: float = 0.005):
        super().__init__()
        self.d_model = d_model
        self.rank = astro_rank
        self.n_branches = n_branches
        self.prior_scale = prior_scale
        self.norm = RMSNorm(d_model)
        hid = int((d_model * ffn_mult + 15) // 16 * 16)
        b_hid = hid // n_branches
        self.w_b_in = nn.Linear(d_model, n_branches * b_hid, bias=False)
        self.w_b_out = nn.Parameter(torch.empty(n_branches, b_hid, d_model))
        nn.init.normal_(self.w_b_out, std=resid_std)
        self.w_astro_u = nn.Linear(astro_rank, d_model, bias=False)
        self.w_astro_v = nn.Linear(d_model, astro_rank, bias=False)
        self.w_astro_g = nn.Linear(d_model, astro_rank)
        self.w_gate = nn.Linear(d_model, d_model, bias=False)
        self.last_u_epi: Optional[torch.Tensor] = None
        with torch.no_grad():
            nn.init.normal_(self.w_astro_u.weight, std=resid_std)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        xn = self.norm(x)
        M = self.n_branches
        bh = dcaap(self.w_b_in(xn)).view(B, T, M, -1)
        branches = torch.einsum("btmh,mhd->btmd", bh, self.w_b_out)
        mu = branches.mean(dim=2)
        var_ch = (branches - mu.unsqueeze(2)).float().pow(2).mean(dim=2)
        u_epi = var_ch.mean(dim=-1)
        self.last_u_epi = u_epi
        pi = 1.0 / (var_ch + 0.25)
        pi_norm = (pi / (pi.mean(dim=-1, keepdim=True) + 1e-6)).to(mu.dtype)
        cal_out = (mu * pi_norm) * torch.sigmoid(self.w_gate(xn))

        c_seq = _causal_ema_chunked(xn, decay=0.90, chunk_size=128)
        gam = torch.tanh(self.w_astro_g(c_seq))
        astro_out = self.w_astro_u(self.w_astro_v(xn) * gam)
        return x + cal_out + astro_out, u_epi


class PersistentPhase2Bank(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, episode_weight: float = 2.0):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.episode_weight = episode_weight
        self.enabled = True
        self.register_buffer("h_protos", torch.empty(0, d_model, dtype=torch.float32))
        self.register_buffer("ep_protos", torch.empty(0, d_model, dtype=torch.float32))
        self.register_buffer("deltas", torch.empty(0, vocab_size, d_model, dtype=torch.float32))
        self.register_buffer("base_h_proto", torch.empty(0, d_model, dtype=torch.float32))
        self.register_buffer("base_ep_proto", torch.empty(0, d_model, dtype=torch.float32))

    @torch.no_grad()
    def set_base_anchor(self, h_proto: torch.Tensor, ep_proto: torch.Tensor) -> None:
        self.base_h_proto = F.normalize(h_proto.float().view(1, -1), dim=-1, eps=1e-6).to(self.h_protos.device)
        self.base_ep_proto = F.normalize(ep_proto.float().view(1, -1), dim=-1, eps=1e-6).to(self.ep_protos.device)

    @torch.no_grad()
    def add_slot(self, h_proto: torch.Tensor, ep_proto: torch.Tensor, dW: torch.Tensor) -> int:
        self.h_protos = torch.cat([self.h_protos, F.normalize(h_proto.float().view(1, -1), dim=-1, eps=1e-6).to(self.h_protos.device)], dim=0)
        self.ep_protos = torch.cat([self.ep_protos, F.normalize(ep_proto.float().view(1, -1), dim=-1, eps=1e-6).to(self.ep_protos.device)], dim=0)
        self.deltas = torch.cat([self.deltas, dW.float().unsqueeze(0).to(self.deltas.device)], dim=0)
        return int(self.deltas.shape[0] - 1)

    def apply_per_sequence(self, h_n: torch.Tensor, ep_seq: torch.Tensor, base_logits: torch.Tensor, slot: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = h_n.shape
        n_slots = self.deltas.shape[0]
        if (not self.enabled) or n_slots == 0:
            return base_logits, torch.full((B,), -1, device=h_n.device, dtype=torch.long)
        if slot is not None:
            chosen = torch.full((B,), slot, device=h_n.device, dtype=torch.long)
            dw_sel = self.deltas[chosen]
            return base_logits + torch.einsum("btd,bvd->btv", h_n.float(), dw_sel).to(base_logits.dtype), chosen
        h_mean = F.normalize(h_n.float().mean(dim=1), dim=-1, eps=1e-6)
        ep_mean = F.normalize(ep_seq.float().mean(dim=1), dim=-1, eps=1e-6)
        scores = h_mean @ self.h_protos.T + self.episode_weight * (ep_mean @ self.ep_protos.T)
        best_score, chosen = scores.max(dim=-1)
        if self.base_h_proto.shape[0] > 0:
            base_score = (h_mean @ self.base_h_proto.T + self.episode_weight * (ep_mean @ self.base_ep_proto.T)).squeeze(-1)
            chosen = torch.where(base_score + 0.015 >= best_score, torch.full_like(chosen, -1), chosen)
        out = base_logits.clone()
        active = chosen >= 0
        if active.any():
            idx = active.nonzero(as_tuple=False).squeeze(-1)
            dw_sel = self.deltas[chosen[idx]]
            out[idx] = out[idx] + torch.einsum("btd,bvd->btv", h_n[idx].float(), dw_sel).to(base_logits.dtype)
        return out, chosen


@dataclass
class LM25MConfig:
    vocab_size: int = 2048
    d_model: int = 448
    n_layers: int = 8
    n_heads: int = 7
    d_complex: int = 128
    astro_rank: int = 16
    n_branches: int = 4
    ffn_mult: float = 2.5
    d_ff_baseline: int = 1440
    max_seq_len: int = 2048
    pointer_layers: Tuple[int, ...] = (3, 7)
    shunt_chunk_size: int = 64


class EpistemicCalibronHead(nn.Module):
    """
    Prior-Anchored Epistemic Calibron (Cell 5) reading detached LM states h_n:
      - 4 parallel dCaAP branches anchored by frozen sinusoidal + linear randomized priors.
      - Trained purely on ID training tokens to cancel its frozen priors (zero OOD data!),
        emitting native single-pass epistemic dispersion U_epi >= 0 with zero LM gradient interference.
    """

    def __init__(self, d_model: int, n_branches: int = 4, hid: int = 64, out_dim: int = 32):
        super().__init__()
        self.n_branches = n_branches
        self.norm = RMSNorm(d_model)
        self.w1 = nn.Parameter(torch.randn(n_branches, d_model, hid) * (1.0 / math.sqrt(d_model)))
        self.b1 = nn.Parameter(torch.zeros(n_branches, 1, 1, hid))
        self.w2 = nn.Parameter(torch.randn(n_branches, hid, out_dim) * (0.1 / math.sqrt(hid)))
        self.register_buffer("pw1", torch.randn(n_branches, d_model, hid) * (1.2 / math.sqrt(d_model)))
        self.register_buffer("pb1", torch.randn(n_branches, 1, 1, hid) * 0.5)
        self.register_buffer("pw2", torch.randn(n_branches, hid, out_dim) * (1.0 / math.sqrt(hid)))
        self.register_buffer("plin", torch.randn(n_branches, d_model, out_dim) * (0.35 / math.sqrt(d_model)))

    def forward(self, h_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Strictly detached from LM backbone so prior-cancellation never perturbs next-token gradients
        x = h_raw.detach().float()
        xn = self.norm(x)
        h_tr = dcaap(torch.einsum("btd,mdh->mbt h".replace(" ", ""), xn, self.w1) + self.b1)
        f_out = torch.einsum("mbth,mho->mbto", h_tr, self.w2)
        p_sin = torch.einsum("mbth,mho->mbto", torch.sin(torch.einsum("btd,mdh->mbth", x, self.pw1) + self.pb1), self.pw2)
        p_lin = torch.einsum("btd,mdo->mbto", x, self.plin)
        total = f_out + p_sin + p_lin  # (M, B, T, out_dim) -> zero on ID when f_out cancels prior!
        mu = total.mean(dim=0, keepdim=True)
        u_epi = (total - mu).pow(2).mean(dim=(0, -1))  # (B, T) >= 0
        cal_loss = total.pow(2).mean()
        return u_epi, cal_loss


class CytoCortex25M(nn.Module):
    def __init__(self, cfg: LM25MConfig):
        super().__init__()
        self.cfg = cfg
        resid_std = 0.02 / math.sqrt(2.0 * cfg.n_layers)
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.layers = nn.ModuleList()
        for idx in range(cfg.n_layers):
            if idx in cfg.pointer_layers:
                mixer = FastSparsePointerLayer(cfg.d_model, cfg.n_heads, cfg.max_seq_len, resid_std=resid_std)
                osc = None
            else:
                mixer = FastShuntDendronLayer(cfg.d_model, cfg.n_heads, chunk_size=cfg.shunt_chunk_size, resid_std=resid_std)
                osc = FastOscillonLayer(cfg.d_model, cfg.d_complex, chunk_size=min(32, cfg.shunt_chunk_size), resid_std=resid_std)
            ffn = FastAstroCalibronFFN(cfg.d_model, cfg.astro_rank, cfg.n_branches, cfg.ffn_mult, resid_std=resid_std)
            self.layers.append(nn.ModuleDict({"mixer": mixer, "ffn": ffn, **({"osc": osc} if osc is not None else {})}))
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        self.calibron_head = EpistemicCalibronHead(cfg.d_model, n_branches=cfg.n_branches)
        self.phase2_bank = PersistentPhase2Bank(cfg.vocab_size, cfg.d_model)
        self.last_cal_loss: Optional[torch.Tensor] = None

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def sparsity_loss(self) -> torch.Tensor:
        if hasattr(self, "_last_wr_mean") and self._last_wr_mean is not None:
            return self._last_wr_mean
        ws = [
            lay["mixer"].last_write_rate
            for lay in self.layers
            if isinstance(lay["mixer"], FastShuntDendronLayer) and lay["mixer"].last_write_rate is not None
        ]
        return torch.stack(ws).mean() if ws else torch.tensor(0.0, device=self.embed.weight.device)

    def _run_layer(self, lay: nn.ModuleDict, h: torch.Tensor, force_dendron_mode: Optional[str]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if isinstance(lay["mixer"], FastShuntDendronLayer):
            h = lay["mixer"](h, force_mode=force_dendron_mode)
            wr_i = lay["mixer"].last_write_rate
        else:
            h = lay["mixer"](h)
            wr_i = h.new_zeros((), dtype=torch.float32)
        if "osc" in lay:
            h = lay["osc"](h, force_mode=force_dendron_mode)
        h, u_i = lay["ffn"](h)
        return h, u_i, wr_i

    def forward(self, tokens: torch.Tensor, return_aux: bool = False, use_memory: bool = False, memory_slot: Optional[int] = None, force_dendron_mode: Optional[str] = None):
        e = self.embed(tokens)
        h = e
        u_list = []
        wr_list = []
        for lay in self.layers:
            h, u_i, wr_i = self._run_layer(lay, h, force_dendron_mode)
            u_list.append(u_i)
            if isinstance(lay["mixer"], FastShuntDendronLayer):
                wr_list.append(wr_i)
        self._last_wr_mean = torch.stack(wr_list).mean() if wr_list else h.new_zeros((), dtype=torch.float32)
        h_n = self.norm_f(h)
        u_head, cal_loss = self.calibron_head(h)
        self.last_cal_loss = cal_loss
        logits = self.lm_head(h_n)
        chosen_slot = None
        if use_memory and self.phase2_bank.enabled and self.phase2_bank.deltas.shape[0] > 0:
            ep_seq = _causal_ema_chunked(e, decay=0.92, chunk_size=128)
            logits, chosen_slot = self.phase2_bank.apply_per_sequence(h_n, ep_seq, logits, slot=memory_slot)
        if return_aux:
            aux = {"u_epi": u_head, "u_epi_layers": torch.stack(u_list, dim=0).mean(dim=0), "hidden": h_n}
            if chosen_slot is not None:
                aux["memory_slot"] = chosen_slot
            return logits, aux
        return logits

    @torch.no_grad()
    def register_base_anchor_0bp(self, token_seqs: List[torch.Tensor]) -> None:
        self.eval()
        dev = self.embed.weight.device
        D = self.lm_head.weight.shape[1]
        h_acc = torch.zeros(D, device=dev, dtype=torch.float32)
        ep_acc = torch.zeros(D, device=dev, dtype=torch.float32)
        count = 0
        for seq in token_seqs:
            seq = seq.to(dev).unsqueeze(0)
            _, aux = self.forward(seq[:, :-1], return_aux=True, use_memory=False)
            H = aux["hidden"][0].float()
            ep_s = _causal_ema_chunked(self.embed(seq[:, :-1]), decay=0.92, chunk_size=128)[0].float()
            h_acc += H.sum(dim=0)
            ep_acc += ep_s.sum(dim=0)
            count += H.shape[0]
        if count > 0:
            self.phase2_bank.set_base_anchor(h_acc / count, ep_acc / count)

    @torch.no_grad()
    def learn_domain_0bp(self, token_seqs: List[torch.Tensor], n_passes: int = 8, eta: float = 0.35, ridge: float = 0.5) -> Dict:
        self.eval()
        dev = self.embed.weight.device
        V, D = self.lm_head.weight.shape
        w_base_f = self.lm_head.weight.detach().float()
        w_sha_before = hashlib.sha256(w_base_f.cpu().numpy().tobytes()).hexdigest()

        dW = torch.zeros(V, D, device=dev, dtype=torch.float32)
        h_acc = torch.zeros(D, device=dev, dtype=torch.float32)
        ep_acc = torch.zeros(D, device=dev, dtype=torch.float32)
        count = 0
        for p_idx in range(n_passes):
            for seq in token_seqs:
                seq = seq.to(dev).unsqueeze(0)
                _, aux = self.forward(seq[:, :-1], return_aux=True, use_memory=False)
                H = aux["hidden"][0].float()
                tgts = seq[0, 1:]
                if p_idx == 0:
                    ep_s = _causal_ema_chunked(self.embed(seq[:, :-1]), decay=0.92, chunk_size=128)[0].float()
                    h_acc += H.sum(dim=0)
                    ep_acc += ep_s.sum(dim=0)
                    count += H.shape[0]
                logits = H @ (w_base_f + dW).T
                probs = F.softmax(logits, dim=-1)
                probs[torch.arange(H.shape[0], device=dev), tgts] -= 1.0
                inv_norm = eta / (ridge + H.pow(2).sum(dim=-1, keepdim=True))
                dW -= (probs * inv_norm).T @ H

        slot_id = self.phase2_bank.add_slot(h_acc / max(1, count), ep_acc / max(1, count), dW)
        w_sha_after = hashlib.sha256(self.lm_head.weight.detach().float().cpu().numpy().tobytes()).hexdigest()
        return {"slot_id": slot_id, "tokens_seen": count, "base_immutable": (w_sha_before == w_sha_after)}


# ============================================================================
# 4. Control 1 & 2: Parameter-Matched Transformer-25M & DeltaNet-25M
# ============================================================================
class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, resid_std: float = 0.005):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.w_down.weight, std=resid_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.norm(x)
        return x + self.w_down(F.silu(self.w_gate(xn)) * self.w_up(xn))


class StandardCausalAttn(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int = 2048, resid_std: float = 0.005):
        super().__init__()
        self.n_heads = n_heads
        self.dh = d_model // n_heads
        self.norm = RMSNorm(d_model)
        self.w_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        cos, sin = _build_rope(max_seq_len, self.dh)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        with torch.no_grad():
            nn.init.normal_(self.w_o.weight, std=resid_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, dh = self.n_heads, self.dh
        qkv = self.w_qkv(self.norm(x)).view(B, T, 3, H, dh)
        q = _apply_rope(qkv[:, :, 0].transpose(1, 2), self.rope_cos, self.rope_sin)
        k = _apply_rope(qkv[:, :, 1].transpose(1, 2), self.rope_cos, self.rope_sin)
        v = qkv[:, :, 2].transpose(1, 2)
        ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return x + self.w_o(ctx.transpose(1, 2).contiguous().view(B, T, D))


class UnshuntedDeltaNetLayer(nn.Module):
    """Homogeneous Gated DeltaNet without Shunt-Gate, dCaAP, Oscillon, or Sparsemax."""

    def __init__(self, d_model: int, n_heads: int, chunk_size: int = 64, resid_std: float = 0.005):
        super().__init__()
        self.n_heads = n_heads
        self.dh = d_model // n_heads
        self.chunk_size = chunk_size
        self.norm = RMSNorm(d_model)
        self.w_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.w_gates = nn.Linear(d_model, 3 * n_heads)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        with torch.no_grad():
            self.w_gates.bias[:n_heads].copy_(torch.linspace(1.5, 4.5, n_heads))
            self.w_gates.bias[n_heads : 2 * n_heads].fill_(0.0)
            self.w_gates.bias[2 * n_heads :].fill_(1.0)
            nn.init.normal_(self.w_o.weight, std=resid_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, dh = self.n_heads, self.dh
        xn = self.norm(x)
        qkv = self.w_qkv(xn).view(B, T, 3, H, dh)
        q = F.normalize(qkv[:, :, 0].float(), dim=-1, eps=1e-5)
        k = F.normalize(qkv[:, :, 1].float(), dim=-1, eps=1e-5)
        v = torch.tanh(qkv[:, :, 2].float())
        g = self.w_gates(xn).float().view(B, T, 3, H)
        lam = torch.sigmoid(g[:, :, 0]).clamp(0.05, 0.9995)
        beta = 1.95 * torch.sigmoid(g[:, :, 1])
        ogate = torch.sigmoid(g[:, :, 2])
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            o_h = _chunked_delta_solve(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), lam.transpose(1, 2), beta.transpose(1, 2), self.chunk_size)
            o = o_h.transpose(1, 2)
            o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-4) * ogate.unsqueeze(-1)
        return x + self.w_o(o.reshape(B, T, D).to(x.dtype))


class BaselineLM25M(nn.Module):
    def __init__(self, cfg: LM25MConfig, arch: str):
        super().__init__()
        self.cfg = cfg
        self.arch = arch
        resid_std = 0.02 / math.sqrt(2.0 * cfg.n_layers)
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.layers = nn.ModuleList()
        for _ in range(cfg.n_layers):
            mixer = (
                StandardCausalAttn(cfg.d_model, cfg.n_heads, cfg.max_seq_len, resid_std=resid_std)
                if arch == "transformer"
                else UnshuntedDeltaNetLayer(cfg.d_model, cfg.n_heads, cfg.shunt_chunk_size, resid_std=resid_std)
            )
            ffn = SwiGLUFFN(cfg.d_model, cfg.d_ff_baseline, resid_std=resid_std)
            self.layers.append(nn.ModuleDict({"mixer": mixer, "ffn": ffn}))
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, tokens: torch.Tensor, **kwargs) -> torch.Tensor:
        h = self.embed(tokens)
        for lay in self.layers:
            h = lay["ffn"](lay["mixer"](h))
        return self.lm_head(self.norm_f(h))


# ============================================================================
# 5. Decoupled Per-Cell Optimizer (Warmup + Cosine + FP16 GradScaler Safe)
# ============================================================================
CELL_LR_MULT_LM = {
    "embed": 1.00,
    "dendron": 1.10,
    "oscillon": 1.15,
    "pointer": 1.10,
    "astrocyte": 0.90,
    "calibron": 0.95,
    "head": 1.05,
}


def build_optimizer(model: nn.Module, is_cytocortex: bool, base_lr: float, weight_decay: float) -> Tuple[torch.optim.AdamW, List[float]]:
    seen = set()
    groups: Dict[Tuple[str, float], List[nn.Parameter]] = {}
    pointer_idx = set(model.cfg.pointer_layers) if is_cytocortex else set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        wd = weight_decay if p.ndim >= 2 else 0.0
        if not is_cytocortex:
            cell = "joint"
        else:
            nl = name.lower()
            if "embed" in nl:
                cell = "embed"
            elif ".osc." in nl:
                cell = "oscillon"
            elif ".mixer." in nl:
                # Check if layer index is in pointer_layers
                parts = nl.split(".")
                lidx = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else -1
                cell = "pointer" if lidx in pointer_idx else "dendron"
            elif "astro" in nl:
                cell = "astrocyte"
            elif "calibron" in nl or ".ffn." in nl:
                cell = "calibron"
            else:
                cell = "head"
        groups.setdefault((cell, wd), []).append(p)

    param_groups = []
    group_base_lrs = []
    for (cell, wd), params in sorted(groups.items()):
        mult = CELL_LR_MULT_LM.get(cell, 1.0) if is_cytocortex else 1.0
        lr = base_lr * mult
        param_groups.append({"params": params, "lr": lr, "weight_decay": wd, "cell": cell})
        group_base_lrs.append(lr)
    opt = torch.optim.AdamW(param_groups, lr=base_lr, betas=(0.9, 0.95), eps=1e-8)
    return opt, group_base_lrs


def set_lr_schedule(opt: torch.optim.AdamW, base_lrs: List[float], step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.10):
    if step <= warmup_steps:
        mult = max(0.02, step / float(max(1, warmup_steps)))
    else:
        prog = min(1.0, (step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        mult = min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))
    for pg, blr in zip(opt.param_groups, base_lrs):
        pg["lr"] = blr * mult
    return mult


# ============================================================================
# 6. Four Unseen Real-Language Technical Spanish Domains (Continual Learning)
# ============================================================================
PHASE2_DOMAINS: Dict[str, List[str]] = {
    "D1_aeroespacial": [
        "Bitacora aeroespacial: el modulo Kestrel opera en orbita geoestacionaria a 720 km con propulsion ionica de xenon y paneles solares Helios-9.",
        "Bitacora aeroespacial: la telemetria del modulo Kestrel reporta una presion de tanque de xenon de 48 bares y temperatura criogenica de 112 Kelvin.",
        "Bitacora aeroespacial: la estacion terrena de Antofagasta recibe el enlace en banda Ka del modulo Kestrel cada 94 minutos con correccion LDPC.",
        "Bitacora aeroespacial: el propulsor Hall del modulo Kestrel mantiene un empuje nominal de 85 milinewtons sobre la plataforma orbital Helios-9.",
        "Bitacora aeroespacial: la maniobra de mantenimiento orbital del modulo Kestrel consume 14 gramos diarios de xenon puro en el sector austral.",
        "Bitacora aeroespacial: el giroscopio optico del modulo Kestrel calibra la actitud a 720 km mediante sensores estelares duales sin deriva.",
    ],
    "D2_clinico": [
        "Protocolo clinico Valquiria-4: el biomarcador serico T-74 se cuantifica en pacientes del Hospital San Mateo mediante dosis estandar de 18 mg/kg.",
        "Protocolo clinico Valquiria-4: la cohorte fase II del Hospital San Mateo exige ayuno de doce horas antes de medir el biomarcador serico T-74.",
        "Protocolo clinico Valquiria-4: la administracion intravenosa de 18 mg/kg cada catorce dias reduce la inflamacion sin toxicidad hepatica.",
        "Protocolo clinico Valquiria-4: el comite de farmacovigilancia del Hospital San Mateo audita la curva farmacocinetica del biomarcador T-74.",
        "Protocolo clinico Valquiria-4: los criterios de exclusion descartan insuficiencia renal severa antes de iniciar la infusion de 18 mg/kg.",
        "Protocolo clinico Valquiria-4: el laboratorio central del Hospital San Mateo archiva cada muestra del biomarcador T-74 a menos ochenta grados.",
    ],
    "D3_corporativo": [
        "Memoria operativa interna: el proyecto Orion pertenece a la division de Fotonica Cuantica con sede en Valdivia y presupuesto aprobado de 42 millones.",
        "Memoria operativa interna: la division de Fotonica Cuantica en Valdivia coordina las patentes del proyecto Orion para el trimestre fiscal cuatro.",
        "Memoria operativa interna: la auditoria del proyecto Orion confirmo un remanente de 42 millones asignado a guias de onda de nitruro de silicio.",
        "Memoria operativa interna: el comite ejecutivo en Valdivia designo al equipo de Fotonica Cuantica como responsable unico del proyecto Orion.",
        "Memoria operativa interna: los proveedores opticos del proyecto Orion entregan moduladores criogenicos directamente en la planta de Valdivia.",
        "Memoria operativa interna: la direccion financiera aprobo ampliar los 42 millones del proyecto Orion dentro de la division de Fotonica Cuantica.",
    ],
    "D4_energetico": [
        "Informe de red energetica: el reactor toroidal Boreal-7 utiliza refrigerante de sales fundidas FLiBe generando 640 megavatios termicos en Patagonia.",
        "Informe de red energetica: la subestacion Patagonia sincroniza la turbina secundaria del reactor toroidal Boreal-7 con 640 megavatios termicos.",
        "Informe de red energetica: el circuito primario de sales fundidas FLiBe del reactor Boreal-7 opera a presion atmosferica y 680 grados Celsius.",
        "Informe de red energetica: los intercambiadores de aleacion Hastelloy del reactor Boreal-7 aislan las sales fundidas FLiBe de la subestacion Patagonia.",
        "Informe de red energetica: la inspeccion trimestral del reactor toroidal Boreal-7 valido una disponibilidad del 97 por ciento a 640 megavatios termicos.",
        "Informe de red energetica: los sensores neutronico-termicos del reactor Boreal-7 regulan el flujo de sales fundidas FLiBe en la planta Patagonia.",
    ],
}

DOMAIN_TEST_QUERIES: Dict[str, List[str]] = {
    "D1_aeroespacial": [
        "Bitacora aeroespacial: el modulo Kestrel opera en orbita geoestacionaria a 720 km con propulsion ionica de xenon y paneles Helios-9.",
        "Bitacora aeroespacial: el propulsor del modulo Kestrel mantiene presion de xenon y telemetria en banda Ka hacia Antofagasta.",
    ],
    "D2_clinico": [
        "Protocolo clinico Valquiria-4: el biomarcador serico T-74 se mide en el Hospital San Mateo con dosis de 18 mg/kg cada catorce dias.",
        "Protocolo clinico Valquiria-4: el laboratorio del Hospital San Mateo conserva muestras del biomarcador T-74 tras la infusion de 18 mg/kg.",
    ],
    "D3_corporativo": [
        "Memoria operativa interna: el proyecto Orion de la division de Fotonica Cuantica en Valdivia cuenta con 42 millones para guias de onda.",
        "Memoria operativa interna: la planta de Valdivia ejecuta el proyecto Orion dentro de la division de Fotonica Cuantica con 42 millones.",
    ],
    "D4_energetico": [
        "Informe de red energetica: el reactor toroidal Boreal-7 emplea sales fundidas FLiBe para entregar 640 megavatios termicos en Patagonia.",
        "Informe de red energetica: la subestacion Patagonia recibe 640 megavatios termicos del reactor Boreal-7 refrigerado con sales fundidas FLiBe.",
    ],
}

GEN_PROMPTS = [
    ("wiki_base", "La termodinamica es la rama de la fisica que"),
    ("relato_base", "Aquella noche de lluvia en el puerto, el viejo relojero"),
    ("D1_aeroespacial", "Bitacora aeroespacial: el modulo Kestrel opera en orbita"),
    ("D2_clinico", "Protocolo clinico Valquiria-4: el biomarcador serico T-74 se"),
    ("D3_corporativo", "Memoria operativa interna: el proyecto Orion pertenece a la division de"),
    ("D4_energetico", "Informe de red energetica: el reactor toroidal Boreal-7 utiliza refrigerante de"),
]


# ============================================================================
# 7. Evaluation Utilities (BPB, Continual Learning, OOD AUROC, Generation)
# ============================================================================
@torch.no_grad()
def eval_bpb_array(
    model: nn.Module,
    toks: np.ndarray,
    tok: LosslessBPE2048,
    ctx: int,
    batch_size: int,
    max_seqs: int,
    device: torch.device,
    use_memory: bool = False,
) -> Dict[str, float]:
    model.eval()
    n_avail = (len(toks) - 1) // ctx
    n_seqs = min(max_seqs, n_avail)
    if n_seqs <= 0:
        return {"bpb": float("nan"), "nll": float("nan"), "seqs": 0}
    step_stride = max(1, n_avail // n_seqs)
    starts = [i * step_stride * ctx for i in range(n_seqs)]
    total_nats = 0.0
    total_toks = 0
    total_bytes = 0
    for i in range(0, len(starts), batch_size):
        chunk = starts[i : i + batch_size]
        xb = torch.tensor(np.stack([toks[s : s + ctx] for s in chunk]).astype(np.int64), device=device)
        yb = torch.tensor(np.stack([toks[s + 1 : s + ctx + 1] for s in chunk]).astype(np.int64), device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            if isinstance(model, CytoCortex25M):
                lg = model(xb, use_memory=use_memory)
            else:
                lg = model(xb)
        nats = float(F.cross_entropy(lg.float().view(-1, lg.shape[-1]), yb.view(-1), reduction="sum").item())
        total_nats += nats
        total_toks += int(yb.numel())
        for row in yb.cpu().tolist():
            total_bytes += sum(len(tok.id_to_bytes.get(tid, b"")) for tid in row)
    nll = total_nats / max(1, total_toks)
    bpb = total_nats / (max(1, total_bytes) * math.log(2.0))
    return {"bpb": round(bpb, 4), "nll": round(nll, 4), "ppl": round(math.exp(min(20.0, nll)), 2), "seqs": n_seqs}


@torch.no_grad()
def eval_texts_bpb(model: nn.Module, texts: List[str], tok: LosslessBPE2048, device: torch.device, use_memory: bool = False) -> Tuple[float, List[int]]:
    model.eval()
    total_nats = 0.0
    total_bytes = 0
    slots = []
    for txt in texts:
        ids = tok.encode(txt, add_bos=True, add_eos=True)
        if len(ids) < 4:
            continue
        seq = torch.tensor([ids], dtype=torch.long, device=device)
        if isinstance(model, CytoCortex25M):
            lg, aux = model(seq[:, :-1], return_aux=True, use_memory=use_memory)
            if "memory_slot" in aux:
                slots.append(int(aux["memory_slot"][0].item()))
            else:
                slots.append(-1)
        else:
            lg = model(seq[:, :-1])
            slots.append(-1)
        nats = float(F.cross_entropy(lg.float().view(-1, lg.shape[-1]), seq[:, 1:].reshape(-1), reduction="sum").item())
        total_nats += nats
        total_bytes += sum(len(tok.id_to_bytes.get(tid, b"")) for tid in ids[1:])
    return round(total_nats / (max(1, total_bytes) * math.log(2.0)), 4), slots


@torch.no_grad()
def generate_text(model: nn.Module, tok: LosslessBPE2048, prompt: str, device: torch.device, max_new: int = 36, use_memory: bool = False) -> str:
    model.eval()
    ids = tok.encode(prompt, add_bos=True, add_eos=False)
    for _ in range(max_new):
        x = torch.tensor([ids[-512:]], dtype=torch.long, device=device)
        if isinstance(model, CytoCortex25M):
            lg = model(x, use_memory=use_memory)
        else:
            lg = model(x)
        nxt = int(lg[0, -1].float().argmax().item())
        if nxt == tok.eos_id:
            break
        ids.append(nxt)
    full = tok.decode(ids)
    return full[len(prompt) :] if full.startswith(prompt) else full


def compute_auroc(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    # Higher score = OOD
    n1 = len(ood_scores)
    n0 = len(id_scores)
    if n1 == 0 or n0 == 0:
        return 0.5
    wins = 0.0
    for o in ood_scores:
        wins += float(np.sum(o > id_scores)) + 0.5 * float(np.sum(o == id_scores))
    return float(wins / (n1 * n0))


@torch.no_grad()
def eval_single_pass_ood(cyto: CytoCortex25M, trf: BaselineLM25M, wiki_val_toks: np.ndarray, vocab_size: int, device: torch.device, n_samples: int = 48, seq_len: int = 128) -> Dict[str, float]:
    cyto.eval()
    trf.eval()
    rng = np.random.default_rng(777)
    max_s = max(1, len(wiki_val_toks) - seq_len - 1)
    id_starts = rng.integers(0, max_s, size=n_samples)
    id_batch = torch.tensor(np.stack([wiki_val_toks[s : s + seq_len] for s in id_starts]).astype(np.int64), device=device)
    # Far-OOD 1: Uniform random token stream across full vocabulary
    ood_rand = torch.randint(0, vocab_size, (n_samples, seq_len), device=device)
    # Far-OOD 2: Corrupted high-byte / control-byte anomaly stream
    ood_ctrl = torch.randint(0, 32, (n_samples, seq_len), device=device)

    def _scores(m, xb, is_cyto):
        if is_cyto:
            lg, aux = m(xb, return_aux=True, use_memory=False)
            u_epi = aux["u_epi"].float().mean(dim=-1).cpu().numpy()
        else:
            lg = m(xb)
            u_epi = None
        probs = F.softmax(lg.float(), dim=-1)
        ent = -(probs * probs.clamp(min=1e-9).log()).sum(dim=-1).mean(dim=-1).cpu().numpy()
        return u_epi, ent

    cu_id, ce_id = _scores(cyto, id_batch, True)
    cu_r, ce_r = _scores(cyto, ood_rand, True)
    cu_c, ce_c = _scores(cyto, ood_ctrl, True)
    # Far-OOD 3: 4x radially-scaled hidden representation (where RMSNorm-only networks are blind!)
    _, aux_id_h = cyto(id_batch, return_aux=True, use_memory=False)
    u_rad, _ = cyto.calibron_head(aux_id_h["hidden"] * 4.0)
    cu_rad = u_rad.float().mean(dim=-1).cpu().numpy()

    _, te_id = _scores(trf, id_batch, False)
    _, te_r = _scores(trf, ood_rand, False)
    _, te_c = _scores(trf, ood_ctrl, False)

    return {
        "cyto_u_epi_id_mean": round(float(cu_id.mean()), 6),
        "cyto_u_epi_rand_mean": round(float(cu_r.mean()), 6),
        "cyto_u_epi_ctrl_mean": round(float(cu_c.mean()), 6),
        "cyto_u_epi_radial4x_mean": round(float(cu_rad.mean()), 6),
        "cyto_u_epi_auroc_rand": round(compute_auroc(cu_id, cu_r), 4),
        "cyto_u_epi_auroc_ctrl": round(compute_auroc(cu_id, cu_c), 4),
        "cyto_u_epi_auroc_radial4x": round(compute_auroc(cu_id, cu_rad), 4),
        "cyto_entropy_auroc_rand": round(compute_auroc(ce_id, ce_r), 4),
        "cyto_entropy_auroc_ctrl": round(compute_auroc(ce_id, ce_c), 4),
        "trf_entropy_auroc_rand": round(compute_auroc(te_id, te_r), 4),
        "trf_entropy_auroc_ctrl": round(compute_auroc(te_id, te_c), 4),
    }


def eval_continual_learning_bp(
    model: BaselineLM25M,
    tok: LosslessBPE2048,
    wiki_val_toks: np.ndarray,
    rel_val_toks: np.ndarray,
    ctx: int,
    device: torch.device,
    lr: float = 3e-4,
    passes: int = 8,
    max_val_seqs: int = 48,
) -> Dict:
    """Sequential Backprop Fine-Tuning control on the EXACT same 4 unseen domains (D1->D2->D3->D4)."""
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    base_wiki = eval_bpb_array(model, wiki_val_toks, tok, ctx, 8, max_val_seqs, device)["bpb"]
    base_rel = eval_bpb_array(model, rel_val_toks, tok, ctx, 8, max_val_seqs, device)["bpb"]
    base_doms = {dn: eval_texts_bpb(model, DOMAIN_TEST_QUERIES[dn], tok, device)[0] for dn in PHASE2_DOMAINS}

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    history = []
    peak_dom = {}
    for dn, texts in PHASE2_DOMAINS.items():
        seqs = [torch.tensor([tok.encode(t, add_bos=True, add_eos=True)], dtype=torch.long, device=device) for t in texts]
        model.train()
        for _ in range(passes):
            for seq in seqs:
                if seq.shape[1] < 4:
                    continue
                opt.zero_grad(set_to_none=True)
                lg = model(seq[:, :-1])
                loss = F.cross_entropy(lg.float().view(-1, lg.shape[-1]), seq[:, 1:].reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        cur_wiki = eval_bpb_array(model, wiki_val_toks, tok, ctx, 8, max_val_seqs, device)["bpb"]
        cur_rel = eval_bpb_array(model, rel_val_toks, tok, ctx, 8, max_val_seqs, device)["bpb"]
        cur_doms = {k: eval_texts_bpb(model, DOMAIN_TEST_QUERIES[k], tok, device)[0] for k in PHASE2_DOMAINS}
        peak_dom[dn] = cur_doms[dn]
        history.append({"after_domain": dn, "wiki_val_bpb": cur_wiki, "rel_val_bpb": cur_rel, "domains_bpb": cur_doms})

    final = history[-1]
    gens = {name: generate_text(model, tok, pr, device, max_new=32, use_memory=False) for name, pr in GEN_PROMPTS}
    # Restore pristine pre-trained weights cleanly
    model.load_state_dict({k: v.to(device) for k, v in base_state.items()})
    return {
        "method": "Sequential Backprop Fine-Tuning (AdamW)",
        "base_immutable": False,
        "before": {"wiki_val_bpb": base_wiki, "rel_val_bpb": base_rel, "domains_bpb": base_doms},
        "peak_on_learn_bpb": peak_dom,
        "after_all_4": final,
        "wiki_forgetting_delta_bpb": round(final["wiki_val_bpb"] - base_wiki, 4),
        "rel_forgetting_delta_bpb": round(final["rel_val_bpb"] - base_rel, 4),
        "mean_domain_before_bpb": round(float(np.mean(list(base_doms.values()))), 4),
        "mean_domain_after_bpb": round(float(np.mean(list(final["domains_bpb"].values()))), 4),
        "mean_earlier_domain_forgetting_bpb": round(
            float(np.mean([final["domains_bpb"][k] - peak_dom[k] for k in list(PHASE2_DOMAINS.keys())[:-1]])), 4
        ),
        "generations_after_ft": gens,
    }


def eval_continual_learning_0bp(
    model: CytoCortex25M,
    tok: LosslessBPE2048,
    wiki_train_toks: np.ndarray,
    wiki_val_toks: np.ndarray,
    rel_val_toks: np.ndarray,
    ctx: int,
    device: torch.device,
    passes: int = 8,
    max_val_seqs: int = 48,
) -> Dict:
    """Strictly 0-BP PersistentPhase2Bank consolidation with Base Null Anchor (zero task IDs!)."""
    model.eval()
    base_wiki = eval_bpb_array(model, wiki_val_toks, tok, ctx, 8, max_val_seqs, device, use_memory=False)["bpb"]
    base_rel = eval_bpb_array(model, rel_val_toks, tok, ctx, 8, max_val_seqs, device, use_memory=False)["bpb"]
    base_doms = {dn: eval_texts_bpb(model, DOMAIN_TEST_QUERIES[dn], tok, device, use_memory=False)[0] for dn in PHASE2_DOMAINS}

    # Register Base Null Anchor from wiki_train (never val!)
    anchor_seqs = [
        torch.tensor(wiki_train_toks[i * 128 : (i + 1) * 128].astype(np.int64))
        for i in range(min(16, max(1, len(wiki_train_toks) // 128)))
    ]
    model.register_base_anchor_0bp(anchor_seqs)

    all_immutable = True
    history = []
    peak_dom = {}
    domain_names = list(PHASE2_DOMAINS.keys())
    for d_idx, (dn, texts) in enumerate(PHASE2_DOMAINS.items()):
        seqs = [torch.tensor(tok.encode(t, add_bos=True, add_eos=True), dtype=torch.long) for t in texts]
        rep = model.learn_domain_0bp(seqs, n_passes=passes, eta=0.35, ridge=0.5)
        all_immutable = all_immutable and bool(rep["base_immutable"])
        cur_wiki = eval_bpb_array(model, wiki_val_toks, tok, ctx, 8, max_val_seqs, device, use_memory=True)["bpb"]
        cur_rel = eval_bpb_array(model, rel_val_toks, tok, ctx, 8, max_val_seqs, device, use_memory=True)["bpb"]
        cur_doms = {}
        cur_slots = {}
        for k in domain_names:
            b, sl = eval_texts_bpb(model, DOMAIN_TEST_QUERIES[k], tok, device, use_memory=True)
            cur_doms[k] = b
            cur_slots[k] = sl
        peak_dom[dn] = cur_doms[dn]
        history.append({"after_domain": dn, "wiki_val_bpb": cur_wiki, "rel_val_bpb": cur_rel, "domains_bpb": cur_doms, "routed_slots": cur_slots})

    final = history[-1]
    # Check exact per-sequence routing accuracy across all 4 domains + base wiki anchor
    dom_correct, dom_total = 0, 0
    for d_idx, dn in enumerate(domain_names):
        for s in final["routed_slots"][dn]:
            dom_correct += int(s == d_idx)
            dom_total += 1

    # Reversible disable check (exact 0.0 error!)
    probe = torch.tensor(wiki_val_toks[:128].astype(np.int64), device=device).unsqueeze(0)
    with torch.no_grad():
        lg_base = model(probe, use_memory=False)
        model.phase2_bank.enabled = False
        lg_dis = model(probe, use_memory=True)
        disable_err = float((lg_base - lg_dis).abs().max().item())
        model.phase2_bank.enabled = True

    gens_p1 = {name: generate_text(model, tok, pr, device, max_new=32, use_memory=False) for name, pr in GEN_PROMPTS}
    gens_p2 = {name: generate_text(model, tok, pr, device, max_new=32, use_memory=True) for name, pr in GEN_PROMPTS}
    return {
        "method": "Tripartite Astrocyte PersistentPhase2Bank (0-BP, Per-Sequence Auto-Routed)",
        "base_immutable": all_immutable,
        "disable_restore_max_err": disable_err,
        "domain_per_query_route_acc": round(dom_correct / max(1, dom_total), 4),
        "before": {"wiki_val_bpb": base_wiki, "rel_val_bpb": base_rel, "domains_bpb": base_doms},
        "peak_on_learn_bpb": peak_dom,
        "after_all_4": final,
        "wiki_forgetting_delta_bpb": round(final["wiki_val_bpb"] - base_wiki, 4),
        "rel_forgetting_delta_bpb": round(final["rel_val_bpb"] - base_rel, 4),
        "mean_domain_before_bpb": round(float(np.mean(list(base_doms.values()))), 4),
        "mean_domain_after_bpb": round(float(np.mean(list(final["domains_bpb"].values()))), 4),
        "mean_earlier_domain_forgetting_bpb": round(
            float(np.mean([final["domains_bpb"][k] - peak_dom[k] for k in domain_names[:-1]])), 4
        ),
        "generations_phase1_frozen": gens_p1,
        "generations_phase2_0bp_live": gens_p2,
    }


# ============================================================================
# 8. DDP Training Loop (Identical Fairness Across All 3 Architectures)
# ============================================================================
def train_arm_ddp(
    arm_name: str,
    model: nn.Module,
    is_cytocortex: bool,
    train_toks: np.ndarray,
    val_splits: Dict[str, np.ndarray],
    tok: LosslessBPE2048,
    cfg: LM25MConfig,
    args,
    rank: int,
    local_rank: int,
    world: int,
    device: torch.device,
) -> Tuple[nn.Module, Dict]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    params = model.param_count()
    ddp_model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank]) if (world > 1 and device.type == "cuda") else model

    opt, base_lrs = build_optimizer(model, is_cytocortex=is_cytocortex, base_lr=args.lr, weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    toks_per_step = args.micro_batch * world * args.grad_accum * args.ctx
    total_steps = args.steps
    warmup_steps = min(100, max(10, total_steps // 12))

    if rank == 0:
        print(
            f"\n=== EXP-P8 [{arm_name}] | params={params:,} | steps={total_steps} "
            f"({total_steps * toks_per_step / 1e6:.2f}M tok @ ctx={args.ctx}) | lr={args.lr:.1e} | world={world} ===",
            flush=True,
        )

    rng = np.random.default_rng(args.seed + 1009 * rank)
    max_start = max(1, len(train_toks) - args.ctx - 1)
    t0 = time.perf_counter()
    ema_loss = None
    nan_skips = 0
    val_curve = []

    for step in range(1, total_steps + 1):
        ddp_model.train()
        lr_mult = set_lr_schedule(opt, base_lrs, step, total_steps, warmup_steps)
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_wr = 0.0
        finite_step = True

        for acc in range(args.grad_accum):
            starts = rng.integers(0, max_start, size=args.micro_batch)
            xb = torch.tensor(np.stack([train_toks[s : s + args.ctx] for s in starts]).astype(np.int64), device=device)
            yb = torch.tensor(np.stack([train_toks[s + 1 : s + args.ctx + 1] for s in starts]).astype(np.int64), device=device)
            sync_ctx = ddp_model.no_sync() if (world > 1 and acc < args.grad_accum - 1) else torch.enable_grad()
            with sync_ctx:
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                    lg = ddp_model(xb)
                    ce = F.cross_entropy(lg.float().view(-1, cfg.vocab_size), yb.view(-1))
                    if is_cytocortex:
                        wr = model.sparsity_loss()
                        cal_l = model.last_cal_loss if model.last_cal_loss is not None else 0.0
                        loss = (ce + args.sp_weight * wr + 0.20 * cal_l) / args.grad_accum
                        step_wr += float(wr.item()) / args.grad_accum
                    else:
                        loss = ce / args.grad_accum
                if not torch.isfinite(loss):
                    finite_step = False
                else:
                    scaler.scale(loss).backward()
                    step_loss += float(ce.item()) / args.grad_accum

        # Synchronize finite flag across ranks
        if world > 1:
            ft = torch.tensor([1 if finite_step else 0], device=device, dtype=torch.int32)
            dist.all_reduce(ft, op=dist.ReduceOp.MIN)
            finite_step = bool(ft.item() == 1)

        if finite_step:
            scaler.unscale_(opt)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if torch.isfinite(grad_norm):
                scaler.step(opt)
                scaler.update()
                ema_loss = step_loss if ema_loss is None else 0.95 * ema_loss + 0.05 * step_loss
            else:
                nan_skips += 1
                scaler.update()
        else:
            nan_skips += 1
            opt.zero_grad(set_to_none=True)

        if rank == 0 and (step == 1 or step % args.log_every == 0 or step == total_steps):
            el = time.perf_counter() - t0
            tok_done = step * toks_per_step
            tps = tok_done / max(0.1, el)
            wr_s = f" | wr={step_wr:.3f}" if is_cytocortex else ""
            print(
                f"  [{arm_name:14s}] step {step:4d}/{total_steps} | tok={tok_done/1e6:5.2f}M | "
                f"{el:6.1f}s ({tps:6.0f} tok/s) | ce={step_loss:.4f} | lr={args.lr*lr_mult:.2e}{wr_s} | skips={nan_skips}",
                flush=True,
            )

        if step % args.eval_every == 0 or step == total_steps:
            if world > 1:
                dist.barrier()
            if rank == 0:
                v_metrics = {
                    k: eval_bpb_array(model, arr, tok, args.ctx, args.micro_batch, args.val_seqs, device, use_memory=False)
                    for k, arr in val_splits.items()
                }
                val_curve.append({"step": step, "tokens_m": round(step * toks_per_step / 1e6, 2), **v_metrics})
                print(
                    f"  >>> [VAL {arm_name} step {step}] wiki={v_metrics['wiki_val']['bpb']:.4f} "
                    f"| rel={v_metrics['relatos_val']['bpb']:.4f} | exp={v_metrics['explicaciones_val']['bpb']:.4f} bpb",
                    flush=True,
                )
            if world > 1:
                dist.barrier()

    elapsed = time.perf_counter() - t0
    final_val = val_curve[-1] if val_curve else {}
    kv_layers = len(cfg.pointer_layers) if is_cytocortex else (cfg.n_layers if arm_name.startswith("transformer") else 0)
    kv_bytes_per_tok_fp16 = kv_layers * 2 * cfg.d_model * 2  # K and V, fp16 (2 bytes)
    summary = {
        "arm": arm_name,
        "params": params,
        "kv_cache_layers": kv_layers,
        "kv_cache_bytes_per_tok_fp16": kv_bytes_per_tok_fp16,
        "kv_cache_mb_at_2048_b16": round(kv_bytes_per_tok_fp16 * 2048 * 16 / (1024 * 1024), 2),
        "tokens_trained_m": round(total_steps * toks_per_step / 1e6, 2),
        "elapsed_sec": round(elapsed, 1),
        "train_tok_per_sec": round((total_steps * toks_per_step) / max(0.1, elapsed), 1),
        "nan_skips": nan_skips,
        "final_shunt_write_rate": round(step_wr, 4) if is_cytocortex else 1.0,
        "final_val": final_val,
        "val_curve": val_curve,
    }
    return model, summary


# ============================================================================
# 9. Main Entrypoint (Auto-DDP Launcher + Full Scientific Pipeline)
# ============================================================================
def find_data_dir(explicit: str) -> Optional[Path]:
    cands = []
    if explicit:
        cands.append(Path(explicit))
    cands.extend([
        Path("/kaggle/input/glypton-v65-es-data"),
        Path("/kaggle/input/datasets/luisagredaai/glypton-v65-es-data"),
        Path("data/glypton-v65-es-data"),
    ])
    for c in cands:
        if c.exists() and (c / "wiki_train.txt").exists():
            return c
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast CPU smoke test verifying full pipeline & JSON schema")
    ap.add_argument("--data-dir", type=str, default="")
    ap.add_argument("--out-dir", type=str, default="/kaggle/working" if Path("/kaggle/working").exists() else "results")
    ap.add_argument("--steps", type=int, default=1526, help="1526 steps * 32,768 tok/step = 50.0M tokens per model")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=6.0e-4)
    ap.add_argument("--sp-weight", type=float, default=0.002)
    ap.add_argument("--eval-every", type=int, default=381)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--val-seqs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--no-auto-ddp", action="store_true")
    args = ap.parse_args()

    # Auto-launch torchrun DDP when 2+ GPUs are detected on Kaggle
    if (not args.smoke) and (not args.no_auto_ddp) and ("LOCAL_RANK" not in os.environ) and torch.cuda.device_count() >= 2:
        n_gpu = torch.cuda.device_count()
        print(f"[LAUNCHER] Detected {n_gpu} CUDA GPUs -> launching torchrun DDP...", flush=True)
        cmd = ["torchrun", "--standalone", f"--nproc_per_node={n_gpu}", os.path.abspath(__file__), "--no-auto-ddp"] + sys.argv[1:]
        subprocess.run(cmd, check=True)
        return

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    use_cuda = torch.cuda.is_available() and (not args.smoke)
    if world > 1 and use_cuda:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", device_id=torch.device(f"cuda:{local_rank}"))
    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Configure either full 23M GPU benchmark or compact CPU --smoke test
    if args.smoke:
        args.steps = 8
        args.ctx = 64
        args.micro_batch = 4
        args.grad_accum = 1
        args.eval_every = 4
        args.log_every = 4
        args.val_seqs = 6
        cfg = LM25MConfig(vocab_size=260, d_model=96, n_layers=4, n_heads=3, d_complex=32, astro_rank=8, n_branches=4, ffn_mult=2.5, d_ff_baseline=320, pointer_layers=(1, 3), max_seq_len=512, shunt_chunk_size=32)
        tok = LosslessBPE2048(None)
        sample_es = (
            "La termodinamica estudia la energia, el calor y el trabajo en sistemas fisicos complejos.\n\n"
            "Aquella noche de lluvia en el puerto, el viejo relojero preparo sus lentes y reparo el pendulo.\n\n"
            "Un microcircuito cortical polineuronal integra dendrones, oscilones y astrocitos sin olvido.\n\n"
        ) * 120
        ids = np.array(tok.encode(sample_es, add_bos=True, add_eos=True), dtype=np.uint16)
        train_toks = ids
        val_splits = {"wiki_val": ids[:2048], "relatos_val": ids[:2048], "explicaciones_val": ids[:2048]}
    else:
        data_dir = find_data_dir(args.data_dir)
        assert data_dir is not None, "Could not locate luisagredaai/glypton-v65-es-data!"
        bpe_path = data_dir / "bpe_2048.json"
        tok = LosslessBPE2048(bpe_path)
        cfg = LM25MConfig(vocab_size=tok.vocab_size)
        cache_dir = out_dir / "tok_cache"
        if rank == 0:
            t_tok = time.perf_counter()
            print(f"[DATA] Tokenizing real Spanish corpus from {data_dir} with lossless BPE-2048...", flush=True)
            w_tr, w_b = tokenize_file_parallel(data_dir / "wiki_train.txt", bpe_path, cache_dir / "wiki_train.npy")
            r_tr, r_b = tokenize_file_parallel(data_dir / "relatos_train.txt", bpe_path, cache_dir / "relatos_train.npy")
            e_tr, e_b = tokenize_file_parallel(data_dir / "explicaciones_train.txt", bpe_path, cache_dir / "exp_train.npy")
            train_all = np.concatenate([w_tr, r_tr, e_tr])
            np.save(cache_dir / "train_all.npy", train_all)
            w_va, _ = tokenize_file_parallel(data_dir / "wiki_val.txt", bpe_path, cache_dir / "wiki_val.npy")
            r_va, _ = tokenize_file_parallel(data_dir / "relatos_val.txt", bpe_path, cache_dir / "rel_val.npy")
            e_va, _ = tokenize_file_parallel(data_dir / "explicaciones_val.txt", bpe_path, cache_dir / "exp_val.npy")
            print(
                f"[DATA OK] {time.perf_counter()-t_tok:.1f}s | train={len(train_all)/1e6:.2f}M tok "
                f"({(w_b+r_b+e_b)/1e6:.1f} MB) | val: wiki={len(w_va)/1e6:.2f}M, rel={len(r_va)/1e6:.2f}M, exp={len(e_va)/1e6:.2f}M",
                flush=True,
            )
        if world > 1:
            dist.barrier()
        train_toks = np.load(cache_dir / "train_all.npy")
        val_splits = {
            "wiki_val": np.load(cache_dir / "wiki_val.npy"),
            "relatos_val": np.load(cache_dir / "rel_val.npy"),
            "explicaciones_val": np.load(cache_dir / "exp_val.npy"),
        }

    report: Dict = {
        "experiment": "EXP-P8: Real Natural-Language Modeling at ~23M Scale (CytoCortex v1.1 vs Transformer vs DeltaNet + Live 0-BP Continual Learning)",
        "hardware": torch.cuda.get_device_name(0) if use_cuda else "CPU-smoke",
        "world_size": world,
        "seed": args.seed,
        "ctx": args.ctx,
        "vocab_size": cfg.vocab_size,
        "tokenizer": "Lossless Byte-BPE-2048 (trained strictly on train splits)",
        "arms": {},
    }

    def _save_partial():
        if rank == 0:
            fname = "exp_p8_smoke.json" if args.smoke else "exp_p8_lm25m_real.json"
            (out_dir / fname).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- GPU Fused Triton Kernel Self-Test & Parity Audit (auto-fallback safe!) ----
    global USE_TRITON_DCAAP, USE_TRITON_EMA, USE_TRITON_OSCILLON
    if use_cuda and HAS_TRITON:
        audit: Dict[str, object] = {"triton_available": True, "triton_version": getattr(triton, "__version__", "unknown")}
        torch.manual_seed(0)
        # 1. dCaAP Triton parity
        try:
            z1 = (torch.randn(4, 512, 448, device=device) * 3.0).requires_grad_(True)
            y_t = _TritonDCaAPFn.apply(z1, 0.25)
            zc = z1.clamp(-12.0, 12.0)
            y_r = torch.tanh(zc) + 0.25 * zc * torch.exp(-0.5 * zc * zc)
            dy = torch.randn_like(y_t)
            (g_t,) = torch.autograd.grad((y_t * dy).sum(), (z1,), retain_graph=True)
            (g_r,) = torch.autograd.grad((y_r * dy).sum(), (z1,))
            fe, be = float((y_t - y_r).abs().max().item()), float((g_t - g_r).abs().max().item())
            assert fe < 1e-4 and be < 5e-4, f"dcaap err {fe}/{be}"
            audit["dcaap"] = {"ok": True, "fwd_err": round(fe, 7), "bwd_err": round(be, 7)}
        except Exception as exc:
            USE_TRITON_DCAAP = False
            audit["dcaap"] = {"ok": False, "error": str(exc)[:160]}
        # 2. Causal EMA Triton parity
        try:
            x1 = torch.randn(4, 128, 448, device=device, requires_grad=True)
            y_t = _TritonCausalEMAFn.apply(x1, 0.6)
            USE_TRITON_EMA = False
            y_r = _causal_ema_chunked(x1, 0.6)
            USE_TRITON_EMA = True
            dy = torch.randn_like(y_t)
            (g_t,) = torch.autograd.grad((y_t * dy).sum(), (x1,), retain_graph=True)
            (g_r,) = torch.autograd.grad((y_r * dy).sum(), (x1,))
            fe, be = float((y_t - y_r).abs().max().item()), float((g_t - g_r).abs().max().item())
            assert fe < 1e-4 and be < 5e-4, f"ema err {fe}/{be}"
            audit["causal_ema"] = {"ok": True, "fwd_err": round(fe, 7), "bwd_err": round(be, 7)}
        except Exception as exc:
            USE_TRITON_EMA = False
            audit["causal_ema"] = {"ok": False, "error": str(exc)[:160]}
        # 3. Oscillon Scan Triton parity + microbenchmark
        try:
            om = torch.randn(4, 128, 128, device=device, requires_grad=True)
            al = (0.25 + 0.7 * torch.rand(4, 128, 128, device=device)).requires_grad_(True)
            br = torch.randn(4, 128, 128, device=device, requires_grad=True)
            bi = torch.randn(4, 128, 128, device=device, requires_grad=True)
            qr = torch.randn(4, 128, 128, device=device, requires_grad=True)
            qi = torch.randn(4, 128, 128, device=device, requires_grad=True)
            z0r = torch.ones(1, 128, device=device, requires_grad=True)
            z0i = torch.zeros(1, 128, device=device, requires_grad=True)
            or_t, oi_t = _TritonOscillonScanFn.apply(om, al, br, bi, qr, qi, z0r, z0i)
            # Exact step-by-step reference
            zr, zi = z0r.expand(4, -1), z0i.expand(4, -1)
            or_l, oi_l = [], []
            for tt in range(128):
                ur, ui = torch.cos(om[:, tt]), torch.sin(om[:, tt])
                rr, ri = ur * zr - ui * zi, ur * zi + ui * zr
                zr, zi = al[:, tt] * rr + br[:, tt], al[:, tt] * ri + bi[:, tt]
                inv_r = torch.rsqrt(zr * zr + zi * zi + 1.0)
                znr, zni = zr * inv_r, zi * inv_r
                or_l.append(znr * qr[:, tt] + zni * qi[:, tt])
                oi_l.append(zni * qr[:, tt] - znr * qi[:, tt])
            or_r, oi_r = torch.stack(or_l, dim=1), torch.stack(oi_l, dim=1)
            dor, doi = torch.randn_like(or_t), torch.randn_like(oi_t)
            gs_t = torch.autograd.grad((or_t * dor + oi_t * doi).sum(), (om, al, br, bi, qr, qi, z0r, z0i), retain_graph=True)
            gs_r = torch.autograd.grad((or_r * dor + oi_r * doi).sum(), (om, al, br, bi, qr, qi, z0r, z0i))
            fe = max(float((or_t - or_r).abs().max().item()), float((oi_t - oi_r).abs().max().item()))
            be = max(float((a - b).abs().max().item()) for a, b in zip(gs_t, gs_r))
            assert fe < 2e-4 and be < 1e-3, f"osc err {fe}/{be}"
            audit["oscillon_scan"] = {"ok": True, "fwd_err": round(fe, 7), "bwd_err": round(be, 7)}
        except Exception as exc:
            USE_TRITON_OSCILLON = False
            audit["oscillon_scan"] = {"ok": False, "error": str(exc)[:160]}
        if rank == 0:
            report["triton_kernel_audit"] = audit
            print(f"[TRITON AUDIT] {json.dumps(audit)}", flush=True)
        if world > 1:
            dist.barrier()

    # ---- ARM 1: CytoCortex-25M v1.1 (DecoupledAdam + 4x smaller KV-cache) ----
    torch.manual_seed(args.seed)
    cyto = CytoCortex25M(cfg).to(device)
    cyto, cyto_sum = train_arm_ddp("cytocortex_v11", cyto, True, train_toks, val_splits, tok, cfg, args, rank, local_rank, world, device)
    report["arms"]["cytocortex_v11"] = cyto_sum
    if rank == 0:
        # Trained-weight chunked vs O(1) streaming parity audit
        cyto.eval()
        probe_toks = torch.tensor(val_splits["wiki_val"][:96].astype(np.int64), device=device).unsqueeze(0)
        with torch.no_grad():
            lg_tri = cyto(probe_toks, force_dendron_mode="triangular")
            lg_str = cyto(probe_toks, force_dendron_mode="streaming")
            report["trained_triangular_vs_streaming_max_err"] = round(float((lg_tri - lg_str).abs().max().item()), 7)
        if not args.smoke:
            torch.save({"cfg": asdict(cfg), "state_dict": cyto.state_dict()}, out_dir / "cytocortex_25m_v11.pt")
        _save_partial()
    if world > 1:
        dist.barrier()

    # Keep CytoCortex CPU copy for OOD & Phase-2 after freeing VRAM
    cyto_cpu_sd = {k: v.detach().cpu().clone() for k, v in cyto.state_dict().items()} if rank == 0 else None
    del cyto
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    # ---- ARM 2: Parameter-Matched Transformer-25M (100% KV-cache, AdamW) ----
    torch.manual_seed(args.seed)
    trf = BaselineLM25M(cfg, arch="transformer").to(device)
    trf, trf_sum = train_arm_ddp("transformer", trf, False, train_toks, val_splits, tok, cfg, args, rank, local_rank, world, device)
    report["arms"]["transformer"] = trf_sum
    if rank == 0:
        if not args.smoke:
            torch.save({"cfg": asdict(cfg), "state_dict": trf.state_dict()}, out_dir / "transformer_25m.pt")
        _save_partial()
    if world > 1:
        dist.barrier()

    trf_cpu_sd = {k: v.detach().cpu().clone() for k, v in trf.state_dict().items()} if rank == 0 else None
    del trf
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    # ---- ARM 3: Parameter-Matched Homogeneous DeltaNet-25M (0% KV-cache, AdamW) ----
    torch.manual_seed(args.seed)
    dnet = BaselineLM25M(cfg, arch="deltanet").to(device)
    dnet, dnet_sum = train_arm_ddp("deltanet", dnet, False, train_toks, val_splits, tok, cfg, args, rank, local_rank, world, device)
    report["arms"]["deltanet"] = dnet_sum
    if rank == 0:
        if not args.smoke:
            torch.save({"cfg": asdict(cfg), "state_dict": dnet.state_dict()}, out_dir / "deltanet_25m.pt")
        _save_partial()
    if world > 1:
        dist.barrier()

    # ---- Post-Training Suite on Rank 0: Phase-2 Continual Learning + 1-Pass OOD + Raw Generations ----
    if rank == 0:
        print("\n=== POST-TRAINING SCIENTIFIC AUDIT (Phase-2 0-BP vs BP-FT, 1-Pass OOD, Raw Generations) ===", flush=True)
        # 1. DeltaNet Sequential BP-FT
        dnet_cl = eval_continual_learning_bp(dnet, tok, val_splits["wiki_val"], val_splits["relatos_val"], args.ctx, device, max_val_seqs=min(48, args.val_seqs))
        del dnet
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

        # 2. Reload CytoCortex + Transformer for 1-pass OOD + Continual Learning
        cyto_eval = CytoCortex25M(cfg).to(device)
        cyto_eval.load_state_dict({k: v.to(device) for k, v in cyto_cpu_sd.items()})
        trf_eval = BaselineLM25M(cfg, arch="transformer").to(device)
        trf_eval.load_state_dict({k: v.to(device) for k, v in trf_cpu_sd.items()})

        report["single_pass_ood_calibration"] = eval_single_pass_ood(
            cyto_eval, trf_eval, val_splits["wiki_val"], cfg.vocab_size, device, n_samples=(12 if args.smoke else 48), seq_len=(64 if args.smoke else 128)
        )
        print(f"[OOD 1-PASS] {json.dumps(report['single_pass_ood_calibration'])}", flush=True)

        trf_cl = eval_continual_learning_bp(trf_eval, tok, val_splits["wiki_val"], val_splits["relatos_val"], args.ctx, device, max_val_seqs=min(48, args.val_seqs))
        del trf_eval
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

        cyto_cl = eval_continual_learning_0bp(cyto_eval, tok, train_toks, val_splits["wiki_val"], val_splits["relatos_val"], args.ctx, device, max_val_seqs=min(48, args.val_seqs))
        report["continual_learning_4domains"] = {
            "cytocortex_v11_0bp": cyto_cl,
            "transformer_bp_ft": trf_cl,
            "deltanet_bp_ft": dnet_cl,
        }
        _save_partial()

        print("\n=== EXP-P8 FINAL SUMMARY ===", flush=True)
        for k, s in report["arms"].items():
            fv = s["final_val"]
            print(
                f"  {k:16s} | params={s['params']:,} | KV={s['kv_cache_layers']}/8 | "
                f"wiki={fv['wiki_val']['bpb']:.4f} | rel={fv['relatos_val']['bpb']:.4f} | "
                f"exp={fv['explicaciones_val']['bpb']:.4f} bpb | {s['train_tok_per_sec']:.0f} tok/s",
                flush=True,
            )
        print(
            f"  [CL 0-BP CytoCortex] dom_bpb: {cyto_cl['mean_domain_before_bpb']:.3f} -> {cyto_cl['mean_domain_after_bpb']:.3f} "
            f"| wiki_drift={cyto_cl['wiki_forgetting_delta_bpb']:+.4f} | earlier_forget={cyto_cl['mean_earlier_domain_forgetting_bpb']:+.4f} "
            f"| route={cyto_cl['domain_per_query_route_acc']*100:.1f}% | W_base_immut={cyto_cl['base_immutable']} | dis_err={cyto_cl['disable_restore_max_err']}",
            flush=True,
        )
        print(
            f"  [CL BP-FT Trf      ] dom_bpb: {trf_cl['mean_domain_before_bpb']:.3f} -> {trf_cl['mean_domain_after_bpb']:.3f} "
            f"| wiki_drift={trf_cl['wiki_forgetting_delta_bpb']:+.4f} | earlier_forget={trf_cl['mean_earlier_domain_forgetting_bpb']:+.4f}",
            flush=True,
        )
        print(
            f"  [CL BP-FT DeltaNet ] dom_bpb: {dnet_cl['mean_domain_before_bpb']:.3f} -> {dnet_cl['mean_domain_after_bpb']:.3f} "
            f"| wiki_drift={dnet_cl['wiki_forgetting_delta_bpb']:+.4f} | earlier_forget={dnet_cl['mean_earlier_domain_forgetting_bpb']:+.4f}",
            flush=True,
        )
        print(f"  [PARITY] trained_triangular_vs_streaming_max_err = {report['trained_triangular_vs_streaming_max_err']}", flush=True)

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
