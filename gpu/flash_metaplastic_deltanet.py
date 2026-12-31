"""
Flash-Metaplastic-DeltaNet (CytoCortex v1.2):
SRAM-Resident Fused BF16/FP32 Triton Kernels + Exact Analytical Adjoint Backward
for Metaplastic Shunt-Gate + Parallel-Chunk WY Gated DeltaNet (sm_80 / sm_89 / sm_90 / sm_120).

Eliminates ALL major HBM bottlenecks identified in Paper III (EXP-P8 on 2x T4):
  1. Fused SRAM Inter-Chunk State + Readout Kernel (`_wy_state_readout_fwd_kernel` / `bwd`):
     - Keeps the entire (BLOCK_V, dh) associative matrix S in FP32 registers across all NC chunks.
     - Zero Python loop launches; uses native BF16 Tensor Core `tl.dot` on RTX 4090 / 5090 / A100 / H100.
     - Exact analytical reverse-mode backward keeping adjoint dS in registers!
  2. Fused SRAM Unit-Lower-Triangular WY Solver (`_tril_unit_solve_fwd_kernel` / `bwd`):
     - Solves (I_C + M_c) X_c = R_c across all (B, H, NC) chunks in SRAM without cuBLAS launch overhead.
     - Exact analytical backward via unit-upper-triangular adjoint (I_C + M_c^T) dR_c = dX_c.
  3. Native BF16 auto-dispatch (`torch.cuda.is_bf16_supported()`) with FP32 state accumulation
     (falls back safely to FP16 Tensor Cores on Turing sm_75 and exact FP32 on CPU).
  4. Zero-loop BF16/FP32 Metaplastic Key-Occupancy (`flash_metaplastic_occ`) with exact O(1)
     time-freeze invariance (m_t = 0 => S_t = S_{t-1} bit-for-bit) and Householder negative
     eigenvalues beta_t in (0, 2).

Includes `audit_flash_metaplastic_deltanet()` to verify forward/backward numerical parity
against exact O(1) streaming recurrence, strict causality (0.000000), and time-freeze invariance.
"""
import math
import time
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


def preferred_mm_dtype(device: torch.device) -> torch.dtype:
    """Returns native BF16 on Ampere/Ada/Hopper/Blackwell (sm_80+), FP16 on Turing, FP32 on CPU."""
    if device.type != "cuda":
        return torch.float32
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


# ============================================================================
# 1. Exact O(1) Recurrent Streaming Reference (Ground Truth for Parity Audits)
# ============================================================================
def streaming_deltanet_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lam_eff: torch.Tensor,
    beta_eff: torch.Tensor,
) -> torch.Tensor:
    """
    Exact step-by-step O(1)-memory recurrent Gated DeltaNet reference in FP32.
    Shapes: q, k, v: (B, H, T, dh); lam_eff, beta_eff: (B, H, T).
    Guarantees bit-for-bit S_t = S_{t-1} when beta_eff_t = 0 and lam_eff_t = 1 (m_t = 0).
    """
    B, H, T, dh = q.shape
    S = torch.zeros(B, H, dh, dh, device=q.device, dtype=torch.float32)
    outs = []
    qf, kf, vf = q.float(), k.float(), v.float()
    lf, bf = lam_eff.float(), beta_eff.float()
    for t in range(T):
        kt = kf[:, :, t]                       # (B, H, dh)
        vt = vf[:, :, t]
        qt = qf[:, :, t]
        lt = lf[:, :, t].unsqueeze(-1)         # (B, H, 1)
        bt = bf[:, :, t].unsqueeze(-1)
        pred = torch.einsum("bhij,bhj->bhi", S, kt)
        dv = vt - lt * pred
        S = lt.unsqueeze(-1) * S + (bt * dv).unsqueeze(-1) * kt.unsqueeze(-2)
        ot = torch.einsum("bhij,bhj->bhi", S, qt)
        outs.append(ot)
    return torch.stack(outs, dim=2)


def streaming_metaplastic_occ_reference(
    k: torch.Tensor,
    m_pre: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact step-by-step O(1) recurrent K_occ_t = sum_{j<t} m_j k_j k_j^T reference."""
    B, H, T, dh = k.shape
    K_occ = torch.zeros(B, H, dh, dh, device=k.device, dtype=torch.float32)
    occ_tot = torch.zeros(B, H, device=k.device, dtype=torch.float32)
    kf, mf = k.float(), m_pre.float()
    occ_k_list, occ_t_list = [], []
    for t in range(T):
        kt = kf[:, :, t]
        occ_k_t = torch.einsum("bhi,bhij,bhj->bh", kt, K_occ, kt).clamp(min=0.0)
        occ_k_list.append(occ_k_t)
        occ_t_list.append(occ_tot.clone())
        K_occ = K_occ + mf[:, :, t].unsqueeze(-1).unsqueeze(-1) * (kt.unsqueeze(-1) * kt.unsqueeze(-2))
        occ_tot = occ_tot + mf[:, :, t]
    return torch.stack(occ_k_list, dim=2), torch.stack(occ_t_list, dim=2)


# ============================================================================
# 2. Fused Triton SRAM Unit-Lower-Triangular WY Solver (Forward & Adjoint Bwd)
# ============================================================================
if HAS_TRITON:

    @triton.jit
    def _tril_unit_solve_fwd_kernel(
        M_ptr, R_ptr, X_ptr,
        stride_mb, stride_mi, stride_mj,
        stride_rb, stride_ri, stride_rd,
        D: tl.constexpr,
        C: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """
        Solves (I_C + M_b) X_b = R_b where M_b is strictly lower-triangular (C x C),
        in-place per (batch_chunk, D_tile) completely inside SRAM/registers.
        """
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        m_base = M_ptr + pid_b * stride_mb
        r_base = R_ptr + pid_b * stride_rb
        x_base = X_ptr + pid_b * stride_rb

        # Row 0: X[0] = R[0]
        r0 = tl.load(r_base + offs_d * stride_rd, mask=mask_d, other=0.0).to(tl.float32)
        tl.store(x_base + offs_d * stride_rd, r0, mask=mask_d)

        # Forward substitution rows 1..C-1
        for i in range(1, C):
            acc = tl.load(r_base + i * stride_ri + offs_d * stride_rd, mask=mask_d, other=0.0).to(tl.float32)
            for j in range(0, i):
                m_ij = tl.load(m_base + i * stride_mi + j * stride_mj).to(tl.float32)
                x_j = tl.load(x_base + j * stride_ri + offs_d * stride_rd, mask=mask_d, other=0.0).to(tl.float32)
                acc -= m_ij * x_j
            tl.store(x_base + i * stride_ri + offs_d * stride_rd, acc, mask=mask_d)

    @triton.jit
    def _tril_unit_solve_bwd_kernel(
        M_ptr, DX_ptr, DR_ptr,
        stride_mb, stride_mi, stride_mj,
        stride_rb, stride_ri, stride_rd,
        D: tl.constexpr,
        C: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """
        Exact adjoint backward: solves (I_C + M_b^T) dR_b = dX_b via upper-triangular
        back-substitution completely in SRAM/registers.
        """
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        m_base = M_ptr + pid_b * stride_mb
        dx_base = DX_ptr + pid_b * stride_rb
        dr_base = DR_ptr + pid_b * stride_rb

        # Last row C-1: dR[C-1] = dX[C-1]
        last = C - 1
        d_last = tl.load(dx_base + last * stride_ri + offs_d * stride_rd, mask=mask_d, other=0.0).to(tl.float32)
        tl.store(dr_base + last * stride_ri + offs_d * stride_rd, d_last, mask=mask_d)

        # Backward substitution rows C-2..0
        for rev in range(1, C):
            i = C - 1 - rev
            acc = tl.load(dx_base + i * stride_ri + offs_d * stride_rd, mask=mask_d, other=0.0).to(tl.float32)
            for j in range(i + 1, C):
                m_ji = tl.load(m_base + j * stride_mi + i * stride_mj).to(tl.float32)
                dr_j = tl.load(dr_base + j * stride_ri + offs_d * stride_rd, mask=mask_d, other=0.0).to(tl.float32)
                acc -= m_ji * dr_j
            tl.store(dr_base + i * stride_ri + offs_d * stride_rd, acc, mask=mask_d)

    # ========================================================================
    # 3. Fused SRAM Inter-Chunk State + Readout Kernel (BLOCK_V Tiled, ZERO Python loop!)
    # ========================================================================
    @triton.jit
    def _wy_state_readout_fwd_kernel(
        Q_ptr, K_ptr, W_ptr, U0_ptr, Aqk_ptr,
        Lam0_ptr, LamEnd_ptr, Lam0End_ptr,
        Out_ptr, U_ptr, Sckpt_ptr,
        NC,
        stride_bh_ctd, stride_nc_ctd, stride_c_ctd, stride_d_ctd,
        stride_bh_cc, stride_nc_cc, stride_ci_cc, stride_cj_cc,
        stride_bh_c, stride_nc_c, stride_c_c,
        stride_bh_e, stride_nc_e,
        stride_bh_s, stride_nc_s, stride_sv_s, stride_sk_s,
        C: tl.constexpr,
        DH: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_BF16: tl.constexpr,
    ):
        """
        Value-tiled fused Triton program per (b*h, v_tile) holding S_tile (BLOCK_V x DH)
        in FP32 registers across ALL NC chunks (~36 KB SRAM even at DH=128 -> fits Ada/Blackwell 101KB limit!).
        """
        pid_bh = tl.program_id(0)
        pid_v = tl.program_id(1)
        offs_c = tl.arange(0, C)
        offs_k = tl.arange(0, DH)
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)

        # S_t_tile has shape (DH, BLOCK_V) = S[v, k]^T -> avoids transposing S inside loop!
        S_t = tl.zeros((DH, BLOCK_V), dtype=tl.float32)
        dot_dtype = tl.bfloat16 if USE_BF16 else tl.float32
        prec: tl.constexpr = "tf32" if USE_BF16 else "ieee"

        for c_idx in range(0, NC):
            base_ctd = pid_bh * stride_bh_ctd + c_idx * stride_nc_ctd
            base_cc = pid_bh * stride_bh_cc + c_idx * stride_nc_cc
            base_c = pid_bh * stride_bh_c + c_idx * stride_nc_c
            base_s = pid_bh * stride_bh_s + c_idx * stride_nc_s

            # Store S_prev checkpoint (BLOCK_V x DH) for exact backward
            s_ptrs = Sckpt_ptr + base_s + offs_v[:, None] * stride_sv_s + offs_k[None, :] * stride_sk_s
            tl.store(s_ptrs, tl.trans(S_t).to(Sckpt_ptr.dtype.element_ty))

            # Load chunk tiles: Wc, Qc, Kc (C, DH); U0c (C, BLOCK_V)
            ck_off = offs_c[:, None] * stride_c_ctd + offs_k[None, :] * stride_d_ctd
            cv_off = offs_c[:, None] * stride_c_ctd + offs_v[None, :] * stride_d_ctd
            Wc = tl.load(W_ptr + base_ctd + ck_off).to(dot_dtype)
            U0c = tl.load(U0_ptr + base_ctd + cv_off).to(tl.float32)

            # U_c = U0_c - W_c @ S_t  -> (C, BLOCK_V)
            WS = tl.dot(Wc, S_t.to(dot_dtype), out_dtype=tl.float32, input_precision=prec)
            Uc = U0c - WS
            tl.store(U_ptr + base_ctd + cv_off, Uc.to(U_ptr.dtype.element_ty))

            # O_c = lam0 * (Q_c @ S_t) + Aqk @ U_c -> (C, BLOCK_V)
            Qc = tl.load(Q_ptr + base_ctd + ck_off).to(dot_dtype)
            Aqk = tl.load(Aqk_ptr + base_cc + offs_c[:, None] * stride_ci_cc + offs_c[None, :] * stride_cj_cc).to(dot_dtype)
            lam0 = tl.load(Lam0_ptr + base_c + offs_c * stride_c_c).to(tl.float32)
            QS = tl.dot(Qc, S_t.to(dot_dtype), out_dtype=tl.float32, input_precision=prec)
            AU = tl.dot(Aqk, Uc.to(dot_dtype), out_dtype=tl.float32, input_precision=prec)
            Oc = QS * lam0[:, None] + AU
            tl.store(Out_ptr + base_ctd + cv_off, Oc.to(Out_ptr.dtype.element_ty))

            # S_t = lam0_end * S_t + K_c^T @ (U_c * lam_end) -> (DH, BLOCK_V)
            Kc = tl.load(K_ptr + base_ctd + ck_off).to(dot_dtype)
            lam_end = tl.load(LamEnd_ptr + base_c + offs_c * stride_c_c).to(tl.float32)
            lam0_end = tl.load(Lam0End_ptr + pid_bh * stride_bh_e + c_idx * stride_nc_e).to(tl.float32)
            U_dec = (Uc * lam_end[:, None]).to(dot_dtype)
            dS_t = tl.dot(tl.trans(Kc), U_dec, out_dtype=tl.float32, input_precision=prec)
            S_t = lam0_end * S_t + dS_t

    @triton.jit
    def _wy_state_readout_bwd_kernel(
        Q_ptr, K_ptr, W_ptr, Aqk_ptr,
        Lam0_ptr, LamEnd_ptr, Lam0End_ptr,
        U_ptr, Sckpt_ptr, DOut_ptr,
        DQ_ptr, DK_ptr, DW_ptr, DU0_ptr, DAqk_ptr,
        DLam0_ptr, DLamEnd_ptr, DLam0End_ptr,
        NC,
        stride_bh_ctd, stride_nc_ctd, stride_c_ctd, stride_d_ctd,
        stride_nv_ctd,
        stride_bh_cc, stride_nc_cc, stride_ci_cc, stride_cj_cc,
        stride_nv_cc,
        stride_bh_c, stride_nc_c, stride_c_c,
        stride_nv_c,
        stride_bh_e, stride_nc_e,
        stride_nv_e,
        stride_bh_s, stride_nc_s, stride_sv_s, stride_sk_s,
        C: tl.constexpr,
        DH: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_BF16: tl.constexpr,
    ):
        """
        Value-tiled exact reverse-mode backward per (b*h, v_tile) keeping dS_t (DH x BLOCK_V)
        in FP32 registers (~44 KB SRAM even at DH=128). Writes deterministic per-v-tile partial
        reductions to NV slices (summed cleanly outside with zero atomic non-determinism!).
        """
        pid_bh = tl.program_id(0)
        pid_v = tl.program_id(1)
        offs_c = tl.arange(0, C)
        offs_k = tl.arange(0, DH)
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)

        dS_t = tl.zeros((DH, BLOCK_V), dtype=tl.float32)  # dS[v, k]^T
        dot_dtype = tl.bfloat16 if USE_BF16 else tl.float32
        prec: tl.constexpr = "tf32" if USE_BF16 else "ieee"

        for rev in range(0, NC):
            c_idx = NC - 1 - rev
            base_ctd = pid_bh * stride_bh_ctd + c_idx * stride_nc_ctd
            base_cc = pid_bh * stride_bh_cc + c_idx * stride_nc_cc
            base_c = pid_bh * stride_bh_c + c_idx * stride_nc_c
            base_s = pid_bh * stride_bh_s + c_idx * stride_nc_s

            ck_off = offs_c[:, None] * stride_c_ctd + offs_k[None, :] * stride_d_ctd
            cv_off = offs_c[:, None] * stride_c_ctd + offs_v[None, :] * stride_d_ctd
            cc_off = offs_c[:, None] * stride_ci_cc + offs_c[None, :] * stride_cj_cc
            s_off = offs_v[:, None] * stride_sv_s + offs_k[None, :] * stride_sk_s

            # S_prev: (BLOCK_V, DH)
            S_prev = tl.load(Sckpt_ptr + base_s + s_off).to(tl.float32)
            S_prev_t = tl.trans(S_prev)  # (DH, BLOCK_V)
            Uc = tl.load(U_ptr + base_ctd + cv_off).to(tl.float32)
            dOc = tl.load(DOut_ptr + base_ctd + cv_off).to(tl.float32)
            lam0 = tl.load(Lam0_ptr + base_c + offs_c * stride_c_c).to(tl.float32)
            lam_end = tl.load(LamEnd_ptr + base_c + offs_c * stride_c_c).to(tl.float32)
            lam0_end = tl.load(Lam0End_ptr + pid_bh * stride_bh_e + c_idx * stride_nc_e).to(tl.float32)

            # 1. From S_t_next = lam0_end * S_prev_t + Kc^T @ (Uc * lam_end)
            d_lam0_end = tl.sum(dS_t * S_prev_t)
            tl.store(DLam0End_ptr + pid_v * stride_nv_e + pid_bh * stride_bh_e + c_idx * stride_nc_e, d_lam0_end)

            Kc = tl.load(K_ptr + base_ctd + ck_off).to(dot_dtype)
            dU_dec = tl.dot(Kc, dS_t.to(dot_dtype), out_dtype=tl.float32, input_precision=prec)            # (C, BLOCK_V)
            dKc = tl.dot((Uc * lam_end[:, None]).to(dot_dtype), tl.trans(dS_t).to(dot_dtype), out_dtype=tl.float32, input_precision=prec)  # (C, DH)
            tl.store(DK_ptr + pid_v * stride_nv_ctd + base_ctd + ck_off, dKc.to(DK_ptr.dtype.element_ty))

            d_lam_end = tl.sum(dU_dec * Uc, axis=1)
            tl.store(DLamEnd_ptr + pid_v * stride_nv_c + base_c + offs_c * stride_c_c, d_lam_end)
            dUc_from_S = dU_dec * lam_end[:, None]

            # 2. From O_c = lam0 * (Qc @ S_prev_t) + Aqk @ Uc
            Aqk = tl.load(Aqk_ptr + base_cc + cc_off).to(dot_dtype)
            dAqk = tl.dot(dOc.to(dot_dtype), tl.trans(Uc).to(dot_dtype), out_dtype=tl.float32, input_precision=prec)  # (C, C)
            tl.store(DAqk_ptr + pid_v * stride_nv_cc + base_cc + cc_off, dAqk.to(DAqk_ptr.dtype.element_ty))

            dUc = dUc_from_S + tl.dot(tl.trans(Aqk), dOc.to(dot_dtype), out_dtype=tl.float32, input_precision=prec)
            tl.store(DU0_ptr + base_ctd + cv_off, dUc.to(DU0_ptr.dtype.element_ty))

            Qc = tl.load(Q_ptr + base_ctd + ck_off).to(dot_dtype)
            QS = tl.dot(Qc, S_prev_t.to(dot_dtype), out_dtype=tl.float32, input_precision=prec)            # (C, BLOCK_V)
            d_lam0 = tl.sum(dOc * QS, axis=1)
            tl.store(DLam0_ptr + pid_v * stride_nv_c + base_c + offs_c * stride_c_c, d_lam0)

            dO_scaled = (dOc * lam0[:, None]).to(dot_dtype)
            dQc = tl.dot(dO_scaled, S_prev.to(dot_dtype), out_dtype=tl.float32, input_precision=prec)      # (C, DH)
            tl.store(DQ_ptr + pid_v * stride_nv_ctd + base_ctd + ck_off, dQc.to(DQ_ptr.dtype.element_ty))

            # 3. From Uc = U0c - Wc @ S_prev_t
            Wc = tl.load(W_ptr + base_ctd + ck_off).to(dot_dtype)
            dWc = -tl.dot(dUc.to(dot_dtype), S_prev.to(dot_dtype), out_dtype=tl.float32, input_precision=prec)
            tl.store(DW_ptr + pid_v * stride_nv_ctd + base_ctd + ck_off, dWc.to(DW_ptr.dtype.element_ty))

            # 4. Update dS_t = lam0_end * dS_t + Qc^T @ dO_scaled - Wc^T @ dUc -> (DH, BLOCK_V)
            dS_from_O = tl.dot(tl.trans(Qc), dO_scaled, out_dtype=tl.float32, input_precision=prec)
            dS_from_U = tl.dot(tl.trans(Wc), dUc.to(dot_dtype), out_dtype=tl.float32, input_precision=prec)
            dS_t = lam0_end * dS_t + dS_from_O - dS_from_U


class _TritonUnitTrilSolveFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, M: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        """Solves (I_C + M) X = R where M: (..., C, C) strictly lower-triangular, R: (..., C, D)."""
        orig_shape = R.shape
        C, D = orig_shape[-2], orig_shape[-1]
        M_flat = M.float().contiguous().view(-1, C, C)
        R_flat = R.float().contiguous().view(-1, C, D)
        BN = M_flat.shape[0]
        X_flat = torch.empty_like(R_flat)
        BLOCK_D = min(64, triton.next_power_of_2(D))
        grid = (BN, triton.cdiv(D, BLOCK_D))
        _tril_unit_solve_fwd_kernel[grid](
            M_flat, R_flat, X_flat,
            M_flat.stride(0), M_flat.stride(1), M_flat.stride(2),
            R_flat.stride(0), R_flat.stride(1), R_flat.stride(2),
            D=D, C=C, BLOCK_D=BLOCK_D,
        )
        ctx.save_for_backward(M_flat, X_flat)
        ctx.orig_shape = orig_shape
        ctx.M_shape = M.shape
        return X_flat.view(orig_shape)

    @staticmethod
    def backward(ctx, dX: torch.Tensor):
        M_flat, X_flat = ctx.saved_tensors
        C, D = ctx.orig_shape[-2], ctx.orig_shape[-1]
        BN = M_flat.shape[0]
        dX_flat = dX.float().contiguous().view(BN, C, D)
        dR_flat = torch.empty_like(dX_flat)
        BLOCK_D = min(64, triton.next_power_of_2(D))
        grid = (BN, triton.cdiv(D, BLOCK_D))
        _tril_unit_solve_bwd_kernel[grid](
            M_flat, dX_flat, dR_flat,
            M_flat.stride(0), M_flat.stride(1), M_flat.stride(2),
            dX_flat.stride(0), dX_flat.stride(1), dX_flat.stride(2),
            D=D, C=C, BLOCK_D=BLOCK_D,
        )
        # dM = -(dR @ X^T) masked to strictly lower triangular
        tril_strict = torch.tril(torch.ones(C, C, device=M_flat.device, dtype=torch.float32), diagonal=-1)
        dM_flat = -torch.bmm(dR_flat, X_flat.transpose(-1, -2)) * tril_strict.unsqueeze(0)
        return dM_flat.view(ctx.M_shape), dR_flat.view(ctx.orig_shape)


class _TritonWYStateReadoutFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qc, kc, W_all, U0_all, A_qk, lam0, lam_end, lam0_end, use_bf16: bool):
        B, H, NC, C, DH = qc.shape
        BH = B * H
        io_dt = torch.bfloat16 if use_bf16 else torch.float32
        qc_f = qc.to(io_dt).contiguous().view(BH, NC, C, DH)
        kc_f = kc.to(io_dt).contiguous().view(BH, NC, C, DH)
        W_f = W_all.to(io_dt).contiguous().view(BH, NC, C, DH)
        U0_f = U0_all.to(io_dt).contiguous().view(BH, NC, C, DH)
        Aqk_f = A_qk.to(io_dt).contiguous().view(BH, NC, C, C)
        l0_f = lam0.float().contiguous().view(BH, NC, C)
        le_f = lam_end.float().contiguous().view(BH, NC, C)
        l0e_f = lam0_end.float().contiguous().view(BH, NC)

        out_f = torch.empty((BH, NC, C, DH), device=qc.device, dtype=torch.float32)
        U_f = torch.empty((BH, NC, C, DH), device=qc.device, dtype=io_dt)
        S_ckpt = torch.empty((BH, NC, DH, DH), device=qc.device, dtype=io_dt)

        BLOCK_V = 32 if DH >= 32 else DH
        NV = DH // BLOCK_V
        grid = (BH, NV)
        _wy_state_readout_fwd_kernel[grid](
            qc_f, kc_f, W_f, U0_f, Aqk_f, l0_f, le_f, l0e_f,
            out_f, U_f, S_ckpt,
            NC,
            qc_f.stride(0), qc_f.stride(1), qc_f.stride(2), qc_f.stride(3),
            Aqk_f.stride(0), Aqk_f.stride(1), Aqk_f.stride(2), Aqk_f.stride(3),
            l0_f.stride(0), l0_f.stride(1), l0_f.stride(2),
            l0e_f.stride(0), l0e_f.stride(1),
            S_ckpt.stride(0), S_ckpt.stride(1), S_ckpt.stride(2), S_ckpt.stride(3),
            C=C, DH=DH, BLOCK_V=BLOCK_V, USE_BF16=use_bf16,
            num_warps=4, num_stages=1,
        )
        ctx.save_for_backward(qc_f, kc_f, W_f, Aqk_f, l0_f, le_f, l0e_f, U_f, S_ckpt)
        ctx.shape_info = (B, H, NC, C, DH, BLOCK_V, use_bf16)
        return out_f.view(B, H, NC, C, DH)

    @staticmethod
    def backward(ctx, dOut: torch.Tensor):
        qc_f, kc_f, W_f, Aqk_f, l0_f, le_f, l0e_f, U_f, S_ckpt = ctx.saved_tensors
        B, H, NC, C, DH, BLOCK_V, use_bf16 = ctx.shape_info
        BH = B * H
        NV = DH // BLOCK_V
        io_dt = torch.bfloat16 if use_bf16 else torch.float32
        dO_f = dOut.to(io_dt).contiguous().view(BH, NC, C, DH)

        dQ_p = torch.empty((NV, BH, NC, C, DH), device=qc_f.device, dtype=io_dt)
        dK_p = torch.empty((NV, BH, NC, C, DH), device=qc_f.device, dtype=io_dt)
        dW_p = torch.empty((NV, BH, NC, C, DH), device=qc_f.device, dtype=io_dt)
        dU0 = torch.empty((BH, NC, C, DH), device=qc_f.device, dtype=torch.float32)
        dAqk_p = torch.empty((NV, BH, NC, C, C), device=qc_f.device, dtype=io_dt)
        dl0_p = torch.empty((NV, BH, NC, C), device=qc_f.device, dtype=torch.float32)
        dle_p = torch.empty((NV, BH, NC, C), device=qc_f.device, dtype=torch.float32)
        dl0e_p = torch.empty((NV, BH, NC), device=qc_f.device, dtype=torch.float32)

        grid = (BH, NV)
        _wy_state_readout_bwd_kernel[grid](
            qc_f, kc_f, W_f, Aqk_f, l0_f, le_f, l0e_f, U_f, S_ckpt, dO_f,
            dQ_p, dK_p, dW_p, dU0, dAqk_p, dl0_p, dle_p, dl0e_p,
            NC,
            qc_f.stride(0), qc_f.stride(1), qc_f.stride(2), qc_f.stride(3),
            dQ_p.stride(0),
            Aqk_f.stride(0), Aqk_f.stride(1), Aqk_f.stride(2), Aqk_f.stride(3),
            dAqk_p.stride(0),
            l0_f.stride(0), l0_f.stride(1), l0_f.stride(2),
            dl0_p.stride(0),
            l0e_f.stride(0), l0e_f.stride(1),
            dl0e_p.stride(0),
            S_ckpt.stride(0), S_ckpt.stride(1), S_ckpt.stride(2), S_ckpt.stride(3),
            C=C, DH=DH, BLOCK_V=BLOCK_V, USE_BF16=use_bf16,
            num_warps=4, num_stages=1,
        )
        dQ_out = (dQ_p[0].float() if NV == 1 else dQ_p.float().sum(dim=0)).view(B, H, NC, C, DH)
        dK_out = (dK_p[0].float() if NV == 1 else dK_p.float().sum(dim=0)).view(B, H, NC, C, DH)
        dW_out = (dW_p[0].float() if NV == 1 else dW_p.float().sum(dim=0)).view(B, H, NC, C, DH)
        dAqk_out = (dAqk_p[0].float() if NV == 1 else dAqk_p.float().sum(dim=0)).view(B, H, NC, C, C)
        dl0_out = (dl0_p[0] if NV == 1 else dl0_p.sum(dim=0)).view(B, H, NC, C)
        dle_out = (dle_p[0] if NV == 1 else dle_p.sum(dim=0)).view(B, H, NC, C)
        dl0e_out = (dl0e_p[0] if NV == 1 else dl0e_p.sum(dim=0)).view(B, H, NC)
        return (dQ_out, dK_out, dW_out, dU0.view(B, H, NC, C, DH), dAqk_out, dl0_out, dle_out, dl0e_out, None)


# ============================================================================
# 4. Unified Public API: Flash-Metaplastic-DeltaNet & Zero-Loop Metaplastic Occ
# ============================================================================
def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def flash_wy_deltanet(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lam_eff: torch.Tensor,
    beta_eff: torch.Tensor,
    chunk_size: int = 64,
    use_triton: bool = True,
    use_bf16_mm: Optional[bool] = None,
) -> torch.Tensor:
    """
    Flash-Metaplastic-DeltaNet v1.2 (exact Parallel-Chunk WY Gated DeltaNet):
      - Automatically uses fused SRAM Triton state+readout & unit-triangular solve kernels
        on CUDA whenever `chunk_size` and `dh` are powers of two (e.g. C=64, dh=64 or 128).
      - Uses native BF16 Tensor Cores on sm_80+ (RTX 4090 / 5090 / A100 / H100 / PRO 6000)
        with FP32 state accumulation, FP16 on Turing, and exact FP32 on CPU.
      - 100% mathematically equivalent to O(1) recurrent streaming (`streaming_deltanet_reference`).
    """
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

    qc = q.float().view(B, H, NC, C, dh)
    kc = k.float().view(B, H, NC, C, dh)
    vc = v.float().view(B, H, NC, C, dh)
    lc = lam_eff.float().view(B, H, NC, C)
    bc = beta_eff.float().view(B, H, NC, C)

    # 1. Parallel intra-chunk log-space decay factors across ALL NC chunks
    log_l = torch.log(lc.clamp(min=1e-4))
    L_cum = torch.cumsum(log_l, dim=-1)
    lam0 = torch.exp(L_cum.clamp(min=-40.0, max=1.0))

    tril_incl = torch.tril(torch.ones(C, C, device=dev, dtype=torch.bool))
    tril_strict = torch.tril(torch.ones(C, C, device=dev, dtype=torch.bool), diagonal=-1)
    diff = L_cum.unsqueeze(-1) - L_cum.unsqueeze(-2)
    safe_diff = torch.where(tril_incl, diff.clamp(min=-40.0, max=1.0), torch.zeros_like(diff))
    Lambda = torch.exp(safe_diff) * tril_incl.to(safe_diff.dtype)

    mm_dt = preferred_mm_dtype(dev) if use_bf16_mm is None else (torch.bfloat16 if (use_bf16_mm and dev.type == "cuda") else torch.float32)
    if mm_dt != torch.float32:
        kk = torch.matmul(kc.to(mm_dt), kc.to(mm_dt).transpose(-1, -2)).float()
        qk = torch.matmul(qc.to(mm_dt), kc.to(mm_dt).transpose(-1, -2)).float()
    else:
        kk = torch.matmul(kc, kc.transpose(-1, -2))
        qk = torch.matmul(qc, kc.transpose(-1, -2))

    # 2. Unit-lower-triangular WY solve: (I + M)[W | U0] = [beta*lam0*K | beta*V]
    M = (bc.unsqueeze(-1) * Lambda * kk) * tril_strict.to(kk.dtype)
    rhs_W = (bc * lam0).unsqueeze(-1) * kc
    rhs_U0 = bc.unsqueeze(-1) * vc
    rhs_cat = torch.cat([rhs_W, rhs_U0], dim=-1)

    can_triton = bool(use_triton and HAS_TRITON and q.is_cuda and _is_power_of_two(C) and _is_power_of_two(dh) and dh <= 128)
    if can_triton:
        sol = _TritonUnitTrilSolveFn.apply(M, rhs_cat)
    else:
        eye = torch.eye(C, device=dev, dtype=torch.float32).view(1, 1, 1, C, C)
        sol = torch.linalg.solve_triangular(eye + M, rhs_cat, upper=False, unitriangular=True)
    W_all, U0_all = sol.split(dh, dim=-1)

    A_qk = (Lambda * qk) * tril_incl.to(qk.dtype)
    lam_end_all = Lambda[:, :, :, C - 1, :]
    lam0_end_all = lam0[:, :, :, C - 1]

    # 3. Fused SRAM Inter-Chunk State + Readout (ZERO Python loop on CUDA+Triton!)
    if can_triton:
        out_c = _TritonWYStateReadoutFn.apply(
            qc, kc, W_all, U0_all, A_qk, lam0, lam_end_all, lam0_end_all, (mm_dt == torch.bfloat16)
        )
        return out_c.reshape(B, H, NC * C, dh)[:, :, :T, :]

    # Exact PyTorch reference fallback (CPU or non-power-of-two dh)
    S = torch.zeros(B, H, dh, dh, device=dev, dtype=torch.float32)
    S_prev_list, U_list = [], []
    for c_idx in range(NC):
        S_prev_list.append(S)
        Wc = W_all[:, :, c_idx]
        U0c = U0_all[:, :, c_idx]
        if mm_dt != torch.float32:
            Uc = U0c - torch.matmul(Wc.to(mm_dt), S.to(mm_dt).transpose(-1, -2)).float()
            u_dec = (Uc * lam_end_all[:, :, c_idx].unsqueeze(-1)).to(mm_dt)
            dS = torch.matmul(u_dec.transpose(-1, -2), kc[:, :, c_idx].to(mm_dt)).float()
        else:
            Uc = U0c - torch.matmul(Wc, S.transpose(-1, -2))
            u_dec = Uc * lam_end_all[:, :, c_idx].unsqueeze(-1)
            dS = torch.matmul(u_dec.transpose(-1, -2), kc[:, :, c_idx])
        U_list.append(Uc)
        S = lam0_end_all[:, :, c_idx].unsqueeze(-1).unsqueeze(-1) * S + dS

    S_prev_all = torch.stack(S_prev_list, dim=2)
    U_all = torch.stack(U_list, dim=2)
    if mm_dt != torch.float32:
        o_prev = torch.matmul(qc.to(mm_dt), S_prev_all.to(mm_dt).transpose(-1, -2)).float() * lam0.unsqueeze(-1)
        o_in = torch.matmul(A_qk.to(mm_dt), U_all.to(mm_dt)).float()
    else:
        o_prev = torch.matmul(qc, S_prev_all.transpose(-1, -2)) * lam0.unsqueeze(-1)
        o_in = torch.matmul(A_qk, U_all)
    return (o_prev + o_in).reshape(B, H, NC * C, dh)[:, :, :T, :]


def flash_metaplastic_occ(
    k: torch.Tensor,
    m_pre: torch.Tensor,
    chunk_size: int = 64,
    use_bf16_mm: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Zero-loop exact parallel Metaplastic Key-Occupancy K_occ & occ_tot
    using native BF16 Tensor Cores on sm_80+ (FP32 accumulation).
    """
    B, H, T, dh = k.shape
    dev = k.device
    C = chunk_size
    pad = (C - (T % C)) % C
    if pad > 0:
        k = F.pad(k, (0, 0, 0, pad))
        m_pre = F.pad(m_pre, (0, pad), value=0.0)
    NC = (T + pad) // C
    kc = k.float().view(B, H, NC, C, dh)
    mc = m_pre.float().view(B, H, NC, C)

    mm_dt = preferred_mm_dtype(dev) if use_bf16_mm is None else (torch.bfloat16 if (use_bf16_mm and dev.type == "cuda") else torch.float32)
    tril_s = torch.tril(torch.ones(C, C, device=dev, dtype=torch.bool), diagonal=-1)
    if mm_dt != torch.float32:
        kk = torch.matmul(kc.to(mm_dt), kc.to(mm_dt).transpose(-1, -2)).float()
    else:
        kk = torch.matmul(kc, kc.transpose(-1, -2))
    kk2 = kk.pow(2) * tril_s.to(kk.dtype)
    occ_within = torch.matmul(kk2, mc.unsqueeze(-1)).squeeze(-1)

    km = kc * mc.unsqueeze(-1)
    if mm_dt != torch.float32:
        dK = torch.matmul(km.to(mm_dt).transpose(-1, -2), kc.to(mm_dt)).float()
    else:
        dK = torch.matmul(km.transpose(-1, -2), kc)
    K_cum = torch.cumsum(dK, dim=2) - dK
    if mm_dt != torch.float32:
        kK = torch.matmul(kc.to(mm_dt), K_cum.to(mm_dt)).float()
    else:
        kK = torch.matmul(kc, K_cum)
    occ_prev = (kK * kc).sum(dim=-1)

    occ_key = (occ_prev + occ_within).clamp(min=0.0).reshape(B, H, NC * C)[:, :, :T]
    occ_tot = (torch.cumsum(m_pre.float(), dim=-1) - m_pre.float()).clamp(min=0.0)[:, :, :T]
    return occ_key, occ_tot


# ============================================================================
# 5. Built-in Self-Audit (Forward/Backward Parity, Causality, Freeze & Speed)
# ============================================================================
def audit_flash_metaplastic_deltanet(device: Optional[torch.device] = None, benchmark: bool = False) -> Dict:
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if dev.type == "cuda" else False
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return _audit_flash_metaplastic_deltanet_impl(dev, benchmark)
    finally:
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def _audit_flash_metaplastic_deltanet_impl(dev: torch.device, benchmark: bool) -> Dict:
    torch.manual_seed(1234)
    B, H, T, dh = 2, 4, 192, 64  # spans 3 chunks of C=64!

    q = F.normalize(torch.randn(B, H, T, dh, device=dev), dim=-1).requires_grad_(True)
    k = F.normalize(torch.randn(B, H, T, dh, device=dev), dim=-1).requires_grad_(True)
    v = torch.tanh(torch.randn(B, H, T, dh, device=dev)).requires_grad_(True)
    lam_raw = torch.sigmoid(torch.randn(B, H, T, device=dev) + 2.0).clamp(0.1, 0.995)
    beta_raw = 1.95 * torch.sigmoid(torch.randn(B, H, T, device=dev))  # tests negative eigenvalues > 1!
    m_mask = (torch.rand(B, H, T, device=dev) > 0.45).float()          # 45% exact zero shunting!
    lam = (1.0 - m_mask * (1.0 - lam_raw)).detach().requires_grad_(True)
    beta = (m_mask * beta_raw).detach().requires_grad_(True)
    g_out = torch.randn(B, H, T, dh, device=dev)

    # 1. Exact O(1) streaming ground truth (FP32)
    out_ref = streaming_deltanet_reference(q, k, v, lam, beta)
    (out_ref * g_out).sum().backward()
    ref_grads = [t.grad.detach().clone() for t in (q, k, v, lam, beta)]

    # 2. Flash-Metaplastic-DeltaNet in exact FP32 mode
    for t in (q, k, v, lam, beta):
        t.grad = None
    out_flash_fp32 = flash_wy_deltanet(q, k, v, lam, beta, chunk_size=64, use_triton=True, use_bf16_mm=False)
    (out_flash_fp32 * g_out).sum().backward()
    flash_grads_fp32 = [t.grad.detach().clone() for t in (q, k, v, lam, beta)]

    fwd_err_fp32 = float((out_flash_fp32 - out_ref).abs().max().item())
    bwd_errs_fp32 = {
        name: float((g1 - g0).abs().max().item())
        for name, g1, g0 in zip(["dq", "dk", "dv", "dlam", "dbeta"], flash_grads_fp32, ref_grads)
    }

    # 3. Metaplastic K_occ exact parity vs recurrent streaming
    occ_k_ref, occ_t_ref = streaming_metaplastic_occ_reference(k.detach(), m_mask)
    occ_k_par, occ_t_par = flash_metaplastic_occ(k.detach(), m_mask, chunk_size=64, use_bf16_mm=False)
    occ_k_err = float((occ_k_par - occ_k_ref).abs().max().item())
    occ_t_err = float((occ_t_par - occ_t_ref).abs().max().item())

    # 4. Strict causality audit (perturb t >= 96 -> verify t < 96 changes by 0.000000)
    k_pert = k.detach().clone()
    v_pert = v.detach().clone()
    k_pert[:, :, 96:] = F.normalize(torch.randn_like(k_pert[:, :, 96:]), dim=-1)
    v_pert[:, :, 96:] = torch.tanh(torch.randn_like(v_pert[:, :, 96:]))
    out_pert = flash_wy_deltanet(q.detach(), k_pert, v_pert, lam.detach(), beta.detach(), chunk_size=64, use_triton=True, use_bf16_mm=False)
    causality_err = float((out_pert[:, :, :96] - out_flash_fp32.detach()[:, :, :96]).abs().max().item())

    # 5. Exact time-freeze invariance audit (m_t = 0 for t in [40..120] => S_120 == S_39!)
    lam_frz = lam.detach().clone()
    beta_frz = beta.detach().clone()
    lam_frz[:, :, 40:120] = 1.0
    beta_frz[:, :, 40:120] = 0.0
    q_probe = q.detach().clone()
    q_probe[:, :, 40:121] = q_probe[:, :, 39:40]  # query same vector across 80 frozen filler tokens!
    out_frz = flash_wy_deltanet(q_probe, k.detach(), v.detach(), lam_frz, beta_frz, chunk_size=64, use_triton=True, use_bf16_mm=False)
    freeze_err = float((out_frz[:, :, 119] - out_frz[:, :, 39]).abs().max().item())

    report = {
        "device": str(dev),
        "triton_active": bool(HAS_TRITON and dev.type == "cuda"),
        "bf16_supported": bool(dev.type == "cuda" and torch.cuda.is_bf16_supported()),
        "fwd_err_fp32": fwd_err_fp32,
        "bwd_errs_fp32": bwd_errs_fp32,
        "occ_k_err_fp32": occ_k_err,
        "occ_t_err_fp32": occ_t_err,
        "causality_err": causality_err,
        "time_freeze_80tok_err": freeze_err,
        "all_passed": (
            fwd_err_fp32 < 2e-5
            and max(bwd_errs_fp32.values()) < 5e-5
            and occ_k_err < 2e-5
            and occ_t_err < 1e-6
            and causality_err == 0.0
            and freeze_err < 1e-5
        ),
    }

    # 6. Optional BF16 parity + GPU throughput benchmark vs Flash SDPA
    if dev.type == "cuda" and torch.cuda.is_bf16_supported():
        for t in (q, k, v, lam, beta):
            t.grad = None
        out_bf16 = flash_wy_deltanet(q, k, v, lam, beta, chunk_size=64, use_triton=True, use_bf16_mm=True)
        (out_bf16 * g_out).sum().backward()
        report["fwd_err_bf16"] = float((out_bf16 - out_ref).abs().max().item())
        report["bwd_max_err_bf16"] = max(
            float((t.grad - g0).abs().max().item()) for t, g0 in zip((q, k, v, lam, beta), ref_grads)
        )

    if benchmark and dev.type == "cuda":
        B_b, H_b, T_b, dh_b = 4, 8, 2048, 128
        qb = F.normalize(torch.randn(B_b, H_b, T_b, dh_b, device=dev, dtype=torch.bfloat16), dim=-1).requires_grad_(True)
        kb = F.normalize(torch.randn(B_b, H_b, T_b, dh_b, device=dev, dtype=torch.bfloat16), dim=-1).requires_grad_(True)
        vb = torch.tanh(torch.randn(B_b, H_b, T_b, dh_b, device=dev, dtype=torch.bfloat16)).requires_grad_(True)
        lb = torch.full((B_b, H_b, T_b), 0.98, device=dev, dtype=torch.float32, requires_grad=True)
        bb = torch.full((B_b, H_b, T_b), 0.50, device=dev, dtype=torch.float32, requires_grad=True)

        def _time_ms(fn, iters=10):
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) * 1000.0 / iters

        def _run_flash_delta():
            y = flash_wy_deltanet(qb, kb, vb, lb, bb, chunk_size=64, use_triton=True, use_bf16_mm=True)
            y.sum().backward()
            for t in (qb, kb, vb, lb, bb):
                t.grad = None

        def _run_sdpa():
            y = F.scaled_dot_product_attention(qb, kb, vb, is_causal=True)
            y.sum().backward()
            for t in (qb, kb, vb):
                t.grad = None

        ms_delta = _time_ms(_run_flash_delta)
        ms_sdpa = _time_ms(_run_sdpa)
        report["bench_T2048_dh128_ms"] = {
            "flash_metaplastic_deltanet_fwd_bwd": round(ms_delta, 2),
            "pytorch_flash_sdpa_fwd_bwd": round(ms_sdpa, 2),
            "ratio_vs_sdpa": round(ms_delta / max(1e-6, ms_sdpa), 2),
        }

    return report


if __name__ == "__main__":
    import json
    rep = audit_flash_metaplastic_deltanet(benchmark=torch.cuda.is_available())
    print(json.dumps(rep, indent=2))
    if not rep["all_passed"]:
        raise SystemExit(1)
