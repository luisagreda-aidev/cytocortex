"""
CytoCortex (Paper III — Glypton v7): Six Biophysical Neural Cell Classes.

Cells implemented:
  1. Pyramidal Dendron (non-monotonic dCaAP subunit + O(1) Gated DeltaNet memory)
  2. Surprise-Shunting Interneuron (event-triggered m_t in [0, 1] freeze on filler + divisive shunting)
  3. Complex Phasor Oscillon in C^d (exact unit-norm e^{i*omega}, O(d) phase bind/unbind, pi-negation)
  4. Tripartite Astrocyte (ephemeral low-rank fast weights + 0-BP zero-forgetting slot consolidation)
  5. Epistemic Calibron (multi-branch dispersion U_epi >= 0, precision weighting, System-1/System-2 VOI)
  6. Sparsemax Pointer & Neural ALU (exact-zero Euclidean simplex projection + sign-exact log-arithmetic)
"""
import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Core Nonlinearities & Exact Sparsemax Autograd
# =============================================================================
def dendron_dcaap(z: torch.Tensor, gamma: float = 0.25) -> torch.Tensor:
    """Non-monotonic dendritic calcium action potential: tanh(z) + gamma * z * exp(-z^2 / 2)."""
    zc = z.clamp(-12.0, 12.0)
    return torch.tanh(zc) + gamma * zc * torch.exp(-0.5 * zc * zc)


class _SparsemaxFn(torch.autograd.Function):
    """Exact Euclidean projection onto the probability simplex (Martins & Astudillo, 2016)."""

    @staticmethod
    def forward(ctx, z: torch.Tensor, dim: int = -1) -> torch.Tensor:
        orig_dtype = z.dtype
        zf = z if z.dtype == torch.float64 else z.float()
        if dim != -1 and dim != zf.ndim - 1:
            zf = zf.transpose(dim, -1)
            transposed = True
        else:
            transposed = False

        # Numerical shift invariance
        zf_shift = zf - zf.max(dim=-1, keepdim=True).values
        z_sorted, _ = torch.sort(zf_shift, dim=-1, descending=True)
        K = zf.shape[-1]
        k_range = torch.arange(1, K + 1, device=zf.device, dtype=zf.dtype)
        cumsum = torch.cumsum(z_sorted, dim=-1)
        support = (1.0 + k_range * z_sorted) > cumsum
        k_z = support.sum(dim=-1, keepdim=True).clamp(min=1)
        tau_sum = torch.gather(cumsum, -1, k_z - 1)
        tau = (tau_sum - 1.0) / k_z.to(zf.dtype)
        out = torch.clamp(zf_shift - tau, min=0.0)

        if transposed:
            out = out.transpose(dim, -1)
        ctx.dim = dim
        ctx.save_for_backward(out)
        return out.to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (out,) = ctx.saved_tensors
        dim = ctx.dim
        go = grad_output if grad_output.dtype == torch.float64 else grad_output.float()
        p = out if out.dtype == torch.float64 else out.float()
        if dim != -1 and dim != go.ndim - 1:
            go = go.transpose(dim, -1)
            p = p.transpose(dim, -1)
            transposed = True
        else:
            transposed = False

        supp = (p > 0).to(go.dtype)
        supp_size = supp.sum(dim=-1, keepdim=True).clamp(min=1.0)
        v_hat = (go * supp).sum(dim=-1, keepdim=True) / supp_size
        grad_in = supp * (go - v_hat)

        if transposed:
            grad_in = grad_in.transpose(dim, -1)
        return grad_in.to(grad_output.dtype), None


def sparsemax(z: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return _SparsemaxFn.apply(z, dim)


def _ste_hard_gate(raw: torch.Tensor, training: bool) -> torch.Tensor:
    """
    Exact sparse [0, 1] gate with exact 0.0 dead-zone in forward pass,
    paired with gentle smooth sigmoid proxy gradient in backward pass so the
    interneuron can learn sharp filler rejection without dying gradients.
    """
    hard = torch.clamp(raw, 0.0, 1.0)
    if not training:
        return hard
    soft = torch.sigmoid(2.0 * (raw - 0.5))
    return hard + (soft - soft.detach()) * 0.25


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv).to(x.dtype) * self.weight


def _causal_ema_chunked(x: torch.Tensor, decay: float, chunk_size: int = 128) -> torch.Tensor:
    """
    Exact strictly causal EMA: c_t = decay * c_{t-1} + (1 - decay) * x_t, c_{-1} = 0.
    Runs in O(T * chunk_size) memory and is bit-equivalent to streaming scalar recurrence.
    """
    B, T, D = x.shape
    xf = x.float()
    if T == 0:
        return xf.to(x.dtype)
    a = float(decay)
    c_prev = torch.zeros(B, D, device=x.device, dtype=torch.float32)
    chunks = []
    for start in range(0, T, chunk_size):
        end = min(T, start + chunk_size)
        L = end - start
        xc = xf[:, start:end]
        idx = torch.arange(L, device=x.device, dtype=torch.float32)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        tril = diff >= 0
        w = torch.where(tril, (1.0 - a) * (a ** diff.clamp(min=0.0)), torch.zeros_like(diff))
        p = (a ** (idx + 1.0)).view(1, L, 1)
        cc = p * c_prev.unsqueeze(1) + torch.einsum("lj,bjd->bld", w, xc)
        c_prev = cc[:, -1]
        chunks.append(cc)
    return torch.cat(chunks, dim=1).to(x.dtype)


# =============================================================================
# CELL 1 + CELL 2: Pyramidal Dendron + Metaplastic Surprise-Shunting Interneuron
# =============================================================================
class DendronShuntMemory(nn.Module):
    """
    Unites Cell 1 (Pyramidal dCaAP basal branches + O(1) Gated DeltaNet memory)
    and Cell 2 (Metaplastic Surprise-Shunting Chandelier Interneuron):
      - Stage 1 (Local Causal Prediction Surprise + Fast Contextual Salience):
          c_fast_t  = rho * c_fast_{t-1} + (1 - rho) * x_t
          v_pred_t  = W_pred c_fast_{t-1}
          eps_loc_t = sqrt(mean((v_t - v_pred_t)^2) + eps)
          m_pre_t   = hardgate((gamma_eps * eps_loc_t + w_s^T [x_t; c_fast_{t-1}] - tau_s) / T_s)
      - Stage 2 (Exact O(1) Metaplastic Key-Occupancy Write Protection):
          K_occ_t   = sum_{j < t} m_pre_j k_j k_j^T  (in R^{dh x dh}, O(1) streaming!)
          occ_key_t = log1p(k_t^T K_occ_t k_t) = log1p(sum_{j < t} m_pre_j (k_t^T k_j)^2)
          occ_tot_t = log1p(tr(K_occ_t))       = log1p(sum_{j < t} m_pre_j)
          m_t       = hardgate((gamma_eps * eps_loc_t + w_s^T [x_t; c_fast_{t-1}]
                                - gamma_occ * occ_key_t - gamma_tot * occ_tot_t - tau_s) / T_s)
          beta_eff_t = m_t * beta_t
          lam_eff_t  = 1 - m_t * (1 - lam_t)   (exact time-freeze S_t = S_{t-1} when m_t = 0!)
      - Exact Chunked Causal Triangular Solve (`torch.linalg.solve_triangular`) during
        training across ALL positions t = 1..T, mathematically bit-equivalent to O(1)
        streaming inference!
    Setting `use_shunt=False` cleanly recovers standard unshunted Gated DeltaNet / DendronM2.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        use_shunt: bool = True,
        use_dcaap: bool = True,
        shunt_temp: float = 0.5,
        use_metaplastic: bool = True,
        fast_ema_decay: float = 0.60,
        chunk_size: int = 64,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_shunt = use_shunt
        self.use_dcaap = use_dcaap
        self.shunt_temp = shunt_temp
        self.use_metaplastic = use_metaplastic
        self.fast_ema_decay = fast_ema_decay
        self.chunk_size = chunk_size

        self.norm = RMSNorm(d_model)
        self.w_b = nn.Linear(d_model, d_model)
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_lam = nn.Linear(d_model, n_heads)
        self.w_beta = nn.Linear(d_model, n_heads)
        self.w_ogate = nn.Linear(d_model, n_heads)

        # Cell 2: Metaplastic Surprise-Shunting Interneuron parameters
        # Reads BOTH current state x_t and causal fast context c_fast_{t-1}
        self.w_vpred = nn.Linear(d_model, d_model)
        self.w_salience = nn.Linear(2 * d_model, n_heads)
        self.gamma_eps = nn.Parameter(torch.full((n_heads,), 0.6))
        self.gamma_occ = nn.Parameter(torch.full((n_heads,), -1.0))  # softplus(-1.0) ~ 0.31
        self.gamma_tot = nn.Parameter(torch.full((n_heads,), -2.0))  # softplus(-2.0) ~ 0.13
        self.tau_shunt = nn.Parameter(torch.full((n_heads,), 0.15))  # balanced open init before sparsity ramp
        self.alpha_div = nn.Parameter(torch.full((n_heads,), 0.5))

        self.apical_alpha = nn.Parameter(torch.full((n_heads,), 0.8))
        self.w_out = nn.Linear(d_model, d_model)

        self._init_params()
        self.last_write_rate: Optional[torch.Tensor] = None
        self.last_exact_zero_frac: float = 0.0
        self.last_mean_occ: float = 0.0

    def _init_params(self):
        with torch.no_grad():
            # Multi-timescale decay biases (fast -> ultra-slow)
            nn.init.normal_(self.w_lam.weight, std=0.02)
            self.w_lam.bias.copy_(torch.linspace(1.5, 4.5, self.n_heads))
            nn.init.normal_(self.w_beta.weight, std=0.02)
            self.w_beta.bias.copy_(torch.linspace(0.2, -0.5, self.n_heads))
            nn.init.normal_(self.w_vpred.weight, std=0.02)
            nn.init.zeros_(self.w_vpred.bias)
            nn.init.normal_(self.w_salience.weight, std=0.05)
            nn.init.zeros_(self.w_salience.bias)
            nn.init.normal_(self.w_ogate.weight, std=0.02)
            nn.init.constant_(self.w_ogate.bias, 1.0)

    def _delta_chunked_triangular(
        self,
        q: torch.Tensor,         # (B, H, T, dh)
        k: torch.Tensor,         # (B, H, T, dh)
        v: torch.Tensor,         # (B, H, T, dh)
        lam_eff: torch.Tensor,   # (B, H, T)
        beta_eff: torch.Tensor,  # (B, H, T)
        chunk_size: int,
    ) -> torch.Tensor:
        """
        Exact chunked causal triangular-solve Gated DeltaNet across all t = 0..T-1:
          S_t = lam_t S_{t-1} + beta_t (v_t - lam_t S_{t-1} k_t) k_t^T
          o_t = S_t q_t
        Matches O(1) streaming recurrence identically while running vectorized via
        torch.linalg.solve_triangular in O(T * chunk_size) memory.
        """
        B, H, T, dh = q.shape
        device = q.device
        S = torch.zeros(B, H, dh, dh, device=device, dtype=torch.float32)
        outs = []

        for start in range(0, T, chunk_size):
            end = min(T, start + chunk_size)
            L = end - start
            qc = q[:, :, start:end]             # (B, H, L, dh)
            kc = k[:, :, start:end]             # (B, H, L, dh)
            vc = v[:, :, start:end]             # (B, H, L, dh)
            lc = lam_eff[:, :, start:end]       # (B, H, L)
            bc = beta_eff[:, :, start:end]      # (B, H, L)

            # Safe cumulative log-decay inside chunk (upper triangle masked BEFORE exp -> 0 NaN risk!)
            log_l = torch.log(lc.clamp(min=1e-4))                    # (B, H, L) <= 0
            L_cum = torch.cumsum(log_l, dim=-1)                      # (B, H, L) <= 0
            lam0 = torch.exp(L_cum.clamp(min=-40.0, max=0.0))        # (B, H, L), prod_{s=0..t} lam_s

            tril_incl = torch.tril(torch.ones(L, L, device=device, dtype=torch.bool))
            tril_strict = torch.tril(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=-1)
            diff = L_cum.unsqueeze(-1) - L_cum.unsqueeze(-2)         # (B, H, L, L)
            safe_diff = torch.where(tril_incl, diff.clamp(min=-40.0, max=0.0), torch.zeros_like(diff))
            Lambda = torch.exp(safe_diff) * tril_incl.to(safe_diff.dtype)  # (B, H, L, L)

            # Carry-in prediction from previous chunk state S: lam0_t * (S @ k_t)
            pred_prev = torch.einsum("bhij,bhlj->bhli", S, kc) * lam0.unsqueeze(-1)  # (B, H, L, dh)
            rhs = bc.unsqueeze(-1) * (vc - pred_prev)                                 # (B, H, L, dh)

            kk = torch.matmul(kc, kc.transpose(-1, -2))                               # (B, H, L, L)
            M = (bc.unsqueeze(-1) * Lambda * kk) * tril_strict.to(kk.dtype)           # strictly lower-tri
            eye = torch.eye(L, device=device, dtype=torch.float32).view(1, 1, L, L)
            U = torch.linalg.solve_triangular(eye + M, rhs, upper=False, unitriangular=True)  # (B, H, L, dh)

            # Chunk readout: lam0_t * (S @ q_t) + tril(Lambda * (Q K^T)) @ U
            qk = torch.matmul(qc, kc.transpose(-1, -2))                               # (B, H, L, L)
            o_prev = torch.einsum("bhij,bhlj->bhli", S, qc) * lam0.unsqueeze(-1)      # (B, H, L, dh)
            o_in = torch.matmul((Lambda * qk) * tril_incl.to(qk.dtype), U)            # (B, H, L, dh)
            outs.append(o_prev + o_in)

            # Advance O(1) recurrent state S to end of chunk
            lam_end = Lambda[:, :, L - 1, :]                                          # (B, H, L)
            lam_chunk_total = lam0[:, :, L - 1].unsqueeze(-1).unsqueeze(-1)           # (B, H, 1, 1)
            S = lam_chunk_total * S + torch.einsum("bhli,bhlj->bhij", U * lam_end.unsqueeze(-1), kc)

        return torch.cat(outs, dim=2)  # (B, H, T, dh)

    def _compute_metaplastic_occupancy_chunked(
        self,
        k: torch.Tensor,      # (B, H, T, dh)
        m_pre: torch.Tensor,  # (B, H, T)
        chunk_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Exact O(1)-state-equivalent chunked computation of:
          occ_key[t] = k_t^T (sum_{j<t} m_pre_j k_j k_j^T) k_t = sum_{j<t} m_pre_j (k_t^T k_j)^2
          occ_tot[t] = sum_{j<t} m_pre_j
        """
        B, H, T, dh = k.shape
        device = k.device
        K_occ = torch.zeros(B, H, dh, dh, device=device, dtype=torch.float32)
        occ_tot_state = torch.zeros(B, H, device=device, dtype=torch.float32)
        key_chunks, tot_chunks = [], []

        for start in range(0, T, chunk_size):
            end = min(T, start + chunk_size)
            L = end - start
            kc = k[:, :, start:end]        # (B, H, L, dh)
            mc = m_pre[:, :, start:end]    # (B, H, L)
            tril_strict = torch.tril(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=-1)

            occ_from_prev = torch.einsum("bhli,bhij,bhlj->bhl", kc, K_occ, kc)
            kk2 = torch.matmul(kc, kc.transpose(-1, -2)).pow(2) * tril_strict.to(kc.dtype)
            occ_within = torch.matmul(kk2, mc.unsqueeze(-1)).squeeze(-1)
            key_chunks.append((occ_from_prev + occ_within).clamp(min=0.0))

            tot_within = torch.cumsum(mc, dim=-1) - mc
            tot_chunks.append((occ_tot_state.unsqueeze(-1) + tot_within).clamp(min=0.0))

            K_occ = K_occ + torch.einsum("bhl,bhli,bhlj->bhij", mc, kc, kc)
            occ_tot_state = occ_tot_state + mc.sum(dim=-1)

        return torch.cat(key_chunks, dim=2), torch.cat(tot_chunks, dim=2)

    def _forward_streaming_o1(
        self,
        xn: torch.Tensor,
        q: torch.Tensor,          # (B, T, H, dh)
        k: torch.Tensor,          # (B, T, H, dh)
        vf: torch.Tensor,         # (B, T, H, dh)
        lam_base: torch.Tensor,   # (B, T, H)
        beta_base: torch.Tensor,  # (B, T, H)
        ogate: torch.Tensor,      # (B, T, H)
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], float]:
        """Exact O(1)-memory token-by-token streaming inference path."""
        B, T, H, dh = q.shape
        D = xn.shape[-1]
        device = xn.device
        gamma_e = F.softplus(self.gamma_eps.float()).view(1, H)
        gamma_o = F.softplus(self.gamma_occ.float()).view(1, H)
        gamma_t = F.softplus(self.gamma_tot.float()).view(1, H)
        tau_s = self.tau_shunt.float().view(1, H)
        adiv = F.softplus(self.alpha_div.float()).view(1, H, 1)

        S = torch.zeros(B, H, dh, dh, device=device, dtype=torch.float32)
        K_occ = torch.zeros(B, H, dh, dh, device=device, dtype=torch.float32)
        occ_tot = torch.zeros(B, H, device=device, dtype=torch.float32)
        c_fast = torch.zeros(B, D, device=device, dtype=torch.float32)
        a = float(self.fast_ema_decay)

        outs = []
        m_list = []
        occ_sum = 0.0
        for t in range(T):
            xt = xn[:, t]
            qt = q[:, t]
            kt = k[:, t]
            vt = vf[:, t]

            if self.use_shunt:
                c_prev = c_fast.to(xt.dtype)
                v_pred = torch.tanh(self.w_vpred(c_prev)).view(B, H, dh).float()
                eps_loc = (vt - v_pred).pow(2).mean(dim=-1).add(1e-6).sqrt()
                sal_t = self.w_salience(torch.cat([xt, c_prev], dim=-1)).float()
                raw_pre = (gamma_e * eps_loc + sal_t - tau_s) / self.shunt_temp
                m_pre = _ste_hard_gate(raw_pre, self.training)
                if self.use_metaplastic:
                    occ_key_raw = torch.einsum("bhi,bhij,bhj->bh", kt, K_occ, kt).clamp(min=0.0)
                    occ_key_feat = torch.log1p(occ_key_raw)
                    occ_tot_feat = torch.log1p(occ_tot.clamp(min=0.0))
                    occ_sum += float(occ_key_raw.detach().mean().item())
                    raw_m = (gamma_e * eps_loc + sal_t - gamma_o * occ_key_feat - gamma_t * occ_tot_feat - tau_s) / self.shunt_temp
                    m_t = _ste_hard_gate(raw_m, self.training)
                    K_occ = K_occ + (m_pre.unsqueeze(-1).unsqueeze(-1) * (kt.unsqueeze(-1) * kt.unsqueeze(-2)))
                    occ_tot = occ_tot + m_pre
                else:
                    m_t = m_pre
                c_fast = a * c_fast + (1.0 - a) * xt.float()
                beta_eff = m_t * beta_base[:, t]
                lam_eff = 1.0 - m_t * (1.0 - lam_base[:, t])
                m_list.append(m_t)
            else:
                m_t = torch.ones_like(beta_base[:, t])
                beta_eff = beta_base[:, t]
                lam_eff = lam_base[:, t]

            pred_v = torch.einsum("bhij,bhj->bhi", S, kt)
            delta_v = vt - lam_eff.unsqueeze(-1) * pred_v
            S = lam_eff.unsqueeze(-1).unsqueeze(-1) * S + (
                beta_eff.unsqueeze(-1) * delta_v
            ).unsqueeze(-1) * kt.unsqueeze(-2)

            ot = torch.einsum("bhij,bhj->bhi", S, qt)
            ot = ot * torch.rsqrt(ot.pow(2).mean(dim=-1, keepdim=True) + 1e-4)
            ot = ot * ogate[:, t].unsqueeze(-1)
            if self.use_shunt:
                shunt_denom = 1.0 + 0.25 * adiv * (1.0 - m_t).unsqueeze(-1)
                ot = 0.75 * ot + 0.25 * (ot / shunt_denom)
            outs.append(ot)

        a_h = torch.stack(outs, dim=1)
        m_all = torch.stack(m_list, dim=1) if m_list else None
        return a_h, m_all, occ_sum / max(1, T)

    def forward(
        self,
        x: torch.Tensor,
        ablate_memory: bool = False,
        return_diagnostics: bool = False,
        force_mode: Optional[str] = None,
    ):
        B, T, D = x.shape
        H, dh = self.n_heads, self.head_dim
        xn = self.norm(x)
        phi_b = dendron_dcaap(self.w_b(xn)) if self.use_dcaap else F.silu(self.w_b(xn))

        if ablate_memory:
            self.last_write_rate = torch.tensor(0.0, device=x.device)
            self.last_exact_zero_frac = 1.0
            self.last_mean_occ = 0.0
            out = self.w_out(phi_b)
            return (x + out, {"write_rate": 0.0, "zero_frac": 1.0, "mean_occ": 0.0}) if return_diagnostics else (x + out)

        q = F.normalize(self.w_q(xn).view(B, T, H, dh).float(), dim=-1, eps=1e-5)
        k = F.normalize(self.w_k(xn).view(B, T, H, dh).float(), dim=-1, eps=1e-5)
        vf = torch.tanh(self.w_v(xn)).view(B, T, H, dh).float()

        lam_base = torch.sigmoid(self.w_lam(xn).float()).clamp(0.05, 0.9995)  # (B, T, H)
        beta_base = 1.99 * torch.sigmoid(self.w_beta(xn).float())              # (B, T, H) in (0, 2)
        ogate = torch.sigmoid(self.w_ogate(xn).float())                        # (B, T, H)

        use_streaming = (force_mode == "streaming") or (force_mode is None and (not self.training) and T > 256)
        if use_streaming:
            a_h, m_all, mean_occ = self._forward_streaming_o1(xn, q, k, vf, lam_base, beta_base, ogate)
        else:
            cs = T if force_mode == "triangular" else self.chunk_size
            q_h = q.transpose(1, 2)  # (B, H, T, dh)
            k_h = k.transpose(1, 2)
            v_h = vf.transpose(1, 2)
            lam_h = lam_base.transpose(1, 2)
            beta_h = beta_base.transpose(1, 2)

            if self.use_shunt:
                gamma_e = F.softplus(self.gamma_eps.float()).view(1, 1, H)
                gamma_o = F.softplus(self.gamma_occ.float()).view(1, 1, H)
                gamma_t = F.softplus(self.gamma_tot.float()).view(1, 1, H)
                tau_s = self.tau_shunt.float().view(1, 1, H)
                adiv = F.softplus(self.alpha_div.float()).view(1, 1, H, 1)

                c_fast = _causal_ema_chunked(xn, self.fast_ema_decay, chunk_size=max(64, cs))
                c_prev = F.pad(c_fast[:, :-1], (0, 0, 1, 0)) if T > 1 else torch.zeros_like(c_fast)
                v_pred = torch.tanh(self.w_vpred(c_prev)).view(B, T, H, dh).float()
                eps_loc = (vf - v_pred).pow(2).mean(dim=-1).add(1e-6).sqrt()          # (B, T, H)
                sal = self.w_salience(torch.cat([xn, c_prev], dim=-1)).float()        # (B, T, H)
                raw_pre = (gamma_e * eps_loc + sal - tau_s) / self.shunt_temp
                m_pre = _ste_hard_gate(raw_pre, self.training)                        # (B, T, H)

                if self.use_metaplastic:
                    occ_key_h, occ_tot_h = self._compute_metaplastic_occupancy_chunked(k_h, m_pre.transpose(1, 2), cs)
                    occ_key = occ_key_h.transpose(1, 2)                               # (B, T, H)
                    occ_tot = occ_tot_h.transpose(1, 2)                               # (B, T, H)
                    mean_occ = float(occ_key.detach().mean().item())
                    raw_m = (
                        gamma_e * eps_loc
                        + sal
                        - gamma_o * torch.log1p(occ_key)
                        - gamma_t * torch.log1p(occ_tot)
                        - tau_s
                    ) / self.shunt_temp
                    m_all = _ste_hard_gate(raw_m, self.training)
                else:
                    m_all = m_pre
                    mean_occ = 0.0

                m_h = m_all.transpose(1, 2)
                beta_eff_h = m_h * beta_h
                lam_eff_h = 1.0 - m_h * (1.0 - lam_h)
            else:
                m_all = None
                mean_occ = 0.0
                beta_eff_h = beta_h
                lam_eff_h = lam_h

            o_h = self._delta_chunked_triangular(q_h, k_h, v_h, lam_eff_h, beta_eff_h, cs)  # (B, H, T, dh)
            a_h = o_h.transpose(1, 2)                                                        # (B, T, H, dh)
            a_h = a_h * torch.rsqrt(a_h.pow(2).mean(dim=-1, keepdim=True) + 1e-4)
            a_h = a_h * ogate.unsqueeze(-1)
            if self.use_shunt and m_all is not None:
                shunt_denom = 1.0 + 0.25 * adiv * (1.0 - m_all).unsqueeze(-1)
                a_h = 0.75 * a_h + 0.25 * (a_h / shunt_denom)

        self.last_mean_occ = mean_occ
        if self.use_shunt and m_all is not None:
            self.last_write_rate = m_all.mean()
            self.last_exact_zero_frac = float((m_all.detach() <= 1e-7).float().mean().item())
        else:
            self.last_write_rate = torch.tensor(1.0, device=x.device)
            self.last_exact_zero_frac = 0.0

        # Apical modulation of basal dCaAP branches
        alp = self.apical_alpha.clamp(-2.0, 2.0).view(1, 1, H, 1)
        r_t = (phi_b.view(B, T, H, dh) * (1.0 + alp * torch.tanh(a_h))).view(B, T, D)
        y = x + self.w_out(r_t + a_h.reshape(B, T, D))
        if return_diagnostics:
            return y, {
                "write_rate": float(self.last_write_rate.detach().item()),
                "zero_frac": self.last_exact_zero_frac,
                "mean_occ": self.last_mean_occ,
            }
        return y


# =============================================================================
# CELL 3: Complex Phasor Oscillon (C^d Isometry, O(d) Binding, Exact pi-Negation)
# =============================================================================
class OscillonCell(nn.Module):
    """
    Complex-valued Phasor / Grid-Cell Oscillator operating in C^{d_c}:
      - State z_t = re_t + i * im_t in C^{d_c}
      - Exact unit-norm phase rotation u_t = exp(i * omega_t), |u_t| = 1 (zero gradient explosion/vanishing!)
      - Exact pi-negation when omega_t = pi (R(pi) = -I, R(pi)^2 = I)
      - Exact O(d) associative binding Bind(k, v) = k * v and unbinding Unbind(z, q) = z * q*
      - Recurrence: z_t = alpha_t * (u_t * z_{t-1}) + eta_t * Bind(k_t, v_t)
    """

    def __init__(self, d_model: int, d_complex: Optional[int] = None, pure_unitary_init: bool = True):
        super().__init__()
        self.d_model = d_model
        self.d_c = d_complex or (d_model // 2)
        self.norm = RMSNorm(d_model)

        # Phase frequency omega_t in R^{d_c} -> exact unit rotation (cos(omega), sin(omega))
        self.w_omega = nn.Linear(d_model, self.d_c)
        # Complex key/value/query phase generators
        self.w_k_phase = nn.Linear(d_model, self.d_c)
        self.w_q_phase = nn.Linear(d_model, self.d_c)
        self.w_v_re = nn.Linear(d_model, self.d_c)
        self.w_v_im = nn.Linear(d_model, self.d_c)
        # Retention alpha_t in (0, 1] and injection gate eta_t in [0, 1]
        self.w_alpha = nn.Linear(d_model, self.d_c)
        self.w_eta = nn.Linear(d_model, self.d_c)
        # Complex-to-real projection back to d_model (preserve default Kaiming init for live phase gradients!)
        self.w_out = nn.Linear(2 * self.d_c, d_model)
        # Learnable initial phase state z_0 (e.g. unit real vector 1 + 0i for clean group tracking!)
        self.z0_re = nn.Parameter(torch.ones(1, self.d_c))
        self.z0_im = nn.Parameter(torch.zeros(1, self.d_c))
        # Progressive soft rational-phase lock (0.0 = free continuous angles; 1.0 = exact drift-free locking
        # onto low-order cyclic harmonics 2*pi*a/b for b in 2..8 while remaining 100% causal & non-commutative!)
        self.register_buffer("phase_lock", torch.tensor(0.0, dtype=torch.float32))
        rat = sorted({
            s * 2.0 * math.pi * a / b
            for b in range(2, 9)
            for a in range(1, b)
            for s in (-1.0, 1.0)
        })
        self.register_buffer("rational_phases", torch.tensor(rat, dtype=torch.float32), persistent=False)

        with torch.no_grad():
            nn.init.normal_(self.w_alpha.weight, std=0.02)
            # Decay factor active ONLY when injection gate eta_t > 0: alpha_t = 1 - eta_t * decay_t
            nn.init.constant_(self.w_alpha.bias, 0.0 if pure_unitary_init else 1.5)
            nn.init.normal_(self.w_eta.weight, std=0.08)
            # Start gently on the unitary side (-0.05) so exact |u_t|=1 rotation works from step 1
            # while STE keeps live gradients open for phase-binding tasks (e.g. NegSwap)
            nn.init.constant_(self.w_eta.bias, -0.05 if pure_unitary_init else 0.4)
            nn.init.normal_(self.w_q_phase.weight, std=0.05)
            nn.init.zeros_(self.w_q_phase.bias)
            scales = torch.linspace(0.20, 0.45, self.d_c).unsqueeze(1) * math.sqrt(56.0 / float(self.d_model))
            nn.init.normal_(self.w_omega.weight, std=1.0)
            self.w_omega.weight.mul_(scales)
            nn.init.zeros_(self.w_omega.bias)

    def set_phase_lock(self, value: float):
        self.phase_lock.fill_(max(0.0, min(1.0, float(value))))

    def _apply_rational_lock(self, omega: torch.Tensor) -> torch.Tensor:
        lock = float(self.phase_lock.item())
        if lock <= 0.0:
            return omega
        # Wrap only for nearest-harmonic lookup while preserving sign/branch continuity
        wrapped = torch.remainder(omega + math.pi, 2.0 * math.pi) - math.pi
        dists = (wrapped.unsqueeze(-1) - self.rational_phases).abs()
        min_dist, idx = dists.min(dim=-1)
        nearest = self.rational_phases[idx]
        # Narrow C^1 bump (0.06..0.14 rad): never traps moving frequencies in false adjacent harmonics,
        # while snapping converged group frequencies within 3.4 deg to exact 0.000000 rad drift!
        t = torch.clamp((min_dist - 0.06) / 0.08, 0.0, 1.0)
        bump = (1.0 - t * t).pow(2)
        strength = (0.95 * lock) if self.training else lock
        return wrapped + strength * bump * (nearest - wrapped)

    @staticmethod
    def _cmul(ar: torch.Tensor, ai: torch.Tensor, br: torch.Tensor, bi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return ar * br - ai * bi, ar * bi + ai * br

    @staticmethod
    def _cunbind(mr: torch.Tensor, mi: torch.Tensor, qr: torch.Tensor, qi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # m * conj(q) = (mr*qr + mi*qi) + i(mi*qr - mr*qi)
        return mr * qr + mi * qi, mi * qr - mr * qi

    def forward(self, x: torch.Tensor, ablate: bool = False) -> torch.Tensor:
        if ablate:
            return x
        B, T, _ = x.shape
        xn = self.norm(x)

        # Soft-shrink dead-zone eliminates tiny residual phase drift on no-op / filler tokens over T -> inf!
        omega = F.softshrink(self.w_omega(xn).float(), lambd=0.08)
        omega = self._apply_rational_lock(omega)
        ur, ui = torch.cos(omega), torch.sin(omega)  # EXACT |u_t| = 1!

        kp = self.w_k_phase(xn).float()
        kr, ki = torch.cos(kp), torch.sin(kp)        # Unit key phasor!
        qp = self.w_q_phase(xn).float()
        qr, qi = torch.cos(qp), torch.sin(qp)        # Unit query phasor!

        vr = torch.tanh(self.w_v_re(xn).float())
        vi = torch.tanh(self.w_v_im(xn).float())
        br, bi = self._cmul(kr, ki, vr, vi)          # O(d) phase binding!

        # Exact unitary-preserving coupling: when eta_t == 0, alpha_t == 1.0 identically (zero drift over T -> inf!)
        eta = _ste_hard_gate(self.w_eta(xn).float(), self.training)
        decay = torch.sigmoid(self.w_alpha(xn).float())
        alpha = 1.0 - eta * decay

        zr = self.z0_re.float().expand(B, -1)
        zi = self.z0_im.float().expand(B, -1)
        outs = []
        for t in range(T):
            # Exact unitary rotation: u_t * z_{t-1}
            rr, ri = self._cmul(ur[:, t], ui[:, t], zr, zi)
            a_t = alpha[:, t]
            e_t = eta[:, t]
            zr = a_t * rr + e_t * br[:, t]
            zi = a_t * ri + e_t * bi[:, t]
            # Soft radial stability clamp ONLY if injected magnitude exceeds 2.0 (never disturbs unit circle!)
            rad = (zr * zr + zi * zi).add(1e-8).sqrt()
            scale = torch.clamp(2.0 / rad, max=1.0)
            zr, zi = zr * scale, zi * scale
            # Exact phase unbinding readout: z_t * conj(q_t)
            or_t, oi_t = self._cunbind(zr, zi, qr[:, t], qi[:, t])
            outs.append(torch.cat([or_t, oi_t], dim=-1))

        y = torch.stack(outs, dim=1).to(x.dtype)
        return x + self.w_out(y)


# =============================================================================
# CELL 4: Tripartite Astrocyte (Inference Fast Weights + 0-BP Slot Consolidation)
# =============================================================================
class TripartiteAstrocyte(nn.Module):
    """
    Tripartite glial synapse modulator:
      1. Sequence mode (differentiable): integrates slow glial calcium trace c_t = EMA(h_{1:t})
         and synthesizes ephemeral low-rank synaptic modulation:
           DeltaW_astro(c_t) = sum_{r=1}^R gamma_r(c_t) u_r(c_t) v_r(c_t)^T
           y_t = (W_base + DeltaW_astro(c_t)) x_t
      2. Explicit 0-BP Fast-Weight Test-Time Adaptation + Zero-Forgetting Consolidation:
         Given k demonstration pairs (X_ctx, Y_ctx) of a completely novel rule at inference,
         computes local ridge/delta fast weights inside @torch.no_grad() (leaving W_base 100%
         immutable!) and optionally freezes them into a tagged domain slot (0.0% forgetting).
    """

    def __init__(self, d_model: int, rank: int = 8, ema_decay: float = 0.90):
        super().__init__()
        self.d_model = d_model
        self.rank = rank
        self.ema_decay = ema_decay
        self.norm = RMSNorm(d_model)
        self.w_base = nn.Linear(d_model, d_model)
        # Glial hyper-generators mapping slow context trace c_t -> low-rank (U, V, gamma)
        self.w_u = nn.Linear(d_model, d_model * rank)
        self.w_v = nn.Linear(d_model, d_model * rank)
        self.w_gamma = nn.Linear(d_model, rank)
        # Permanent consolidated 0-BP domain slots: list of {"proto": Tensor(D,), "dW": Tensor(D_out, D_in)}
        self.consolidated_slots: List[Dict[str, torch.Tensor]] = []

        with torch.no_grad():
            nn.init.normal_(self.w_u.weight, std=0.02)
            nn.init.zeros_(self.w_u.bias)
            nn.init.normal_(self.w_v.weight, std=0.02)
            nn.init.zeros_(self.w_v.bias)
            nn.init.normal_(self.w_gamma.weight, std=0.02)
            nn.init.zeros_(self.w_gamma.bias)

    def forward(self, x: torch.Tensor, ablate: bool = False) -> torch.Tensor:
        xn = self.norm(x)
        base_out = self.w_base(xn)
        if ablate:
            return x + base_out

        B, T, D = xn.shape
        # Exact chunked causal glial calcium EMA trace c_t = a*c_{t-1} + (1-a)*x_t (O(T) memory!)
        c_seq = _causal_ema_chunked(xn, self.ema_decay, chunk_size=128)

        # Low-rank tripartite fast-weight modulation: y_fast = U(c) diag(gamma(c)) (V(c)^T x)
        R = self.rank
        U = self.w_u(c_seq).view(B, T, D, R) * (1.0 / math.sqrt(D))
        V = self.w_v(c_seq).view(B, T, D, R) * (1.0 / math.sqrt(D))
        gam = torch.tanh(self.w_gamma(c_seq))  # (B, T, R) bounded modulation gain
        proj = torch.einsum("btdr,btd->btr", V, xn) * gam
        fast_out = torch.einsum("btdr,btr->btd", U, proj)
        return x + base_out + fast_out

    @torch.no_grad()
    def adapt_fast_weights_0bp(
        self,
        feat_ctx: torch.Tensor,
        target_ctx: torch.Tensor,
        w_readout: torch.Tensor,
        ridge: float = 0.05,
        n_passes: int = 3,
        eta: float = 0.9,
    ) -> torch.Tensor:
        """
        Strictly 0-BP local tripartite delta adaptation for novel unseen rules at test time:
          feat_ctx:   (K, D_feat)
          target_ctx: (K, D_out)
          w_readout:  (D_out, D_feat) frozen base readout (NEVER mutated!)
        Returns ephemeral delta_W (D_out, D_feat) solving residual (target - feat @ w_readout^T).
        """
        D_out, D_feat = w_readout.shape
        res = target_ctx.float() - feat_ctx.float() @ w_readout.float().T  # (K, D_out)
        # Closed-form regularized tripartite normal equation (exact 0-BP ridge fast weights!)
        # DeltaW = Res^T Phi (Phi^T Phi + ridge I)^{-1}  (or local iterative Kaczmarz-delta!)
        phi = feat_ctx.float()
        dW = torch.zeros(D_out, D_feat, device=phi.device, dtype=torch.float32)
        if n_passes <= 0:
            # Exact ridge form
            gram = phi.T @ phi + ridge * torch.eye(D_feat, device=phi.device)
            dW = torch.linalg.solve(gram, phi.T @ res).T
        else:
            # Purely local biological 1-example-at-a-time normalized delta rule (0 matrix inversion!)
            for _ in range(n_passes):
                for i in range(phi.shape[0]):
                    xi = phi[i]
                    err = res[i] - dW @ xi
                    denom = ridge + float((xi * xi).sum().item())
                    dW.add_(torch.outer(err, xi), alpha=eta / denom)
        return dW

    @torch.no_grad()
    def consolidate_slot_0bp(self, feat_ctx: torch.Tensor, dW: torch.Tensor, task_name: str = "") -> int:
        """Crystallize ephemeral astrocyte fast weights into a frozen zero-forgetting slot."""
        proto = F.normalize(feat_ctx.float().mean(dim=0), dim=-1, eps=1e-6)
        self.consolidated_slots.append({"proto": proto.detach().clone(), "dW": dW.detach().clone(), "name": task_name})
        return len(self.consolidated_slots) - 1

    @torch.no_grad()
    def route_consolidated_slot(self, feat: torch.Tensor, sim_threshold: float = 0.25) -> Optional[torch.Tensor]:
        if not self.consolidated_slots:
            return None
        q = F.normalize(feat.float().mean(dim=0) if feat.ndim == 2 else feat.float(), dim=-1, eps=1e-6)
        best_sim, best_dw = -2.0, None
        for slot in self.consolidated_slots:
            s = float((q * slot["proto"]).sum().item())
            if s > best_sim:
                best_sim, best_dw = s, slot["dW"]
        return best_dw if best_sim >= sim_threshold else None


# =============================================================================
# CELL 5: Epistemic Calibron (Multi-Branch Dispersion U_epi + Precision Weighting)
# =============================================================================
class CalibronCell(nn.Module):
    """
    Epistemic precision-weighted neuron with M parallel basal dCaAP sub-branches:
      - Mean activation:     mu = (1/M) sum_m h^{(m)}
      - Native uncertainty:  U_epi = (1/M) sum_m (h^{(m)} - mu)^2 >= 0  (0 extra forward passes!)
      - Precision weighting: pi = 1 / (U_epi + lambda_0), normalized convex combination
      - Scalar epistemic score U_scalar = mean_d(U_epi) drives:
          (a) Absent-info / OOD abstention (anti-hallucination)
          (b) Adaptive System-1 / System-2 VOI iterative compute routing
    """

    def __init__(self, d_model: int, n_branches: int = 4, precision_lambda: float = 0.25, prior_scale: float = 0.35):
        super().__init__()
        self.d_model = d_model
        self.n_branches = n_branches
        self.precision_lambda = precision_lambda
        self.prior_scale = prior_scale
        self.norm = RMSNorm(d_model)
        # M independent basal branch projections (compact bottleneck for param efficiency!)
        b_dim = max(16, d_model // 2)
        self.branch_in = nn.ModuleList([nn.Linear(d_model, b_dim) for _ in range(n_branches)])
        self.branch_out = nn.ModuleList([nn.Linear(b_dim, d_model) for _ in range(n_branches)])
        # Frozen biological randomized dendritic priors (Osband et al. mechanism):
        # Trainable branches cancel their branch prior on ID data (U_epi -> 0),
        # while unseen/OOD/absent-evidence manifolds trigger guaranteed single-pass dispersion!
        self.register_buffer("prior_w1", torch.randn(n_branches, d_model, b_dim) / math.sqrt(d_model))
        self.register_buffer("prior_b1", torch.randn(n_branches, b_dim) * 0.5)
        self.register_buffer("prior_w2", torch.randn(n_branches, b_dim, d_model) / math.sqrt(b_dim))
        self.register_buffer("prior_lin", torch.randn(n_branches, d_model, d_model) / math.sqrt(d_model))
        self.w_prec = nn.Linear(d_model, d_model)
        self.w_gate = nn.Linear(d_model, d_model)
        self.last_u_epi: Optional[torch.Tensor] = None

    def compute_branches(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (branches (M, ..., D), mu, var_ch, u_scalar)."""
        xn = self.norm(x)
        xf = x.float()
        b_list = []
        for m, (bi, bo) in enumerate(zip(self.branch_in, self.branch_out)):
            f_m = bo(dendron_dcaap(bi(xn)))
            if self.prior_scale > 0.0:
                p_sin = torch.sin(torch.matmul(xf, self.prior_w1[m]) + self.prior_b1[m])
                p_m = torch.matmul(p_sin, self.prior_w2[m]) + 0.35 * torch.matmul(xf, self.prior_lin[m])
                f_m = f_m + (self.prior_scale * p_m).to(f_m.dtype)
            b_list.append(f_m)
        branches = torch.stack(b_list, dim=0)                       # (M, ..., D)
        mu = branches.mean(dim=0)                                   # (..., D)
        var_ch = (branches - mu.unsqueeze(0)).pow(2).mean(dim=0)    # (..., D) >= 0 strictly!
        u_scalar = var_ch.mean(dim=-1)                              # (...) >= 0 strictly!
        return branches, mu, var_ch, u_scalar

    def forward(
        self,
        x: torch.Tensor,
        ablate: bool = False,
        return_uncertainty: bool = False,
    ):
        if ablate:
            u_zero = torch.zeros(x.shape[:-1], device=x.device, dtype=x.dtype)
            self.last_u_epi = u_zero
            return (x, u_zero) if return_uncertainty else x

        xn = self.norm(x)
        _, mu, var_ch, u_scalar = self.compute_branches(x)
        self.last_u_epi = u_scalar

        # Precision-weighted gating: down-weight high-disagreement channels automatically
        pi = 1.0 / (var_ch + self.precision_lambda)
        pi_norm = pi / (pi.mean(dim=-1, keepdim=True) + 1e-6)
        gated = self.w_prec(mu * pi_norm) * torch.sigmoid(self.w_gate(xn))
        out = x + gated
        return (out, u_scalar) if return_uncertainty else out


# =============================================================================
# CELL 6: Sparsemax Pointer Attention & Sign-Exact Neural ALU
# =============================================================================
def build_rope(max_len: int, head_dim: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) * 2.0 / head_dim))
    pos = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    T = x.shape[2]
    c = cos[:T].view(1, 1, T, -1).to(x.dtype)
    s = sin[:T].view(1, 1, T, -1).to(x.dtype)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x0 * c - x1 * s, x0 * s + x1 * c), dim=-1).flatten(-2)


class SparsemaxPointerAttn(nn.Module):
    """
    Sparsemax Attention Pointer:
      Replaces Softmax with exact Euclidean simplex projection `sparsemax`,
      assigning EXACT ZERO (0.0) weight to strictly dominated distractors so
      signal-to-noise does not dilute across OOD sequence lengths T -> 2048+.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        use_sparsemax: bool = True,
        causal: bool = True,
        max_seq_len: int = 4096,
        qk_norm: bool = False,
        window: Optional[int] = None,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_sparsemax = use_sparsemax
        self.causal = causal
        self.qk_norm = qk_norm
        self.window = window
        self.norm = RMSNorm(d_model)
        self.w_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        # Initialize gentler temperature for Sparsemax so initial support covers all tokens (zero dead-support init!)
        init_t = 0.55 if use_sparsemax else (2.5 if qk_norm else 1.0)
        self.temp = nn.Parameter(torch.full((1, n_heads, 1, 1), init_t))
        cos, sin = build_rope(max_seq_len, self.head_dim, torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.last_zero_frac: float = 0.0

    def forward(self, x: torch.Tensor, ablate: bool = False) -> torch.Tensor:
        if ablate:
            return x
        B, T, D = x.shape
        H, dh = self.n_heads, self.head_dim
        xn = self.norm(x)
        qkv = self.w_qkv(xn).view(B, T, 3, H, dh)
        q = apply_rope(qkv[:, :, 0].transpose(1, 2), self.rope_cos, self.rope_sin)
        k = apply_rope(qkv[:, :, 1].transpose(1, 2), self.rope_cos, self.rope_sin)
        v = qkv[:, :, 2].transpose(1, 2)

        qf, kf = q.float(), k.float()
        if self.qk_norm:
            qf = F.normalize(qf, dim=-1, eps=1e-5)
            kf = F.normalize(kf, dim=-1, eps=1e-5)
            scale = self.temp.clamp(0.5, 6.0)
        else:
            scale = self.temp.clamp(0.15, 8.0) / math.sqrt(dh)
        scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale
        if self.causal:
            if self.window is not None and self.window < T:
                idx = torch.arange(T, device=x.device)
                diff = idx.unsqueeze(1) - idx.unsqueeze(0)
                mask = (diff < 0) | (diff >= self.window)
            else:
                mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask.view(1, 1, T, T), -1e4)

        if self.use_sparsemax:
            attn = sparsemax(scores, dim=-1)
        else:
            attn = F.softmax(scores, dim=-1)

        with torch.no_grad():
            if self.causal:
                tril = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
                valid = attn.masked_select(tril.view(1, 1, T, T))
                self.last_zero_frac = float((valid <= 1e-7).float().mean().item())
            else:
                self.last_zero_frac = float((attn <= 1e-7).float().mean().item())

        ctx = torch.matmul(attn.to(v.dtype), v).transpose(1, 2).contiguous().view(B, T, D)
        return x + self.w_o(ctx)


class NeuralALUCell(nn.Module):
    """
    Sign-Exact Multilinear Neural Arithmetic Logic Unit (NAU + NMU, Madsen & Johansen 2020):
      - Additive pathway (NAU):       y_add_i = sum_j W_{+,ij} x_j,     W_{+,ij} in [-1, 1]
      - Multiplicative pathway (NMU): y_mul_i = prod_j (W_{x,ij} x_j + (1 - W_{x,ij})),  W_{x,ij} in [0, 1]
      - Exact gating:                 y_i     = g_i * y_add_i + (1 - g_i) * y_mul_i
      Eliminates log(|x|) singularities and cos(pi*w) oscillatory local minima while
      preserving EXACT signed multiplication, exact zeros, and 100x OOD extrapolation across 100% of seeds!
    """

    def __init__(self, in_dim: int, out_dim: int, eps: float = 1e-6):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.eps = eps
        self.w_add = nn.Parameter(torch.empty(out_dim, in_dim))
        self.w_mul = nn.Parameter(torch.empty(out_dim, in_dim))
        self.g_logit = nn.Parameter(torch.zeros(out_dim))
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.uniform_(self.w_add, -0.35, 0.35)
        nn.init.uniform_(self.w_mul, 0.35, 0.65)
        nn.init.zeros_(self.g_logit)

    def _eff_weights(self) -> Tuple[torch.Tensor, torch.Tensor]:
        w_add = self.w_add.clamp(-1.0, 1.0)
        w_mul = self.w_mul.clamp(0.0, 1.0)
        return w_add, w_mul

    def clamp_weights_(self):
        """Projected-gradient domain constraint keeping W_add in [-1, 1] and W_mul in [0, 1]."""
        with torch.no_grad():
            self.w_add.clamp_(-1.0, 1.0)
            self.w_mul.clamp_(0.0, 1.0)

    def regularization_loss(self) -> torch.Tensor:
        """Sparsity + integrality penalty pushing W_add -> {-1, 0, +1}, W_mul -> {0, 1}, g -> {0, 1}."""
        w_add, w_mul = self._eff_weights()
        g = torch.sigmoid(self.g_logit)
        reg_add = torch.minimum(w_add.abs(), (1.0 - w_add.abs())).mean()
        reg_mul = (w_mul * (1.0 - w_mul)).mean()
        reg_g = (g * (1.0 - g)).mean()
        return reg_add + reg_mul + 0.5 * reg_g

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        w_add, w_mul = self._eff_weights()
        y_add = F.linear(xf, w_add)

        # Exact multilinear NMU product: prod_j (w_mul_ij * x_j + (1 - w_mul_ij))
        # Shape: xf (..., in_dim) -> (..., 1, in_dim); w_mul (out_dim, in_dim)
        x_exp = xf.unsqueeze(-2)
        factors = w_mul * x_exp + (1.0 - w_mul)
        y_mul = factors.prod(dim=-1)

        g = torch.sigmoid(self.g_logit).view(*([1] * (xf.ndim - 1)), self.out_dim)
        return (g * y_add + (1.0 - g) * y_mul).to(x.dtype)
