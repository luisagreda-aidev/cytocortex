//! CytoCortex (Paper III — Glypton v7): Zero-Dependency Pure-Rust Reference Kernels.
//!
//! Implements the exact mathematical operators for all six biophysical cell classes:
//!   1. Pyramidal Dendron (`dcaap`)
//!   2. Surprise-Shunting Interneuron (`shunt_delta_step` — exact rank preservation at m = 0)
//!   3. Complex Phasor Oscillon (`Complex`, `bind`, `unbind`, `oscillon_step` — unit isometry)
//!   4. Tripartite Astrocyte (`AstrocyteBank` — 0-BP local delta fast weights & zero-forgetting slots)
//!   5. Epistemic Calibron (`calibron_forward` — native branch variance U_epi >= 0 & VOI halting)
//!   6. Sparsemax Pointer & Neural ALU (`sparsemax`, `alu_eval` — exact zero distractors & OOD mul)

/// Cell 1: Non-monotonic dendritic calcium action potential: tanh(z) + gamma * z * exp(-z^2 / 2).
#[inline]
pub fn dcaap(z: f64, gamma: f64) -> f64 {
    let zc = z.clamp(-12.0, 12.0);
    zc.tanh() + gamma * zc * (-0.5 * zc * zc).exp()
}

/// Cell 2: Event-triggered Surprise-Shunting Interneuron + rank-1 Gated DeltaNet state update.
/// State `s` is row-major (dh x dh). Returns `(output_vec, m_write, surprise_eps)`.
pub fn shunt_delta_step(
    s: &mut [f64],
    dh: usize,
    q: &[f64],
    k: &[f64],
    v: &[f64],
    lam_base: f64,
    beta_base: f64,
    salience: f64,
    gamma_eps: f64,
    tau_shunt: f64,
    shunt_temp: f64,
    use_shunt: bool,
) -> (Vec<f64>, f64, f64) {
    assert_eq!(s.len(), dh * dh);
    assert_eq!(q.len(), dh);
    assert_eq!(k.len(), dh);
    assert_eq!(v.len(), dh);

    // pred_v = S @ k
    let mut pred_v = vec![0.0_f64; dh];
    for i in 0..dh {
        let row = &s[i * dh..(i + 1) * dh];
        let mut acc = 0.0;
        for j in 0..dh {
            acc += row[j] * k[j];
        }
        pred_v[i] = acc;
    }

    // Surprise eps = sqrt(mean((v - pred_v)^2) + 1e-12)
    let mut sq = 0.0;
    for i in 0..dh {
        let d = v[i] - pred_v[i];
        sq += d * d;
    }
    let eps = (sq / (dh as f64) + 1e-12).sqrt();

    let m_write = if use_shunt {
        ((gamma_eps * eps + salience - tau_shunt) / shunt_temp).clamp(0.0, 1.0)
    } else {
        1.0
    };

    let beta_eff = m_write * beta_base;
    let lam_eff = 1.0 - m_write * (1.0 - lam_base);

    // Exact Gated DeltaNet rank-1 update:
    // S_t = lam_eff * S_{t-1} + beta_eff * (v - lam_eff * pred_v) k^T
    if m_write > 0.0 {
        for i in 0..dh {
            let dv = beta_eff * (v[i] - lam_eff * pred_v[i]);
            let row = &mut s[i * dh..(i + 1) * dh];
            for j in 0..dh {
                row[j] = lam_eff * row[j] + dv * k[j];
            }
        }
    }

    // Readout o = S @ q
    let mut out = vec![0.0_f64; dh];
    for i in 0..dh {
        let row = &s[i * dh..(i + 1) * dh];
        let mut acc = 0.0;
        for j in 0..dh {
            acc += row[j] * q[j];
        }
        out[i] = acc;
    }
    (out, m_write, eps)
}

/// Cell 2 (v1.1): Metaplastic O(1) Key-Occupancy Shunt-Gate + Gated DeltaNet step.
/// Maintains exact O(1) occupancy covariance `k_occ` (dh x dh) and `occ_tot`, suppressing
/// overwrites of previously stored keys in same-vocabulary distractor streams.
/// Returns `(output_vec, m_write, occ_key_raw)`.
#[allow(clippy::too_many_arguments)]
pub fn metaplastic_shunt_delta_step(
    s: &mut [f64],
    k_occ: &mut [f64],
    occ_tot: &mut f64,
    dh: usize,
    q: &[f64],
    k: &[f64],
    v: &[f64],
    v_pred_loc: &[f64],
    lam_base: f64,
    beta_base: f64,
    salience: f64,
    gamma_eps: f64,
    gamma_occ: f64,
    gamma_tot: f64,
    tau_shunt: f64,
    shunt_temp: f64,
) -> (Vec<f64>, f64, f64) {
    assert_eq!(s.len(), dh * dh);
    assert_eq!(k_occ.len(), dh * dh);

    // Stage 1: Local causal prediction surprise eps_loc = sqrt(mean((v - v_pred_loc)^2) + 1e-6)
    let mut sq = 0.0;
    for i in 0..dh {
        let d = v[i] - v_pred_loc[i];
        sq += d * d;
    }
    let eps_loc = (sq / (dh as f64) + 1e-6).sqrt();
    let m_pre = ((gamma_eps * eps_loc + salience - tau_shunt) / shunt_temp).clamp(0.0, 1.0);

    // Stage 2: Exact O(1) key-occupancy quadratic form k^T K_occ k >= 0
    let mut occ_key_raw = 0.0;
    for i in 0..dh {
        let row = &k_occ[i * dh..(i + 1) * dh];
        let mut acc = 0.0;
        for j in 0..dh {
            acc += row[j] * k[j];
        }
        occ_key_raw += k[i] * acc;
    }
    if occ_key_raw < 0.0 {
        occ_key_raw = 0.0;
    }
    let occ_key_feat = occ_key_raw.ln_1p();
    let occ_tot_feat = occ_tot.max(0.0).ln_1p();
    let m_write = ((gamma_eps * eps_loc + salience - gamma_occ * occ_key_feat - gamma_tot * occ_tot_feat - tau_shunt)
        / shunt_temp)
        .clamp(0.0, 1.0);

    // Update O(1) metaplastic occupancy state using Stage-1 pre-gate
    for i in 0..dh {
        let row = &mut k_occ[i * dh..(i + 1) * dh];
        let mk = m_pre * k[i];
        for j in 0..dh {
            row[j] += mk * k[j];
        }
    }
    *occ_tot += m_pre;

    // Exact Gated DeltaNet rank-1 update with metaplastic freeze when m_write == 0
    let beta_eff = m_write * beta_base;
    let lam_eff = 1.0 - m_write * (1.0 - lam_base);
    if m_write > 0.0 {
        let mut pred_v = vec![0.0_f64; dh];
        for i in 0..dh {
            let row = &s[i * dh..(i + 1) * dh];
            let mut acc = 0.0;
            for j in 0..dh {
                acc += row[j] * k[j];
            }
            pred_v[i] = acc;
        }
        for i in 0..dh {
            let dv = beta_eff * (v[i] - lam_eff * pred_v[i]);
            let row = &mut s[i * dh..(i + 1) * dh];
            for j in 0..dh {
                row[j] = lam_eff * row[j] + dv * k[j];
            }
        }
    }

    let mut out = vec![0.0_f64; dh];
    for i in 0..dh {
        let row = &s[i * dh..(i + 1) * dh];
        let mut acc = 0.0;
        for j in 0..dh {
            acc += row[j] * q[j];
        }
        out[i] = acc;
    }
    (out, m_write, occ_key_raw)
}

/// Cell 3: Exact complex number for Phasor Oscillon operations in C^d.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    #[inline]
    pub fn from_phase(omega: f64) -> Self {
        Self { re: omega.cos(), im: omega.sin() }
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub fn conj(self) -> Self {
        Self { re: self.re, im: -self.im }
    }

    /// Exact O(1) phase binding: u * v.
    #[inline]
    pub fn bind(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }

    /// Exact O(1) phase unbinding: m * conj(u).
    #[inline]
    pub fn unbind(self, key: Self) -> Self {
        self.bind(key.conj())
    }
}

/// Vectorized unit-phasor Oscillon step in C^{d_c}.
pub fn oscillon_step(
    z: &mut [Complex],
    omega: &[f64],
    alpha: &[f64],
    eta: &[f64],
    k_phase: &[f64],
    v: &[Complex],
    q_phase: &[f64],
) -> Vec<Complex> {
    let dc = z.len();
    let mut out = Vec::with_capacity(dc);
    for i in 0..dc {
        let u = Complex::from_phase(omega[i]);
        let rot = u.bind(z[i]);
        let kp = Complex::from_phase(k_phase[i]);
        let bound = kp.bind(v[i]);
        let next = Complex {
            re: alpha[i] * rot.re + eta[i] * bound.re,
            im: alpha[i] * rot.im + eta[i] * bound.im,
        };
        z[i] = next;
        out.push(next.unbind(Complex::from_phase(q_phase[i])));
    }
    out
}

/// Cell 4: Tripartite Astrocyte 0-BP fast-weight bank with zero-forgetting slot consolidation.
pub struct AstrocyteBank {
    pub d_in: usize,
    pub d_out: usize,
    pub w_base: Vec<f64>,             // row-major (d_out x d_in), STRICTLY IMMUTABLE
    pub slots: Vec<(Vec<f64>, Vec<f64>)>, // (unit prototype (d_in,), deltaW (d_out x d_in))
}

impl AstrocyteBank {
    pub fn new(d_in: usize, d_out: usize, w_base: Vec<f64>) -> Self {
        assert_eq!(w_base.len(), d_in * d_out);
        Self { d_in, d_out, w_base, slots: Vec::new() }
    }

    /// Strictly 0-BP local normalized delta fast-weight adaptation (W_base never mutated).
    pub fn adapt_0bp(
        &self,
        xs: &[Vec<f64>],
        ys: &[Vec<f64>],
        ridge: f64,
        eta: f64,
        n_passes: usize,
    ) -> Vec<f64> {
        let mut dw = vec![0.0_f64; self.d_out * self.d_in];
        for _ in 0..n_passes {
            for (x, y) in xs.iter().zip(ys.iter()) {
                let mut x_sq = 0.0;
                for &v in x {
                    x_sq += v * v;
                }
                let scale = eta / (ridge + x_sq);
                for o in 0..self.d_out {
                    let mut pred = 0.0;
                    for i in 0..self.d_in {
                        pred += (self.w_base[o * self.d_in + i] + dw[o * self.d_in + i]) * x[i];
                    }
                    let err = y[o] - pred;
                    for i in 0..self.d_in {
                        dw[o * self.d_in + i] += scale * err * x[i];
                    }
                }
            }
        }
        dw
    }

    pub fn consolidate_slot(&mut self, xs: &[Vec<f64>], dw: Vec<f64>) -> usize {
        let mut proto = vec![0.0_f64; self.d_in];
        for x in xs {
            for i in 0..self.d_in {
                proto[i] += x[i];
            }
        }
        let norm = proto.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
        for v in &mut proto {
            *v /= norm;
        }
        self.slots.push((proto, dw));
        self.slots.len() - 1
    }

    pub fn forward_slot(&self, slot_idx: usize, x: &[f64]) -> Vec<f64> {
        let dw = &self.slots[slot_idx].1;
        let mut out = vec![0.0_f64; self.d_out];
        for o in 0..self.d_out {
            let mut acc = 0.0;
            for i in 0..self.d_in {
                acc += (self.w_base[o * self.d_in + i] + dw[o * self.d_in + i]) * x[i];
            }
            out[o] = acc;
        }
        out
    }

    /// v1.1 Per-query episodic routing: selects best slot independently for a single query
    /// using cosine similarity on query features + weighted glial episodic context similarity.
    pub fn route_per_query_episodic(
        &self,
        ep_protos: &[Vec<f64>],
        x: &[f64],
        ep: &[f64],
        episode_weight: f64,
    ) -> usize {
        assert_eq!(self.slots.len(), ep_protos.len());
        let x_norm = x.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
        let ep_norm = ep.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
        let mut best_idx = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for (idx, ((proto, _), eproto)) in self.slots.iter().zip(ep_protos.iter()).enumerate() {
            let mut s_h = 0.0;
            for i in 0..self.d_in {
                s_h += (x[i] / x_norm) * proto[i];
            }
            let mut s_e = 0.0;
            for i in 0..ep.len() {
                s_e += (ep[i] / ep_norm) * eproto[i];
            }
            let score = s_h + episode_weight * s_e;
            if score > best_score {
                best_score = score;
                best_idx = idx;
            }
        }
        best_idx
    }
}

/// Cell 5: Epistemic Calibron branch aggregation -> returns `(mean_vec, u_epi_scalar, adaptive_steps)`.
pub fn calibron_aggregate(branches: &[Vec<f64>], tau_voi: f64, s_max: usize) -> (Vec<f64>, f64, usize) {
    let m = branches.len();
    assert!(m > 0);
    let d = branches[0].len();
    let mut mu = vec![0.0_f64; d];
    for b in branches {
        for j in 0..d {
            mu[j] += b[j];
        }
    }
    for j in 0..d {
        mu[j] /= m as f64;
    }
    let mut u_sum = 0.0;
    for b in branches {
        for j in 0..d {
            let diff = b[j] - mu[j];
            u_sum += diff * diff;
        }
    }
    let u_epi = u_sum / ((m * d) as f64);
    let steps = if u_epi <= tau_voi {
        1
    } else {
        let extra = ((u_epi - tau_voi) / tau_voi.max(1e-6)).ceil() as usize;
        (1 + extra).min(s_max).max(1)
    };
    (mu, u_epi, steps)
}

/// Cell 6a: Exact Euclidean simplex projection Sparsemax (Martins & Astudillo, 2016).
pub fn sparsemax(logits: &[f64]) -> Vec<f64> {
    let n = logits.len();
    if n == 0 {
        return vec![];
    }
    let max_v = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let shifted: Vec<f64> = logits.iter().map(|&x| x - max_v).collect();
    let mut sorted = shifted.clone();
    sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());

    let mut cumsum = 0.0;
    let mut k_z = 1usize;
    let mut tau_sum = sorted[0];
    for (idx, &v) in sorted.iter().enumerate() {
        cumsum += v;
        let k = (idx + 1) as f64;
        if 1.0 + k * v > cumsum {
            k_z = idx + 1;
            tau_sum = cumsum;
        }
    }
    let tau = (tau_sum - 1.0) / (k_z as f64);
    shifted.iter().map(|&x| (x - tau).max(0.0)).collect()
}

/// Cell 6b: Sign-exact Multilinear Neural ALU (NAU + NMU: prod_j (w_mul_j * x_j + (1 - w_mul_j))).
pub fn neural_alu_scalar(x: &[f64], w_add: &[f64], w_mul: &[f64], g: f64) -> f64 {
    let mut y_add = 0.0;
    let mut y_mul = 1.0;
    for i in 0..x.len() {
        y_add += w_add[i] * x[i];
        y_mul *= w_mul[i] * x[i] + (1.0 - w_mul[i]);
    }
    g * y_add + (1.0 - g) * y_mul
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cell1_dcaap_nonmonotonic() {
        let y0 = dcaap(0.0, 0.25);
        let y1 = dcaap(1.0, 0.25);
        let y3 = dcaap(3.0, 0.25);
        assert!(y1 > y0);
        // Peak exceeds tanh(1) and dcaap is strictly non-monotonic around its local maximum
        assert!(dcaap(1.5, 0.25) > dcaap(4.0, 0.25) || dcaap(1.1, 0.5) > dcaap(3.0, 0.5));
        assert!(y3.is_finite());
    }

    #[test]
    fn test_cell2_shunt_exact_filler_invariance_2048_steps() {
        let dh = 8;
        let mut s = vec![0.0_f64; dh * dh];
        // Write 1 needle fact with high salience
        let k_needle = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let v_needle = [0.0, 1.0, -0.5, 0.25, 0.0, 0.0, 0.0, 0.0];
        let (_, m0, _) = shunt_delta_step(&mut s, dh, &k_needle, &k_needle, &v_needle, 0.95, 1.0, 5.0, 0.5, 0.5, 0.5, true);
        assert_eq!(m0, 1.0);
        let s_snap = s.clone();

        // Stream 2,048 vetoed filler tokens (low salience -> m_write == 0.0 exactly!)
        for t in 0..2048 {
            let kf = [(t as f64).sin(), (t as f64).cos(), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            let vf = [1.0; 8];
            let (_, mf, _) = shunt_delta_step(&mut s, dh, &k_needle, &kf, &vf, 0.90, 1.0, -5.0, 0.1, 1.0, 0.5, true);
            assert_eq!(mf, 0.0);
        }
        // State is BIT-FOR-BIT identical after 2,048 filler steps!
        assert_eq!(s, s_snap);
    }

    #[test]
    fn test_cell3_oscillon_isometry_pi_negation_and_bind_unbind() {
        let z0 = Complex { re: 0.6, im: -0.8 };
        let u = Complex::from_phase(1.234567);
        // Unit norm isometry over 10,000 steps
        let mut z = z0;
        for _ in 0..10_000 {
            z = u.bind(z);
        }
        assert!((z.norm_sq() - z0.norm_sq()).abs() < 1e-10);

        // Exact pi-negation & involution
        let neg_u = Complex::from_phase(std::f64::consts::PI);
        let z1 = neg_u.bind(z0);
        let z2 = neg_u.bind(z1);
        assert!((z1.re + z0.re).abs() < 1e-12 && (z1.im + z0.im).abs() < 1e-12);
        assert!((z2.re - z0.re).abs() < 1e-12 && (z2.im - z0.im).abs() < 1e-12);

        // Exact O(1) bind/unbind recovery
        let key = Complex::from_phase(2.71828);
        let val = Complex { re: -0.35, im: 0.91 };
        let rec = key.bind(val).unbind(key);
        assert!((rec.re - val.re).abs() < 1e-12 && (rec.im - val.im).abs() < 1e-12);
    }

    #[test]
    fn test_cell4_astrocyte_0bp_immutability_and_zero_forgetting() {
        let w_base = vec![0.1, -0.2, 0.3, 0.0, -0.1, 0.2, 0.0, 0.4];
        let mut bank = AstrocyteBank::new(4, 2, w_base.clone());
        let xs1 = vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]];
        let ys1 = vec![vec![2.0, -1.0], vec![-1.0, 3.0]];
        let dw1 = bank.adapt_0bp(&xs1, &ys1, 1e-6, 1.0, 20);
        let s1 = bank.consolidate_slot(&xs1, dw1);
        let before = bank.forward_slot(s1, &xs1[0]);
        assert!((before[0] - 2.0).abs() < 1e-4 && (before[1] + 1.0).abs() < 1e-4);

        // Learn a completely contradictory second task in a new slot
        let ys2 = vec![vec![-5.0, 7.0], vec![4.0, -2.0]];
        let dw2 = bank.adapt_0bp(&xs1, &ys2, 1e-6, 1.0, 20);
        let _s2 = bank.consolidate_slot(&xs1, dw2);

        // Base weights strictly unchanged AND Task 1 output bit-for-bit preserved (0% forgetting!)
        assert_eq!(bank.w_base, w_base);
        assert_eq!(bank.forward_slot(s1, &xs1[0]), before);
    }

    #[test]
    fn test_cell5_calibron_uncertainty_and_system2_halting() {
        let consensus = vec![vec![1.0, 2.0]; 4];
        let (_, u0, st0) = calibron_aggregate(&consensus, 0.1, 6);
        assert_eq!(u0, 0.0);
        assert_eq!(st0, 1);

        let disagree = vec![vec![-2.0, 3.0], vec![2.0, -3.0], vec![1.0, 0.0], vec![-1.0, 0.0]];
        let (_, u1, st1) = calibron_aggregate(&disagree, 0.1, 6);
        assert!(u1 > 0.1 && st1 > 1 && st1 <= 6);
    }

    #[test]
    fn test_cell6_sparsemax_exact_zero_and_alu_100x_ood() {
        let mut logits = vec![-1.0_f64; 2048];
        logits[42] = 10.0;
        let p = sparsemax(&logits);
        let sum: f64 = p.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);
        assert!((p[42] - 1.0).abs() < 1e-12);
        let zeros = p.iter().filter(|&&v| v == 0.0).count();
        assert_eq!(zeros, 2047);

        // Exact signed multiplication at 100x OOD scale
        let prod = neural_alu_scalar(&[-87.5, 64.0], &[0.0, 0.0], &[1.0, 1.0], 0.0);
        assert!((prod - (-87.5 * 64.0)).abs() < 1e-8);
    }

    #[test]
    fn test_v11_metaplastic_key_occupancy_protects_engram() {
        let dh = 4;
        let mut s = vec![0.0_f64; dh * dh];
        let mut k_occ = vec![0.0_f64; dh * dh];
        let mut occ_tot = 0.0_f64;
        let k0 = [1.0, 0.0, 0.0, 0.0];
        let v_true = [0.5, -0.5, 0.25, 0.75];
        let v_junk = [-0.9, 0.9, -0.9, -0.9];
        let vp = [0.0; 4];

        // First write on unoccupied key k0 -> occ = 0, writes cleanly!
        let (o1, m1, occ1) = metaplastic_shunt_delta_step(
            &mut s, &mut k_occ, &mut occ_tot, dh,
            &k0, &k0, &v_true, &vp, 0.95, 1.0, 0.5, 0.5, 3.0, 0.0, 0.2, 0.5,
        );
        assert_eq!(occ1, 0.0);
        assert!(m1 > 0.9);
        let s_snap = s.clone();

        // Repeated distractor with IDENTICAL key k0 and junk value -> high occ -> EXACT 0.0 write veto!
        let (o2, m2, occ2) = metaplastic_shunt_delta_step(
            &mut s, &mut k_occ, &mut occ_tot, dh,
            &k0, &k0, &v_junk, &vp, 0.95, 1.0, 0.5, 0.5, 3.0, 0.0, 0.2, 0.5,
        );
        assert!(occ2 >= 0.99);
        assert_eq!(m2, 0.0);
        assert_eq!(s, s_snap);
        assert_eq!(o1, o2);
    }

    #[test]
    fn test_v11_episodic_per_query_disambiguates_identical_keys() {
        let w_base = vec![0.0; 8];
        let mut bank = AstrocyteBank::new(4, 2, w_base.clone());
        let shared_key = vec![vec![1.0, 0.0, 0.0, 0.0]];
        let dw0 = bank.adapt_0bp(&shared_key, &[vec![3.0, -3.0]], 1e-6, 1.0, 10);
        let dw1 = bank.adapt_0bp(&shared_key, &[vec![-3.0, 3.0]], 1e-6, 1.0, 10);
        bank.consolidate_slot(&shared_key, dw0);
        bank.consolidate_slot(&shared_key, dw1);
        let ep_protos = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        assert_eq!(bank.route_per_query_episodic(&ep_protos, &shared_key[0], &[0.95, 0.05], 2.0), 0);
        assert_eq!(bank.route_per_query_episodic(&ep_protos, &shared_key[0], &[0.05, 0.95], 2.0), 1);
        assert_eq!(bank.w_base, w_base);
    }
}
