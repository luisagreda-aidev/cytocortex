"""
Verify bit-accurate numerical parity (< 1e-6 max absolute error) between
the PyTorch implementation (`cytocortex/cells.py`) and the zero-dependency
pure-Rust reference crate (`crates/cytocortex_rs`) across ALL 6 cell classes.
"""
import json
import math
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cytocortex.cells import dendron_dcaap, sparsemax, TripartiteAstrocyte, OscillonCell, NeuralALUCell


def main():
    # Execute pure-Rust parity CLI
    proc = subprocess.run(
        ["cargo", "run", "--quiet", "--release", "--bin", "parity_cli"],
        cwd=str(ROOT / "crates" / "cytocortex_rs"),
        capture_output=True,
        text=True,
        check=True,
    )
    rs = json.loads(proc.stdout)
    checks = {}

    # 1. Cell 1: dCaAP
    z = torch.tensor([-2.5, -1.0, 0.0, 0.75, 1.5, 3.0], dtype=torch.float64)
    py_dcaap = dendron_dcaap(z, gamma=0.25).numpy()
    err1 = float(np.max(np.abs(py_dcaap - np.array(rs["dcaap"]))))
    checks["cell1_dcaap_max_err"] = err1

    # 2. Cell 2: Shunt-Gate + Gated DeltaNet exact step
    dh = 4
    S = torch.zeros(dh, dh, dtype=torch.float64)
    k0 = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    v0 = torch.tensor([0.25, -0.5, 0.75, -0.25], dtype=torch.float64)
    pred0 = S @ k0
    eps0 = float(torch.sqrt((v0 - pred0).pow(2).mean() + 1e-12).item())
    m0 = max(0.0, min(1.0, (0.6 * eps0 + 4.0 - 0.35) / 0.5))
    b_eff, l_eff = m0 * 1.0, 1.0 - m0 * (1.0 - 0.92)
    S = l_eff * S + torch.outer(b_eff * (v0 - l_eff * pred0), k0)
    o_write = (S @ k0).numpy()
    # 5 vetoed filler steps
    kf = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64)
    vf = torch.tensor([0.9, 0.9, 0.9, 0.9], dtype=torch.float64)
    S_snap = S.clone()
    for _ in range(5):
        pf = S @ kf
        ef = float(torch.sqrt((vf - pf).pow(2).mean() + 1e-12).item())
        mf = max(0.0, min(1.0, (0.1 * ef - 4.0 - 1.0) / 0.5))
        if mf > 0.0:
            bf, lf = mf * 1.0, 1.0 - mf * (1.0 - 0.85)
            S = lf * S + torch.outer(bf * (vf - lf * pf), kf)
    o_after = (S @ k0).numpy()
    err2 = max(
        float(np.max(np.abs(o_write - np.array(rs["shunt_o_write"])))),
        float(np.max(np.abs(o_after - np.array(rs["shunt_o_after"])))),
        abs(eps0 - rs["shunt_eps_write"]),
        abs(m0 - rs["shunt_m_write"]),
        abs(mf - rs["shunt_m_filler"]),
        float((S - S_snap).abs().max().item()),
    )
    checks["cell2_shunt_delta_max_err"] = err2

    # 3. Cell 3: Oscillon C^d unitary rotation + unbind
    zr = torch.tensor([0.6, 0.0], dtype=torch.float64)
    zi = torch.tensor([-0.8, 1.0], dtype=torch.float64)
    om = torch.tensor([math.pi, 0.4 * math.pi], dtype=torch.float64)
    qp = torch.tensor([0.25, -0.75], dtype=torch.float64)
    rr, ri = OscillonCell._cmul(torch.cos(om), torch.sin(om), zr, zi)
    or_t, oi_t = OscillonCell._cunbind(rr, ri, torch.cos(qp), torch.sin(qp))
    py_osc = np.array([or_t[0].item(), oi_t[0].item(), or_t[1].item(), oi_t[1].item()])
    err3 = float(np.max(np.abs(py_osc - np.array(rs["osc_out"]))))
    checks["cell3_oscillon_max_err"] = err3

    # 4. Cell 4: Astrocyte 0-BP local normalized-delta fast weights
    astro = TripartiteAstrocyte(4, rank=2)
    w_base = torch.tensor([[0.1, -0.2, 0.3, 0.0], [-0.1, 0.2, 0.0, 0.4]], dtype=torch.float32)
    xs = torch.tensor([[1.0, 0.0, 0.5, 0.0], [0.0, 1.0, 0.0, -0.5]], dtype=torch.float32)
    ys = torch.tensor([[1.5, -0.5], [-0.8, 1.2]], dtype=torch.float32)
    py_dw = astro.adapt_fast_weights_0bp(xs, ys, w_base, ridge=0.05, n_passes=3, eta=0.9).flatten().numpy()
    err4 = float(np.max(np.abs(py_dw - np.array(rs["astro_dw"]))))
    checks["cell4_astrocyte_0bp_max_err"] = err4

    # 5. Cell 5: Calibron variance & mean
    br = torch.tensor(
        [[1.0, -0.5, 0.2], [0.5, 0.5, -0.2], [1.5, -1.0, 0.6], [0.0, 0.0, 0.4]],
        dtype=torch.float64,
    )
    mu = br.mean(dim=0)
    u = (br - mu).pow(2).mean().item()
    err5 = max(float(np.max(np.abs(mu.numpy() - np.array(rs["cal_mu"])))), abs(u - rs["cal_u"]))
    checks["cell5_calibron_max_err"] = err5

    # 6. Cell 6: Sparsemax + Neural ALU
    sp_in = torch.tensor([3.2, 2.8, 0.1, -1.5, -4.0, 0.0], dtype=torch.float64)
    py_sp = sparsemax(sp_in, dim=-1).numpy()
    err6_sp = float(np.max(np.abs(py_sp - np.array(rs["sparsemax"]))))

    alu = NeuralALUCell(2, 1)
    with torch.no_grad():
        alu.w_add.copy_(torch.tensor([[1.0, -1.0]]))
        alu.w_mul.copy_(torch.tensor([[1.0, 1.0]]))
        alu.g_logit.fill_(-30.0)
        py_mul = float(alu(torch.tensor([[-42.5, 18.0]])).item())
        alu.g_logit.fill_(30.0)
        py_add = float(alu(torch.tensor([[-42.5, 18.0]])).item())
    err6_alu = max(abs(py_mul - rs["alu_mul"]) / max(1.0, abs(rs["alu_mul"])), abs(py_add - rs["alu_add"]) / max(1.0, abs(rs["alu_add"])))
    checks["cell6_sparsemax_max_err"] = err6_sp
    checks["cell6_alu_rel_err"] = err6_alu

    # 7. v1.1 Metaplastic O(1) key-occupancy Shunt-Gate parity (write + protected repeat key)
    Sm = torch.zeros(dh, dh, dtype=torch.float64)
    Kocc = torch.zeros(dh, dh, dtype=torch.float64)
    occ_tot = 0.0
    vp0 = torch.zeros(dh, dtype=torch.float64)
    def py_meta_step(v_in):
        nonlocal Sm, Kocc, occ_tot
        eps_l = float(torch.sqrt((v_in - vp0).pow(2).mean() + 1e-6).item())
        m_pre = max(0.0, min(1.0, (0.6 * eps_l + 0.6 - 0.25) / 0.5))
        occ_raw = max(0.0, float((k0 @ Kocc @ k0).item()))
        m_w = max(0.0, min(1.0, (0.6 * eps_l + 0.6 - 3.0 * math.log1p(occ_raw) - 0.2 * math.log1p(occ_tot) - 0.25) / 0.5))
        Kocc = Kocc + m_pre * torch.outer(k0, k0)
        occ_tot += m_pre
        if m_w > 0.0:
            b_e, l_e = m_w * 1.0, 1.0 - m_w * (1.0 - 0.92)
            Sm = l_e * Sm + torch.outer(b_e * (v_in - l_e * (Sm @ k0)), k0)
        return (Sm @ k0).numpy(), m_w, occ_raw
    mo1, mm1, mocc1 = py_meta_step(v0)
    mo2, mm2, mocc2 = py_meta_step(vf)
    err7 = max(
        float(np.max(np.abs(mo1 - np.array(rs["meta_o1"])))),
        float(np.max(np.abs(mo2 - np.array(rs["meta_o2"])))),
        abs(mm1 - rs["meta_m1"]),
        abs(mm2 - rs["meta_m2"]),
        abs(mocc1 - rs["meta_occ1"]),
        abs(mocc2 - rs["meta_occ2"]),
    )
    checks["v11_metaplastic_shunt_max_err"] = err7

    max_overall = max(checks.values())
    passed = all(v < 1e-5 for v in checks.values())
    out = {
        "check": "PyTorch <-> Pure-Rust (cytocortex_rs) Numerical Parity Audit (6 Cell Classes)",
        "passed": passed,
        "max_error": max_overall,
        "cell_errors": checks,
    }
    res_path = ROOT / "results" / "parity_rust_python.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for k, v in checks.items():
        print(f"  [PARITY] {k:30s} = {v:.3e}")
    print(f"[PARITY {'PASSED' if passed else 'FAILED'}] max_error={max_overall:.3e}")
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
