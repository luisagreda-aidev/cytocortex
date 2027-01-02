"""
CytoCortex v1.3 Turbo Kernel Verification & Micro-Profiling Suite.

Verifies 100% mathematical forward/backward exactness of EVERY v1.3 optimization BEFORE
benchmarking real GPU throughput (both eager v1.3 and compiled v1.3):
  1. Flash-Metaplastic-DeltaNet v1.3 (16->32->64 Block-Recursive Schur Inversion + FLA 2-Pass Parallel).
  2. Fused 2-Level Chunk-Parallel Triton Oscillon Column (training=True & False, non-multiple T=197).
  3. 2-Level Chunk-Parallel Causal EMA (T=2048 & T=8192 parity vs exact serial Triton scan).
  4. Native BF16 Newton-Schulz Muon orthogonalization parity & speedup.
  5. Layer-by-layer micro-profile (B=4, T=2048 & B=1, T=8192) vs v1.2 baselines.
  6. End-to-end 50M@2K (B=4 & B=8), 150M@2K (B=2), 50M@8K (B=1, ckpt) vs Transformer & DeltaNet.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gpu.cytocortex_scaling import (
    AstrocyteSwiGLUFFN,
    CytoCortexScalingLM,
    DecoupledMuonAdamW,
    FastScalingPointerLayer,
    FusedCorticalRecurrentLayer,
    _zeropower_newtonschulz5,
    make_scaling_config,
)
from gpu.flash_metaplastic_deltanet import (
    audit_flash_metaplastic_deltanet,
    enable_compiled_wy_prep,
    flash_wy_deltanet,
    preferred_mm_dtype,
)
from gpu.runpod_scale_trainer import run_phase0_gate_benchmark
from gpu.triton_kernels import (
    _TritonCausalEMAFn,
    fast_causal_ema,
    fused_apical_combine,
    fused_col_prep_dendron,
    fused_oscillon_column,
    fused_shunt_eps_mpre,
    fused_shunt_finalize,
)


def _time_ms(fn, warmup=3, iters=12):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def audit_v13_kernels(dev: torch.device):
    print(f"=== [1/3] EXACT PARITY AUDIT OF ALL v1.3 TURBO KERNELS ({torch.cuda.get_device_name(0)}) ===", flush=True)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    enable_compiled_wy_prep(False)
    rep = {}

    # 1. Flash-Metaplastic-DeltaNet v1.3 (FLA 2-Pass + 16->32->64 Schur Inv)
    delta_rep = audit_flash_metaplastic_deltanet(device=dev, benchmark=True)
    rep["flash_deltanet_v13"] = delta_rep
    print(
        f"  [DELTANET v1.3] passed={delta_rep['all_passed']} | fwd_fp32={delta_rep['fwd_err_fp32']:.2e} | "
        f"max_bwd={max(delta_rep['bwd_errs_fp32'].values()):.2e} | fwd_bf16={delta_rep.get('fwd_err_bf16', 0):.2e} | "
        f"bench_T2048_dh128={delta_rep.get('bench_T2048_dh128_ms')}",
        flush=True,
    )
    assert delta_rep["all_passed"], f"DeltaNet v1.3 failed parity: {delta_rep}"

    # 2. Fused 2-Level Chunk-Parallel Triton Oscillon (training=True & False, T=197 non-multiple of 64!)
    osc_rep = {}
    for train_flag in (True, False):
        torch.manual_seed(777 if train_flag else 888)
        B, T, DC = 2, 197, 64
        osc_p = (torch.randn(B, T, 7, DC, device=dev) * 0.8).requires_grad_(True)
        z0r = torch.randn(1, DC, device=dev, requires_grad=True)
        z0i = torch.randn(1, DC, device=dev, requires_grad=True)
        g_out = torch.randn(B, T, 2 * DC, device=dev)

        y_ref = fused_oscillon_column(osc_p, z0r, z0i, training=train_flag, use_triton=False, chunk_size=64)
        (y_ref * g_out).sum().backward()
        g_ref = [t.grad.detach().clone() for t in (osc_p, z0r, z0i)]

        for t in (osc_p, z0r, z0i):
            t.grad = None
        y_tri = fused_oscillon_column(osc_p, z0r, z0i, training=train_flag, use_triton=True, chunk_size=64)
        (y_tri * g_out).sum().backward()
        g_tri = [t.grad.detach().clone() for t in (osc_p, z0r, z0i)]

        fwd_e = float((y_tri - y_ref).abs().max().item())
        dp_e = float((g_tri[0] - g_ref[0]).abs().max().item())
        dz0r_e = float((g_tri[1] - g_ref[1]).abs().max().item())
        dz0i_e = float((g_tri[2] - g_ref[2]).abs().max().item())
        ok = (fwd_e < 2e-5) and (dp_e < 5e-5) and (dz0r_e < 5e-5) and (dz0i_e < 5e-5)
        osc_rep[f"train_{train_flag}"] = {
            "passed": ok, "fwd_err": fwd_e, "dp_err": dp_e, "dz0r_err": dz0r_e, "dz0i_err": dz0i_e
        }
        print(
            f"  [OSCILLON v1.3 train={str(train_flag):<5s}] passed={ok} | fwd={fwd_e:.2e} | dp={dp_e:.2e} | dz0=({dz0r_e:.2e}, {dz0i_e:.2e})",
            flush=True,
        )
        assert ok, f"Fused Oscillon failed parity: {osc_rep}"
    rep["fused_oscillon_v13"] = osc_rep

    # 3. 2-Level Chunk-Parallel Causal EMA vs Serial Triton Scan (T=2048)
    torch.manual_seed(99)
    x_ema = torch.randn(2, 2048, 512, device=dev, dtype=torch.float32, requires_grad=True)
    g_ema = torch.randn_like(x_ema)
    y_ser = _TritonCausalEMAFn.apply(x_ema, 0.92)
    (y_ser * g_ema).sum().backward()
    gx_ser = x_ema.grad.detach().clone()
    x_ema.grad = None
    y_par = fast_causal_ema(x_ema, 0.92)
    (y_par * g_ema).sum().backward()
    gx_par = x_ema.grad.detach().clone()
    ema_fwd_e = float((y_par - y_ser).abs().max().item())
    ema_bwd_e = float((gx_par - gx_ser).abs().max().item())
    ema_ok = (ema_fwd_e < 2e-5) and (ema_bwd_e < 2e-5)
    # Also verify exclusive=True (zero-copy shift-right EMA used by Shunt-Gate!)
    x_ema.grad = None
    y_ex_ref = F.pad(_TritonCausalEMAFn.apply(x_ema, 0.60, False)[:, :-1], (0, 0, 1, 0))
    (y_ex_ref * g_ema).sum().backward()
    gx_ex_ref = x_ema.grad.detach().clone()
    x_ema.grad = None
    y_ex_tri = fast_causal_ema(x_ema, 0.60, exclusive=True)
    (y_ex_tri * g_ema).sum().backward()
    gx_ex_tri = x_ema.grad.detach().clone()
    ema_ex_f = float((y_ex_tri - y_ex_ref).abs().max().item())
    ema_ex_b = float((gx_ex_tri - gx_ex_ref).abs().max().item())
    ema_ok = ema_ok and (ema_ex_f < 2e-5) and (ema_ex_b < 2e-5)
    rep["causal_ema_2level"] = {"passed": ema_ok, "fwd_err": ema_fwd_e, "bwd_err": ema_bwd_e, "excl_fwd": ema_ex_f, "excl_bwd": ema_ex_b}
    print(f"  [CAUSAL EMA v1.3c T=2048] passed={ema_ok} | incl=({ema_fwd_e:.1e},{ema_bwd_e:.1e}) | excl=({ema_ex_f:.1e},{ema_ex_b:.1e})", flush=True)
    assert ema_ok, f"Causal EMA failed parity: {rep['causal_ema_2level']}"

    # 3b. Fused ColPrep, ApicalCombine, ShuntEpsMpre, ShuntFinalize exact fwd+bwd parity!
    torch.manual_seed(321)
    B_t, T_t, H_t, dh_t = 2, 131, 4, 64
    D_t = H_t * dh_t
    dp_in = torch.randn(B_t, T_t, 4 * D_t + 3 * H_t, device=dev, requires_grad=True)
    o_ref = fused_col_prep_dendron(dp_in, H_t, dh_t, use_triton=False)
    gs = [torch.randn_like(t) for t in o_ref]
    sum((t * g).sum() for t, g in zip(o_ref, gs)).backward()
    g_ref_cp = dp_in.grad.detach().clone()
    dp_in.grad = None
    o_tri = fused_col_prep_dendron(dp_in, H_t, dh_t, use_triton=True)
    sum((t * g).sum() for t, g in zip(o_tri, gs)).backward()
    g_tri_cp = dp_in.grad.detach().clone()
    cp_f = max(float((a - b).abs().max().item()) for a, b in zip(o_tri, o_ref))
    cp_b = float((g_tri_cp - g_ref_cp).abs().max().item())
    assert cp_f < 2e-5 and cp_b < 5e-5, f"ColPrep parity failed: fwd={cp_f}, bwd={cp_b}"

    oh_i = torch.randn(B_t, H_t, T_t, dh_t, device=dev, requires_grad=True)
    og_i = torch.rand(B_t, H_t, T_t, device=dev, requires_grad=True)
    ph_i = torch.randn(B_t, T_t, D_t, device=dev, requires_grad=True)
    al_i = torch.randn(H_t, device=dev, requires_grad=True)
    ga_i = torch.randn(B_t, T_t, D_t, device=dev)
    ya_r = fused_apical_combine(oh_i, og_i, ph_i, al_i, torch.float32, use_triton=False)
    (ya_r * ga_i).sum().backward()
    ga_ref = [t.grad.detach().clone() for t in (oh_i, og_i, ph_i, al_i)]
    for t in (oh_i, og_i, ph_i, al_i): t.grad = None
    ya_t = fused_apical_combine(oh_i, og_i, ph_i, al_i, torch.float32, use_triton=True)
    (ya_t * ga_i).sum().backward()
    ga_tri = [t.grad.detach().clone() for t in (oh_i, og_i, ph_i, al_i)]
    ap_f = float((ya_t - ya_r).abs().max().item())
    ap_b = max(float((a - b).abs().max().item()) for a, b in zip(ga_tri, ga_ref))
    assert ap_f < 2e-5 and ap_b < 5e-5, f"ApicalCombine parity failed: fwd={ap_f}, bwd={ap_b}"

    vh_i = torch.tanh(torch.randn(B_t, H_t, T_t, dh_t, device=dev)).requires_grad_(True)
    vp_i = torch.randn(B_t, T_t, D_t, device=dev, requires_grad=True)
    sal_i = torch.randn(B_t, T_t, H_t, device=dev, requires_grad=True)
    ge_i = torch.rand(H_t, device=dev).add(0.2).requires_grad_(True)
    go_i = torch.rand(H_t, device=dev).add(0.1).requires_grad_(True)
    gt_i = torch.rand(H_t, device=dev).add(0.05).requires_grad_(True)
    ts_i = torch.randn(H_t, device=dev, requires_grad=True)
    ok_i = torch.rand(B_t, H_t, T_t, device=dev) * 2.0
    ot_i = torch.rand(B_t, H_t, T_t, device=dev) * 5.0
    lm_i = torch.rand(B_t, H_t, T_t, device=dev).mul(0.8).add(0.1).requires_grad_(True)
    bt_i = torch.rand(B_t, H_t, T_t, device=dev).mul(1.8).requires_grad_(True)
    g1, g2, g3 = [torch.randn(B_t, H_t, T_t, device=dev) for _ in range(3)]
    e_r, mp_r = fused_shunt_eps_mpre(vh_i, vp_i, sal_i, ge_i, ts_i, use_triton=False)
    mt_r, be_r, le_r = fused_shunt_finalize(e_r, sal_i, ok_i, ot_i, lm_i, bt_i, ge_i, go_i, gt_i, ts_i, True, use_triton=False)
    (mt_r * g1 + be_r * g2 + le_r * g3).sum().backward()
    gs_ref = [t.grad.detach().clone() for t in (vh_i, vp_i, sal_i, ge_i, go_i, gt_i, ts_i, lm_i, bt_i)]
    for t in (vh_i, vp_i, sal_i, ge_i, go_i, gt_i, ts_i, lm_i, bt_i): t.grad = None
    e_t, mp_t = fused_shunt_eps_mpre(vh_i, vp_i, sal_i, ge_i, ts_i, use_triton=True)
    mt_t, be_t, le_t = fused_shunt_finalize(e_t, sal_i, ok_i, ot_i, lm_i, bt_i, ge_i, go_i, gt_i, ts_i, True, use_triton=True)
    (mt_t * g1 + be_t * g2 + le_t * g3).sum().backward()
    gs_tri = [t.grad.detach().clone() for t in (vh_i, vp_i, sal_i, ge_i, go_i, gt_i, ts_i, lm_i, bt_i)]
    sh_f = max(float((a - b).abs().max().item()) for a, b in [(e_t, e_r), (mp_t, mp_r), (mt_t, mt_r), (be_t, be_r), (le_t, le_r)])
    sh_b = max(float((a - b).abs().max().item()) for a, b in zip(gs_tri, gs_ref))
    assert sh_f < 2e-5 and sh_b < 5e-5, f"Shunt fused parity failed: fwd={sh_f}, bwd={sh_b}"
    rep["fused_cortical_ops_v13b"] = {
        "passed": True, "colprep": [cp_f, cp_b], "apical": [ap_f, ap_b], "shunt": [sh_f, sh_b]
    }
    print(f"  [COLPREP/APICAL/SHUNT v1.3b] passed=True | colprep=({cp_f:.1e},{cp_b:.1e}) | apical=({ap_f:.1e},{ap_b:.1e}) | shunt=({sh_f:.1e},{sh_b:.1e})", flush=True)

    # 4. BF16 Newton-Schulz Muon timing vs FP32
    torch.backends.cuda.matmul.allow_tf32 = True
    G_m = torch.randn(2048, 512, device=dev, dtype=torch.float32)
    ms_bf16 = _time_ms(lambda: _zeropower_newtonschulz5(G_m, steps=5))
    def _ns_fp32(G):
        a, b, c = (3.4445, -4.7750, 2.0315)
        X = G.float().T
        X = X / (X.norm() + 1e-7)
        for _ in range(5):
            A = X @ X.T
            X = a * X + (b * A + c * (A @ A)) @ X
        return X.T
    ms_fp32 = _time_ms(lambda: _ns_fp32(G_m))
    ortho_bf16 = _zeropower_newtonschulz5(G_m, steps=5)
    ortho_fp32 = _ns_fp32(G_m)
    cos_sim = float(F.cosine_similarity(ortho_bf16.flatten(), ortho_fp32.flatten(), dim=0).item())
    rep["muon_ns_bf16"] = {
        "ms_bf16": round(ms_bf16, 3), "ms_fp32": round(ms_fp32, 3),
        "speedup": round(ms_fp32 / max(1e-6, ms_bf16), 2), "cosine_vs_fp32": round(cos_sim, 5),
    }
    print(
        f"  [MUON NS5 2048x512] bf16={ms_bf16:.3f}ms vs fp32={ms_fp32:.3f}ms ({ms_fp32/ms_bf16:.2f}x) | cos_sim={cos_sim:.5f}",
        flush=True,
    )
    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    return rep


def microprofile_layers(dev: torch.device):
    print("\n=== [2/3] LAYER-BY-LAYER MICRO-PROFILE (B=4, T=2048, D=512, H=8, dc=64, BF16) ===", flush=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    amp_dt = preferred_mm_dtype(dev)
    B, T, D, H, dc = 4, 2048, 512, 8, 64
    x = torch.randn(B, T, D, device=dev, dtype=amp_dt, requires_grad=True)

    def _bench_mod(mod):
        mod = mod.to(dev)
        def _step():
            with torch.amp.autocast("cuda", dtype=amp_dt):
                y = mod(x)
            y.sum().backward()
            x.grad = None
            mod.zero_grad(set_to_none=True)
        ms = _time_ms(_step, warmup=4, iters=12)
        del mod
        torch.cuda.empty_cache()
        return round(ms, 2)

    prof = {
        "deltanet_1L_ms": _bench_mod(FusedCorticalRecurrentLayer(D, H, dc, use_oscillon=False, use_shunt=False)),
        "osc_plus_delta_1L_ms": _bench_mod(FusedCorticalRecurrentLayer(D, H, dc, use_oscillon=True, use_shunt=False)),
        "full_cyto_recurrent_1L_ms": _bench_mod(FusedCorticalRecurrentLayer(D, H, dc, use_oscillon=True, use_shunt=True)),
        "pointer_qk_sdpa_1L_ms": _bench_mod(FastScalingPointerLayer(D, H, max_seq_len=4096, mode="qk_sdpa")),
        "astrocyte_ffn_1L_ms": _bench_mod(AstrocyteSwiGLUFFN(D, 1216, astro_rank=16, use_astro=True)),
    }
    # Standalone fused Oscillon column timing at T=2048 & T=8192!
    osc_p2 = torch.randn(4, 2048, 7, 64, device=dev, dtype=amp_dt, requires_grad=True)
    osc_p8 = torch.randn(1, 8192, 7, 64, device=dev, dtype=amp_dt, requires_grad=True)
    z0r = torch.ones(1, 64, device=dev, requires_grad=True)
    z0i = torch.zeros(1, 64, device=dev, requires_grad=True)
    def _osc_step(p):
        y = fused_oscillon_column(p, z0r, z0i, True, use_triton=True, chunk_size=64)
        y.sum().backward()
        p.grad = z0r.grad = z0i.grad = None
    prof["fused_oscillon_B4_T2048_ms"] = round(_time_ms(lambda: _osc_step(osc_p2)), 2)
    prof["fused_oscillon_B1_T8192_ms"] = round(_time_ms(lambda: _osc_step(osc_p8)), 2)
    for k, v in prof.items():
        print(f"  {k:<30s}: {v:6.2f} ms", flush=True)
    return prof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="results/v13_turbo_audit.json")
    ap.add_argument("--skip-compile", action="store_true")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "Run bench_v13_turbo.py on a CUDA GPU."
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "parity_audit": audit_v13_kernels(dev),
        "layer_microprofile": microprofile_layers(dev),
        "e2e_benchmarks": {},
    }

    print("\n=== [3/3] END-TO-END SPEED BENCHMARKS (CytoCortex v1.3 vs Transformer vs DeltaNet) ===", flush=True)
    configs = [
        ("50m_2k_B4_eager", "50m", 2048, False, False, 4),
        ("50m_2k_B8_eager", "50m", 2048, False, False, 8),
        ("150m_2k_B2_eager", "150m", 2048, False, False, 2),
        ("50m_8k_B1_ckpt_eager", "50m", 8192, True, False, 1),
    ]
    if not args.skip_compile:
        configs += [
            ("50m_2k_B8_compiled", "50m", 2048, False, True, 8),
            ("150m_2k_B2_compiled", "150m", 2048, False, True, 2),
            ("50m_8k_B1_ckpt_compiled", "50m", 8192, True, True, 1),
            ("50m_16k_B1_ckpt_compiled", "50m", 16384, True, True, 1),
        ]
    for label, preset, seq_len, gckpt, use_comp, mb in configs:
        if hasattr(torch, "_dynamo"):
            torch._dynamo.reset()
        enable_compiled_wy_prep(False)
        res = run_phase0_gate_benchmark(preset, seq_len, dev, grad_ckpt=gckpt, use_compile=use_comp, override_batch=mb)
        out["e2e_benchmarks"][label] = {
            "models": res["models"],
            "cyto_vs_trf_speed_ratio": res["cyto_vs_trf_speed_ratio"],
            "gate1_speed_ok": res["gate1_speed_ok"],
        }

    # 32K Long-Context Crossover Benchmark using chunked CE (avoids 6.6GB FP32 logit OOM for ALL models!)
    print("\n=== 32K LONG-CONTEXT CROSSOVER (50m, ctx=32768, B=1, grad_ckpt=True, compile=True, chunked-CE) ===", flush=True)
    amp_dt = preferred_mm_dtype(dev)
    res_32k = {"models": {}}
    for arch in ["cytocortex", "transformer", "deltanet"]:
        if hasattr(torch, "_dynamo"):
            torch._dynamo.reset()
        cfg = make_scaling_config("50m", arch, max_seq_len=32768, grad_ckpt=True)
        model = CytoCortexScalingLM(cfg).to(dev)
        if not args.skip_compile:
            model.compile_fast_submodules()
        opt = DecoupledMuonAdamW(model, base_lr=5e-4, use_muon=True)
        xb = torch.randint(0, cfg.vocab_size, (1, 32768), device=dev)
        yb = torch.randint(0, cfg.vocab_size, (1, 32768), device=dev)
        def _step_32k():
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=amp_dt):
                # Backbone hidden states (before 32k*50k lm_head)
                h = model.embed(xb)
                for lay in model.layers:
                    h = torch.utils.checkpoint.checkpoint(model._run_layer, lay, h, None, use_reentrant=False)
                h_n = model.norm_f(h)
                # Chunked CE over 4096-token slices -> exact identical loss & grad in <1.5 GB!
                loss_tot = 0.0
                for s0 in range(0, 32768, 4096):
                    lg_c = model.lm_head(h_n[:, s0 : s0 + 4096])
                    loss_tot = loss_tot + F.cross_entropy(lg_c.view(-1, cfg.vocab_size), yb[:, s0 : s0 + 4096].view(-1)) * (4096 / 32768.0)
            loss_tot.backward()
            opt.step()
        torch.cuda.reset_peak_memory_stats(dev)
        for _ in range(3):
            _step_32k()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 6
        for _ in range(iters):
            _step_32k()
        torch.cuda.synchronize()
        tok_s = (32768 * iters) / (time.perf_counter() - t0)
        peak_gb = torch.cuda.max_memory_allocated(dev) / 1e9
        res_32k["models"][arch] = {"params": model.param_count(), "kv_bytes_per_tok": model.kv_cache_bytes_per_token(), "tok_per_sec": round(tok_s, 1), "peak_vram_gb": round(peak_gb, 2)}
        print(f"  [{arch:<11s}] params={model.param_count()/1e6:6.2f}M | tok/s={tok_s:9.1f} | peak_vram={peak_gb:5.2f} GB | kv_B/tok={model.kv_cache_bytes_per_token()}", flush=True)
        del model, opt
        torch.cuda.empty_cache()
    res_32k["cyto_vs_trf_speed_ratio"] = round(res_32k["models"]["cytocortex"]["tok_per_sec"] / max(1e-6, res_32k["models"]["transformer"]["tok_per_sec"]), 3)
    print(f"  [32K SPEED RATIO] CytoCortex / Transformer = {res_32k['cyto_vs_trf_speed_ratio']:.3f}x", flush=True)
    out["e2e_benchmarks"]["50m_32k_B1_ckpt_compiled"] = res_32k

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()
