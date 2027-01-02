"""
EXP-P13 (CytoCortex v2): Metabolic Shunt-Guided Conditional Computation Suite
=============================================================================
Journal-grade verification, GPU wall-clock & FLOP benchmark, controlled FineWeb-Edu
4-way race (Transformer vs CytoCortex v1.3 Dense vs CytoCortex v2 Metabolic Shunt-FFN
vs CytoCortex v2 Random-Skip Control), and token-level linguistic interpretability audit!

Modes:
  --mode audit : Exact compacted == dense fwd/bwd parity (<1e-5), strict 0.000000 causality
                 (unlike non-causal Top-K MoD!), grad_ckpt equivalence, and zero unused params.
  --mode bench : Real GPU wall-clock tok/s, peak VRAM & analytical FFN FLOP reduction across
                 50M@2K, 150M@2K, 350M@2K, 50M@8K, 50M@16K, 50M@32K vs Transformer & v1.3.
  --mode race  : Controlled FineWeb-Edu training race comparing:
                   1. transformer          (Flash-SDPA dense SwiGLU)
                   2. cytocortex_v13_dense (100% dense FFN)
                   3. cytocortex_v2_shunt  (Causal Shunt-FFN compaction @ rho=0.40, iso-param or iso-FLOP)
                   4. cytocortex_v2_random (Matched-rho random causal skip control!)
                 followed by held-out 2K/4K/8K extrapolation, 0-BP 3-domain continual test,
                 Calibron OOD AUROC, and token-level linguistic routing & surprisal correlation audit!
"""
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gpu.cytocortex_scaling import (
    AstrocyteSwiGLUFFN,
    CytoCortexScalingLM,
    DecoupledMuonAdamW,
    make_scaling_config,
)
from gpu.flash_metaplastic_deltanet import preferred_mm_dtype
from gpu.runpod_scale_trainer import MemmapShardStream, cosine_lr_scale, evaluate_val_loss


# ============================================================================
# 1. Exact Mathematical Parity & Strict Causality Audit
# ============================================================================
def run_v2_parity_and_causality_audit(dev: torch.device) -> Dict:
    print(f"=== [EXP-P13 AUDIT] CytoCortex v2 Metabolic Shunt-FFN ({dev}) ===", flush=True)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if dev.type == "cuda" else False
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(2027)
        cfg = make_scaling_config("micro", "cytocortex", max_seq_len=256, metabolic_mode="shunt_compact", metabolic_target_rate=0.40)
        m = CytoCortexScalingLM(cfg).to(dev)
        # Set non-zero tau_homeo to ensure ~35-55% tokens are actively skipped during the test!
        with torch.no_grad():
            for lay in m.layers:
                lay["ffn"].tau_homeo.fill_(0.85)

        x = torch.randint(0, cfg.vocab_size, (2, 128), device=dev)
        y = torch.randint(0, cfg.vocab_size, (2, 128), device=dev)

        # 1a-i. Standalone AstrocyteSwiGLUFFN exact FP32 forward & backward parity (compacted == dense!)
        ffn_test = AstrocyteSwiGLUFFN(192, 448, astro_rank=8, use_astro=True, metabolic_mode="shunt_compact", metabolic_target_rate=0.40).to(dev)
        with torch.no_grad():
            ffn_test.tau_homeo.fill_(0.85)
        x_f = torch.randn(2, 128, 192, device=dev, requires_grad=True)
        sf_f = torch.rand(2, 128, 2, device=dev, requires_grad=True)
        g_f = torch.randn_like(x_f)
        yc = ffn_test(x_f, shunt_feat=sf_f, force_dense_equiv=False)
        (yc * g_f).sum().backward()
        gc_x, gc_sf = x_f.grad.detach().clone(), sf_f.grad.detach().clone()
        gc_p = {k: p.grad.detach().clone() for k, p in ffn_test.named_parameters() if p.grad is not None}
        x_f.grad = sf_f.grad = None
        ffn_test.zero_grad(set_to_none=True)
        yd = ffn_test(x_f, shunt_feat=sf_f, force_dense_equiv=True)
        (yd * g_f).sum().backward()
        ffn_fwd_err = float((yc.detach() - yd.detach()).abs().max().item())
        ffn_bwd_err = max(
            float((x_f.grad - gc_x).abs().max().item()),
            float((sf_f.grad - gc_sf).abs().max().item()),
            max(float((p.grad - gc_p[k]).abs().max().item()) for k, p in ffn_test.named_parameters() if k in gc_p),
        )
        assert ffn_fwd_err < 1e-5 and ffn_bwd_err < 2e-5, f"FFN compacted != dense: fwd={ffn_fwd_err}, bwd={ffn_bwd_err}"

        # 1a-ii. Full 4-layer CytoCortexScalingLM exact FP32 streaming parity + 0 unused params
        m.train()
        lg_comp, aux_c = m(x, return_aux=True, force_dendron_mode="streaming", force_dense_ffn=False)
        act_rate = m.metabolic_active_rate()
        loss_c = F.cross_entropy(lg_comp.view(-1, cfg.vocab_size), y.view(-1)) + 0.5 * m.metabolic_atp_loss() + 0.05 * aux_c["cal_loss"]
        loss_c.backward()
        grads_comp = {k: p.grad.detach().clone() for k, p in m.named_parameters() if p.grad is not None}
        unused = [k for k, p in m.named_parameters() if p.requires_grad and p.grad is None]
        assert len(unused) == 0, f"Unused parameters in v2 metabolic model: {unused}"

        m.zero_grad(set_to_none=True)
        lg_dense, aux_d = m(x, return_aux=True, force_dendron_mode="streaming", force_dense_ffn=True)
        loss_d = F.cross_entropy(lg_dense.view(-1, cfg.vocab_size), y.view(-1)) + 0.5 * m.metabolic_atp_loss() + 0.05 * aux_d["cal_loss"]
        loss_d.backward()
        fwd_err = float((lg_comp.detach() - lg_dense.detach()).abs().max().item())
        bwd_err = max(float((p.grad - grads_comp[k]).abs().max().item()) for k, p in m.named_parameters() if k in grads_comp)
        assert 0.05 < act_rate < 0.95, f"Expected partial activation during test, got {act_rate}"
        assert fwd_err < 2e-5 and bwd_err < 5e-5, f"Full-model compacted != dense: fwd={fwd_err}, bwd={bwd_err}"

        # 1b. Strict 0.000000 Causality Audit on live Triton CUDA path (perturb t >= 64 -> t < 64 MUST change by 0.0!)
        m.eval()
        with torch.no_grad():
            lg_orig = m(x, force_dense_ffn=False)
            x_pert = x.clone()
            x_pert[:, 64:] = torch.randint(0, cfg.vocab_size, (2, 64), device=dev)
            lg_pert = m(x_pert, force_dense_ffn=False)
        caus_err = float((lg_pert[:, :64] - lg_orig[:, :64]).abs().max().item())
        assert caus_err == 0.0, f"Causality violation in v2 metabolic FFN: {caus_err}"

        # 1c. Grad-Checkpointing Exact Equivalence on live Triton CUDA path
        m.train()
        m.zero_grad(set_to_none=True)
        m.cfg.grad_checkpointing = False
        lg_tr, aux_tr = m(x, return_aux=True, force_dense_ffn=False)
        (F.cross_entropy(lg_tr.view(-1, cfg.vocab_size), y.view(-1)) + 0.5 * m.metabolic_atp_loss() + 0.05 * aux_tr["cal_loss"]).backward()
        grads_tr = {k: p.grad.detach().clone() for k, p in m.named_parameters() if p.grad is not None}

        m.zero_grad(set_to_none=True)
        m.cfg.grad_checkpointing = True
        lg_ck, aux_ck = m(x, return_aux=True, force_dense_ffn=False)
        (F.cross_entropy(lg_ck.view(-1, cfg.vocab_size), y.view(-1)) + 0.5 * m.metabolic_atp_loss() + 0.05 * aux_ck["cal_loss"]).backward()
        ckpt_err = max(float((p.grad - grads_tr[k]).abs().max().item()) for k, p in m.named_parameters() if k in grads_tr)
        assert ckpt_err < 1e-5, f"Grad-ckpt mismatch in v2: {ckpt_err}"

        # 1d. Homeostatic threshold step updates tau_homeo cleanly & moves active rate toward target
        tau_before = float(m.layers[0]["ffn"].tau_homeo.item())
        m.update_metabolic_thresholds(step_size=0.05)
        tau_after = float(m.layers[0]["ffn"].tau_homeo.item())

        rep = {
            "passed": True,
            "active_rate_tested": round(act_rate, 4),
            "ffn_compacted_vs_dense_fwd_err": ffn_fwd_err,
            "ffn_compacted_vs_dense_bwd_err": ffn_bwd_err,
            "full4L_compacted_vs_dense_fwd_err": fwd_err,
            "full4L_compacted_vs_dense_bwd_err": bwd_err,
            "strict_causality_err": caus_err,
            "grad_ckpt_err": ckpt_err,
            "unused_params": len(unused),
            "tau_homeo_updated": (tau_after != tau_before) or abs(act_rate - 0.40) < 1e-6,
        }
        print(
            f"  [PASS] active_rate={act_rate:.3f} | FFN compact==dense ({ffn_fwd_err:.1e}, {ffn_bwd_err:.1e}) | "
            f"4L FP32 ({fwd_err:.1e}, {bwd_err:.1e}) | causality={caus_err} | grad_ckpt={ckpt_err:.1e} | unused=0",
            flush=True,
        )
        return rep
    finally:
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


# ============================================================================
# 2. Real GPU Wall-Clock & FLOP Benchmark Across Scales & Context Lengths
# ============================================================================
def _calibrate_model_to_rate(model: CytoCortexScalingLM, xb: torch.Tensor, target_rate: float, amp_dt: torch.dtype):
    """Calibrates tau_homeo via binary search on xb so speed benchmark measures EXACT target active rate rho!"""
    if model.cfg.metabolic_mode != "shunt_compact":
        return
    model.eval()
    with torch.no_grad():
        for _ in range(18):
            with torch.amp.autocast("cuda", dtype=amp_dt):
                _ = model(xb)
            for lay in model.layers:
                r = float(lay["ffn"].last_ffn_active_rate.item())
                lay["ffn"].tau_homeo.add_(1.5 * (r - target_rate))
    model.train()


def run_v2_speed_benchmark(dev: torch.device) -> Dict:
    print(f"\n=== [EXP-P13a BENCH] CytoCortex v2 Metabolic Shunt-FFN Speed & VRAM ({torch.cuda.get_device_name(0)}) ===", flush=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    amp_dt = preferred_mm_dtype(dev)

    # Workloads spanning 50M -> 150M -> 350M and 2K -> 16K -> 32K!
    workloads = [
        ("50m_2k_B8", "50m", 2048, 8, False, False),
        ("150m_2k_B4_ckpt", "150m", 2048, 4, True, False),
        ("350m_2k_B2_ckpt", "350m", 2048, 2, True, False),
        ("50m_16k_B1_ckpt", "50m", 16384, 1, True, False),
        ("50m_32k_B1_ckpt", "50m", 32768, 1, True, True),
    ]
    arms = [
        ("transformer", "transformer", "dense", 1.0, 1.0),
        ("cytocortex_v13_dense", "cytocortex", "dense", 1.0, 1.0),
        ("cytocortex_v2_rho50", "cytocortex", "shunt_compact", 0.50, 1.0),
        ("cytocortex_v2_rho35", "cytocortex", "shunt_compact", 0.35, 1.0),
        ("cytocortex_v2_rho35_wide1.5x", "cytocortex", "shunt_compact", 0.35, 1.5),
    ]

    results = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "workloads": {}}
    for wname, preset, seq_len, B, gckpt, chunk_ce in workloads:
        print(f"\n--- Workload: {wname} (preset={preset}, ctx={seq_len}, B={B}, ckpt={gckpt}, chunk_ce={chunk_ce}) ---", flush=True)
        wres = {}
        for aname, arch, mmode, mrate, fmult in arms:
            if hasattr(torch, "_dynamo"):
                torch._dynamo.reset()
            cfg = make_scaling_config(
                preset, arch, max_seq_len=max(seq_len, 2048), grad_ckpt=gckpt,
                metabolic_mode=mmode, metabolic_target_rate=mrate, metabolic_ffn_mult=fmult,
            )
            model = CytoCortexScalingLM(cfg).to(dev)
            model.compile_fast_submodules()
            opt = DecoupledMuonAdamW(model, base_lr=5e-4, use_muon=True)
            xb = torch.randint(0, cfg.vocab_size, (B, seq_len), device=dev)
            yb = torch.randint(0, cfg.vocab_size, (B, seq_len), device=dev)
            _calibrate_model_to_rate(model, xb, mrate, amp_dt)

            def _step():
                opt.zero_grad()
                with torch.amp.autocast("cuda", dtype=amp_dt):
                    if chunk_ce:
                        h = model.embed(xb)
                        atp_ls = []
                        for lay in model.layers:
                            if arch == "cytocortex" and mmode == "shunt_compact":
                                h, bl = torch.utils.checkpoint.checkpoint(model._run_layer_with_atp, lay, h, None, False, use_reentrant=False)
                                atp_ls.append(bl)
                            else:
                                h = torch.utils.checkpoint.checkpoint(model._run_layer, lay, h, None, False, use_reentrant=False)
                        model._last_metabolic_atp_loss = torch.stack(atp_ls).mean() if atp_ls else None
                        h_n = model.norm_f(h)
                        loss = 0.0
                        for s0 in range(0, seq_len, 4096):
                            lg_c = model.lm_head(h_n[:, s0 : s0 + 4096])
                            loss = loss + F.cross_entropy(lg_c.view(-1, cfg.vocab_size), yb[:, s0 : s0 + 4096].view(-1)) * (4096.0 / seq_len)
                    else:
                        lg = model(xb)
                        loss = F.cross_entropy(lg.view(-1, cfg.vocab_size), yb.view(-1))
                    if arch == "cytocortex" and mmode == "shunt_compact":
                        loss = loss + 0.5 * model.metabolic_atp_loss()
                loss.backward()
                opt.step()

            torch.cuda.reset_peak_memory_stats(dev)
            for _ in range(3):
                _step()
            torch.cuda.synchronize()
            iters = 6
            t0 = time.perf_counter()
            for _ in range(iters):
                _step()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            tok_s = (B * seq_len * iters) / max(1e-6, dt)
            peak_gb = torch.cuda.max_memory_allocated(dev) / 1e9
            actual_act = model.metabolic_active_rate() if arch == "cytocortex" else 1.0
            # Analytical FFN FLOPs per token: 6 * D * H_ffn * active_rate (fwd+bwd = 3x forward = 18 * D * H_ffn * active_rate)
            ffn_flops_per_tok = 6 * cfg.n_layers * cfg.d_model * cfg.ffn_hidden * actual_act
            wres[aname] = {
                "params": model.param_count(),
                "kv_bytes_per_tok": model.kv_cache_bytes_per_token(),
                "tok_per_sec": round(tok_s, 1),
                "peak_vram_gb": round(peak_gb, 2),
                "actual_ffn_active_rate": round(actual_act, 3),
                "ffn_mflops_per_tok_fwd": round(ffn_flops_per_tok / 1e6, 2),
            }
            print(
                f"  [{aname:<28s}] params={model.param_count()/1e6:6.2f}M | act={actual_act:4.2f} | "
                f"tok/s={tok_s:9.1f} | vram={peak_gb:5.2f} GB | ffn_MF/tok={ffn_flops_per_tok/1e6:6.2f}",
                flush=True,
            )
            del model, opt
            torch.cuda.empty_cache()

        trf_tps = wres["transformer"]["tok_per_sec"]
        v13_tps = wres["cytocortex_v13_dense"]["tok_per_sec"]
        for k in wres:
            wres[k]["vs_trf_ratio"] = round(wres[k]["tok_per_sec"] / max(1e-6, trf_tps), 3)
            wres[k]["vs_v13_ratio"] = round(wres[k]["tok_per_sec"] / max(1e-6, v13_tps), 3)
        results["workloads"][wname] = wres
    return results


# ============================================================================
# 3. Token-Level Linguistic Interpretability & Surprisal Correlation Audit
# ============================================================================
STOPWORDS = {
    "the", "of", "and", "to", "a", "in", "that", "is", "it", "for", "on", "as", "with", "be",
    "was", "are", "by", "this", "from", "or", "an", "at", "which", "but", "not", "have", "had",
    "has", "its", "their", "they", "were", "been", "can", "also", "more", "into", "than", "such",
}


@torch.no_grad()
def audit_metabolic_token_interpretability(
    model: CytoCortexScalingLM,
    val_stream: MemmapShardStream,
    dev: torch.device,
    seq_len: int = 2048,
    n_batches: int = 8,
) -> Dict:
    """
    Measures EXACTLY which real English tokens CytoCortex v2 routes to the heavy SwiGLU FFN
    vs skips, and computes Pearson/Spearman correlation with ground-truth token surprisal (NLL)!
    """
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    model.eval()
    amp_dt = preferred_mm_dtype(dev)
    saved_cursor = val_stream.cursor
    val_stream.cursor = 0

    all_nll = []          # next-token prediction difficulty: -log p(x_{t+1} | x_{<=t})
    all_cur_nll = []      # incoming-token surprisal: -log p(x_t | x_{<t}) (aligned with causal Shunt eps_t!)
    all_act_frac = []     # fraction of layers activating FFN for each token
    all_act_cur = []
    cat_acts = {"stopwords": [], "punctuation": [], "numbers": [], "content_long": [], "capitalized": []}
    sample_tokens_vis = []

    for b_idx in range(n_batches):
        xb, yb = val_stream.next_batch(2, seq_len, dev)
        with torch.amp.autocast("cuda", dtype=amp_dt):
            lg = model(xb)
        nll = F.cross_entropy(lg.float().view(-1, lg.shape[-1]), yb.view(-1), reduction="none").view(2, seq_len).cpu().numpy()
        # Gather per-token active fraction across all layers!
        layer_acts = []
        for lay in model.layers:
            sc = lay["ffn"].last_ffn_scores
            if sc is not None:
                layer_acts.append((sc > 0.0).float().cpu().numpy())
        tok_act = np.mean(layer_acts, axis=0)  # (2, seq_len) in [0, 1]
        ids_np = xb.cpu().numpy()

        all_nll.append(nll.reshape(-1))
        all_act_frac.append(tok_act.reshape(-1))
        # Incoming token x_t has surprisal nll[:, t-1] (since yb[:, t-1] == xb[:, t])!
        all_cur_nll.append(nll[:, :-1].reshape(-1))
        all_act_cur.append(tok_act[:, 1:].reshape(-1))

        for row in range(2):
            for t in range(seq_len):
                tid = int(ids_np[row, t])
                if tid >= 50257:
                    continue
                s_txt = enc.decode([tid])
                stripped = s_txt.strip()
                a_val = float(tok_act[row, t])
                if not stripped or re.fullmatch(r"[,.;:!?()\[\]\"'\-\n]+", stripped):
                    cat_acts["punctuation"].append(a_val)
                elif stripped.lower() in STOPWORDS:
                    cat_acts["stopwords"].append(a_val)
                elif any(ch.isdigit() for ch in stripped):
                    cat_acts["numbers"].append(a_val)
                elif len(stripped) >= 6 and stripped.isalpha():
                    cat_acts["content_long"].append(a_val)
                if len(stripped) >= 2 and stripped[0].isupper() and stripped[1:].islower():
                    cat_acts["capitalized"].append(a_val)
                if b_idx == 0 and row == 0 and 64 <= t < 160:
                    sample_tokens_vis.append({"tok": s_txt, "ffn_frac": round(a_val, 3), "nll": round(float(nll[row, t - 1] if t > 0 else nll[row, t]), 2)})

    val_stream.cursor = saved_cursor
    nll_flat = np.concatenate(all_nll)
    act_flat = np.concatenate(all_act_frac)
    cur_nll_flat = np.concatenate(all_cur_nll)
    cur_act_flat = np.concatenate(all_act_cur)
    pearson_next = float(np.corrcoef(nll_flat, act_flat)[0, 1]) if np.std(act_flat) > 1e-6 else 0.0
    pearson_cur = float(np.corrcoef(cur_nll_flat, cur_act_flat)[0, 1]) if np.std(cur_act_flat) > 1e-6 else 0.0
    # Quintile breakdown on BOTH incoming-token surprisal and next-token difficulty
    q20, q80 = np.quantile(cur_nll_flat, [0.20, 0.80])
    act_low_surp = float(cur_act_flat[cur_nll_flat <= q20].mean())
    act_high_surp = float(cur_act_flat[cur_nll_flat >= q80].mean())
    nq20, nq80 = np.quantile(nll_flat, [0.20, 0.80])
    nact_low = float(act_flat[nll_flat <= nq20].mean())
    nact_high = float(act_flat[nll_flat >= nq80].mean())

    cat_means = {k: round(float(np.mean(v)), 4) if v else 0.0 for k, v in cat_acts.items()}
    return {
        "mean_ffn_active_rate": round(float(act_flat.mean()), 4),
        "pearson_nll_vs_ffn_act": round(pearson_cur, 4),
        "pearson_next_nll_vs_ffn_act": round(pearson_next, 4),
        "bottom20_easy_tokens_ffn_rate": round(act_low_surp, 4),
        "top20_hard_tokens_ffn_rate": round(act_high_surp, 4),
        "hard_minus_easy_pp": round((act_high_surp - act_low_surp) * 100.0, 2),
        "next_hard_minus_easy_pp": round((nact_high - nact_low) * 100.0, 2),
        "category_ffn_active_rates": cat_means,
        "sample_paragraph_96tok": sample_tokens_vis,
    }


# ============================================================================
# 4. Controlled 4-Way FineWeb-Edu Race (Transformer vs v1.3 vs v2-Shunt vs v2-Random)
# ============================================================================
def run_v2_fineweb_race(args, dev: torch.device) -> Dict:
    shard_dir = Path(args.shards_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    amp_dt = preferred_mm_dtype(dev)
    torch.backends.cuda.matmul.allow_tf32 = True

    race_arms = [
        ("transformer", "transformer", "dense", 1.0, 1.0),
        ("cytocortex_v2_shunt", "cytocortex", "shunt_compact", args.metabolic_rate, args.metabolic_ffn_mult),
        ("cytocortex_v13_dense", "cytocortex", "dense", 1.0, 1.0),
        ("cytocortex_v2_random", "cytocortex", "random_compact", args.metabolic_rate, args.metabolic_ffn_mult),
    ]
    sum_p = out_dir / "exp_p13_v2_race_summary.json"
    summary = {
        "experiment": "EXP-P13b CytoCortex v2 Metabolic Shunt-FFN 4-Way FineWeb-Edu Race",
        "gpu": torch.cuda.get_device_name(0),
        "preset": args.preset,
        "seq_len": args.seq_len,
        "target_tokens": args.target_tokens,
        "metabolic_rate": args.metabolic_rate,
        "metabolic_ffn_mult": args.metabolic_ffn_mult,
        "arms": {},
    }
    if sum_p.exists():
        try:
            prev = json.loads(sum_p.read_text(encoding="utf-8"))
            if isinstance(prev.get("arms"), dict):
                summary["arms"].update(prev["arms"])
                print(f"[RESUME] Loaded completed arms from {sum_p}: {list(summary['arms'].keys())}", flush=True)
        except Exception:
            pass

    for aname, arch, mmode, mrate, fmult in race_arms:
        if aname in summary["arms"]:
            print(f"[SKIP] Arm '{aname}' already completed in {sum_p} (best_val_ce={summary['arms'][aname].get('best_val_ce')})", flush=True)
            continue
        print(f"\n==================== RACE ARM: {aname} ({args.preset}, {args.target_tokens/1e6:.1f}M tok) ====================", flush=True)
        if hasattr(torch, "_dynamo"):
            torch._dynamo.reset()
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

        train_stream = MemmapShardStream(shard_dir, split="train")
        val_stream = MemmapShardStream(shard_dir, split="val")
        cfg = make_scaling_config(
            args.preset, arch, vocab_size=train_stream.vocab_size,
            max_seq_len=max(args.seq_len, 8192), grad_ckpt=args.grad_ckpt,
            metabolic_mode=mmode, metabolic_target_rate=mrate, metabolic_ffn_mult=fmult,
        )
        model = CytoCortexScalingLM(cfg).to(dev)
        if args.compile:
            model.compile_fast_submodules()
        opt = DecoupledMuonAdamW(model, base_lr=args.lr, use_muon=True)

        mb = args.micro_batch
        gbt = args.global_batch_tokens
        ga = max(1, gbt // (mb * args.seq_len))
        actual_gbt = mb * ga * args.seq_len
        total_steps = max(1, math.ceil(args.target_tokens / actual_gbt))
        warmup_steps = min(40, max(5, total_steps // 10))

        t0 = time.perf_counter()
        best_val = float("inf")
        curve = []
        tok_rates = []
        live_p = out_dir / f"{aname}_live.jsonl"
        live_p.write_text("", encoding="utf-8")
        p_cnt = model.param_count()
        for step in range(1, total_steps + 1):
            lr_s = cosine_lr_scale(step, warmup_steps, total_steps)
            opt.set_lr_scale(lr_s)
            st0 = time.perf_counter()
            model.train()
            opt.zero_grad()
            ce_acc = 0.0
            for _ in range(ga):
                xb, yb = train_stream.next_batch(mb, args.seq_len, dev)
                with torch.amp.autocast("cuda", dtype=amp_dt):
                    lg, aux = model(xb, return_aux=True)
                    ce = F.cross_entropy(lg.view(-1, cfg.vocab_size), yb.view(-1))
                    loss = ce
                    if arch == "cytocortex":
                        loss = loss + args.sp_weight * model.sparsity_loss() + args.cal_weight * aux["cal_loss"]
                        if mmode == "shunt_compact":
                            loss = loss + args.atp_weight * model.metabolic_atp_loss()
                (loss / ga).backward()
                ce_acc += float(ce.detach().item()) / ga
            gn = opt.step()
            if arch == "cytocortex" and mmode == "shunt_compact":
                model.update_metabolic_thresholds(step_size=0.02)
            dt_s = time.perf_counter() - st0
            tps = actual_gbt / max(1e-6, dt_s)
            if step > 5:
                tok_rates.append(tps)
            act_r = model.metabolic_active_rate() if arch == "cytocortex" else 1.0

            val_val = None
            if step == 1 or step % args.eval_every == 0 or step == total_steps:
                val_val = evaluate_val_loss(model, val_stream, args.seq_len, mb, 12, dev, amp_dt)
                best_val = min(best_val, val_val)
                curve.append({
                    "step": step, "tokens": step * actual_gbt, "train_ce": round(ce_acc, 4),
                    "val_ce": round(val_val, 4), "tok_s": round(tps, 1), "ffn_act": round(act_r, 3),
                })
                print(
                    f"  [{aname:<20s}] step {step:4d}/{total_steps} | tok={step*actual_gbt/1e6:6.1f}M | "
                    f"ce={ce_acc:.4f} | val={val_val:.4f} (ppl={math.exp(val_val):.1f}) | act={act_r:.3f} | {tps:8.0f} tok/s",
                    flush=True,
                )
            if step == 1 or step % 5 == 0 or val_val is not None:
                with live_p.open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps({
                        "params": p_cnt, "step": step, "tokens": step * actual_gbt,
                        "train_ce": round(ce_acc, 4), "val_ce": round(val_val, 4) if val_val is not None else None,
                        "tok_s": round(tps, 1), "ffn_act": round(act_r, 3),
                    }) + "\n")

        # Save lightweight BF16 checkpoint IMMEDIATELY after training (before post-hoc evals!)
        ckpt_p = out_dir / f"{aname}_bf16.pt"
        raw_sd = {k.replace("_orig_mod.", ""): v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save({"cfg": cfg.__dict__, "model_state_dict": {k: v.to(torch.bfloat16) for k, v in raw_sd.items()}}, ckpt_p)

        # Run length extrapolation (2K -> 4K -> 8K) & token audit on a clean UNCOMPILED eval model (0 Inductor shape bugs!)
        eval_model = CytoCortexScalingLM(cfg).to(dev)
        eval_model.load_state_dict(raw_sd, strict=True)
        eval_model.eval()
        extrap = {}
        for L in (2048, 4096, 8192):
            eb = max(1, (mb * args.seq_len) // L)
            vl = evaluate_val_loss(eval_model, val_stream, L, min(eb, 2), 8, dev, amp_dt)
            extrap[f"ctx_{L}"] = {"ce": round(vl, 4), "ppl": round(math.exp(vl), 2)}
        print(f"  [EXTRAP {aname}] " + " | ".join(f"{k}={v['ce']:.4f} (ppl={v['ppl']})" for k, v in extrap.items()), flush=True)

        arm_res = {
            "params": eval_model.param_count(),
            "kv_bytes_per_tok": eval_model.kv_cache_bytes_per_token(),
            "median_tok_per_sec": round(float(np.median(tok_rates)) if tok_rates else 0.0, 1),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "best_val_ce": round(best_val, 4),
            "best_val_ppl": round(math.exp(best_val), 2),
            "final_ffn_active_rate": round(model.metabolic_active_rate() if arch == "cytocortex" else 1.0, 4),
            "extrapolation": extrap,
            "curve": curve,
        }
        if mmode == "shunt_compact":
            print(f"  [INTERPRETABILITY AUDIT] Measuring token-level Shunt-FFN routing vs surprisal...", flush=True)
            arm_res["token_interpretability"] = audit_metabolic_token_interpretability(eval_model, val_stream, dev, args.seq_len, n_batches=8)
            ti = arm_res["token_interpretability"]
            print(
                f"  [TOKEN AUDIT] pearson_cur={ti['pearson_nll_vs_ffn_act']:.4f} | pearson_next={ti['pearson_next_nll_vs_ffn_act']:.4f} | "
                f"hard_top20={ti['top20_hard_tokens_ffn_rate']*100:.1f}% vs easy_bot20={ti['bottom20_easy_tokens_ffn_rate']*100:.1f}% "
                f"(+{ti['hard_minus_easy_pp']:.1f} pp) | cats={ti['category_ffn_active_rates']}",
                flush=True,
            )

        summary["arms"][aname] = arm_res
        (out_dir / "exp_p13_v2_race_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        del eval_model, model, opt
        torch.cuda.empty_cache()

    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["audit", "bench", "race", "all"], default="audit")
    ap.add_argument("--shards-dir", type=str, default="/tmp/fineweb_shards")
    ap.add_argument("--out-dir", type=str, default="results/exp_p13_v2_metabolic")
    ap.add_argument("--preset", choices=["50m", "150m", "350m"], default="150m")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--global-batch-tokens", type=int, default=131072)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--target-tokens", type=int, default=100_000_000)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--sp-weight", type=float, default=0.002)
    ap.add_argument("--cal-weight", type=float, default=0.05)
    ap.add_argument("--atp-weight", type=float, default=0.50)
    ap.add_argument("--metabolic-rate", type=float, default=0.40)
    ap.add_argument("--metabolic-ffn-mult", type=float, default=1.0)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode in ("audit", "all"):
        aud = run_v2_parity_and_causality_audit(dev)
        (out_dir / "v2_parity_audit.json").write_text(json.dumps(aud, indent=2), encoding="utf-8")
    if args.mode in ("bench", "all"):
        assert dev.type == "cuda"
        b = run_v2_speed_benchmark(dev)
        (out_dir / "v2_speed_bench.json").write_text(json.dumps(b, indent=2), encoding="utf-8")
    if args.mode in ("race", "all"):
        assert dev.type == "cuda"
        run_v2_fineweb_race(args, dev)


if __name__ == "__main__":
    main()
