"""
Comprehensive 4-Axis Real-LM Evaluation Suite for the Trained 50M FineWeb-Edu Models:
  - CytoCortex v1.2 (54.61M, 4x smaller KV-cache)
  - Transformer Flash-SDPA (54.60M)
  - DeltaNet Triton-WY (54.45M, 0 KV-cache)

Evaluates on GPU in ~60 seconds:
  Axis 1: FineWeb-Edu Held-Out Val CE & Perplexity at ctx=2048 (ID), 4096 (2x OOD), 8192 (4x OOD).
  Axis 2: Real-Haystack Associative Retrieval (exact NLL & Top-1 accuracy across distances 128..1536).
  Axis 3: Phase-2 0-BP Continual Learning (`LoRAEpisodicBank`, rank=24) on 3 unseen domains with
          strict W_base SHA-256 immutability & FineWeb-Edu forgetting audit.
  Axis 4: Detached Epistemic Calibron AUROC (In-Distribution FineWeb-Edu vs Far-OOD streams).
"""
import argparse
import json
import math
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

from gpu.cytocortex_scaling import CytoCortexScalingLM, ScalingLMConfig
from gpu.flash_metaplastic_deltanet import preferred_mm_dtype


def load_trained_model(ckpt_path: Path, device: torch.device, max_seq_len: int = 8192) -> CytoCortexScalingLM:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = dict(ck["cfg"])
    cfg_dict["pointer_layers"] = tuple(cfg_dict["pointer_layers"])
    cfg_dict["max_seq_len"] = max(int(cfg_dict.get("max_seq_len", 2048)), max_seq_len)
    cfg = ScalingLMConfig(**cfg_dict)
    m = CytoCortexScalingLM(cfg).to(device)
    sd = {k: v.to(device=device, dtype=m.state_dict()[k].dtype) for k, v in ck["model_state_dict"].items()}
    m.load_state_dict(sd, strict=True)
    m.eval()
    return m


@torch.no_grad()
def eval_context_extrapolation(
    model: CytoCortexScalingLM,
    val_tokens: np.ndarray,
    ctx_lens: List[int],
    device: torch.device,
    amp_dt: torch.dtype,
) -> Dict:
    out = {}
    for L in ctx_lens:
        n_seqs = 16 if L <= 2048 else (8 if L <= 4096 else 4)
        losses = []
        for i in range(n_seqs):
            s0 = i * (L + 1)
            if s0 + L + 1 > len(val_tokens):
                break
            arr = torch.from_numpy(val_tokens[s0 : s0 + L + 1].astype(np.int64)).to(device)
            xb, yb = arr[:-1].unsqueeze(0), arr[1:].unsqueeze(0)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
                lg = model(xb)
                loss = F.cross_entropy(lg.view(-1, model.cfg.vocab_size), yb.view(-1))
            losses.append(float(loss.item()))
        mean_ce = sum(losses) / max(1, len(losses))
        out[f"ctx_{L}"] = {
            "val_ce": round(mean_ce, 5),
            "ppl": round(math.exp(min(20.0, mean_ce)), 2),
            "n_seqs": len(losses),
        }
    return out


@torch.no_grad()
def eval_needle_in_fineweb_haystack(
    model: CytoCortexScalingLM,
    val_tokens: np.ndarray,
    distances: List[int],
    device: torch.device,
    amp_dt: torch.dtype,
) -> Dict:
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    facts = [
        ("The secret access code for Vault Meridian is", " 7492."),
        ("The telemetry frequency of Probe Kestrel is", " 8315."),
        ("The archive key for Sector Orpheus is", " 6204."),
        ("The calibration password for Node Zephyr is", " 9158."),
        ("The emergency beacon ID for Station Lyra is", " 3847."),
        ("The reactor coolant index for Unit Borealis is", " 5029."),
        ("The encryption salt for Channel Solis is", " 2671."),
        ("The orbital docking pin for Craft Hyperion is", " 4183."),
    ]
    res = {}
    for dist in distances:
        nlls_with, nlls_without, top1_hits = [], [], 0
        for idx, (prefix, answer) in enumerate(facts):
            p_ids = enc.encode_ordinary(prefix)
            a_ids = enc.encode_ordinary(answer)
            q_ids = enc.encode_ordinary("\nQuestion: " + prefix)
            # Slice real FineWeb-Edu haystack of exact length `dist`
            h_start = 500_000 + idx * 4096
            hay = val_tokens[h_start : h_start + dist].astype(np.int64).tolist()

            seq_with = p_ids + a_ids + hay + q_ids + a_ids
            seq_no = hay + q_ids + a_ids
            a_len = len(a_ids)

            def _score_tail(seq_ids):
                t = torch.tensor(seq_ids, dtype=torch.long, device=device)
                xb, yb = t[:-1].unsqueeze(0), t[1:].unsqueeze(0)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
                    lg = model(xb)
                tail_lg = lg[0, -a_len:, :].float()
                tail_y = yb[0, -a_len:]
                nll = float(F.cross_entropy(tail_lg, tail_y).item())
                hit = int((tail_lg[0].argmax().item() == tail_y[0].item()))
                return nll, hit

            n_w, h_w = _score_tail(seq_with)
            n_wo, _ = _score_tail(seq_no)
            nlls_with.append(n_w)
            nlls_without.append(n_wo)
            top1_hits += h_w

        mean_w = sum(nlls_with) / len(nlls_with)
        mean_wo = sum(nlls_without) / len(nlls_without)
        res[f"dist_{dist}"] = {
            "nll_with_needle": round(mean_w, 4),
            "nll_without_needle": round(mean_wo, 4),
            "retrieval_gain_nats": round(mean_wo - mean_w, 4),
            "first_tok_acc": round(top1_hits / len(facts), 4),
        }
    return res


@torch.no_grad()
def eval_phase2_0bp_continual(
    model: CytoCortexScalingLM,
    val_tokens: np.ndarray,
    device: torch.device,
    amp_dt: torch.dtype,
) -> Dict:
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")

    # 1. Base FineWeb-Edu anchor & baseline val_ce
    base_seqs = [
        torch.from_numpy(val_tokens[i * 512 : (i + 1) * 512].astype(np.int64))
        for i in range(16)
    ]
    model.register_base_anchor_0bp(base_seqs[:8])

    def _eval_seqs(seqs: List[torch.Tensor], use_mem: bool) -> float:
        tot = 0.0
        for s in seqs:
            t = s.to(device).unsqueeze(0)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
                lg = model(t[:, :-1], use_memory=use_mem)
                loss = F.cross_entropy(lg.view(-1, model.cfg.vocab_size), t[:, 1:].reshape(-1))
            tot += float(loss.item())
        return tot / max(1, len(seqs))

    base_before = _eval_seqs(base_seqs[8:], use_mem=False)

    # 2. Three genuinely unseen domain corpora (Aerospace, Clinical Oncology, Corporate Telemetry)
    domains = {
        "D1_aerospace": [
            "Aerospace flight log Kestrel-9: xenon Hall thruster operates in geosynchronous orbit at 720 km altitude with specific impulse 1840 seconds and cryogenic thermal radiator loop alpha stabilized at 214 Kelvin. Mission control verifies star-tracker quaternion lock and reaction wheel desaturation protocol omega-4.",
            "Aerospace flight log Kestrel-9: propellant manifold pressure holds steady at 4.82 bar while solar array wing B delivers 6.4 kilowatts across the eclipsing orbital window. Guidance computer executes attitude slew maneuver using dual ring-laser gyroscopes and redundant Ka-band telemetry downlinks.",
        ],
        "D2_clinical": [
            "Clinical oncology protocol Onco-412: biomarker panel measures circulating tumor DNA variant allele fraction below 0.12 percent after cycle four of targeted kinase inhibitor therapy. Hematology laboratory confirms neutrophil recovery and hepatic transaminase levels strictly within reference range.",
            "Clinical oncology protocol Onco-412: contrast-enhanced thoracic imaging demonstrates partial radiographic response with 42 percent reduction in primary mediastinal lesion diameter. Multidisciplinary tumor board schedules molecular profiling follow-up and echocardiographic ejection fraction monitoring.",
        ],
        "D3_corporate": [
            "Internal operations ledger Project Orion: regional logistics hub Monterrey dispatches refrigerated semiconductor wafers under ISO-14644 cleanroom chain-of-custody seals to assembly cluster Guadalajara. Quarterly audit reconciles ledger SKU-8841 with zero customs variance and 99.4 percent on-time arrival.",
            "Internal operations ledger Project Orion: treasury risk desk hedges quarterly silicon procurement exposure via forward currency contracts and automated ERP batch reconciliation. Supply chain director approves buffer inventory expansion for wafer lithography consumables through fiscal quarter four.",
        ],
    }

    dom_tensors = {
        name: [torch.tensor(enc.encode_ordinary(txt), dtype=torch.long) for txt in docs]
        for name, docs in domains.items()
    }
    dom_before = {name: round(_eval_seqs(seqs, use_mem=False), 4) for name, seqs in dom_tensors.items()}

    consolidation_logs = []
    for name, seqs in dom_tensors.items():
        rep = model.learn_domain_0bp_lowrank(seqs, n_passes=6, eta=0.35, ridge=0.25)
        consolidation_logs.append({"domain": name, **rep})

    base_after = _eval_seqs(base_seqs[8:], use_mem=True)
    dom_after = {name: round(_eval_seqs(seqs, use_mem=True), 4) for name, seqs in dom_tensors.items()}

    # Reversible disable check
    model.phase2_bank.enabled = False
    base_disabled = _eval_seqs(base_seqs[8:], use_mem=True)
    model.phase2_bank.enabled = True

    return {
        "w_base_all_immutable": all(c["base_immutable"] for c in consolidation_logs),
        "fineweb_val_before": round(base_before, 5),
        "fineweb_val_after_3domains": round(base_after, 5),
        "fineweb_forgetting_delta": round(base_after - base_before, 5),
        "reversible_disable_delta": round(abs(base_disabled - base_before), 6),
        "domains_before_ce": dom_before,
        "domains_after_0bp_ce": dom_after,
        "domains_ce_drop": {k: round(dom_before[k] - dom_after[k], 4) for k in dom_before},
        "consolidation_logs": consolidation_logs,
    }


@torch.no_grad()
def eval_calibron_ood_auroc(
    model: CytoCortexScalingLM,
    val_tokens: np.ndarray,
    device: torch.device,
    amp_dt: torch.dtype,
) -> Dict:
    def _auroc(id_scores: List[float], ood_scores: List[float]) -> float:
        wins = 0.0
        total = len(id_scores) * len(ood_scores)
        for a in id_scores:
            for b in ood_scores:
                if b > a:
                    wins += 1.0
                elif b == a:
                    wins += 0.5
        return wins / max(1, total)

    id_u, ood_rand_u, ood_rep_u = [], [], []
    id_ent, ood_rand_ent = [], []
    L = 256
    for i in range(24):
        arr = torch.from_numpy(val_tokens[200_000 + i * L : 200_000 + (i + 1) * L].astype(np.int64)).to(device).unsqueeze(0)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
            lg, aux = model(arr, return_aux=True)
        id_u.append(float(aux["u_epi"].mean().item()))
        p = F.softmax(lg.float(), dim=-1)
        id_ent.append(float(-(p * (p.clamp_min(1e-9)).log()).sum(-1).mean().item()))

        # Far-OOD 1: Uniform random token stream (high entropy noise)
        rnd = torch.randint(0, 50257, (1, L), device=device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
            lg_r, aux_r = model(rnd, return_aux=True)
        ood_rand_u.append(float(aux_r["u_epi"].mean().item()))
        pr = F.softmax(lg_r.float(), dim=-1)
        ood_rand_ent.append(float(-(pr * (pr.clamp_min(1e-9)).log()).sum(-1).mean().item()))

        # Far-OOD 2: Degenerate rare-token repetition loop (low softmax entropy trap!)
        rare_tok = 45000 + (i * 137) % 4000
        rep = torch.full((1, L), rare_tok, dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
            _, aux_rep = model(rep, return_aux=True)
        ood_rep_u.append(float(aux_rep["u_epi"].mean().item()))

    return {
        "id_epistemic_mean": round(sum(id_u) / len(id_u), 5),
        "ood_random_epistemic_mean": round(sum(ood_rand_u) / len(ood_rand_u), 5),
        "ood_rare_loop_epistemic_mean": round(sum(ood_rep_u) / len(ood_rep_u), 5),
        "auroc_calibron_random_ood": round(_auroc(id_u, ood_rand_u), 4),
        "auroc_calibron_rare_loop_ood": round(_auroc(id_u, ood_rep_u), 4),
        "auroc_softmax_ent_random_ood": round(_auroc(id_ent, ood_rand_ent), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=str, default="/workspace/runs")
    ap.add_argument("--shards-dir", type=str, default="/workspace/shards_fineweb_300m")
    ap.add_argument("--out-json", type=str, default="/workspace/runs/phase1_50m_deep_eval.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dt = preferred_mm_dtype(device)
    val_tokens = np.memmap(Path(args.shards_dir) / "val_0000.bin", dtype=np.uint16, mode="r")

    arms = {
        "cytocortex": Path(args.runs_dir) / "cytocortex_50m_ctx2048" / "ckpt_best.pt",
        "deltanet": Path(args.runs_dir) / "deltanet_50m_ctx2048" / "ckpt_best.pt",
        "transformer": Path(args.runs_dir) / "transformer_50m_ctx2048" / "ckpt_best.pt",
    }

    report = {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "arms": {}}

    for name, ckpt_p in arms.items():
        if not ckpt_p.exists():
            print(f"[SKIP] Missing {ckpt_p}", flush=True)
            continue
        print(f"\n=== EVALUATING {name.upper()} ({ckpt_p}) ===", flush=True)
        model = load_trained_model(ckpt_p, device, max_seq_len=8192)
        arm_rep = {
            "params": model.param_count(),
            "kv_bytes_per_token": model.kv_cache_bytes_per_token(),
        }
        arm_rep["context_extrapolation"] = eval_context_extrapolation(model, val_tokens, [2048, 4096, 8192], device, amp_dt)
        print("  [Axis 1 · Context Extrap]", arm_rep["context_extrapolation"], flush=True)

        arm_rep["needle_retrieval"] = eval_needle_in_fineweb_haystack(model, val_tokens, [128, 512, 1536], device, amp_dt)
        print("  [Axis 2 · Needle Haystack]", arm_rep["needle_retrieval"], flush=True)

        if name == "cytocortex":
            arm_rep["phase2_0bp_continual"] = eval_phase2_0bp_continual(model, val_tokens, device, amp_dt)
            print("  [Axis 3 · Phase-2 0-BP]", {k: v for k, v in arm_rep["phase2_0bp_continual"].items() if k != "consolidation_logs"}, flush=True)

            arm_rep["epistemic_calibron"] = eval_calibron_ood_auroc(model, val_tokens, device, amp_dt)
            print("  [Axis 4 · Calibron OOD]", arm_rep["epistemic_calibron"], flush=True)

        report["arms"][name] = arm_rep
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    out_p = Path(args.out_json)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== SAVED 4-AXIS 50M DEEP EVAL -> {out_p} ({report['elapsed_sec']}s) ===", flush=True)


if __name__ == "__main__":
    main()
