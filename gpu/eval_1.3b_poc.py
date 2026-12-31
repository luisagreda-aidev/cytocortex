"""
4-Axis Deep Evaluation & Generation Sample Script for CytoCortex-1.3B Proof-of-Trainability Checkpoint.
Measures:
  1. Held-out FineWeb-Edu Val CE & Perplexity at ctx=2048 (ID), 4096 (2x OOD), 8192 (4x OOD).
  2. Real-Haystack Associative Retrieval (dist=128, 512, 1536).
  3. Phase-2 0-BP Continual Learning (`LoRAEpisodicBank`, rank=32) across 3 unseen technical domains
     with strict W_base SHA-256 immutability & FineWeb-Edu forgetting check.
  4. Single-Pass Epistemic Calibron Far-OOD AUROC (random tokens + rare-token repetition loop).
  5. Greedy/Top-k raw text continuations demonstrating real English fluency emerging after ~80-100M tokens.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gpu.eval_phase1_50m_suite import (
    eval_calibron_ood_auroc,
    eval_context_extrapolation,
    eval_needle_in_fineweb_haystack,
    eval_phase2_0bp_continual,
    load_trained_model,
)
from gpu.flash_metaplastic_deltanet import preferred_mm_dtype


@torch.no_grad()
def sample_generations(model, device: torch.device, amp_dt: torch.dtype) -> list:
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    prompts = [
        "The laws of thermodynamics govern how energy is",
        "In cellular neuroscience, active dendritic compartments allow neurons to",
        "During the twentieth century, advances in computing transformed",
    ]
    outs = []
    for p in prompts:
        ids = enc.encode_ordinary(p)
        toks = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
        for _ in range(48):
            with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
                lg = model(toks)
            next_lg = lg[0, -1, :].float() / 0.8
            vals, idx = torch.topk(next_lg, k=40)
            probs = F.softmax(vals, dim=-1)
            nxt = idx[torch.multinomial(probs, 1)]
            toks = torch.cat([toks, nxt.view(1, 1)], dim=1)
        gen = enc.decode(toks[0, len(ids) :].tolist())
        outs.append({"prompt": p, "continuation": gen})
        print(f"  [GEN] {p} -> {gen[:140]!r}", flush=True)
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="/workspace/runs/cytocortex_1.3b_ctx2048/ckpt_best.pt")
    ap.add_argument("--shards-dir", type=str, default="/workspace/shards_fineweb_120m")
    ap.add_argument("--out-json", type=str, default="/workspace/runs/cytocortex_1.3b_ctx2048/deep_eval_1.3b.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dt = preferred_mm_dtype(device)
    val_tokens = np.memmap(Path(args.shards_dir) / "val_0000.bin", dtype=np.uint16, mode="r")

    print(f"=== EVALUATING CYTOCORTEX-1.3B ({args.ckpt}) ===", flush=True)
    model = load_trained_model(Path(args.ckpt), device, max_seq_len=8192)
    rep = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "params": model.param_count(),
        "kv_bytes_per_token": model.kv_cache_bytes_per_token(),
        "kv_reduction_vs_transformer": round(model.cfg.n_layers / max(1, len(model.cfg.pointer_layers)), 2),
    }
    rep["context_extrapolation"] = eval_context_extrapolation(model, val_tokens, [2048, 4096, 8192], device, amp_dt)
    print("  [Axis 1 · Context Extrap]", rep["context_extrapolation"], flush=True)

    rep["needle_retrieval"] = eval_needle_in_fineweb_haystack(model, val_tokens, [128, 512, 1536], device, amp_dt)
    print("  [Axis 2 · Needle Haystack]", rep["needle_retrieval"], flush=True)

    rep["generations_before_0bp"] = sample_generations(model, device, amp_dt)

    rep["phase2_0bp_continual"] = eval_phase2_0bp_continual(model, val_tokens, device, amp_dt)
    print("  [Axis 3 · Phase-2 0-BP]", {k: v for k, v in rep["phase2_0bp_continual"].items() if k != "consolidation_logs"}, flush=True)

    rep["epistemic_calibron"] = eval_calibron_ood_auroc(model, val_tokens, device, amp_dt)
    print("  [Axis 4 · Calibron OOD]", rep["epistemic_calibron"], flush=True)

    rep["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    out_p = Path(args.out_json)
    out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"=== SAVED 1.3B DEEP EVAL -> {out_p} ({rep['elapsed_sec']}s) ===", flush=True)


if __name__ == "__main__":
    main()
