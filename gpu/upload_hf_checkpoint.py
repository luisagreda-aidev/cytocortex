"""
Secure RunPod -> Hugging Face Hub Checkpoint Uploader for CytoCortex v1.2.
Reads HF token from stdin (or HF_TOKEN env) so secrets never appear in CLI args or disk.
Exports compact BF16 weights (`model_bf16.pt`, ~109 MB for 50M) alongside full resumable
`ckpt_best.pt` + `metrics.jsonl` + `run_summary.json` + Phase-0 benchmarks.
"""
import argparse
import os
import sys
from pathlib import Path

import torch
from huggingface_hub import HfApi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", type=str, required=True)
    ap.add_argument("--runs-dir", type=str, default="/workspace/runs")
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--include-phase0", action="store_true")
    ap.add_argument("--bf16-only", action="store_true", help="Upload compact model_bf16.pt without optimizer ckpt_best.pt")
    ap.add_argument("--readme", type=str, default="", help="Optional local README.md Model Card path")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--stdin-token", action="store_true")
    args = ap.parse_args()

    tok = sys.stdin.readline().strip() if args.stdin_token else os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        raise RuntimeError("Missing HF token (pass via --stdin-token or HF_TOKEN env).")

    api = HfApi(token=tok)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    runs_dir = Path(args.runs_dir)

    for arm in args.arms:
        d = runs_dir / arm
        if not d.exists():
            print(f"[SKIP] Missing {d}", flush=True)
            continue
        ckpt_p = d / "ckpt_best.pt"
        bf16_p = d / "model_bf16.pt"
        if ckpt_p.exists() and not bf16_p.exists():
            ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            sd_bf16 = {
                k: (v.to(torch.bfloat16) if v.is_floating_point() else v)
                for k, v in ck["model_state_dict"].items()
            }
            torch.save(
                {
                    "cfg": ck["cfg"],
                    "model_state_dict": sd_bf16,
                    "step": ck["step"],
                    "tokens_seen": ck["tokens_seen"],
                    "best_val": ck["best_val"],
                },
                bf16_p,
            )
            print(f"[EXPORT] {arm}/model_bf16.pt ({bf16_p.stat().st_size / 1e6:.1f} MB)", flush=True)

        fnames = ["run_summary.json", "metrics.jsonl", "deep_eval_1.3b.json", "model_bf16.pt"]
        if not args.bf16_only:
            fnames.append("ckpt_best.pt")
        for fname in fnames:
            fp = d / fname
            if fp.exists():
                api.upload_file(
                    path_or_fileobj=str(fp),
                    path_in_repo=f"{arm}/{fname}",
                    repo_id=args.repo_id,
                    repo_type="model",
                )
                print(f"[HF OK] {arm}/{fname} ({fp.stat().st_size / 1e6:.2f} MB)", flush=True)

    if args.readme and Path(args.readme).exists():
        api.upload_file(
            path_or_fileobj=args.readme,
            path_in_repo="README.md",
            repo_id=args.repo_id,
            repo_type="model",
        )
        print(f"[HF OK] README.md ({Path(args.readme).stat().st_size / 1e3:.1f} KB)", flush=True)

    if args.include_phase0:
        for bname in ["bench_50m_2k", "bench_150m_2k", "bench_50m_8k"]:
            bp = Path("/workspace") / bname / "phase0_bench.json"
            if bp.exists():
                api.upload_file(
                    path_or_fileobj=str(bp),
                    path_in_repo=f"phase0/{bname}.json",
                    repo_id=args.repo_id,
                    repo_type="model",
                )
                print(f"[HF OK] phase0/{bname}.json", flush=True)

    print(f"[ALL UPLOADED] https://huggingface.co/{args.repo_id}", flush=True)


if __name__ == "__main__":
    main()
