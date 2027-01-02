"""
Stateless Multi-GPU / Cross-GPU Scaling Trainer for CytoCortex v1.2 on RunPod (Zero-Waste Architecture).

Implements ALL THREE hardware-escalation & zero-waste mechanisms:
  1. Hardware-Agnostic Checkpointing & Auto-Resume (`--resume auto`):
     - Saves `ckpt_latest.pt` (model weights + DecoupledMuonAdamW state + step + exact token cursor
       + RNG states) + `metrics.jsonl` every `--save-every-min` minutes AND on SIGTERM/SIGINT preemption!
     - Optional non-blocking background upload to a private Hugging Face Hub repo (`--hf-repo`, reading
       `HF_TOKEN` from environment only) or local RunPod Network Volume (`/workspace/...`).
     - Seamlessly switch RTX 4090 ($0.34/h) -> RTX 5090 ($0.69/h) -> A100/PRO 6000 ($1.39-$1.69/h)
       and resume at the EXACT step and EXACT token stream position!
  2. Fixed Global Batch (`--global-batch-tokens 262144`) + Automatic VRAM-Aware Dynamic `grad_accum`:
     - Probes available GPU VRAM and auto-selects `(micro_batch, grad_accum)` so the mathematical
       global batch gradient is 100% IDENTICAL across 24GB / 32GB / 48GB / 80GB / 96GB GPUs.
     - Live OOM backoff (`micro_batch //= 2, grad_accum *= 2`) retries cleanly without crashing.
  3. Mandatory Watchdog + Budget Cap (`--max-hours`) + Auto-Shutdown (`runpodctl stop pod`):
     - Automatically detects NaN/Inf/loss spikes, rolls back to last clean checkpoint, halves LR,
       and cleanly halts after `--max-bad-steps` consecutive anomalies.
     - On completion, budget cap, or watchdog halt, flushes all HF uploads and runs
       `runpodctl stop pod $RUNPOD_POD_ID` so you NEVER pay idle overnight GPU hours!

Includes `--bench-phase0` for a 60-second GPU Gate-1 audit (Flash-Metaplastic-DeltaNet Triton
BF16 parity + real tok/s comparison vs. Transformer Flash SDPA + DeltaNet).
"""
import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gpu.cytocortex_scaling import (
    CytoCortexScalingLM,
    DecoupledMuonAdamW,
    ScalingLMConfig,
    make_scaling_config,
)
from gpu.flash_metaplastic_deltanet import audit_flash_metaplastic_deltanet, preferred_mm_dtype


# ============================================================================
# 1. Deterministic Memory-Mapped Shard Loader (Exact Cursor Resumption!)
# ============================================================================
class MemmapShardStream:
    """
    Zero-RAM-copy uint16 shard reader with exact integer `cursor` serialization so
    switching GPUs on RunPod resumes at the exact next token without duplicating data.
    """

    def __init__(self, shard_dir: Path, split: str = "train"):
        manifest_path = shard_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing manifest.json in {shard_dir}. Run gpu/prep_fineweb_shards.py first.")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        key = "train_shards" if split == "train" else "val_shards"
        self.files = [shard_dir / s["file"] for s in self.manifest[key]]
        self.mmaps = [np.memmap(p, dtype=np.uint16, mode="r") for p in self.files]
        self.lengths = [len(m) for m in self.mmaps]
        self.cum_lengths = np.cumsum([0] + self.lengths)
        self.total_tokens = int(self.cum_lengths[-1])
        self.vocab_size = int(self.manifest.get("vocab_size", 50304))
        self.cursor = 0

    def _slice_contiguous(self, start: int, length: int) -> np.ndarray:
        start = start % max(1, self.total_tokens - length - 1)
        out = np.empty(length, dtype=np.int64)
        rem = length
        pos = start
        dst = 0
        while rem > 0:
            s_idx = int(np.searchsorted(self.cum_lengths, pos, side="right") - 1)
            s_idx = min(s_idx, len(self.mmaps) - 1)
            local = pos - int(self.cum_lengths[s_idx])
            avail = self.lengths[s_idx] - local
            take = min(rem, avail)
            out[dst : dst + take] = self.mmaps[s_idx][local : local + take]
            dst += take
            rem -= take
            pos = (pos + take) % self.total_tokens
        return out

    def next_batch(self, batch_size: int, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        span = seq_len + 1
        xs, ys = [], []
        for _ in range(batch_size):
            arr = self._slice_contiguous(self.cursor, span)
            self.cursor = (self.cursor + seq_len) % max(1, self.total_tokens - span)
            xs.append(arr[:-1])
            ys.append(arr[1:])
        x = torch.from_numpy(np.stack(xs)).to(device, non_blocking=True)
        y = torch.from_numpy(np.stack(ys)).to(device, non_blocking=True)
        return x, y


# ============================================================================
# 2. Automatic VRAM-Aware (micro_batch, grad_accum) Planner
# ============================================================================
def auto_plan_microbatch(
    preset: str,
    seq_len: int,
    global_batch_tokens: int,
    world_size: int,
    vram_gb: float,
    grad_ckpt: bool,
    override_micro: int = 0,
) -> Tuple[int, int, int]:
    """
    Chooses largest safe power-of-two `micro_batch` for the active GPU's VRAM while
    keeping `actual_global_tokens == micro_batch * world_size * grad_accum * seq_len`
    mathematically invariant across RTX 4090 (24G), RTX 5090 (32G), L40S (48G),
    A100/H100 (80G), and RTX PRO 6000 (96G)!
    """
    seqs_per_step = max(1, global_batch_tokens // (seq_len * world_size))
    if override_micro > 0:
        mb = min(override_micro, seqs_per_step)
    else:
        # Conservative empirical memory budget (GB per sequence @ seq_len=1024 in BF16)
        gb_per_seq_1k = {"micro": 0.08, "50m": 0.45, "150m": 0.95, "350m": 2.10, "700m": 4.20, "1.3b": 6.50}.get(preset, 1.0)
        static_gb = {"micro": 0.2, "50m": 1.2, "150m": 3.0, "350m": 6.5, "700m": 13.0, "1.3b": 22.0}.get(preset, 3.0)
        if grad_ckpt:
            gb_per_seq_1k *= 0.42
        gb_per_seq = gb_per_seq_1k * (seq_len / 1024.0)
        usable = max(1.0, vram_gb * 0.80 - static_gb)
        raw_mb = max(1, int(usable // max(0.05, gb_per_seq)))
        # Snap down to power of two that divides seqs_per_step cleanly if possible
        mb = 1
        while (mb * 2) <= raw_mb and (mb * 2) <= seqs_per_step:
            mb *= 2
        while mb > 1 and (seqs_per_step % mb != 0):
            mb //= 2
    grad_accum = max(1, seqs_per_step // mb)
    actual_global_tokens = mb * grad_accum * world_size * seq_len
    return mb, grad_accum, actual_global_tokens


# ============================================================================
# 3. Non-Blocking Hugging Face Hub Sync + Mandatory RunPod Auto-Stop
# ============================================================================
class AsyncHFSync:
    """Uploads checkpoints & metrics to a private HF Hub repo in a background thread."""

    def __init__(self, hf_repo: str = "", run_name: str = "run"):
        self.hf_repo = hf_repo.strip()
        self.run_name = run_name
        self.token = os.environ.get("HF_TOKEN", "").strip()
        self.enabled = bool(self.hf_repo and self.token)
        self._thread: Optional[threading.Thread] = None
        self._repo_ready = False

    def _ensure_repo(self):
        if self._repo_ready or not self.enabled:
            return
        from huggingface_hub import HfApi
        api = HfApi(token=self.token)
        api.create_repo(repo_id=self.hf_repo, repo_type="model", private=True, exist_ok=True)
        self._repo_ready = True

    def try_download_latest(self, dst_dir: Path) -> Optional[Path]:
        if not self.enabled:
            return None
        try:
            from huggingface_hub import hf_hub_download
            remote_path = f"{self.run_name}/ckpt_latest.pt"
            local_cached = hf_hub_download(
                repo_id=self.hf_repo, filename=remote_path, repo_type="model", token=self.token
            )
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / "ckpt_latest.pt"
            shutil.copy2(local_cached, dst)
            print(f"[HF RESUME] Downloaded {remote_path} -> {dst}", flush=True)
            return dst
        except Exception as e:
            print(f"[HF RESUME] No remote checkpoint found ({type(e).__name__}); starting fresh.", flush=True)
            return None

    def push_async(self, files: List[Path]):
        if not self.enabled:
            return
        self.wait()
        existing = [p for p in files if p.exists()]
        if not existing:
            return

        def _worker():
            try:
                from huggingface_hub import HfApi
                self._ensure_repo()
                api = HfApi(token=self.token)
                for p in existing:
                    api.upload_file(
                        path_or_fileobj=str(p),
                        path_in_repo=f"{self.run_name}/{p.name}",
                        repo_id=self.hf_repo,
                        repo_type="model",
                    )
                print(f"[HF SYNC] Pushed {[p.name for p in existing]} -> {self.hf_repo}/{self.run_name}", flush=True)
            except Exception as e:
                print(f"[HF SYNC WARN] Upload failed ({type(e).__name__}: {str(e)[:120]})", flush=True)

        self._thread = threading.Thread(target=_worker, daemon=False)
        self._thread.start()

    def wait(self):
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=600)


def trigger_runpod_autostop(enabled: bool, dry_run: bool, reason: str) -> Dict:
    """Flushes and executes `runpodctl stop pod $RUNPOD_POD_ID` to eliminate idle GPU billing."""
    pod_id = os.environ.get("RUNPOD_POD_ID", "").strip()
    cmd = ["runpodctl", "stop", "pod", pod_id or "<RUNPOD_POD_ID>"]
    info = {"auto_stop_enabled": enabled, "dry_run": dry_run, "reason": reason, "pod_id_present": bool(pod_id), "cmd": " ".join(cmd)}
    if not enabled:
        print(f"[AUTO-STOP] Disabled (reason={reason}).", flush=True)
        return info
    if dry_run:
        print(f"[AUTO-STOP DRY-RUN] Would run: {' '.join(cmd)} (reason={reason})", flush=True)
        info["executed"] = False
        return info
    if not pod_id:
        print(f"[AUTO-STOP WARN] RUNPOD_POD_ID not set in environment; skipping stop (reason={reason}).", flush=True)
        info["executed"] = False
        return info
    print(f"[AUTO-STOP] Executing: {' '.join(cmd)} (reason={reason})", flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    info["executed"] = True
    info["returncode"] = res.returncode
    info["stdout"] = res.stdout.strip()[:200]
    return info


# ============================================================================
# 4. Cosine LR Schedule, Validation, Checkpoint Save/Load & Phase-0 Gate Bench
# ============================================================================
def cosine_lr_scale(step: int, warmup: int, total: int, min_ratio: float = 0.10) -> float:
    if step <= warmup:
        return max(1e-3, step / max(1, warmup))
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def evaluate_val_loss(
    model: CytoCortexScalingLM,
    val_stream: MemmapShardStream,
    seq_len: int,
    batch_size: int,
    max_batches: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> float:
    model.eval()
    saved_cursor = val_stream.cursor
    val_stream.cursor = 0
    total_loss = 0.0
    n = 0
    use_amp = device.type == "cuda" and amp_dtype != torch.float32
    for _ in range(max_batches):
        xb, yb = val_stream.next_batch(batch_size, seq_len, device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            lg = model(xb)
            loss = F.cross_entropy(lg.view(-1, lg.shape[-1]), yb.view(-1))
        total_loss += float(loss.item())
        n += 1
    val_stream.cursor = saved_cursor
    return total_loss / max(1, n)


def save_stateless_checkpoint(
    path: Path,
    model: CytoCortexScalingLM,
    opt: DecoupledMuonAdamW,
    step: int,
    tokens_seen: int,
    data_cursor: int,
    best_val: float,
    lr_backoff: float,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    # Preserve exact FP32 master weights so cross-GPU resume never loses mantissa precision
    # during late-stage low-LR cosine decay (forward/backward still run in native BF16 Tensor Cores).
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload = {
        "cfg": asdict(model.cfg),
        "model_state_dict": sd,
        "optimizer_state_dict": opt.state_dict(),
        "step": step,
        "tokens_seen": tokens_seen,
        "data_cursor": data_cursor,
        "best_val": best_val,
        "lr_backoff": lr_backoff,
        "rng_cpu": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def load_stateless_checkpoint(
    path: Path,
    model: CytoCortexScalingLM,
    opt: DecoupledMuonAdamW,
    device: torch.device,
) -> Dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd = {k: v.to(device=device, dtype=model.state_dict()[k].dtype) for k, v in ckpt["model_state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    opt.load_state_dict(ckpt["optimizer_state_dict"])
    if ckpt.get("rng_cpu") is not None:
        torch.set_rng_state(ckpt["rng_cpu"])
    if device.type == "cuda" and ckpt.get("rng_cuda") is not None:
        try:
            torch.cuda.set_rng_state(ckpt["rng_cuda"])
        except Exception:
            pass
    return {
        "step": int(ckpt["step"]),
        "tokens_seen": int(ckpt["tokens_seen"]),
        "data_cursor": int(ckpt["data_cursor"]),
        "best_val": float(ckpt.get("best_val", float("inf"))),
        "lr_backoff": float(ckpt.get("lr_backoff", 1.0)),
    }


def run_phase0_gate_benchmark(
    preset: str,
    seq_len: int,
    device: torch.device,
    grad_ckpt: bool = False,
    use_compile: bool = False,
    override_batch: int = 0,
) -> Dict:
    """
    Fast 60-second Phase-0 Gate-1 Audit on GPU (or smoke check on CPU):
      1. Audits Flash-Metaplastic-DeltaNet Triton BF16 forward/backward exactness.
      2. Measures real tok/s & peak VRAM for CytoCortex v1.3 vs Transformer (SDPA) vs DeltaNet!
    """
    print(f"=== PHASE-0 GATE-1 BENCHMARK (preset={preset}, seq_len={seq_len}, grad_ckpt={grad_ckpt}, compile={use_compile}, device={device}) ===", flush=True)
    kernel_audit = audit_flash_metaplastic_deltanet(device=device, benchmark=(device.type == "cuda"))
    print(f"  [KERNEL AUDIT] all_passed={kernel_audit['all_passed']} | fwd_fp32={kernel_audit['fwd_err_fp32']:.2e} | causality={kernel_audit['causality_err']}", flush=True)

    amp_dt = preferred_mm_dtype(device)
    use_amp = device.type == "cuda" and amp_dt != torch.float32
    if override_batch > 0:
        B = override_batch
    elif device.type == "cuda":
        if seq_len >= 8192 or preset in ("350m", "700m", "1.3b"):
            B = 1
        elif seq_len >= 4096 or preset == "150m":
            B = 2
        else:
            B = 4
    else:
        B = 2
    iters = 8 if device.type == "cuda" else 2
    warmup = 4 if (device.type == "cuda" and use_compile) else (3 if device.type == "cuda" else 1)
    results = {"preset": preset, "seq_len": seq_len, "batch": B, "grad_ckpt": grad_ckpt, "compile": use_compile, "kernel_audit": kernel_audit, "models": {}}

    for arch in ["cytocortex", "transformer", "deltanet"]:
        if use_compile and hasattr(torch, "_dynamo"):
            torch._dynamo.reset()
        cfg = make_scaling_config(preset, arch, max_seq_len=max(seq_len, 2048), grad_ckpt=grad_ckpt)
        model = CytoCortexScalingLM(cfg).to(device)
        if use_compile and device.type == "cuda":
            model.compile_fast_submodules()
        opt = DecoupledMuonAdamW(model, base_lr=5e-4, use_muon=True)
        xb = torch.randint(0, cfg.vocab_size, (B, seq_len), device=device)
        yb = torch.randint(0, cfg.vocab_size, (B, seq_len), device=device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(warmup):
            opt.zero_grad()
            with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=use_amp):
                lg = model(xb)
                loss = F.cross_entropy(lg.view(-1, cfg.vocab_size), yb.view(-1))
            loss.backward()
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            opt.zero_grad()
            with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=use_amp):
                lg = model(xb)
                loss = F.cross_entropy(lg.view(-1, cfg.vocab_size), yb.view(-1))
            loss.backward()
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        tok_s = (B * seq_len * iters) / max(1e-6, dt)
        peak_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
        results["models"][arch] = {
            "params": model.param_count(),
            "kv_bytes_per_tok": model.kv_cache_bytes_per_token(),
            "tok_per_sec": round(tok_s, 1),
            "peak_vram_gb": round(peak_gb, 2),
        }
        print(
            f"  [{arch:<11s}] params={model.param_count()/1e6:6.2f}M | tok/s={tok_s:9.1f} | "
            f"peak_vram={peak_gb:5.2f} GB | kv_B/tok={model.kv_cache_bytes_per_token()}",
            flush=True,
        )
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    cyto_tps = results["models"]["cytocortex"]["tok_per_sec"]
    trf_tps = results["models"]["transformer"]["tok_per_sec"]
    results["cyto_vs_trf_speed_ratio"] = round(cyto_tps / max(1e-6, trf_tps), 3)
    results["gate1_speed_ok"] = results["cyto_vs_trf_speed_ratio"] >= 0.70
    print(f"  [GATE-1 SPEED RATIO] CytoCortex / Transformer = {results['cyto_vs_trf_speed_ratio']:.3f}x", flush=True)
    return results


# ============================================================================
# 5. Main Stateless RunPod Training Loop
# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["cytocortex", "transformer", "deltanet"], default="cytocortex")
    ap.add_argument("--preset", choices=["micro", "50m", "150m", "350m", "700m", "1.3b"], default="50m")
    ap.add_argument("--shards-dir", type=str, default="")
    ap.add_argument("--out-dir", type=str, default="./runs/cyto_run")
    ap.add_argument("--run-name", type=str, default="")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--global-batch-tokens", type=int, default=262144)
    ap.add_argument("--micro-batch", type=int, default=0, help="0 = auto-select based on GPU VRAM")
    ap.add_argument("--target-tokens", type=int, default=1_000_000_000)
    ap.add_argument("--max-steps", type=int, default=0, help="Global schedule step horizon (overrides target-tokens)")
    ap.add_argument("--stop-at-step", type=int, default=0, help="Pause cleanly at this step without altering global LR cosine schedule")
    ap.add_argument("--max-hours", type=float, default=0.0, help="Budget wall-clock guard (0 = unlimited)")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--sp-weight", type=float, default=0.01)
    ap.add_argument("--cal-weight", type=float, default=0.05)
    ap.add_argument("--atp-weight", type=float, default=0.50, help="Metabolic ATP budget loss weight for v2 shunt_compact FFN")
    ap.add_argument("--metabolic-mode", choices=["dense", "shunt_compact", "random_compact"], default="dense")
    ap.add_argument("--metabolic-rate", type=float, default=0.40, help="Target active FFN token fraction (rho) in v2")
    ap.add_argument("--metabolic-ffn-mult", type=float, default=1.0, help="FFN width multiplier for iso-FLOP v2 scaling")
    ap.add_argument("--no-muon", action="store_true")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--compile", action="store_true", help="Compile pure-PyTorch FFN/Pointer/Calibron submodules via torch.compile")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--val-batches", type=int, default=8)
    ap.add_argument("--save-every-min", type=float, default=20.0)
    ap.add_argument("--save-every-steps", type=int, default=250)
    ap.add_argument("--max-bad-steps", type=int, default=3)
    ap.add_argument("--resume", choices=["auto", "none"], default="auto")
    ap.add_argument("--hf-repo", type=str, default="", help="Private HF model repo for cross-GPU checkpoint sync")
    ap.add_argument("--auto-stop", action="store_true", help="Run `runpodctl stop pod $RUNPOD_POD_ID` on exit")
    ap.add_argument("--auto-stop-dry-run", action="store_true")
    ap.add_argument("--bench-phase0", action="store_true", help="Run 60s Gate-1 kernel + speed benchmark and exit")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if args.bench_phase0:
        out = run_phase0_gate_benchmark(
            args.preset,
            args.seq_len,
            device,
            grad_ckpt=args.grad_ckpt,
            use_compile=args.compile,
            override_batch=args.micro_batch,
        )
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "phase0_bench.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        return

    if not args.shards_dir:
        raise ValueError("Provide --shards-dir pointing to pre-tokenized shards (run gpu/prep_fineweb_shards.py first).")

    shard_dir = Path(args.shards_dir)
    train_stream = MemmapShardStream(shard_dir, split="train")
    val_stream = MemmapShardStream(shard_dir, split="val")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.run_name or f"{args.arch}_{args.preset}_ctx{args.seq_len}"
    hf_sync = AsyncHFSync(args.hf_repo, run_name)

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if device.type == "cuda" else 16.0
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    micro_batch, grad_accum, actual_global_tokens = auto_plan_microbatch(
        args.preset, args.seq_len, args.global_batch_tokens, world_size=1, vram_gb=vram_gb, grad_ckpt=args.grad_ckpt, override_micro=args.micro_batch
    )
    total_steps = args.max_steps if args.max_steps > 0 else max(1, math.ceil(args.target_tokens / actual_global_tokens))

    cfg = make_scaling_config(
        args.preset,
        args.arch,
        vocab_size=train_stream.vocab_size,
        max_seq_len=max(args.seq_len, 2048),
        grad_ckpt=args.grad_ckpt,
        metabolic_mode=args.metabolic_mode,
        metabolic_target_rate=args.metabolic_rate,
        metabolic_ffn_mult=args.metabolic_ffn_mult,
    )
    model = CytoCortexScalingLM(cfg).to(device)
    if args.compile and device.type == "cuda":
        model.compile_fast_submodules()
    opt = DecoupledMuonAdamW(model, base_lr=args.lr, use_muon=(not args.no_muon))

    amp_dtype = preferred_mm_dtype(device)
    use_amp = device.type == "cuda" and amp_dtype != torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    # --- Mechanism 1: Hardware-Agnostic Resume ---
    start_step = 0
    tokens_seen = 0
    best_val = float("inf")
    lr_backoff = 1.0
    ckpt_latest = out_dir / "ckpt_latest.pt"
    ckpt_best = out_dir / "ckpt_best.pt"
    metrics_path = out_dir / "metrics.jsonl"

    if args.resume == "auto":
        resume_file = ckpt_latest if ckpt_latest.exists() else hf_sync.try_download_latest(out_dir)
        if resume_file is not None and resume_file.exists():
            st = load_stateless_checkpoint(resume_file, model, opt, device)
            start_step = st["step"]
            tokens_seen = st["tokens_seen"]
            train_stream.cursor = st["data_cursor"]
            best_val = st["best_val"]
            lr_backoff = st["lr_backoff"]
            print(
                f"[RESUMED] {run_name} from step={start_step}/{total_steps} | "
                f"tokens={tokens_seen/1e6:.2f}M | cursor={train_stream.cursor:,} | best_val={best_val:.4f} | lr_backoff={lr_backoff}",
                flush=True,
            )

    print(
        f"=== STATELESS RUNPOD TRAINER [{run_name}] | gpu={gpu_name} ({vram_gb:.1f} GB) | amp={amp_dtype} ===\n"
        f"    params={model.param_count():,} | kv={model.kv_cache_bytes_per_token()} B/tok | "
        f"micro_batch={micro_batch} x grad_accum={grad_accum} x ctx={args.seq_len} = {actual_global_tokens:,} tok/step | "
        f"steps={start_step}..{total_steps}",
        flush=True,
    )

    # --- Preemption Signal Handler (SIGTERM / SIGINT) ---
    stop_flag = {"requested": False, "reason": "completed"}

    def _handle_sig(signum, _frame):
        stop_flag["requested"] = True
        stop_flag["reason"] = f"signal_{signum}"
        print(f"\n[SIGNAL {signum}] Graceful checkpoint save & exit requested...", flush=True)

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)

    t_start = time.perf_counter()
    t_last_save = t_start
    ema_loss: Optional[float] = None
    bad_streak = 0
    step = start_step

    try:
        stop_step_limit = min(total_steps, args.stop_at_step) if args.stop_at_step > 0 else total_steps
        while step < stop_step_limit:
            if stop_flag["requested"]:
                break
            if args.max_hours > 0 and (time.perf_counter() - t_start) / 3600.0 >= args.max_hours:
                stop_flag["reason"] = "max_hours_budget_reached"
                print(f"[BUDGET GUARD] Reached --max-hours={args.max_hours}; stopping cleanly.", flush=True)
                break

            next_step = step + 1
            lr_s = cosine_lr_scale(next_step, min(args.warmup_steps, max(1, total_steps // 10)), total_steps) * lr_backoff
            opt.set_lr_scale(lr_s)

            # Live OOM backoff loop preserving exact global batch tokens!
            step_t0 = time.perf_counter()
            while True:
                try:
                    model.train()
                    opt.zero_grad()
                    loss_ce_acc = 0.0
                    wr_acc = 0.0
                    saved_cursor_for_retry = train_stream.cursor
                    for _ in range(grad_accum):
                        xb, yb = train_stream.next_batch(micro_batch, args.seq_len, device)
                        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                            lg, aux = model(xb, return_aux=True)
                            ce = F.cross_entropy(lg.view(-1, cfg.vocab_size), yb.view(-1))
                            loss = ce
                            if cfg.arch == "cytocortex":
                                loss = loss + args.sp_weight * model.sparsity_loss() + args.cal_weight * aux["cal_loss"]
                                if cfg.metabolic_mode == "shunt_compact":
                                    loss = loss + args.atp_weight * model.metabolic_atp_loss()
                            loss_scaled = loss / grad_accum
                        if scaler.is_enabled():
                            scaler.scale(loss_scaled).backward()
                        else:
                            loss_scaled.backward()
                        loss_ce_acc += float(ce.detach().item()) / grad_accum
                        if cfg.arch == "cytocortex":
                            wr_acc += float(model.sparsity_loss().detach().item()) / grad_accum
                    break
                except torch.cuda.OutOfMemoryError:
                    if micro_batch <= 1:
                        raise
                    train_stream.cursor = saved_cursor_for_retry
                    micro_batch //= 2
                    grad_accum *= 2
                    opt.zero_grad()
                    torch.cuda.empty_cache()
                    print(
                        f"[OOM BACKOFF] Halved micro_batch -> {micro_batch}, grad_accum -> {grad_accum} "
                        f"(exact global batch {actual_global_tokens:,} tok preserved!)",
                        flush=True,
                    )

            # --- Watchdog: NaN / Inf / Loss Spike Guard ---
            is_bad = (not math.isfinite(loss_ce_acc)) or (
                ema_loss is not None and next_step > max(20, args.warmup_steps) and loss_ce_acc > 2.5 * ema_loss
            )
            if is_bad:
                bad_streak += 1
                lr_backoff *= 0.5
                print(
                    f"[WATCHDOG step {next_step}] Anomaly loss={loss_ce_acc} (ema={ema_loss}) | "
                    f"bad_streak={bad_streak}/{args.max_bad_steps} | lr_backoff -> {lr_backoff:.4f}",
                    flush=True,
                )
                if ckpt_latest.exists():
                    st = load_stateless_checkpoint(ckpt_latest, model, opt, device)
                    step = st["step"]
                    tokens_seen = st["tokens_seen"]
                    train_stream.cursor = st["data_cursor"]
                if bad_streak >= args.max_bad_steps:
                    stop_flag["reason"] = "watchdog_max_bad_steps"
                    print("[WATCHDOG HALT] Max consecutive anomalies reached -> saving logs and stopping pod.", flush=True)
                    break
                continue

            if scaler.is_enabled():
                scaler.unscale_(opt.adam)
                gnorm = opt.step()
                scaler.update()
            else:
                gnorm = opt.step()
            if cfg.arch == "cytocortex" and cfg.metabolic_mode == "shunt_compact":
                model.update_metabolic_thresholds(step_size=0.03)

            bad_streak = 0
            ema_loss = loss_ce_acc if ema_loss is None else (0.95 * ema_loss + 0.05 * loss_ce_acc)
            step = next_step
            tokens_seen += actual_global_tokens
            step_dt = time.perf_counter() - step_t0
            tok_s = actual_global_tokens / max(1e-6, step_dt)

            ffn_act = model.metabolic_active_rate() if cfg.arch == "cytocortex" else 1.0
            rec = {
                "step": step,
                "tokens_seen": tokens_seen,
                "train_ce": round(loss_ce_acc, 5),
                "grad_norm": round(gnorm, 4),
                "lr": round(args.lr * lr_s, 7),
                "tok_per_sec": round(tok_s, 1),
                "write_rate": round(wr_acc, 4),
                "ffn_active_rate": round(ffn_act, 4),
                "elapsed_sec": round(time.perf_counter() - t_start, 2),
            }

            if step == 1 or step % max(1, min(20, args.eval_every)) == 0 or step == total_steps:
                print(
                    f"  step {step:5d}/{total_steps} | tok={tokens_seen/1e6:7.2f}M | ce={loss_ce_acc:.4f} | "
                    f"gn={gnorm:.2f} | wr={wr_acc:.3f} | ffn_act={ffn_act:.3f} | {tok_s:8.1f} tok/s | lr={args.lr*lr_s:.2e}",
                    flush=True,
                )

            # Periodic Validation
            if step % args.eval_every == 0 or step == total_steps:
                vloss = evaluate_val_loss(model, val_stream, args.seq_len, micro_batch, args.val_batches, device, amp_dtype)
                rec["val_ce"] = round(vloss, 5)
                print(f"  >>> [VAL step {step}] val_ce={vloss:.4f} | best={min(best_val, vloss):.4f}", flush=True)
                if vloss < best_val:
                    best_val = vloss
                    save_stateless_checkpoint(ckpt_best, model, opt, step, tokens_seen, train_stream.cursor, best_val, lr_backoff)

            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")

            # Time-based (every 20 min) or step-based stateless checkpoint + background HF sync
            now = time.perf_counter()
            if (now - t_last_save) >= args.save_every_min * 60.0 or (step % args.save_every_steps == 0):
                save_stateless_checkpoint(ckpt_latest, model, opt, step, tokens_seen, train_stream.cursor, best_val, lr_backoff)
                hf_sync.push_async([ckpt_latest, ckpt_best, metrics_path])
                t_last_save = now
    finally:
        # Guaranteed final checkpoint flush + HF sync wait + RunPod auto-stop!
        save_stateless_checkpoint(ckpt_latest, model, opt, step, tokens_seen, train_stream.cursor, best_val, lr_backoff)
        summary = {
            "run_name": run_name,
            "arch": cfg.arch,
            "preset": cfg.preset,
            "params": model.param_count(),
            "kv_bytes_per_token": model.kv_cache_bytes_per_token(),
            "gpu": gpu_name,
            "vram_gb": round(vram_gb, 2),
            "micro_batch": micro_batch,
            "grad_accum": grad_accum,
            "global_batch_tokens": actual_global_tokens,
            "final_step": step,
            "tokens_seen": tokens_seen,
            "best_val_ce": None if math.isinf(best_val) else round(best_val, 5),
            "stop_reason": stop_flag["reason"],
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
        }
        summary_path = out_dir / "run_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        hf_sync.push_async([ckpt_latest, ckpt_best, metrics_path, summary_path])
        hf_sync.wait()
        stop_info = trigger_runpod_autostop(args.auto_stop, args.auto_stop_dry_run, stop_flag["reason"])
        summary["auto_stop"] = stop_info
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"=== FINISHED [{run_name}] | step={step} | tokens={tokens_seen:,} | reason={stop_flag['reason']} ===", flush=True)


if __name__ == "__main__":
    main()
