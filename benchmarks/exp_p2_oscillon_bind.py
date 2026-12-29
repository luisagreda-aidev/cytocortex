"""
EXP-P2 (Cell 3 — Complex Phasor Oscillon in C^d):
OOD Length-Extrapolating Modular State Tracking (Parity Z_2 & Mod-5 Z_5)
and Multi-Hop pi-Negation / Role-Swap Chains (1..4 hops train -> 8..32 hops OOD).

Compares parameter-matched (5 seeds):
  1. Oscillon (Complex Phasor C^d, exact |e^{i*omega}| = 1)
  2. Standard Transformer (RoPE + Softmax + SwiGLU)
  3. Real Gated DeltaNet / DendronM2
  4. Real GRU
"""
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cytocortex.cells import OscillonCell, RMSNorm
from cytocortex.baselines import StandardTransformer, HomogeneousDeltaNet, SwiGLUFFN
from cytocortex.stats import count_params, paired_bootstrap_ci, mean_std


def make_mod_batch(rng: np.random.Generator, batch_size: int, seq_len: int, mod: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Tokens in {0 (noop), 1 (+1 mod m), 2 (+2 mod m), 3 (filler noop)}. Predict cumulative sum mod `mod`."""
    toks = rng.integers(0, 4, size=(batch_size, seq_len), dtype=np.int64)
    vals = np.where(toks == 1, 1, np.where(toks == 2, 2, 0))
    targets = vals.sum(axis=1) % mod
    return torch.from_numpy(toks), torch.from_numpy(targets.astype(np.int64))


def make_negswap_batch(rng: np.random.Generator, batch_size: int, n_ops: int, filler_per_op: int = 3) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Role-Swap & pi-Negation chain:
      Token 0..3 = initial owner ID (4 classes);
      Token 4    = NEGATE/SWAP owner with partner (0<->1, 2<->3);
      Token 5    = KEEP (identity);
      Token 6..11 = distractor filler.
    """
    T = 1 + n_ops * (1 + filler_per_op)
    x = np.empty((batch_size, T), dtype=np.int64)
    y = np.empty((batch_size,), dtype=np.int64)
    for b in range(batch_size):
        owner = int(rng.integers(0, 4))
        x[b, 0] = owner
        pos = 1
        swaps = 0
        for _ in range(n_ops):
            op = int(rng.choice([4, 5]))
            x[b, pos] = op
            if op == 4:
                swaps += 1
            pos += 1
            if filler_per_op > 0:
                x[b, pos : pos + filler_per_op] = rng.integers(6, 12, size=filler_per_op)
                pos += filler_per_op
        y[b] = (owner ^ 1) if (swaps % 2 == 1) else owner
    return torch.from_numpy(x), torch.from_numpy(y)


class OscillonSeqModel(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 48, out_dim: int = 5):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.osc1 = OscillonCell(d_model, d_complex=d_model // 2, pure_unitary_init=True)
        self.osc2 = OscillonCell(d_model, d_complex=d_model // 2, pure_unitary_init=True)
        self.ffn = SwiGLUFFN(d_model, mult=2.0)
        self.norm_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, out_dim)

    def forward(self, tok: torch.Tensor):
        h = self.embed(tok)
        h = self.osc1(h)
        h = self.osc2(h)
        h = self.ffn(h)
        return self.head(self.norm_f(h[:, -1]))


class GRUSeqModel(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 48, out_dim: int = 5):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.gru = nn.GRU(d_model, d_model, num_layers=2, batch_first=True)
        self.norm_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, out_dim)

    def forward(self, tok: torch.Tensor):
        h, _ = self.gru(self.embed(tok))
        return self.head(self.norm_f(h[:, -1]))


def build_arm(arm: str, vocab_size: int, out_dim: int) -> nn.Module:
    if arm == "oscillon":
        return OscillonSeqModel(vocab_size, d_model=48, out_dim=out_dim)
    if arm == "transformer":
        return StandardTransformer(vocab_size, d_model=48, n_layers=2, n_heads=4, out_dim=out_dim, causal=True, max_seq_len=1024)
    if arm == "deltanet":
        return HomogeneousDeltaNet(vocab_size, d_model=48, n_layers=2, n_heads=4, out_dim=out_dim)
    if arm == "gru":
        return GRUSeqModel(vocab_size, d_model=48, out_dim=out_dim)
    raise ValueError(arm)


def run_mod5_task(arm: str, seed: int, steps: int = 850) -> Dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed * 733 + 11)
    model = build_arm(arm, vocab_size=4, out_dim=5)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    for _ in range(steps):
        model.train()
        L = int(rng.integers(4, 33))
        xb, yb = make_mod_batch(rng, batch_size=64, seq_len=L, mod=5)
        opt.zero_grad()
        loss = F.cross_entropy(model(xb), yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    erng = np.random.default_rng(777_000 + seed * 31)
    accs = {}
    with torch.no_grad():
        for L in (24, 64, 128, 256, 512):
            xb, yb = make_mod_batch(erng, batch_size=256, seq_len=L, mod=5)
            accs[f"T{L}"] = round(float((model(xb).argmax(-1) == yb).float().mean().item()), 4)
    return {"arm": arm, "seed": seed, "params": count_params(model), "accs": accs}


def run_negswap_task(arm: str, seed: int, steps: int = 850) -> Dict:
    torch.manual_seed(seed + 5000)
    rng = np.random.default_rng(seed * 911 + 29)
    model = build_arm(arm, vocab_size=12, out_dim=4)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    for _ in range(steps):
        model.train()
        hops = int(rng.integers(1, 7))  # Train strictly on 1..6 swaps (T <= 25)
        xb, yb = make_negswap_batch(rng, batch_size=64, n_ops=hops, filler_per_op=3)
        opt.zero_grad()
        loss = F.cross_entropy(model(xb), yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    erng = np.random.default_rng(888_000 + seed * 41)
    accs = {}
    with torch.no_grad():
        for hops in (4, 16, 32, 64):
            xb, yb = make_negswap_batch(erng, batch_size=256, n_ops=hops, filler_per_op=3)
            accs[f"H{hops}"] = round(float((model(xb).argmax(-1) == yb).float().mean().item()), 4)
    return {"arm": arm, "seed": seed, "params": count_params(model), "accs": accs}


def _p2_worker(job):
    kind, arm, seed = job
    torch.set_num_threads(1)
    if kind == "mod5":
        return ("mod5", run_mod5_task(arm, seed))
    return ("negswap", run_negswap_task(arm, seed))


def main():
    from concurrent.futures import ProcessPoolExecutor, as_completed
    t0 = time.perf_counter()
    seeds = [101, 202, 303, 404, 505]
    arms = ["oscillon", "transformer", "deltanet", "gru"]
    mod_runs: Dict[str, List[Dict]] = {a: [] for a in arms}
    neg_runs: Dict[str, List[Dict]] = {a: [] for a in arms}

    cache_path = ROOT / "results" / "exp_p2_cache.jsonl"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    done_keys = set()
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            kind, r = rec["kind"], rec["result"]
            k = (kind, r["arm"], r["seed"])
            if k not in done_keys:
                done_keys.add(k)
                (mod_runs if kind == "mod5" else neg_runs)[r["arm"]].append(r)

    all_jobs = [("mod5", a, s) for a in arms for s in seeds] + [("negswap", a, s) for a in arms for s in seeds]
    todo = [j for j in all_jobs if j not in done_keys]
    if done_keys:
        print(f"[EXP-P2 RESUME] Loaded {len(done_keys)} cached runs; {len(todo)} remaining.", flush=True)

    if todo:
        with ProcessPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_p2_worker, j) for j in todo]
            for f in as_completed(futs):
                kind, r = f.result()
                a, s = r["arm"], r["seed"]
                with cache_path.open("a", encoding="utf-8") as cf:
                    cf.write(json.dumps({"kind": kind, "result": r}) + "\n")
                if kind == "mod5":
                    mod_runs[a].append(r)
                    print(f"[EXP-P2a Mod5]    {a:12s} s={s} p={r['params']:6d} | T24={r['accs']['T24']*100:5.1f}% T64={r['accs']['T64']*100:5.1f}% T128={r['accs']['T128']*100:5.1f}% T256={r['accs']['T256']*100:5.1f}% T512={r['accs']['T512']*100:5.1f}%", flush=True)
                else:
                    neg_runs[a].append(r)
                    print(f"[EXP-P2b NegSwap] {a:12s} s={s} p={r['params']:6d} | H4={r['accs']['H4']*100:5.1f}% H16={r['accs']['H16']*100:5.1f}% H32={r['accs']['H32']*100:5.1f}% H64={r['accs']['H64']*100:5.1f}%", flush=True)

    # Sort deterministically by seed before paired bootstrap!
    for a in arms:
        mod_runs[a].sort(key=lambda d: d["seed"])
        neg_runs[a].sort(key=lambda d: d["seed"])

    mod_sum = {
        a: {
            "params": mod_runs[a][0]["params"],
            **{k: [round(x, 4) for x in mean_std([r["accs"][k] for r in mod_runs[a]])] for k in ("T24", "T64", "T128", "T256", "T512")},
        }
        for a in arms
    }
    neg_sum = {
        a: {
            "params": neg_runs[a][0]["params"],
            **{k: [round(x, 4) for x in mean_std([r["accs"][k] for r in neg_runs[a]])] for k in ("H4", "H16", "H32", "H64")},
        }
        for a in arms
    }
    boot_mod_t256 = paired_bootstrap_ci([r["accs"]["T256"] for r in mod_runs["oscillon"]], [r["accs"]["T256"] for r in mod_runs["transformer"]])
    boot_mod_t512 = paired_bootstrap_ci([r["accs"]["T512"] for r in mod_runs["oscillon"]], [r["accs"]["T512"] for r in mod_runs["transformer"]])
    boot_neg_h64 = paired_bootstrap_ci([r["accs"]["H64"] for r in neg_runs["oscillon"]], [r["accs"]["H64"] for r in neg_runs["transformer"]])

    out = {
        "experiment": "EXP-P2: Complex Phasor Oscillon (C^d) OOD Length Mod-5 & Multi-Hop pi-Negation (5 seeds)",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "mod5_summary": mod_sum,
        "negswap_summary": neg_sum,
        "paired_oscillon_vs_trf_mod5_T256": boot_mod_t256,
        "paired_oscillon_vs_trf_mod5_T512": boot_mod_t512,
        "paired_oscillon_vs_trf_negswap_H64": boot_neg_h64,
        "mod5_runs": mod_runs,
        "negswap_runs": neg_runs,
    }
    res_path = ROOT / "results" / "exp_p2_oscillon_bind.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[EXP-P2 DONE in {out['elapsed_sec']}s] Mod5 T512 vs Trf delta={boot_mod_t512['delta']*100:+.2f}pp | NegSwap H64 vs Trf delta={boot_neg_h64['delta']*100:+.2f}pp")


if __name__ == "__main__":
    main()
