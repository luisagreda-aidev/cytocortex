"""
EXP-P1 (Cell 2 — Surprise-Shunting Interneuron):
Associative Multi-Key Recall Through Extreme OOD Dense Filler Pollution.

Trained strictly on short filler L_train in [8, 32] (T <= 48).
Tested OOD at L_test in [32 (ID), 128 (4x), 512 (16x), 1024 (32x OOD)].
Compares parameter-matched:
  1. Dendron + Shunt-Gate Interneuron (O(1) state, event-triggered m_t freeze)
  2. Unshunted Gated DeltaNet / DendronM2 (O(1) state, no interneuron veto)
  3. Window Transformer (W=64, fixed KV budget)
  4. Full Softmax Transformer (unbounded O(T^2) KV cache)
"""
import json
import math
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
from cytocortex.cells import DendronShuntMemory, RMSNorm, SparsemaxPointerAttn
from cytocortex.baselines import SwiGLUFFN
from cytocortex.stats import count_params, paired_bootstrap_ci, mean_std

# Vocabulary layout (strictly disjoint token IDs):
#   0..15  : Keys (16)
#   16..31 : Values (16)
#   32..63 : Dense unrelated filler tokens (32)
#   64     : QUERY separator token
N_KEYS = 16
N_VALS = 16
N_FILL = 32
QUERY_TOK = 64
VOCAB_SIZE = 65


def make_batch(rng: np.random.Generator, batch_size: int, n_pairs: int, filler_len: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sequence: [k_1, v_1, ..., k_K, v_K, f_1, ..., f_L, QUERY, k_q] -> predict v_q in [0..15].
    Also returns binary mask `is_filler` (B, T) strictly for post-hoc telemetry (NEVER passed to model!).
    """
    T = 2 * n_pairs + filler_len + 2
    x = np.empty((batch_size, T), dtype=np.int64)
    y = np.empty((batch_size,), dtype=np.int64)
    is_filler = np.zeros((batch_size, T), dtype=np.bool_)
    for b in range(batch_size):
        ks = rng.choice(N_KEYS, size=n_pairs, replace=False)
        vs = rng.integers(0, N_VALS, size=n_pairs)
        pos = 0
        for i in range(n_pairs):
            x[b, pos] = ks[i]
            x[b, pos + 1] = N_KEYS + vs[i]
            pos += 2
        if filler_len > 0:
            x[b, pos : pos + filler_len] = (N_KEYS + N_VALS) + rng.integers(0, N_FILL, size=filler_len)
            is_filler[b, pos : pos + filler_len] = True
            pos += filler_len
        q_idx = rng.integers(0, n_pairs)
        x[b, pos] = QUERY_TOK
        x[b, pos + 1] = ks[q_idx]
        y[b] = vs[q_idx]
    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(is_filler)


class ShuntRecallModel(nn.Module):
    """Single-layer Dendron + Shunt-Gate (or Unshunted DeltaNet when use_shunt=False) with small head_dim=12."""

    def __init__(self, d_model: int = 48, n_heads: int = 4, use_shunt: bool = True):
        super().__init__()
        self.embed = nn.Embedding(VOCAB_SIZE, d_model)
        # 2-tap local conv binds adjacent (key, val) pairs into one token representation cleanly
        self.pair_conv = nn.Conv1d(d_model, d_model, kernel_size=2, padding=0, groups=d_model)
        self.mem = DendronShuntMemory(d_model, n_heads=n_heads, use_shunt=use_shunt, use_dcaap=True, shunt_temp=0.45)
        self.ffn = SwiGLUFFN(d_model, mult=2.0)
        self.norm_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, N_VALS)

    def forward(self, tok: torch.Tensor):
        h = self.embed(tok)
        # Strictly causal 2-tap depthwise conv (left pad by 1)
        hc = self.pair_conv(F.pad(h.transpose(1, 2), (1, 0))).transpose(1, 2)
        h = h + 0.5 * hc
        h = self.mem(h)
        h = self.ffn(h)
        return self.head(self.norm_f(h[:, -1]))


class WindowTransformerRecall(nn.Module):
    def __init__(self, d_model: int = 48, n_heads: int = 4, window: int = 64):
        super().__init__()
        self.window = window
        self.embed = nn.Embedding(VOCAB_SIZE, d_model)
        self.pair_conv = nn.Conv1d(d_model, d_model, kernel_size=2, padding=0, groups=d_model)
        self.norm1 = RMSNorm(d_model)
        self.w_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.ffn = SwiGLUFFN(d_model, mult=2.5)
        self.norm_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, N_VALS)
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

    def forward(self, tok: torch.Tensor):
        B, T = tok.shape
        h = self.embed(tok)
        h = h + 0.5 * self.pair_conv(F.pad(h.transpose(1, 2), (1, 0))).transpose(1, 2)
        xn = self.norm1(h)
        qkv = self.w_qkv(xn).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        if self.window >= T:
            ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            idx = torch.arange(T, device=tok.device)
            diff = idx.unsqueeze(1) - idx.unsqueeze(0)
            mask = (diff >= 0) & (diff < self.window)
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        h = h + self.w_o(ctx.transpose(1, 2).contiguous().view(B, T, -1))
        h = self.ffn(h)
        return self.head(self.norm_f(h[:, -1]))


def train_and_eval_arm(arm: str, seed: int, steps: int = 700) -> Dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed * 1009 + 7)
    if arm == "dendron_shunt":
        model = ShuntRecallModel(d_model=48, n_heads=4, use_shunt=True)
    elif arm == "deltanet_unshunted":
        model = ShuntRecallModel(d_model=48, n_heads=4, use_shunt=False)
    elif arm == "window_transformer":
        model = WindowTransformerRecall(d_model=48, n_heads=4, window=64)
    elif arm == "full_transformer":
        model = WindowTransformerRecall(d_model=48, n_heads=4, window=4096)
    else:
        raise ValueError(arm)

    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)

    for st in range(1, steps + 1):
        model.train()
        fl = int(rng.integers(8, 33))
        xb, yb, _ = make_batch(rng, batch_size=64, n_pairs=4, filler_len=fl)
        opt.zero_grad()
        logits = model(xb)
        loss = F.cross_entropy(logits, yb)
        if arm == "dendron_shunt" and model.mem.last_write_rate is not None:
            # Mild energy/ATP write budget pressure encouraging the interneuron to silence predictable filler
            loss = loss + 0.04 * model.mem.last_write_rate
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    eval_rng = np.random.default_rng(900_000 + seed * 17)
    accs = {}
    filler_veto_512 = 0.0
    with torch.no_grad():
        for fl in (32, 128, 512, 1024):
            n_eval = 256 if fl <= 512 else 128
            correct = 0
            tot = 0
            for _ in range(0, n_eval, 32):
                bs = min(32, n_eval - tot)
                xb, yb, _ = make_batch(eval_rng, batch_size=bs, n_pairs=4, filler_len=fl)
                preds = model(xb).argmax(dim=-1)
                correct += int((preds == yb).sum().item())
                tot += bs
                if fl == 512 and arm == "dendron_shunt":
                    filler_veto_512 = model.mem.last_exact_zero_frac
            accs[f"L{fl}"] = round(correct / tot, 4)

    return {
        "arm": arm,
        "seed": seed,
        "params": count_params(model),
        "accs": accs,
        "exact_zero_veto_frac_L512": round(filler_veto_512, 4),
    }


def main():
    t0 = time.perf_counter()
    seeds = [101, 202, 303, 404, 505]
    arms = ["dendron_shunt", "deltanet_unshunted", "window_transformer", "full_transformer"]
    runs: Dict[str, List[Dict]] = {a: [] for a in arms}
    for a in arms:
        for s in seeds:
            r = train_and_eval_arm(a, s)
            runs[a].append(r)
            print(f"[EXP-P1] {a:20s} s={s} params={r['params']:6d} | L32={r['accs']['L32']*100:5.1f}% L128={r['accs']['L128']*100:5.1f}% L512={r['accs']['L512']*100:5.1f}% L1024={r['accs']['L1024']*100:5.1f}% | zero_veto={r['exact_zero_veto_frac_L512']*100:4.1f}%", flush=True)

    summary = {}
    for a in arms:
        summary[a] = {
            "params": runs[a][0]["params"],
            "L32_mean_std": [round(x, 4) for x in mean_std([r["accs"]["L32"] for r in runs[a]])],
            "L128_mean_std": [round(x, 4) for x in mean_std([r["accs"]["L128"] for r in runs[a]])],
            "L512_mean_std": [round(x, 4) for x in mean_std([r["accs"]["L512"] for r in runs[a]])],
            "L1024_mean_std": [round(x, 4) for x in mean_std([r["accs"]["L1024"] for r in runs[a]])],
            "exact_zero_veto_L512": round(float(np.mean([r["exact_zero_veto_frac_L512"] for r in runs[a]])), 4),
        }

    stats_l512 = paired_bootstrap_ci(
        [r["accs"]["L512"] for r in runs["dendron_shunt"]],
        [r["accs"]["L512"] for r in runs["deltanet_unshunted"]],
    )
    stats_l1024 = paired_bootstrap_ci(
        [r["accs"]["L1024"] for r in runs["dendron_shunt"]],
        [r["accs"]["L1024"] for r in runs["deltanet_unshunted"]],
    )
    out = {
        "experiment": "EXP-P1: Surprise-Shunting Interneuron vs OOD Dense Filler Pollution (5 seeds)",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "summary": summary,
        "paired_shunt_vs_unshunted_L512": stats_l512,
        "paired_shunt_vs_unshunted_L1024": stats_l1024,
        "runs": runs,
    }
    res_path = ROOT / "results" / "exp_p1_shunt_filler.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[EXP-P1 DONE in {out['elapsed_sec']}s] Shunt vs Unshunted L512 delta={stats_l512['delta']*100:+.2f}pp (LCB95={stats_l512['lcb95']*100:+.2f}pp) | L1024 delta={stats_l1024['delta']*100:+.2f}pp")


if __name__ == "__main__":
    main()
