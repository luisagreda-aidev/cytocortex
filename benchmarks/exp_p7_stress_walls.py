"""
EXP-P7 (CytoCortex v1.1 — Breaking the Two Genuine Stress Walls, 5 Seeds):

Directly attacks the two genuine architectural failure modes uncovered by adversarial stress testing:

  PART A — Wall 1: Same-Vocabulary OOD Distractor Recall (L=240 & L=512, 11.6x training length!)
    Format: [BOS, K1, V1, K2, V2, SEP, d_1, ..., d_L, QUERY, K_q] -> V_q
    CRITICAL: ALL distractors d_1..d_L are drawn from the EXACT SAME key+value vocabulary (0..31)
    as the opening premise (including repeated copies of K1/K2 followed by adversarial random values!).
    A static token-ID veto ("ignore ID 38..63") is mathematically impossible!
    Compares 4 parameter-matched architectures (trained ONLY on L in [24..44]):
      1. cyto_metaplastic_v11 : Metaplastic O(1) Key-Occupancy K_occ + Causal Fast EMA Surprise Shunt-Gate
      2. static_shunt_v10     : Static token-ID Shunt-Gate (no K_occ, no causal EMA -> ablates v1.1 gain!)
      3. unshunted_deltanet   : Standard Gated DeltaNet (use_shunt=False)
      4. transformer_w32      : Standard Transformer (W=32 bounded window)

  PART B — Wall 2: Overlapping-Key Contradictory Continual Domains (4 domains sharing IDENTICAL keys K0..K3!)
    Evaluated in shuffled mixed per-query batches with ZERO task IDs:
      1. episodic_bank_v11    : Persistent per-query EpisodicDomainBank using causal glial episode trace
      2. key_only_bank        : Key-only DomainBank (no episode trace -> collapses near ~25%!)
      3. backprop_finetune    : Sequential SGD fine-tuning (catastrophic forgetting!)
      4. no_context_sanity    : Impossible zero-context negative control (identical keys AND identical
                                filler across all 4 contradictory domains -> MUST sit at ~25% Bayes ceiling!)
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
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
from cytocortex.cells import DendronShuntMemory, RMSNorm, dendron_dcaap
from cytocortex.memory import EpisodicDomainBank
from cytocortex.baselines import StandardTransformer
from cytocortex.stats import count_params, paired_bootstrap_ci, mean_std


# Vocabulary (64 tokens):
#   0..15  : Values V0..V15 (ALSO used inside same-vocab distractors!)
#   16..31 : Keys   K0..K15 (ALSO used inside same-vocab distractors!)
#   32     : BOS
#   33     : SEP (syntactic premise boundary)
#   34     : QUERY
#   38..63 : Domain topic tokens used ONLY in Part B episodic domain evaluation
TOK_BOS = 32
TOK_SEP = 33
TOK_QUERY = 34


def make_same_vocab_batch(rng: np.random.Generator, batch_size: int, distractor_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    [BOS, K1, V1, K2, V2, SEP, d_1..d_L (ALL drawn from SAME vocab 0..31!), QUERY, K_q] -> V_q.
    Moreover, injects at least 2 explicit adversarial repeats of K1 and K2 with fake values inside
    the distractor stream so any model without metaplastic occupancy or syntactic boundary gating
    gets overwritten!
    """
    T = 6 + distractor_len + 2
    x = np.empty((batch_size, T), dtype=np.int64)
    y = np.empty((batch_size,), dtype=np.int64)
    for b in range(batch_size):
        ks = rng.choice(16, size=2, replace=False)
        vs = rng.choice(16, size=2, replace=False)
        x[b, 0] = TOK_BOS
        x[b, 1], x[b, 2] = 16 + ks[0], vs[0]
        x[b, 3], x[b, 4] = 16 + ks[1], vs[1]
        x[b, 5] = TOK_SEP
        if distractor_len > 0:
            dist = rng.integers(0, 32, size=distractor_len)
            # Adversarial overwrite attempts on the exact stored keys K1 & K2!
            if distractor_len >= 8:
                for k_adv, v_true in ((16 + ks[0], vs[0]), (16 + ks[1], vs[1])):
                    pos = int(rng.integers(0, distractor_len - 1))
                    fake_v = (int(v_true) + int(rng.integers(1, 16))) % 16
                    dist[pos] = k_adv
                    dist[pos + 1] = fake_v
            x[b, 6 : 6 + distractor_len] = dist
        q_idx = int(rng.integers(0, 2))
        x[b, -2] = TOK_QUERY
        x[b, -1] = 16 + ks[q_idx]
        y[b] = vs[q_idx]
    return torch.from_numpy(x), torch.from_numpy(y)


class StaticOnlyShuntWrapper(nn.Module):
    """Ablates v1.1 metaplastic K_occ and causal fast EMA (pure static token-ID salience only!)."""

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        self.cell = DendronShuntMemory(d_model, n_heads=n_heads, use_shunt=True, use_metaplastic=False, chunk_size=64)
        # Force static-only salience by zeroing the c_prev half of w_salience and w_vpred!
        with torch.no_grad():
            self.cell.w_vpred.weight.zero_()
            self.cell.w_vpred.bias.zero_()
            self.cell.w_salience.weight[:, d_model:].zero_()
        self.cell.w_vpred.weight.requires_grad_(False)
        self.cell.w_vpred.bias.requires_grad_(False)
        self.d_model = d_model

    def mask_static_grads_(self):
        if self.cell.w_salience.weight.grad is not None:
            self.cell.w_salience.weight.grad[:, self.d_model:].zero_()
        with torch.no_grad():
            self.cell.w_salience.weight[:, self.d_model:].zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            self.cell.w_salience.weight[:, self.d_model:].zero_()
        return self.cell(x)


class SameVocabModel(nn.Module):
    def __init__(self, arm: str, d_model: int = 64, n_heads: int = 4):
        super().__init__()
        self.arm = arm
        self.d_model = d_model
        self.embed = nn.Embedding(64, d_model)
        # Causal 2-tap depthwise conv applied equally to ALL 4 arms!
        self.pair_conv = nn.Conv1d(d_model, d_model, kernel_size=2, padding=0, groups=d_model)

        if arm == "transformer_w32":
            self.trf = StandardTransformer(vocab_size=64, d_model=d_model, n_layers=2, n_heads=n_heads, out_dim=16, causal=True, max_seq_len=1024)
            for blk in self.trf.blocks:
                blk.attn.window = 32
                blk.attn.qk_norm = True
                with torch.no_grad():
                    blk.attn.temp.fill_(3.0)
                    blk.attn.rope_cos.fill_(1.0)
                    blk.attn.rope_sin.fill_(0.0)
            self.mem = None
            self.norm_f = None
            self.head = None
        else:
            self.trf = None
            if arm == "cyto_metaplastic_v11":
                self.mem = DendronShuntMemory(d_model, n_heads=n_heads, use_shunt=True, use_metaplastic=True, chunk_size=64)
            elif arm == "static_shunt_v10":
                self.mem = StaticOnlyShuntWrapper(d_model, n_heads=n_heads)
            elif arm == "unshunted_deltanet":
                self.mem = DendronShuntMemory(d_model, n_heads=n_heads, use_shunt=False, use_metaplastic=False, chunk_size=64)
            else:
                raise ValueError(arm)
            self.ffn_norm = RMSNorm(d_model)
            self.ffn1 = nn.Linear(d_model, d_model * 2)
            self.ffn2 = nn.Linear(d_model * 2, d_model)
            self.norm_f = RMSNorm(d_model)
            self.head = nn.Linear(d_model, 16)

    def sparsity_loss(self) -> torch.Tensor:
        if self.arm == "cyto_metaplastic_v11":
            return self.mem.last_write_rate
        if self.arm == "static_shunt_v10":
            return self.mem.cell.last_write_rate
        return torch.tensor(0.0)

    def forward_hidden(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.trf is not None:
            h_raw = self.trf.embed(tokens)
            hc = self.pair_conv(F.pad(h_raw.transpose(1, 2), (1, 0))).transpose(1, 2)
            h = h_raw + 0.5 * hc
            for blk in self.trf.blocks:
                h = blk(h)
            h_n = self.trf.norm_f(h[:, -1])
            return self.trf.head(h_n), h_n
        h_raw = self.embed(tokens)
        hc = self.pair_conv(F.pad(h_raw.transpose(1, 2), (1, 0))).transpose(1, 2)
        h = h_raw + 0.5 * hc
        h = self.mem(h)
        h = h + self.ffn2(dendron_dcaap(self.ffn1(self.ffn_norm(h))))
        h_n = self.norm_f(h[:, -1])
        return self.head(h_n), h_n

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.forward_hidden(tokens)[0]


def eval_wall2_overlapping_keys(model: SameVocabModel, seed: int) -> Dict:
    """
    Wall 2: 4 sequential contradictory rules sharing IDENTICAL query keys K0..K3!
    Uses frozen `model` representations (`W_base` 100% immutable!).
    """
    erng = np.random.default_rng(777_000 + seed * 61)
    shifts = [3, 7, 11, 13]
    filler_bands = [(38, 44), (44, 50), (50, 56), (56, 64)]
    model.eval()

    def build_domain_splits(distinct_filler: bool):
        splits = []
        for t in range(4):
            fl, fh = filler_bands[t] if distinct_filler else (38, 64)
            def gen(n: int, fl_=fl, fh_=fh, sh=shifts[t]):
                T = 6 + 12 + 2
                x = np.empty((n, T), dtype=np.int64)
                y = np.empty((n,), dtype=np.int64)
                for b in range(n):
                    ks = erng.choice(np.arange(0, 4), size=2, replace=False)  # IDENTICAL K0..K3 across all 4 domains!
                    vs = erng.choice(16, size=2, replace=False)
                    x[b, 0] = TOK_BOS
                    x[b, 1], x[b, 2] = 16 + ks[0], vs[0]
                    x[b, 3], x[b, 4] = 16 + ks[1], vs[1]
                    x[b, 5] = TOK_SEP
                    x[b, 6 : 6 + 12] = erng.integers(fl_, fh_, size=12)
                    q_idx = int(erng.integers(0, 2))
                    x[b, -2] = TOK_QUERY
                    x[b, -1] = 16 + ks[q_idx]
                    y[b] = (vs[q_idx] + sh) % 16
                return torch.from_numpy(x), torch.from_numpy(y)
            xtr, ytr = gen(48)
            xte, yte = gen(64)
            with torch.no_grad():
                _, htr = model.forward_hidden(xtr)
                _, hte = model.forward_hidden(xte)
                # Purely causal glial episode trace over prefix token embeddings (zero task ID!)
                eptr = model.embed(xtr[:, :-1]).float().mean(dim=1)
                epte = model.embed(xte[:, :-1]).float().mean(dim=1)
                qtr = F.one_hot(xtr[:, -1] - 16, num_classes=16).float()
                qte = F.one_hot(xte[:, -1] - 16, num_classes=16).float()
            splits.append((htr, qtr, eptr, ytr, hte, qte, epte, yte))
        return splits

    w_head = model.head.weight.detach().clone()
    w_hash = hashlib.sha256(w_head.cpu().numpy().tobytes()).hexdigest()

    splits_ctx = build_domain_splits(distinct_filler=True)
    splits_noctx = build_domain_splits(distinct_filler=False)

    def eval_bank(splits, use_episode: bool) -> Dict:
        bank = EpisodicDomainBank(
            w_head,
            context_dim=16,
            episode_dim=model.d_model if use_episode else 0,
            episode_weight=3.5 if use_episode else 0.0,
            context_weight=0.5,
        )
        first_accs = []
        for t, (htr, qtr, eptr, ytr, hte, qte, epte, yte) in enumerate(splits):
            sid = bank.learn_domain_0bp(htr, ytr, context=qtr, episode=(eptr if use_episode else None), n_passes=10, eta=0.85, ridge=0.1)
            with torch.no_grad():
                lg_f, _ = bank(hte, context=qte, episode=(epte if use_episode else None), slot=sid)
                first_accs.append(float((lg_f.argmax(-1) == yte).float().mean().item()))

        H_all = torch.cat([s[4] for s in splits], 0)
        Q_all = torch.cat([s[5] for s in splits], 0)
        E_all = torch.cat([s[6] for s in splits], 0)
        Y_all = torch.cat([s[7] for s in splits], 0)
        dom = torch.cat([torch.full((64,), t, dtype=torch.long) for t in range(4)], 0)
        perm = torch.from_numpy(erng.permutation(len(Y_all)))
        with torch.no_grad():
            lg_m, ch_m = bank(H_all[perm], context=Q_all[perm], episode=(E_all[perm] if use_episode else None))
            inv = torch.argsort(perm)
            preds = lg_m.argmax(-1)[inv]
            chosen = ch_m[inv]
            final_accs = [float((preds[dom == t] == Y_all[dom == t]).float().mean().item()) for t in range(4)]
            route_acc = float((chosen == dom).float().mean().item())
        bwt = float(np.mean([final_accs[t] - first_accs[t] for t in range(3)]))
        return {"acc": round(float(np.mean(final_accs)), 4), "route_acc": round(route_acc, 4), "bwt": round(bwt, 4)}

    ep_res = eval_bank(splits_ctx, use_episode=True)
    key_only_res = eval_bank(splits_ctx, use_episode=False)
    sanity_noctx_res = eval_bank(splits_noctx, use_episode=True)

    # Backprop sequential fine-tuning baseline on splits_ctx
    D_f = model.d_model + 16
    base_pad = torch.zeros(16, D_f)
    base_pad[:, : model.d_model] = w_head
    ft = nn.Linear(D_f, 16, bias=False)
    with torch.no_grad():
        ft.weight.copy_(base_pad)
    opt_ft = torch.optim.SGD(ft.parameters(), lr=0.25, momentum=0.5)
    ft_first = []
    for htr, qtr, _, ytr, hte, qte, _, yte in splits_ctx:
        ftr = torch.cat([htr, qtr], -1)
        fte = torch.cat([hte, qte], -1)
        for _ in range(14):
            opt_ft.zero_grad()
            F.cross_entropy(ft(ftr), ytr).backward()
            opt_ft.step()
        with torch.no_grad():
            ft_first.append(float((ft(fte).argmax(-1) == yte).float().mean().item()))
    with torch.no_grad():
        ft_final = [float((ft(torch.cat([s[4], s[5]], -1)).argmax(-1) == s[7]).float().mean().item()) for s in splits_ctx]
    ft_bwt = float(np.mean([ft_final[t] - ft_first[t] for t in range(3)]))

    immut = (hashlib.sha256(model.head.weight.detach().cpu().numpy().tobytes()).hexdigest() == w_hash)
    return {
        "episodic_bank_v11": ep_res,
        "key_only_bank": key_only_res,
        "backprop_finetune": {"acc": round(float(np.mean(ft_final)), 4), "bwt": round(ft_bwt, 4)},
        "no_context_sanity": sanity_noctx_res,
        "base_immutable": immut,
    }


def run_job(args_tuple):
    arm, seed, steps = args_tuple
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed * 1301 + 29)

    model = SameVocabModel(arm, d_model=64, n_heads=4)
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=4.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-4)

    for step in range(steps):
        model.train()
        opt.zero_grad()
        L = int(rng.integers(24, 45))
        xb, yb = make_same_vocab_batch(rng, batch_size=32, distractor_len=L)
        logits = model(xb)
        loss = F.cross_entropy(logits, yb)
        if arm in ("cyto_metaplastic_v11", "static_shunt_v10"):
            sp_w = 0.0 if step < int(0.25 * steps) else min(0.04, 0.04 * (step - int(0.25 * steps)) / (0.25 * steps))
            if sp_w > 0.0:
                loss = loss + sp_w * model.sparsity_loss()
        loss.backward()
        if arm == "static_shunt_v10":
            model.mem.mask_static_grads_()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    erng = np.random.default_rng(888_000 + seed * 37)
    res = {"arm": arm, "seed": seed, "params": n_params}
    with torch.no_grad():
        for tag, L in (("ID_L32", 32), ("OOD_L240", 240), ("OOD_L512", 512)):
            xb, yb = make_same_vocab_batch(erng, batch_size=160, distractor_len=L)
            lg = model(xb)
            res[f"acc_{tag}"] = round(float((lg.argmax(-1) == yb).float().mean().item()), 4)
            if tag == "OOD_L240":
                if arm == "cyto_metaplastic_v11":
                    res["write_rate_L240"] = round(float(model.mem.last_write_rate.item()), 4)
                    res["zero_frac_L240"] = round(float(model.mem.last_exact_zero_frac), 4)
                    res["mean_occ_L240"] = round(float(model.mem.last_mean_occ), 4)
                elif arm == "static_shunt_v10":
                    res["write_rate_L240"] = round(float(model.mem.cell.last_write_rate.item()), 4)
                    res["zero_frac_L240"] = round(float(model.mem.cell.last_exact_zero_frac), 4)
                    res["mean_occ_L240"] = 0.0
                else:
                    res["write_rate_L240"] = 1.0
                    res["zero_frac_L240"] = 0.0
                    res["mean_occ_L240"] = 0.0

    if arm == "cyto_metaplastic_v11":
        res["wall2"] = eval_wall2_overlapping_keys(model, seed)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--steps", type=int, default=900)
    args = ap.parse_args()

    t0 = time.perf_counter()
    seeds = [101] if args.smoke else [101, 202, 303, 404, 505]
    arms = ["cyto_metaplastic_v11", "static_shunt_v10", "unshunted_deltanet", "transformer_w32"]
    jobs = [(a, s, args.steps) for s in seeds for a in arms]

    runs: Dict[str, List[Dict]] = {a: [] for a in arms}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(run_job, jobs):
            runs[r["arm"]].append(r)
            w2 = ""
            if "wall2" in r:
                w = r["wall2"]
                w2 = (
                    f" || WALL2 EpBank={w['episodic_bank_v11']['acc']*100:5.1f}% "
                    f"(KeyOnly={w['key_only_bank']['acc']*100:4.1f}% BP={w['backprop_finetune']['acc']*100:4.1f}% "
                    f"NoCtxSanity={w['no_context_sanity']['acc']*100:4.1f}%)"
                )
            print(
                f"[EXP-P7] {r['arm']:21s} s={r['seed']} | ID32={r['acc_ID_L32']*100:5.1f}% "
                f"OOD240={r['acc_OOD_L240']*100:5.1f}% OOD512={r['acc_OOD_L512']*100:5.1f}% "
                f"(wr={r['write_rate_L240']:.2f}, z0={r['zero_frac_L240']*100:4.1f}%){w2}",
                flush=True,
            )

    for a in arms:
        runs[a].sort(key=lambda d: d["seed"])

    wall1_summary = {
        a: {
            "params": runs[a][0]["params"],
            "acc_ID_L32": [round(x, 4) for x in mean_std([r["acc_ID_L32"] for r in runs[a]])],
            "acc_OOD_L240": [round(x, 4) for x in mean_std([r["acc_OOD_L240"] for r in runs[a]])],
            "acc_OOD_L512": [round(x, 4) for x in mean_std([r["acc_OOD_L512"] for r in runs[a]])],
            "write_rate_L240": [round(x, 4) for x in mean_std([r["write_rate_L240"] for r in runs[a]])],
            "zero_frac_L240": [round(x, 4) for x in mean_std([r["zero_frac_L240"] for r in runs[a]])],
        }
        for a in arms
    }
    wall1_paired = {
        a: {
            "OOD_L240": paired_bootstrap_ci([r["acc_OOD_L240"] for r in runs["cyto_metaplastic_v11"]], [r["acc_OOD_L240"] for r in runs[a]]),
            "OOD_L512": paired_bootstrap_ci([r["acc_OOD_L512"] for r in runs["cyto_metaplastic_v11"]], [r["acc_OOD_L512"] for r in runs[a]]),
        }
        for a in arms if a != "cyto_metaplastic_v11"
    }

    w2_runs = [r["wall2"] for r in runs["cyto_metaplastic_v11"]]
    wall2_summary = {
        "episodic_bank_v11_acc": [round(x, 4) for x in mean_std([w["episodic_bank_v11"]["acc"] for w in w2_runs])],
        "episodic_bank_v11_route": [round(x, 4) for x in mean_std([w["episodic_bank_v11"]["route_acc"] for w in w2_runs])],
        "episodic_bank_v11_bwt": [round(x, 4) for x in mean_std([w["episodic_bank_v11"]["bwt"] for w in w2_runs])],
        "key_only_bank_acc": [round(x, 4) for x in mean_std([w["key_only_bank"]["acc"] for w in w2_runs])],
        "backprop_finetune_acc": [round(x, 4) for x in mean_std([w["backprop_finetune"]["acc"] for w in w2_runs])],
        "backprop_finetune_bwt": [round(x, 4) for x in mean_std([w["backprop_finetune"]["bwt"] for w in w2_runs])],
        "no_context_sanity_acc": [round(x, 4) for x in mean_std([w["no_context_sanity"]["acc"] for w in w2_runs])],
        "base_immutable_all": all(w["base_immutable"] for w in w2_runs),
    }
    wall2_paired = {
        "vs_key_only": paired_bootstrap_ci([w["episodic_bank_v11"]["acc"] for w in w2_runs], [w["key_only_bank"]["acc"] for w in w2_runs]),
        "vs_backprop": paired_bootstrap_ci([w["episodic_bank_v11"]["acc"] for w in w2_runs], [w["backprop_finetune"]["acc"] for w in w2_runs]),
    }

    out = {
        "experiment": "EXP-P7: CytoCortex v1.1 Adversarial Stress Walls (Wall 1 Same-Vocab Distractors L=240/512 + Wall 2 Overlapping-Key Contradictory Domains)",
        "steps": args.steps,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "wall1_summary": wall1_summary,
        "wall1_paired": wall1_paired,
        "wall2_summary": wall2_summary,
        "wall2_paired": wall2_paired,
        "runs": runs,
    }
    res_path = ROOT / "results" / ("exp_p7_smoke.json" if args.smoke else "exp_p7_stress_walls.json")
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[EXP-P7 DONE in {out['elapsed_sec']}s]")


if __name__ == "__main__":
    main()
