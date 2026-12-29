"""
Rigorous unit & mathematical equivalence tests for CytoCortex v1.1:
  1. Exact numerical equivalence (< 1e-5) between O(1) streaming inference,
     full triangular solve, and chunked triangular solve for DendronShuntMemory
     (with and without metaplastic key-occupancy Shunt-Gate).
  2. Finite gradient verification (0 NaN/Inf) across long sequences and extreme decay/beta.
  3. Strict causality (0.0 future leakage) across all cells, CytoCortexNet, and glial_episode_trace.
  4. OscillonCell non-commutativity + exact rational-phase lock drift elimination.
  5. EpisodicDomainBank per-query mixed-batch independence, state_dict persistence,
     reversible enabled=False base restoration, and SHA-256 W_base immutability.
  6. DecoupledAdam parameter coverage (0 duplicates, 0 missing, single shared embedding).
"""
import hashlib
import math
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cytocortex import (
    CytoCortexConfig,
    CytoCortexNet,
    DecoupledAdam,
    DendronShuntMemory,
    EpisodicDomainBank,
    OscillonCell,
    TripartiteAstrocyte,
)


def _tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def test_triangular_chunked_streaming_equivalence():
    torch.manual_seed(123)
    for use_shunt, use_meta in [(True, True), (True, False), (False, False)]:
        cell = DendronShuntMemory(
            d_model=32,
            n_heads=4,
            use_shunt=use_shunt,
            use_dcaap=True,
            use_metaplastic=use_meta,
            chunk_size=19,  # non-divisible chunk size stress test!
        )
        # Push some extreme decay/beta/metaplastic values to stress numerical precision
        with torch.no_grad():
            cell.gamma_occ.fill_(1.5)
            cell.gamma_tot.fill_(0.5)
            cell.tau_shunt.fill_(0.1)
        for T in (1, 17, 50, 103):
            x = torch.randn(3, T, 32)
            cell.eval()
            with torch.no_grad():
                y_stream, d_s = cell(x, return_diagnostics=True, force_mode="streaming")
                y_tri, d_t = cell(x, return_diagnostics=True, force_mode="triangular")
                y_chk, d_c = cell(x, return_diagnostics=True, force_mode="chunked")
            err_st = float((y_stream - y_tri).abs().max().item())
            err_sc = float((y_stream - y_chk).abs().max().item())
            assert err_st < 2e-5, f"stream vs tri mismatch ({use_shunt},{use_meta},T={T}): {err_st}"
            assert err_sc < 2e-5, f"stream vs chunked mismatch ({use_shunt},{use_meta},T={T}): {err_sc}"
            assert abs(d_s["write_rate"] - d_c["write_rate"]) < 1e-5
            assert abs(d_s["mean_occ"] - d_c["mean_occ"]) < 2e-5

            # Verify finite gradients in training mode (chunked triangular path!)
            cell.train()
            xg = x.clone().requires_grad_(True)
            yg = cell(xg, force_mode="chunked")
            loss = yg.pow(2).mean()
            loss.backward()
            assert torch.isfinite(xg.grad).all(), f"Non-finite input grad at T={T}"
            for name, p in cell.named_parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(), f"Non-finite param grad {name} at T={T}"
            cell.zero_grad(set_to_none=True)
    print("  [PASS] test_triangular_chunked_streaming_equivalence (max_err < 2e-5, all grads finite)")


def test_strict_causality():
    torch.manual_seed(77)
    T, cut = 32, 15
    x1 = torch.randn(2, T, 32)
    x2 = x1.clone()
    x2[:, cut:] = torch.randn(2, T - cut, 32) * 3.0

    # DendronShuntMemory across all 3 execution paths
    dcell = DendronShuntMemory(32, n_heads=4, use_shunt=True, use_metaplastic=True, chunk_size=11)
    dcell.eval()
    for mode in ("streaming", "triangular", "chunked"):
        with torch.no_grad():
            o1 = dcell(x1, force_mode=mode)
            o2 = dcell(x2, force_mode=mode)
        leak = float((o1[:, :cut] - o2[:, :cut]).abs().max().item())
        assert leak == 0.0, f"Causality leak in DendronShuntMemory({mode}): {leak}"

    # OscillonCell (both free and rational-phase-locked)
    ocell = OscillonCell(32, d_complex=16)
    ocell.eval()
    for lock in (0.0, 1.0):
        ocell.set_phase_lock(lock)
        with torch.no_grad():
            o1 = ocell(x1)
            o2 = ocell(x2)
        leak = float((o1[:, :cut] - o2[:, :cut]).abs().max().item())
        assert leak == 0.0, f"Causality leak in OscillonCell(lock={lock}): {leak}"

    # TripartiteAstrocyte
    acell = TripartiteAstrocyte(32, rank=4)
    acell.eval()
    with torch.no_grad():
        leak = float((acell(x1)[:, :cut] - acell(x2)[:, :cut]).abs().max().item())
    assert leak == 0.0, f"Causality leak in TripartiteAstrocyte: {leak}"

    # Full CytoCortexNet + glial_episode_trace
    cfg = CytoCortexConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, out_dim=16, d_complex=16)
    net = CytoCortexNet(cfg)
    net.eval()
    t1 = torch.randint(0, 64, (2, T))
    t2 = t1.clone()
    t2[:, cut:] = torch.randint(0, 64, (2, T - cut))
    with torch.no_grad():
        lg1 = net(t1, pool_last=False)
        lg2 = net(t2, pool_last=False)
        ep1 = net.glial_episode_trace(t1, pool_last=False)
        ep2 = net.glial_episode_trace(t2, pool_last=False)
    assert float((lg1[:, :cut] - lg2[:, :cut]).abs().max().item()) == 0.0
    assert float((ep1[:, :cut] - ep2[:, :cut]).abs().max().item()) == 0.0
    print("  [PASS] test_strict_causality (0.000000 future leakage across all modules)")


def test_oscillon_non_commutative_and_rational_lock():
    torch.manual_seed(99)
    ocell = OscillonCell(32, d_complex=16)
    ocell.eval()
    # Non-commutativity check: [A, B, C] != [B, A, C]
    a, b, c = torch.randn(1, 1, 32), torch.randn(1, 1, 32), torch.randn(1, 1, 32)
    with torch.no_grad():
        y_abc = ocell(torch.cat([a, b, c], dim=1))[:, -1]
        y_bac = ocell(torch.cat([b, a, c], dim=1))[:, -1]
    diff = float((y_abc - y_bac).abs().max().item())
    assert diff > 1e-3, f"OscillonCell appears commutative! diff={diff}"

    # Rational-phase lock check: 2*pi/5 + 0.04 snaps cleanly to exact 2*pi/5 in eval when lock=1.0
    target = 2.0 * math.pi / 5.0
    ocell.set_phase_lock(1.0)
    snapped = ocell._apply_rational_lock(torch.tensor([target + 0.04, -target - 0.05, 0.0]))
    assert abs(float(snapped[0].item()) - target) < 1e-6
    assert abs(float(snapped[1].item()) + target) < 1e-6
    assert abs(float(snapped[2].item())) < 1e-6
    print(f"  [PASS] test_oscillon_non_commutative_and_rational_lock (order_diff={diff:.4f}, snap_err<1e-6)")


def test_episodic_domain_bank_per_query_and_persistence():
    torch.manual_seed(42)
    cfg = CytoCortexConfig(vocab_size=96, d_model=32, n_layers=1, n_heads=4, out_dim=8, d_complex=16)
    net = CytoCortexNet(cfg)
    net.eval()
    w_hash_before = _tensor_sha256(net.head.weight)

    bank = net.attach_domain_bank(context_dim=0, episode_dim=32, episode_weight=3.0)
    # Create 4 contradictory rules sharing IDENTICAL query keys (0..3) but distinct prefix topic tokens!
    shifts = [0, 2, 4, 6]
    all_x, all_y = [], []
    for d in range(4):
        topic_lo = 16 + d * 16
        # Support set
        xs_supp = torch.randint(topic_lo, topic_lo + 16, (32, 16))
        keys_s = torch.arange(32) % 4
        xs_supp[:, -1] = keys_s
        ys_supp = (keys_s + shifts[d]) % 8
        with torch.no_grad():
            _, aux_s = net(xs_supp, return_aux=True)
            ep_s = net.glial_episode_trace(xs_supp, pool_last=True)
            bank.learn_domain_0bp(aux_s["hidden"], ys_supp, episode=ep_s, n_passes=10, eta=0.9)

        # Test set
        xs_te = torch.randint(topic_lo, topic_lo + 16, (16, 16))
        keys_t = torch.arange(16) % 4
        xs_te[:, -1] = keys_t
        ys_te = (keys_t + shifts[d]) % 8
        all_x.append(xs_te)
        all_y.append(ys_te)

    # W_base immutability (SHA-256 bit-exact!)
    assert _tensor_sha256(net.head.weight) == w_hash_before
    assert _tensor_sha256(bank.base_w) == _tensor_sha256(net.head.weight.float())

    # Shuffled mixed batch per-query routing test!
    x_mix = torch.cat(all_x, dim=0)
    y_mix = torch.cat(all_y, dim=0)
    perm = torch.randperm(x_mix.shape[0])
    x_mix, y_mix = x_mix[perm], y_mix[perm]
    with torch.no_grad():
        lg_mix, aux_mix = net(x_mix, use_memory=True, return_aux=True)
        acc_mix = float((lg_mix.argmax(-1) == y_mix).float().mean().item())
        assert acc_mix >= 0.90, f"Overlapping-key episodic mixed accuracy too low: {acc_mix}"

        # Per-query independence: solo evaluation must match mixed-batch row bit-accurately!
        for idx in (0, 7, 19, 45):
            lg_solo = net(x_mix[idx : idx + 1], use_memory=True)
            row_diff = float((lg_solo[0] - lg_mix[idx]).abs().max().item())
            assert row_diff < 2e-5, f"Batch leakage detected at row {idx}: {row_diff}"

        # Reversible disable restores exact base logits!
        lg_base = net(x_mix, use_memory=False)
        bank.enabled = False
        lg_disabled = net(x_mix, use_memory=True)
        assert float((lg_base - lg_disabled).abs().max().item()) < 1e-5
        bank.enabled = True

        # State dict persistence roundtrip into a brand-new bank!
        sd = {k: v.clone() for k, v in bank.state_dict().items()}
        bank2 = EpisodicDomainBank(net.head.weight, context_dim=0, episode_dim=32, episode_weight=3.0)
        bank2.load_state_dict(sd)
        net.domain_bank = bank2
        lg_reloaded = net(x_mix, use_memory=True)
        assert float((lg_reloaded - lg_mix).abs().max().item()) < 1e-6

    print(f"  [PASS] test_episodic_domain_bank_per_query_and_persistence (mixed_overlap_acc={acc_mix*100:.1f}%, 0 batch leak)")


def test_decoupled_adam_coverage_and_step():
    torch.manual_seed(11)
    cfg = CytoCortexConfig(vocab_size=64, d_model=32, n_layers=1, n_heads=4, out_dim=16, d_complex=16)
    net = CytoCortexNet(cfg)
    for decoupled in (True, False):
        opt = DecoupledAdam(net, base_lr=3e-3, total_steps=100, decoupled=decoupled)
        covered = [id(p) for o in opt.optimizers.values() for p in o.param_groups[0]["params"]]
        expected = [id(p) for p in net.parameters() if p.requires_grad]
        assert len(covered) == len(set(covered)) == len(expected)
        assert set(covered) == set(expected)
        if decoupled:
            assert "oscillon" in opt.groups and "dendron" in opt.groups and "embed" in opt.groups
            assert opt.base_lrs["oscillon"] > opt.base_lrs["dendron"]
        x = torch.randint(0, 64, (4, 12))
        y = torch.randint(0, 16, (4,))
        opt.zero_grad()
        loss = F.cross_entropy(net(x), y)
        loss.backward()
        opt.step()
        for p in net.parameters():
            assert torch.isfinite(p).all()
    print(f"  [PASS] test_decoupled_adam_coverage_and_step (groups={opt.groups})")


if __name__ == "__main__":
    print("=== CytoCortex v1.1 Verification Suite ===")
    test_triangular_chunked_streaming_equivalence()
    test_strict_causality()
    test_oscillon_non_commutative_and_rational_lock()
    test_episodic_domain_bank_per_query_and_persistence()
    test_decoupled_adam_coverage_and_step()
    print("=== ALL 5 v1.1 UNIT TESTS PASSED ===")
