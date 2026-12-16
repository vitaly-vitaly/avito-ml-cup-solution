"""Unit tests verifying EVERY mathematical & physics guarantee of Counter-Physics v11 & F5TrajTransformerV11."""

import numpy as np
import torch

from tools.train_counter_v11_cavity_gpu import (
    N_V11,
    N_V11_PAST,
    assign_outage_clean_windows,
    load_v11_lib,
    run_cpp_v11,
)
from tools.train_f5_traj_v11_cavity_gpu import (
    F5TrajTransformerV11,
    load_traj_v11_lib,
    run_extract_v11,
)


def _dummy_phi_knots() -> np.ndarray:
    return np.linspace(-1.0, 2.0, 63, dtype=np.float32)


def test_v11_exact_row_id_self_exclusion_under_bp():
    """Verify q_prob != o_prob NEVER causes self to leak into k_comp (fixes v9/v10 BP bug!)."""
    lib = load_v11_lib()
    knots = _dummy_phi_knots()
    # Two observations of same item: t=0 (query row rid=10) and t=3600 (future jump rid=20)
    win = np.array([0, 0], dtype=np.int64)
    item = np.array([42, 42], dtype=np.int64)
    ts = np.array([100000, 103600], dtype=np.int64)
    f5 = np.array([1.0 / 62.0, 4.0 / 62.0], dtype=np.float32)
    rid = np.array([10, 20], dtype=np.int64)

    q_prob = np.array([0.05, 0.05], dtype=np.float32)
    # Deliberately set o_prob[0] = 0.99 (huge Pass-2 posterior!) — self MUST be excluded by rid=10!
    o_prob_a = np.array([0.05, 0.05], dtype=np.float32)
    o_prob_b = np.array([0.99, 0.05], dtype=np.float32)

    out_a = run_cpp_v11(lib, win, item, ts, f5, q_prob, rid, win, item, ts, f5, o_prob_a, rid, knots, threads=1)
    out_b = run_cpp_v11(lib, win, item, ts, f5, q_prob, rid, win, item, ts, f5, o_prob_b, rid, knots, threads=1)
    assert out_a.shape == (2, N_V11)
    # Query row 0 MUST be bit-for-bit identical regardless of its OWN o_prob!
    np.testing.assert_allclose(np.nan_to_num(out_a[0]), np.nan_to_num(out_b[0]), atol=0.0, rtol=0.0)
    # fpos_kcomp (col 38) MUST be 0.0 (no other competing feed!)
    assert out_b[0, 38] == 0.0


def test_v11_hard_16min_floor_and_slow_decay_excess():
    """Verify hard 16-minute (960s) latency floor AND positive ev_excess_pos_attr on slow-decay warm items."""
    lib = load_v11_lib()
    knots = _dummy_phi_knots()
    # Warm item: t=0 (f5=0.5), t=900s (15m, unchanged), t=3600s (60m, tiny decay -0.005 so step_excess > 0!)
    win = np.array([0, 0, 0], dtype=np.int64)
    item = np.array([7, 7, 7], dtype=np.int64)
    ts = np.array([100000, 100900, 103600], dtype=np.int64)
    f5 = np.array([0.50, 0.50, 0.495], dtype=np.float32)
    prob = np.array([0.04, 0.04, 0.04], dtype=np.float32)
    rid = np.array([1, 2, 3], dtype=np.int64)

    out = run_cpp_v11(lib, win, item, ts, f5, prob, rid, win, item, ts, f5, prob, rid, knots, threads=1)
    # First obs at 15m (900s <= 960s): kern_first_obs_F (col 25) MUST be exactly 0.0!
    assert out[0, 25] == 0.0
    # kern_last_same_F (col 26) at 15m MUST also be 0.0!
    assert out[0, 26] == 0.0
    # At 60m, step_v = -0.005 < 0 (slow decay), step_phi = -0.015, eff_rate*dt_h = 0.096*0.75 = +0.072 -> step_excess > 0!
    # ev_excess_pos_attr (col 34) MUST be strictly > 0 even though step_v < 0!
    assert out[0, 34] > 0.0


def test_v11_past_only_vs_strict_future_separation():
    """Verify changing past observations NEVER affects strictly-future cols (8..71) on ~has_fut rows."""
    lib = load_v11_lib()
    knots = _dummy_phi_knots()
    # Query at t=200000 with NO future obs; compare 0 past obs vs 2 past obs!
    q_w = np.array([0], dtype=np.int64)
    q_i = np.array([99], dtype=np.int64)
    q_t = np.array([200000], dtype=np.int64)
    q_f = np.array([0.30], dtype=np.float32)
    q_p = np.array([0.05], dtype=np.float32)
    q_r = np.array([100], dtype=np.int64)

    out_0 = run_cpp_v11(lib, q_w, q_i, q_t, q_f, q_p, q_r, q_w, q_i, q_t, q_f, q_p, q_r, knots, threads=1)

    o_w = np.array([0, 0, 0], dtype=np.int64)
    o_i = np.array([99, 99, 99], dtype=np.int64)
    o_t = np.array([190000, 195000, 200000], dtype=np.int64)
    o_f = np.array([0.40, 0.35, 0.30], dtype=np.float32)
    o_p = np.array([0.05, 0.05, 0.05], dtype=np.float32)
    o_r = np.array([-1, -2, 100], dtype=np.int64)
    out_p = run_cpp_v11(lib, q_w, q_i, q_t, q_f, q_p, q_r, o_w, o_i, o_t, o_f, o_p, o_r, knots, threads=1)

    assert out_p[0, 7] == 2.0  # n_obs_past_v11 == 2 (val->test bridge works!)
    # Strictly future columns (N_V11_PAST..71) MUST be identical between 0-past and 2-past on ~has_fut!
    np.testing.assert_allclose(np.nan_to_num(out_0[0, N_V11_PAST:]), np.nan_to_num(out_p[0, N_V11_PAST:]), atol=0.0, rtol=0.0)


def test_fj11_extractor_and_masked_bigru_zero_leak():
    """Verify traj v11 excludes self, fixes past dphi_step, AND F5TrajTransformerV11 has ZERO future leak when dropped!"""
    lib = load_traj_v11_lib()
    knots = _dummy_phi_knots()
    win = np.array([0, 0, 0, 0], dtype=np.int64)
    item = np.array([5, 5, 5, 5], dtype=np.int64)
    ts = np.array([100000, 101000, 105000, 109000], dtype=np.int64)
    f5 = np.array([0.20, 0.30, 0.35, 0.55], dtype=np.float32)
    prob = np.array([0.02, 0.03, 0.04, 0.05], dtype=np.float32)
    rid = np.array([1, 2, 3, 4], dtype=np.int64)
    # Query is index 2 (t=105000, rid=3): 2 past obs (idx 0, 1) and 1 future obs (idx 3)
    seq, slen = run_extract_v11(lib, np.array([2], np.int64), win, item, ts, f5, rid, win, item, ts, f5, prob, rid, knots, 32, 1)
    assert slen[0] == 3  # self (rid=3) excluded!
    # Token 1 (past obs at idx 1, f5=0.30) MUST have dphi_step = phi(0.30) - phi(0.20) > 0, NOT phi(0.30) - phi(0.35) < 0!
    assert seq[0, 1, 4] > 0.0
    assert seq[0, 1, 3] < 0.0

    # Masked BiGRU zero-leak test: perturb future token (token 2) arbitrarily and assert drop_future_mask=True output is IDENTICAL!
    torch.manual_seed(0)
    mdl = F5TrajTransformerV11(n_ctx=12, d=32, heads=4, layers=2, dropout=0.0).eval()
    seq_t1 = torch.from_numpy(seq.copy())
    seq_t2 = torch.from_numpy(seq.copy())
    seq_t2[0, 2, 3:] = 9.99  # massive perturbation to future token!
    slen_t = torch.from_numpy(slen)
    ctx_t = torch.randn(1, 12)
    cat_t = torch.tensor([3], dtype=torch.long)
    dm = torch.tensor([True], dtype=torch.bool)
    with torch.no_grad():
        y1 = mdl(seq_t1, slen_t, ctx_t, cat_t, drop_future_mask=dm)
        y2 = mdl(seq_t2, slen_t, ctx_t, cat_t, drop_future_mask=dm)
    assert torch.allclose(y1, y2, atol=1e-6), f"Future token leaked into drop_future output: {y1} vs {y2}"


def test_outage_clean_windows():
    MOSCOW = 10800
    ts = np.array([20702 * 86400 - MOSCOW + 100, 20710 * 86400 - MOSCOW + 100, 20711 * 86400 - MOSCOW + 100, 20713 * 86400 - MOSCOW + 100], dtype=np.int64)
    w, _ = assign_outage_clean_windows(ts)
    assert list(w) == [0, 2, -1, 3]
