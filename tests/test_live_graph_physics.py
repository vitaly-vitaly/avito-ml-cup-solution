"""Unit tests for LIVE-GRAPH 36 and SLATE-HIST-SIM 28 OpenMP C++ physics engines."""
from __future__ import annotations

import numpy as np

from tools.build_live_graph_cpu import LG36_NAMES, load_live_graph_lib, run_live_graph_36
from tools.build_slate_hist_sim_cpu import SH28_NAMES, load_slate_hist_lib, run_slate_hist_sim_28


def _unit_vec(seed: int, dim: int = 128) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def test_live_graph_strict_loo_and_time_bounds():
    lib = load_live_graph_lib()
    # 4 feeds:
    # f0: user=10, ts=100000, cand=[100]
    # f1: user=10 (SAME user!), ts=102000, cand=[100], hist=[100, 999] -> MUST BE EXCLUDED (LOO)!
    # f2: user=20, ts=100600 (dt=+600s <= 960s floor!), cand=[100], hist=[100] -> imp counts, fut history must NOT count!
    # f3: user=30, ts=102000 (dt=+2000s > 960s!), cand=[200], hist=[100] (rec=0, et=1, es=1) -> fut history MUST count!
    # f4: user=40, ts=400000 (dt=+300000s > 72h!), cand=[100], hist=[100] -> MUST BE EXCLUDED (>72h)!
    m = np.array([1, 1, 1, 1, 1], dtype=np.int32)
    h = np.array([1, 2, 1, 1, 1], dtype=np.int32)
    fu = np.array([10, 10, 20, 30, 40], dtype=np.int32)
    ts = np.array([100000, 102000, 100600, 102000, 400000], dtype=np.int64)
    u0 = _unit_vec(1)
    uu = np.stack([u0, u0, u0, u0, u0], axis=0)
    hu = np.stack([u0, u0, u0, u0, u0], axis=0)
    ci = np.array([100, 100, 100, 200, 100], dtype=np.int32)
    cs = np.array([0.5, 0.8, -0.2, 0.1, 0.9], dtype=np.float32)
    # f0 hist=[100] (ONLY cand_item itself -> covis MUST stay 0.0!)
    hi = np.array([100, 100, 999, 100, 100, 100], dtype=np.int32)
    he = np.array([1, 1, 1, 1, 1, 1], dtype=np.int8)
    hs = np.array([1, 1, 1, 1, 1, 1], dtype=np.int8)

    out1 = run_live_graph_36(lib, m, h, fu, ts, uu, hu, ci, cs, hi, he, hs, n_threads=1)
    out4 = run_live_graph_36(lib, m, h, fu, ts, uu, hu, ci, cs, hi, he, hs, n_threads=4)
    assert out1.shape == (5, 36)
    assert np.isfinite(out1).all()
    np.testing.assert_allclose(out1, out4, atol=1e-6)

    # Row 0 (f0, cand=100):
    # - Group A imp: ONLY f2 (user=20) counts (f1 same user, f4 >72h, f3 diff item)! So other_s1_m == -0.2!
    assert abs(out1[0, LG36_NAMES.index("lg_imp_s1_m")] - (-0.2)) < 1e-5
    assert abs(out1[0, LG36_NAMES.index("lg_imp_s1_diff")] - (0.5 - (-0.2))) < 1e-5
    # - Group B fut history: ONLY f3 (dt=+2000s, rec=0, et=1, es=1) counts! (f1 same user, f2 dt=600<=960, f4 >72h!)
    assert out1[0, LG36_NAMES.index("lg_h_fut_rate")] > 0.0
    assert out1[0, LG36_NAMES.index("lg_h_fut_k04_rate")] > 0.0
    assert out1[0, LG36_NAMES.index("lg_h_fut_es1_rate")] > 0.0
    assert out1[0, LG36_NAMES.index("lg_h_past_rate")] == 0.0
    # - Group C covis: f0 and f3 ONLY share item 100 (cand_item itself!), so covis MUST be 0.0!
    assert out1[0, LG36_NAMES.index("lg_cov_cnt_rate")] == 0.0

    # Row 4 (f4, ts=400000 >72h from all others): MUST be strictly all zeros!
    assert np.all(out1[4] == 0.0)


def test_live_graph_covis_fires_on_other_shared_item():
    lib = load_live_graph_lib()
    m = np.array([1, 1], dtype=np.int32)
    h = np.array([1, 2], dtype=np.int32)
    fu = np.array([10, 20], dtype=np.int32)
    ts = np.array([10000, 12000], dtype=np.int64)
    u0 = _unit_vec(7)
    uu = np.stack([u0, u0], axis=0)
    hu = np.stack([u0, u0], axis=0)
    ci = np.array([100, 200], dtype=np.int32)
    cs = np.array([0.0, 0.0], dtype=np.float32)
    # f0 hist=[555], f1 hist=[100, 555] -> share item 555 != cand_item(100), and f1 interacted with 100 at dt=+2000!
    hi = np.array([555, 100, 555], dtype=np.int32)
    he = np.array([1, 2, 1], dtype=np.int8)
    hs = np.array([1, 0, 1], dtype=np.int8)
    out = run_live_graph_36(lib, m, h, fu, ts, uu, hu, ci, cs, hi, he, hs, n_threads=2)
    assert out[0, LG36_NAMES.index("lg_cov_cnt_rate")] > 0.0
    assert out[0, LG36_NAMES.index("lg_cov_fut_rate")] > 0.0
    assert out[0, LG36_NAMES.index("lg_cov_tx_rate")] > 0.0
    assert abs(out[0, LG36_NAMES.index("lg_cov_min_d_inv")] - 0.5) < 1e-5  # |pos(555)=1 - pos(100)=0| = 1 -> 1/(1+1)=0.5


def test_slate_hist_sim_excludes_in_hist_and_detects_cluster_leader():
    lib = load_slate_hist_lib()
    # Build 3 item embeddings: e0 and e1 are near-identical (cos ~ 1.0), e2 is orthogonal
    e0 = np.zeros(128, dtype=np.int8)
    e0[0] = 100
    e1 = np.zeros(128, dtype=np.int8)
    e1[0] = 99
    e1[1] = 10
    e2 = np.zeros(128, dtype=np.int8)
    e2[2] = 100
    emb_table = np.stack([e0, e1, e2], axis=0)

    # Single feed with 3 candidates:
    # r0: item=10 (e0), s1=+1.0 (CLUSTER LEADER!)
    # r1: item=11 (e1), s1=+0.2 (CANNIBALIZED TWIN of r0!)
    # r2: item=12 (e2), s1=+0.5 (orthogonal item)
    # History: [item=10 (e0, exact match to r0 -> MUST be skipped for r0, matches r1!), item=99 (e2, matches r2!)]
    m = np.array([3], dtype=np.int32)
    h = np.array([2], dtype=np.int32)
    ci = np.array([10, 11, 12], dtype=np.int32)
    cc = np.array([5, 5, 6], dtype=np.int8)
    ce = np.array([0, 1, 2], dtype=np.int32)
    cs = np.array([1.0, 0.2, 0.5], dtype=np.float32)
    hi = np.array([10, 99], dtype=np.int32)
    hc = np.array([5, 6], dtype=np.int8)
    he = np.array([0, 2], dtype=np.int32)
    het = np.array([1, 2], dtype=np.int8)
    hes = np.array([1, 0], dtype=np.int8)

    out1 = run_slate_hist_sim_28(lib, m, h, ci, cc, ce, cs, hi, hc, he, het, hes, emb_table, n_threads=1)
    out4 = run_slate_hist_sim_28(lib, m, h, ci, cc, ce, cs, hi, hc, he, het, hes, emb_table, n_threads=4)
    assert out1.shape == (3, 28)
    assert np.isfinite(out1).all()
    np.testing.assert_allclose(out1, out4, atol=1e-6)

    # r0 (item=10): history item 10 MUST be excluded (in_hist!), leaving only item 99 (e2, cos=0.0)!
    assert abs(out1[0, SH28_NAMES.index("sh_h64_max_cos")]) < 1e-5
    # r1 (item=11): history item 10 != 11 -> matches e0 with cos > 0.99!
    assert out1[1, SH28_NAMES.index("sh_h64_max_cos")] > 0.99
    # r2 (item=12): history item 99 != 12 (same cat 6, tx et=2) -> matches e2 with cos = 1.0!
    assert abs(out1[2, SH28_NAMES.index("sh_h64_samecat_max")] - 1.0) < 1e-5
    assert abs(out1[2, SH28_NAMES.index("sh_h64_tx_max")] - 1.0) < 1e-5

    # Cluster leadership: r0 is highest s1 in feed so sl_max_cos_hi == 0.0 -> sl_leader_gap > 0.99!
    assert out1[0, SH28_NAMES.index("sl_leader_gap")] > 0.99
    # r1 is cannibalized by r0 (higher s1, cos > 0.99) -> sl_leader_gap == 0.0!
    assert abs(out1[1, SH28_NAMES.index("sl_leader_gap")]) < 1e-5
    assert out1[1, SH28_NAMES.index("sl_s1_minus_tw_max")] < -0.7
