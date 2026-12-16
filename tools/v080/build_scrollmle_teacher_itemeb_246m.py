#!/usr/bin/env python3
"""v080 GEN-12 BREAKTHROUGH FEATURE PACK:
246.7M-Row Exact Position-Debiased Neural-Residual ItemEB (`train -> val` & `train -> test`, ZERO LEAK!)

Computes on ALL 3,151,208 train feeds (246,745,836 rows) in low-RAM streaming chunks:
  p_t = K_f * softmax_f(gen12_clean_super_teacher_t + 0.85 * beta_mle[pos_t])
where `gen12_clean_super_teacher` is our 100% Pure Scroll-MLE v2 3-model ensemble (MT24 + JAX-SF-v6 FULL + POP).
Subtracts BOTH display position bias AND full neural slate competition + user match, isolating pure
unobserved intrinsic item quality (photo, deal, seller trust, description) per `item_id`!

Produces 8 clean causal features for `val` and `test`:
  0: eb_all_logratio_p1   = log((sum_y + 1.0) / (sum_p + 1.0))
  1: eb_all_logratio_p3   = log((sum_y + 3.0) / (sum_p + 3.0))
  2: eb_rec3d_logratio_p1 = log((sum_wy3 + 1.0) / (sum_wp3 + 1.0))   (exp(-age/3d))
  3: eb_rec1d_logratio_p1 = log((sum_wy1 + 0.5) / (sum_wp1 + 0.5))   (exp(-age/1d))
  4: eb_z_all             = (sum_y - sum_p) / sqrt(sum_p + 2.0)
  5: eb_z_rec3d           = (sum_wy3 - sum_wp3) / sqrt(sum_wp3 + 1.5)
  6: eb_trend_rec_vs_all  = eb_rec3d_logratio_p1 - eb_all_logratio_p3 (momentum!)
  7: log1p_sum_p_all      = log1p(sum_p)  (expected clicks confidence)
AND immediately audits BOTH direct additive gain AND residual t-stat against `v080_gen12_r1_purescroll` (0.40825 VAL)!
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "8")

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
OUT80 = ROOT / "scratch/v080"
FRESH = OUT80 / "freshpack"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc


def main():
    t0 = time.time()
    # Collect unique target item_ids across val & test (~2.1M items!) so we ONLY aggregate needed items -> tiny RAM!
    val_iid = np.load(NN / "val/item_id.npy").astype(np.int32)
    test_iid = np.load(NN / "test/item_id.npy").astype(np.int32)
    uniq_iids = np.unique(np.concatenate([val_iid, test_iid]))
    n_u = len(uniq_iids)
    print(f"[ItemEB-246M] Target unique val+test items: {n_u:,} ({time.time()-t0:.1f}s)", flush=True)

    # Accumulators for target items only (~50 MB total!)
    sum_y = np.zeros(n_u, dtype=np.float64)
    sum_p = np.zeros(n_u, dtype=np.float64)
    sum_wy3 = np.zeros(n_u, dtype=np.float64)
    sum_wp3 = np.zeros(n_u, dtype=np.float64)
    sum_wy1 = np.zeros(n_u, dtype=np.float64)
    sum_wp1 = np.zeros(n_u, dtype=np.float64)
    cnt_imp = np.zeros(n_u, dtype=np.int32)

    m_tr = np.load(NN / "train/m.npy").astype(np.int32)
    ts_tr = np.load(NN / "train/timestamp.npy").astype(np.int64)
    ts_max = int(ts_tr.max())
    co_tr = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]

    iid_mm = np.load(NN / "train/item_id.npy", mmap_mode="r")
    y_mm = np.load(NN / "train/target.npy", mmap_mode="r")
    pos_mm = np.load(NN / "train/pos.npy", mmap_mode="r")
    tc_mm = np.load(OUT80 / "gen12_clean_super_teacher_fp16.npy", mmap_mode="r")
    beta_mle = np.asarray(np.load(OUT80 / "exact_scroll_mle_v2.npz")["beta_mle"], dtype=np.float64)
    max_pos = len(beta_mle) - 1

    chunk_f = 100000
    n_hits_tot = 0
    for f0 in range(0, len(m_tr), chunk_f):
        f1 = min(len(m_tr), f0 + chunk_f)
        r0, r1 = int(co_tr[f0]), int(co_tr[f1])
        mc = m_tr[f0:f1]
        st = np.r_[0, np.cumsum(mc, dtype=np.int64)][:-1]

        ii = np.asarray(iid_mm[r0:r1], dtype=np.int32)
        # Fast binary search against sorted uniq_iids!
        idx = np.searchsorted(uniq_iids, ii)
        hit = (idx < n_u)
        hit[hit] = (uniq_iids[idx[hit]] == ii[hit])
        if not hit.any():
            continue
        n_hits_tot += int(hit.sum())

        yc = np.asarray(y_mm[r0:r1], dtype=np.float64)
        pc = np.clip(np.asarray(pos_mm[r0:r1], dtype=np.int32), 0, max_pos)
        sc = np.asarray(tc_mm[r0:r1], dtype=np.float64) + 0.85 * beta_mle[pc]
        mx = np.repeat(np.maximum.reduceat(sc, st), mc)
        ex = np.exp(np.clip(sc - mx, -50.0, 0.0))
        sm = np.repeat(np.add.reduceat(ex, st), mc)
        K = np.repeat(np.add.reduceat(yc, st), mc)
        prob = np.clip(K * (ex / np.maximum(sm, 1e-12)), 0.0, 0.999)

        age_d = np.maximum(0.0, (ts_max - ts_tr[f0:f1]).astype(np.float64) / 86400.0)
        w3 = np.repeat(np.exp(-age_d / 3.0), mc)
        w1 = np.repeat(np.exp(-age_d / 1.0), mc)

        hi = idx[hit]
        yh = yc[hit]
        ph = prob[hit]
        np.add.at(sum_y, hi, yh)
        np.add.at(sum_p, hi, ph)
        np.add.at(sum_wy3, hi, yh * w3[hit])
        np.add.at(sum_wp3, hi, ph * w3[hit])
        np.add.at(sum_wy1, hi, yh * w1[hit])
        np.add.at(sum_wp1, hi, ph * w1[hit])
        np.add.at(cnt_imp, hi, 1)

        if f0 % 600000 == 0 or f1 == len(m_tr):
            print(f"  [chunk {f1:7,}/{len(m_tr):,}] matched_rows={n_hits_tot:,} ({time.time()-t0:.1f}s)", flush=True)

    # Build 8 clean item-level features
    f_tab = np.zeros((n_u, 8), dtype=np.float32)
    seen = cnt_imp > 0
    f_tab[seen, 0] = np.log((sum_y[seen] + 1.0) / (sum_p[seen] + 1.0))
    f_tab[seen, 1] = np.log((sum_y[seen] + 3.0) / (sum_p[seen] + 3.0))
    f_tab[seen, 2] = np.log((sum_wy3[seen] + 1.0) / (sum_wp3[seen] + 1.0))
    f_tab[seen, 3] = np.log((sum_wy1[seen] + 0.5) / (sum_wp1[seen] + 0.5))
    f_tab[seen, 4] = (sum_y[seen] - sum_p[seen]) / np.sqrt(sum_p[seen] + 2.0)
    f_tab[seen, 5] = (sum_wy3[seen] - sum_wp3[seen]) / np.sqrt(sum_wp3[seen] + 1.5)
    f_tab[seen, 6] = f_tab[seen, 2] - f_tab[seen, 1]
    f_tab[seen, 7] = np.log1p(sum_p[seen])

    val_idx = np.searchsorted(uniq_iids, val_iid)
    test_idx = np.searchsorted(uniq_iids, test_iid)
    fv = f_tab[val_idx]
    ft = f_tab[test_idx]
    np.save(FRESH / "val_scrollmle_itemeb8.npy", fv)
    np.save(FRESH / "test_scrollmle_itemeb8.npy", ft)
    print(f"[SAVED] val_scrollmle_itemeb8.npy {fv.shape} (cov={100*(cnt_imp[val_idx]>0).mean():.1f}%) | "
          f"test_scrollmle_itemeb8.npy {ft.shape} (cov={100*(cnt_imp[test_idx]>0).mean():.1f}%) in {time.time()-t0:.1f}s!", flush=True)

    # Immediate ZERO-LEAK audit against v080_gen12_r1_purescroll (0.40825 VAL, Q=3.67513!)
    y_v = np.load(NN / "val/target.npy").astype(np.float64)
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    _, _, late_v = val_splits(str(NN))
    sc = fc(np.load(OUT80 / "val_v080_gen12_r1_purescroll.npy").astype(np.float64), m_v)
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    st_v = co_v[:-1]
    Kv = np.add.reduceat(y_v, st_v)
    mx = np.repeat(np.maximum.reduceat(sc, st_v), m_v)
    ex = np.exp(np.clip(sc - mx, -50.0, 0.0))
    pv = ex / np.repeat(np.add.reduceat(ex, st_v), m_v)
    res = (y_v / np.repeat(np.maximum(Kv, 1.0), m_v)) - pv

    q0 = float(qsm_loss_np(sc, y_v, m_v, m_v > 0))
    ql0 = float(qsm_loss_np(sc, y_v, m_v, late_v))
    nd0 = ndcg_by_group(y_v, sc, m_v, (None,))["ndcg"]
    names = ["eb_all_p1", "eb_all_p3", "eb_rec3d_p1", "eb_rec1d_p1", "eb_z_all", "eb_z_rec3d", "eb_trend", "log1p_sump"]
    print(f"\n=== AUDIT vs v080_gen12_r1_purescroll (ALL={nd0.mean():.5f} LA={nd0[late_v].mean():.5f} Q={q0:.5f} Ql={ql0:.5f}) ===", flush=True)
    for j, nm in enumerate(names):
        col = fv[:, j].astype(np.float64)
        v = fc(col, m_v)
        g = np.add.reduceat(res * v, st_v)
        t_s = g.mean() / (g.std() / np.sqrt(len(g)) + 1e-12)
        best_dq, best_w, best_nd, best_la, best_dql = 0.0, 0.0, 0.0, 0.0, 0.0
        for w in (0.05, 0.10, 0.15, 0.25, 0.40, 0.60):
            s_c = fc(sc + w * col, m_v)
            dq = float(qsm_loss_np(s_c, y_v, m_v, m_v > 0)) - q0
            if dq < best_dq:
                best_dq = dq; best_w = w
                best_dql = float(qsm_loss_np(s_c, y_v, m_v, late_v)) - ql0
                ndc = ndcg_by_group(y_v, s_c, m_v, (None,))["ndcg"]
                best_nd = float(ndc.mean() - nd0.mean())
                best_la = float(ndc[late_v].mean() - nd0[late_v].mean())
        print(f"  [{j}] {nm:14s} | t_res={t_s:+6.2f}sigma | best_w={best_w:.2f} -> dQ={best_dq:+.5f} dQl={best_dql:+.5f} dALL={best_nd:+.5f} dLA={best_la:+.5f}", flush=True)


if __name__ == "__main__":
    main()
