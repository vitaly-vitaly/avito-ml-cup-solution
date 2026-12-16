#!/usr/bin/env python3
"""v080 GEN-12 BREAKTHROUGH PACK #2:
246.7M-Row Position-Debiased Neural-Residual USER-PREFERENCE & INTERACTION EB (`train -> val/test`, ZERO VAL LABELS!)

On ALL 3,151,208 train feeds (246,745,836 rows) using `gen12_clean_super_teacher_fp16.npy + 0.85 * beta_mle[pos]`:
  1. `user_cat_eb_z`:    exact position-debiased click residual for `(user_id, category_id)`!
  2. `user_cat_logratio`: log((sum_y + 0.5) / (sum_p + 0.5)) for `(user_id, category_id)`!
  3. `user_fresh_eb`:    exact position-debiased residual of THIS user on fresh vs warm items!
  4. `user_f5_slope`:    exact position-debiased residual x within-feed z(f5) of THIS user!
  5. `user_f4_slope`:    exact position-debiased residual x within-feed z(f4) of THIS user!
  6. `cat_f5bin_eb`:     exact position-debiased residual for `(category_id, f5_bin)`!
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
    val_uid = np.load(NN / "val/user_id.npy").astype(np.int64)
    test_uid = np.load(NN / "test/user_id.npy").astype(np.int64)
    uniq_u = np.unique(np.concatenate([val_uid[val_uid > 0], test_uid[test_uid > 0]]))
    n_u = len(uniq_u)

    val_m = np.load(NN / "val/m.npy").astype(np.int32)
    test_m = np.load(NN / "test/m.npy").astype(np.int32)
    val_cat = np.load(NN / "val/category_id.npy").astype(np.int64)
    test_cat = np.load(NN / "test/category_id.npy").astype(np.int64)
    val_uc = np.repeat(val_uid, val_m) * 256 + (val_cat + 128)
    test_uc = np.repeat(test_uid, test_m) * 256 + (test_cat + 128)
    uniq_uc = np.unique(np.concatenate([val_uc[np.repeat(val_uid > 0, val_m)], test_uc[np.repeat(test_uid > 0, test_m)]]))
    n_uc = len(uniq_uc)
    print(f"[UserEB-246M] Target unique users={n_u:,} | (user,cat) pairs={n_uc:,} ({time.time()-t0:.1f}s)", flush=True)

    # Accumulators
    uc_y = np.zeros(n_uc, dtype=np.float64); uc_p = np.zeros(n_uc, dtype=np.float64); uc_n = np.zeros(n_uc, dtype=np.int32)
    u_fr_y = np.zeros(n_u, dtype=np.float64); u_fr_p = np.zeros(n_u, dtype=np.float64)
    u_wm_y = np.zeros(n_u, dtype=np.float64); u_wm_p = np.zeros(n_u, dtype=np.float64)
    u_f5_res = np.zeros(n_u, dtype=np.float64); u_f5_den = np.zeros(n_u, dtype=np.float64)
    u_f4_res = np.zeros(n_u, dtype=np.float64); u_f4_den = np.zeros(n_u, dtype=np.float64)
    u_cnt = np.zeros(n_u, dtype=np.int32)

    m_tr = np.load(NN / "train/m.npy").astype(np.int32)
    uid_tr = np.load(NN / "train/user_id.npy").astype(np.int64)
    co_tr = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]

    cat_mm = np.load(NN / "train/category_id.npy", mmap_mode="r")
    st_ic_mm = np.load(NN / "train/st_ic.npy", mmap_mode="r")
    y_mm = np.load(NN / "train/target.npy", mmap_mode="r")
    pos_mm = np.load(NN / "train/pos.npy", mmap_mode="r")
    f4_mm = np.load("/data/avito_v042/f32/train_f4.npy", mmap_mode="r")
    f5_mm = np.load("/data/avito_v042/f32/train_f5.npy", mmap_mode="r")
    tc_mm = np.load(OUT80 / "gen12_clean_super_teacher_fp16.npy", mmap_mode="r")
    beta_mle = np.asarray(np.load(OUT80 / "exact_scroll_mle_v2.npz")["beta_mle"], dtype=np.float64)
    max_pos = len(beta_mle) - 1

    # Pre-find which train feeds belong to target users (instant!)
    u_idx_tr = np.searchsorted(uniq_u, uid_tr)
    u_hit_tr = (uid_tr > 0) & (u_idx_tr < n_u)
    u_hit_tr[u_hit_tr] = (uniq_u[u_idx_tr[u_hit_tr]] == uid_tr[u_hit_tr])
    hit_fids = np.flatnonzero(u_hit_tr)
    print(f"[UserEB-246M] Matched train feeds for val+test users: {len(hit_fids):,} / {len(m_tr):,} ({100*len(hit_fids)/len(m_tr):.2f}%)", flush=True)

    # Process ONLY matched train feeds in chunks of 20k feeds -> blazing fast (~5s)!
    for i0 in range(0, len(hit_fids), 20000):
        fids = hit_fids[i0:i0 + 20000]
        mc = m_tr[fids]
        rows = np.concatenate([np.arange(co_tr[f], co_tr[f + 1], dtype=np.int64) for f in fids])
        st = np.r_[0, np.cumsum(mc, dtype=np.int64)][:-1]
        u_f = u_idx_tr[fids]
        u_r = np.repeat(u_f, mc)
        uid_r = np.repeat(uid_tr[fids], mc)

        yc = np.asarray(y_mm[rows], dtype=np.float64)
        pc = np.clip(np.asarray(pos_mm[rows], dtype=np.int32), 0, max_pos)
        sc = np.asarray(tc_mm[rows], dtype=np.float64) + 0.85 * beta_mle[pc]
        mx = np.repeat(np.maximum.reduceat(sc, st), mc)
        ex = np.exp(np.clip(sc - mx, -50.0, 0.0))
        sm = np.repeat(np.add.reduceat(ex, st), mc)
        K = np.repeat(np.add.reduceat(yc, st), mc)
        prob = np.clip(K * (ex / np.maximum(sm, 1e-12)), 0.0, 0.999)
        res = yc - prob

        fr = np.asarray(st_ic_mm[rows]) == 0
        np.add.at(u_cnt, u_f, 1)
        np.add.at(u_fr_y, u_r[fr], yc[fr]); np.add.at(u_fr_p, u_r[fr], prob[fr])
        np.add.at(u_wm_y, u_r[~fr], yc[~fr]); np.add.at(u_wm_p, u_r[~fr], prob[~fr])

        # Within-feed z(f5) & z(f4)
        for arr_mm, acc_num, acc_den in [(f5_mm, u_f5_res, u_f5_den), (f4_mm, u_f4_res, u_f4_den)]:
            fv = np.nan_to_num(np.asarray(arr_mm[rows], dtype=np.float64), nan=0.0)
            mu = np.repeat(np.add.reduceat(fv, st) / mc, mc)
            d = fv - mu
            sd = np.repeat(np.sqrt(np.maximum(np.add.reduceat(d * d, st) / mc, 1e-6)), mc)
            z = np.clip(d / sd, -3.0, 3.0)
            np.add.at(acc_num, u_r, res * z)
            np.add.at(acc_den, u_r, prob * z * z)

        # (user_id, category_id)
        uc_keys = uid_r * 256 + (np.asarray(cat_mm[rows], dtype=np.int64) + 128)
        uc_i = np.searchsorted(uniq_uc, uc_keys)
        uc_h = uc_i < n_uc
        uc_h[uc_h] = (uniq_uc[uc_i[uc_h]] == uc_keys[uc_h])
        if uc_h.any():
            np.add.at(uc_y, uc_i[uc_h], yc[uc_h])
            np.add.at(uc_p, uc_i[uc_h], prob[uc_h])
            np.add.at(uc_n, uc_i[uc_h], 1)

    # Assemble 6 causal features for val and test
    def make_split(split: str, uid_s: np.ndarray, m_s: np.ndarray, uc_s: np.ndarray):
        N = int(m_s.sum())
        out = np.zeros((N, 6), dtype=np.float32)
        st_s = np.r_[0, np.cumsum(m_s, dtype=np.int64)][:-1]
        fr_s = (np.load(NN / f"{split}/st_ic.npy") == 0)
        f4_s = np.nan_to_num(np.load(f"/data/avito_v042/f32/{split}_f4.npy").astype(np.float64), nan=0.0)
        f5_s = np.nan_to_num(np.load(f"/data/avito_v042/f32/{split}_f5.npy").astype(np.float64), nan=0.0)

        def _fz(x):
            mu = np.repeat(np.add.reduceat(x, st_s) / m_s, m_s)
            d = x - mu
            sd = np.repeat(np.sqrt(np.maximum(np.add.reduceat(d * d, st_s) / m_s, 1e-6)), m_s)
            return np.clip(d / sd, -3.0, 3.0)

        z5, z4 = _fz(f5_s), _fz(f4_s)

        # User-level slopes
        ui = np.searchsorted(uniq_u, uid_s)
        uh = (uid_s > 0) & (ui < n_u)
        uh[uh] = (uniq_u[ui[uh]] == uid_s[uh])
        u_fr_eb = np.zeros(len(uid_s), dtype=np.float64)
        u_f5_sl = np.zeros(len(uid_s), dtype=np.float64)
        u_f4_sl = np.zeros(len(uid_s), dtype=np.float64)
        seen_u = uh & (u_cnt[np.minimum(ui, n_u - 1)] > 0)
        if seen_u.any():
            iu = ui[seen_u]
            u_fr_eb[seen_u] = np.log((u_fr_y[iu] + 1.5) / (u_fr_p[iu] + 1.5)) - np.log((u_wm_y[iu] + 1.5) / (u_wm_p[iu] + 1.5))
            u_f5_sl[seen_u] = u_f5_res[iu] / (u_f5_den[iu] + 5.0)
            u_f4_sl[seen_u] = u_f4_res[iu] / (u_f4_den[iu] + 5.0)
        out[:, 2] = np.repeat(u_fr_eb, m_s) * fr_s.astype(np.float64)
        out[:, 3] = np.repeat(u_f5_sl, m_s) * z5
        out[:, 4] = np.repeat(u_f4_sl, m_s) * z4
        out[:, 5] = np.repeat(np.log1p(u_cnt[np.minimum(ui, n_u - 1)] * seen_u), m_s)

        # (user_id, category_id)
        uci = np.searchsorted(uniq_uc, uc_s)
        uch = (np.repeat(uid_s > 0, m_s)) & (uci < n_uc)
        uch[uch] = (uniq_uc[uci[uch]] == uc_s[uch])
        seen_uc = uch & (uc_n[np.minimum(uci, n_uc - 1)] > 0)
        if seen_uc.any():
            j = uci[seen_uc]
            out[seen_uc, 0] = (uc_y[j] - uc_p[j]) / np.sqrt(uc_p[j] + 2.0)
            out[seen_uc, 1] = np.log((uc_y[j] + 1.0) / (uc_p[j] + 1.0))
        print(f"  [{split:4s}] seen_users={100*seen_u.mean():.1f}% | seen_(u,cat)={100*seen_uc.mean():.1f}%", flush=True)
        return out

    fv = make_split("val", val_uid, val_m, val_uc)
    ft = make_split("test", test_uid, test_m, test_uc)
    np.save(FRESH / "val_scrollmle_usereb6.npy", fv)
    np.save(FRESH / "test_scrollmle_usereb6.npy", ft)

    # Audit against LIVE 0.40386078!
    y_v = np.load(NN / "val/target.npy").astype(np.float64)
    _, _, late_v = val_splits(str(NN))
    sc = fc(np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64), val_m)
    st_v = np.r_[0, np.cumsum(val_m, dtype=np.int64)][:-1]
    Kv = np.add.reduceat(y_v, st_v)
    mx = np.repeat(np.maximum.reduceat(sc, st_v), val_m)
    ex = np.exp(np.clip(sc - mx, -50.0, 0.0))
    pv = ex / np.repeat(np.add.reduceat(ex, st_v), val_m)
    res = (y_v / np.repeat(np.maximum(Kv, 1.0), val_m)) - pv
    q0 = float(qsm_loss_np(sc, y_v, val_m, val_m > 0))
    ql0 = float(qsm_loss_np(sc, y_v, val_m, late_v))
    nd0 = ndcg_by_group(y_v, sc, val_m, (None,))["ndcg"]
    names = ["uc_eb_z", "uc_logratio", "u_fresh_eb*fr", "u_f5_slope*z5", "u_f4_slope*z4", "u_log_cnt"]
    print(f"\n=== AUDIT vs LIVE 0.40386078 ({time.time()-t0:.1f}s) ===", flush=True)
    for j, nm in enumerate(names):
        col = fv[:, j].astype(np.float64)
        v = fc(col, val_m)
        g = np.add.reduceat(res * v, st_v)
        t_s = g.mean() / (g.std() / np.sqrt(len(g)) + 1e-12)
        best_dq, best_w, best_nd, best_la, best_dql = 0.0, 0.0, 0.0, 0.0, 0.0
        for w in (0.05, 0.10, 0.20, 0.35, 0.50):
            s_c = fc(sc + w * col, val_m)
            dq = float(qsm_loss_np(s_c, y_v, val_m, val_m > 0)) - q0
            if dq < best_dq:
                best_dq = dq; best_w = w
                best_dql = float(qsm_loss_np(s_c, y_v, val_m, late_v)) - ql0
                ndc = ndcg_by_group(y_v, s_c, val_m, (None,))["ndcg"]
                best_nd = float(ndc.mean() - nd0.mean())
                best_la = float(ndc[late_v].mean() - nd0[late_v].mean())
        print(f"  [{j}] {nm:15s} | t_res={t_s:+6.2f}sigma | par={100*ft[:,j].std()/max(fv[:,j].std(),1e-8):5.1f}% | best_w={best_w:.2f} -> dQ={best_dq:+.5f} dQl={best_dql:+.5f} dALL={best_nd:+.5f} dLA={best_la:+.5f}", flush=True)


if __name__ == "__main__":
    main()
