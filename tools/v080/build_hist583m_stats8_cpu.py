#!/usr/bin/env python3
"""Low-RAM (<1 GB) 100% Train-Only 583M History Item-Stats Feature Builder (`hist583m_stats8`)!

Strictly streams ONLY `artifacts/nn/train/history__*` (583.6M events, ZERO val/test leak!)
to expose the 23.3% val / 20.5% test 'fresh' (`st_ic==0`) candidates that were NEVER shown in sampled
train candidate feeds yet WERE clicked/contacted in 583M production user histories (`+2.77σ` above LIVE!).

Columns (8, float32):
  0: log1p(cnt_all)       1: log1p(cnt_es1)      2: log1p(cnt_tx, et>=2)
  3: log1p(cnt_rec7d)     4: log1p(cnt_rec3d)    5: es1_ratio = c1 - c0
  6: tx_ratio = c2 - c0   7: rec3d_ratio = c4 - c0
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
OUT80 = ROOT / "scratch/v080"
FRESH = OUT80 / "freshpack"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from tools.make_sub_v043 import fc


def main():
    t0 = time.time()
    iid_v = np.load(NN / "val/item_id.npy").astype(np.int64)
    iid_t = np.load(NN / "test/item_id.npy").astype(np.int64)
    u_vt = np.unique(np.concatenate([iid_v, iid_t]))
    n_u = len(u_vt)
    print(f"[hist583m_stats8] unique val+test items={n_u:,}", flush=True)

    tr_h = np.load(NN / "train/h.npy").astype(np.int32)
    tr_ts = np.load(NN / "train/timestamp.npy").astype(np.int64)
    ts_max = int(tr_ts.max())
    ts_7d = ts_max - 7 * 86400
    ts_3d = ts_max - 3 * 86400
    ho = np.r_[0, np.cumsum(tr_h, dtype=np.int64)]

    h_iid = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
    h_es = np.load(NN / "train/history__event_source.npy", mmap_mode="r")
    h_et = np.load(NN / "train/history__event_type.npy", mmap_mode="r")

    c_all = np.zeros(n_u, dtype=np.int32)
    c_es1 = np.zeros(n_u, dtype=np.int32)
    c_tx = np.zeros(n_u, dtype=np.int32)
    c_r7 = np.zeros(n_u, dtype=np.int32)
    c_r3 = np.zeros(n_u, dtype=np.int32)

    chunk_f = 150_000
    for f0 in range(0, len(tr_h), chunk_f):
        f1 = min(len(tr_h), f0 + chunk_f)
        hs, he = int(ho[f0]), int(ho[f1])
        arr = np.asarray(h_iid[hs:he], dtype=np.int64)
        idx = np.searchsorted(u_vt, arr)
        ok = (idx < n_u) & (u_vt[np.minimum(idx, n_u - 1)] == arr)
        if not ok.any():
            continue
        hit = idx[ok]
        np.add.at(c_all, hit, 1)
        es = np.asarray(h_es[hs:he], dtype=np.int8)[ok]
        et = np.asarray(h_et[hs:he], dtype=np.int8)[ok]
        np.add.at(c_es1, hit[es == 1], 1)
        np.add.at(c_tx, hit[et >= 2], 1)
        # Feed timestamp repeated only for active chunk (~150k feeds -> <200 MB)
        fts = np.repeat(tr_ts[f0:f1], tr_h[f0:f1])[ok]
        r7 = fts >= ts_7d
        if r7.any():
            np.add.at(c_r7, hit[r7], 1)
            r3 = fts >= ts_3d
            if r3.any():
                np.add.at(c_r3, hit[r3], 1)

    def _pack(c_idx):
        a0 = np.log1p(c_all[c_idx].astype(np.float32))
        a1 = np.log1p(c_es1[c_idx].astype(np.float32))
        a2 = np.log1p(c_tx[c_idx].astype(np.float32))
        a3 = np.log1p(c_r7[c_idx].astype(np.float32))
        a4 = np.log1p(c_r3[c_idx].astype(np.float32))
        return np.column_stack([a0, a1, a2, a3, a4, a1 - a0, a2 - a0, a4 - a0]).astype(np.float32)

    Xv = _pack(np.searchsorted(u_vt, iid_v))
    Xt = _pack(np.searchsorted(u_vt, iid_t))
    FRESH.mkdir(parents=True, exist_ok=True)
    np.save(FRESH / "val_hist583m_stats8.npy", Xv)
    np.save(FRESH / "test_hist583m_stats8.npy", Xt)
    print(f"[SAVED] val={Xv.shape} test={Xt.shape} in {time.time()-t0:.1f}s!", flush=True)

    # Audit Rao-Z & val/test parity vs LIVE 0.40386
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.float32)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]; st_v = co_v[:-1]
    live_v = fc(np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64), m_v)
    T_opt = minimize_scalar(lambda T: qsm_loss_np(live_v * T, y_v, m_v, m_v > 0), bounds=(0.5, 2.0), method="bounded").x
    s_cal = live_v * T_opt
    mx = np.repeat(np.maximum.reduceat(s_cal, st_v), m_v)
    ex = np.exp(np.clip(s_cal - mx, -40.0, 0.0))
    p_cal = ex / np.repeat(np.add.reduceat(ex, st_v), m_v)
    e_cal = np.clip(p_cal * np.repeat(np.add.reduceat(y_v, st_v), m_v), 1e-6, 0.999)
    res_v = y_v - e_cal

    nms = ["log_all", "log_es1", "log_tx", "log_rec7d", "log_rec3d", "es1_rat", "tx_rat", "rec3d_rat"]
    for c, nm in enumerate(nms):
        xc = fc(Xv[:, c].astype(np.float64), m_v)
        z_all = float((xc * res_v).sum() / np.sqrt((xc * xc * e_cal).sum() + 1e-9))
        xc_fr = fc(np.where(fr_v, Xv[:, c].astype(np.float64), 0.0), m_v)
        z_fr = float((xc_fr * res_v).sum() / np.sqrt((xc_fr * xc_fr * e_cal).sum() + 1e-9))
        print(f"  c{c} {nm:10s} | zALL={z_all:+5.2f}σ zFRESH={z_fr:+5.2f}σ | par={100*Xt[:,c].std()/max(Xv[:,c].std(),1e-6):5.1f}%")


if __name__ == "__main__":
    main()
