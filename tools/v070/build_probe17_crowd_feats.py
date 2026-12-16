#!/usr/bin/env python3
"""Build zero-lag verified Probe #17 in-window crowd & peer features (8 cols) identically across
train_292k (shard-isolated!), val, and test (strictly <=8 threads, ~15s total!).

Cols (8):
  0: f1_fz_loo_mean   (+2.14s LATE above v060m1!)
  1: f3_fz_loo_mean   (+2.01s LATE above v060m1!)
  2: f4_fz_minus_loo  (+1.96s LATE / +1.90s ALL!)
  3: f5_fz_minus_loo  (+1.60s ALL!)
  4: f1_fut_mean_d    (+1.48s ALL!)
  5: f3_fut_mean_d    (+0.95s ALL!)
  6: f5_fz_loo_mean   (+1.57s ALL!)
  7: has_other_inwin  (coverage flag)
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
ASSETS = ROOT / "scratch/v070_assets"
TG = ASSETS / "transgraph_v1"
OUT = ASSETS / "crowd_f15_v1"
OUT.mkdir(parents=True, exist_ok=True)


def fz_np(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    st = np.r_[0, np.cumsum(m[:-1].astype(np.int64))]
    x64 = x.astype(np.float64)
    mu = np.repeat(np.add.reduceat(x64, st) / m, m)
    xc = x64 - mu
    sd = np.repeat(np.sqrt(np.add.reduceat(xc * xc, st) / m) + 1e-6, m)
    return np.clip(xc / sd, -5.0, 5.0).astype(np.float32)


def extract_window_crowd(iid: np.ndarray, ts: np.ndarray, f1: np.ndarray, f3: np.ndarray,
                         f4: np.ndarray, f5: np.ndarray, m: np.ndarray) -> np.ndarray:
    N = len(iid)
    f1z = fz_np(f1, m); f3z = fz_np(f3, m); f4z = fz_np(f4, m); f5z = fz_np(f5, m)
    ord_v = np.lexsort((ts, iid))
    inv_v = np.empty_like(ord_v); inv_v[ord_v] = np.arange(N)
    iid_s = iid[ord_v]; ts_s = ts[ord_v]
    f1_s, f3_s = f1[ord_v], f3[ord_v]
    fz_s = np.column_stack([f1z[ord_v], f3z[ord_v], f4z[ord_v], f5z[ord_v]])

    chg = np.flatnonzero(np.r_[True, iid_s[1:] != iid_s[:-1], True])
    seg_len = np.diff(chg)
    seg_id = np.repeat(np.arange(len(seg_len), dtype=np.int32), seg_len)
    cnt = seg_len[seg_id].astype(np.float64)
    has_other = cnt >= 2

    loo_fz = np.zeros_like(fz_s)
    for k in range(4):
        s_k = np.add.reduceat(fz_s[:, k].astype(np.float64), chg[:-1])[seg_id]
        loo_fz[:, k] = np.where(has_other, (s_k - fz_s[:, k]) / np.maximum(cnt - 1.0, 1.0), 0.0)

    f1_fut_d = np.zeros(N, dtype=np.float32)
    f3_fut_d = np.zeros(N, dtype=np.float32)
    for si in np.flatnonzero(seg_len >= 2):
        a, b = int(chg[si]), int(chg[si + 1])
        t_i = ts_s[a:b]
        L = b - a
        j_fut = np.searchsorted(t_i, t_i + 961, side="left")
        ok = j_fut < L
        if not ok.any():
            continue
        idxs = np.flatnonzero(ok)
        jf = j_fut[idxs]
        c1 = np.r_[0.0, np.cumsum(f1_s[a:b], dtype=np.float64)]
        c3 = np.r_[0.0, np.cumsum(f3_s[a:b], dtype=np.float64)]
        den = (L - jf).astype(np.float64)
        f1_fut_d[a + idxs] = ((c1[L] - c1[jf]) / den - f1_s[a + idxs]).astype(np.float32)
        f3_fut_d[a + idxs] = ((c3[L] - c3[jf]) / den - f3_s[a + idxs]).astype(np.float32)

    out_s = np.column_stack([
        loo_fz[:, 0],                                       # f1_fz_loo_mean
        loo_fz[:, 1],                                       # f3_fz_loo_mean
        np.where(has_other, fz_s[:, 2] - loo_fz[:, 2], 0.0),# f4_fz_minus_loo
        np.where(has_other, fz_s[:, 3] - loo_fz[:, 3], 0.0),# f5_fz_minus_loo
        f1_fut_d,                                           # f1_fut_mean_d
        f3_fut_d,                                           # f3_fut_mean_d
        loo_fz[:, 3],                                       # f5_fz_loo_mean
        has_other.astype(np.float32),
    ]).astype(np.float32)
    return out_s[inv_v]


def main():
    t0 = time.time()
    for sp in ("val", "test"):
        sd = NN / sp
        m = np.load(sd / "m.npy").astype(np.int32)
        iid = np.load(sd / "item_id.npy")
        ts = np.repeat(np.load(sd / "timestamp.npy").astype(np.int64), m)
        f1 = np.load(F32 / f"{sp}_f1.npy"); f3 = np.load(F32 / f"{sp}_f3.npy")
        f4 = np.load(F32 / f"{sp}_f4.npy"); f5 = np.load(F32 / f"{sp}_f5.npy")
        arr = extract_window_crowd(iid, ts, f1, f3, f4, f5, m)
        np.save(OUT / f"{sp}_crowd8.npy", arr)
        print(f"  [crowd8:{sp:4s}] shape={arr.shape} has_other={100*arr[:,7].mean():.2f}% ({time.time()-t0:.1f}s)", flush=True)

    # Shard-isolated train_292k (matches exact test density!)
    m292 = np.load(TG / "train_292k_m.npy").astype(np.int32)
    ws = np.load(TG / "train_292k_win_shard.npy").astype(np.int32)
    co292 = np.r_[0, np.cumsum(m292, dtype=np.int64)]
    feeds_292k = np.load(ROOT / "runs/v042/causal_292k_graph_ev/feeds_292k.npy").astype(np.int64)
    ts_f = np.load(NN / "train/timestamp.npy")[feeds_292k].astype(np.int64)
    iid_292 = np.load(TG / "train_292k_item_id.npy")
    f1_292 = np.load(TG / "train_292k_f1.npy"); f3_292 = np.load(TG / "train_292k_f3.npy")
    f4_292 = np.load(TG / "train_292k_f4.npy"); f5_292 = np.load(TG / "train_292k_f5.npy")
    out_292 = np.zeros((len(iid_292), 8), dtype=np.float32)
    for w in range(24):
        lf = np.flatnonzero(ws == w)
        if len(lf) < 100:
            continue
        rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in lf])
        mw = m292[lf]
        out_292[rows] = extract_window_crowd(iid_292[rows], np.repeat(ts_f[lf], mw),
                                             f1_292[rows], f3_292[rows], f4_292[rows], f5_292[rows], mw)
    np.save(OUT / "train_292k_crowd8.npy", out_292)
    print(f"  [crowd8:292k] shape={out_292.shape} has_other={100*out_292[:,7].mean():.2f}% ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
