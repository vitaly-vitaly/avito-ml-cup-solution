#!/usr/bin/env python3
"""Fuse 100% Unbiased Pure `Scroll-MLE v2` multi-paradigm train predictions into
`gen12_clean_super_teacher_fp16.npy` (246,745,836 float16) with ZERO val labels touched!

Standardizes each member per-feed (zero-mean, divided by val-matched global std OR train sample std)
and calibrates optimal distillation temperature strictly on a 40k random TRAIN slice (`Scroll-MLE v2` debiased)!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nn-dir", type=Path, default=ROOT / "artifacts/nn")
    ap.add_argument("--scroll-npz", type=Path, required=True)
    ap.add_argument("--scroll-alpha", type=float, default=0.85)
    ap.add_argument("--members", nargs="+", required=True, help="List of name:weight:train_fp16_path:val_path")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--soften", type=float, default=0.92)
    a = ap.parse_args()

    t0 = time.time()
    m_tr = np.load(a.nn_dir / "train/m.npy").astype(np.int32)
    n_tr = int(m_tr.sum())
    co_tr = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]
    m_v = np.load(a.nn_dir / "val/m.npy").astype(np.int32)
    y_v = np.load(a.nn_dir / "val/target.npy").astype(np.int8)
    _, _, late_v = val_splits(str(a.nn_dir))

    parsed = []
    w_sum = 0.0
    for spec in a.members:
        nm, ws, tp, vp = spec.split(":")
        w = float(ws)
        tp_p, vp_p = Path(tp), Path(vp)
        assert tp_p.exists() and vp_p.exists(), f"Missing {nm}: {tp_p} or {vp_p}"
        parsed.append((nm, w, tp_p, vp_p))
        w_sum += w

    # Validate members & compute zero-shot val blend
    val_blend = np.zeros(len(y_v), dtype=np.float64)
    val_sds = []
    for nm, w, tp_p, vp_p in parsed:
        vv = fc(np.load(vp_p).astype(np.float64), m_v)
        sd_v = max(float(vv.std()), 1e-6)
        nd = ndcg_by_group(y_v, vv, m_v, (None,))["ndcg"]
        print(f"  [MEMBER {nm:22s}] w={w/w_sum:.3f} VAL ALL={nd.mean():.5f} LA={nd[late_v].mean():.5f} Q={qsm_loss_np(vv,y_v,m_v,m_v>0):.5f} sd={sd_v:.4f}", flush=True)
        val_blend += (w / w_sum) * (vv / sd_v)
        val_sds.append(sd_v)

    # Stream-fuse 246.7M train rows in chunks of 100k feeds (~8M rows) -> low RAM!
    tr_blend = np.zeros(n_tr, dtype=np.float32)
    mmaps = [np.load(tp_p, mmap_mode="r") for _, _, tp_p, _ in parsed]
    # Estimate train-slice std per member on 40k random feeds (zero val labels!)
    rng = np.random.default_rng(2099)
    samp_f = np.sort(rng.choice(len(m_tr), size=40000, replace=False))
    samp_r = np.concatenate([np.arange(co_tr[f], co_tr[f + 1], dtype=np.int64) for f in samp_f])
    tr_sds = []
    for (nm, w, _, _), mm in zip(parsed, mmaps):
        sv = fc(np.asarray(mm[samp_r], dtype=np.float64), m_tr[samp_f])
        sd_t = max(float(sv.std()), 1e-6)
        tr_sds.append(sd_t)
        print(f"  [TR_SD  {nm:22s}] tr_sd={sd_t:.4f}", flush=True)

    chunk_f = 100000
    for f0 in range(0, len(m_tr), chunk_f):
        f1 = min(len(m_tr), f0 + chunk_f)
        r0, r1 = int(co_tr[f0]), int(co_tr[f1])
        mc = m_tr[f0:f1]
        acc = np.zeros(r1 - r0, dtype=np.float32)
        for (_, w, _, _), mm, sd_t in zip(parsed, mmaps, tr_sds):
            arr = fc(np.asarray(mm[r0:r1], dtype=np.float32), mc)
            acc += np.float32((w / w_sum) / sd_t) * arr
        tr_blend[r0:r1] = acc

    # Calibrate temperature strictly on 40k train feeds WITH Scroll-MLE v2 bias added (zero val labels!)
    y_tr_mm = np.load(a.nn_dir / "train/target.npy", mmap_mode="r")
    pos_tr_mm = np.load(a.nn_dir / "train/pos.npy", mmap_mode="r")
    beta_mle = np.asarray(np.load(a.scroll_npz)["beta_mle"], dtype=np.float64)
    sb_s = a.scroll_alpha * beta_mle[np.clip(np.asarray(pos_tr_mm[samp_r], dtype=np.int32), 0, len(beta_mle) - 1)]
    ys = np.asarray(y_tr_mm[samp_r], dtype=np.int8)
    ms = m_tr[samp_f]
    ps = tr_blend[samp_r].astype(np.float64)
    pos_m = np.add.reduceat(ys.astype(np.int32), np.r_[0, np.cumsum(ms)[:-1]]) > 0
    t_opt = float(minimize_scalar(lambda t: float(qsm_loss_np(ps * t + sb_s, ys, ms, pos_m)), bounds=(0.5, 3.0), method="bounded").x)
    t_save = t_opt * a.soften

    val_scaled = val_blend * t_save
    nd_b = ndcg_by_group(y_v, val_scaled, m_v, (None,))["ndcg"]
    q_b = float(qsm_loss_np(val_scaled, y_v, m_v, m_v > 0))
    ql_b = float(qsm_loss_np(val_scaled, y_v, m_v, late_v))
    print(f"\n[GEN-12 CLEAN SUPER-TEACHER] Scroll-MLE train T_opt={t_opt:.3f} (save T={t_save:.3f}) | "
          f"ZERO-SHOT VAL ALL={nd_b.mean():.5f} LA={nd_b[late_v].mean():.5f} Q={q_b:.5f} Ql={ql_b:.5f}", flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    tr_fp16 = (tr_blend * np.float32(t_save)).astype(np.float16)
    np.save(a.out, tr_fp16)
    np.save(a.out.with_name(a.out.stem + "_val.npy"), val_scaled.astype(np.float32))
    print(f"[SAVED] {a.out} ({tr_fp16.nbytes/1e6:.1f} MB) in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
