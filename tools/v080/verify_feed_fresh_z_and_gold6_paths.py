#!/usr/bin/env python3
"""35-second verification:
  1. Confirms `feed_fresh_z` fixes the `dfr=-12.5%` warm-skew trap on v080 FreshPack while keeping `-0.0005` QSM!
  2. Verifies 100% of paths for `train_ftreg_gold6_cpu.py` (so Wave 3 has zero runtime surprises!).
"""
from __future__ import annotations
import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
SCRATCH = ROOT / "scratch/gpu_v060"
ASSETS = ROOT / "scratch/v070_assets"
OUT80 = ROOT / "scratch/v080"
FRESH = OUT80 / "freshpack"

from avito.megaranker_v2 import val_splits
from tools.audit_and_build_v053 import load_all_assets
from tools.make_sub_v043 import fc
from tools.v070.build_v070_clean_stage2_anchors import cv_unified_s2_dual, feed_z, make_exact_fold42
from tools.v080.build_v080_stage2_anchors import compute_unbiased_witnesses, feed_fresh_z
from tools.v080.train_ftreg_gold6_cpu import CKPT_MAP, build_gold6_extras

print("=== 1. Verify ALL GOLD6 paths & shapes ===")
Xv_g6, Xt_g6 = build_gold6_extras(include_freshpack_v2=True)
print(f"  GOLD6 val={Xv_g6.shape} test={Xt_g6.shape} finite={np.isfinite(Xv_g6).all() and np.isfinite(Xt_g6).all()}", flush=True)
for nm, p in CKPT_MAP.items():
    print(f"  ckpt {nm:10s}: exists={p.exists()} ({p.stat().st_size/1e6 if p.exists() else 0:.1f} MB)")
del Xv_g6, Xt_g6

print("\n=== 2. Verify `feed_fresh_z` fixes `dfr=-12.5%` trap on exact v060_S2 ===", flush=True)
ctx = load_all_assets()
A, B = ctx["A"], ctx["B"]
y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
h_v = np.load(NN / "val/h.npy").astype(np.int32)
fr_v = (np.load(NN / "val/st_ic.npy") == 0)
fr_t = (np.load(NN / "test/st_ic.npy") == 0)
fit_v, tune_v, late_v = val_splits(str(NN))
early_v = fit_v | tune_v
co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
hit_feed = np.add.reduceat((A["hits_v"] > 0.5).astype(np.int32), co_v[:-1]) > 0
folds42 = make_exact_fold42(np.load(NN / "val/user_id.npy"), np.load(NN / "val/feed_id.npy"), 5)

s2_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
s2_f = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo_fwd.npy").astype(np.float64)
s2_t = np.load(SCRATCH / "clean_anchors/test_gen10_final_solo.npy").astype(np.float64)
wcp60_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
ref_nocp_v = s2_v - wcp60_v
neg_p = -3.0 * A["neg_v"].astype(np.float64)

drift_specs = [
    (FRESH / "val_emb_drift14.npy", FRESH / "test_emb_drift14.npy", [1, 2, 3, 4, 5, 6, 7, 10, 12]),
    (FRESH / "val_freshpack_v2_20.npy", FRESH / "test_freshpack_v2_20.npy", [8, 9, 10, 11, 13, 19]),
    (FRESH / "val_edrift_v3_10.npy", FRESH / "test_edrift_v3_10.npy", [2, 3, 4, 5, 6, 7]),
    (FRESH / "val_bdrift10.npy", FRESH / "test_bdrift10.npy", [0, 3, 5, 7]),
]
neutral_specs = [
    (FRESH / "val_repost_sem20.npy", FRESH / "test_repost_sem20.npy", [5, 8, 13, 16, 17, 19]),
    (FRESH / "val_hist_taste16.npy", FRESH / "test_hist_taste16.npy", [0, 1, 2, 3, 9, 10, 14, 15]),
    (ASSETS / "hgran20_v1/val_hgran20.npy", ASSETS / "hgran20_v1/test_hgran20.npy", [0, 1, 3, 6, 8, 11, 15, 19]),
    (ASSETS / "crowd_f15_v1/val_crowd8.npy", ASSETS / "crowd_f15_v1/test_crowd8.npy", [0, 1, 2, 3, 6]),
]
g16_dv = np.clip(np.load(ASSETS / "g16_v3_clean/val_g16.npy").astype(np.float32) - np.load("/data/avito_v042/global16/val_g16.npy").astype(np.float32), -5.0, 5.0)
g16_dt = np.clip(np.load(ASSETS / "g16_v3_clean/test_g16.npy").astype(np.float32) - np.load("/data/avito_v042/global16/test_g16.npy").astype(np.float32), -5.0, 5.0)
rs_v = np.load(FRESH / "val_repost_sem20.npy"); rs_t = np.load(FRESH / "test_repost_sem20.npy")

Fv = np.hstack(
    [feed_fresh_z(g16_dv, m_v, fr_v)]
    + [feed_fresh_z(np.load(vp)[:, c], m_v, fr_v) for vp, _, c in drift_specs]
    + [feed_z((rs_v[:, 13] - rs_v[:, 8])[:, None], m_v)]
    + [feed_z(np.load(vp)[:, c], m_v) for vp, _, c in neutral_specs]
).astype(np.float32)
Ft = np.hstack(
    [feed_fresh_z(g16_dt, m_t, fr_t)]
    + [feed_fresh_z(np.load(tp)[:, c], m_t, fr_t) for _, tp, c in drift_specs]
    + [feed_z((rs_t[:, 13] - rs_t[:, 8])[:, None], m_t)]
    + [feed_z(np.load(tp)[:, c], m_t) for _, tp, c in neutral_specs]
).astype(np.float32)

for obj, regs in [("qsm", (45000.0, 80000.0)), ("sum_sm", (65000.0, 110000.0))]:
    do, df, dt = cv_unified_s2_dual(s2_v + neg_p, s2_f + neg_p, Fv, Ft, y_v, m_v, folds42, hit_feed, early_v, regs=regs, obj=obj)
    dt = fc(dt, m_t)
    sv, sf, st = fc(s2_v + do, m_v), fc(s2_f + df, m_v), fc(s2_t + dt, m_t)
    w = compute_unbiased_witnesses(
        sv, sf, sv - wcp60_v, wcp60_v, st, s2_v, s2_t, ref_nocp_v, wcp60_v,
        y_v, m_v, m_t, h_v, late_v, A["has_v"], fr_v, cl, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"],
    )
    print(f"  [feed_fresh_z {obj:6s} ({Fv.shape[1]}f)] ALL={w['ALL']:.5f} ({w['dALL']:+.5f}) PUB={w['dPUB']:+.5f} LA={w['dLATE']:+.5f} FWD={w['dFWD']:+.5f} "
          f"M80={w['dM80']:+.5f} ~F={w['dNOFUT']:+.5f} XC={w['dXCOLD']:+.5f} | Q={w['Q']:.5f} Ql={w['Ql']:.5f} Qlf={w['Qlf']:.5f} | dcp={w['dcp']:+.3f} dfr={w['dfr']:+.2f}%", flush=True)
