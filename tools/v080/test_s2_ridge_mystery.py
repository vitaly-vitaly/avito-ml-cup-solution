#!/usr/bin/env python3
"""Isolate EXACTLY why Stage-2 Ridge gave +0.00050/+0.00062 on m10_eqqsm but -0.00003 on w2a_found2!"""
import os
os.environ["OMP_NUM_THREADS"] = "24"
os.environ["OPENBLAS_NUM_THREADS"] = "24"
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
SCRATCH = ROOT / "scratch/gpu_v060"
SCR = SCRATCH / "outputs"
ASSETS = ROOT / "scratch/v070_assets"
OUT80 = ROOT / "scratch/v080"
GPU = OUT80 / "gpu_outputs"
FRESH = OUT80 / "freshpack"
S2A = OUT80 / "stage2_anchors"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_all_assets
from tools.make_sub_v043 import fc
from tools.v070.build_v070_clean_stage2_anchors import cv_unified_s2_dual, feed_z, make_exact_fold42
from tools.v080.build_v080_stage2_anchors import feed_fresh_z

ctx = load_all_assets()
A = ctx["A"]
y_v, m_v, m_t = A["y_v"], A["m_v"], A["m_t"]
fit_v, tune_v, late_v = val_splits(str(NN))
early_v = fit_v | tune_v
fr_v = np.load(NN / "val/st_ic.npy") == 0
fr_t = np.load(NN / "test/st_ic.npy") == 0
co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
hit_feed = np.add.reduceat((A["hits_v"] > 0.5).astype(np.int32), co_v[:-1]) > 0
folds42 = make_exact_fold42(np.load(NN / "val/user_id.npy"), np.load(NN / "val/feed_id.npy"), 5)
neg_v_pen = -3.0 * A["neg_v"].astype(np.float64)

# Reconstruct exact XQv WITH vs WITHOUT found_v2/behav_v2!
has_v_m, has_t_m = A["has_v"] > 0.5, A["has_t"] > 0.5
blg_dir = SCR / "blg_v060/models"
blgq_v = np.where(~has_v_m, fc(0.5 * (np.load(blg_dir / "val_BLG24_LGB_QSM.npy") + np.load(blg_dir / "val_BLG24_CB_QSM.npy")).astype(np.float64), m_v), 0.0)
lv4_v = np.where(~has_v_m, fc(np.load(blg_dir / "val_LIVE4_LGB_QSM.npy").astype(np.float64), m_v), 0.0)
lupi_v = fc(
    0.35 * fc(np.load(SCR / "lupi3_ni2_full_g4_e60/val_dz.npy").astype(np.float64), m_v)
    + 0.30 * fc(np.load(SCR / "lupi_mt18/val_dz.npy").astype(np.float64), m_v)
    + 0.20 * fc(np.load(SCR / "lupi3_slatepair_v2_g4_e52/val_dz.npy").astype(np.float64), m_v)
    + 0.15 * fc(np.load(SCR / "lupi3_ni2_poplight/val_dz.npy").astype(np.float64), m_v), m_v)

pack_base = [
    (SCRATCH / "v060_feats_fp16/val_ind_ex10.npy", None),
    (SCRATCH / "v060_feats_fp16/val_behav_ind.npy", None),
    (SCRATCH / "v060_feats_fp16/val_cat_horizon6.npy", None),
    (SCRATCH / "v060_feats_fp16/val_ui_ind6.npy", None),
    (SCRATCH / "v060_feats_fp16/val_sem_markov.npy", None),
    (SCRATCH / "v060_feats_fp16/val_fdecomp6.npy", None),
    (SCRATCH / "v060_feats_fp16/val_markov4.npy", None),
    (SCRATCH / "v060_feats_fp16/val_slatephys11.npy", None),
    (SCR / "foundation_rope_584m/val_found12.npy", [0, 1, 4, 6, 8]),
    (SCR / "behav_metric/val_behav12.npy", [6, 7, 8]),
    (SCRATCH / "r7_v060_feats/val_v060_40c.npy", list(range(33, 40))),
    (SCRATCH / "v060_feats_fp16/val_pos_coec10.npy", [0, 1, 2, 3, 4, 5, 6, 9]),
    (ASSETS / "crowd_f15_v1/val_crowd8.npy", [0, 1, 2, 3, 4, 5, 6]),
    (ASSETS / "transgraph_v1/val_lgv3_48.npy", [1, 2, 3, 5, 6, 12, 13, 21, 22, 23, 25, 26, 42, 43]),
    (ASSETS / "hgran20_v1/val_hgran20.npy", [0, 1, 3, 6, 8, 11, 15, 19]),
    (FRESH / "val_emb_drift14.npy", [1, 2, 3, 4, 5, 6, 7, 10, 12]),
    (FRESH / "val_freshpack_v2_20.npy", [8, 9, 10, 11, 13, 19]),
    (FRESH / "val_edrift_v3_10.npy", [2, 3, 4, 5, 6, 7]),
    (FRESH / "val_bdrift10.npy", [0, 2, 3, 5, 7]),
    (FRESH / "val_repost_sem20.npy", [5, 8, 11, 13, 16, 17, 19]),
    (FRESH / "val_hist_taste16.npy", [0, 1, 2, 3, 7, 9, 10, 13, 14, 15]),
    (FRESH / "val_ih583_18.npy", [1, 11]),
    (FRESH / "val_tr2cur_f_drift6.npy", [1, 2, 3]),
    (FRESH / "val_seen_train2.npy", [0, 1]),
    (FRESH / "val_dup_micro4.npy", [0, 1, 2, 3]),
    (FRESH / "val_live_ctr_v7.npy", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
]
g16_dv = np.clip(np.load(ASSETS / "g16_v3_clean/val_g16.npy").astype(np.float32) - np.load("/data/avito_v042/global16/val_g16.npy").astype(np.float32), -5.0, 5.0)
xp_dv = np.clip(np.load(ASSETS / "g16_v3_clean/val_xp_imp_c50_ref.npy").astype(np.float32) - np.load("/data/avito_v049_cpu/hfeat/val/xp_imp_c50.npy").astype(np.float32), -5.0, 5.0)[:, None]
rs_v = np.load(FRESH / "val_repost_sem20.npy")
surge_v = (rs_v[:, 13] - rs_v[:, 8])[:, None]
ex_m10 = [feed_fresh_z(np.hstack([g16_dv, xp_dv]), m_v, fr_v), feed_z(np.hstack([surge_v, blgq_v[:, None], lv4_v[:, None], lupi_v[:, None]]), m_v)]
drift_kw = ("emb_drift", "freshpack_v2", "edrift_v3", "bdrift", "ih583", "tr2cur_f_drift")
for vp, cols in pack_base:
    av = np.load(vp).astype(np.float32)
    if cols is not None: av = av[:, cols]
    ex_m10.append(feed_fresh_z(av, m_v, fr_v) if any(k in vp.name for k in drift_kw) else feed_z(av, m_v))
X_m10 = np.hstack([A["XQv"]] + ex_m10).astype(np.float32)
f2 = feed_z(np.load(GPU / "foundation_v2_512/val_found12.npy").astype(np.float32)[:, [0, 1, 2, 3, 4, 6, 8, 9]], m_v)
b2 = feed_fresh_z(np.load(GPU / "behav_metric_256/val_behav12.npy").astype(np.float32)[:, [1, 2, 6, 7, 8, 9]], m_v, fr_v)
X_f2b2 = np.hstack([X_m10, f2, b2]).astype(np.float32)
X_dummy = np.zeros((10, X_m10.shape[1]), dtype=np.float32)
X_dummy2 = np.zeros((10, X_f2b2.shape[1]), dtype=np.float32)

# Use our saved m10 and w2a anchors minus Stage-2? Even better: test ds_o DIRECTLY on top of m10_eqqsm vs w2a base!
# Wait: load S1+rv+cp+live from our quick S1 blend (A. ALL 56 from panel!)
p_w2 = np.load(S2A / "val_v080_w2a_found2_panel.npy", mmap_mode="r")
# Just test directly adding Stage-2 Ridge with different X & regs on top of m10_eqqsm and w2a_found2!
print(f"X_m10={X_m10.shape}, X_f2b2={X_f2b2.shape}", flush=True)
# Check how much of w2a vs m10 comes from X_m10 vs X_f2b2 by running cv_unified_s2_dual on the EXACT SAME base (`m10_s1` vs `w2a_s1`)!
# Even faster: take v060_s2_v as neutral clean base to test X_m10 vs X_f2b2 vs regs!
s2_ref = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
for tag, X, Xd, regs in [
    ("Base s2_ref + X_m10 (45k,70k)", X_m10, X_dummy, (45000.0, 70000.0)),
    ("Base s2_ref + X_f2b2(45k,70k)", X_f2b2, X_dummy2, (45000.0, 70000.0)),
    ("Base s2_ref + X_f2b2(80k,140k)", X_f2b2, X_dummy2, (80000.0, 140000.0)),
]:
    do, df, _ = cv_unified_s2_dual(s2_ref + neg_v_pen, s2_ref + neg_v_pen, X, Xd, y_v, m_v, folds42, hit_feed, early_v, regs=regs, obj="qsm")
    sv = fc(s2_ref + do, m_v)
    nd = ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"]
    print(f"{tag:34s} | ALL={nd.mean():.5f} LA={nd[late_v].mean():.5f} Q={qsm_loss_np(sv,y_v,m_v,m_v>0):.5f} Ql={qsm_loss_np(sv,y_v,m_v,late_v):.5f} Qlf={qsm_loss_np(fc(s2_ref+df,m_v),y_v,m_v,late_v):.5f}", flush=True)
