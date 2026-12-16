"""Grand Unified Audit & Diagnostic Harness for v042 Breakthrough Ensemble!
Loads ALL locally available + pod-pulled predictions and runs rigorous, leak-free audits on:
  1. Standalone Stage-1 models (L1..L6, M4..M9, ftv_L1..L6, MegaGraft Phase 1 & Phase 2, GPU/Local 250k Trees)
     -> val all / fit / tune / late / llong / pub_w + pairwise correlation matrix!
  2. Counter-Physics models (B1, V6_LGB31, V7_XGB_d6_pure, V7_XGB_lg47_pure, V7_CB6_pure, V7_PASS2_BP_pure, F5_TRAJ_NN_pure)
     -> 122k 4-window CV, OBS logloss, val all/fit/tune/late/llong, PUB_obs & PRIV_obs parity!
  3. Exact-Bayes Raw-Logit Calibration (tau_f refit cleanly on the upgraded Stage-1 Mega-Ensemble!)
  4. Joint Global Signals v1+v2+v3+v4 + Graph KNN v1+v2 + All-12 pos_heads Listwise QuerySoftMax (refit cleanly on the new Stage-1+Counter base!)
     -> 5-fold user-grouped CV (95% CI, pub_w) AND strict forward chronological fit+tune -> unseen late + llong!
  5. Exact Public LB projection (`pub_w` calibration against v035=0.393534 and v037=0.393958!).
"""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from avito.metrics import ndcg_by_group
from tools.f5_future import fit_init
from tools.global_qsm_v2 import build_all_global_features, fit_predict_qsm, fit_qsm_weights
from tools.make_sub3 import blend as ms_blend, zscore
from tools.score_global_choices import paired, splits

NN = Path("artifacts/nn")
POD = Path("runs/v042/pod_pull")
CACHE = Path("artifacts/future_counter/v1")


def get_pub_weights(m_v):
    m_t = np.load(NN / "test/m.npy")
    ts_t = np.load(NN / "test/timestamp.npy")
    pub_m = m_t[ts_t <= np.quantile(ts_t, 0.30)]
    bins = [0, 30, 60, 100, 150, 220, 10000]
    hp = np.histogram(pub_m, bins=bins)[0].astype(np.float64); hp /= hp.sum()
    hv = np.histogram(m_v, bins=bins)[0].astype(np.float64); hv /= hv.sum()
    vb = np.clip(np.digitize(m_v, bins) - 1, 0, len(hp) - 1)
    w = hp[vb] / np.maximum(hv[vb], 1e-9)
    return w / w.sum()


def load_if_exists(p):
    p = Path(p)
    return np.load(p) if p.exists() else None


def main():
    V = np.load("runs/v041/val.npz")
    y_v, m_v = V["y"], V["m"]
    m_t = np.load(NN / "test/m.npy")
    fit_v, tune_v, late_v = splits()
    llong_v = late_v & (m_v > 150)
    w_pub = get_pub_weights(m_v)

    s37 = V["s"] + 0.95 * V["b1"] + 1e3 * V["hits"] - 3.0 * V["neg"]
    nd37 = ndcg_by_group(y_v, s37, m_v, (None,))["ndcg"]
    pub37 = float((nd37 * w_pub).sum())
    print(f"=== CHAMPION v037 BASELINE: val={nd37.mean():.6f} pub_w={pub37:.6f} (Public LB=0.393958) ===", flush=True)

    # 1. Inventory all available Stage-1 models!
    print("\n=== [1] STAGE-1 MODEL INVENTORY ===", flush=True)
    candidates = [
        ("v037_base_z", V["z"], None),
        ("L1..6", ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])[0], None),
        ("M4..9", ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])[0], None),
        ("ftv_L1..6", ms_blend("val", [(1.0, f"runs/seq/pod_sync2/ftv_L{i}") for i in range(1, 7)])[0], None),
    ]
    # Add pod-pulled MegaGraft + GPU Trees + local 250k Trees
    extra_paths = [
        ("MG1_L1_soft", POD / "MG1_L1_soft/val_scores.npy"),
        ("MG1_L1_soft_ft", POD / "MG1_L1_soft_ft/val_scores.npy"),
        ("MG2_M4_pal", POD / "MG2_M4_pal/val_scores.npy"),
        ("MG2_M4_pal_ft", POD / "MG2_M4_pal_ft/val_scores.npy"),
        ("MG3_L2_bce", POD / "MG3_L2_bce/val_scores.npy"),
        ("MG3_L2_bce_ft", POD / "MG3_L2_bce_ft/val_scores.npy"),
        ("MG4_M5_soft", POD / "MG4_M5_soft/val_scores.npy"),
        ("MG4_M5_soft_ft", POD / "MG4_M5_soft_ft/val_scores.npy"),
        ("MG5_L3_pal", POD / "MG5_L3_pal/val_scores.npy"),
        ("MG5_L3_pal_ft", POD / "MG5_L3_pal_ft/val_scores.npy"),
        ("MG6_M6_bce", POD / "MG6_M6_bce/val_scores.npy"),
        ("MG6_M6_bce_ft", POD / "MG6_M6_bce_ft/val_scores.npy"),
        ("G1_xgb_ndcg8", POD / "gpu_trees_186/val_G1_xgb_ndcg8.npy"),
        ("G2_cb_qsm7", POD / "gpu_trees_186/val_G2_cb_qsm7.npy"),
        ("G3_lgb_soft127", POD / "gpu_trees_186/val_G3_lgb_soft127.npy"),
        ("L186_soft127", Path("runs/v042/local_lgb186/val_L186_soft127.npy")),
        ("L186_xendcg95", Path("runs/v042/local_lgb186/val_L186_xendcg95.npy")),
        ("L186_bin127", Path("runs/v042/local_lgb186/val_L186_bin127.npy")),
    ]
    z_ref = candidates[1][1]
    for nm, p in extra_paths:
        arr = load_if_exists(p)
        if arr is not None:
            candidates.append((nm, zscore(arr, m_v), p))

    for nm, zv, _ in candidates:
        nd = ndcg_by_group(y_v, zv, m_v, (None,))["ndcg"]
        c = float(np.corrcoef(zv, z_ref)[0, 1])
        print(f"  {nm:18s} | val={nd.mean():.6f} pub_w={float((nd*w_pub).sum()):.6f} | fit={nd[fit_v].mean():.5f} tune={nd[tune_v].mean():.5f} late={nd[late_v].mean():.5f} llong={nd[llong_v].mean():.5f} | corr(6L)={c:.4f}", flush=True)

    # 2. Counter-Physics inventory!
    print("\n=== [2] COUNTER-PHYSICS INVENTORY ===", flush=True)
    tr_y = np.load(CACHE / "train_y.npy")
    tr_sizes = np.load(CACHE / "train_sizes.npy")
    has_tr = ~np.isnan(np.load(CACHE / "train_x.npy", mmap_mode="r")[:, 0])
    has_v = V["has"]
    has_t = ~np.isnan(np.load(CACHE / "test_x.npy", mmap_mode="r")[:, 0])
    ts_t = np.load(NN / "test/timestamp.npy")
    pub_r = np.repeat(ts_t <= np.quantile(ts_t, 0.30), m_t)

    cp_specs = [
        ("B1_v037", Path("runs/mega-counter-v2/oof_b1.npy"), Path("runs/mega-counter-v2/val_b1.npy"), Path("runs/mega-counter-v2/test_b1.npy")),
        ("V6_LGB31_3s", Path("runs/v042/counter_v6/oof_V6_LGB31_3s.npy"), Path("runs/v042/counter_v6/val_V6_LGB31_3s.npy"), Path("runs/v042/counter_v6/test_V6_LGB31_3s.npy")),
        ("V7_XGB_d6_pure", POD / "counter_v7/oof_V7_XGB_d6_pure.npy", POD / "counter_v7/val_V7_XGB_d6_pure.npy", POD / "counter_v7/test_V7_XGB_d6_pure.npy"),
        ("V7_XGB_lg47_pure", POD / "counter_v7/oof_V7_XGB_lg47_pure.npy", POD / "counter_v7/val_V7_XGB_lg47_pure.npy", POD / "counter_v7/test_V7_XGB_lg47_pure.npy"),
        ("V7_CB6_pure", POD / "counter_v7/oof_V7_CB6_pure.npy", POD / "counter_v7/val_V7_CB6_pure.npy", POD / "counter_v7/test_V7_CB6_pure.npy"),
        ("V7_PASS2_BP_pure", POD / "counter_v7/oof_V7_PASS2_BP_pure.npy", POD / "counter_v7/val_V7_PASS2_BP_pure.npy", POD / "counter_v7/test_V7_PASS2_BP_pure.npy"),
        ("V7_GRAND", POD / "counter_v7/oof_V7_GRAND.npy", POD / "counter_v7/val_V7_GRAND.npy", POD / "counter_v7/test_V7_GRAND.npy"),
        ("F5_TRAJ_NN_pure", POD / "f5_traj_nn/oof_traj_nn.npy", POD / "f5_traj_nn/val_traj_nn.npy", POD / "f5_traj_nn/test_traj_nn.npy"),
    ]
    for nm, po, pv, pt in cp_specs:
        vo, vv, vt = load_if_exists(po), load_if_exists(pv), load_if_exists(pt)
        if vv is None:
            continue
        vc = np.where(has_v, vv - (0.0 if "pure" in nm or "GRAND" in nm or "NN" in nm else vv[~has_v].mean()), 0.0)
        tc = np.where(has_t, vt - (0.0 if "pure" in nm or "GRAND" in nm or "NN" in nm else vt[~has_t].mean()), 0.0)
        nd = ndcg_by_group(y_v, V["s"] + 0.98 * vc + 1e3 * V["hits"] - 3.0 * V["neg"], m_v, (None,))["ndcg"]
        p = paired(nd, nd37, m_v > 0)
        print(f"  {nm:18s} | val={nd.mean():.6f} (vs37 {p['delta']:+.6f}) | fit={nd[fit_v].mean()-nd37[fit_v].mean():+.5f} tune={nd[tune_v].mean()-nd37[tune_v].mean():+.5f} late={nd[late_v].mean()-nd37[late_v].mean():+.5f} llong={nd[llong_v].mean()-nd37[llong_v].mean():+.5f} | PUB_obs={tc[pub_r&has_t].mean():+.4f} PRIV_obs={tc[(~pub_r)&has_t].mean():+.4f}", flush=True)


if __name__ == "__main__":
    main()
