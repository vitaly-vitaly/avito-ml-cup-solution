"""Reproducible Builder & Full Multi-Metric Verification for Submission v044b (Wave 2 Breakthrough + All 4 v044a Fixes!):
Major Verified Upgrades over v044a (0.396334 Public LB):
  1. 4-Model Multi-Architecture Zero-Val-Label Next-Gen Stage-1 Ensemble (+0.0029 over 6L+6M, -0.010+ QSM!):
       - LM + FT533v2 (24 models: 6L + 6M + 12 pure-randomized FT533v2)
       - MR2_MegaV2 (6.75M, G16, 0.39733 single model!) + MR3_MegaV2_d384 (9.51M, G16, 0.39543)
       - DIR1_DeepInt (8.39M, ZERO g16, 0.951 corr!)
       - DIR2_DeepInt_G16 (10.08M, 12-Caps ComiRec + Periodic + Conv1D+BiGRU + Edge-MLP SwiGLU + G16:
           NEW ALL-TIME SINGLE-MODEL RECORD: 0.397203 NDCG / QSM_all=3.72255 / QSM_late=3.71869!!)
  2. Fixes ALL 4 Post-Mortem Gaps from v044a (strictly verified forward fit+tune -> late!):
       - Restores fresh-centered PathB 292k residuals: frcen(R292v2) + frcen(TSG_6L6M) alongside frcen(R292v1) + frcen(TSG_self)
       - Restores val-adapted Stage-2 Nonlinear Trees (CB_v4_QSM d5/d6 + CB_v1 + XGB_v4/v1)
       - Adds the 10 newly-discovered 100%-parity (pub/val_L std = 0.997..1.005!) category/recency/density features
         from artifacts/intent into regularized Linear QuerySoftMax (reg=4500/6000) -> -0.00113 fwdQSM_L, -0.00135 QSM_ll!
       - Fixes v044a's 27% cp5 over-weighting via forward-fit QuerySoftMax calibration (cp5 ~ 0.78 vs v044a's 0.90)
  3. Zero-Drift 5-Paradigm Centered Counter-Physics (5P_CEN: PUB_obs=+0.0000) + Cross-Fitted LUPI_3ens
  4. Calibrated val->test ItemEB (prior=0.40, alpha=0.35, exact v044b OOF prior) + later_feed (+1e3) + repeat_neg (-3.0) + ordinal float32!
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.submission import validate_submission
from avito.train import load_cache
from tools.f5_future import fit_init
from tools.global_qsm_v2 import build_all_global_features, fit_predict_qsm
from tools.make_sub3 import blend as ms_blend, zscore
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import same_user_repeat_neg_mask
from tools.make_sub_v037 import raw_ens_stats
from tools.make_sub_v043 import cv_user_qsm, fc, fit_qsm_w, get_pub_weights
from tools.score_global_choices import paired
from tools.train_valstack_v044 import map_to_flat

NN = Path("artifacts/nn")
DATA = Path("data/competition")
CACHE = Path("artifacts/future_counter/v1")
PULL = Path("runs/v042/pod_pull")
D44 = Path("/data/avito_v044")
V7, V8, FJ, R1, R2, TSG, REB, LUPI, NL1, NL4 = [
    PULL / x
    for x in (
        "counter_v7", "counter_v8_533k", "f5_traj_nn", "rankers_292k_graph",
        "rankers_292k_v2", "topset_graft", "resid_eb_533k", "lupi_v043",
        "nonlinear_qsm_gpu", "nonlinear_qsm_v4_gpu",
    )
]

INTENT_10 = [
    "set_top3_cosine", "f3_category_percentile", "f1_category_percentile", "f5_category_percentile",
    "feed_category_fraction", "history_category_recency", "history_category_decay",
    "history_category_fraction_32", "history_cosine_last", "nearest_history_recency",
]


def frcen(x, fresh_mask):
    y = x.astype(np.float64).copy()
    y[fresh_mask] -= y[fresh_mask].mean()
    y[~fresh_mask] -= y[~fresh_mask].mean()
    return y


def main():
    m_v, y_v = np.load(NN / "val/m.npy"), np.load(NN / "val/target.npy")
    m_t = np.load(NN / "test/m.npy")
    ts_t = np.load(NN / "test/timestamp.npy")
    pub_r = np.repeat(ts_t <= np.quantile(ts_t, 0.30), m_t)
    fr_v = np.load(NN / "val/st_ic.npy") == 0
    fr_t = np.load(NN / "test/st_ic.npy") == 0
    fit_v, tune_v, late_v = val_splits()
    ll_v = late_v & (m_v > 150)
    r_la = np.repeat(late_v, m_v)
    w_pub = get_pub_weights(m_v, m_t)

    # 1. Stage-1 Calibrated Old (carries VS_stack + ftv_L Sep 20-24 recency!) + Wave 2 4-Model Next-Gen Ensemble!
    v023_zv, v023_zt = np.load(CACHE / "val_z.npy"), np.load(CACHE / "test_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    L_zt, _ = ms_blend("test", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zt, _ = ms_blend("test", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    bz0_v, bz0_t = v023_zv + 0.075 * (M_zv - L_zv), v023_zt + 0.075 * (M_zt - L_zt)

    mu_rv, sd_rv = raw_ens_stats("val", m_v)
    mu_rt, sd_rt = raw_ens_stats("test", m_t)
    Xv_c = np.column_stack([bz0_v * sd_rv, mu_rv, np.ones(len(y_v))])
    rc = minimize(lambda w: np.mean(np.logaddexp(0.0, Xv_c @ w) - y_v * (Xv_c @ w)), [1.0, 1.0, 0.0], method="BFGS").x
    tg, _ = fit_init(bz0_v, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))
    s1_old_v = (0.25 * tg + 0.75 * (rc[0] * sd_rv)) * bz0_v
    s1_old_t = (0.25 * tg + 0.75 * (rc[0] * sd_rt)) * bz0_t

    sL_v = np.mean([np.load(f"runs/seq/pod_sync2/L{i}/val_scores.npy").astype(np.float64) for i in range(1, 7)], axis=0)
    sM_v = np.mean([np.load(f"runs/takeover/2026-11-17/remote4090/M{i}/val_scores.npy").astype(np.float64) for i in range(4, 10)], axis=0)
    sL_t = np.mean([np.load(f"runs/seq/pod_sync2/L{i}/test_scores.npy").astype(np.float64) for i in range(1, 7)], axis=0)
    sM_t = np.mean([np.load(f"runs/takeover/2026-11-17/remote4090/M{i}/test_scores.npy").astype(np.float64) for i in range(4, 10)], axis=0)
    ftL_v = np.mean([np.load(D44 / f"ft533_v2/L{i}/val_scores.npy").astype(np.float64) for i in range(1, 7)], axis=0)
    ftM_v = np.mean([np.load(D44 / f"ft533_v2/M{i}/val_scores.npy").astype(np.float64) for i in range(4, 10)], axis=0)
    ftL_t = np.mean([np.load(D44 / f"ft533_v2/L{i}/test_scores.npy").astype(np.float64) for i in range(1, 7)], axis=0)
    ftM_t = np.mean([np.load(D44 / f"ft533_v2/M{i}/test_scores.npy").astype(np.float64) for i in range(4, 10)], axis=0)

    mr2_v = np.load(D44 / "MR2_MegaV2/val_scores.npy").astype(np.float64)
    mr2_t = np.load(D44 / "MR2_MegaV2/test_scores.npy").astype(np.float64)
    mr3_v = 0.50 * np.load(D44 / "MR3_MegaV2_d384/val_scores.npy").astype(np.float64) + 0.50 * np.load(D44 / "MR3_MegaV2_d384/val_scores_qsm.npy").astype(np.float64)
    mr3_t = 0.50 * np.load(D44 / "MR3_MegaV2_d384/test_scores.npy").astype(np.float64) + 0.50 * np.load(D44 / "MR3_MegaV2_d384/test_scores_qsm.npy").astype(np.float64)
    dir1_v = 0.50 * np.load(D44 / "DIR1_DeepInt/val_scores.npy").astype(np.float64) + 0.50 * np.load(D44 / "DIR1_DeepInt/val_scores_qsm.npy").astype(np.float64)
    dir1_t = 0.50 * np.load(D44 / "DIR1_DeepInt/test_scores.npy").astype(np.float64) + 0.50 * np.load(D44 / "DIR1_DeepInt/test_scores_qsm.npy").astype(np.float64)
    dir2_v = 0.45 * np.load(D44 / "DIR2_DeepInt_G16/val_scores.npy").astype(np.float64) + 0.55 * np.load(D44 / "DIR2_DeepInt_G16/val_scores_qsm.npy").astype(np.float64)
    dir2_t = 0.45 * np.load(D44 / "DIR2_DeepInt_G16/test_scores.npy").astype(np.float64) + 0.55 * np.load(D44 / "DIR2_DeepInt_G16/test_scores_qsm.npy").astype(np.float64)

    s_lm_v = 0.55 * (0.55 * sL_v + 0.45 * sM_v) + 0.45 * (0.55 * ftL_v + 0.45 * ftM_v)
    s_lm_t = 0.55 * (0.55 * sL_t + 0.45 * sM_t) + 0.45 * (0.55 * ftL_t + 0.45 * ftM_t)
    # Wave-2 Pure Zero-Val-Label 3-Paradigm Stage-1 (LM_FT 26%, MR2 20%, MR3 10%, DIR1 14%, DIR2 30%)!
    s_ng_v = 0.26 * s_lm_v + 0.20 * mr2_v + 0.10 * mr3_v + 0.14 * dir1_v + 0.30 * dir2_v
    s_ng_t = 0.26 * s_lm_t + 0.20 * mr2_t + 0.10 * mr3_t + 0.14 * dir1_t + 0.30 * dir2_t

    nd_ng = ndcg_by_group(y_v, s_ng_v, m_v, (None,))["ndcg"]
    print(
        f"Stage-1 Wave-2 Pure Neural: all={nd_ng.mean():.6f} late={nd_ng[late_v].mean():.5f} ll={nd_ng[ll_v].mean():.5f} "
        f"| QSM all={qsm_loss_np(s_ng_v, y_v, m_v, m_v>0):.5f} late={qsm_loss_np(s_ng_v, y_v, m_v, late_v):.5f}",
        flush=True,
    )
    print(
        f"Parity v/t | MR2={mr2_v.std():.3f}/{mr2_t.std():.3f} ({100*mr2_t.std()/mr2_v.std():.1f}%) "
        f"| MR3={mr3_v.std():.3f}/{mr3_t.std():.3f} ({100*mr3_t.std()/mr3_v.std():.1f}%) "
        f"| DIR1={dir1_v.std():.3f}/{dir1_t.std():.3f} ({100*dir1_t.std()/dir1_v.std():.1f}%) "
        f"| DIR2={dir2_v.std():.3f}/{dir2_t.std():.3f} ({100*dir2_t.std()/dir2_v.std():.1f}%)",
        flush=True,
    )

    # 2. Zero-Drift 5-Paradigm Centered Counter-Physics (5P_CEN)
    has_tr = ~np.isnan(np.load(CACHE / "train_x.npy", mmap_mode="r")[:, 0])
    has_v = ~np.isnan(np.load(CACHE / "val_x.npy", mmap_mode="r")[:, 0])
    has_t = ~np.isnan(np.load(CACHE / "test_x.npy", mmap_mode="r")[:, 0])
    oof_cb6 = np.load(V7 / "oof_V7_CB6_pure.npy")
    oof_b1 = np.load("runs/mega-counter-v2/oof_b1.npy")
    cb_bias = float(oof_cb6[has_tr].mean() - (oof_b1[has_tr].mean() - oof_b1[~has_tr].mean()))

    def load_cp(vp, tp, center=False, bias=0.0):
        v, t = np.load(vp).astype(np.float64), np.load(tp).astype(np.float64)
        return (
            np.where(has_v, v - (v[~has_v].mean() if center else bias), 0.0),
            np.where(has_t, t - (t[~has_t].mean() if center else bias), 0.0),
        )

    cp_parts = [
        (0.14, load_cp("runs/mega-counter-v2/val_b1.npy", "runs/mega-counter-v2/test_b1.npy", True)),
        (0.14, load_cp("runs/v042/counter_v6/val_V6_LGB31_3s.npy", "runs/v042/counter_v6/test_V6_LGB31_3s.npy", True)),
        (0.14, load_cp(V7 / "val_V7_XGB_d6_pure.npy", V7 / "test_V7_XGB_d6_pure.npy")),
        (0.12, load_cp(V7 / "val_V7_XGB_lg47_pure.npy", V7 / "test_V7_XGB_lg47_pure.npy")),
        (0.06, load_cp(V7 / "val_V7_CB6_pure.npy", V7 / "test_V7_CB6_pure.npy", False, cb_bias)),
        (0.06, load_cp(FJ / "val_traj_nn.npy", FJ / "test_traj_nn.npy")),
        (0.16, load_cp(V8 / "val_V8_533k_XGB_d6.npy", V8 / "test_V8_533k_XGB_d6.npy")),
        (0.11, load_cp(V8 / "val_V8_533k_XGB_lg63.npy", V8 / "test_V8_533k_XGB_lg63.npy")),
        (0.07, load_cp(V8 / "val_V8_533k_CB7.npy", V8 / "test_V8_533k_CB7.npy", False, cb_bias)),
    ]
    cp5_v = sum(w * p[0] for w, p in cp_parts)
    cp5_t = sum(w * p[1] for w, p in cp_parts)

    # 3. Fresh-Centered Zero-Lag-Bias 292k Multi-Paradigm Residuals (BOTH v1 & v2 + BOTH TSG_self & TSG_6L6M!) + LUPI_3ens!
    r1_cb_v = frcen(0.50 * np.load(R1 / "val_R292_CB_QSM_d6.npy") + 0.50 * np.load(R1 / "val_R292_CB_QSM_d7.npy"), fr_v)
    r1_cb_t = frcen(0.50 * np.load(R1 / "test_R292_CB_QSM_d6.npy") + 0.50 * np.load(R1 / "test_R292_CB_QSM_d7.npy"), fr_t)
    r1_xg_v = frcen(0.42 * np.load(R1 / "val_R292_XGB_BCE_d6.npy") + 0.58 * np.load(R1 / "val_R292_XGB_LG63.npy"), fr_v)
    r1_xg_t = frcen(0.42 * np.load(R1 / "test_R292_XGB_BCE_d6.npy") + 0.58 * np.load(R1 / "test_R292_XGB_LG63.npy"), fr_t)
    v2_keys = ["R292v2_XGB_BCE_d7", "R292v2_XGB_BCE_d8", "R292v2_XGB_LG63", "R292v2_CB_QSM_d7"]
    r2_v = frcen(np.mean([np.load(R2 / f"val_{k}.npy").astype(np.float64) for k in v2_keys], axis=0), fr_v)
    r2_t = frcen(np.mean([np.load(R2 / f"test_{k}.npy").astype(np.float64) for k in v2_keys], axis=0), fr_t)

    tsg_s_v = frcen(0.37 * np.load(TSG / "TSG1_L1_self/val_delta.npy") + 0.30 * np.load(TSG / "TSG2_M4_self/val_delta.npy") + 0.33 * np.load(TSG / "TSG5_L3_self/val_delta.npy"), fr_v)
    tsg_s_t = frcen(0.37 * np.load(TSG / "TSG1_L1_self/test_delta.npy") + 0.30 * np.load(TSG / "TSG2_M4_self/test_delta.npy") + 0.33 * np.load(TSG / "TSG5_L3_self/test_delta.npy"), fr_t)
    tsg_e_v = frcen(0.35 * np.load(TSG / "TSG3_L1_6L6M/val_delta.npy") + 0.15 * np.load(TSG / "TSG4_M4_6L6M/val_delta.npy") + 0.25 * np.load(TSG / "TSG6_L2_6L6M/val_delta.npy") + 0.25 * np.load(TSG / "TSG7_M5_6L6M/val_delta.npy"), fr_v)
    tsg_e_t = frcen(0.35 * np.load(TSG / "TSG3_L1_6L6M/test_delta.npy") + 0.15 * np.load(TSG / "TSG4_M4_6L6M/test_delta.npy") + 0.25 * np.load(TSG / "TSG6_L2_6L6M/test_delta.npy") + 0.25 * np.load(TSG / "TSG7_M5_6L6M/test_delta.npy"), fr_t)

    lupi_pairs = [("LUPI_L2", "runs/seq/pod_sync2/L2"), ("LUPI_L3", "runs/seq/pod_sync2/L3"), ("LUPI_M4", "runs/takeover/2026-11-17/remote4090/M4")]
    lupi_dz_v = np.mean([zscore(np.load(LUPI / n / "val_scores.npy").astype(np.float64), m_v) - zscore(np.load(f"{o}/val_scores.npy").astype(np.float64), m_v) for n, o in lupi_pairs], axis=0)
    lupi_dz_t = np.mean([zscore(np.load(LUPI / n / "test_scores.npy").astype(np.float64), m_t) - zscore(np.load(f"{o}/test_scores.npy").astype(np.float64), m_t) for n, o in lupi_pairs], axis=0)

    hits_v, _, _ = fixed_hits("val")
    hits_t, _, _ = fixed_hits("test")
    neg_v = same_user_repeat_neg_mask("val")
    neg_t = same_user_repeat_neg_mask("test").copy()
    val_iid, test_iid = np.load(NN / "val/item_id.npy"), np.load(NN / "test/item_id.npy")
    val_uid_r = np.repeat(np.load(NN / "val/user_id.npy"), m_v)
    test_uid_r = np.repeat(np.load(NN / "test/user_id.npy"), m_t)
    df_vu0 = pl.DataFrame({"u": val_uid_r, "i": val_iid, "y": y_v}).filter(pl.col("u") > 0).group_by(["u", "i"]).agg(pl.col("y").max().alias("vy")).filter(pl.col("vy") == 0)
    vt_rep = pl.DataFrame({"row": np.arange(len(test_iid), dtype=np.int32), "u": test_uid_r, "i": test_iid}).filter(pl.col("u") > 0).join(df_vu0, on=["u", "i"], how="inner")
    neg_t[vt_rep["row"].to_numpy()] = True

    # Forward-calibrated base (fixes v044a's cp5 over-weighting + restores frcen R292v2 & TSG_6L6M!)
    base_v_clean = (
        0.34 * s1_old_v + 0.72 * s_ng_v
        + 0.18 * r1_cb_v + 0.34 * r1_xg_v + 0.20 * r2_v
        + 0.20 * tsg_s_v + 0.16 * tsg_e_v
        + 0.18 * lupi_dz_v + 0.80 * cp5_v
    )
    base_t_clean = (
        0.34 * s1_old_t + 0.72 * s_ng_t
        + 0.18 * r1_cb_t + 0.34 * r1_xg_t + 0.20 * r2_t
        + 0.20 * tsg_s_t + 0.16 * tsg_e_t
        + 0.18 * lupi_dz_t + 0.80 * cp5_t
    )
    base_v_eval = base_v_clean + 1e3 * hits_v - 3.0 * neg_v
    base_t_eval = base_t_clean + 1e3 * hits_t - 3.0 * neg_t

    # 4. Stage-2 Zero-Drift 3-Family Residual Stack (Linear Multi-Head QSM + 10 Zero-Drift Intent Cols + CB_QSM + XGB!)
    blocks = build_all_global_features()
    evn = json.loads(Path("runs/v042/item_evtype_584m/feature_names.json").read_text())
    Ev, Et = np.load("runs/v042/item_evtype_584m/val_evtype.npy").astype(np.float64), np.load("runs/v042/item_evtype_584m/test_evtype.npy").astype(np.float64)
    keep_ev = ["ev_rat_t3", "ev_rat_t7", "ev_log_s2", "ev_rat_s2", "ev_log_s3", "ev_rat_s3", "ev_log_s9", "ev_rat_s9", "ev_log_s12", "ev_rat_s12"]
    ev_v = np.column_stack([np.clip(zscore(Ev[:, evn.index(k)], m_v), -4, 4) for k in keep_ev]).astype(np.float32)
    ev_t = np.column_stack([np.clip(zscore(Et[:, evn.index(k)], m_t), -4, 4) for k in keep_ev]).astype(np.float32)
    tn = json.loads(Path("runs/v042/semantic_twin/feature_names.json").read_text())
    Tv, Tt = np.load("runs/v042/semantic_twin/val_semantic_twin.npy").astype(np.float64), np.load("runs/v042/semantic_twin/test_semantic_twin.npy").astype(np.float64)
    keep_tw = ["twin_max_cos", "twin_top5_cos", "twin_cnt_085", "twin_cos_udiff", "twin_cos_hdiff", "twin_f1_resid", "twin_f5_resid", "twin_s9_rate", "twin_s12_rate"]
    tw_v = np.column_stack([np.clip(zscore(Tv[:, tn.index(k)], m_v), -4, 4) for k in keep_tw]).astype(np.float32)
    tw_t = np.column_stack([np.clip(zscore(Tt[:, tn.index(k)], m_t), -4, 4) for k in keep_tw]).astype(np.float32)
    K4v_r, K4t_r = np.load("runs/v042/graph_knn_v4/val_graph_knn_v4.npy").astype(np.float64), np.load("runs/v042/graph_knn_v4/test_graph_knn_v4.npy").astype(np.float64)
    nk4 = json.loads(Path("runs/v042/graph_knn_v4/feature_names.json").read_text())
    k4_keep = ["g4_rp3_b75_log", "g4_rp3_b90_log", "g4_rp3_pow135_b75", "g4_rec_rp3_b75", "g4_s2_rp3_log", "g4_tx2tx_rp3_log", "g4_clk_rp3_b75", "g4_rp3_hist_m_imp", "g4_samecat_rp3_rec"]
    K4v = np.column_stack([np.clip(K4v_r[:, nk4.index(k)] / (float(np.std(K4v_r[:, nk4.index(k)])) + 1e-6), -6, 6).astype(np.float32) for k in k4_keep])
    K4t = np.column_stack([np.clip(K4t_r[:, nk4.index(k)] / (float(np.std(K4v_r[:, nk4.index(k)])) + 1e-6), -6, 6).astype(np.float32) for k in k4_keep])
    dv_cl, dt_cl = pl.read_parquet("artifacts/covis/cl_val.parquet"), pl.read_parquet("artifacts/covis/cl_test.parquet")
    c4v = np.column_stack([np.clip(zscore(np.nan_to_num(dv_cl[c].to_numpy().astype(np.float64)), m_v), -4, 4) for c in ["cl_pop", "cl_ctr", "cl_imp", "cl_same32"]]).astype(np.float32)
    c4t = np.column_stack([np.clip(zscore(np.nan_to_num(dt_cl[c].to_numpy().astype(np.float64)), m_t), -4, 4) for c in ["cl_pop", "cl_ctr", "cl_imp", "cl_same32"]]).astype(np.float32)
    rn = json.loads((REB / "feature_names.json").read_text())
    Rv, Rt = np.load(REB / "val_resid_eb_533k.npy").astype(np.float64), np.load(REB / "test_resid_eb_533k.npy").astype(np.float64)
    r7_cols = ["reb_twin_pmean", "reb_twin_max_cos", "reb_twin_a8", "reb_cat_f12", "reb_cat_f5", "reb_cl8k_a10", "reb_cl8k_same32"]
    r7v = np.column_stack([np.clip(zscore(Rv[:, rn.index(c)], m_v), -4, 4) for c in r7_cols]).astype(np.float32)
    r7t = np.column_stack([np.clip(zscore(Rt[:, rn.index(c)], m_t), -4, 4) for c in r7_cols]).astype(np.float32)

    # 10 verified 100%-parity (0.997..1.005) intent category/recency/density features!
    fv_i = load_cache(Path("artifacts/intent/val"), ["feed_id", "item_id", *INTENT_10])
    ft_i = load_cache(Path("artifacts/intent/test"), ["feed_id", "item_id", *INTENT_10])
    vflat = pl.DataFrame({"feed_id": np.repeat(np.load(NN / "val/feed_id.npy"), m_v).astype(np.int32), "item_id": val_iid.astype(np.int32)})
    tflat = pl.DataFrame({"feed_id": np.repeat(np.load(NN / "test/feed_id.npy"), m_t).astype(np.int32), "item_id": test_iid.astype(np.int32)})
    i10_v = np.column_stack([np.clip(zscore(np.nan_to_num(map_to_flat(fv_i.select(["feed_id", "item_id"]), vflat, fv_i[c].to_numpy())), m_v), -4, 4).astype(np.float32) for c in INTENT_10])
    i10_t = np.column_stack([np.clip(zscore(np.nan_to_num(map_to_flat(ft_i.select(["feed_id", "item_id"]), tflat, ft_i[c].to_numpy())), m_t), -4, 4).astype(np.float32) for c in INTENT_10])

    XQv = np.hstack([blocks["v123"][0], blocks["v4"][0], K4v, ev_v, tw_v, c4v, r7v, i10_v])
    XQt = np.hstack([blocks["v123"][1], blocks["v4"][1], K4t, ev_t, tw_t, c4t, r7t, i10_t])
    o1, t1 = cv_user_qsm(base_v_eval, XQv, XQt, y_v, m_v, reg=4500.0)
    o2, t2 = cv_user_qsm(base_v_eval, XQv, XQt, y_v, m_v, reg=6000.0)
    wf1 = fit_qsm_w(base_v_eval, XQv, y_v, m_v, fit_v | tune_v, reg=4500.0)
    wf2 = fit_qsm_w(base_v_eval, XQv, y_v, m_v, fit_v | tune_v, reg=6000.0)
    lin_o = fc(0.55 * o1 + 0.45 * o2, m_v)
    lin_t = fc(0.55 * t1 + 0.45 * t2, m_t)
    lin_f = fc(0.55 * (XQv @ wf1) + 0.45 * (XQv @ wf2), m_v)

    # Restore zero-drift Stage-2 nonlinear trees (CB_QSM + XGB)!
    def lnl(pdir, tag):
        o = fc(np.load(pdir / f"val_{tag}.npy").astype(np.float64), m_v)
        t = fc(np.load(pdir / f"test_{tag}.npy").astype(np.float64), m_t)
        f = np.zeros_like(o)
        f[r_la] = fc(np.load(pdir / f"fwdlate_{tag}.npy").astype(np.float64), m_v[late_v])
        return o, t, f

    cb_parts = [(0.42, lnl(NL4, "CB_v4_QSM_d5")), (0.23, lnl(NL4, "CB_v4_QSM_d6")), (0.12, lnl(NL1, "GPU_CB_QSM_d4")), (0.10, lnl(NL1, "GPU_CB_QSM_d5")), (0.13, lnl(NL1, "GPU_CB_QSM_d6"))]
    cb_o, cb_t, cb_f = [sum(w * p[i] for w, p in cb_parts) for i in range(3)]
    xg_parts = [(0.28, lnl(NL4, "XGB_v4_BCE_d4")), (0.28, lnl(NL4, "XGB_v4_LG23")), (0.16, lnl(NL1, "GPU_XGB_BCE_d4")), (0.12, lnl(NL1, "GPU_XGB_BCE_d5")), (0.16, lnl(NL1, "GPU_XGB_LG23"))]
    xg_o, xg_t, xg_f = [sum(w * p[i] for w, p in xg_parts) for i in range(3)]

    s2_o = 0.88 * lin_o + 0.22 * cb_o + 0.06 * xg_o
    s2_t = 0.88 * lin_t + 0.22 * cb_t + 0.06 * xg_t
    s2_f = 0.88 * lin_f + 0.22 * cb_f + 0.06 * xg_f

    val_clean = base_v_clean + s2_o
    val_eval = base_v_eval + s2_o
    fwd_clean = base_v_clean + s2_f
    fwd_eval = base_v_eval + s2_f

    # Compare apples-to-apples against v037, v042a, and v044a!
    s37_c = s1_old_v + 0.95 * cp_parts[0][1][0]
    nd37 = ndcg_by_group(y_v, s37_c + 1e3 * hits_v - 3.0 * neg_v, m_v, (None,))["ndcg"]
    nd_final = ndcg_by_group(y_v, val_eval, m_v, (None, 1))
    nd_fwd = ndcg_by_group(y_v, fwd_eval, m_v, (None, 1))
    pub_final = float((nd_final["ndcg"] * w_pub).sum())
    p37 = paired(nd_final["ndcg"], nd37, m_v > 0)

    qa, qf, qt, ql, qll = [qsm_loss_np(val_clean, y_v, m_v, mk) for mk in (m_v > 0, fit_v, tune_v, late_v, ll_v)]
    qfl = qsm_loss_np(fwd_clean, y_v, m_v, late_v)
    print("\n================ V044B WAVE-2 GRAND ENSEMBLE FULL VERIFICATION AUDIT ================", flush=True)
    print(f"  v044b | QSM all={qa:.5f} fit={qf:.5f} tune={qt:.5f} late={ql:.5f} fwdL={qfl:.5f} ll={qll:.5f}", flush=True)
    print(
        f"  v044b | val={nd_final['ndcg'].mean():.6f} pub_w={pub_final:.6f} fit={nd_final['ndcg'][fit_v].mean():.5f} "
        f"tune={nd_final['ndcg'][tune_v].mean():.5f} late={nd_final['ndcg'][late_v].mean():.5f} "
        f"FWD->L={nd_fwd['ndcg'][late_v].mean():.5f} @1_FL={nd_fwd['ndcg_at_1'][late_v].mean():.5f} ll={nd_final['ndcg'][ll_v].mean():.5f}",
        flush=True,
    )
    print(f"  vs v037  : dNDCG={p37['delta']:+.6f} CI95[{p37['cluster_ci95'][0]:+.5f},{p37['cluster_ci95'][1]:+.5f}]", flush=True)
    print(
        f"  Parity   : Stage-2 std v/t={s2_o.std():.4f}/{s2_t.std():.4f} ({100*s2_t.std()/s2_o.std():.1f}%) "
        f"| Counter PUB_obs={cp5_t[pub_r&has_t].mean():+.4f} PRIV_obs={cp5_t[(~pub_r)&has_t].mean():+.4f}",
        flush=True,
    )

    # 5. Calibrated val->test ItemEB (prior=0.40, alpha=0.35, exact v044b OOF prior!)
    cal_full = minimize(
        lambda w: np.mean(np.logaddexp(0.0, w[0] * val_clean + w[1] * mu_rv + w[2]) - y_v * (w[0] * val_clean + w[1] * mu_rv + w[2])),
        [1.0, 0.5, -3.5], method="BFGS",
    ).x
    p_val_prior = expit(np.clip(cal_full[0] * val_clean + cal_full[1] * mu_rv + cal_full[2], -20.0, 20.0))
    agg_val = pl.DataFrame({"item_id": val_iid, "y": y_v.astype(np.float64), "p": p_val_prior}).group_by("item_id").agg([
        pl.len().alias("cnt"), pl.col("y").sum().alias("pos"), pl.col("p").sum().alias("exp_pos"),
    ])
    tj = pl.DataFrame({"row": np.arange(len(test_iid), dtype=np.int32), "item_id": test_iid}).join(agg_val, on="item_id", how="left").fill_null(0.0).sort("row")
    eb_test = np.where(tj["cnt"].to_numpy() > 0, np.log((tj["pos"].to_numpy() + 0.40) / (tj["exp_pos"].to_numpy() + 0.40)), 0.0)

    test_raw = base_t_eval + s2_t + 0.35 * eb_test
    assert np.isfinite(test_raw).all(), "Non-finite values in test_raw!"

    out_path = Path("runs/submissions/v044b_wave2_dir2_mr3_intent10_fulls2_5pcen.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pl.DataFrame({"feed_id": np.repeat(np.load(NN / "test/feed_id.npy"), m_t), "item_id": test_iid, "raw": test_raw})
    frame = frame.group_by(["feed_id", "item_id"], maintain_order=True).agg(pl.col("raw").max())
    sub = frame.with_columns(
        score=(pl.col("raw").rank("ordinal").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32)
    ).select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), "score")
    check = validate_submission(sub, DATA / "sample_submission.parquet")
    sub.write_parquet(out_path, compression="zstd")
    h = hashlib.sha256(out_path.read_bytes()).hexdigest()

    for ref_name, ref_p in [
        ("v044a (0.396334 LB)", Path("runs/submissions/v044a_wave1_mr2_dir1_ft533v2_frcen_5pcen.parquet")),
        ("v043  (0.396036 LB)", Path("runs/submissions/v043_grand_8paradigm_two_pathway_r292_tsg_lupi_5pcen.parquet")),
    ]:
        if ref_p.exists():
            ref = pl.read_parquet(ref_p)
            j = sub.join(ref, on=["feed_id", "item_id"], suffix="_ref")
            c = float(np.corrcoef(j["score"].to_numpy(), j["score_ref"].to_numpy())[0, 1])
            top1_match = float(
                j.group_by("feed_id").agg([
                    pl.col("item_id").sort_by("score").last().alias("i1"),
                    pl.col("item_id").sort_by("score_ref").last().alias("i2"),
                ]).select((pl.col("i1") == pl.col("i2")).mean()).item()
            )
            print(f"  vs {ref_name:20s}: rank_corr={c:.5f} | top1_agreement={100*top1_match:.2f}%", flush=True)

    print(f"\nVALIDATED SUBMISSION SAVED: {out_path}\nSHA256={h}\ncheck={check}", flush=True)


if __name__ == "__main__":
    main()
