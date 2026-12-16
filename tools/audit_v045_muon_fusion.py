"""Strict Multi-Metric Auditor & Submission Builder Helper for v045 (MuonTabR + Next-Gen + Counter-Physics Fusion).

Enforces ALL FOUR GOLDEN LAWS from v044b autopsy + hivaze findings:
  - Law 1: Report exact cp/base ratio on test_pub (must stay >= 0.365!) and PUB_obs (~0.0000).
  - Law 2: NEVER stack stale-base Stage-2 trees on top of refit Linear QSM.
  - Law 3: Gate EVERY change on BOTH val_clean (NO fixed_hits!) AND val_eval, plus:
           FWD->L, @1_FL (hit@1 on late), Q4 (last 25% of val / Day 19), m<=30, m<50, pub_w, QSM_all, fwdQSM_L!
  - Law 4: Check val/test std parity (>94%) for every new component and paired user-cluster CI95 vs exact v044a!
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.f5_future import fit_init
from tools.global_qsm_v2 import build_all_global_features
from tools.make_sub3 import blend as ms_blend, zscore
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import same_user_repeat_neg_mask
from tools.make_sub_v037 import raw_ens_stats
from tools.make_sub_v043 import cv_user_qsm, fc, fit_qsm_w, get_pub_weights
from tools.score_global_choices import paired

NN = Path("artifacts/nn")
CACHE = Path("artifacts/future_counter/v1")
PULL = Path("runs/v042/pod_pull")
D44 = Path("/data/avito_v044")


def frcen(x: np.ndarray, fresh_mask: np.ndarray) -> np.ndarray:
    y = x.astype(np.float64).copy()
    y[fresh_mask] -= y[fresh_mask].mean()
    y[~fresh_mask] -= y[~fresh_mask].mean()
    return y


def hit_at_1(y: np.ndarray, sc: np.ndarray, m: np.ndarray, feed_mask: np.ndarray) -> float:
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    hits = 0
    cnt = 0
    for f in np.flatnonzero(feed_mask):
        o, k = int(st[f]), int(m[f])
        s = sc[o : o + k]
        top = int(np.argmax(s))
        hits += int(y[o + top] > 0.5)
        cnt += 1
    return hits / max(1, cnt)


def eval_suite(
    name: str,
    val_clean: np.ndarray,
    val_eval: np.ndarray,
    fwd_clean: np.ndarray,
    fwd_eval: np.ndarray,
    y_v: np.ndarray,
    m_v: np.ndarray,
    ts_v: np.ndarray,
    fit_v: np.ndarray,
    tune_v: np.ndarray,
    late_v: np.ndarray,
    w_pub: np.ndarray,
    ref_nd_clean: np.ndarray | None = None,
    ref_nd_eval: np.ndarray | None = None,
    extra_tag: str = "",
) -> dict:
    q4_v = ts_v >= np.quantile(ts_v, 0.75)
    m30_v = m_v <= 30
    m50_v = m_v < 50
    ll_v = late_v & (m_v > 150)

    nd_c = ndcg_by_group(y_v, val_clean, m_v, (None,))["ndcg"]
    nd_e = ndcg_by_group(y_v, val_eval, m_v, (None,))["ndcg"]
    nd_fc = ndcg_by_group(y_v, fwd_clean, m_v, (None,))["ndcg"]
    nd_fe = ndcg_by_group(y_v, fwd_eval, m_v, (None,))["ndcg"]
    at1_fl = hit_at_1(y_v, fwd_clean, m_v, late_v)
    qa = qsm_loss_np(val_clean, y_v, m_v, m_v > 0)
    qfl = qsm_loss_np(fwd_clean, y_v, m_v, late_v)
    qll = qsm_loss_np(val_clean, y_v, m_v, ll_v)

    pub_c = float((nd_c * w_pub).sum())
    pub_e = float((nd_e * w_pub).sum())

    ci_str = ""
    if ref_nd_clean is not None:
        pc = paired(nd_c, ref_nd_clean, m_v > 0)
        pe = paired(nd_e, ref_nd_eval, m_v > 0)
        ci_str = f" | dClean={pc['delta']:+.6f} [{pc['cluster_ci95'][0]:+.5f},{pc['cluster_ci95'][1]:+.5f}] dEval={pe['delta']:+.6f}"

    print(
        f"[{name:24s}] clean={nd_c.mean():.6f} eval={nd_e.mean():.6f} pubC={pub_c:.6f} pubE={pub_e:.6f} "
        f"| FWD->L(c)={nd_fc[late_v].mean():.5f} @1_FL={at1_fl:.5f} Q4={nd_c[q4_v].mean():.5f} "
        f"m<=30={nd_c[m30_v].mean():.5f} m<50={nd_c[m50_v].mean():.5f} ll={nd_c[ll_v].mean():.5f} "
        f"| QSM={qa:.5f} fwdL={qfl:.5f} Qll={qll:.5f}{ci_str}{extra_tag}",
        flush=True,
    )
    return dict(nd_clean=nd_c, nd_eval=nd_e, nd_fwd_clean=nd_fc, at1_fl=at1_fl, qsm=qa, fwd_qsm=qfl)


def load_v044a_assets():
    """Load exact v044a Stage-1, 5P_CEN Counter-Physics, 292k residuals, LUPI, hits/negs, and Stage-2 XQ."""
    m_v, y_v = np.load(NN / "val/m.npy"), np.load(NN / "val/target.npy")
    ts_v = np.load(NN / "val/timestamp.npy")
    m_t = np.load(NN / "test/m.npy")
    ts_t = np.load(NN / "test/timestamp.npy")
    pub_r = np.repeat(ts_t <= np.quantile(ts_t, 0.30), m_t)
    fr_v = np.load(NN / "val/st_ic.npy") == 0
    fr_t = np.load(NN / "test/st_ic.npy") == 0
    fit_v, tune_v, late_v = val_splits()
    w_pub = get_pub_weights(m_v, m_t)

    # Old calibrated S1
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

    # Next-Gen Wave 1 (v044a)
    sL_v = np.mean([np.load(f"runs/seq/pod_sync2/L{i}/val_scores.npy").astype(np.float64) for i in range(1, 7)], axis=0)
    sM_v = np.mean([np.load(f"runs/takeover/2026-11-17/remote4090/M{i}/val_scores.npy").astype(np.float64) for i in range(4, 10)], axis=0)
    sL_t = np.mean([np.load(f"runs/seq/pod_sync2/L{i}/test_scores.npy").astype(np.float64) for i in range(1, 7)], axis=0)
    sM_t = np.mean([np.load(f"runs/takeover/2026-11-17/remote4090/M{i}/test_scores.npy").astype(np.float64) for i in range(4, 10)], axis=0)
    ftL_v = np.mean([np.load(D44 / f"ft533_v2/L{i}/val_scores.npy").astype(np.float64) for i in range(1, 7)], axis=0)
    ftM_v = np.mean([np.load(D44 / f"ft533_v2/M{i}/val_scores.npy").astype(np.float64) for i in range(4, 10)], axis=0)
    ftL_t = np.mean([np.load(D44 / f"ft533_v2/L{i}/test_scores.npy").astype(np.float64) for i in range(1, 7)], axis=0)
    ftM_t = np.mean([np.load(D44 / f"ft533_v2/M{i}/test_scores.npy").astype(np.float64) for i in range(4, 10)], axis=0)
    mr2_v, mr2_t = np.load(D44 / "MR2_MegaV2/val_scores.npy").astype(np.float64), np.load(D44 / "MR2_MegaV2/test_scores.npy").astype(np.float64)
    dir1_v = 0.50 * np.load(D44 / "DIR1_DeepInt/val_scores.npy").astype(np.float64) + 0.50 * np.load(D44 / "DIR1_DeepInt/val_scores_qsm.npy").astype(np.float64)
    dir1_t = 0.50 * np.load(D44 / "DIR1_DeepInt/test_scores.npy").astype(np.float64) + 0.50 * np.load(D44 / "DIR1_DeepInt/test_scores_qsm.npy").astype(np.float64)
    s_lm_v = 0.55 * (0.55 * sL_v + 0.45 * sM_v) + 0.45 * (0.55 * ftL_v + 0.45 * ftM_v)
    s_lm_t = 0.55 * (0.55 * sL_t + 0.45 * sM_t) + 0.45 * (0.55 * ftL_t + 0.45 * ftM_t)
    s_ng_v = 0.45 * s_lm_v + 0.35 * mr2_v + 0.20 * dir1_v
    s_ng_t = 0.45 * s_lm_t + 0.35 * mr2_t + 0.20 * dir1_t
    s1_44a_v = 0.40 * s1_old_v + 0.65 * s_ng_v
    s1_44a_t = 0.40 * s1_old_t + 0.65 * s_ng_t

    # 5P_CEN Counter-Physics
    V7, V8, FJ, R1, TSG, REB, LUPI = [
        PULL / x for x in ("counter_v7", "counter_v8_533k", "f5_traj_nn", "rankers_292k_graph", "topset_graft", "resid_eb_533k", "lupi_v043")
    ]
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

    b1_v, b1_t = load_cp("runs/mega-counter-v2/val_b1.npy", "runs/mega-counter-v2/test_b1.npy", True)
    v6_v, v6_t = load_cp("runs/v042/counter_v6/val_V6_LGB31_3s.npy", "runs/v042/counter_v6/test_V6_LGB31_3s.npy", True)
    d6_v, d6_t = load_cp(V7 / "val_V7_XGB_d6_pure.npy", V7 / "test_V7_XGB_d6_pure.npy")
    lg_v, lg_t = load_cp(V7 / "val_V7_XGB_lg47_pure.npy", V7 / "test_V7_XGB_lg47_pure.npy")
    cb6_v, cb6_t = load_cp(V7 / "val_V7_CB6_pure.npy", V7 / "test_V7_CB6_pure.npy", False, cb_bias)
    nn_v, nn_t = load_cp(FJ / "val_traj_nn.npy", FJ / "test_traj_nn.npy")
    v8d_v, v8d_t = load_cp(V8 / "val_V8_533k_XGB_d6.npy", V8 / "test_V8_533k_XGB_d6.npy")
    v8l_v, v8l_t = load_cp(V8 / "val_V8_533k_XGB_lg63.npy", V8 / "test_V8_533k_XGB_lg63.npy")
    v8c_v, v8c_t = load_cp(V8 / "val_V8_533k_CB7.npy", V8 / "test_V8_533k_CB7.npy", False, cb_bias)
    cp5_v = 0.14 * b1_v + 0.14 * v6_v + 0.14 * d6_v + 0.12 * lg_v + 0.06 * cb6_v + 0.06 * nn_v + 0.16 * v8d_v + 0.11 * v8l_v + 0.07 * v8c_v
    cp5_t = 0.14 * b1_t + 0.14 * v6_t + 0.14 * d6_t + 0.12 * lg_t + 0.06 * cb6_t + 0.06 * nn_t + 0.16 * v8d_t + 0.11 * v8l_t + 0.07 * v8c_t

    # 292k residuals + LUPI
    r1_cb_v = frcen(0.50 * np.load(R1 / "val_R292_CB_QSM_d6.npy") + 0.50 * np.load(R1 / "val_R292_CB_QSM_d7.npy"), fr_v)
    r1_cb_t = frcen(0.50 * np.load(R1 / "test_R292_CB_QSM_d6.npy") + 0.50 * np.load(R1 / "test_R292_CB_QSM_d7.npy"), fr_t)
    r1_xg_v = frcen(0.42 * np.load(R1 / "val_R292_XGB_BCE_d6.npy") + 0.58 * np.load(R1 / "val_R292_XGB_LG63.npy"), fr_v)
    r1_xg_t = frcen(0.42 * np.load(R1 / "test_R292_XGB_BCE_d6.npy") + 0.58 * np.load(R1 / "test_R292_XGB_LG63.npy"), fr_t)
    tsg_s_v = frcen(0.37 * np.load(TSG / "TSG1_L1_self/val_delta.npy") + 0.30 * np.load(TSG / "TSG2_M4_self/val_delta.npy") + 0.33 * np.load(TSG / "TSG5_L3_self/val_delta.npy"), fr_v)
    tsg_s_t = frcen(0.37 * np.load(TSG / "TSG1_L1_self/test_delta.npy") + 0.30 * np.load(TSG / "TSG2_M4_self/test_delta.npy") + 0.33 * np.load(TSG / "TSG5_L3_self/test_delta.npy"), fr_t)
    lupi_pairs = [("LUPI_L2", "runs/seq/pod_sync2/L2"), ("LUPI_L3", "runs/seq/pod_sync2/L3"), ("LUPI_M4", "runs/takeover/2026-11-17/remote4090/M4")]
    lupi_dz_v = np.mean([zscore(np.load(LUPI / n / "val_scores.npy").astype(np.float64), m_v) - zscore(np.load(f"{o}/val_scores.npy").astype(np.float64), m_v) for n, o in lupi_pairs], axis=0)
    lupi_dz_t = np.mean([zscore(np.load(LUPI / n / "test_scores.npy").astype(np.float64), m_t) - zscore(np.load(f"{o}/test_scores.npy").astype(np.float64), m_t) for n, o in lupi_pairs], axis=0)

    # Extra proven gold from Law 4: R292v2 + TSG_e
    R2 = PULL / "rankers_292k_v2"
    r2_v = frcen(0.25 * np.load(R2 / "val_R292v2_XGB_BCE_d7.npy") + 0.25 * np.load(R2 / "val_R292v2_XGB_BCE_d8.npy") + 0.25 * np.load(R2 / "val_R292v2_XGB_LG63.npy") + 0.25 * np.load(R2 / "val_R292v2_CB_QSM_d7.npy"), fr_v)
    r2_t = frcen(0.25 * np.load(R2 / "test_R292v2_XGB_BCE_d7.npy") + 0.25 * np.load(R2 / "test_R292v2_XGB_BCE_d8.npy") + 0.25 * np.load(R2 / "test_R292v2_XGB_LG63.npy") + 0.25 * np.load(R2 / "test_R292v2_CB_QSM_d7.npy"), fr_t)
    tsg_e_v = frcen(np.mean([np.load(TSG / f"TSG{k}_{n}/val_delta.npy") for k, n in ((3, "L1_6L6M"), (4, "M4_6L6M"), (6, "L2_6L6M"), (7, "M5_6L6M"))], axis=0), fr_v)
    tsg_e_t = frcen(np.mean([np.load(TSG / f"TSG{k}_{n}/test_delta.npy") for k, n in ((3, "L1_6L6M"), (4, "M4_6L6M"), (6, "L2_6L6M"), (7, "M5_6L6M"))], axis=0), fr_t)

    # Hits & negs
    hits_v, _, _ = fixed_hits("val")
    hits_t, _, _ = fixed_hits("test")
    neg_v = same_user_repeat_neg_mask("val")
    neg_t = same_user_repeat_neg_mask("test").copy()
    val_iid, test_iid = np.load(NN / "val/item_id.npy"), np.load(NN / "test/item_id.npy")
    val_uid_r, test_uid_r = np.repeat(np.load(NN / "val/user_id.npy"), m_v), np.repeat(np.load(NN / "test/user_id.npy"), m_t)
    df_vu0 = pl.DataFrame({"u": val_uid_r, "i": val_iid, "y": y_v}).filter(pl.col("u") > 0).group_by(["u", "i"]).agg(pl.col("y").max().alias("vy")).filter(pl.col("vy") == 0)
    vt_rep = pl.DataFrame({"row": np.arange(len(test_iid), dtype=np.int32), "u": test_uid_r, "i": test_iid}).filter(pl.col("u") > 0).join(df_vu0, on=["u", "i"], how="inner")
    neg_t[vt_rep["row"].to_numpy()] = True

    # Stage-2 Linear QSM feature matrix (exact v044a)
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
    XQv = np.hstack([blocks["v123"][0], blocks["v4"][0], K4v, ev_v, tw_v, c4v, r7v])
    XQt = np.hstack([blocks["v123"][1], blocks["v4"][1], K4t, ev_t, tw_t, c4t, r7t])

    resid44a_v = 0.25 * r1_cb_v + 0.35 * r1_xg_v + 0.20 * tsg_s_v + 0.25 * lupi_dz_v
    resid44a_t = 0.25 * r1_cb_t + 0.35 * r1_xg_t + 0.20 * tsg_s_t + 0.25 * lupi_dz_t

    return dict(
        m_v=m_v, y_v=y_v, ts_v=ts_v, m_t=m_t, ts_t=ts_t, pub_r=pub_r, fr_v=fr_v, fr_t=fr_t,
        fit_v=fit_v, tune_v=tune_v, late_v=late_v, w_pub=w_pub, mu_rv=mu_rv, mu_rt=mu_rt,
        s1_old_v=s1_old_v, s1_old_t=s1_old_t, s1_44a_v=s1_44a_v, s1_44a_t=s1_44a_t,
        cp5_v=cp5_v, cp5_t=cp5_t, has_v=has_v, has_t=has_t,
        resid44a_v=resid44a_v, resid44a_t=resid44a_t,
        r2_v=r2_v, r2_t=r2_t, tsg_e_v=tsg_e_v, tsg_e_t=tsg_e_t,
        hits_v=hits_v, hits_t=hits_t, neg_v=neg_v, neg_t=neg_t,
        XQv=XQv, XQt=XQt,
    )


def refit_linear_qsm(base_v_eval, base_v_clean, base_t_eval, XQv, XQt, y_v, m_v, m_t, fit_v, tune_v):
    o1, t1 = cv_user_qsm(base_v_eval, XQv, XQt, y_v, m_v, reg=4500.0)
    o2, t2 = cv_user_qsm(base_v_eval, XQv, XQt, y_v, m_v, reg=6000.0)
    wf1 = fit_qsm_w(base_v_eval, XQv, y_v, m_v, fit_v | tune_v, reg=4500.0)
    wf2 = fit_qsm_w(base_v_eval, XQv, y_v, m_v, fit_v | tune_v, reg=6000.0)
    s2_o = fc(0.55 * o1 + 0.45 * o2, m_v)
    s2_t = fc(0.55 * t1 + 0.45 * t2, m_t)
    s2_f = fc(0.55 * (XQv @ wf1) + 0.45 * (XQv @ wf2), m_v)
    return base_v_clean + s2_o, base_v_eval + s2_o, base_v_clean + s2_f, base_v_eval + s2_f, base_t_eval + s2_t, s2_o, s2_t


if __name__ == "__main__":
    A = load_v044a_assets()
    bc_v = A["s1_44a_v"] + A["resid44a_v"] + 0.90 * A["cp5_v"]
    bc_t = A["s1_44a_t"] + A["resid44a_t"] + 0.90 * A["cp5_t"]
    be_v = bc_v + 1e3 * A["hits_v"] - 3.0 * A["neg_v"]
    be_t = bc_t + 1e3 * A["hits_t"] - 3.0 * A["neg_t"]
    vc, ve, fcc, fe, te, s2o, s2t = refit_linear_qsm(be_v, bc_v, be_t, A["XQv"], A["XQt"], A["y_v"], A["m_v"], A["m_t"], A["fit_v"], A["tune_v"])
    cp_ratio = float((0.90 * A["cp5_t"][A["pub_r"]]).std() / (A["s1_44a_t"] + A["resid44a_t"])[A["pub_r"]].std())
    eval_suite(
        "v044a_ref (0.396334 LB)", vc, ve, fcc, fe, A["y_v"], A["m_v"], A["ts_v"], A["fit_v"], A["tune_v"], A["late_v"], A["w_pub"],
        extra_tag=f" | cp/base_pub={cp_ratio:.3f} s2_par={100*s2t.std()/s2o.std():.1f}%",
    )
