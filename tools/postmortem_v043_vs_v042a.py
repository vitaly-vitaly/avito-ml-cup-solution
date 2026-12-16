"""Brutal Component-by-Component Post-Mortem of v043 vs confirmed v042a across fit / tune / late / llong!
Isolates EXACTLY which v043 ingredients helped late & llong (real LB generalization!) and which hurt late/llong!
"""

import json
from pathlib import Path
import numpy as np
import polars as pl
from scipy.optimize import minimize

from avito.metrics import ndcg_by_group
from tools.f5_future import fit_init
from tools.global_qsm_v2 import build_all_global_features, fit_predict_qsm
from tools.make_sub3 import blend as ms_blend, zscore
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import same_user_repeat_neg_mask
from tools.make_sub_v037 import raw_ens_stats
from tools.make_sub_v043 import cv_user_qsm, fc, fit_qsm_w, qsm_loss
from tools.score_global_choices import splits

NN = Path("artifacts/nn"); CACHE = Path("artifacts/future_counter/v1"); PULL = Path("runs/v042/pod_pull")
V7, V8, FJ, R1, R2, TSG, REB, FT533, LUPI, NL1, NL4 = [
    PULL / x for x in ("counter_v7", "counter_v8_533k", "f5_traj_nn", "rankers_292k_graph", "rankers_292k_v2",
                       "topset_graft", "resid_eb_533k", "ft533_random", "lupi_v043", "nonlinear_qsm_gpu", "nonlinear_qsm_v4_gpu")
]


def main():
    m_v, y_v = np.load(NN / "val/m.npy"), np.load(NN / "val/target.npy")
    fit_v, tune_v, late_v = splits()
    llong_v = late_v & (m_v > 150)

    v023_zv = np.load(CACHE / "val_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    bz0 = v023_zv + 0.075 * (M_zv - L_zv)
    sL_v = np.mean([np.load(f"runs/seq/pod_sync2/L{i}/val_scores.npy").astype(np.float64) for i in range(1, 7)], axis=0)
    sM_v = np.mean([np.load(f"runs/takeover/2026-11-17/remote4090/M{i}/val_scores.npy").astype(np.float64) for i in range(4, 10)], axis=0)
    s6_v = 0.55 * sL_v + 0.45 * sM_v

    mu_rv, sd_rv = raw_ens_stats("val", m_v)
    Xv_c = np.column_stack([bz0 * sd_rv, mu_rv, np.ones(len(y_v))])
    rc = minimize(lambda w: np.mean(np.logaddexp(0, Xv_c @ w) - y_v * (Xv_c @ w)), [1, 1, 0], method="BFGS").x
    tg, _ = fit_init(bz0, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))
    tau_fv = 0.25 * tg + 0.75 * (rc[0] * sd_rv)
    s1_0 = tau_fv * bz0

    has_tr = ~np.isnan(np.load(CACHE / "train_x.npy", mmap_mode="r")[:, 0])
    has_v = ~np.isnan(np.load(CACHE / "val_x.npy", mmap_mode="r")[:, 0])
    oof_cb6 = np.load(V7 / "oof_V7_CB6_pure.npy"); oof_b1 = np.load("runs/mega-counter-v2/oof_b1.npy")
    cb_bias = float(oof_cb6[has_tr].mean() - (oof_b1[has_tr].mean() - oof_b1[~has_tr].mean()))

    def lcp(p, center=False, bias=0.0):
        a = np.load(p).astype(np.float64)
        return np.where(has_v, a - (a[~has_v].mean() if center else bias), 0.0)

    b1 = lcp("runs/mega-counter-v2/val_b1.npy", True)
    v6 = lcp("runs/v042/counter_v6/val_V6_LGB31_3s.npy", True)
    d6 = lcp(V7 / "val_V7_XGB_d6_pure.npy")
    lg = lcp(V7 / "val_V7_XGB_lg47_pure.npy")
    cb6 = lcp(V7 / "val_V7_CB6_pure.npy", False, cb_bias)
    nn = lcp(FJ / "val_traj_nn.npy")
    v8d = lcp(V8 / "val_V8_533k_XGB_d6.npy")
    v8l = lcp(V8 / "val_V8_533k_XGB_lg63.npy")
    v8c = lcp(V8 / "val_V8_533k_CB7.npy", False, cb_bias)
    cp42a = 0.40 * b1 + 0.25 * v6 + 0.35 * d6
    cp5 = 0.14 * b1 + 0.14 * v6 + 0.14 * d6 + 0.12 * lg + 0.06 * cb6 + 0.06 * nn + 0.16 * v8d + 0.11 * v8l + 0.07 * v8c

    hits_v, _, _ = fixed_hits("val"); neg_v = same_user_repeat_neg_mask("val")

    blocks = build_all_global_features()
    evn = json.loads(Path("runs/v042/item_evtype_584m/feature_names.json").read_text())
    Ev = np.load("runs/v042/item_evtype_584m/val_evtype.npy").astype(np.float64)
    ev_v = np.column_stack([np.clip(zscore(Ev[:, evn.index(k)], m_v), -4, 4) for k in ["ev_rat_t3", "ev_rat_t7", "ev_log_s2", "ev_rat_s2", "ev_log_s3", "ev_rat_s3", "ev_log_s9", "ev_rat_s9", "ev_log_s12", "ev_rat_s12"]]).astype(np.float32)

    # Exact v042a
    b42a_c = s1_0 + 0.95 * cp42a; b42a_e = b42a_c + 1e3 * hits_v - 3.0 * neg_v
    X1a = np.hstack([blocks["v123"][0], blocks["knn1"][0], ev_v])
    X2a = np.hstack([blocks["v123"][0], blocks["v4"][0], blocks["knn1"][0], blocks["knn2"][0]])
    o1a, _, _ = fit_predict_qsm(b42a_e, np.zeros(1), X1a, X1a[:1], y_v, m_v, reg=800.0)
    o2a, _, _ = fit_predict_qsm(b42a_e, np.zeros(1), X2a, X2a[:1], y_v, m_v, reg=1000.0)
    s42a_c = b42a_c + 0.60 * o1a + 0.40 * o2a
    s42a_e = b42a_e + 0.60 * o1a + 0.40 * o2a
    nd42a = ndcg_by_group(y_v, s42a_e, m_v, (None,))["ndcg"]

    # Additive Ladder starting from EXACT v042a!
    def show(tag, sc_c, sc_e):
        nd = ndcg_by_group(y_v, sc_e, m_v, (None,))["ndcg"]
        d = [nd[mk].mean() - nd42a[mk].mean() for mk in (m_v > 0, fit_v, tune_v, late_v, llong_v)]
        dq = [qsm_loss(sc_c, y_v, m_v, mk) - qsm_loss(s42a_c, y_v, m_v, mk) for mk in (m_v > 0, late_v, llong_v)]
        print(f"  {tag:32s} | dNDCG: all={d[0]:+.5f} fit={d[1]:+.5f} tune={d[2]:+.5f} late={d[3]:+.5f} ll={d[4]:+.5f} | dQSM: all={dq[0]:+.5f} late={dq[1]:+.5f} ll={dq[2]:+.5f}", flush=True)

    print("=== ADDITIVE STEP-BY-STEP ABLATION STARTING FROM EXACT v042a (0.395558 LB) ===", flush=True)
    # 1. Swap counter cp42a -> cp5 (same 0.95 vs 0.90)
    show("1a. +5P_CEN counter (0.95)", s42a_c + 0.95 * (cp5 - cp42a), s42a_e + 0.95 * (cp5 - cp42a))
    show("1b. +5P_CEN counter (0.90)", s42a_c + 0.90 * cp5 - 0.95 * cp42a, s42a_e + 0.90 * cp5 - 0.95 * cp42a)

    # 2. Add each new v043 family DIRECTLY onto v042a to see its raw fit/tune/late/llong effect!
    r1_cb = 0.50 * np.load(R1 / "val_R292_CB_QSM_d6.npy") + 0.50 * np.load(R1 / "val_R292_CB_QSM_d7.npy")
    r1_xg = 0.42 * np.load(R1 / "val_R292_XGB_BCE_d6.npy") + 0.58 * np.load(R1 / "val_R292_XGB_LG63.npy")
    r2_all = np.mean([np.load(R2 / f"val_{k}.npy") for k in ("R292v2_XGB_BCE_d7", "R292v2_XGB_BCE_d8", "R292v2_XGB_LG63", "R292v2_CB_QSM_d7")], axis=0)
    tsg_s = 0.37 * np.load(TSG / "TSG1_L1_self/val_delta.npy") + 0.30 * np.load(TSG / "TSG2_M4_self/val_delta.npy") + 0.33 * np.load(TSG / "TSG5_L3_self/val_delta.npy")
    tsg_e = 0.35 * np.load(TSG / "TSG3_L1_6L6M/val_delta.npy") + 0.15 * np.load(TSG / "TSG4_M4_6L6M/val_delta.npy") + 0.25 * np.load(TSG / "TSG6_L2_6L6M/val_delta.npy") + 0.25 * np.load(TSG / "TSG7_M5_6L6M/val_delta.npy")
    lupi_dz = np.mean([zscore(np.load(LUPI / n / "val_scores.npy").astype(np.float64), m_v) - zscore(np.load(f"{o}/val_scores.npy").astype(np.float64), m_v) for n, o in [("LUPI_L2", "runs/seq/pod_sync2/L2"), ("LUPI_L3", "runs/seq/pod_sync2/L3"), ("LUPI_M4", "runs/takeover/2026-11-17/remote4090/M4")]], axis=0)
    ft_l3 = zscore(np.load(FT533 / "FT533_L3/val_scores.npy").astype(np.float64), m_v) - zscore(np.load("runs/seq/pod_sync2/L3/val_scores.npy").astype(np.float64), m_v)

    show("2a. v042a + 0.50*R292v1_CB", s42a_c + 0.50 * r1_cb, s42a_e + 0.50 * r1_cb)
    show("2b. v042a + 0.50*R292v1_XGB", s42a_c + 0.50 * r1_xg, s42a_e + 0.50 * r1_xg)
    show("2c. v042a + 0.50*R292v2_4ens", s42a_c + 0.50 * r2_all, s42a_e + 0.50 * r2_all)
    show("2d. v042a + 0.35*TSG_self3", s42a_c + 0.35 * tsg_s, s42a_e + 0.35 * tsg_s)
    show("2e. v042a + 0.35*TSG_6L6M4", s42a_c + 0.35 * tsg_e, s42a_e + 0.35 * tsg_e)
    show("2f. v042a + 0.25*LUPI_3ens", s42a_c + 0.25 * lupi_dz, s42a_e + 0.25 * lupi_dz)
    show("2g. v042a + 0.08*FT533_L3", s42a_c + 0.08 * tau_fv * ft_l3, s42a_e + 0.08 * tau_fv * ft_l3)
    # 3. Check Pathway B (0.25 * (1.03*s6 - s1)) alone!
    pathB_shift = 0.25 * (1.03 * s6_v - s1_0)
    show("3a. v042a + PathB s6-s1 shift", s42a_c + pathB_shift, s42a_e + pathB_shift)
    # 4. Check v042b QSM features (K4 + tw + c4 + r7) vs v042a QSM!
    tn = json.loads(Path("runs/v042/semantic_twin/feature_names.json").read_text())
    Tv = np.load("runs/v042/semantic_twin/val_semantic_twin.npy").astype(np.float64)
    tw_v = np.column_stack([np.clip(zscore(Tv[:, tn.index(k)], m_v), -4, 4) for k in ["twin_max_cos", "twin_top5_cos", "twin_cnt_085", "twin_cos_udiff", "twin_cos_hdiff", "twin_f1_resid", "twin_f5_resid", "twin_s9_rate", "twin_s12_rate"]]).astype(np.float32)
    K4v_r = np.load("runs/v042/graph_knn_v4/val_graph_knn_v4.npy").astype(np.float64)
    nk4 = json.loads(Path("runs/v042/graph_knn_v4/feature_names.json").read_text())
    K4v = np.column_stack([np.clip(K4v_r[:, nk4.index(k)] / (float(np.std(K4v_r[:, nk4.index(k)])) + 1e-6), -6, 6).astype(np.float32) for k in ["g4_rp3_b75_log", "g4_rp3_b90_log", "g4_rp3_pow135_b75", "g4_rec_rp3_b75", "g4_s2_rp3_log", "g4_tx2tx_rp3_log", "g4_clk_rp3_b75", "g4_rp3_hist_m_imp", "g4_samecat_rp3_rec"]])
    dv_cl = pl.read_parquet("artifacts/covis/cl_val.parquet")
    c4v = np.column_stack([np.clip(zscore(np.nan_to_num(dv_cl[c].to_numpy().astype(np.float64)), m_v), -4, 4) for c in ["cl_pop", "cl_ctr", "cl_imp", "cl_same32"]]).astype(np.float32)
    rn = json.loads((REB / "feature_names.json").read_text())
    Rv = np.load(REB / "val_resid_eb_533k.npy").astype(np.float64)
    r7v = np.column_stack([np.clip(zscore(Rv[:, rn.index(c)], m_v), -4, 4) for c in ["reb_twin_pmean", "reb_twin_max_cos", "reb_twin_a8", "reb_cat_f12", "reb_cat_f5", "reb_cl8k_a10", "reb_cl8k_same32"]]).astype(np.float32)
    Xnew = np.hstack([blocks["v123"][0], blocks["v4"][0], K4v, ev_v, tw_v, c4v, r7v])
    on, _ = cv_user_qsm(b42a_e, Xnew, Xnew[:1], y_v, m_v, reg=1500.0)
    show("4a. v042a base + new QSM (r1500)", b42a_c + on, b42a_e + on)


if __name__ == "__main__":
    main()
