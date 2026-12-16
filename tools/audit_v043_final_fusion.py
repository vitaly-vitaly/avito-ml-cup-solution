"""Final Full-Paradigm Fusion Audit for v043 Masterpiece Submission!
Evaluates EVERY combination of our 4 Stage-2 paradigms (Linear QSM core+v4 + GPU CatBoost QSM [v4 + v1] +
GPU XGBoost [v4 + v1] + LightGBM Soft-NDCG) on top of our Two-Pathway + LUPI + 5P_CEN base, reporting:
  - QSM_all, QSM_fit, QSM_tune, QSM_late, fwdQSM_L (strict future!), QSM_llong
  - 5-Fold User-Grouped NDCG + 95% cluster CI vs v037 (0.393958 LB) AND confirmed v042a (0.395558 LB)
  - pub_w, FWD->late NDCG, and exact val/test std parity!
"""

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from avito.metrics import ndcg_by_group
from tools.audit_v043_grand import cv_user_qsm, fit_qsm_vec_reg, get_pub_weights, qsm_loss
from tools.global_qsm_v2 import build_all_global_features, fit_predict_qsm
from tools.make_sub3 import blend as ms_blend, zscore
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import same_user_repeat_neg_mask
from tools.make_sub_v037 import raw_ens_stats
from tools.f5_future import fit_init
from tools.score_global_choices import paired, splits

NN = Path("artifacts/nn")
CACHE = Path("artifacts/future_counter/v1")
PULL = Path("runs/v042/pod_pull")
NL1 = PULL / "nonlinear_qsm_gpu"
NL4 = PULL / "nonlinear_qsm_v4_gpu"
REB = PULL / "resid_eb_533k"
V7 = PULL / "counter_v7"


def fc(x, m):
    st = np.r_[0, np.cumsum(m)[:-1]]
    return x - np.repeat(np.add.reduceat(x, st) / m, m)


def main():
    D = np.load("runs/v042/waveG_assets/v043_nonlinear_v4_bundle.npz")
    bv = D["base_v"].astype(np.float64)
    bve = D["base_v_eval"].astype(np.float64)
    s37 = D["s37_v"].astype(np.float64)
    yv, mv, mt = D["y_v"], D["m_v"], D["m_t"]
    fit_v, tune_v, late_v = splits()
    llong_v = late_v & (mv > 150)
    r_la = np.repeat(late_v, mv)
    w_pub = get_pub_weights(mv, mt)

    # Exact v037 & confirmed v042a reference
    nd37 = ndcg_by_group(yv, s37, mv, (None,))["ndcg"]
    pub37 = float((nd37 * w_pub).sum())

    blocks = build_all_global_features()
    evn = json.loads(Path("runs/v042/item_evtype_584m/feature_names.json").read_text())
    Ev, Et = np.load("runs/v042/item_evtype_584m/val_evtype.npy").astype(np.float64), np.load("runs/v042/item_evtype_584m/test_evtype.npy").astype(np.float64)
    keep_ev = ["ev_rat_t3", "ev_rat_t7", "ev_log_s2", "ev_rat_s2", "ev_log_s3", "ev_rat_s3", "ev_log_s9", "ev_rat_s9", "ev_log_s12", "ev_rat_s12"]
    ev_v = np.column_stack([np.clip(zscore(Ev[:, evn.index(k)], mv), -4, 4) for k in keep_ev]).astype(np.float32)
    ev_t = np.column_stack([np.clip(zscore(Et[:, evn.index(k)], mt), -4, 4) for k in keep_ev]).astype(np.float32)

    # v042a exact baseline
    v023_zv = np.load(CACHE / "val_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    bz0 = v023_zv + 0.075 * (M_zv - L_zv)
    mu_rv, sd_rv = raw_ens_stats("val", mv)
    Xv_c = np.column_stack([bz0 * sd_rv, mu_rv, np.ones(len(yv))])
    wc = minimize(lambda w: np.mean(np.logaddexp(0, Xv_c @ w) - yv * (Xv_c @ w)), [1, 1, 0], method="BFGS").x
    tg, _ = fit_init(bz0, np.repeat(mv, mv).astype(np.float64), yv.astype(np.float64))
    s1_0 = (0.25 * tg + 0.75 * (wc[0] * sd_rv)) * bz0
    has_v = ~np.isnan(np.load(CACHE / "val_x.npy", mmap_mode="r")[:, 0])
    b1v = np.load("runs/mega-counter-v2/val_b1.npy"); b1v = np.where(has_v, b1v - b1v[~has_v].mean(), 0.0)
    v6v = np.load("runs/v042/counter_v6/val_V6_LGB31_3s.npy"); v6v = np.where(has_v, v6v - v6v[~has_v].mean(), 0.0)
    d6v = np.where(has_v, np.load(V7 / "val_V7_XGB_d6_pure.npy").astype(np.float64), 0.0)
    hits_v, _, _ = fixed_hits("val"); neg_v = same_user_repeat_neg_mask("val")
    b42a_c = s1_0 + 0.95 * (0.40 * b1v + 0.25 * v6v + 0.35 * d6v)
    b42a_e = b42a_c + 1e3 * hits_v - 3.0 * neg_v
    o1a, _, _ = fit_predict_qsm(b42a_e, np.zeros(1), np.hstack([blocks["v123"][0], blocks["knn1"][0], ev_v]), np.hstack([blocks["v123"][1], blocks["knn1"][1], ev_t])[:1], yv, mv, reg=800.0)
    o2a, _, _ = fit_predict_qsm(b42a_e, np.zeros(1), np.hstack([blocks["v123"][0], blocks["v4"][0], blocks["knn1"][0], blocks["knn2"][0]]), np.hstack([blocks["v123"][1], blocks["v4"][1], blocks["knn1"][1], blocks["knn2"][1]])[:1], yv, mv, reg=1000.0)
    nd42a = ndcg_by_group(yv, b42a_e + 0.60 * o1a + 0.40 * o2a, mv, (None,))["ndcg"]
    pub42a = float((nd42a * w_pub).sum())

    # 1. Stage-2 Linear Multi-Head QSM (core + v4: reg 4500 & 6000)
    tn = json.loads(Path("runs/v042/semantic_twin/feature_names.json").read_text())
    Tv, Tt = np.load("runs/v042/semantic_twin/val_semantic_twin.npy").astype(np.float64), np.load("runs/v042/semantic_twin/test_semantic_twin.npy").astype(np.float64)
    keep_tw = ["twin_max_cos", "twin_top5_cos", "twin_cnt_085", "twin_cos_udiff", "twin_cos_hdiff", "twin_f1_resid", "twin_f5_resid", "twin_s9_rate", "twin_s12_rate"]
    tw_v = np.column_stack([np.clip(zscore(Tv[:, tn.index(k)], mv), -4, 4) for k in keep_tw]).astype(np.float32)
    tw_t = np.column_stack([np.clip(zscore(Tt[:, tn.index(k)], mt), -4, 4) for k in keep_tw]).astype(np.float32)
    K4v_r, K4t_r = np.load("runs/v042/graph_knn_v4/val_graph_knn_v4.npy").astype(np.float64), np.load("runs/v042/graph_knn_v4/test_graph_knn_v4.npy").astype(np.float64)
    nk4 = json.loads(Path("runs/v042/graph_knn_v4/feature_names.json").read_text())
    k4_keep = ["g4_rp3_b75_log", "g4_rp3_b90_log", "g4_rp3_pow135_b75", "g4_rec_rp3_b75", "g4_s2_rp3_log", "g4_tx2tx_rp3_log", "g4_clk_rp3_b75", "g4_rp3_hist_m_imp", "g4_samecat_rp3_rec"]
    K4v = np.column_stack([np.clip(K4v_r[:, nk4.index(k)] / (float(np.std(K4v_r[:, nk4.index(k)])) + 1e-6), -6, 6).astype(np.float32) for k in k4_keep])
    K4t = np.column_stack([np.clip(K4t_r[:, nk4.index(k)] / (float(np.std(K4v_r[:, nk4.index(k)])) + 1e-6), -6, 6).astype(np.float32) for k in k4_keep])
    dv_cl, dt_cl = pl.read_parquet("artifacts/covis/cl_val.parquet"), pl.read_parquet("artifacts/covis/cl_test.parquet")
    c4v = np.column_stack([np.clip(zscore(np.nan_to_num(dv_cl[c].to_numpy().astype(np.float64)), mv), -4, 4) for c in ["cl_pop", "cl_ctr", "cl_imp", "cl_same32"]]).astype(np.float32)
    c4t = np.column_stack([np.clip(zscore(np.nan_to_num(dt_cl[c].to_numpy().astype(np.float64)), mt), -4, 4) for c in ["cl_pop", "cl_ctr", "cl_imp", "cl_same32"]]).astype(np.float32)
    rn = json.loads((REB / "feature_names.json").read_text())
    Rv, Rt = np.load(REB / "val_resid_eb_533k.npy").astype(np.float64), np.load(REB / "test_resid_eb_533k.npy").astype(np.float64)
    r7_cols = ["reb_twin_pmean", "reb_twin_max_cos", "reb_twin_a8", "reb_cat_f12", "reb_cat_f5", "reb_cl8k_a10", "reb_cl8k_same32"]
    r7v = np.column_stack([np.clip(zscore(Rv[:, rn.index(c)], mv), -4, 4) for c in r7_cols]).astype(np.float32)
    r7t = np.column_stack([np.clip(zscore(Rt[:, rn.index(c)], mt), -4, 4) for c in r7_cols]).astype(np.float32)

    XQv = np.hstack([blocks["v123"][0], blocks["v4"][0], K4v, ev_v, tw_v, c4v, r7v])
    XQt = np.hstack([blocks["v123"][1], blocks["v4"][1], K4t, ev_t, tw_t, c4t, r7t])
    o1, t1 = cv_user_qsm(bve, XQv, XQt, yv, mv, reg=4500.0)
    o2, t2 = cv_user_qsm(bve, XQv, XQt, yv, mv, reg=6000.0)
    wf1 = fit_qsm_vec_reg(bve, XQv, yv, mv, fit_v | tune_v, reg=4500.0)
    wf2 = fit_qsm_vec_reg(bve, XQv, yv, mv, fit_v | tune_v, reg=6000.0)
    wfull1 = fit_qsm_vec_reg(bve, XQv, yv, mv, np.ones(len(mv), bool), reg=5625.0)
    wfull2 = fit_qsm_vec_reg(bve, XQv, yv, mv, np.ones(len(mv), bool), reg=7500.0)
    lin_o = fc(0.55 * o1 + 0.45 * o2, mv)
    lin_t = fc(0.50 * (0.55 * t1 + 0.45 * t2) + 0.50 * (0.55 * (XQt @ wfull1) + 0.45 * (XQt @ wfull2)), mt)
    lin_f = fc(0.55 * (XQv @ wf1) + 0.45 * (XQv @ wf2), mv)

    # 2. Load ALL GPU Nonlinear Stage-2 models (both v1 and v4+LUPI!)
    def lnl(pdir, tag):
        o = fc(np.load(pdir / f"val_{tag}.npy").astype(np.float64), mv)
        t = fc(np.load(pdir / f"test_{tag}.npy").astype(np.float64), mt)
        f = np.zeros_like(o); f[r_la] = fc(np.load(pdir / f"fwdlate_{tag}.npy").astype(np.float64), mv[late_v])
        return o, t, f

    cb1 = [lnl(NL1, f"GPU_CB_QSM_d{d}") for d in (4, 5, 6)]
    xg1 = [lnl(NL1, f"GPU_XGB_{k}") for k in ("BCE_d4", "BCE_d5", "LG23")]
    lg1 = lnl(NL1, "CPU_LGB_Soft15")

    cb4 = [lnl(NL4, k) for k in ("CB_v4_QSM_d5", "CB_v4_QSM_d6") if (NL4 / f"val_{k}.npy").exists()]
    xg4 = [lnl(NL4, k) for k in ("XGB_v4_BCE_d4", "XGB_v4_LG23") if (NL4 / f"val_{k}.npy").exists()]

    def avg_t(lst):
        return tuple(np.mean([x[i] for x in lst], axis=0) for i in range(3))

    cb1_m = avg_t(cb1)
    xg1_m = avg_t(xg1)
    cb4_m = avg_t(cb4) if cb4 else cb1_m
    xg4_m = avg_t(xg4) if xg4 else xg1_m

    # Combined CatBoost QSM (heavy on v4+LUPI!) & combined XGB+LGB
    cb_all = tuple(0.65 * cb4_m[i] + 0.35 * cb1_m[i] for i in range(3)) if cb4 else cb1_m
    xg_all = tuple(0.55 * xg4_m[i] + 0.35 * xg1_m[i] + 0.10 * lg1[i] for i in range(3)) if xg4 else tuple(0.85 * xg1_m[i] + 0.15 * lg1[i] for i in range(3))

    print("=== [1] INDIVIDUAL STAGE-2 PARADIGMS OVER TWO-PATHWAY + LUPI + 5P_CEN BASE ===", flush=True)
    print(f"  BASE (no Stage-2)    | QSM all={qsm_loss(bv,yv,mv,mv>0):.5f} late={qsm_loss(bv,yv,mv,late_v):.5f} ll={qsm_loss(bv,yv,mv,llong_v):.5f} | val={ndcg_by_group(yv,bve,mv,(None,))['ndcg'].mean():.6f}", flush=True)

    def rep(tag, o, t, f):
        qa, qf, qt, ql, qll = [qsm_loss(bv + o, yv, mv, mk) for mk in (mv > 0, fit_v, tune_v, late_v, llong_v)]
        qfwd = qsm_loss(bv + f, yv, mv, late_v)
        nd = ndcg_by_group(yv, bve + o, mv, (None,))["ndcg"]
        ndf = ndcg_by_group(yv, bve + f, mv, (None,))["ndcg"]
        pub = float((nd * w_pub).sum())
        p37 = paired(nd, nd37, mv > 0); p42 = paired(nd, nd42a, mv > 0)
        par = 100.0 * t.std() / max(o.std(), 1e-9)
        print(
            f"  {tag:24s} | QSM all={qa:.5f} fit={qf:.5f} tune={qt:.5f} late={ql:.5f} fwdL={qfwd:.5f} ll={qll:.5f} | "
            f"val={nd.mean():.6f} pub={pub:.6f} (vs37 {p37['delta']:+.5f}, vs42a {p42['delta']:+.5f} CI[{p42['cluster_ci95'][0]:+.5f},{p42['cluster_ci95'][1]:+.5f}]) | "
            f"FWD_L={ndf[late_v].mean():.6f} | par={par:.1f}%",
            flush=True,
        )

    rep("1. Linear QSM (core+v4)", lin_o, lin_t, lin_f)
    rep("2. CB_v4_QSM (d5+d6)", *cb4_m)
    rep("3. CB_all (v4+v1, 5m)", *cb_all)
    rep("4. XGB_v4 (0.35*d4+LG23)", *(0.35 * x for x in xg4_m))
    rep("5. XGB+LGB_all (0.35)", *(0.35 * x for x in xg_all))

    print("\n=== [2] 4-PARADIGM STAGE-2 GRAND FUSION GRID ===", flush=True)
    # Also find exact fit+tune optimal weights over (lin, cb4, cb1, xg4, xg1, lg1)!
    M_s2 = np.column_stack([lin_o, cb4_m[0], cb1_m[0], xg4_m[0], xg1_m[0], lg1[0]])
    M_f2 = np.column_stack([lin_f, cb4_m[2], cb1_m[2], xg4_m[2], xg1_m[2], lg1[2]])
    M_t2 = np.column_stack([lin_t, cb4_m[1], cb1_m[1], xg4_m[1], xg1_m[1], lg1[1]])
    res_w = minimize(
        lambda w: qsm_loss(bv + M_s2 @ w, yv, mv, fit_v | tune_v) + 1e-4 * np.sum(w ** 2),
        [0.55, 0.35, 0.15, 0.10, 0.05, 0.05],
        bounds=[(0.0, 1.2)] * 6,
    )
    print("  fit+tune QSM-opt weights [lin, cb4, cb1, xg4, xg1, lg1]:", np.round(res_w.x, 3), flush=True)
    rep("Opt_FT (6-family)", M_s2 @ res_w.x, M_t2 @ res_w.x, M_f2 @ res_w.x)

    for wl, wc, wx in [
        (0.65, 0.45, 0.12),
        (0.60, 0.50, 0.12),
        (0.55, 0.50, 0.15),
        (0.50, 0.55, 0.15),
        (0.70, 0.40, 0.10),
        (0.60, 0.45, 0.15),
    ]:
        bo = wl * lin_o + wc * cb_all[0] + wx * xg_all[0]
        bt = wl * lin_t + wc * cb_all[1] + wx * xg_all[1]
        bf = wl * lin_f + wc * cb_all[2] + wx * xg_all[2]
        rep(f"L={wl:.2f} CB={wc:.2f} XG={wx:.2f}", bo, bt, bf)


if __name__ == "__main__":
    main()
