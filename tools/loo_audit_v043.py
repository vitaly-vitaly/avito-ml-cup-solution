"""Leave-One-Out & Clean-Reweight Audit of confirmed v043 (0.396036 LB) across ALL metrics:
val_all, fit, tune, late, llong, FWD->late NDCG, pub_w, AND QSM_all/late/fwdL/ll!
Identifies exact components that genuinely lift BOTH FWD->late NDCG AND QSM_late!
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
from tools.make_sub_v043 import cv_user_qsm, fc, fit_qsm_w, get_pub_weights, qsm_loss
from tools.score_global_choices import splits

NN = Path("artifacts/nn"); CACHE = Path("artifacts/future_counter/v1"); PULL = Path("runs/v042/pod_pull")
V7, V8, FJ, R1, R2, TSG, REB, FT533, LUPI, NL1, NL4 = [
    PULL / x for x in ("counter_v7", "counter_v8_533k", "f5_traj_nn", "rankers_292k_graph", "rankers_292k_v2",
                       "topset_graft", "resid_eb_533k", "ft533_random", "lupi_v043", "nonlinear_qsm_gpu", "nonlinear_qsm_v4_gpu")
]


def main():
    m_v, y_v = np.load(NN / "val/m.npy"), np.load(NN / "val/target.npy")
    m_t = np.load(NN / "test/m.npy")
    st_v = np.load(NN / "val/st_ic.npy"); fresh_v = st_v == 0
    fit_v, tune_v, late_v = splits(); llong_v = late_v & (m_v > 150)
    r_la = np.repeat(late_v, m_v)
    w_pub = get_pub_weights(m_v, m_t)

    # Exact v043 components
    v023_zv = np.load(CACHE / "val_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    bz0 = v023_zv + 0.075 * (M_zv - L_zv)
    sL_v = np.mean([np.load(f"runs/seq/pod_sync2/L{i}/val_scores.npy").astype(np.float64) for i in range(1, 7)], axis=0)
    sM_v = np.mean([np.load(f"runs/takeover/2026-11-17/remote4090/M{i}/val_scores.npy").astype(np.float64) for i in range(4, 10)], axis=0)
    s6_v = 0.55 * sL_v + 0.45 * sM_v
    l3_ov = np.load("runs/seq/pod_sync2/L3/val_scores.npy").astype(np.float64)
    l3_fv = np.load(FT533 / "FT533_L3/val_scores.npy").astype(np.float64)
    bz = bz0 + 0.08 * (zscore(l3_fv, m_v) - zscore(l3_ov, m_v))
    s6_v = s6_v + 0.09 * (l3_fv - l3_ov)

    mu_rv, sd_rv = raw_ens_stats("val", m_v)
    Xv_cal = np.column_stack([bz * sd_rv, mu_rv, np.ones(len(y_v))])
    res_v = minimize(lambda w: np.mean(np.logaddexp(0.0, Xv_cal @ w) - y_v * (Xv_cal @ w)), [1.0, 1.0, 0.0], method="BFGS")
    tg, _ = fit_init(bz, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))
    s1_v = (0.25 * tg + 0.75 * (res_v.x[0] * sd_rv)) * bz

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
    cp5 = 0.14*b1 + 0.14*v6 + 0.14*d6 + 0.12*lg + 0.06*cb6 + 0.06*nn + 0.16*v8d + 0.11*v8l + 0.07*v8c

    r1_cb = 0.50 * np.load(R1 / "val_R292_CB_QSM_d6.npy") + 0.50 * np.load(R1 / "val_R292_CB_QSM_d7.npy")
    r1_xg = 0.42 * np.load(R1 / "val_R292_XGB_BCE_d6.npy") + 0.58 * np.load(R1 / "val_R292_XGB_LG63.npy")
    r2 = np.mean([np.load(R2 / f"val_{k}.npy") for k in ("R292v2_XGB_BCE_d7", "R292v2_XGB_BCE_d8", "R292v2_XGB_LG63", "R292v2_CB_QSM_d7")], axis=0)
    tsg_s = 0.37*np.load(TSG/"TSG1_L1_self/val_delta.npy") + 0.30*np.load(TSG/"TSG2_M4_self/val_delta.npy") + 0.33*np.load(TSG/"TSG5_L3_self/val_delta.npy")
    tsg_e = 0.35*np.load(TSG/"TSG3_L1_6L6M/val_delta.npy") + 0.15*np.load(TSG/"TSG4_M4_6L6M/val_delta.npy") + 0.25*np.load(TSG/"TSG6_L2_6L6M/val_delta.npy") + 0.25*np.load(TSG/"TSG7_M5_6L6M/val_delta.npy")
    lupi = np.mean([zscore(np.load(LUPI/n/"val_scores.npy").astype(np.float64), m_v) - zscore(np.load(f"{o}/val_scores.npy").astype(np.float64), m_v) for n, o in [("LUPI_L2","runs/seq/pod_sync2/L2"),("LUPI_L3","runs/seq/pod_sync2/L3"),("LUPI_M4","runs/takeover/2026-11-17/remote4090/M4")]], axis=0)

    hits_v, _, _ = fixed_hits("val"); neg_v = same_user_repeat_neg_mask("val")
    pathA = s1_v + 0.30 * r1_cb + 0.63 * r1_xg + 0.34 * tsg_s
    pathB = 1.03 * s6_v + 0.85 * r2 + 0.45 * tsg_e
    base_c = 0.75 * pathA + 0.25 * pathB + 0.25 * lupi + 0.90 * cp5
    base_e = base_c + 1e3 * hits_v - 3.0 * neg_v

    # Stage 2 features
    blocks = build_all_global_features()
    evn = json.loads(Path("runs/v042/item_evtype_584m/feature_names.json").read_text())
    Ev = np.load("runs/v042/item_evtype_584m/val_evtype.npy").astype(np.float64)
    ev_v = np.column_stack([np.clip(zscore(Ev[:, evn.index(k)], m_v), -4, 4) for k in ["ev_rat_t3","ev_rat_t7","ev_log_s2","ev_rat_s2","ev_log_s3","ev_rat_s3","ev_log_s9","ev_rat_s9","ev_log_s12","ev_rat_s12"]]).astype(np.float32)
    tn = json.loads(Path("runs/v042/semantic_twin/feature_names.json").read_text())
    Tv = np.load("runs/v042/semantic_twin/val_semantic_twin.npy").astype(np.float64)
    tw_v = np.column_stack([np.clip(zscore(Tv[:, tn.index(k)], m_v), -4, 4) for k in ["twin_max_cos","twin_top5_cos","twin_cnt_085","twin_cos_udiff","twin_cos_hdiff","twin_f1_resid","twin_f5_resid","twin_s9_rate","twin_s12_rate"]]).astype(np.float32)
    K4v_r = np.load("runs/v042/graph_knn_v4/val_graph_knn_v4.npy").astype(np.float64)
    nk4 = json.loads(Path("runs/v042/graph_knn_v4/feature_names.json").read_text())
    K4v = np.column_stack([np.clip(K4v_r[:, nk4.index(k)] / (float(np.std(K4v_r[:, nk4.index(k)])) + 1e-6), -6, 6).astype(np.float32) for k in ["g4_rp3_b75_log","g4_rp3_b90_log","g4_rp3_pow135_b75","g4_rec_rp3_b75","g4_s2_rp3_log","g4_tx2tx_rp3_log","g4_clk_rp3_b75","g4_rp3_hist_m_imp","g4_samecat_rp3_rec"]])
    dv_cl = pl.read_parquet("artifacts/covis/cl_val.parquet")
    c4v = np.column_stack([np.clip(zscore(np.nan_to_num(dv_cl[c].to_numpy().astype(np.float64)), m_v), -4, 4) for c in ["cl_pop","cl_ctr","cl_imp","cl_same32"]]).astype(np.float32)
    rn = json.loads((REB / "feature_names.json").read_text())
    Rv = np.load(REB / "val_resid_eb_533k.npy").astype(np.float64)
    r7v = np.column_stack([np.clip(zscore(Rv[:, rn.index(c)], m_v), -4, 4) for c in ["reb_twin_pmean","reb_twin_max_cos","reb_twin_a8","reb_cat_f12","reb_cat_f5","reb_cl8k_a10","reb_cl8k_same32"]]).astype(np.float32)
    XQv = np.hstack([blocks["v123"][0], blocks["v4"][0], K4v, ev_v, tw_v, c4v, r7v])
    o1, _ = cv_user_qsm(base_e, XQv, XQv[:1], y_v, m_v, reg=4500.0)
    o2, _ = cv_user_qsm(base_e, XQv, XQv[:1], y_v, m_v, reg=6000.0)
    wf1 = fit_qsm_w(base_e, XQv, y_v, m_v, fit_v | tune_v, reg=4500.0)
    wf2 = fit_qsm_w(base_e, XQv, y_v, m_v, fit_v | tune_v, reg=6000.0)
    lin_o = fc(0.55 * o1 + 0.45 * o2, m_v)
    lin_f = fc(0.55 * (XQv @ wf1) + 0.45 * (XQv @ wf2), m_v)

    def lnl(pdir, tag):
        o = fc(np.load(pdir / f"val_{tag}.npy").astype(np.float64), m_v)
        f = np.zeros_like(o); f[r_la] = fc(np.load(pdir / f"fwdlate_{tag}.npy").astype(np.float64), m_v[late_v])
        return o, f
    cb_parts = [(0.42, lnl(NL4,"CB_v4_QSM_d5")), (0.23, lnl(NL4,"CB_v4_QSM_d6")), (0.12, lnl(NL1,"GPU_CB_QSM_d4")), (0.10, lnl(NL1,"GPU_CB_QSM_d5")), (0.13, lnl(NL1,"GPU_CB_QSM_d6"))]
    xg_parts = [(0.28, lnl(NL4,"XGB_v4_BCE_d4")), (0.28, lnl(NL4,"XGB_v4_LG23")), (0.16, lnl(NL1,"GPU_XGB_BCE_d4")), (0.12, lnl(NL1,"GPU_XGB_BCE_d5")), (0.16, lnl(NL1,"GPU_XGB_LG23"))]
    cb_o, cb_f = [sum(w * p[i] for w, p in cb_parts) for i in range(2)]
    xg_o, xg_f = [sum(w * p[i] for w, p in xg_parts) for i in range(2)]
    s2_o = 0.85 * lin_o + 0.25 * cb_o + 0.06 * xg_o
    s2_f = 0.85 * lin_f + 0.25 * cb_f + 0.06 * xg_f

    v43_c, v43_e, v43_fc, v43_fe = base_c + s2_o, base_e + s2_o, base_c + s2_f, base_e + s2_f
    nd0 = ndcg_by_group(y_v, v43_e, m_v, (None,))["ndcg"]
    ndf0 = ndcg_by_group(y_v, v43_fe, m_v, (None,))["ndcg"]
    q0 = [qsm_loss(v43_c, y_v, m_v, mk) for mk in (m_v>0, late_v, llong_v)] + [qsm_loss(v43_fc, y_v, m_v, late_v)]
    print(f"BASE v043 (0.396036 LB): all={nd0.mean():.6f} fit={nd0[fit_v].mean():.5f} tune={nd0[tune_v].mean():.5f} late={nd0[late_v].mean():.5f} FWD->L={ndf0[late_v].mean():.5f} ll={nd0[llong_v].mean():.5f} | QSM all={q0[0]:.5f} late={q0[1]:.5f} fwdL={q0[3]:.5f} ll={q0[2]:.5f}", flush=True)

    def show(tag, dc, df=None):
        if df is None: df = dc
        nd = ndcg_by_group(y_v, v43_e + dc, m_v, (None,))["ndcg"]
        ndf = ndcg_by_group(y_v, v43_fe + df, m_v, (None,))["ndcg"]
        qa = qsm_loss(v43_c + dc, y_v, m_v, m_v>0) - q0[0]
        ql = qsm_loss(v43_c + dc, y_v, m_v, late_v) - q0[1]
        qfl = qsm_loss(v43_fc + df, y_v, m_v, late_v) - q0[3]
        qll = qsm_loss(v43_c + dc, y_v, m_v, llong_v) - q0[2]
        print(f"  {tag:30s} | all={nd.mean()-nd0.mean():+.5f} late={nd[late_v].mean()-nd0[late_v].mean():+.5f} FWD->L={ndf[late_v].mean()-ndf0[late_v].mean():+.5f} ll={nd[llong_v].mean()-nd0[llong_v].mean():+.5f} | dQSM a={qa:+.5f} l={ql:+.5f} fL={qfl:+.5f} ll={qll:+.5f}", flush=True)

    # Leave-one-out from v043!
    show("- R292v1_XGB (-0.4725)", -0.75 * 0.63 * r1_xg)
    show("- R292v1_CB  (-0.2250)", -0.75 * 0.30 * r1_cb)
    show("- R292v2     (-0.2125)", -0.25 * 0.85 * r2)
    show("- TSG_self3  (-0.2550)", -0.75 * 0.34 * tsg_s)
    show("- TSG_6L6M   (-0.1125)", -0.25 * 0.45 * tsg_e)
    show("- ALL R292+TSG", -(0.75*(0.30*r1_cb+0.63*r1_xg+0.34*tsg_s) + 0.25*(0.85*r2+0.45*tsg_e)))
    show("- HALF R292_XGB & R292v2", -0.5 * (0.75*0.63*r1_xg + 0.25*0.85*r2))
    show("- LUPI (-0.25)", -0.25 * lupi)
    show("- Stage2 CB (-0.25)", -0.25 * cb_o, -0.25 * cb_f)
    show("- Stage2 XGB (-0.06)", -0.06 * xg_o, -0.06 * xg_f)
    show("- Stage2 Lin (-0.85)", -0.85 * lin_o, -0.85 * lin_f)
    show("Fresh-center ALL R292+TSG", sum(w * (np.where(fresh_v, x - x[fresh_v].mean(), x - x[~fresh_v].mean()) - x) for w, x in [(0.75*0.30, r1_cb), (0.75*0.63, r1_xg), (0.25*0.85, r2), (0.75*0.34, tsg_s), (0.25*0.45, tsg_e)]))


if __name__ == "__main__":
    main()
