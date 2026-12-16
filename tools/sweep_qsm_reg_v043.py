"""Sweep Stage-2 QSM regularization on 5P_CEN + R292_4 + TSG7 (QSM_all/fit/tune/late/llong + NDCG + FWD->late)!"""
import json
from pathlib import Path
import numpy as np
import polars as pl
from scipy.optimize import minimize

from avito.metrics import ndcg_by_group
from tools.f5_future import fit_init
from tools.global_qsm_v2 import build_all_global_features, fit_predict_qsm, fit_qsm_weights
from tools.make_sub3 import blend as ms_blend, zscore
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import same_user_repeat_neg_mask
from tools.make_sub_v037 import raw_ens_stats
from tools.score_global_choices import paired, splits

NN = Path("artifacts/nn"); CACHE = Path("artifacts/future_counter/v1")
V7 = Path("runs/v042/pod_pull/counter_v7"); V8 = Path("runs/v042/pod_pull/counter_v8_533k")
FJ = Path("runs/v042/pod_pull/f5_traj_nn"); R292 = Path("runs/v042/pod_pull/rankers_292k_graph")
TSG = Path("runs/v042/pod_pull/topset_graft"); REB = Path("runs/v042/pod_pull/resid_eb_533k")


def qsm(sc, y_v, m_v, mk):
    st = np.r_[0, np.cumsum(m_v)[:-1]]; pos = np.add.reduceat(y_v, st); ok = mk & (pos > 0); rm = np.repeat(ok, m_v)
    sf = sc[rm].astype(np.float64); yf = y_v[rm].astype(np.float64); mf = m_v[ok]; stf = np.r_[0, np.cumsum(mf)[:-1]]
    pf = np.repeat(pos[ok], mf); mx = np.repeat(np.maximum.reduceat(sf, stf), mf); sm = np.repeat(np.add.reduceat(np.exp(sf - mx), stf), mf)
    return float(-np.sum((yf / pf) * ((sf - mx) - np.log(sm))) / len(mf))


def main():
    m_v, y_v = np.load(NN / "val/m.npy"), np.load(NN / "val/target.npy")
    m_t = np.load(NN / "test/m.npy")
    fit_v, tune_v, late_v = splits(); llong_v = late_v & (m_v > 150)

    v023_zv = np.load(CACHE / "val_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    bz = v023_zv + 0.075 * (M_zv - L_zv)
    mu_rv, sd_rv = raw_ens_stats("val", m_v)
    Xv = np.column_stack([bz * sd_rv, mu_rv, np.ones(len(y_v))])
    w = minimize(lambda w: np.mean(np.logaddexp(0, Xv @ w) - y_v * (Xv @ w)), [1, 1, 0], method="BFGS").x
    tg, _ = fit_init(bz, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))
    s1 = (0.25 * tg + 0.75 * (w[0] * sd_rv)) * bz

    has_tr = ~np.isnan(np.load(CACHE / "train_x.npy", mmap_mode="r")[:, 0])
    has_v = ~np.isnan(np.load(CACHE / "val_x.npy", mmap_mode="r")[:, 0])
    oof_cb6 = np.load(V7 / "oof_V7_CB6_pure.npy"); oof_b1 = np.load("runs/mega-counter-v2/oof_b1.npy")
    cb_bias = float(oof_cb6[has_tr].mean() - (oof_b1[has_tr].mean() - oof_b1[~has_tr].mean()))

    def zc(p, center=False, bias=0.0):
        a = np.load(p).astype(np.float64)
        return np.where(has_v, a - (a[~has_v].mean() if center else bias), 0.0)

    b1 = zc("runs/mega-counter-v2/val_b1.npy", True)
    cp5_cen = (
        0.14 * b1 + 0.14 * zc("runs/v042/counter_v6/val_V6_LGB31_3s.npy", True)
        + 0.14 * zc(V7 / "val_V7_XGB_d6_pure.npy") + 0.12 * zc(V7 / "val_V7_XGB_lg47_pure.npy")
        + 0.06 * zc(V7 / "val_V7_CB6_pure.npy", False, cb_bias) + 0.06 * zc(FJ / "val_traj_nn.npy")
        + 0.16 * zc(V8 / "val_V8_533k_XGB_d6.npy") + 0.11 * zc(V8 / "val_V8_533k_XGB_lg63.npy")
        + 0.07 * zc(V8 / "val_V8_533k_CB7.npy", False, cb_bias)
    )
    hits_v, _, _ = fixed_hits("val"); neg_v = same_user_repeat_neg_mask("val")
    s37_e = s1 + 0.95 * b1 + 1e3 * hits_v - 3.0 * neg_v
    nd37 = ndcg_by_group(y_v, s37_e, m_v, (None,))["ndcg"]

    r292 = (
        0.22 * np.load(R292 / "val_R292_CB_QSM_d6.npy") + 0.20 * np.load(R292 / "val_R292_CB_QSM_d7.npy")
        + 0.24 * np.load(R292 / "val_R292_XGB_BCE_d6.npy") + 0.34 * np.load(R292 / "val_R292_XGB_LG63.npy")
    ).astype(np.float64)
    tsg7 = (
        0.22 * np.load(TSG / "TSG1_L1_self/val_delta.npy") + 0.18 * np.load(TSG / "TSG2_M4_self/val_delta.npy")
        + 0.20 * np.load(TSG / "TSG5_L3_self/val_delta.npy") + 0.14 * np.load(TSG / "TSG3_L1_6L6M/val_delta.npy")
        + 0.06 * np.load(TSG / "TSG4_M4_6L6M/val_delta.npy") + 0.10 * np.load(TSG / "TSG6_L2_6L6M/val_delta.npy")
        + 0.10 * np.load(TSG / "TSG7_M5_6L6M/val_delta.npy")
    ).astype(np.float64)

    blocks = build_all_global_features()
    evn = json.loads(Path("runs/v042/item_evtype_584m/feature_names.json").read_text())
    Ev = np.load("runs/v042/item_evtype_584m/val_evtype.npy").astype(np.float64)
    keep_ev = ["ev_rat_t3", "ev_rat_t7", "ev_log_s2", "ev_rat_s2", "ev_log_s3", "ev_rat_s3", "ev_log_s9", "ev_rat_s9", "ev_log_s12", "ev_rat_s12"]
    ev_v = np.column_stack([np.clip(zscore(Ev[:, evn.index(k)], m_v), -4, 4) for k in keep_ev]).astype(np.float32)
    tn = json.loads(Path("runs/v042/semantic_twin/feature_names.json").read_text())
    Tv = np.load("runs/v042/semantic_twin/val_semantic_twin.npy").astype(np.float64)
    keep_tw = ["twin_max_cos", "twin_top5_cos", "twin_cnt_085", "twin_cos_udiff", "twin_cos_hdiff", "twin_f1_resid", "twin_f5_resid", "twin_s9_rate", "twin_s12_rate"]
    tw_v = np.column_stack([np.clip(zscore(Tv[:, tn.index(k)], m_v), -4, 4) for k in keep_tw]).astype(np.float32)
    K4v_r = np.load("runs/v042/graph_knn_v4/val_graph_knn_v4.npy").astype(np.float64)
    nk4 = json.loads(Path("runs/v042/graph_knn_v4/feature_names.json").read_text())
    k4_keep = ["g4_rp3_b75_log", "g4_rp3_b90_log", "g4_rp3_pow135_b75", "g4_rec_rp3_b75", "g4_s2_rp3_log", "g4_tx2tx_rp3_log", "g4_clk_rp3_b75", "g4_rp3_hist_m_imp", "g4_samecat_rp3_rec"]
    K4v = np.column_stack([np.clip(K4v_r[:, nk4.index(k)] / (float(np.std(K4v_r[:, nk4.index(k)])) + 1e-6), -6, 6).astype(np.float32) for k in k4_keep])
    dv_cl = pl.read_parquet("artifacts/covis/cl_val.parquet")
    c4v = np.column_stack([np.clip(zscore(np.nan_to_num(dv_cl[c].to_numpy().astype(np.float64)), m_v), -4, 4) for c in ["cl_pop", "cl_ctr", "cl_imp", "cl_same32"]]).astype(np.float32)
    rn = json.loads((REB / "feature_names.json").read_text())
    Rv = np.load(REB / "val_resid_eb_533k.npy").astype(np.float64)
    r6v = np.column_stack([np.clip(zscore(Rv[:, rn.index(c)], m_v), -4, 4) for c in ["reb_twin_pmean", "reb_twin_max_cos", "reb_cat_f12", "reb_cat_f5", "reb_cl8k_a10", "reb_cl8k_same32"]]).astype(np.float32)
    XQv = np.hstack([blocks["v123"][0], K4v, ev_v, tw_v, c4v, r6v])

    bv_c = s1 + 0.95 * cp5_cen + 0.80 * r292 + 0.45 * tsg7
    bv_e = bv_c + 1e3 * hits_v - 3.0 * neg_v
    nd_b = ndcg_by_group(y_v, bv_e, m_v, (None,))["ndcg"]
    print(f"BASE (5P_CEN + 0.80*R292_4 + 0.45*TSG7, NO QSM): QSM_all={qsm(bv_c,y_v,m_v,m_v>0):.5f} late={qsm(bv_c,y_v,m_v,late_v):.5f} ll={qsm(bv_c,y_v,m_v,llong_v):.5f} | val={nd_b.mean():.6f} late={nd_b[late_v].mean():.6f}", flush=True)
    for reg in (1100.0, 2000.0, 3000.0, 4500.0, 6500.0):
        oq, _, _ = fit_predict_qsm(bv_e, np.zeros(1), XQv, XQv[:1], y_v, m_v, reg=reg)
        wf = fit_qsm_weights(bv_e, XQv, y_v, m_v, fit_v | tune_v, reg=reg)
        fw = XQv @ wf
        ndo = ndcg_by_group(y_v, bv_e + oq, m_v, (None,))["ndcg"]
        ndf = ndcg_by_group(y_v, bv_e + fw, m_v, (None,))["ndcg"]
        p37 = paired(ndo, nd37, m_v > 0)
        d37 = p37["delta"]
        print(
            f"  reg={reg:5.0f} | QSM all={qsm(bv_c+oq,y_v,m_v,m_v>0):.5f} late={qsm(bv_c+oq,y_v,m_v,late_v):.5f} "
            f"fwdL={qsm(bv_c+fw,y_v,m_v,late_v):.5f} ll={qsm(bv_c+oq,y_v,m_v,llong_v):.5f} | "
            f"val={ndo.mean():.6f} (vs37 {d37:+.5f}) | "
            f"FWD->late={ndf[late_v].mean():.6f} (vs37 {ndf[late_v].mean()-nd37[late_v].mean():+.5f}, ll {ndf[llong_v].mean()-nd37[llong_v].mean():+.5f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
