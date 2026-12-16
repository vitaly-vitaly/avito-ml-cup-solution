"""Test Differential-Regularization Stage-2 QSM + FT533_L3 audit on top of 5P_CEN + R292_4 + TSG7!"""
import json
from pathlib import Path
import numpy as np
import polars as pl
from scipy.optimize import minimize

from avito.metrics import ndcg_by_group
from avito.seqrank import feed_hash_fold
from tools.f5_future import fit_init
from tools.global_qsm_v2 import build_all_global_features
from tools.make_sub3 import blend as ms_blend, zscore
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import same_user_repeat_neg_mask
from tools.make_sub_v037 import raw_ens_stats
from tools.score_global_choices import paired, splits

NN = Path("artifacts/nn"); CACHE = Path("artifacts/future_counter/v1")
V7 = Path("runs/v042/pod_pull/counter_v7"); V8 = Path("runs/v042/pod_pull/counter_v8_533k")
FJ = Path("runs/v042/pod_pull/f5_traj_nn"); R292 = Path("runs/v042/pod_pull/rankers_292k_graph")
TSG = Path("runs/v042/pod_pull/topset_graft"); REB = Path("runs/v042/pod_pull/resid_eb_533k")
FT533 = Path("runs/v042/pod_pull/ft533_random")


def qsm_loss(sc, y, m, mk):
    st = np.r_[0, np.cumsum(m)[:-1]]; pos = np.add.reduceat(y, st); ok = mk & (pos > 0); rm = np.repeat(ok, m)
    sf = sc[rm].astype(np.float64); yf = y[rm].astype(np.float64); mf = m[ok]; stf = np.r_[0, np.cumsum(mf)[:-1]]
    pf = np.repeat(pos[ok], mf); mx = np.repeat(np.maximum.reduceat(sf, stf), mf); sm = np.repeat(np.add.reduceat(np.exp(sf - mx), stf), mf)
    return float(-np.sum((yf / pf) * ((sf - mx) - np.log(sm))) / len(mf))


def fit_qsm_vec_reg(base_v, Xv, y_v, m_v, feed_mask, reg_vec):
    """Exact L-BFGS QuerySoftMax with per-feature L2 regularization vector reg_vec!"""
    st = np.r_[0, np.cumsum(m_v)[:-1]]
    pos = np.add.reduceat(y_v, st)
    ok = feed_mask & (pos > 0)
    rm = np.repeat(ok, m_v)
    bf = base_v[rm].astype(np.float64)
    Xf = Xv[rm].astype(np.float64)
    yf = y_v[rm].astype(np.float64)
    mf = m_v[ok]
    stf = np.r_[0, np.cumsum(mf)[:-1]]
    pf = np.repeat(pos[ok], mf)
    yp = yf / pf
    n_ok = float(len(mf))
    rv = np.asarray(reg_vec, dtype=np.float64)

    def obj(w):
        s = bf + Xf @ w
        mx = np.repeat(np.maximum.reduceat(s, stf), mf)
        ex = np.exp(s - mx)
        sm = np.repeat(np.add.reduceat(ex, stf), mf)
        p = ex / sm
        loss = -np.sum(yp * ((s - mx) - np.log(sm))) + 0.5 * np.sum(rv * w * w)
        grad = Xf.T @ (p - yp) + rv * w
        return loss / n_ok, grad / n_ok

    res = minimize(obj, np.zeros(Xv.shape[1]), jac=True, method="L-BFGS-B")
    return res.x


def cv_qsm_vec_reg(base_v, Xv, Xt, y_v, m_v, reg_vec):
    fid_v = np.load(NN / "val/feed_id.npy")
    uid_v = np.load(NN / "val/user_id.npy")
    keys = np.where(uid_v > 0, uid_v.astype(np.int64), -1 - fid_v.astype(np.int64))
    folds = feed_hash_fold(keys.astype(np.uint64), 5, seed=42)
    oof = np.zeros(len(y_v), np.float64)
    tst = np.zeros(len(Xt), np.float64)
    for k in range(5):
        w = fit_qsm_vec_reg(base_v, Xv, y_v, m_v, folds != k, reg_vec)
        te = np.repeat(folds == k, m_v)
        oof[te] = Xv[te] @ w
        tst += (Xt @ w) / 5.0
    return oof, tst


def main():
    m_v, y_v = np.load(NN / "val/m.npy"), np.load(NN / "val/target.npy")
    m_t = np.load(NN / "test/m.npy")
    fit_v, tune_v, late_v = splits(); llong_v = late_v & (m_v > 150)

    v023_zv = np.load(CACHE / "val_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    bz = v023_zv + 0.075 * (M_zv - L_zv)
    mu_rv, sd_rv = raw_ens_stats("val", m_v)
    Xv_c = np.column_stack([bz * sd_rv, mu_rv, np.ones(len(y_v))])
    w_c = minimize(lambda w: np.mean(np.logaddexp(0, Xv_c @ w) - y_v * (Xv_c @ w)), [1, 1, 0], method="BFGS").x
    tg, _ = fit_init(bz, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))
    tau_fv = 0.25 * tg + 0.75 * (w_c[0] * sd_rv)
    s1 = tau_fv * bz

    # 1. Audit FT533_L3 if pulled!
    if (FT533 / "FT533_L3/val_scores.npy").exists():
        l3_o = np.load("runs/seq/pod_sync2/L3/val_scores.npy").astype(np.float64)
        l3_f = np.load(FT533 / "FT533_L3/val_scores.npy").astype(np.float64)
        l3_ft = np.load(FT533 / "FT533_L3/test_scores.npy").astype(np.float64)
        l3_ot = np.load("runs/seq/pod_sync2/L3/test_scores.npy").astype(np.float64)
        print("=== [1] FT533_L3 (soft=False) AUDIT ===", flush=True)
        print(f"  L3 orig : QSM all={qsm_loss(l3_o,y_v,m_v,m_v>0):.5f} late={qsm_loss(l3_o,y_v,m_v,late_v):.5f} NDCG={ndcg_by_group(y_v,l3_o,m_v,(None,))['ndcg'].mean():.6f}")
        print(f"  FT533_L3: QSM all={qsm_loss(l3_f,y_v,m_v,m_v>0):.5f} late={qsm_loss(l3_f,y_v,m_v,late_v):.5f} NDCG={ndcg_by_group(y_v,l3_f,m_v,(None,))['ndcg'].mean():.6f} | corr={np.corrcoef(l3_o,l3_f)[0,1]:.4f} | par={100*l3_ft.std()/l3_f.std():.1f}% vs orig {100*l3_ot.std()/l3_o.std():.1f}%", flush=True)
        # Check adding z(FT533_L3) - z(L3) to s1!
        d_l3 = zscore(l3_f, m_v) - zscore(l3_o, m_v)
        for alpha in (0.04, 0.08, 0.12):
            sc = tau_fv * (bz + alpha * d_l3)
            print(f"  s1 + {alpha:.2f}*d(FT533_L3): dQSM all={qsm_loss(sc,y_v,m_v,m_v>0)-qsm_loss(s1,y_v,m_v,m_v>0):+.5f} late={qsm_loss(sc,y_v,m_v,late_v)-qsm_loss(s1,y_v,m_v,late_v):+.5f} | dNDCG={ndcg_by_group(y_v,sc,m_v,(None,))['ndcg'].mean()-ndcg_by_group(y_v,s1,m_v,(None,))['ndcg'].mean():+.6f}", flush=True)

    # 2. Differential Regularization QSM Audit!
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

    X_old_v = np.hstack([blocks["v123"][0], K4v, ev_v])
    X_old_t = np.hstack([blocks["v123"][1], K4t, ev_t])
    X_new_v = np.hstack([tw_v, c4v, r7v])
    X_new_t = np.hstack([tw_t, c4t, r7t])
    Xv = np.hstack([X_old_v, X_new_v])
    Xt = np.hstack([X_old_t, X_new_t])
    n_old, n_new = X_old_v.shape[1], X_new_v.shape[1]

    bv_c = s1 + 0.95 * cp5_cen + 0.80 * r292 + 0.45 * tsg7
    bv_e = bv_c + 1e3 * hits_v - 3.0 * neg_v
    print("\n=== [2] DIFFERENTIAL-REG STAGE-2 QSM (old=v123+K4+ev vs new=tw+c4+r7) ===", flush=True)
    for r_old, r_new in [(3000, 3000), (4500, 4500), (4500, 1500), (6000, 1500), (6000, 2000), (8000, 2000)]:
        rvec = np.r_[np.full(n_old, r_old), np.full(n_new, r_new)]
        oq, tq = cv_qsm_vec_reg(bv_e, Xv, Xt, y_v, m_v, rvec)
        wf = fit_qsm_vec_reg(bv_e, Xv, y_v, m_v, fit_v | tune_v, rvec)
        fw = Xv @ wf
        ndo = ndcg_by_group(y_v, bv_e + oq, m_v, (None,))["ndcg"]
        ndf = ndcg_by_group(y_v, bv_e + fw, m_v, (None,))["ndcg"]
        print(
            f"  reg=({r_old:4d},{r_new:4d}) | QSM all={qsm_loss(bv_c+oq,y_v,m_v,m_v>0):.5f} late={qsm_loss(bv_c+oq,y_v,m_v,late_v):.5f} "
            f"fwdL={qsm_loss(bv_c+fw,y_v,m_v,late_v):.5f} ll={qsm_loss(bv_c+oq,y_v,m_v,llong_v):.5f} | "
            f"val={ndo.mean():.6f} (vs37 {ndo.mean()-nd37.mean():+.5f}) | "
            f"FWD->late={ndf[late_v].mean():.6f} (vs37 {ndf[late_v].mean()-nd37[late_v].mean():+.5f}) | par={100*tq.std()/oq.std():.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
