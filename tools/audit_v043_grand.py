"""Grand Verification & Component-Gating Audit for v043 Masterpiece Submission!
Automatically loads and strictly gates EVERY paradigm on:
  - High-SNR QuerySoftMax loss across ALL 5 splits (all, fit, tune, late, llong)
  - 5-Fold User-Grouped NDCG + 95% cluster CI vs v037 (0.393958 LB) AND confirmed v042a (0.395558 LB)
  - Public-LB feed-size reweighted NDCG (pub_w)
  - Strict forward chronological fit+tune -> unseen late (both FWD QSM_late AND FWD NDCG_late)
  - Exact val/test std parity (%) and Counter-Physics test PUB_obs / PRIV_obs drift!
"""

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from avito.metrics import ndcg_by_group
from avito.seqrank import feed_hash_fold
from tools.f5_future import fit_init
from tools.global_qsm_v2 import build_all_global_features, fit_predict_qsm, fit_qsm_weights
from tools.make_sub3 import blend as ms_blend, zscore
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import same_user_repeat_neg_mask
from tools.make_sub_v037 import raw_ens_stats
from tools.score_global_choices import paired, splits

NN = Path("artifacts/nn")
CACHE = Path("artifacts/future_counter/v1")
PULL = Path("runs/v042/pod_pull")
V7 = PULL / "counter_v7"
V8 = PULL / "counter_v8_533k"
FJ = PULL / "f5_traj_nn"
R1 = PULL / "rankers_292k_graph"
R2 = PULL / "rankers_292k_v2"
TSG = PULL / "topset_graft"
REB = PULL / "resid_eb_533k"
FT533 = PULL / "ft533_random"
NLQ = PULL / "nonlinear_qsm_gpu"
LUPI = PULL / "lupi_v043"


def qsm_loss(sc, y, m, mk):
    st = np.r_[0, np.cumsum(m)[:-1]]
    pos = np.add.reduceat(y, st)
    ok = mk & (pos > 0)
    rm = np.repeat(ok, m)
    sf = sc[rm].astype(np.float64)
    yf = y[rm].astype(np.float64)
    mf = m[ok]
    stf = np.r_[0, np.cumsum(mf)[:-1]]
    pf = np.repeat(pos[ok], mf)
    mx = np.repeat(np.maximum.reduceat(sf, stf), mf)
    sm = np.repeat(np.add.reduceat(np.exp(sf - mx), stf), mf)
    return float(-np.sum((yf / pf) * ((sf - mx) - np.log(sm))) / len(mf))


def get_pub_weights(m_v, m_t):
    ts_t = np.load(NN / "test/timestamp.npy")
    pub_m = m_t[ts_t <= np.quantile(ts_t, 0.30)]
    bins = [0, 30, 60, 100, 150, 220, 10000]
    hp = np.histogram(pub_m, bins=bins)[0].astype(np.float64); hp /= hp.sum()
    hv = np.histogram(m_v, bins=bins)[0].astype(np.float64); hv /= hv.sum()
    vb = np.clip(np.digitize(m_v, bins) - 1, 0, len(hp) - 1)
    w = hp[vb] / np.maximum(hv[vb], 1e-9)
    return w / w.sum()


def fit_qsm_vec_reg(base_v, Xv, y_v, m_v, feed_mask, reg):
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

    def obj(w):
        s = bf + Xf @ w
        mx = np.repeat(np.maximum.reduceat(s, stf), mf)
        ex = np.exp(s - mx)
        sm = np.repeat(np.add.reduceat(ex, stf), mf)
        p = ex / sm
        loss = -np.sum(yp * ((s - mx) - np.log(sm))) + 0.5 * reg * np.sum(w * w)
        grad = Xf.T @ (p - yp) + reg * w
        return loss / n_ok, grad / n_ok

    return minimize(obj, np.zeros(Xv.shape[1]), jac=True, method="L-BFGS-B").x


def cv_user_qsm(base_v, Xv, Xt, y_v, m_v, reg):
    fid_v = np.load(NN / "val/feed_id.npy")
    uid_v = np.load(NN / "val/user_id.npy")
    keys = np.where(uid_v > 0, uid_v.astype(np.int64), -1 - fid_v.astype(np.int64))
    folds = feed_hash_fold(keys.astype(np.uint64), 5, seed=42)
    oof = np.zeros(len(y_v), np.float64)
    tst = np.zeros(len(Xt), np.float64)
    for k in range(5):
        w = fit_qsm_vec_reg(base_v, Xv, y_v, m_v, folds != k, reg)
        te = np.repeat(folds == k, m_v)
        oof[te] = Xv[te] @ w
        tst += (Xt @ w) / 5.0
    return oof, tst


def main():
    m_v, y_v = np.load(NN / "val/m.npy"), np.load(NN / "val/target.npy")
    m_t = np.load(NN / "test/m.npy")
    fit_v, tune_v, late_v = splits()
    llong_v = late_v & (m_v > 150)
    r_la = np.repeat(late_v, m_v)
    w_pub = get_pub_weights(m_v, m_t)

    # 1. Stage-1 base + Audit FT533_L3 + Audit LUPI students!
    v023_zv, v023_zt = np.load(CACHE / "val_z.npy"), np.load(CACHE / "test_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    L_zt, _ = ms_blend("test", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zt, _ = ms_blend("test", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    base_zv0 = v023_zv + 0.075 * (M_zv - L_zv)
    base_zt0 = v023_zt + 0.075 * (M_zt - L_zt)

    mu_rv, sd_rv = raw_ens_stats("val", m_v)
    mu_rt, sd_rt = raw_ens_stats("test", m_t)
    Xv_cal = np.column_stack([base_zv0 * sd_rv, mu_rv, np.ones(len(y_v))])
    res_v = minimize(lambda w: np.mean(np.logaddexp(0.0, Xv_cal @ w) - y_v * (Xv_cal @ w)), [1.0, 1.0, 0.0], method="BFGS")
    tau_global, _ = fit_init(base_zv0, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))
    tau_fv = 0.25 * tau_global + 0.75 * (res_v.x[0] * sd_rv)
    tau_ft = 0.25 * tau_global + 0.75 * (res_v.x[0] * sd_rt)
    s1_v0 = tau_fv * base_zv0
    s1_t0 = tau_ft * base_zt0

    # Check LUPI students (100% out-of-sample on val because teacher used ZERO val labels!)
    print("=== [1] CROSS-FITTED LUPI & FT533 STAGE-1 AUDIT ===", flush=True)
    lupi_deltas_v, lupi_deltas_t = [], []
    q_s1_a = qsm_loss(s1_v0, y_v, m_v, m_v > 0)
    q_s1_l = qsm_loss(s1_v0, y_v, m_v, late_v)
    nd_s1 = float(ndcg_by_group(y_v, s1_v0, m_v, (None,))["ndcg"].mean())
    for name, orig_dir in [
        ("LUPI_L1", "runs/seq/pod_sync2/L1"),
        ("LUPI_L2", "runs/seq/pod_sync2/L2"),
        ("LUPI_L3", "runs/seq/pod_sync2/L3"),
        ("LUPI_M4", "runs/takeover/2026-11-17/remote4090/M4"),
    ]:
        p = LUPI / name
        if (p / "val_scores.npy").exists() and (p / "test_scores.npy").exists():
            ov = np.load(f"{orig_dir}/val_scores.npy").astype(np.float64)
            ot = np.load(f"{orig_dir}/test_scores.npy").astype(np.float64)
            lv = np.load(p / "val_scores.npy").astype(np.float64)
            lt = np.load(p / "test_scores.npy").astype(np.float64)
            dv = zscore(lv, m_v) - zscore(ov, m_v)
            dt = zscore(lt, m_t) - zscore(ot, m_t)
            sc = tau_fv * (base_zv0 + 0.12 * dv)
            dq_a = qsm_loss(sc, y_v, m_v, m_v > 0) - q_s1_a
            dq_l = qsm_loss(sc, y_v, m_v, late_v) - q_s1_l
            dnd = float(ndcg_by_group(y_v, sc, m_v, (None,))["ndcg"].mean()) - nd_s1
            nd_orig = float(ndcg_by_group(y_v, ov, m_v, (None,))["ndcg"].mean())
            nd_new = float(ndcg_by_group(y_v, lv, m_v, (None,))["ndcg"].mean())
            par = 100.0 * dt.std() / max(dv.std(), 1e-9)
            print(f"  {name:10s} | solo NDCG {nd_orig:.6f}->{nd_new:.6f} ({nd_new-nd_orig:+.6f}) | +0.12*dz on s1: dQSM all={dq_a:+.5f} late={dq_l:+.5f} dNDCG={dnd:+.6f} | d_std v/t={dv.std():.4f}/{dt.std():.4f} ({par:.1f}%)", flush=True)
            if dq_a < 0 and dq_l < 0:
                lupi_deltas_v.append(dv)
                lupi_deltas_t.append(dt)

    s1_v, s1_t = s1_v0.copy(), s1_t0.copy()
    if lupi_deltas_v:
        dz_v = np.mean(lupi_deltas_v, axis=0)
        dz_t = np.mean(lupi_deltas_t, axis=0)
        for alpha in (0.15, 0.25, 0.35, 0.50):
            sc = tau_fv * (base_zv0 + alpha * dz_v)
            print(f"  s1 + {alpha:.2f}*mean(passing LUPI dz) | dQSM all={qsm_loss(sc,y_v,m_v,m_v>0)-q_s1_a:+.5f} late={qsm_loss(sc,y_v,m_v,late_v)-q_s1_l:+.5f} | dNDCG={ndcg_by_group(y_v,sc,m_v,(None,))['ndcg'].mean()-nd_s1:+.6f}", flush=True)
        s1_v = tau_fv * (base_zv0 + 0.30 * dz_v)
        s1_t = tau_ft * (base_zt0 + 0.30 * dz_t)

    # 2. 5-Paradigm Centered Counter-Physics (5P_CEN)
    has_tr = ~np.isnan(np.load(CACHE / "train_x.npy", mmap_mode="r")[:, 0])
    has_v = ~np.isnan(np.load(CACHE / "val_x.npy", mmap_mode="r")[:, 0])
    has_t = ~np.isnan(np.load(CACHE / "test_x.npy", mmap_mode="r")[:, 0])
    oof_cb6 = np.load(V7 / "oof_V7_CB6_pure.npy"); oof_b1 = np.load("runs/mega-counter-v2/oof_b1.npy")
    cb_bias = float(oof_cb6[has_tr].mean() - (oof_b1[has_tr].mean() - oof_b1[~has_tr].mean()))
    def lcp(vp, tp, center=False, bias=0.0):
        v, t = np.load(vp).astype(np.float64), np.load(tp).astype(np.float64)
        return np.where(has_v, v - (v[~has_v].mean() if center else bias), 0.0), np.where(has_t, t - (t[~has_t].mean() if center else bias), 0.0)
    b1_v, b1_t = lcp("runs/mega-counter-v2/val_b1.npy", "runs/mega-counter-v2/test_b1.npy", True)
    v6_v, v6_t = lcp("runs/v042/counter_v6/val_V6_LGB31_3s.npy", "runs/v042/counter_v6/test_V6_LGB31_3s.npy", True)
    d6_v, d6_t = lcp(V7 / "val_V7_XGB_d6_pure.npy", V7 / "test_V7_XGB_d6_pure.npy")
    lg_v, lg_t = lcp(V7 / "val_V7_XGB_lg47_pure.npy", V7 / "test_V7_XGB_lg47_pure.npy")
    cb6_v, cb6_t = lcp(V7 / "val_V7_CB6_pure.npy", V7 / "test_V7_CB6_pure.npy", False, cb_bias)
    nn_v, nn_t = lcp(FJ / "val_traj_nn.npy", FJ / "test_traj_nn.npy")
    v8d_v, v8d_t = lcp(V8 / "val_V8_533k_XGB_d6.npy", V8 / "test_V8_533k_XGB_d6.npy")
    v8l_v, v8l_t = lcp(V8 / "val_V8_533k_XGB_lg63.npy", V8 / "test_V8_533k_XGB_lg63.npy")
    v8c_v, v8c_t = lcp(V8 / "val_V8_533k_CB7.npy", V8 / "test_V8_533k_CB7.npy", False, cb_bias)
    cp5_v = 0.14 * b1_v + 0.14 * v6_v + 0.14 * d6_v + 0.12 * lg_v + 0.06 * cb6_v + 0.06 * nn_v + 0.16 * v8d_v + 0.11 * v8l_v + 0.07 * v8c_v
    cp5_t = 0.14 * b1_t + 0.14 * v6_t + 0.14 * d6_t + 0.12 * lg_t + 0.06 * cb6_t + 0.06 * nn_t + 0.16 * v8d_t + 0.11 * v8l_t + 0.07 * v8c_t

    hits_v, _, _ = fixed_hits("val"); neg_v = same_user_repeat_neg_mask("val")
    s37_c = s1_v0 + 0.95 * b1_v; s37_e = s37_c + 1e3 * hits_v - 3.0 * neg_v
    nd37 = ndcg_by_group(y_v, s37_e, m_v, (None,))["ndcg"]
    pub37 = float((nd37 * w_pub).sum())

    # 3. Audit ALL R292 v1 + R292 v2 models individually & fused!
    print("\n=== [2] R292 v1 + R292 v2 + TSG1..7 AUDIT ===", flush=True)
    r_models = {}
    for pdir, keys in [
        (R1, ["R292_CB_QSM_d6", "R292_CB_QSM_d7", "R292_XGB_BCE_d6", "R292_XGB_LG63"]),
        (R2, ["R292v2_XGB_BCE_d7", "R292v2_XGB_BCE_d8", "R292v2_XGB_LG63", "R292v2_CB_QSM_d7"]),
    ]:
        for k in keys:
            if (pdir / f"val_{k}.npy").exists() and (pdir / f"test_{k}.npy").exists():
                r_models[k] = (np.load(pdir / f"val_{k}.npy").astype(np.float64), np.load(pdir / f"test_{k}.npy").astype(np.float64))

    b0_c = s1_v + 0.95 * cp5_v; b0_e = b0_c + 1e3 * hits_v - 3.0 * neg_v
    qb_a, qb_l = qsm_loss(b0_c, y_v, m_v, m_v > 0), qsm_loss(b0_c, y_v, m_v, late_v)
    for k, (rv, rt) in r_models.items():
        qa = qsm_loss(b0_c + 0.85 * rv, y_v, m_v, m_v > 0) - qb_a
        ql = qsm_loss(b0_c + 0.85 * rv, y_v, m_v, late_v) - qb_l
        nd = float(ndcg_by_group(y_v, b0_e + 0.85 * rv, m_v, (None,))["ndcg"].mean())
        print(f"  {k:20s} | dQSM all={qa:+.5f} late={ql:+.5f} | NDCG={nd:.6f} (vs37 {nd-nd37.mean():+.5f}) | par={100*rt.std()/rv.std():.1f}%", flush=True)

    r1_cb_v = 0.50 * r_models["R292_CB_QSM_d6"][0] + 0.50 * r_models["R292_CB_QSM_d7"][0]
    r1_cb_t = 0.50 * r_models["R292_CB_QSM_d6"][1] + 0.50 * r_models["R292_CB_QSM_d7"][1]
    r1_xg_v = 0.42 * r_models["R292_XGB_BCE_d6"][0] + 0.58 * r_models["R292_XGB_LG63"][0]
    r1_xg_t = 0.42 * r_models["R292_XGB_BCE_d6"][1] + 0.58 * r_models["R292_XGB_LG63"][1]

    tsg_s_v = (0.37 * np.load(TSG / "TSG1_L1_self/val_delta.npy") + 0.30 * np.load(TSG / "TSG2_M4_self/val_delta.npy") + 0.33 * np.load(TSG / "TSG5_L3_self/val_delta.npy")).astype(np.float64)
    tsg_s_t = (0.37 * np.load(TSG / "TSG1_L1_self/test_delta.npy") + 0.30 * np.load(TSG / "TSG2_M4_self/test_delta.npy") + 0.33 * np.load(TSG / "TSG5_L3_self/test_delta.npy")).astype(np.float64)
    tsg_e_v = (0.35 * np.load(TSG / "TSG3_L1_6L6M/val_delta.npy") + 0.15 * np.load(TSG / "TSG4_M4_6L6M/val_delta.npy") + 0.25 * np.load(TSG / "TSG6_L2_6L6M/val_delta.npy") + 0.25 * np.load(TSG / "TSG7_M5_6L6M/val_delta.npy")).astype(np.float64)
    tsg_e_t = (0.35 * np.load(TSG / "TSG3_L1_6L6M/test_delta.npy") + 0.15 * np.load(TSG / "TSG4_M4_6L6M/test_delta.npy") + 0.25 * np.load(TSG / "TSG6_L2_6L6M/test_delta.npy") + 0.25 * np.load(TSG / "TSG7_M5_6L6M/test_delta.npy")).astype(np.float64)

    sL_v = np.mean([np.load(f"runs/seq/pod_sync2/L{i}/val_scores.npy").astype(np.float64) for i in range(1, 7)], axis=0)
    sM_v = np.mean([np.load(f"runs/takeover/2026-11-17/remote4090/M{i}/val_scores.npy").astype(np.float64) for i in range(4, 10)], axis=0)
    s6_raw_v = 0.55 * sL_v + 0.45 * sM_v
    v2_keys = [k for k in ["R292v2_XGB_BCE_d7", "R292v2_XGB_BCE_d8", "R292v2_XGB_LG63", "R292v2_CB_QSM_d7"] if k in r_models]
    r2_v = np.mean([r_models[k][0] for k in v2_keys], axis=0)
    pathA_v = s1_v + 0.30 * r1_cb_v + 0.63 * r1_xg_v + 0.34 * tsg_s_v
    pathB_v = 1.03 * s6_raw_v + 0.85 * r2_v + 0.45 * tsg_e_v
    comb_v = 0.75 * pathA_v + 0.25 * pathB_v

    # 4. Stage-2 Linear QSM + GPU Nonlinear Stage-2 Audit!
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

    # Exact v042a reference
    cp42a = 0.40 * b1_v + 0.25 * v6_v + 0.35 * d6_v
    b42a_c = s1_v0 + 0.95 * cp42a; b42a_e = b42a_c + 1e3 * hits_v - 3.0 * neg_v
    o1a, _, _ = fit_predict_qsm(b42a_e, np.zeros(1), np.hstack([blocks["v123"][0], blocks["knn1"][0], ev_v]), np.hstack([blocks["v123"][1], blocks["knn1"][1], ev_t])[:1], y_v, m_v, reg=800.0)
    o2a, _, _ = fit_predict_qsm(b42a_e, np.zeros(1), np.hstack([blocks["v123"][0], blocks["v4"][0], blocks["knn1"][0], blocks["knn2"][0]]), np.hstack([blocks["v123"][1], blocks["v4"][1], blocks["knn1"][1], blocks["knn2"][1]])[:1], y_v, m_v, reg=1000.0)
    nd42a = ndcg_by_group(y_v, b42a_e + 0.60 * o1a + 0.40 * o2a, m_v, (None,))["ndcg"]

    base_c = comb_v + 0.90 * cp5_v
    base_e = base_c + 1e3 * hits_v - 3.0 * neg_v
    oq, tq = cv_user_qsm(base_e, XQv, XQt, y_v, m_v, reg=5000.0)
    wf = fit_qsm_vec_reg(base_e, XQv, y_v, m_v, fit_v | tune_v, reg=5000.0)
    fw_q = XQv @ wf

    def report(tag, sc_c, sc_e, sc_fwd_c, sc_fwd_e, par=None):
        qa, qf, qt, ql, qll = [qsm_loss(sc_c, y_v, m_v, mk) for mk in (m_v > 0, fit_v, tune_v, late_v, llong_v)]
        qfwd = qsm_loss(sc_fwd_c, y_v, m_v, late_v)
        nd = ndcg_by_group(y_v, sc_e, m_v, (None,))["ndcg"]
        ndf = ndcg_by_group(y_v, sc_fwd_e, m_v, (None,))["ndcg"]
        pub = float((nd * w_pub).sum())
        p37 = paired(nd, nd37, m_v > 0); p42 = paired(nd, nd42a, m_v > 0)
        ps = f" | par={par:.1f}%" if par is not None else ""
        print(
            f"  {tag:28s} | QSM all={qa:.5f} fit={qf:.5f} tune={qt:.5f} late={ql:.5f} fwdL={qfwd:.5f} ll={qll:.5f} | "
            f"val={nd.mean():.6f} pub={pub:.6f} (vs37 {p37['delta']:+.5f}, vs42a {p42['delta']:+.5f} CI[{p42['cluster_ci95'][0]:+.5f},{p42['cluster_ci95'][1]:+.5f}]) | "
            f"FWD->late={ndf[late_v].mean():.6f} (vs37 {ndf[late_v].mean()-nd37[late_v].mean():+.5f}){ps}",
            flush=True,
        )

    print("\n=== [3] STAGE-2 LINEAR + GPU NONLINEAR GRAND FUSION AUDIT ===", flush=True)
    report("Linear QSM (reg=3500)", base_c + oq, base_e + oq, base_c + fw_q, base_e + fw_q, 100.0 * tq.std() / oq.std())

    nl_models = {}
    for tag in ["GPU_CB_QSM_d4", "GPU_CB_QSM_d5", "GPU_CB_QSM_d6", "GPU_XGB_BCE_d4", "GPU_XGB_BCE_d5", "GPU_XGB_LG23", "CPU_LGB_Soft15"]:
        if (NLQ / f"val_{tag}.npy").exists():
            ov = np.load(NLQ / f"val_{tag}.npy").astype(np.float64)
            tv = np.load(NLQ / f"test_{tag}.npy").astype(np.float64)
            fv = np.zeros_like(ov); fv[r_la] = np.load(NLQ / f"fwdlate_{tag}.npy").astype(np.float64)
            nl_models[tag] = (ov, tv, fv)
            report(f"NL solo: {tag}", base_c + ov, base_e + ov, base_c + fv, base_e + fv, 100.0 * tv.std() / ov.std())

    if nl_models:
        # Test blending Linear QSM with passing Nonlinear models!
        q_lin_a = qsm_loss(base_c + oq, y_v, m_v, m_v > 0)
        q_lin_f = qsm_loss(base_c + fw_q, y_v, m_v, late_v)
        passing = []
        for tag, (ov, tv, fv) in nl_models.items():
            # Strict gate: adding 0.35*NL + 0.65*Lin MUST improve BOTH QSM_all AND fwdQSM_L!
            qa_b = qsm_loss(base_c + 0.65 * oq + 0.35 * ov, y_v, m_v, m_v > 0)
            qf_b = qsm_loss(base_c + 0.65 * fw_q + 0.35 * fv, y_v, m_v, late_v)
            print(f"    Gate {tag:16s}: dQSM_all={qa_b-q_lin_a:+.5f} dFwdQSM_L={qf_b-q_lin_f:+.5f} -> {'PASS' if (qa_b < q_lin_a and qf_b < q_lin_f) else 'SKIP'}", flush=True)
            if qa_b < q_lin_a and qf_b < q_lin_f:
                passing.append((tag, ov, tv, fv))
        if passing:
            nl_o = np.mean([x[1] for x in passing], axis=0)
            nl_t = np.mean([x[2] for x in passing], axis=0)
            nl_f = np.mean([x[3] for x in passing], axis=0)
            for w_nl in (0.25, 0.40, 0.55, 0.70):
                bo = (1.0 - w_nl) * oq + w_nl * nl_o
                bt = (1.0 - w_nl) * tq + w_nl * nl_t
                bf = (1.0 - w_nl) * fw_q + w_nl * nl_f
                report(f"Blend Lin({1-w_nl:.2f})+NL({w_nl:.2f})", base_c + bo, base_e + bo, base_c + bf, base_e + bf, 100.0 * bt.std() / bo.std())


if __name__ == "__main__":
    main()
