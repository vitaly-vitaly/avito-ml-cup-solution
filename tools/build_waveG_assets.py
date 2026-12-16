"""Build Wave G GPU Assets locally (30s):
  1. v043_nonlinear_bundle.npz: Zero-Drift Stage-2 Nonlinear Residual Reranker bundle on top of
     5P_CEN Counter-Physics + R292 v1+v2 + TSG1..7 + FT533_L3, carrying ALL orthogonal feature banks
     (Global v1..v4 + Graph KNN v4 + Twin-Bridged Graph KNN TGK + 584M ev10 + Semantic-Twin + cl4 +
     reb_TWIN_CL 533k Residual EB + cross-paradigm disagreement & safe slate context)!
  2. teacher_test_v043.npy: 100% ZERO-VAL-LABEL Privileged Teacher on test (exact native SeqRanker
     soft=False log-odds scale = 6L+6M + 0.95*5P_CEN + 0.85*R292_v1v2 + 0.45*TSG7 + 5.0*hits - 3.0*neg)
     for Cross-Fitted User-Grouped LUPI Student Training (L1, L2, L3, M4)!
"""

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from tools.f5_future import fit_init
from tools.global_qsm_v2 import build_all_global_features
from tools.make_sub3 import blend as ms_blend, zscore
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import same_user_repeat_neg_mask
from tools.make_sub_v037 import raw_ens_stats

NN = Path("artifacts/nn")
CACHE = Path("artifacts/future_counter/v1")
V7 = Path("runs/v042/pod_pull/counter_v7")
V8 = Path("runs/v042/pod_pull/counter_v8_533k")
FJ = Path("runs/v042/pod_pull/f5_traj_nn")
R292 = Path("runs/v042/pod_pull/rankers_292k_graph")
R292V2 = Path("runs/v042/pod_pull/rankers_292k_v2")
TSG = Path("runs/v042/pod_pull/topset_graft")
REB = Path("runs/v042/pod_pull/resid_eb_533k")
FT533 = Path("runs/v042/pod_pull/ft533_random")
OUT = Path("runs/v042/waveG_assets")


def feed_z(x, m):
    st = np.r_[0, np.cumsum(m)[:-1]]
    x64 = x.astype(np.float64)
    mu = np.repeat(np.add.reduceat(x64, st) / m, m)
    sd = np.repeat(np.sqrt(np.add.reduceat((x64 - mu) ** 2, st) / m), m) + 1e-6
    return np.clip((x64 - mu) / sd, -5.0, 5.0).astype(np.float32)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m_v, y_v = np.load(NN / "val/m.npy"), np.load(NN / "val/target.npy")
    m_t = np.load(NN / "test/m.npy")
    uid_v, fid_v = np.load(NN / "val/user_id.npy"), np.load(NN / "val/feed_id.npy")

    # 1. Stage-1 calibrated base (+ FT533_L3 gentle improvement!)
    v023_zv, v023_zt = np.load(CACHE / "val_z.npy"), np.load(CACHE / "test_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    L_zt, _ = ms_blend("test", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zt, _ = ms_blend("test", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    base_zv = v023_zv + 0.075 * (M_zv - L_zv)
    base_zt = v023_zt + 0.075 * (M_zt - L_zt)

    # Raw 6L+6M in native SeqRanker soft=False log-odds space (for ZERO-VAL-LABEL Pathway B & LUPI teacher!)
    sL_v = np.mean([np.load(f"runs/seq/pod_sync2/L{i}/val_scores.npy").astype(np.float64) for i in range(1, 7)], axis=0)
    sM_v = np.mean([np.load(f"runs/takeover/2026-11-17/remote4090/M{i}/val_scores.npy").astype(np.float64) for i in range(4, 10)], axis=0)
    s6_raw_v = 0.55 * sL_v + 0.45 * sM_v
    sL_t = np.mean([np.load(f"runs/seq/pod_sync2/L{i}/test_scores.npy").astype(np.float64) for i in range(1, 7)], axis=0)
    sM_t = np.mean([np.load(f"runs/takeover/2026-11-17/remote4090/M{i}/test_scores.npy").astype(np.float64) for i in range(4, 10)], axis=0)
    s6_raw_t = 0.55 * sL_t + 0.45 * sM_t

    # Add FT533_L3 gentle lift (+0.08 * delta z) if present
    if (FT533 / "FT533_L3/val_scores.npy").exists():
        l3_ov = np.load("runs/seq/pod_sync2/L3/val_scores.npy").astype(np.float64)
        l3_ot = np.load("runs/seq/pod_sync2/L3/test_scores.npy").astype(np.float64)
        l3_fv = np.load(FT533 / "FT533_L3/val_scores.npy").astype(np.float64)
        l3_ft = np.load(FT533 / "FT533_L3/test_scores.npy").astype(np.float64)
        base_zv = base_zv + 0.08 * (zscore(l3_fv, m_v) - zscore(l3_ov, m_v))
        base_zt = base_zt + 0.08 * (zscore(l3_ft, m_t) - zscore(l3_ot, m_t))
        s6_raw_v = s6_raw_v + 0.09 * (l3_fv - l3_ov)
        s6_raw_t = s6_raw_t + 0.09 * (l3_ft - l3_ot)

    mu_rv, sd_rv = raw_ens_stats("val", m_v)
    mu_rt, sd_rt = raw_ens_stats("test", m_t)
    Xv_cal = np.column_stack([base_zv * sd_rv, mu_rv, np.ones(len(y_v))])
    res_v = minimize(lambda w: np.mean(np.logaddexp(0.0, Xv_cal @ w) - y_v * (Xv_cal @ w)), [1.0, 1.0, 0.0], method="BFGS")
    tau_global, _ = fit_init(base_zv, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))
    tau_fv = 0.25 * tau_global + 0.75 * (res_v.x[0] * sd_rv)
    tau_ft = 0.25 * tau_global + 0.75 * (res_v.x[0] * sd_rt)
    s1_v, s1_t = tau_fv * base_zv, tau_ft * base_zt

    # 2. Zero-Drift 5-Paradigm Grand Counter-Physics (5P_CEN: PUB_obs = +0.0000!)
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

    # 3. 292k Multi-Paradigm Zero-Val-Label Rankers (Optimal fit+tune calibrated weights: R292 v1 + TSG_self3 + TSG_6L6M4!)
    r1_cb_v = 0.50 * np.load(R292 / "val_R292_CB_QSM_d6.npy").astype(np.float64) + 0.50 * np.load(R292 / "val_R292_CB_QSM_d7.npy").astype(np.float64)
    r1_cb_t = 0.50 * np.load(R292 / "test_R292_CB_QSM_d6.npy").astype(np.float64) + 0.50 * np.load(R292 / "test_R292_CB_QSM_d7.npy").astype(np.float64)
    r1_xg_v = 0.42 * np.load(R292 / "val_R292_XGB_BCE_d6.npy").astype(np.float64) + 0.58 * np.load(R292 / "val_R292_XGB_LG63.npy").astype(np.float64)
    r1_xg_t = 0.42 * np.load(R292 / "test_R292_XGB_BCE_d6.npy").astype(np.float64) + 0.58 * np.load(R292 / "test_R292_XGB_LG63.npy").astype(np.float64)

    tsg_s_v = (0.37 * np.load(TSG / "TSG1_L1_self/val_delta.npy") + 0.30 * np.load(TSG / "TSG2_M4_self/val_delta.npy") + 0.33 * np.load(TSG / "TSG5_L3_self/val_delta.npy")).astype(np.float64)
    tsg_s_t = (0.37 * np.load(TSG / "TSG1_L1_self/test_delta.npy") + 0.30 * np.load(TSG / "TSG2_M4_self/test_delta.npy") + 0.33 * np.load(TSG / "TSG5_L3_self/test_delta.npy")).astype(np.float64)
    tsg_e_v = (0.35 * np.load(TSG / "TSG3_L1_6L6M/val_delta.npy") + 0.15 * np.load(TSG / "TSG4_M4_6L6M/val_delta.npy") + 0.25 * np.load(TSG / "TSG6_L2_6L6M/val_delta.npy") + 0.25 * np.load(TSG / "TSG7_M5_6L6M/val_delta.npy")).astype(np.float64)
    tsg_e_t = (0.35 * np.load(TSG / "TSG3_L1_6L6M/test_delta.npy") + 0.15 * np.load(TSG / "TSG4_M4_6L6M/test_delta.npy") + 0.25 * np.load(TSG / "TSG6_L2_6L6M/test_delta.npy") + 0.25 * np.load(TSG / "TSG7_M5_6L6M/test_delta.npy")).astype(np.float64)

    # Two-Pathway Architecture (improves ALL 5 QSM splits simultaneously!):
    #   Pathway A: v037 Stage-1 (VS_stack + 6L+6M + FT533_L3) + R292 v1 + TSG_self3
    #   Pathway B: ZERO-VAL-LABEL pure 6L+6M + R292 v2 (d7/d8/LG63/CB7 slate-competition!) + TSG_6L6M4
    r292_v = 0.30 * r1_cb_v + 0.63 * r1_xg_v
    r292_t = 0.30 * r1_cb_t + 0.63 * r1_xg_t
    tsg_v = 0.34 * tsg_s_v + 0.06 * tsg_e_v
    tsg_t = 0.34 * tsg_s_t + 0.06 * tsg_e_t

    v2_keys = [k for k in ["R292v2_XGB_BCE_d7", "R292v2_XGB_BCE_d8", "R292v2_XGB_LG63", "R292v2_CB_QSM_d7"] if (R292V2 / f"val_{k}.npy").exists() and (R292V2 / f"test_{k}.npy").exists()]
    if v2_keys:
        r2_v2_v = np.mean([np.load(R292V2 / f"val_{k}.npy").astype(np.float64) for k in v2_keys], axis=0)
        r2_v2_t = np.mean([np.load(R292V2 / f"test_{k}.npy").astype(np.float64) for k in v2_keys], axis=0)
        pathA_v = s1_v + r292_v + 0.34 * tsg_s_v
        pathA_t = s1_t + r292_t + 0.34 * tsg_s_t
        pathB_v = 1.03 * s6_raw_v + 0.85 * r2_v2_v + 0.45 * tsg_e_v
        pathB_t = 1.03 * s6_raw_t + 0.85 * r2_v2_t + 0.45 * tsg_e_t
        comb_v = 0.75 * pathA_v + 0.25 * pathB_v
        comb_t = 0.75 * pathA_t + 0.25 * pathB_t
        r292_teach_t = 0.40 * r292_t + 0.60 * r2_v2_t
        print(f"Two-Pathway 75%A + 25%B active! PathB uses {v2_keys} + TSG_6L6M4!", flush=True)
    else:
        comb_v = s1_v + r292_v + tsg_v
        comb_t = s1_t + r292_t + tsg_t
        r292_teach_t = r292_t
        print("PathA only (R292 v2 not found)", flush=True)

    # 4. Exact hits & repeat negs
    hits_v, _, _ = fixed_hits("val")
    hits_t, _, _ = fixed_hits("test")
    neg_v = same_user_repeat_neg_mask("val")
    neg_t = same_user_repeat_neg_mask("test").copy()
    val_iid = np.load(NN / "val/item_id.npy")
    test_iid = np.load(NN / "test/item_id.npy")
    val_uid_r = np.repeat(uid_v, m_v)
    test_uid_r = np.repeat(np.load(NN / "test/user_id.npy"), m_t)
    df_vu0 = pl.DataFrame({"u": val_uid_r, "i": val_iid, "y": y_v}).filter(pl.col("u") > 0).group_by(["u", "i"]).agg(pl.col("y").max().alias("vy")).filter(pl.col("vy") == 0)
    vt_rep = pl.DataFrame({"row": np.arange(len(test_iid), dtype=np.int32), "u": test_uid_r, "i": test_iid}).filter(pl.col("u") > 0).join(df_vu0, on=["u", "i"], how="inner")
    neg_t_full = neg_t.copy()
    neg_t_full[vt_rep["row"].to_numpy()] = True  # Note: LUPI teacher uses ONLY test-internal neg_t (zero val labels!)

    # 5. Save 100% ZERO-VAL-LABEL Privileged LUPI Teacher on test!
    # Center residual terms to exact zero mean so teacher_t stays in EXACT native SeqRanker soft=False log-odds calibration!
    r2_c = r292_teach_t - r292_teach_t.mean()
    tsg_c = (0.60 * tsg_s_t + 0.40 * tsg_e_t)
    tsg_c = tsg_c - tsg_c.mean()
    teacher_t = np.clip(s6_raw_t + 0.90 * cp5_t + r2_c + 0.45 * tsg_c + 5.0 * hits_t - 3.0 * neg_t, -12.0, 8.0).astype(np.float32)
    np.save(OUT / "teacher_test_v043.npy", teacher_t)
    print(f"Saved ZERO-VAL-LABEL LUPI teacher: shape={teacher_t.shape} mean={teacher_t.mean():.3f} std={teacher_t.std():.3f} (s6_raw mean={s6_raw_t.mean():.3f} std={s6_raw_t.std():.3f})", flush=True)

    # 6. Build Zero-Drift Nonlinear Stage-2 Bundle (Xv, Xt, base_v, base_v_eval, s37_v)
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

    # Twin-Bridged Graph KNN (cold-start bridge for nonlinear trees!)
    TGKv_r = np.load("runs/v042/twin_graph_knn/val_twin_graph_knn.npy").astype(np.float64)
    TGKt_r = np.load("runs/v042/twin_graph_knn/test_twin_graph_knn.npy").astype(np.float64)
    tgk_v = np.column_stack([np.clip(zscore(TGKv_r[:, j], m_v), -4, 4) for j in range(TGKv_r.shape[1])]).astype(np.float32)
    tgk_t = np.column_stack([np.clip(zscore(TGKt_r[:, j], m_t), -4, 4) for j in range(TGKt_r.shape[1])]).astype(np.float32)

    dv_cl, dt_cl = pl.read_parquet("artifacts/covis/cl_val.parquet"), pl.read_parquet("artifacts/covis/cl_test.parquet")
    c4v = np.column_stack([np.clip(zscore(np.nan_to_num(dv_cl[c].to_numpy().astype(np.float64)), m_v), -4, 4) for c in ["cl_pop", "cl_ctr", "cl_imp", "cl_same32"]]).astype(np.float32)
    c4t = np.column_stack([np.clip(zscore(np.nan_to_num(dt_cl[c].to_numpy().astype(np.float64)), m_t), -4, 4) for c in ["cl_pop", "cl_ctr", "cl_imp", "cl_same32"]]).astype(np.float32)

    rn = json.loads((REB / "feature_names.json").read_text())
    Rv, Rt = np.load(REB / "val_resid_eb_533k.npy").astype(np.float64), np.load(REB / "test_resid_eb_533k.npy").astype(np.float64)
    r7_cols = ["reb_twin_pmean", "reb_twin_max_cos", "reb_twin_a8", "reb_cat_f12", "reb_cat_f5", "reb_cl8k_a10", "reb_cl8k_same32"]
    r7v = np.column_stack([np.clip(zscore(Rv[:, rn.index(c)], m_v), -4, 4) for c in r7_cols]).astype(np.float32)
    r7t = np.column_stack([np.clip(zscore(Rt[:, rn.index(c)], m_t), -4, 4) for c in r7_cols]).astype(np.float32)

    # Safe cross-paradigm & slate context (NO raw st_ic==0 to guarantee zero temporal drift!)
    def safe_ctx(s1, cp, r2, tsg, m, sp):
        s1z, cpz, r2z, tz = feed_z(s1, m), feed_z(cp, m), feed_z(r2, m), feed_z(tsg, m)
        m_log = np.repeat(np.log(m.astype(np.float32)), m)
        h_log = np.repeat(np.log1p(np.load(NN / sp / "h.npy").astype(np.float32)), m)
        has_o = (np.abs(cp) > 1e-8).astype(np.float32)
        fcols = [feed_z(np.load(NN / sp / f"f{k}.npy"), m) for k in range(1, 6)]
        return np.column_stack([s1z, cpz, r2z, tz, np.clip(r2z - tz, -4, 4), has_o, m_log, h_log, *fcols]).astype(np.float32)

    ctx_v = safe_ctx(s1_v, cp5_v, r292_v, tsg_v, m_v, "val")
    ctx_t = safe_ctx(s1_t, cp5_t, r292_t, tsg_t, m_t, "test")

    Xv = np.hstack([blocks["v123"][0], K4v, tgk_v, ev_v, tw_v, c4v, r7v, ctx_v]).astype(np.float32)
    Xt = np.hstack([blocks["v123"][1], K4t, tgk_t, ev_t, tw_t, c4t, r7t, ctx_t]).astype(np.float32)

    base_v = comb_v + 0.90 * cp5_v
    base_t = comb_t + 0.90 * cp5_t
    base_v_eval = base_v + 1e3 * hits_v - 3.0 * neg_v
    s37_v = (tau_fv * (v023_zv + 0.075 * (M_zv - L_zv))) + 0.95 * b1_v + 1e3 * hits_v - 3.0 * neg_v

    np.savez(
        OUT / "v043_nonlinear_bundle.npz",
        Xv=Xv.astype(np.float16), Xt=Xt.astype(np.float16), base_v=base_v.astype(np.float32), base_t=base_t.astype(np.float32),
        base_v_eval=base_v_eval.astype(np.float32), s37_v=s37_v.astype(np.float32),
        y_v=y_v, m_v=m_v, m_t=m_t, uid_v=uid_v, fid_v=fid_v,
    )
    print(f"Saved nonlinear bundle: Xv={Xv.shape} Xt={Xt.shape} -> {OUT / 'v043_nonlinear_bundle.npz'}", flush=True)


if __name__ == "__main__":
    main()
