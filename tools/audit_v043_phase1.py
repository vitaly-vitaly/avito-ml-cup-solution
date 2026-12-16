"""Phase-1 Comprehensive Local Audit for v043 Grand Ensemble:
1. 5-Paradigm Grand Counter-Physics: B1 + V6 + V7(d6, lg47, CB6, BP) + F5_TRAJ_NN + V8_533k(d6, lg63, CB7)
   - Exact val_OBS_ll, PUB_obs / PRIV_obs drift, QSM_loss (all/fit/tune/late/llong), NDCG!
2. 292k-Feed Zero-Val-Label Multi-Paradigm Rankers:
   - R292_CB_QSM_d6, R292_CB_QSM_d7, R292_XGB_BCE_d6, R292_XGB_LG63 + Neural TopSetGraft (TSG1..TSG7 if present!)
   - Exact QSM_loss (all/fit/tune/late/llong), NDCG, residual correlations, val/test parity!
3. End-to-End Stage-1 + 5-Paradigm CP + R292 + TSG + Stage-2 QSM (H4+Twin+cl4+reb_TWIN_CL):
   - Full apples-to-apples vs v037 (0.393958 LB) and confirmed v042a (0.395558 LB)!
"""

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

NN = Path("artifacts/nn")
CACHE = Path("artifacts/future_counter/v1")
V7 = Path("runs/v042/pod_pull/counter_v7")
V8 = Path("runs/v042/pod_pull/counter_v8_533k")
FJ = Path("runs/v042/pod_pull/f5_traj_nn")
R292 = Path("runs/v042/pod_pull/rankers_292k_graph")
TSG = Path("runs/v042/pod_pull/topset_graft")
REB = Path("runs/v042/pod_pull/resid_eb_533k")


def qsm_loss(scores, y, m, mask):
    st = np.r_[0, np.cumsum(m)[:-1]]
    pos = np.add.reduceat(y, st)
    ok = mask & (pos > 0)
    rm = np.repeat(ok, m)
    sf = scores[rm].astype(np.float64)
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


def obs_ll(base_logit, cp, y, has_mask):
    s = base_logit[has_mask] + cp[has_mask]
    yy = y[has_mask].astype(np.float64)
    return float(np.mean(np.logaddexp(0.0, s) - yy * s))


def main():
    m_v = np.load(NN / "val/m.npy")
    y_v = np.load(NN / "val/target.npy")
    m_t = np.load(NN / "test/m.npy")
    ts_t = np.load(NN / "test/timestamp.npy")
    pub_r = np.repeat(ts_t <= np.quantile(ts_t, 0.30), m_t)
    fit_v, tune_v, late_v = splits()
    llong_v = late_v & (m_v > 150)
    w_pub = get_pub_weights(m_v, m_t)

    # 1. Stage-1 calibrated v037 base
    v023_zv, v023_zt = np.load(CACHE / "val_z.npy"), np.load(CACHE / "test_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    L_zt, _ = ms_blend("test", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zt, _ = ms_blend("test", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    base_zv = v023_zv + 0.075 * (M_zv - L_zv)
    base_zt = v023_zt + 0.075 * (M_zt - L_zt)

    mu_rv, sd_rv = raw_ens_stats("val", m_v)
    mu_rt, sd_rt = raw_ens_stats("test", m_t)
    Xv_cal = np.column_stack([base_zv * sd_rv, mu_rv, np.ones(len(y_v))])
    res_v = minimize(lambda w: np.mean(np.logaddexp(0.0, Xv_cal @ w) - y_v * (Xv_cal @ w)), [1.0, 1.0, 0.0], method="BFGS")
    base_logit_v = Xv_cal @ res_v.x
    tau_global, _ = fit_init(base_zv, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))
    gam = 0.75
    tau_fv = (1.0 - gam) * tau_global + gam * (res_v.x[0] * sd_rv)
    tau_ft = (1.0 - gam) * tau_global + gam * (res_v.x[0] * sd_rt)
    s1_v = tau_fv * base_zv
    s1_t = tau_ft * base_zt

    hits_v, _, _ = fixed_hits("val")
    neg_v = same_user_repeat_neg_mask("val")

    # 2. Counter-Physics 5-Paradigm Audit
    has_v = ~np.isnan(np.load(CACHE / "val_x.npy", mmap_mode="r")[:, 0])
    has_t = ~np.isnan(np.load(CACHE / "test_x.npy", mmap_mode="r")[:, 0])

    def load_cp(vp, tp, zero_unobs=False):
        v = np.load(vp).astype(np.float64)
        t = np.load(tp).astype(np.float64)
        if zero_unobs:
            v = np.where(has_v, v - v[~has_v].mean(), 0.0)
            t = np.where(has_t, t - t[~has_t].mean(), 0.0)
        else:
            v = np.where(has_v, v, 0.0)
            t = np.where(has_t, t, 0.0)
        return v, t

    cps = {
        "B1": load_cp("runs/mega-counter-v2/val_b1.npy", "runs/mega-counter-v2/test_b1.npy", True),
        "V6_LGB": load_cp("runs/v042/counter_v6/val_V6_LGB31_3s.npy", "runs/v042/counter_v6/test_V6_LGB31_3s.npy", True),
        "V7_XGB_d6": load_cp(V7 / "val_V7_XGB_d6_pure.npy", V7 / "test_V7_XGB_d6_pure.npy"),
        "V7_XGB_lg47": load_cp(V7 / "val_V7_XGB_lg47_pure.npy", V7 / "test_V7_XGB_lg47_pure.npy"),
        "V7_CB6": load_cp(V7 / "val_V7_CB6_pure.npy", V7 / "test_V7_CB6_pure.npy"),
        "V7_PASS2_BP": load_cp(V7 / "val_V7_PASS2_BP_pure.npy", V7 / "test_V7_PASS2_BP_pure.npy"),
        "F5_TRAJ_NN": load_cp(FJ / "val_traj_nn.npy", FJ / "test_traj_nn.npy"),
        "V8_533k_d6": load_cp(V8 / "val_V8_533k_XGB_d6.npy", V8 / "test_V8_533k_XGB_d6.npy"),
        "V8_533k_lg63": load_cp(V8 / "val_V8_533k_XGB_lg63.npy", V8 / "test_V8_533k_XGB_lg63.npy"),
        "V8_533k_CB7": load_cp(V8 / "val_V8_533k_CB7.npy", V8 / "test_V8_533k_CB7.npy"),
    }
    print("=== [1] 5-PARADIGM COUNTER-PHYSICS AUDIT ===", flush=True)
    for k, (v, t) in cps.items():
        ll = obs_ll(base_logit_v, v, y_v, has_v)
        nd = ndcg_by_group(y_v, s1_v + 0.95 * v + 1e3 * hits_v - 3.0 * neg_v, m_v, (None,))["ndcg"].mean()
        qa = qsm_loss(s1_v + 0.95 * v, y_v, m_v, m_v > 0)
        print(
            f"  {k:15s} | OBS_ll={ll:.6f} | QSM_all={qa:.5f} | NDCG={nd:.6f} | "
            f"val_obs={v[has_v].mean():+.4f} PUB_obs={t[pub_r&has_t].mean():+.4f} PRIV_obs={t[(~pub_r)&has_t].mean():+.4f} | "
            f"std v/t={v[has_v].std():.3f}/{t[has_t].std():.3f}",
            flush=True,
        )

    # Compare counter blends
    cp_42a_v = 0.40 * cps["B1"][0] + 0.25 * cps["V6_LGB"][0] + 0.35 * cps["V7_XGB_d6"][0]
    cp_42b_v = 0.22 * cps["B1"][0] + 0.16 * cps["V6_LGB"][0] + 0.24 * cps["V7_XGB_d6"][0] + 0.20 * cps["V7_XGB_lg47"][0] + 0.08 * cps["V7_CB6"][0] + 0.10 * cps["F5_TRAJ_NN"][0]
    # Calibrate V8_CB7 offset only if needed (subtract constant val_obs mean diff vs B1? Let's check raw first!)
    cp_v8_5p_v = (
        0.12 * cps["B1"][0] + 0.10 * cps["V6_LGB"][0]
        + 0.14 * cps["V7_XGB_d6"][0] + 0.12 * cps["V7_XGB_lg47"][0] + 0.05 * cps["V7_CB6"][0]
        + 0.10 * cps["F5_TRAJ_NN"][0]
        + 0.16 * cps["V8_533k_d6"][0] + 0.14 * cps["V8_533k_lg63"][0] + 0.07 * cps["V8_533k_CB7"][0]
    )
    cp_v8_5p_t = (
        0.12 * cps["B1"][1] + 0.10 * cps["V6_LGB"][1]
        + 0.14 * cps["V7_XGB_d6"][1] + 0.12 * cps["V7_XGB_lg47"][1] + 0.05 * cps["V7_CB6"][1]
        + 0.10 * cps["F5_TRAJ_NN"][1]
        + 0.16 * cps["V8_533k_d6"][1] + 0.14 * cps["V8_533k_lg63"][1] + 0.07 * cps["V8_533k_CB7"][1]
    )
    # Also check optimal simplex weights on val_OBS_ll (for diagnostics only, with L2 shrinkage!)
    keys_opt = ["B1", "V6_LGB", "V7_XGB_d6", "V7_XGB_lg47", "V7_CB6", "F5_TRAJ_NN", "V8_533k_d6", "V8_533k_lg63", "V8_533k_CB7"]
    M_cp_v = np.column_stack([cps[k][0][has_v] for k in keys_opt])
    M_cp_t = np.column_stack([cps[k][1][has_t] for k in keys_opt])
    res_cp = minimize(
        lambda w: np.mean(np.logaddexp(0.0, base_logit_v[has_v] + M_cp_v @ w) - y_v[has_v] * (base_logit_v[has_v] + M_cp_v @ w)) + 1e-4 * np.sum((w - 1.0 / len(keys_opt)) ** 2),
        np.full(len(keys_opt), 1.0 / len(keys_opt)),
        bounds=[(0.0, 0.5)] * len(keys_opt),
    )
    w_opt = res_cp.x
    cp_opt_v = np.sum([w * cps[k][0] for w, k in zip(w_opt, keys_opt)], axis=0)
    cp_opt_t = np.sum([w * cps[k][1] for w, k in zip(w_opt, keys_opt)], axis=0)
    print("\n  --- Counter Ensembles ---", flush=True)
    for name, cv, ct in [
        ("v037 (B1)", cps["B1"][0], cps["B1"][1]),
        ("v042a_cp", cp_42a_v, 0.40 * cps["B1"][1] + 0.25 * cps["V6_LGB"][1] + 0.35 * cps["V7_XGB_d6"][1]),
        ("v042b_cp", cp_42b_v, 0.22 * cps["B1"][1] + 0.16 * cps["V6_LGB"][1] + 0.24 * cps["V7_XGB_d6"][1] + 0.20 * cps["V7_XGB_lg47"][1] + 0.08 * cps["V7_CB6"][1] + 0.10 * cps["F5_TRAJ_NN"][1]),
        ("V8_5P_hand", cp_v8_5p_v, cp_v8_5p_t),
        ("V8_5P_llopt", cp_opt_v, cp_opt_t),
    ]:
        ll = obs_ll(base_logit_v, cv, y_v, has_v)
        nd = ndcg_by_group(y_v, s1_v + 0.95 * cv + 1e3 * hits_v - 3.0 * neg_v, m_v, (None,))["ndcg"].mean()
        qa = qsm_loss(s1_v + 0.95 * cv, y_v, m_v, m_v > 0)
        ql = qsm_loss(s1_v + 0.95 * cv, y_v, m_v, late_v)
        print(
            f"  {name:15s} | OBS_ll={ll:.6f} | QSM_all={qa:.5f} late={ql:.5f} | NDCG={nd:.6f} | "
            f"PUB={ct[pub_r&has_t].mean():+.4f} PRIV={ct[(~pub_r)&has_t].mean():+.4f}",
            flush=True,
        )
    print("  llopt weights:", {k: round(float(w), 3) for k, w in zip(keys_opt, w_opt)}, "sum=", round(float(w_opt.sum()), 3), flush=True)

    # 3. 292k-Feed Multi-Paradigm Zero-Val-Label Rankers (R292 v1 + TSG)
    s37_v = s1_v + 0.95 * cps["B1"][0] + 1e3 * hits_v - 3.0 * neg_v
    s37_clean = s1_v + 0.95 * cps["B1"][0]
    nd37 = ndcg_by_group(y_v, s37_v, m_v, (None,))["ndcg"]
    pub37 = float((nd37 * w_pub).sum())

    base_42a_clean = s1_v + 0.95 * cp_42a_v
    base_42a_v = base_42a_clean + 1e3 * hits_v - 3.0 * neg_v
    base_v8_clean = s1_v + 0.95 * cp_v8_5p_v
    base_v8_v = base_v8_clean + 1e3 * hits_v - 3.0 * neg_v

    # Load R292 v1 & available TSG residuals (subtracting their exact anchor so pure residual delta is clean!)
    L1_v = np.load("runs/seq/pod_sync2/L1/val_scores.npy").astype(np.float64)
    L1_t = np.load("runs/seq/pod_sync2/L1/test_scores.npy").astype(np.float64)
    M4_v = np.load("runs/takeover/2026-11-17/remote4090/M4/val_scores.npy").astype(np.float64)
    M4_t = np.load("runs/takeover/2026-11-17/remote4090/M4/test_scores.npy").astype(np.float64)

    sL_v = np.mean([np.load(f"runs/seq/pod_sync2/L{i}/val_scores.npy").astype(np.float64) for i in range(1, 7)], axis=0)
    sM_v = np.mean([np.load(f"runs/takeover/2026-11-17/remote4090/M{i}/val_scores.npy").astype(np.float64) for i in range(4, 10)], axis=0)
    sL_t = np.mean([np.load(f"runs/seq/pod_sync2/L{i}/test_scores.npy").astype(np.float64) for i in range(1, 7)], axis=0)
    sM_t = np.mean([np.load(f"runs/takeover/2026-11-17/remote4090/M{i}/test_scores.npy").astype(np.float64) for i in range(4, 10)], axis=0)
    s6_v = 0.55 * sL_v + 0.45 * sM_v
    s6_t = 0.55 * sL_t + 0.45 * sM_t

    models_292 = {}
    for k in ["R292_CB_QSM_d6", "R292_CB_QSM_d7", "R292_XGB_BCE_d6", "R292_XGB_LG63"]:
        models_292[k] = (
            np.load(R292 / f"val_{k}.npy").astype(np.float64),
            np.load(R292 / f"test_{k}.npy").astype(np.float64),
        )
    for tname, anch_v, anch_t in [
        ("TSG1_L1_self", L1_v, L1_t),
        ("TSG2_M4_self", M4_v, M4_t),
        ("TSG3_L1_6L6M", s6_v, s6_t),
        ("TSG4_M4_6L6M", s6_v, s6_t),
    ]:
        p = TSG / tname
        if (p / "val_delta.npy").exists() and (p / "test_delta.npy").exists():
            models_292[tname] = (
                np.load(p / "val_delta.npy").astype(np.float64),
                np.load(p / "test_delta.npy").astype(np.float64),
            )
        elif (p / "val_scores.npy").exists() and (p / "test_scores.npy").exists():
            models_292[tname] = (
                np.load(p / "val_scores.npy").astype(np.float64) - anch_v,
                np.load(p / "test_scores.npy").astype(np.float64) - anch_t,
            )

    print("\n=== [2] 292K-FEED ZERO-VAL-LABEL RANKERS & TOPSETGRAFT (ADDED ON TOP OF V8_5P BASE) ===", flush=True)
    qa0 = qsm_loss(base_v8_clean, y_v, m_v, m_v > 0)
    qf0 = qsm_loss(base_v8_clean, y_v, m_v, fit_v)
    qt0 = qsm_loss(base_v8_clean, y_v, m_v, tune_v)
    ql0 = qsm_loss(base_v8_clean, y_v, m_v, late_v)
    qll0 = qsm_loss(base_v8_clean, y_v, m_v, llong_v)
    nd0 = ndcg_by_group(y_v, base_v8_v, m_v, (None,))["ndcg"]
    print(f"  BASE V8_5P (no QSM) | QSM: all={qa0:.5f} fit={qf0:.5f} tune={qt0:.5f} late={ql0:.5f} ll={qll0:.5f} | NDCG={nd0.mean():.6f} (vs37 {nd0.mean()-nd37.mean():+.6f})", flush=True)
    for k, (rv, rt) in models_292.items():
        # Find 1-parameter scale alpha minimizing QSM_all? Actually use fixed alpha=0.80 (ZERO val label fit!)
        sc = base_v8_clean + 0.80 * rv
        qa, qf, qt, ql, qll = [qsm_loss(sc, y_v, m_v, mk) for mk in (m_v > 0, fit_v, tune_v, late_v, llong_v)]
        nd = ndcg_by_group(y_v, base_v8_v + 0.80 * rv, m_v, (None,))["ndcg"]
        print(
            f"  +0.80*{k:15s} | QSM: all={qa-qa0:+.5f} fit={qf-qf0:+.5f} tune={qt-qt0:+.5f} late={ql-ql0:+.5f} ll={qll-qll0:+.5f} | "
            f"NDCG={nd.mean():.6f} (vs37 {nd.mean()-nd37.mean():+.6f}) | std v/t={rv.std():.4f}/{rt.std():.4f} ({100*rt.std()/rv.std():.1f}%)",
            flush=True,
        )

    # Multi-paradigm zero-val-label residual blend (4 R292 + 2 TSG)
    r292_ens_v = (
        0.22 * models_292["R292_CB_QSM_d6"][0] + 0.20 * models_292["R292_CB_QSM_d7"][0]
        + 0.24 * models_292["R292_XGB_BCE_d6"][0] + 0.34 * models_292["R292_XGB_LG63"][0]
    )
    r292_ens_t = (
        0.22 * models_292["R292_CB_QSM_d6"][1] + 0.20 * models_292["R292_CB_QSM_d7"][1]
        + 0.24 * models_292["R292_XGB_BCE_d6"][1] + 0.34 * models_292["R292_XGB_LG63"][1]
    )
    tsg12_v = 0.25 * models_292["TSG1_L1_self"][0] + 0.15 * models_292["TSG2_M4_self"][0] + 0.35 * models_292["TSG3_L1_6L6M"][0] + 0.25 * models_292["TSG4_M4_6L6M"][0]
    tsg12_t = 0.25 * models_292["TSG1_L1_self"][1] + 0.15 * models_292["TSG2_M4_self"][1] + 0.35 * models_292["TSG3_L1_6L6M"][1] + 0.25 * models_292["TSG4_M4_6L6M"][1]

    # Check residual correlation matrix
    M_corr = np.column_stack([models_292[k][0] for k in models_292])
    C = np.corrcoef(M_corr.T)
    print("\n  Residual Correlation Matrix:", list(models_292.keys()), flush=True)
    for i, k in enumerate(models_292):
        print(f"    {k:15s}: " + " ".join(f"{C[i, j]:+.3f}" for j in range(len(models_292))), flush=True)

    # 4. Full End-to-End Stage-2 QSM Audit vs v037 and confirmed v042a!
    blocks = build_all_global_features()
    evn = json.loads(Path("runs/v042/item_evtype_584m/feature_names.json").read_text())
    Ev, Et = np.load("runs/v042/item_evtype_584m/val_evtype.npy").astype(np.float64), np.load("runs/v042/item_evtype_584m/test_evtype.npy").astype(np.float64)
    keep_ev = ["ev_rat_t3", "ev_rat_t7", "ev_log_s2", "ev_rat_s2", "ev_log_s3", "ev_rat_s3", "ev_log_s9", "ev_rat_s9", "ev_log_s12", "ev_rat_s12"]
    ev_v = np.column_stack([np.clip(zscore(Ev[:, evn.index(k)], m_v), -4.0, 4.0) for k in keep_ev]).astype(np.float32)
    ev_t = np.column_stack([np.clip(zscore(Et[:, evn.index(k)], m_t), -4.0, 4.0) for k in keep_ev]).astype(np.float32)

    tn = json.loads(Path("runs/v042/semantic_twin/feature_names.json").read_text())
    Tv, Tt = np.load("runs/v042/semantic_twin/val_semantic_twin.npy").astype(np.float64), np.load("runs/v042/semantic_twin/test_semantic_twin.npy").astype(np.float64)
    keep_tw = ["twin_max_cos", "twin_top5_cos", "twin_cnt_085", "twin_cos_udiff", "twin_cos_hdiff", "twin_f1_resid", "twin_f5_resid", "twin_s9_rate", "twin_s12_rate"]
    tw_v = np.column_stack([np.clip(zscore(Tv[:, tn.index(k)], m_v), -4.0, 4.0) for k in keep_tw]).astype(np.float32)
    tw_t = np.column_stack([np.clip(zscore(Tt[:, tn.index(k)], m_t), -4.0, 4.0) for k in keep_tw]).astype(np.float32)

    K4v_r, K4t_r = np.load("runs/v042/graph_knn_v4/val_graph_knn_v4.npy").astype(np.float64), np.load("runs/v042/graph_knn_v4/test_graph_knn_v4.npy").astype(np.float64)
    nk4 = json.loads(Path("runs/v042/graph_knn_v4/feature_names.json").read_text())
    k4_keep = ["g4_rp3_b75_log", "g4_rp3_b90_log", "g4_rp3_pow135_b75", "g4_rec_rp3_b75", "g4_s2_rp3_log", "g4_tx2tx_rp3_log", "g4_clk_rp3_b75", "g4_rp3_hist_m_imp", "g4_samecat_rp3_rec"]
    K4v = np.column_stack([np.clip(K4v_r[:, nk4.index(k)] / (float(np.std(K4v_r[:, nk4.index(k)])) + 1e-6), -6.0, 6.0).astype(np.float32) for k in k4_keep])
    K4t = np.column_stack([np.clip(K4t_r[:, nk4.index(k)] / (float(np.std(K4v_r[:, nk4.index(k)])) + 1e-6), -6.0, 6.0).astype(np.float32) for k in k4_keep])

    dv_cl, dt_cl = pl.read_parquet("artifacts/covis/cl_val.parquet"), pl.read_parquet("artifacts/covis/cl_test.parquet")
    cl_cols = ["cl_pop", "cl_ctr", "cl_imp", "cl_same32"]
    c4v = np.column_stack([np.clip(zscore(np.nan_to_num(dv_cl[c].to_numpy().astype(np.float64)), m_v), -4.0, 4.0) for c in cl_cols]).astype(np.float32)
    c4t = np.column_stack([np.clip(zscore(np.nan_to_num(dt_cl[c].to_numpy().astype(np.float64)), m_t), -4.0, 4.0) for c in cl_cols]).astype(np.float32)

    rn = json.loads((REB / "feature_names.json").read_text())
    Rv, Rt = np.load(REB / "val_resid_eb_533k.npy").astype(np.float64), np.load(REB / "test_resid_eb_533k.npy").astype(np.float64)
    r6_cols = ["reb_twin_pmean", "reb_twin_max_cos", "reb_cat_f12", "reb_cat_f5", "reb_cl8k_a10", "reb_cl8k_same32"]
    r6v = np.column_stack([np.clip(zscore(Rv[:, rn.index(c)], m_v), -4.0, 4.0) for c in r6_cols]).astype(np.float32)
    r6t = np.column_stack([np.clip(zscore(Rt[:, rn.index(c)], m_t), -4.0, 4.0) for c in r6_cols]).astype(np.float32)

    # Exact v042a
    o1a, _, _ = fit_predict_qsm(base_42a_v, np.zeros(len(m_t)), np.hstack([blocks["v123"][0], blocks["knn1"][0], ev_v]), np.hstack([blocks["v123"][1], blocks["knn1"][1], ev_t]), y_v, m_v, reg=800.0)
    o2a, _, _ = fit_predict_qsm(base_42a_v, np.zeros(len(m_t)), np.hstack([blocks["v123"][0], blocks["v4"][0], blocks["knn1"][0], blocks["knn2"][0]]), np.hstack([blocks["v123"][1], blocks["v4"][1], blocks["knn1"][1], blocks["knn2"][1]]), y_v, m_v, reg=1000.0)
    s42a_clean = base_42a_clean + 0.60 * o1a + 0.40 * o2a
    s42a_v = base_42a_v + 0.60 * o1a + 0.40 * o2a
    nd42a = ndcg_by_group(y_v, s42a_v, m_v, (None,))["ndcg"]
    pub42a = float((nd42a * w_pub).sum())

    XQv = np.hstack([blocks["v123"][0], K4v, ev_v, tw_v, c4v, r6v])
    XQt = np.hstack([blocks["v123"][1], K4t, ev_t, tw_t, c4t, r6t])

    print("\n=== [3] END-TO-END PROGRESSION: v037 -> v042a -> V8_5P + R292_4ens + TSG12 + QSM ===", flush=True)
    def report_e2e(tag, sc_clean, sc_eval, sc_fwd_eval=None, oof_q=None, tst_q=None):
        qa, qf, qt, ql, qll = [qsm_loss(sc_clean, y_v, m_v, mk) for mk in (m_v > 0, fit_v, tune_v, late_v, llong_v)]
        nd = ndcg_by_group(y_v, sc_eval, m_v, (None,))["ndcg"]
        pub = float((nd * w_pub).sum())
        p37 = paired(nd, nd37, m_v > 0)
        p42 = paired(nd, nd42a, m_v > 0)
        fwd_str = ""
        if sc_fwd_eval is not None:
            ndf = ndcg_by_group(y_v, sc_fwd_eval, m_v, (None,))["ndcg"]
            fwd_str = f" | FWD->late={ndf[late_v].mean():.6f} (vs37 {ndf[late_v].mean()-nd37[late_v].mean():+.5f}, ll {ndf[llong_v].mean()-nd37[llong_v].mean():+.5f})"
        par_str = f" | par={100*tst_q.std()/oof_q.std():.1f}%" if oof_q is not None else ""
        print(
            f"  {tag:28s} | QSM: all={qa:.5f} fit={qf:.5f} tune={qt:.5f} late={ql:.5f} ll={qll:.5f} | "
            f"NDCG={nd.mean():.6f} pub={pub:.6f} (vs37 {p37['delta']:+.5f}, vs42a {p42['delta']:+.5f} CI[{p42['cluster_ci95'][0]:+.5f},{p42['cluster_ci95'][1]:+.5f}])"
            f"{fwd_str}{par_str}",
            flush=True,
        )

    report_e2e("v037 (0.393958 LB)", s37_clean, s37_v)
    report_e2e("v042a (0.395558 LB)", s42a_clean, s42a_v)

    for tag, add_v, add_t in [
        ("V8_5P + QSM only", np.zeros_like(r292_ens_v), np.zeros_like(r292_ens_t)),
        ("V8_5P + 0.85*R292_4 + QSM", 0.85 * r292_ens_v, 0.85 * r292_ens_t),
        ("V8_5P + 0.85*R292_4+0.45*TSG", 0.85 * r292_ens_v + 0.45 * tsg12_v, 0.85 * r292_ens_t + 0.45 * tsg12_t),
        ("V8_5P + 0.70*R292_4+0.45*TSG", 0.70 * r292_ens_v + 0.45 * tsg12_v, 0.70 * r292_ens_t + 0.45 * tsg12_t),
    ]:
        bv_c = base_v8_clean + add_v
        bv_e = base_v8_v + add_v
        oq, tq, _ = fit_predict_qsm(bv_e, np.zeros(len(XQt)), XQv, XQt, y_v, m_v, reg=1100.0)
        wf = fit_qsm_weights(bv_e, XQv, y_v, m_v, fit_v | tune_v, reg=1100.0)
        report_e2e(tag, bv_c + oq, bv_e + oq, bv_e + XQv @ wf, oq, tq)

    # Also test letting QSM learn weights on R292_4 + TSG1..4 directly (8 extra cols, reg=1100) vs fixed!
    meta_keys = ["R292_CB_QSM_d6", "R292_CB_QSM_d7", "R292_XGB_BCE_d6", "R292_XGB_LG63", "TSG1_L1_self", "TSG2_M4_self", "TSG3_L1_6L6M", "TSG4_M4_6L6M"]
    X_meta_v = np.column_stack([models_292[k][0] for k in meta_keys]).astype(np.float32)
    X_meta_t = np.column_stack([models_292[k][1] for k in meta_keys]).astype(np.float32)
    X_all_v = np.hstack([X_meta_v, XQv])
    X_all_t = np.hstack([X_meta_t, XQt])
    oq, tq, w_full = fit_predict_qsm(base_v8_v, np.zeros(len(X_all_t)), X_all_v, X_all_t, y_v, m_v, reg=1100.0)
    wf = fit_qsm_weights(base_v8_v, X_all_v, y_v, m_v, fit_v | tune_v, reg=1100.0)
    report_e2e("V8_5P + JointQSM(R292+TSG1-4)", base_v8_clean + oq, base_v8_v + oq, base_v8_v + X_all_v @ wf, oq, tq)
    print("  JointQSM learned weights:", {k: round(float(w), 4) for k, w in zip(meta_keys, w_full[:len(meta_keys)])}, flush=True)


if __name__ == "__main__":
    main()
