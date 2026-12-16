"""Nonlinear Zero-Drift Residual Listwise Reranker Suite (CatBoost QuerySoftMax d4/d5/d6 + PairLogit + LightGBM Soft-NDCG)
directly over our breakthrough Global Signals v1..v4 + Graph KNN v1+v2+v3 + 584M ev10 + pos_heads_12 + safe slate context!

Rigorous Guardrails:
  1. Uses base_v (v042a Stage-1 + Counter-Physics) as exact CatBoost/LGB baseline (residual learning ONLY!).
  2. Strict 5-fold USER-GROUPED CV + strict forward chronological check (fit+tune -> unseen future late!).
  3. Zero drifting raw count columns: ONLY curated zero-drift Global/GraphKNN/ev10 + within-feed z-scored context!
  4. Audits val vs test prediction std parity on EVERY model!
"""

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from catboost import CatBoostRanker, Pool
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
OUT = Path("runs/v042/nonlinear_qsm_v1")


def user_grouped_folds(feed_ids, user_ids, n_folds=5, seed=42):
    keys = np.where(user_ids > 0, user_ids.astype(np.int64), -1 - feed_ids.astype(np.int64))
    return feed_hash_fold(keys.astype(np.uint64), n_folds, seed=seed)


def soft_target(y, sizes):
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    k = np.add.reduceat(y, starts).astype(np.int64)
    idcg = np.r_[1.0, np.cumsum(1.0 / np.log2(np.arange(2, int(k.max()) + 2)))]
    return (y / np.repeat(idcg[k], sizes)).astype(np.float64)


def build_zero_drift_nonlinear_matrix(base_zv, base_zt, cp_v, cp_t, has_v, has_t, m_v, m_t):
    blocks = build_all_global_features()
    evn = json.loads(Path("runs/v042/item_evtype_584m/feature_names.json").read_text())
    Ev = np.load("runs/v042/item_evtype_584m/val_evtype.npy").astype(np.float64)
    Et = np.load("runs/v042/item_evtype_584m/test_evtype.npy").astype(np.float64)
    keep_ev = ["ev_rat_t3", "ev_rat_t7", "ev_log_s2", "ev_rat_s2", "ev_log_s3", "ev_rat_s3", "ev_log_s9", "ev_rat_s9", "ev_log_s12", "ev_rat_s12"]
    ev_v = np.column_stack([np.clip(zscore(Ev[:, evn.index(k)], m_v), -4.0, 4.0) for k in keep_ev]).astype(np.float32)
    ev_t = np.column_stack([np.clip(zscore(Et[:, evn.index(k)], m_t), -4.0, 4.0) for k in keep_ev]).astype(np.float32)

    nk2 = blocks["knn2"][2]
    k2_keep = [i for i, n in enumerate(nk2) if "slate_coh" not in n]
    K2c_v, K2c_t = blocks["knn2"][0][:, k2_keep], blocks["knn2"][1][:, k2_keep]
    n_k2c = [nk2[i] for i in k2_keep]

    nk3 = json.loads(Path("runs/v042/graph_knn_v3/feature_names.json").read_text())
    K3r_v = np.load("runs/v042/graph_knn_v3/val_graph_knn_v3.npy").astype(np.float64)
    K3r_t = np.load("runs/v042/graph_knn_v3/test_graph_knn_v3.npy").astype(np.float64)
    k3_keep = ["g3_oldh_lin", "g3_oldh_logcos", "g3_oldh_maxsim", "g3_hop2_lin", "g3_hop2_logcos", "g3_hop2_maxsim", "g3_hop2_contrast"]
    k3v, k3t = [], []
    for nm in k3_keep:
        j = nk3.index(nm)
        fv, ft = np.nan_to_num(K3r_v[:, j], nan=0.0), np.nan_to_num(K3r_t[:, j], nan=0.0)
        sd = float(np.std(fv)) + 1e-6
        k3v.append(np.clip(fv / sd, -6.0, 6.0).astype(np.float32))
        k3t.append(np.clip(ft / sd, -6.0, 6.0).astype(np.float32))
    K3_v, K3_t = np.column_stack(k3v), np.column_stack(k3t)

    # Safe interaction context (zero-drift within-feed z-scores & scale-invariant flags!)
    def safe_ctx(sp, bz, cp, has, m):
        st_ic = np.load(NN / sp / "st_ic.npy")
        fresh = (st_ic == 0).astype(np.float32)
        h_len = np.repeat(np.log1p(np.load(NN / sp / "h.npy").astype(np.float32)), m)
        m_log = np.repeat(np.log(m.astype(np.float32)), m)
        f1 = np.clip(zscore(np.load(NN / sp / "f1.npy").astype(np.float64), m), -4, 4).astype(np.float32)
        f4 = np.clip(zscore(np.load(NN / sp / "f4.npy").astype(np.float64), m), -4, 4).astype(np.float32)
        f5 = np.clip(zscore(np.load(NN / sp / "f5.npy").astype(np.float64), m), -4, 4).astype(np.float32)
        # Position head signals (12-model average: L6 + M6)
        ph_dir = Path("runs/v042/pod_pull/pos_heads_12")
        p_all = 0.5 * np.load(ph_dir / f"L6_{sp}_z.npy") + 0.5 * np.load(ph_dir / f"M6_{sp}_z.npy")
        # Within-feed base_z rank & gap to top-1
        st = np.r_[0, np.cumsum(m)[:-1]]
        top_bz = np.repeat(np.maximum.reduceat(bz, st), m)
        gap_top = np.clip(bz - top_bz, -8.0, 0.0).astype(np.float32)
        # L vs M neural disagreement!
        L_z, _ = ms_blend(sp, [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
        M_z, _ = ms_blend(sp, [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
        FL_z, _ = ms_blend(sp, [(1.0, f"runs/seq/pod_sync2/ftv_L{i}") for i in range(1, 7)])
        FM_z, _ = ms_blend(sp, [(1.0, f"runs/ftv-M-v1/ftv_M{i}") for i in range(4, 10)])
        ctx = np.column_stack([
            bz.astype(np.float32), gap_top, cp.astype(np.float32), has.astype(np.float32),
            fresh, h_len, m_log, f1, f4, f5,
            p_all[:, 0], p_all[:, 1], p_all[:, 2], p_all[:, 3],
            (M_z - L_z).astype(np.float32), (FL_z - L_z).astype(np.float32), (FM_z - M_z).astype(np.float32),
        ]).astype(np.float32)
        return ctx

    ctx_v = safe_ctx("val", base_zv, cp_v, has_v, m_v)
    ctx_t = safe_ctx("test", base_zt, cp_t, has_t, m_t)
    ctx_names = [
        "ctx_base_z", "ctx_gap_top", "ctx_cp", "ctx_has_obs",
        "ctx_fresh", "ctx_h_log", "ctx_m_log", "ctx_f1_z", "ctx_f4_z", "ctx_f5_z",
        "ctx_pos0", "ctx_pos1_last3", "ctx_pos2", "ctx_pos3",
        "ctx_M_m_L", "ctx_FL_m_L", "ctx_FM_m_M",
    ]

    # Also add within-feed z-scores of the TOP 8 sparse Graph KNN features so trees see BOTH absolute & relative graph strength!
    top_k_v = np.column_stack([
        blocks["knn1"][0][:, blocks["knn1"][2].index("k1_cohist_logcos")],
        blocks["knn1"][0][:, blocks["knn1"][2].index("k1_contrast_cos")],
        blocks["knn1"][0][:, blocks["knn1"][2].index("k1_cohist_maxsim")],
        K2c_v[:, n_k2c.index("g2_samecat_logcos")],
        K2c_v[:, n_k2c.index("g2_txq_logcos")],
        K2c_v[:, n_k2c.index("g2_dir_logcos")],
        K3_v[:, k3_keep.index("g3_oldh_logcos")],
        K3_v[:, k3_keep.index("g3_hop2_maxsim")],
    ])
    top_k_t = np.column_stack([
        blocks["knn1"][1][:, blocks["knn1"][2].index("k1_cohist_logcos")],
        blocks["knn1"][1][:, blocks["knn1"][2].index("k1_contrast_cos")],
        blocks["knn1"][1][:, blocks["knn1"][2].index("k1_cohist_maxsim")],
        K2c_t[:, n_k2c.index("g2_samecat_logcos")],
        K2c_t[:, n_k2c.index("g2_txq_logcos")],
        K2c_t[:, n_k2c.index("g2_dir_logcos")],
        K3_t[:, k3_keep.index("g3_oldh_logcos")],
        K3_t[:, k3_keep.index("g3_hop2_maxsim")],
    ])
    kz_v = np.column_stack([np.clip(zscore(top_k_v[:, j], m_v), -4, 4) for j in range(top_k_v.shape[1])]).astype(np.float32)
    kz_t = np.column_stack([np.clip(zscore(top_k_t[:, j], m_t), -4, 4) for j in range(top_k_t.shape[1])]).astype(np.float32)
    kz_names = [f"kz_{i}" for i in range(top_k_v.shape[1])]

    Xv = np.hstack([blocks["v123"][0], blocks["v4"][0], blocks["knn1"][0], K2c_v, K3_v, ev_v, kz_v, ctx_v]).astype(np.float32)
    Xt = np.hstack([blocks["v123"][1], blocks["v4"][1], blocks["knn1"][1], K2c_t, K3_t, ev_t, kz_t, ctx_t]).astype(np.float32)
    names = blocks["v123"][2] + blocks["v4"][2] + blocks["knn1"][2] + n_k2c + k3_keep + keep_ev + kz_names + ctx_names
    return Xv, Xt, names, blocks, ev_v, ev_t, K2c_v, K2c_t, K3_v, K3_t


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    m_v = np.load(NN / "val/m.npy")
    y_v = np.load(NN / "val/target.npy")
    m_t = np.load(NN / "test/m.npy")
    uid_v = np.load(NN / "val/user_id.npy")
    fid_v = np.load(NN / "val/feed_id.npy")
    fit_v, tune_v, late_v = splits()
    llong_v = late_v & (m_v > 150)

    folds = user_grouped_folds(fid_v, uid_v, n_folds=5, seed=42)
    row_fold = np.repeat(folds, m_v)
    gid_v = np.repeat(np.arange(len(m_v), dtype=np.int32), m_v)
    gid_t = np.repeat(np.arange(len(m_t), dtype=np.int32), m_t)

    # Exact v042a base (before QSM) + pos_head clean Stage-1 test!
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
    tau_g, _ = fit_init(base_zv, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))
    tau_fv = 0.25 * tau_g + 0.75 * (res_v.x[0] * sd_rv)
    tau_ft = 0.25 * tau_g + 0.75 * (res_v.x[0] * sd_rt)

    has_v = ~np.isnan(np.load(CACHE / "val_x.npy", mmap_mode="r")[:, 0])
    has_t = ~np.isnan(np.load(CACHE / "test_x.npy", mmap_mode="r")[:, 0])
    b1_v = np.load("runs/mega-counter-v2/val_b1.npy")
    b1_t = np.load("runs/mega-counter-v2/test_b1.npy")
    b1_vc = np.where(has_v, b1_v - b1_v[~has_v].mean(), 0.0)
    b1_tc = np.where(has_t, b1_t - b1_t[~has_t].mean(), 0.0)
    v6_v = np.load("runs/v042/counter_v6/val_V6_LGB31_3s.npy")
    v6_t = np.load("runs/v042/counter_v6/test_V6_LGB31_3s.npy")
    v6_vc = np.where(has_v, v6_v - v6_v[~has_v].mean(), 0.0)
    v6_tc = np.where(has_t, v6_t - v6_t[~has_t].mean(), 0.0)
    v7_vc = np.load("runs/v042/pod_pull/counter_v7/val_V7_XGB_d6_pure.npy").astype(np.float64)
    v7_tc = np.load("runs/v042/pod_pull/counter_v7/test_V7_XGB_d6_pure.npy").astype(np.float64)
    cp_v = 0.40 * b1_vc + 0.25 * v6_vc + 0.35 * v7_vc
    cp_t = 0.40 * b1_tc + 0.25 * v6_tc + 0.35 * v7_tc

    hits_v, _, _ = fixed_hits("val")
    neg_v = same_user_repeat_neg_mask("val")
    s37_v = tau_fv * base_zv + 0.95 * b1_vc + 1e3 * hits_v - 3.0 * neg_v
    base_v = (tau_fv * base_zv + 0.95 * cp_v + 1e3 * hits_v - 3.0 * neg_v).astype(np.float64)
    base_t = (tau_ft * base_zt + 0.95 * cp_t).astype(np.float64)
    nd37 = ndcg_by_group(y_v, s37_v, m_v, (None,))["ndcg"]

    Xv, Xt, names, blocks, ev_v, ev_t, K2c_v, K2c_t, K3_v, K3_t = build_zero_drift_nonlinear_matrix(
        base_zv, base_zt, cp_v, cp_t, has_v, has_t, m_v, m_t
    )
    print(f"Built zero-drift nonlinear matrix: val={Xv.shape}, test={Xt.shape} in {time.time()-t0:.1f}s", flush=True)
    (OUT / "feature_names.json").write_text(json.dumps(names, indent=2))

    # Reference Linear QSM (v042a)
    X1v = np.hstack([blocks["v123"][0], blocks["knn1"][0], ev_v])
    X1t = np.hstack([blocks["v123"][1], blocks["knn1"][1], ev_t])
    X2v = np.hstack([blocks["v123"][0], blocks["v4"][0], blocks["knn1"][0], blocks["knn2"][0]])
    X2t = np.hstack([blocks["v123"][1], blocks["v4"][1], blocks["knn1"][1], blocks["knn2"][1]])
    o1, t1, _ = fit_predict_qsm(base_v, np.zeros(len(X1t)), X1v, X1t, y_v, m_v, reg=800.0)
    o2, t2, _ = fit_predict_qsm(base_v, np.zeros(len(X2t)), X2v, X2t, y_v, m_v, reg=1000.0)
    w1f = fit_qsm_weights(base_v, X1v, y_v, m_v, fit_v | tune_v, reg=800.0)
    w2f = fit_qsm_weights(base_v, X2v, y_v, m_v, fit_v | tune_v, reg=1000.0)
    lin_oof = 0.60 * o1 + 0.40 * o2
    lin_tst = 0.60 * t1 + 0.40 * t2
    lin_fwd = 0.60 * (X1v @ w1f) + 0.40 * (X2v @ w2f)
    nd_v42a = ndcg_by_group(y_v, base_v + lin_oof, m_v, (None,))["ndcg"]
    nd_v42a_fwd = ndcg_by_group(y_v, base_v + lin_fwd, m_v, (None,))["ndcg"]
    print(f"REF v042a Linear QSM: val={nd_v42a.mean():.6f} (vs37 {nd_v42a.mean()-nd37.mean():+.6f}) | FWD->late={nd_v42a_fwd[late_v].mean()-nd37[late_v].mean():+.5f} (ll={nd_v42a_fwd[llong_v].mean()-nd37[llong_v].mean():+.5f})", flush=True)

    # IMPORTANT: For CatBoost QuerySoftMax residual learning, exclude hits/negs from baseline during training so softmax isn't numerically saturated on hits!
    base_v_clean = (tau_fv * base_zv + 0.95 * cp_v).astype(np.float64)
    base_t_clean = (tau_ft * base_zt + 0.95 * cp_t).astype(np.float64)

    r_ft = np.repeat(fit_v | tune_v, m_v)
    r_la = np.repeat(late_v, m_v)

    def audit_and_save(tag, oof_res, tst_res, fwd_late_res, t1):
        nd = ndcg_by_group(y_v, base_v + oof_res, m_v, (None,))["ndcg"]
        fwd_full = np.zeros_like(oof_res); fwd_full[r_la] = fwd_late_res
        ndf = ndcg_by_group(y_v, base_v + fwd_full, m_v, (None,))["ndcg"]
        p37 = paired(nd, nd37, m_v > 0)
        p42 = paired(nd, nd_v42a, m_v > 0)
        print(
            f"  [{tag:18s}] ({time.time()-t1:4.0f}s) | val={nd.mean():.6f} (vs37 {p37['delta']:+.6f}, vs42a {p42['delta']:+.6f}) | "
            f"fit={nd[fit_v].mean()-nd37[fit_v].mean():+.5f} tune={nd[tune_v].mean()-nd37[tune_v].mean():+.5f} "
            f"late={nd[late_v].mean()-nd37[late_v].mean():+.5f} ll={nd[llong_v].mean()-nd37[llong_v].mean():+.5f} | "
            f"FWD->late={ndf[late_v].mean()-nd37[late_v].mean():+.5f} (ll={ndf[llong_v].mean()-nd37[llong_v].mean():+.5f}) | "
            f"std v/t={oof_res.std():.4f}/{tst_res.std():.4f} ({100*tst_res.std()/max(oof_res.std(),1e-9):.1f}%)",
            flush=True,
        )
        # Also test 50/50 blend with v042a Linear QSM!
        b_oof = 0.50 * lin_oof + 0.50 * oof_res
        b_fwd = 0.50 * lin_fwd[r_la] + 0.50 * fwd_late_res
        bf_all = lin_fwd.copy(); bf_all[r_la] = b_fwd
        ndb = ndcg_by_group(y_v, base_v + b_oof, m_v, (None,))["ndcg"]
        ndbf = ndcg_by_group(y_v, base_v + bf_all, m_v, (None,))["ndcg"]
        pb42 = paired(ndb, nd_v42a, m_v > 0)
        print(
            f"     +50% lin_v42a : val={ndb.mean():.6f} (vs37 {ndb.mean()-nd37.mean():+.6f}, vs42a {pb42['delta']:+.6f} CI[{pb42['cluster_ci95'][0]:+.5f},{pb42['cluster_ci95'][1]:+.5f}]) | "
            f"late={ndb[late_v].mean()-nd37[late_v].mean():+.5f} | FWD->late={ndbf[late_v].mean()-nd37[late_v].mean():+.5f} (vs42a_fwd {ndbf[late_v].mean()-nd_v42a_fwd[late_v].mean():+.5f})",
            flush=True,
        )
        np.save(OUT / f"val_{tag}.npy", oof_res.astype(np.float32))
        np.save(OUT / f"test_{tag}.npy", tst_res.astype(np.float32))
        np.save(OUT / f"fwdlate_{tag}.npy", fwd_late_res.astype(np.float32))

    # --- Model 1 & 2: CatBoost Residual QuerySoftMax (depth=4 and depth=5, strong L2 reg!) ---
    pool_t = Pool(Xv[:1], group_id=gid_v[:1])  # dummy warmup
    del pool_t
    pool_t_res = Pool(Xt, group_id=gid_t, baseline=np.zeros(len(Xt), np.float64))
    pool_la_res = Pool(Xv[r_la], group_id=gid_v[r_la], baseline=np.zeros(int(r_la.sum()), np.float64))

    for tag, depth, iters, lr, l2, rsm, seeds in [
        ("NL_CB_QSM_d4", 4, 650, 0.030, 50.0, 0.45, (101, 102)),
        ("NL_CB_QSM_d5", 5, 550, 0.025, 65.0, 0.40, (201, 202)),
        ("NL_CB_QSM_d6", 6, 450, 0.025, 80.0, 0.35, (301, 302)),
    ]:
        t1 = time.time()
        oof_r = np.zeros(len(y_v), np.float64)
        tst_r = np.zeros(len(Xt), np.float64)
        for sd in seeds:
            for k in range(5):
                tr, te = row_fold != k, row_fold == k
                ptr = Pool(Xv[tr], label=y_v[tr], group_id=gid_v[tr], baseline=base_v_clean[tr])
                pte = Pool(Xv[te], group_id=gid_v[te], baseline=np.zeros(int(te.sum()), np.float64))
                cb = CatBoostRanker(
                    loss_function="QuerySoftMax", iterations=iters, learning_rate=lr, depth=depth,
                    l2_leaf_reg=l2, rsm=rsm, border_count=128, random_seed=sd * 10 + k,
                    thread_count=28, verbose=0,
                )
                cb.fit(ptr)
                oof_r[te] += cb.predict(pte) / len(seeds)
                tst_r += cb.predict(pool_t_res) / (5.0 * len(seeds))
        # Strict forward fit+tune -> unseen late!
        fwd_r = np.zeros(int(r_la.sum()), np.float64)
        p_ft = Pool(Xv[r_ft], label=y_v[r_ft], group_id=gid_v[r_ft], baseline=base_v_clean[r_ft])
        for sd in seeds:
            cb_f = CatBoostRanker(
                loss_function="QuerySoftMax", iterations=iters, learning_rate=lr, depth=depth,
                l2_leaf_reg=l2, rsm=rsm, border_count=128, random_seed=sd * 10 + 99,
                thread_count=28, verbose=0,
            )
            cb_f.fit(p_ft)
            fwd_r += cb_f.predict(pool_la_res) / len(seeds)
        audit_and_save(tag, oof_r, tst_r, fwd_r, t1)

    # --- Model 4: Residual LightGBM Soft-NDCG (cross_entropy on y/IDCG with init_score=calibrated base_v_clean!) ---
    t1 = time.time()
    y_soft = soft_target(y_v, m_v)
    # Calibrate additive offset for soft-target cross_entropy init_score
    cal_lgb = minimize(
        lambda w: np.mean(np.logaddexp(0, w[0] * base_v_clean + w[1]) - y_soft * (w[0] * base_v_clean + w[1])),
        [1.0, -0.5], method="BFGS",
    ).x
    init_v_lgb = cal_lgb[0] * base_v_clean + cal_lgb[1]
    oof_l = np.zeros(len(y_v), np.float64)
    tst_l = np.zeros(len(Xt), np.float64)
    params_l = dict(
        objective="cross_entropy", learning_rate=0.025, num_leaves=15, min_data_in_leaf=500,
        feature_fraction=0.40, bagging_fraction=0.80, bagging_freq=1, lambda_l2=60.0,
        verbosity=-1, num_threads=28, force_col_wise=True,
    )
    for sd in (401, 402):
        for k in range(5):
            tr, te = row_fold != k, row_fold == k
            dtr = lgb.Dataset(Xv[tr], label=y_soft[tr], init_score=init_v_lgb[tr])
            mdl = lgb.train({**params_l, "seed": sd * 10 + k}, dtr, 450)
            oof_l[te] += mdl.predict(Xv[te], raw_score=True, num_threads=28) / 2.0
            tst_l += mdl.predict(Xt, raw_score=True, num_threads=28) / 10.0
    fwd_l = np.zeros(int(r_la.sum()), np.float64)
    d_ft = lgb.Dataset(Xv[r_ft], label=y_soft[r_ft], init_score=init_v_lgb[r_ft])
    for sd in (401, 402):
        mdl_f = lgb.train({**params_l, "seed": sd * 10 + 99}, d_ft, 450)
        fwd_l += mdl_f.predict(Xv[r_la], raw_score=True, num_threads=28) / 2.0
    audit_and_save("NL_LGB_Soft15", oof_l, tst_l, fwd_l, t1)

    print(f"\nDONE Nonlinear Zero-Drift Residual QSM Suite in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
