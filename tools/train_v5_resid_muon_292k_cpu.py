"""Train Modern 292,754-Feed MuonTabR+MegaV2+DeepInt Residual GBDT Suite (R292_v5_Muon) on 32-Core CPU!

Replaces stale v042 r1_xg/r1_cb (which were trained on v037 0.398 errors WITHOUT g16/ctx21/covis3/MuonTabR!)
with a brand-new multi-paradigm residual tree suite trained directly on top of MT18_edge + MR3 + DIR2
across ALL 292,754 randomized train feeds (~27.2M rows, ZERO val labels, ZERO luo5 leak, ZERO PositionBiasHead!):
  - base_margin = calibrated log-odds of (0.45*MT18 + 0.30*MR3 + 0.25*DIR2) [or MT18+MR3 if subset]
  - Features = X299 (X170 + g16 + ctx21 + covis3 + gk26 + coec12 + hdiv8 + anon)
             + 15 Neural-Interaction features (per-arch z, pairwise disagreements MT18-MR3/MT18-DIR2/MR3-DIR2,
               ensemble std, softmax p_s, gap_top, within-feed/within-cat margin of s_ens)!
  - Models: R5_LGB_BCE, R5_LGB_XENDCG, R5_XGB_d6, R5_XGB_lg63, R5_CB_QSM_d7 (all fresh-centered!)
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostRanker, Pool
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.valstack import soft_target
from tools.make_sub_v043 import fc
from tools.train_v5_standalone_292k_cpu import BASE, GK, NN, assemble_matrix, feed_z_and_gap, feed_z_only

D44 = Path("/data/avito_v044")
D45 = Path("/data/avito_v045")


def malloc_trim():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def frcen(x: np.ndarray, fresh_mask: np.ndarray) -> np.ndarray:
    y = x.astype(np.float64).copy()
    y[fresh_mask] -= y[fresh_mask].mean()
    y[~fresh_mask] -= y[~fresh_mask].mean()
    return y.astype(np.float32)


def build_neural_meta(arch_list: list[tuple[str, float, np.ndarray]], m: np.ndarray, cat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (s_ens [N] float64, meta_feats [N, K] float32) from list of (name, weight, raw_score) + slate competition."""
    wsum = sum(w for _, w, _ in arch_list)
    normed = []
    zs = []
    for _, w, sc in arch_list:
        c = fc(sc.astype(np.float64), m)
        c /= (float(c.std()) + 1e-6)
        normed.append((w / wsum, c))
        zs.append(feed_z_only(c, m))
    s_ens = sum(w * c for w, c in normed)
    s_ens = fc(s_ens, m)
    sz, sg = feed_z_and_gap(s_ens, m)

    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    mx = np.repeat(np.maximum.reduceat(s_ens, st), m)
    es = np.exp(np.clip(s_ens - mx, -30.0, 0.0))
    ps = (es / np.repeat(np.add.reduceat(es, st), m)).astype(np.float32)
    s_sd = np.sqrt(np.repeat(np.add.reduceat(s_ens ** 2, st) / m, m)).astype(np.float32)
    # Slate uncertainty (entropy) & top-1 confidence & gap-to-best-competitor (top2 margin!)
    ent = np.repeat(np.add.reduceat(-ps.astype(np.float64) * np.log(ps.astype(np.float64) + 1e-12), st), m).astype(np.float32)
    top1_p = np.repeat(np.maximum.reduceat(ps, st), m).astype(np.float32)
    # Exact within-feed gap to strongest OTHER competitor & within-category (s_ens - cat_max, s_ens - cat_mean, cat_prob_mass)!
    fid = np.repeat(np.arange(len(m), dtype=np.int64), m)
    key = fid * 128 + cat.astype(np.int64)
    ord_k = np.argsort(key, kind="mergesort")
    ks = key[ord_k]
    change = np.r_[True, ks[1:] != ks[:-1]]
    gst = np.flatnonzero(change)
    gcnt = np.diff(np.r_[gst, len(ks)])
    ss_k = s_ens[ord_k]
    ps_k = ps[ord_k].astype(np.float64)
    c_max_k = np.repeat(np.maximum.reduceat(ss_k, gst), gcnt)
    c_mean_k = np.repeat(np.add.reduceat(ss_k, gst) / gcnt, gcnt)
    c_pmass_k = np.repeat(np.add.reduceat(ps_k, gst), gcnt)
    cat_gap = np.empty(len(s_ens), dtype=np.float32)
    cat_dm = np.empty(len(s_ens), dtype=np.float32)
    cat_pm = np.empty(len(s_ens), dtype=np.float32)
    cat_gap[ord_k] = np.clip(ss_k - c_max_k, -10.0, 0.0).astype(np.float32)
    cat_dm[ord_k] = np.clip(ss_k - c_mean_k, -8.0, 8.0).astype(np.float32)
    cat_pm[ord_k] = c_pmass_k.astype(np.float32)

    # Exact gap to #2 in feed for #1 item (and gap to #1 for all others)
    is_top1 = (s_ens >= mx - 1e-7)
    s_no_top1 = np.where(is_top1, -1e9, s_ens)
    mx2 = np.repeat(np.maximum.reduceat(s_no_top1, st), m)
    gap_comp = np.clip(np.where(is_top1, s_ens - mx2, s_ens - mx), -8.0, 8.0).astype(np.float32)

    z_mat = np.vstack(zs)
    arch_std = np.std(z_mat, axis=0).astype(np.float32) if len(zs) > 1 else np.zeros_like(sz)

    cols = [
        s_ens.astype(np.float32), sz, sg, ps,
        np.log1p(ps * np.repeat(m.astype(np.float32), m)),
        s_sd, arch_std, ent, top1_p, gap_comp, cat_gap, cat_dm, cat_pm,
    ]
    for z in zs:
        cols.append(z)
        cols.append(np.clip(z - sz, -5.0, 5.0))
    for i in range(len(zs)):
        for j in range(i + 1, len(zs)):
            cols.append(np.clip(zs[i] - zs[j], -5.0, 5.0))
    return s_ens, np.column_stack(cols).astype(np.float32)


def calibrate_bce_margin(s_tr: np.ndarray, m_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
    """Fit exact 3-param logistic calibration w0*s + w1*log(m) + w2 on subsampled train_292k."""
    lm = np.repeat(np.log(m_tr.astype(np.float64)), m_tr)
    sub = slice(None, None, 10)
    xs, lms, ys = s_tr[sub], lm[sub], y_tr[sub].astype(np.float64)
    res = minimize(
        lambda w: np.mean(np.logaddexp(0.0, w[0] * xs + w[1] * lms + w[2]) - ys * (w[0] * xs + w[1] * lms + w[2])),
        [1.1, -0.2, -3.5], method="BFGS",
    ).x
    print(f"  [calib] base_margin params: w_s={res[0]:.4f}, w_logm={res[1]:.4f}, b={res[2]:.4f}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="lgb_bce,lgb_softce,lgb_lambda,xgb_d6,xgb_lg63,cb_qsm")
    ap.add_argument("--neural-dir", type=Path, default=BASE / "neural_292k")
    ap.add_argument("--out", type=Path, default=BASE / "resid_v5_muon")
    ap.add_argument("--threads", type=int, default=28)
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    want = [s.strip() for s in a.models.split(",") if s.strip()]

    feeds_all = np.load(GK / "feeds_292k.npy").astype(np.int64)
    m_full = np.load(NN / "train/m.npy")
    co_full = np.r_[0, np.cumsum(m_full, dtype=np.int64)]
    rows_all = np.concatenate([np.arange(co_full[f], co_full[f + 1], dtype=np.int64) for f in feeds_all])

    X_v0 = np.load(BASE / "val_X299.npy")
    X_t0 = np.load(BASE / "test_X299.npy")
    X_tr0, m_tr, _ = assemble_matrix("train_292k", feeds_all, rows_all)
    y_tr = np.load(BASE / "train_292k_y.npy").astype(np.float32)
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.float32)
    m_t = np.load(NN / "test/m.npy").astype(np.int32)
    fr_v = np.load(NN / "val/st_ic.npy") == 0
    fr_t = np.load(NN / "test/st_ic.npy") == 0
    _, _, late_v = val_splits()

    # Load available scored modern Stage-1 architectures on train_292k + val + test
    specs = [
        ("MT18", 0.42, a.neural_dir / "train_292k_MT18.npy", D45 / "MT18_edge_g16_pfdclean_s972/val_scores.npy", D45 / "MT18_edge_g16_pfdclean_s972/test_scores.npy"),
        ("MR3",  0.33, a.neural_dir / "train_292k_MR3.npy",  D44 / "MR3_MegaV2_d384/val_scores.npy",              D44 / "MR3_MegaV2_d384/test_scores.npy"),
        ("DIR2", 0.25, a.neural_dir / "train_292k_DIR2.npy", D44 / "DIR2_DeepInt_G16/val_scores.npy",             D44 / "DIR2_DeepInt_G16/test_scores.npy"),
    ]
    tr_list, v_list, t_list = [], [], []
    for nm, w, ptr, pv, pt in specs:
        if ptr.exists():
            tr_list.append((nm, w, np.load(ptr)))
            v_list.append((nm, w, np.load(pv)))
            t_list.append((nm, w, np.load(pt)))
    assert len(tr_list) >= 1, f"No scored neural_292k files found in {a.neural_dir}!"
    print(f"[R292_v5] Active base architectures ({len(tr_list)}): {[x[0] for x in tr_list]}", flush=True)

    s_tr, M_tr = build_neural_meta(tr_list, m_tr, X_tr0[:, 169].astype(np.int32))
    s_v, M_v = build_neural_meta(v_list, m_v, X_v0[:, 169].astype(np.int32))
    s_t, M_t = build_neural_meta(t_list, m_t, X_t0[:, 169].astype(np.int32))

    w_cal = calibrate_bce_margin(s_tr, m_tr, y_tr)
    bm_tr = (w_cal[0] * s_tr + w_cal[1] * np.repeat(np.log(m_tr.astype(np.float64)), m_tr) + w_cal[2]).astype(np.float32)
    bm_v = (w_cal[0] * s_v + w_cal[1] * np.repeat(np.log(m_v.astype(np.float64)), m_v) + w_cal[2]).astype(np.float32)
    bm_t = (w_cal[0] * s_t + w_cal[1] * np.repeat(np.log(m_t.astype(np.float64)), m_t) + w_cal[2]).astype(np.float32)
    # Listwise centered margin (for QSM / XENDCG)
    bm_tr_c = (w_cal[0] * s_tr).astype(np.float32)
    bm_v_c = (w_cal[0] * s_v).astype(np.float32)

    X_tr = np.hstack([X_tr0, M_tr]).astype(np.float32)
    X_v = np.hstack([X_v0, M_v]).astype(np.float32)
    X_t = np.hstack([X_t0, M_t]).astype(np.float32)
    del X_tr0, X_v0, X_t0, M_tr, M_v, M_t
    malloc_trim()
    print(f"[R292_v5] Combined matrix X_tr={X_tr.shape} ({X_tr.nbytes/1e9:.2f} GB)", flush=True)

    nd0 = ndcg_by_group(y_v, bm_v_c, m_v, (None,))["ndcg"]
    q0 = qsm_loss_np(bm_v_c, y_v, m_v, m_v > 0)
    ql0 = qsm_loss_np(bm_v_c, y_v, m_v, late_v)
    print(f"  [BASE ({'+'.join(x[0] for x in tr_list)})] val={nd0.mean():.6f} late={nd0[late_v].mean():.5f} | QSM={q0:.5f} late={ql0:.5f}", flush=True)
    cat_idx = 169

    def report_and_save(tag: str, dv_raw: np.ndarray, dt_raw: np.ndarray):
        dv = frcen(fc(dv_raw.astype(np.float64), m_v), fr_v)
        dt = frcen(fc(dt_raw.astype(np.float64), m_t), fr_t)
        np.save(a.out / f"val_{tag}.npy", dv)
        np.save(a.out / f"test_{tag}.npy", dt)
        sc = bm_v_c + dv
        nd = ndcg_by_group(y_v, sc, m_v, (None,))["ndcg"]
        qa = qsm_loss_np(sc, y_v, m_v, m_v > 0)
        ql = qsm_loss_np(sc, y_v, m_v, late_v)
        print(
            f"  [{tag:16s}] val={nd.mean():.6f} ({nd.mean()-nd0.mean():+.5f}) late={nd[late_v].mean():.5f} ({nd[late_v].mean()-nd0[late_v].mean():+.5f}) "
            f"| QSM={qa:.5f} ({qa-q0:+.5f}) late={ql:.5f} ({ql-ql0:+.5f}) | std v/t={dv.std():.4f}/{dt.std():.4f} ({100*dt.std()/dv.std():.1f}%)",
            flush=True,
        )

    # 1. R5_LGB_BCE (calibrated binary log-odds residual)
    if "lgb_bce" in want and not (a.out / "test_R5_LGB_BCE.npy").exists():
        t1 = time.time()
        print("\n=== [1] Training R5_LGB_BCE (leaves=79, 850 trees, init_score=base_margin) ===", flush=True)
        dtr = lgb.Dataset(X_tr, label=y_tr, init_score=bm_tr, categorical_feature=[cat_idx], free_raw_data=False)
        dva = lgb.Dataset(X_v, label=y_v, init_score=bm_v, categorical_feature=[cat_idx], reference=dtr, free_raw_data=False)
        params = dict(
            objective="binary", metric="binary_logloss", learning_rate=0.04, num_leaves=79,
            min_data_in_leaf=500, feature_fraction=0.50, bagging_fraction=0.80, bagging_freq=1,
            lambda_l2=45.0, max_bin=255, num_threads=a.threads, force_col_wise=True, verbose=-1, seed=30261,
        )
        mod = lgb.train(params, dtr, num_boost_round=850, valid_sets=[dva], callbacks=[lgb.log_evaluation(250)])
        dv = mod.predict(X_v, raw_score=True, num_threads=a.threads)
        dt = mod.predict(X_t, raw_score=True, num_threads=a.threads)
        report_and_save("R5_LGB_BCE", dv, dt)
        print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)
        del dtr, dva, mod; malloc_trim()

    # 2a. R5_LGB_SoftCE (Bayes-optimal expected-NDCG y/IDCG(K) residual — cleanest listwise-weighted LightGBM!)
    if "lgb_softce" in want and not (a.out / "test_R5_LGB_SoftCE.npy").exists():
        t1 = time.time()
        print("\n=== [2a] Training R5_LGB_SoftCE (cross_entropy soft_target, leaves=79, 850 trees, init_score=base_margin) ===", flush=True)
        y_soft_tr = soft_target(y_tr.astype(np.int8), m_tr)
        y_soft_v = soft_target(y_v.astype(np.int8), m_v)
        w_sc = calibrate_bce_margin(s_tr, m_tr, y_soft_tr)
        bm_tr_s = (w_sc[0] * s_tr + w_sc[1] * np.repeat(np.log(m_tr.astype(np.float64)), m_tr) + w_sc[2]).astype(np.float32)
        bm_v_s = (w_sc[0] * s_v + w_sc[1] * np.repeat(np.log(m_v.astype(np.float64)), m_v) + w_sc[2]).astype(np.float32)
        dtr = lgb.Dataset(X_tr, label=y_soft_tr, init_score=bm_tr_s, categorical_feature=[cat_idx], free_raw_data=False)
        dva = lgb.Dataset(X_v, label=y_soft_v, init_score=bm_v_s, categorical_feature=[cat_idx], reference=dtr, free_raw_data=False)
        params = dict(
            objective="cross_entropy", metric="cross_entropy", learning_rate=0.04, num_leaves=79,
            min_data_in_leaf=500, feature_fraction=0.50, bagging_fraction=0.80, bagging_freq=1,
            lambda_l2=50.0, max_bin=255, num_threads=a.threads, force_col_wise=True, verbose=-1, seed=30269,
        )
        mod = lgb.train(params, dtr, num_boost_round=850, valid_sets=[dva], callbacks=[lgb.log_evaluation(250)])
        dv = mod.predict(X_v, raw_score=True, num_threads=a.threads)
        dt = mod.predict(X_t, raw_score=True, num_threads=a.threads)
        report_and_save("R5_LGB_SoftCE", dv, dt)
        print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)
        del dtr, dva, mod, y_soft_tr, y_soft_v; malloc_trim()

    # 2b. R5_LGB_Lambda (tight top-20 LambdaRank residual on top of base_margin — 500 trees at exact peak!)
    if "lgb_lambda" in want and not (a.out / "test_R5_LGB_Lambda.npy").exists():
        t1 = time.time()
        print("\n=== [2b] Training R5_LGB_Lambda (lambdarank trunc=20, leaves=63, 500 trees, init_score=base_margin) ===", flush=True)
        dtr = lgb.Dataset(X_tr, label=y_tr, group=m_tr, init_score=bm_tr_c, categorical_feature=[cat_idx], free_raw_data=False)
        dva = lgb.Dataset(X_v, label=y_v, group=m_v, init_score=bm_v_c, categorical_feature=[cat_idx], reference=dtr, free_raw_data=False)
        params = dict(
            objective="lambdarank", metric="ndcg", ndcg_eval_at=[5, 10], lambdarank_truncation_level=20,
            learning_rate=0.03, num_leaves=63,
            min_data_in_leaf=600, feature_fraction=0.55, bagging_fraction=0.80, bagging_freq=1,
            lambda_l2=60.0, max_bin=255, num_threads=a.threads, force_col_wise=True, verbose=-1, seed=30262,
        )
        mod = lgb.train(params, dtr, num_boost_round=500, valid_sets=[dva], callbacks=[lgb.log_evaluation(250)])
        dv = mod.predict(X_v, raw_score=True, num_threads=a.threads)
        dt = mod.predict(X_t, raw_score=True, num_threads=a.threads)
        report_and_save("R5_LGB_Lambda", dv, dt)
        print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)
        del dtr, dva, mod; malloc_trim()

    # 3. R5_XGB_d6 & R5_XGB_lg63 (depthwise + lossguide residual!)
    if ("xgb_d6" in want and not (a.out / "test_R5_XGB_d6.npy").exists()) or ("xgb_lg63" in want and not (a.out / "test_R5_XGB_lg63.npy").exists()):
        dtr = xgb.QuantileDMatrix(X_tr, label=y_tr, base_margin=bm_tr, max_bin=256)
        dva = xgb.DMatrix(X_v)
        dte = xgb.DMatrix(X_t)
        if "xgb_d6" in want and not (a.out / "test_R5_XGB_d6.npy").exists():
            t1 = time.time()
            print("\n=== [3] Training R5_XGB_d6 (depth=6, 950 trees, base_margin) ===", flush=True)
            params = dict(
                objective="binary:logistic", tree_method="hist", device="cpu", nthread=a.threads,
                max_depth=6, learning_rate=0.035, min_child_weight=120.0,
                subsample=0.80, colsample_bytree=0.55, reg_lambda=40.0, reg_alpha=4.0, seed=30263,
            )
            bst = xgb.train(params, dtr, num_boost_round=950)
            report_and_save("R5_XGB_d6", bst.predict(dva, output_margin=True), bst.predict(dte, output_margin=True))
            print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)
            del bst
        if "xgb_lg63" in want and not (a.out / "test_R5_XGB_lg63.npy").exists():
            t1 = time.time()
            print("\n=== [4] Training R5_XGB_lg63 (lossguide max_leaves=63, 950 trees, base_margin) ===", flush=True)
            params = dict(
                objective="binary:logistic", tree_method="hist", device="cpu", nthread=a.threads,
                grow_policy="lossguide", max_leaves=63, max_depth=12, learning_rate=0.035, min_child_weight=120.0,
                subsample=0.80, colsample_bytree=0.55, reg_lambda=45.0, reg_alpha=4.0, seed=30264,
            )
            bst = xgb.train(params, dtr, num_boost_round=950)
            report_and_save("R5_XGB_lg63", bst.predict(dva, output_margin=True), bst.predict(dte, output_margin=True))
            print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)
            del bst
        del dtr, dva, dte; malloc_trim()

    # 5. R5_CB_QSM_d6 (oblivious-tree listwise QuerySoftMax residual — fast CPU depth=6, rsm=0.35, 160k recent feeds!)
    if "cb_qsm" in want and not (a.out / "test_R5_CB_QSM_d6.npy").exists():
        t1 = time.time()
        n_cb_f = min(len(m_tr), 160_000)
        cb_off = int(m_tr[: len(m_tr) - n_cb_f].sum())
        m_cb = m_tr[-n_cb_f:]
        print(f"\n=== [5] Training R5_CB_QSM_d6 (QuerySoftMax depth=6, 800 trees, {n_cb_f:,} recent feeds, baseline=base_margin) ===", flush=True)
        gid_tr = np.repeat(np.arange(len(m_cb), dtype=np.int32), m_cb)
        gid_v = np.repeat(np.arange(len(m_v), dtype=np.int32), m_v)
        gid_t = np.repeat(np.arange(len(m_t), dtype=np.int32), m_t)
        ptr = Pool(data=X_tr[cb_off:], label=y_tr[cb_off:], group_id=gid_tr, baseline=bm_tr_c[cb_off:])
        pva = Pool(data=X_v, label=y_v, group_id=gid_v, baseline=bm_v_c)
        cb = CatBoostRanker(
            loss_function="QuerySoftMax", depth=6, iterations=800, learning_rate=0.06,
            l2_leaf_reg=35.0, rsm=0.35, border_count=64,
            thread_count=a.threads, random_seed=30265, verbose=200,
        )
        cb.fit(ptr, eval_set=pva, use_best_model=False)
        # CatBoost predict(Pool WITHOUT baseline) returns pure residual delta!
        dv = cb.predict(Pool(data=X_v, group_id=gid_v))
        dt = cb.predict(Pool(data=X_t, group_id=gid_t))
        report_and_save("R5_CB_QSM_d6", dv, dt)
        print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)
        del ptr, pva, cb; malloc_trim()

    print(f"\nALL R292_v5_Muon RESIDUAL GBDTS COMPLETE in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
