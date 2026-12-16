"""Train 100% Standalone (Zero-NN-Input, Zero-Val-Label, Zero-luo5) Multi-Paradigm Stage-1 GBDT Suite on 292,754 Randomized Feeds!

Feature universe (~299 clean float32 cols):
  - X170 (170 cols: f1..f5, phi5, hist attention, cat competition, cc cosine diffusion, daily-rate stats, category_id)
  - global16 (16 cols) + feed-relative z-score & gap-to-max on top 8 g16 cols (32 cols)
  - ctx21 (21) + covis3 (3) + xp_imp_c50 (1) + feed-z & gap-to-max on top 4 (33 cols) [ZERO luo5!]
  - gk26 (26 cols: causal Graph-KNN v4 + ev10) + feed-z on top 10 cols (36 cols)
  - coec12 (12 cols: expanding-day 1d/3d/14d position-debiased COEC & velocity) + feed-z on top 4 (16 cols)
  - hdiv8 (8 cols: history category entropy & top1/top2 cat match) + anon interactions (12 cols)

Models trained on 32-core CPU (selectable via --models):
  1. lgb_xendcg:  LightGBM rank_xendcg (listwise expected-NDCG)
  2. lgb_softce:  LightGBM cross_entropy on listwise soft_target (calibrated smooth probability)
  3. lgb_lambda:  LightGBM lambdarank (truncation_level=20, top-K NDCG focus)
  4. xgb_bce:     XGBoost hist binary:logistic depth=7
  5. xgb_lg:      XGBoost hist lossguide max_leaves=95
  6. cb_qsm:      CatBoost QuerySoftMax oblivious depth=7
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostRanker, Pool
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.valstack import soft_target
from tools.make_sub_v043 import fc

NN = Path("artifacts/nn")
G16 = Path("/data/avito_v042/global16")
GK = Path("runs/v042/causal_292k_graph_ev")
S533 = Path("runs/v042/standalone_533k")
BASE = Path("/data/avito_v049_cpu")


def malloc_trim():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def feed_z_and_gap(x: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    xd = np.nan_to_num(x.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mu = np.repeat(np.add.reduceat(xd, st) / m, m)
    sd = np.sqrt(np.repeat(np.add.reduceat((xd - mu) ** 2, st) / m, m)) + 1e-5
    mx = np.repeat(np.maximum.reduceat(xd, st), m)
    z = np.clip((xd - mu) / sd, -6.0, 6.0).astype(np.float32)
    g = np.clip(xd - mx, -10.0, 0.0).astype(np.float32)
    return z, g


def feed_z_only(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    xd = np.nan_to_num(x.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mu = np.repeat(np.add.reduceat(xd, st) / m, m)
    sd = np.sqrt(np.repeat(np.add.reduceat((xd - mu) ** 2, st) / m, m)) + 1e-5
    return np.clip((xd - mu) / sd, -6.0, 6.0).astype(np.float32)


def assemble_matrix(split: str, feeds: np.ndarray | None = None, rows: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build exact 299-col float32 matrix for split in ('train_292k', 'val', 'test')."""
    t0 = time.time()
    raw_sp = "train" if split == "train_292k" else split
    sd = NN / raw_sp
    if split == "train_292k":
        assert feeds is not None and rows is not None
        m = np.load(BASE / "train_292k_m.npy").astype(np.int32)
        h = np.load(sd / "h.npy")[feeds].astype(np.float32)
        uid = np.load(sd / "user_id.npy")[feeds]
        X170 = np.load(BASE / "train_292k_X170.npy", mmap_mode="r")
        g16 = np.asarray(np.load(G16 / "train_g16.npy", mmap_mode="r")[rows], dtype=np.float32)
        gk = np.asarray(np.load(GK / "train_292k_gk_ev.npy", mmap_mode="r"), dtype=np.float32)
        hfd = BASE / "hfeat/train_292k"
        coec = np.asarray(np.load(BASE / "coec12/train_292k_coec12.npy", mmap_mode="r"), dtype=np.float32)
        hdiv = np.asarray(np.load(BASE / "hdiv8/train_292k_hdiv8.npy", mmap_mode="r"), dtype=np.float32)
    else:
        m = np.load(sd / "m.npy").astype(np.int32)
        h = np.load(sd / "h.npy").astype(np.float32)
        uid = np.load(sd / "user_id.npy")
        X170 = np.load(S533 / f"{split}_X170.npy", mmap_mode="r")
        g16 = np.asarray(np.load(G16 / f"{split}_g16.npy", mmap_mode="r"), dtype=np.float32)
        gk = np.asarray(np.load(GK / f"{split}_gk_ev.npy", mmap_mode="r"), dtype=np.float32)
        hfd = BASE / f"hfeat/{split}"
        coec = np.asarray(np.load(BASE / f"coec12/{split}_coec12.npy", mmap_mode="r"), dtype=np.float32)
        hdiv = np.asarray(np.load(BASE / f"hdiv8/{split}_hdiv8.npy", mmap_mode="r"), dtype=np.float32)

    n = int(m.sum())
    ctx21 = np.clip(np.nan_to_num(np.asarray(np.load(hfd / "ctx21.npy", mmap_mode="r"), dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
    cov3 = np.nan_to_num(np.asarray(np.load(hfd / "covis3.npy", mmap_mode="r"), dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    xp50 = np.nan_to_num(np.asarray(np.load(hfd / "xp_imp_c50.npy", mmap_mode="r"), dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    g16 = np.clip(np.nan_to_num(g16, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
    gk = np.clip(np.nan_to_num(gk, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
    coec = np.clip(np.nan_to_num(coec, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
    hdiv = np.nan_to_num(hdiv, nan=0.0, posinf=0.0, neginf=0.0)

    # Preallocate exact output array [n, 299] in float32 to avoid double-RAM spike!
    g16_top = [0, 2, 3, 6, 9, 11, 13, 14]
    gk_top = [0, 1, 2, 3, 4, 7, 11, 13, 15, 19]
    coec_top = [0, 3, 5, 10]
    n_cols = 170 + 16 + 2 * len(g16_top) + 21 + 3 + 1 + 8 + 26 + len(gk_top) + 12 + len(coec_top) + 8 + 4
    X = np.empty((n, n_cols), dtype=np.float32)

    c = 0
    # Copy X170 chunkwise
    for s in range(0, n, 2_000_000):
        e = min(s + 2_000_000, n)
        X[s:e, :170] = np.nan_to_num(np.asarray(X170[s:e], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    c = 170

    X[:, c : c + 16] = g16
    c += 16
    for j in g16_top:
        z, g = feed_z_and_gap(g16[:, j], m)
        X[:, c] = z
        X[:, c + 1] = g
        c += 2

    X[:, c : c + 21] = ctx21
    c += 21
    X[:, c : c + 3] = cov3
    c += 3
    X[:, c] = xp50
    c += 1
    for arr in (ctx21[:, 0], ctx21[:, 12], cov3[:, 0], xp50):
        z, g = feed_z_and_gap(arr, m)
        X[:, c] = z
        X[:, c + 1] = g
        c += 2

    X[:, c : c + 26] = gk
    c += 26
    for j in gk_top:
        X[:, c] = feed_z_only(gk[:, j], m)
        c += 1

    X[:, c : c + 12] = coec
    c += 12
    for j in coec_top:
        X[:, c] = feed_z_only(coec[:, j], m)
        c += 1

    X[:, c : c + 8] = hdiv
    c += 8
    is_anon = np.repeat((uid == 0).astype(np.float32), m)
    h_log = np.repeat(np.log1p(h), m)
    X[:, c] = is_anon
    X[:, c + 1] = is_anon * h_log
    X[:, c + 2] = is_anon * X[:, 4]   # is_anon * f5
    X[:, c + 3] = is_anon * X[:, 14]  # is_anon * ucos
    c += 4
    assert c == n_cols, f"{c} != {n_cols}"

    names = (
        json.loads((S533 / "feature_names.json").read_text())
        + [f"g16_{j}" for j in range(16)]
        + [f"g16_{j}_{s}" for j in g16_top for s in ("z", "g")]
        + [f"ctx_{j}" for j in range(21)]
        + ["covis_invd20", "covis_pop", "covis_norm", "xp_imp_c50"]
        + [f"{nm}_{s}" for nm in ("ctx0", "ctx12", "cov0", "xp50") for s in ("z", "g")]
        + [f"gk_{j}" for j in range(26)]
        + [f"gk_{j}_z" for j in gk_top]
        + [f"coec_{j}" for j in range(12)]
        + [f"coec_{j}_z" for j in coec_top]
        + [f"hdiv_{j}" for j in range(8)]
        + ["is_anon", "is_anon_logh", "is_anon_f5", "is_anon_ucos"]
    )
    del g16, gk, ctx21, cov3, xp50, coec, hdiv
    malloc_trim()
    print(f"[X299] Assembled {split} {X.shape} ({X.nbytes/1e9:.2f} GB) in {time.time()-t0:.1f}s", flush=True)
    return X, m, names


def eval_single(name: str, vp: np.ndarray, tp: np.ndarray, y_v: np.ndarray, m_v: np.ndarray, m_t: np.ndarray, late_v: np.ndarray, mt8_v: np.ndarray):
    vc = fc(vp.astype(np.float64), m_v)
    tc = fc(tp.astype(np.float64), m_t)
    nd = ndcg_by_group(y_v, vc, m_v, (None,))["ndcg"]
    res = minimize_scalar(lambda a: qsm_loss_np(a * vc, y_v, m_v, m_v > 0), bounds=(0.2, 5.0), method="bounded")
    cq = float(res.fun)
    cql = qsm_loss_np(float(res.x) * vc, y_v, m_v, late_v)
    c8 = float(np.corrcoef(vc, mt8_v)[0, 1])
    par = 100.0 * tc.std() / vc.std()
    print(
        f"  [{name:16s}] val={nd.mean():.6f} late={nd[late_v].mean():.5f} m<=30={nd[m_v<=30].mean():.5f} "
        f"| calQ={cq:.5f} calQl={cql:.5f} (a={res.x:.2f}) | cMT8={c8:.4f} | t/v_sd={par:.1f}%",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="lgb_xendcg,lgb_softce,lgb_lambda,xgb_bce,cb_qsm")
    ap.add_argument("--threads", type=int, default=28)
    ap.add_argument("--max-feeds", type=int, default=292754)
    ap.add_argument("--out", type=Path, default=BASE / "standalone_v5")
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    want = [s.strip() for s in a.models.split(",") if s.strip()]

    feeds_all = np.load(GK / "feeds_292k.npy").astype(np.int64)
    m_full = np.load(NN / "train/m.npy")
    co_full = np.r_[0, np.cumsum(m_full, dtype=np.int64)]
    # Keep most recent max_feeds if capped
    if a.max_feeds < len(feeds_all):
        m_292 = np.load(BASE / "train_292k_m.npy")
        row_off = int(m_292[: len(feeds_all) - a.max_feeds].sum())
    else:
        row_off = 0

    X_v, m_v, names = assemble_matrix("val")
    X_t, m_t, _ = assemble_matrix("test")
    (a.out / "feature_names.json").write_text(json.dumps(names, indent=2))
    # Cache val/test X299 for DCNv2 & residual builders!
    if not (BASE / "val_X299.npy").exists():
        np.save(BASE / "val_X299.npy", X_v)
        np.save(BASE / "test_X299.npy", X_t)

    X_tr, m_tr, _ = assemble_matrix("train_292k", feeds_all, np.concatenate([np.arange(co_full[f], co_full[f + 1], dtype=np.int64) for f in feeds_all]))
    y_tr = np.load(BASE / "train_292k_y.npy").astype(np.float32)
    if row_off > 0:
        X_tr = np.ascontiguousarray(X_tr[row_off:])
        y_tr = np.ascontiguousarray(y_tr[row_off:])
        m_tr = np.ascontiguousarray(m_tr[-a.max_feeds :])

    y_v = np.load(NN / "val/target.npy").astype(np.float32)
    _, _, late_v = val_splits()
    # Reference MT8 train-only average for diversity check
    mt8_names = [
        "MT1_full_luo_s951", "MT2_poplight_s952", "MT3_full_luo_pseudo_g2_s953", "MT4_full_luo_knots_g2_s954",
        "MT5_full_g16_knots_g2_s955", "MT6_poplight_g2_s956", "MT7_full_luo_d256_3L_g2_s957", "MT8_poplight_pseudo_g2_s958",
    ]
    mt8_v = fc(sum(fc(np.load(f"/data/avito_v045/{k}/val_scores.npy").astype(np.float64), m_v) for k in mt8_names) / 8.0, m_v)
    cat_idx = 169  # category_id in X170

    # 1. LightGBM rank_xendcg (direct listwise NDCG on 292k full slates!)
    if "lgb_xendcg" in want and not (a.out / "test_S5_LGB_XENDCG.npy").exists():
        t1 = time.time()
        print("\n=== [1] Training S5_LGB_XENDCG (rank_xendcg, 1500 trees, leaves=127) ===", flush=True)
        dtr = lgb.Dataset(X_tr, label=y_tr, group=m_tr, categorical_feature=[cat_idx], free_raw_data=False)
        dva = lgb.Dataset(X_v, label=y_v, group=m_v, categorical_feature=[cat_idx], reference=dtr, free_raw_data=False)
        params = dict(
            objective="rank_xendcg", metric="ndcg", ndcg_eval_at=[10],
            learning_rate=0.05, num_leaves=127, min_data_in_leaf=300,
            feature_fraction=0.55, bagging_fraction=0.80, bagging_freq=1,
            lambda_l2=15.0, max_bin=255, num_threads=a.threads,
            force_col_wise=True, verbose=-1, seed=20261,
        )
        mod = lgb.train(params, dtr, num_boost_round=1500, valid_sets=[dva], callbacks=[lgb.log_evaluation(250)])
        vp = mod.predict(X_v, num_threads=a.threads).astype(np.float32)
        tp = mod.predict(X_t, num_threads=a.threads).astype(np.float32)
        np.save(a.out / "val_S5_LGB_XENDCG.npy", vp)
        np.save(a.out / "test_S5_LGB_XENDCG.npy", tp)
        mod.save_model(str(a.out / "S5_LGB_XENDCG.txt"))
        eval_single("S5_LGB_XENDCG", vp, tp, y_v, m_v, m_t, late_v, mt8_v)
        print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)
        del dtr, dva, mod
        malloc_trim()

    # 2. LightGBM SoftCE (listwise soft_target cross-entropy -> smooth calibrated log-odds!)
    if "lgb_softce" in want and not (a.out / "test_S5_LGB_SoftCE.npy").exists():
        t1 = time.time()
        print("\n=== [2] Training S5_LGB_SoftCE (cross_entropy soft_target, 1600 trees, leaves=191) ===", flush=True)
        y_soft = soft_target(y_tr.astype(np.int8), m_tr)
        dtr = lgb.Dataset(X_tr, label=y_soft, categorical_feature=[cat_idx], free_raw_data=False)
        params = dict(
            objective="cross_entropy", learning_rate=0.04, num_leaves=191,
            min_data_in_leaf=400, feature_fraction=0.55, bagging_fraction=0.80, bagging_freq=1,
            lambda_l2=25.0, max_bin=255, num_threads=a.threads,
            force_col_wise=True, verbose=-1, seed=20262,
        )
        mod = lgb.train(params, dtr, num_boost_round=1600, callbacks=[lgb.log_evaluation(400)])
        vp = mod.predict(X_v, raw_score=True, num_threads=a.threads).astype(np.float32)
        tp = mod.predict(X_t, raw_score=True, num_threads=a.threads).astype(np.float32)
        np.save(a.out / "val_S5_LGB_SoftCE.npy", vp)
        np.save(a.out / "test_S5_LGB_SoftCE.npy", tp)
        mod.save_model(str(a.out / "S5_LGB_SoftCE.txt"))
        eval_single("S5_LGB_SoftCE", vp, tp, y_v, m_v, m_t, late_v, mt8_v)
        print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)
        del dtr, mod, y_soft
        malloc_trim()

    # 3. LightGBM LambdaRank (top-20 truncation -> sharp top-1/top-3 NDCG!)
    if "lgb_lambda" in want and not (a.out / "test_S5_LGB_Lambda.npy").exists():
        t1 = time.time()
        print("\n=== [3] Training S5_LGB_Lambda (lambdarank trunc=20, 1400 trees, leaves=127) ===", flush=True)
        dtr = lgb.Dataset(X_tr, label=y_tr, group=m_tr, categorical_feature=[cat_idx], free_raw_data=False)
        dva = lgb.Dataset(X_v, label=y_v, group=m_v, categorical_feature=[cat_idx], reference=dtr, free_raw_data=False)
        params = dict(
            objective="lambdarank", metric="ndcg", ndcg_eval_at=[5, 10], lambdarank_truncation_level=20,
            learning_rate=0.045, num_leaves=127, min_data_in_leaf=300,
            feature_fraction=0.55, bagging_fraction=0.80, bagging_freq=1,
            lambda_l2=20.0, max_bin=255, num_threads=a.threads,
            force_col_wise=True, verbose=-1, seed=20263,
        )
        mod = lgb.train(params, dtr, num_boost_round=1400, valid_sets=[dva], callbacks=[lgb.log_evaluation(250)])
        vp = mod.predict(X_v, num_threads=a.threads).astype(np.float32)
        tp = mod.predict(X_t, num_threads=a.threads).astype(np.float32)
        np.save(a.out / "val_S5_LGB_Lambda.npy", vp)
        np.save(a.out / "test_S5_LGB_Lambda.npy", tp)
        mod.save_model(str(a.out / "S5_LGB_Lambda.txt"))
        eval_single("S5_LGB_Lambda", vp, tp, y_v, m_v, m_t, late_v, mt8_v)
        print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)
        del dtr, dva, mod
        malloc_trim()

    # 4. XGBoost Hist Depth-7 BCE (depth-wise split geometry!)
    if "xgb_bce" in want and not (a.out / "test_S5_XGB_d7.npy").exists():
        t1 = time.time()
        print("\n=== [4] Training S5_XGB_d7 (hist binary:logistic depth=7, 1300 trees) ===", flush=True)
        dtr = xgb.QuantileDMatrix(X_tr, label=y_tr, max_bin=256)
        dva = xgb.DMatrix(X_v)
        dte = xgb.DMatrix(X_t)
        params = dict(
            objective="binary:logistic", tree_method="hist", device="cpu", nthread=a.threads,
            max_depth=7, learning_rate=0.045, min_child_weight=80.0,
            subsample=0.80, colsample_bytree=0.55, reg_lambda=25.0, reg_alpha=2.0,
            seed=20264,
        )
        bst = xgb.train(params, dtr, num_boost_round=1300)
        vp = bst.predict(dva, output_margin=True).astype(np.float32)
        tp = bst.predict(dte, output_margin=True).astype(np.float32)
        np.save(a.out / "val_S5_XGB_d7.npy", vp)
        np.save(a.out / "test_S5_XGB_d7.npy", tp)
        bst.save_model(str(a.out / "S5_XGB_d7.ubj"))
        eval_single("S5_XGB_d7", vp, tp, y_v, m_v, m_t, late_v, mt8_v)
        print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)
        del dtr, dva, dte, bst
        malloc_trim()

    # 5. CatBoost QuerySoftMax Oblivious Trees (FAST CPU depth=6, rsm=0.35, 160k recent feeds!)
    if "cb_qsm" in want and not (a.out / "test_S5_CB_QSM_d6.npy").exists():
        t1 = time.time()
        n_cb_f = min(len(m_tr), 160_000)
        cb_off = int(m_tr[: len(m_tr) - n_cb_f].sum())
        m_cb = m_tr[-n_cb_f:]
        print(f"\n=== [5] Training S5_CB_QSM_d6 (QuerySoftMax depth=6, 850 trees, {n_cb_f:,} recent feeds) ===", flush=True)
        gid_tr = np.repeat(np.arange(len(m_cb), dtype=np.int32), m_cb)
        gid_v = np.repeat(np.arange(len(m_v), dtype=np.int32), m_v)
        gid_t = np.repeat(np.arange(len(m_t), dtype=np.int32), m_t)
        ptr = Pool(data=X_tr[cb_off:], label=y_tr[cb_off:], group_id=gid_tr)
        pva = Pool(data=X_v, label=y_v, group_id=gid_v)
        cb = CatBoostRanker(
            loss_function="QuerySoftMax", depth=6, iterations=850, learning_rate=0.075,
            l2_leaf_reg=18.0, rsm=0.35, border_count=64,
            thread_count=a.threads, random_seed=20265, verbose=200,
        )
        cb.fit(ptr, eval_set=pva, use_best_model=False)
        vp = cb.predict(pva).astype(np.float32)
        tp = cb.predict(Pool(data=X_t, group_id=gid_t)).astype(np.float32)
        np.save(a.out / "val_S5_CB_QSM_d6.npy", vp)
        np.save(a.out / "test_S5_CB_QSM_d6.npy", tp)
        cb.save_model(str(a.out / "S5_CB_QSM_d6.cbm"))
        eval_single("S5_CB_QSM_d6", vp, tp, y_v, m_v, m_t, late_v, mt8_v)
        print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)
        del ptr, pva, cb
        malloc_trim()

    # 6. XGBoost Hist Depth-7 SoftCE (Bayes-optimal expected-NDCG y/IDCG(K) soft target!)
    if "xgb_softce" in want and not (a.out / "test_S5_XGB_SoftCE.npy").exists():
        t1 = time.time()
        print("\n=== [6] Training S5_XGB_SoftCE (hist reg:logistic soft_target depth=7, 1300 trees) ===", flush=True)
        y_soft = soft_target(y_tr.astype(np.int8), m_tr).astype(np.float32)
        dtr = xgb.QuantileDMatrix(X_tr, label=y_soft, max_bin=256)
        dva = xgb.DMatrix(X_v)
        dte = xgb.DMatrix(X_t)
        params = dict(
            objective="reg:logistic", tree_method="hist", device="cpu", nthread=a.threads,
            max_depth=7, learning_rate=0.045, min_child_weight=80.0,
            subsample=0.80, colsample_bytree=0.55, reg_lambda=25.0, reg_alpha=2.0,
            seed=20266,
        )
        bst = xgb.train(params, dtr, num_boost_round=1300)
        vp = bst.predict(dva, output_margin=True).astype(np.float32)
        tp = bst.predict(dte, output_margin=True).astype(np.float32)
        np.save(a.out / "val_S5_XGB_SoftCE.npy", vp)
        np.save(a.out / "test_S5_XGB_SoftCE.npy", tp)
        bst.save_model(str(a.out / "S5_XGB_SoftCE.ubj"))
        eval_single("S5_XGB_SoftCE", vp, tp, y_v, m_v, m_t, late_v, mt8_v)
        print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)
        del dtr, dva, dte, bst, y_soft
        malloc_trim()

    # 7. XGBoost Hist Lossguide max_leaves=95 SoftCE (leaf-wise XGBoost geometry on y/IDCG(K)!)
    if "xgb_lg95" in want and not (a.out / "test_S5_XGB_lg95.npy").exists():
        t1 = time.time()
        print("\n=== [7] Training S5_XGB_lg95 (hist lossguide leaves=95 soft_target, 1200 trees) ===", flush=True)
        y_soft = soft_target(y_tr.astype(np.int8), m_tr).astype(np.float32)
        dtr = xgb.QuantileDMatrix(X_tr, label=y_soft, max_bin=256)
        dva = xgb.DMatrix(X_v)
        dte = xgb.DMatrix(X_t)
        params = dict(
            objective="reg:logistic", tree_method="hist", device="cpu", nthread=a.threads,
            grow_policy="lossguide", max_leaves=95, max_depth=14, learning_rate=0.045, min_child_weight=100.0,
            subsample=0.80, colsample_bytree=0.50, reg_lambda=30.0, reg_alpha=2.0,
            seed=20267,
        )
        bst = xgb.train(params, dtr, num_boost_round=1200)
        vp = bst.predict(dva, output_margin=True).astype(np.float32)
        tp = bst.predict(dte, output_margin=True).astype(np.float32)
        np.save(a.out / "val_S5_XGB_lg95.npy", vp)
        np.save(a.out / "test_S5_XGB_lg95.npy", tp)
        bst.save_model(str(a.out / "S5_XGB_lg95.ubj"))
        eval_single("S5_XGB_lg95", vp, tp, y_v, m_v, m_t, late_v, mt8_v)
        print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)
        del dtr, dva, dte, bst, y_soft
        malloc_trim()

    # 8. LightGBM Binary BCE (leaves=143, 1300 trees — pure binary log-odds leaf-wise tree!)
    if "lgb_bce" in want and not (a.out / "test_S5_LGB_BCE.npy").exists():
        t1 = time.time()
        print("\n=== [8] Training S5_LGB_BCE (binary, 1300 trees, leaves=143) ===", flush=True)
        dtr = lgb.Dataset(X_tr, label=y_tr, categorical_feature=[cat_idx], free_raw_data=False)
        dva = lgb.Dataset(X_v, label=y_v, categorical_feature=[cat_idx], reference=dtr, free_raw_data=False)
        params = dict(
            objective="binary", metric="binary_logloss", learning_rate=0.045, num_leaves=143,
            min_data_in_leaf=450, feature_fraction=0.50, bagging_fraction=0.80, bagging_freq=1,
            lambda_l2=30.0, max_bin=255, num_threads=a.threads, force_col_wise=True, verbose=-1, seed=20268,
        )
        mod = lgb.train(params, dtr, num_boost_round=1300, valid_sets=[dva], callbacks=[lgb.log_evaluation(300)])
        vp = mod.predict(X_v, raw_score=True, num_threads=a.threads).astype(np.float32)
        tp = mod.predict(X_t, raw_score=True, num_threads=a.threads).astype(np.float32)
        np.save(a.out / "val_S5_LGB_BCE.npy", vp)
        np.save(a.out / "test_S5_LGB_BCE.npy", tp)
        mod.save_model(str(a.out / "S5_LGB_BCE.txt"))
        eval_single("S5_LGB_BCE", vp, tp, y_v, m_v, m_t, late_v, mt8_v)
        print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)
        del dtr, dva, mod
        malloc_trim()

    print(f"\nALL STANDALONE S5 GBDTS COMPLETE in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
