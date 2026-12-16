"""GPU-Accelerated Standalone 250k-Randomized-Feed Multi-Paradigm Tree Suite (ZERO L1..L6 leakage, ZERO production bias!):
Uses our 170 drift-free C++ slate features PLUS our 16 Strictly Causal Global Signals (186 features total!)
to train 3 genuinely distinct tree ranking paradigms on 250,000 randomized train feeds (ts >= STAT_CUTOFFS[0], ~24M rows):
  1. XGBoost GPU (`hist`, `rank:ndcg`, max_depth=8, colsample=0.6) -> direct listwise NDCG on GPU!
  2. CatBoost GPU (`QuerySoftMax`, depth=7, native category_id) -> oblivious trees on GPU!
  3. LightGBM (`cross_entropy` Soft-NDCG `y/IDCG(K)`, leaves=127, native category_id)!
Also works cleanly on local CPU/GPU or on RunPod GPU pod!
"""

import argparse
import ctypes
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostRanker, Pool

from avito.metrics import ndcg_by_group
from avito.seqrank import STAT_CUTOFFS
from avito.valstack import soft_target
from tools.make_sub3 import zscore
from tools.train_533k_standalone import FEAT_NAMES, NF, _get_lib

NN = Path("artifacts/nn")
DATA = Path("data/competition")


def extract_186(split, feeds, f32_dir, g16_dir, phi_knots, threads=12):
    """Extract 170 C++ slate features (using exact float32 f1..f5!) + 16 causal global signals = 186 cols!"""
    t0 = time.time()
    d = NN / split
    fd = Path(f32_dir)
    gd = Path(g16_dir)
    m = np.ascontiguousarray(np.load(d / "m.npy"), dtype=np.int32)
    h = np.ascontiguousarray(np.load(d / "h.npy"), dtype=np.int32)
    co = np.ascontiguousarray(np.r_[0, np.cumsum(m, dtype=np.int64)], dtype=np.int64)
    ho = np.ascontiguousarray(np.r_[0, np.cumsum(h, dtype=np.int64)], dtype=np.int64)
    ts = np.asarray(np.load(d / "timestamp.npy"))
    stage = np.searchsorted(STAT_CUTOFFS, ts, side="right")
    sdays = np.ascontiguousarray(np.array([0.0, 5.0, 10.0, 14.0], np.float32)[stage], dtype=np.float32)
    pq_win = np.ascontiguousarray(np.load(d / "pq_win.npy"), dtype=np.float32)

    if feeds is None:
        feeds = np.arange(len(m), dtype=np.int64)
    else:
        feeds = np.ascontiguousarray(feeds, dtype=np.int64)

    out_m = m[feeds]
    out_co = np.ascontiguousarray(np.r_[0, np.cumsum(out_m, dtype=np.int64)], dtype=np.int64)
    n_out = int(out_co[-1])
    out_hvecs = np.empty((len(feeds), 3, 128), dtype=np.int8)

    if split in ("val", "test"):
        f_cols = [np.ascontiguousarray(np.load(fd / f"{split}_{c}.npy"), dtype=np.float32) for c in ("f1", "f2", "f3", "f4", "f5")]
        g16 = np.nan_to_num(np.load(gd / f"{split}_g16.npy").astype(np.float32), nan=0.0)
        user_emb = np.ascontiguousarray(np.load(d / "user_embedding.npy"), dtype=np.int8)
        cat = np.ascontiguousarray(np.load(d / "category_id.npy"), dtype=np.int8)
        eidx = np.ascontiguousarray(np.load(d / "item_id__embedding_idx.npy"), dtype=np.int32)
        st = [np.ascontiguousarray(np.load(d / f"{k}.npy"), dtype=np.float32) for k in ("st_ic", "st_ip", "st_ucc", "st_ucp")]
        pq = [np.ascontiguousarray(np.load(d / f"{k}.npy"), dtype=np.float32) for k in ("pq_u", "pq_t1", "pq_tx")]
        heidx = np.ascontiguousarray(np.load(d / "history__item_id__embedding_idx.npy"), dtype=np.int32)
        hcat = np.ascontiguousarray(np.load(d / "history__category_id.npy"), dtype=np.int8)
        htype = np.ascontiguousarray(np.load(d / "history__event_type.npy"), dtype=np.int8)
        hsrc = np.ascontiguousarray(np.load(d / "history__event_source.npy"), dtype=np.int8)
        meta = json.loads((DATA / split / "item_embeddings/data.meta").read_text())
        emb = np.memmap(DATA / split / "item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))
        out170 = np.empty((n_out, NF), dtype=np.float32)
        _get_lib().extract_slate_features(
            len(feeds), feeds.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            m.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), h.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            co.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), ho.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_co.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            user_emb.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            sdays.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pq_win.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            *(a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for a in f_cols),
            cat.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), eidx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            *(a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for a in st),
            *(a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for a in pq),
            heidx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), hcat.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            htype.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), hsrc.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            emb.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), phi_knots.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out170.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), out_hvecs.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), int(threads),
        )
        # Put category_id LAST (col 185) so cat_idx = 185 cleanly!
        X = np.hstack([out170[:, :-1], g16, out170[:, -1:]]).astype(np.float32)
        print(f"Extracted {split} 186-feat: {X.shape} in {time.time()-t0:.1f}s", flush=True)
        return X, out_m, out_hvecs

    rows_c = np.concatenate([np.arange(co[f], co[f + 1], dtype=np.int64) for f in feeds])
    out_h = h[feeds]
    out_ho = np.ascontiguousarray(np.r_[0, np.cumsum(out_h, dtype=np.int64)], dtype=np.int64)
    rows_h = np.concatenate([np.arange(ho[f], ho[f + 1], dtype=np.int64) for f in feeds])
    f_cols = [np.ascontiguousarray(np.load(fd / f"train_{c}.npy", mmap_mode="r")[rows_c], dtype=np.float32) for c in ("f1", "f2", "f3", "f4", "f5")]
    g16 = np.nan_to_num(np.asarray(np.load(gd / "train_g16.npy", mmap_mode="r")[rows_c], dtype=np.float32), nan=0.0)
    user_emb = np.ascontiguousarray(np.load(d / "user_embedding.npy", mmap_mode="r")[feeds], dtype=np.int8)
    sdays_s = np.ascontiguousarray(sdays[feeds], dtype=np.float32)
    pq_win_s = np.ascontiguousarray(pq_win[feeds], dtype=np.float32)
    cat = np.ascontiguousarray(np.load(d / "category_id.npy", mmap_mode="r")[rows_c], dtype=np.int8)
    eidx = np.ascontiguousarray(np.load(d / "item_id__embedding_idx.npy", mmap_mode="r")[rows_c], dtype=np.int32)
    st = [np.ascontiguousarray(np.load(d / f"{k}.npy", mmap_mode="r")[rows_c], dtype=np.float32) for k in ("st_ic", "st_ip", "st_ucc", "st_ucp")]
    pq = [np.ascontiguousarray(np.load(d / f"{k}.npy", mmap_mode="r")[rows_c], dtype=np.float32) for k in ("pq_u", "pq_t1", "pq_tx")]
    heidx = np.ascontiguousarray(np.load(d / "history__item_id__embedding_idx.npy", mmap_mode="r")[rows_h], dtype=np.int32)
    hcat = np.ascontiguousarray(np.load(d / "history__category_id.npy", mmap_mode="r")[rows_h], dtype=np.int8)
    htype = np.ascontiguousarray(np.load(d / "history__event_type.npy", mmap_mode="r")[rows_h], dtype=np.int8)
    hsrc = np.ascontiguousarray(np.load(d / "history__event_source.npy", mmap_mode="r")[rows_h], dtype=np.int8)
    y_sub = np.ascontiguousarray(np.load(d / "target.npy", mmap_mode="r")[rows_c], dtype=np.int8)
    meta = json.loads((DATA / "train/item_embeddings/data.meta").read_text())
    emb = np.memmap(DATA / "train/item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))

    local_feeds = np.arange(len(feeds), dtype=np.int64)
    out170 = np.empty((n_out, NF), dtype=np.float32)
    _get_lib().extract_slate_features(
        len(feeds), local_feeds.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        out_m.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), out_h.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_co.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), out_ho.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        out_co.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        user_emb.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        sdays_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        pq_win_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        *(a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for a in f_cols),
        cat.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), eidx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        *(a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for a in st),
        *(a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for a in pq),
        heidx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), hcat.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        htype.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), hsrc.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        emb.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), phi_knots.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out170.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), out_hvecs.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), int(threads),
    )
    X = np.hstack([out170[:, :-1], g16, out170[:, -1:]]).astype(np.float32)
    del out170
    print(f"Extracted train 186-feat: {X.shape} in {time.time()-t0:.1f}s", flush=True)
    return X, out_m, y_sub, out_hvecs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--f32-dir", default="/data/avito_v042/f32")
    ap.add_argument("--g16-dir", default="/data/avito_v042/global16")
    ap.add_argument("--out", type=Path, default=Path("runs/v042/gpu_trees_186"))
    ap.add_argument("--n-feeds", type=int, default=250000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    phi_knots = np.load("runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)
    X_v, m_v, _ = extract_186("val", None, a.f32_dir, a.g16_dir, phi_knots, a.threads)
    X_t, m_t, _ = extract_186("test", None, a.f32_dir, a.g16_dir, phi_knots, a.threads)
    y_v = np.load(NN / "val/target.npy")

    adv = np.load("artifacts/random_feeds/train_adv.npy")
    ts_tr = np.load(NN / "train/timestamp.npy")
    cand_feeds = np.flatnonzero((adv > 0.50) & (ts_tr >= STAT_CUTOFFS[0]))
    if len(cand_feeds) > a.n_feeds:
        sel_feeds = np.sort(cand_feeds[np.argsort(-adv[cand_feeds])[: a.n_feeds]])
    else:
        sel_feeds = cand_feeds
    print(f"Selected {len(sel_feeds):,} randomized feeds (sdays>=5, min_adv={adv[sel_feeds].min():.3f})", flush=True)
    X_tr, m_tr, y_tr, _ = extract_186("train", sel_feeds, a.f32_dir, a.g16_dir, phi_knots, a.threads)
    cat_idx = X_tr.shape[1] - 1

    def eval_save(tag, vp, tp):
        nd = ndcg_by_group(y_v, vp, m_v, (None,))["ndcg"].mean()
        print(f"  [{tag:18s}] STANDALONE VAL NDCG = {nd:.6f}", flush=True)
        np.save(a.out / f"val_{tag}.npy", vp.astype(np.float32))
        np.save(a.out / f"test_{tag}.npy", tp.astype(np.float32))

    # 1. XGBoost GPU rank:ndcg (direct listwise NDCG optimization on GPU!)
    t1 = time.time()
    dtr_x = xgb.QuantileDMatrix(X_tr, label=y_tr.astype(np.float32), qid=np.repeat(np.arange(len(m_tr), dtype=np.int32), m_tr))
    dva_x = xgb.DMatrix(X_v, label=y_v.astype(np.float32))
    dva_x.set_group(m_v)
    dte_x = xgb.DMatrix(X_t)
    params_xgb = dict(
        objective="rank:ndcg", eval_metric="ndcg", tree_method="hist",
        device="cuda" if a.device == "cuda" else "cpu",
        learning_rate=0.04, max_depth=8, min_child_weight=50.0,
        subsample=0.80, colsample_bytree=0.55, reg_lambda=40.0, reg_alpha=5.0,
        max_bin=256, seed=101,
    )
    bst = xgb.train(params_xgb, dtr_x, num_boost_round=1800, evals=[(dva_x, "val")], verbose_eval=300)
    vp_x = bst.predict(dva_x)
    tp_x = bst.predict(dte_x)
    print(f"XGB_NDCG8 finished in {time.time()-t1:.0f}s", flush=True)
    eval_save("G1_xgb_ndcg8", vp_x, tp_x)
    del dtr_x, dva_x, dte_x

    # 2. CatBoost GPU QuerySoftMax (depth=7 oblivious trees!)
    t1 = time.time()
    gid_tr = np.repeat(np.arange(len(m_tr), dtype=np.int32), m_tr)
    gid_v = np.repeat(np.arange(len(m_v), dtype=np.int32), m_v)
    gid_t = np.repeat(np.arange(len(m_t), dtype=np.int32), m_t)
    cb = CatBoostRanker(
        iterations=2500, learning_rate=0.05, depth=7, l2_leaf_reg=30.0,
        task_type="GPU" if a.device == "cuda" else "CPU",
        border_count=128, random_seed=202, verbose=500, loss_function="QuerySoftMax",
    )
    cb.fit(Pool(X_tr, label=y_tr.astype(np.float32), group_id=gid_tr), eval_set=Pool(X_v, label=y_v.astype(np.float32), group_id=gid_v))
    vp_cb = cb.predict(Pool(X_v, group_id=gid_v))
    tp_cb = cb.predict(Pool(X_t, group_id=gid_t))
    print(f"CB_QSM7 finished in {time.time()-t1:.0f}s", flush=True)
    eval_save("G2_cb_qsm7", vp_cb, tp_cb)

    # 3. LightGBM Soft-NDCG CrossEntropy (leaves=127, native category_id!)
    t1 = time.time()
    y_soft = soft_target(y_tr, m_tr)
    dtr_l = lgb.Dataset(X_tr, label=y_soft, categorical_feature=[cat_idx], free_raw_data=True)
    p_l = dict(
        objective="cross_entropy", learning_rate=0.04, num_leaves=127, min_data_in_leaf=500,
        feature_fraction=0.55, bagging_fraction=0.80, bagging_freq=1, lambda_l2=40.0,
        max_bin=255, verbose=-1, num_threads=a.threads, force_col_wise=True, seed=303,
    )
    m_l = lgb.train(p_l, dtr_l, 1600)
    vp_l = m_l.predict(X_v, raw_score=True, num_threads=a.threads)
    tp_l = m_l.predict(X_t, raw_score=True, num_threads=a.threads)
    print(f"LGB_SOFT127 finished in {time.time()-t1:.0f}s", flush=True)
    eval_save("G3_lgb_soft127", vp_l, tp_l)

    ve = 0.40 * zscore(vp_x, m_v) + 0.35 * zscore(vp_cb, m_v) + 0.25 * zscore(vp_l, m_v)
    te = 0.40 * zscore(tp_x, m_t) + 0.35 * zscore(tp_cb, m_t) + 0.25 * zscore(tp_l, m_t)
    eval_save("G_TREE_ENS3", ve, te)
    print(f"ALL 3 STANDALONE 250k 186-FEAT TREES COMPLETE in {time.time()-t0:.0f}s!", flush=True)


if __name__ == "__main__":
    main()
