#!/usr/bin/env python3
"""100% Non-Neural Stage-1 GBDT Family Trained Directly on 160,000+ Zero-Position-Bias Random Train Feeds (~22M Rows)!

Why this is a genuinely orthogonal Stage-1 breakthrough:
  - ALL 19 existing Stage-1 models in v053d (MT2..22, NI1..5, DCN1) are PyTorch neural networks.
  - `artifacts/random_feeds/train_adv.npy` gives 315,316 pure random feeds (44.8M rows, ZERO position bias!).
  - Training deep LightGBM + XGBoost Exact-QuerySoftMax rankers directly on 160,000 random feeds (~22.7M rows)
    using 78-85 zero-leak features (f1..f5 raw/z/rank/gap + g16 + 14 causal nn stats + 42 OpenMP C++
    embedding/history/duplicate/category features) produces TRUE NON-NEURAL Stage-1 predictions (`tr_v / tr_t`)
    with ZERO val labels touched (early-stopping on 15,000 held-out random train feeds)!
  - Trains BOTH:
      1. `full_g16` view (`GBDT_LGB_full_22M` + `GBDT_XGB_full_22M`)
      2. `poplight` lag-proof Private view (`GBDT_LGB_pop_22M` — ZERO g16, ZERO st_ic/st_ip!)
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import lightgbm as lgb
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.metrics import ndcg_by_group
from avito.megaranker_v2 import qsm_loss_np, val_splits

SCRATCH = ROOT / "scratch/gpu_v060"
ROOT = Path(__file__).resolve().parents[2]


def load_cpp_lib() -> C.CDLL:
    src = SCRATCH / "rand_gbdt_s1_feats.cpp"
    so = SCRATCH / "lib_rand_gbdt_s1_feats.so"
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        cmd = ["g++", "-O3", "-fopenmp", "-march=native", "-shared", "-fPIC", str(src), "-o", str(so)]
        print("[compile]", " ".join(cmd), flush=True)
        subprocess.check_call(cmd)
    lib = C.CDLL(str(so))
    I64P = C.POINTER(C.c_int64)
    I32P = C.POINTER(C.c_int32)
    I8P = C.POINTER(C.c_int8)
    F32P = C.POINTER(C.c_float)
    lib.extract_s1_gbdt_block.argtypes = [
        C.c_int64, I64P, I64P, I64P, I64P,
        I8P, I32P, I8P, I32P, I8P, I8P,
        I8P, I8P, F32P, F32P, F32P, F32P, F32P,
        F32P, C.c_int,
    ]
    return lib


def open_emb(split: str) -> np.ndarray:
    d = ROOT / "data/competition" / split / "item_embeddings"
    meta = json.loads((d / "data.meta").read_text())
    return np.memmap(d / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))


def extract_split_matrix(lib: C.CDLL, split: str, sel_fids: np.ndarray | None, n_threads: int = 28):
    """Extract 78-col full feature matrix (42 C++ + 16 g16 + 18 causal nn stats + 2 cat/cl)."""
    t0 = time.time()
    sd = ROOT / "artifacts/nn" / split
    m = np.load(sd / "m.npy").astype(np.int64)
    h = np.load(sd / "h.npy").astype(np.int64)
    cand_off = np.ascontiguousarray(np.r_[0, np.cumsum(m)], dtype=np.int64)
    hist_off = np.ascontiguousarray(np.r_[0, np.cumsum(h)], dtype=np.int64)

    if sel_fids is None:
        sel_fids = np.arange(len(m), dtype=np.int64)
    else:
        sel_fids = np.ascontiguousarray(sel_fids, dtype=np.int64)

    groups = m[sel_fids].astype(np.int32)
    out_off = np.ascontiguousarray(np.r_[0, np.cumsum(groups, dtype=np.int64)], dtype=np.int64)
    tot_rows = int(out_off[-1])

    # Load mmap arrays (zero-copy!)
    cand_cat = np.load(sd / "category_id.npy", mmap_mode="r")
    cand_eidx = np.load(sd / "item_id__embedding_idx.npy", mmap_mode="r")
    hist_cat = np.load(sd / "history__category_id.npy", mmap_mode="r")
    hist_eidx = np.load(sd / "history__item_id__embedding_idx.npy", mmap_mode="r")
    hist_et = np.load(sd / "history__event_type.npy", mmap_mode="r")
    hist_es = np.load(sd / "history__event_source.npy", mmap_mode="r")
    user_emb = np.load(sd / "user_embedding.npy", mmap_mode="r")
    item_emb = open_emb(split)
    f_arrs = [np.load(f"/data/avito_v042/f32/{split}_f{k}.npy", mmap_mode="r") for k in (1, 2, 3, 4, 5)]

    # 1. C++ 42-col block!
    X_cpp = np.empty((tot_rows, 42), dtype=np.float32)
    lib.extract_s1_gbdt_block(
        len(sel_fids),
        sel_fids.ctypes.data_as(C.POINTER(C.c_int64)),
        cand_off.ctypes.data_as(C.POINTER(C.c_int64)),
        hist_off.ctypes.data_as(C.POINTER(C.c_int64)),
        out_off.ctypes.data_as(C.POINTER(C.c_int64)),
        cand_cat.ctypes.data_as(C.POINTER(C.c_int8)),
        cand_eidx.ctypes.data_as(C.POINTER(C.c_int32)),
        hist_cat.ctypes.data_as(C.POINTER(C.c_int8)),
        hist_eidx.ctypes.data_as(C.POINTER(C.c_int32)),
        hist_et.ctypes.data_as(C.POINTER(C.c_int8)),
        hist_es.ctypes.data_as(C.POINTER(C.c_int8)),
        user_emb.ctypes.data_as(C.POINTER(C.c_int8)),
        item_emb.ctypes.data_as(C.POINTER(C.c_int8)),
        f_arrs[0].ctypes.data_as(C.POINTER(C.c_float)),
        f_arrs[1].ctypes.data_as(C.POINTER(C.c_float)),
        f_arrs[2].ctypes.data_as(C.POINTER(C.c_float)),
        f_arrs[3].ctypes.data_as(C.POINTER(C.c_float)),
        f_arrs[4].ctypes.data_as(C.POINTER(C.c_float)),
        X_cpp.ctypes.data_as(C.POINTER(C.c_float)),
        n_threads,
    )
    print(f"  [cpp:{split}] {tot_rows:,} rows x 42 in {time.time()-t0:.1f}s", flush=True)

    # 2. Gather row indices for sel_fids to pull g16 + 14 nn causal stats + target cleanly!
    t1 = time.time()
    if len(sel_fids) == len(m) and np.array_equal(sel_fids, np.arange(len(m))):
        row_idx = None
    else:
        row_idx = np.empty(tot_rows, dtype=np.int64)
        for fi, f in enumerate(sel_fids):
            cs, ce = int(cand_off[f]), int(cand_off[f + 1])
            os = int(out_off[fi])
            row_idx[os:os + (ce - cs)] = np.arange(cs, ce, dtype=np.int64)

    def pull(arr):
        a = arr if row_idx is None else arr[row_idx]
        return np.nan_to_num(np.asarray(a, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    g16_mm = np.load(f"/data/avito_v042/global16/{split}_g16.npy", mmap_mode="r")
    g16 = pull(g16_mm)  # [tot_rows, 16]

    nn_stat_names = [
        "st_ic", "st_ip", "st_ucc", "st_ucp",
        "sc_cc", "sc_cp", "sc_ucc", "sc_ucp",
        "pp_t1", "pp_tx", "pp_u",
        "pq_t1", "pq_tx", "pq_u",
    ]
    nn_cols = [pull(np.load(sd / f"{nm}.npy", mmap_mode="r")) for nm in nn_stat_names]
    st_ic, st_ip, st_ucc, st_ucp, sc_cc, sc_cp, sc_ucc, sc_ucp = nn_cols[:8]
    # Smoothed Bayesian CTRs!
    ctr_i = (st_ip + 0.25) / (st_ic + 10.0)
    ctr_c = (sc_cp + 0.50) / (sc_cc + 20.0)
    ctr_ui = (st_ucp + 0.05) / (st_ucc + 2.0)
    ctr_uc = (sc_ucp + 0.05) / (sc_ucc + 2.0)
    cat_f = pull(cand_cat)

    # Assemble full matrix [tot_rows, 42 + 16 + 14 + 4 + 1 = 77 cols!]
    # Columns 0..41: C++ (pure inductive!)
    # Columns 42..57: g16 (ONLY in full_g16!)
    # Columns 58..59: st_ic, st_ip (ONLY in full_g16!)
    # Columns 60..71: st_ucc, st_ucp, sc_*, pp_*, pq_* (safe in poplight!)
    # Column 72: ctr_i (ONLY in full_g16!)
    # Columns 73..76: ctr_c, ctr_ui, ctr_uc, cat_f (safe in poplight!)
    X = np.empty((tot_rows, 77), dtype=np.float32)
    X[:, 0:42] = X_cpp
    del X_cpp
    X[:, 42:58] = g16
    del g16
    for j, arr in enumerate(nn_cols):
        X[:, 58 + j] = arr
    X[:, 72] = ctr_i
    X[:, 73] = ctr_c
    X[:, 74] = ctr_ui
    X[:, 75] = ctr_uc
    X[:, 76] = cat_f

    y = None
    if (sd / "target.npy").exists():
        y = pull(np.load(sd / "target.npy", mmap_mode="r"))
    print(f"  [assemble:{split}] X={X.shape} ({X.nbytes/1e9:.2f} GB) in {time.time()-t1:.1f}s", flush=True)
    return X, y, groups, out_off


def prep_qsm_meta(y: np.ndarray, groups: np.ndarray, out_off: np.ndarray):
    n_f = len(groups)
    qid = np.repeat(np.arange(n_f, dtype=np.int32), groups)
    pos_sum = np.bincount(qid, weights=y.astype(np.float64), minlength=n_f)
    has_pos = pos_sum > 0.0
    yp = np.zeros(len(y), dtype=np.float32)
    hp_row = has_pos[qid]
    yp[hp_row] = (y[hp_row] / pos_sum[qid[hp_row]]).astype(np.float32)
    starts = out_off[:-1].astype(np.int64)
    n_pos_f = max(1, int(has_pos.sum()))
    return {"qid": qid, "starts": starts, "yp": yp, "hp_row": hp_row, "n_pos_f": n_pos_f}


def vec_qsm_obj(preds: np.ndarray, meta: dict):
    qid = meta["qid"]
    starts = meta["starts"]
    p64 = preds.astype(np.float64)
    gmax = np.maximum.reduceat(p64, starts)
    ex = np.exp(p64 - gmax[qid])
    gsum = np.add.reduceat(ex, starts)
    prob = ex / gsum[qid]
    hp = meta["hp_row"]
    grad = np.where(hp, prob - meta["yp"], 0.0)
    hess = np.where(hp, np.maximum(prob * (1.0 - prob), 1e-4), 1e-6)
    return grad, hess


def vec_qsm_eval(preds: np.ndarray, meta: dict) -> float:
    qid = meta["qid"]
    starts = meta["starts"]
    p64 = preds.astype(np.float64)
    gmax = np.maximum.reduceat(p64, starts)
    diff = p64 - gmax[qid]
    lse = np.log(np.add.reduceat(np.exp(diff), starts))
    logp = diff - lse[qid]
    hp = meta["hp_row"]
    return -float((meta["yp"][hp] * logp[hp]).sum()) / float(meta["n_pos_f"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train-feeds", type=int, default=140_000, help="Random train feeds (~20M rows)")
    ap.add_argument("--n-es-feeds", type=int, default=15_000, help="Held-out random train feeds for early stopping (ZERO val leak!)")
    ap.add_argument("--n-jobs", type=int, default=28)
    ap.add_argument("--models", nargs="+", default=["lgb_full", "lgb_poplight", "xgb_full"])
    a = ap.parse_args()

    t0 = time.time()
    out_dir = SCRATCH / "outputs/rand_gbdt_s1"
    out_dir.mkdir(parents=True, exist_ok=True)
    lib = load_cpp_lib()

    # Select pure zero-position-bias random feeds from train (p_rand > 0.5 & m >= 50)!
    p_rand = np.nan_to_num(np.load(ROOT / "artifacts/random_feeds/train_adv.npy"), nan=0.0)
    m_tr = np.load(ROOT / "artifacts/nn/train/m.npy")
    y_tr_all = np.load(ROOT / "artifacts/nn/train/target.npy", mmap_mode="r")
    cand_off_tr = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]
    rand_all = np.flatnonzero((p_rand > 0.5) & (m_tr >= 50))

    # Chronological split inside random train feeds: last n_es_feeds for early stopping, previous n_train_feeds for training!
    ts_tr = np.load(ROOT / "artifacts/nn/train/timestamp.npy")[rand_all]
    ord_t = np.argsort(ts_tr, kind="mergesort")
    rand_sorted = rand_all[ord_t]
    es_fids = np.sort(rand_sorted[-a.n_es_feeds:])
    pool_tr = rand_sorted[:-a.n_es_feeds]
    rng = np.random.default_rng(202609)
    tr_fids = np.sort(rng.choice(pool_tr, size=min(a.n_train_feeds, len(pool_tr)), replace=False))
    print(f"[rand_gbdt_s1] Selected tr_feeds={len(tr_fids):,} es_feeds={len(es_fids):,} (from {len(rand_all):,} pure random feeds)", flush=True)

    X_tr, y_tr, g_tr, off_tr = extract_split_matrix(lib, "train", tr_fids, n_threads=a.n_jobs)
    X_es, y_es, g_es, off_es = extract_split_matrix(lib, "train", es_fids, n_threads=a.n_jobs)
    X_va, y_va, g_va, off_va = extract_split_matrix(lib, "val", None, n_threads=a.n_jobs)
    X_te, _, g_te, off_te = extract_split_matrix(lib, "test", None, n_threads=a.n_jobs)

    meta_tr = prep_qsm_meta(y_tr, g_tr, off_tr)
    meta_es = prep_qsm_meta(y_es, g_es, off_es)
    _, _, late_v = val_splits("artifacts/nn")
    m_va = g_va.astype(np.int32)

    full_cols = list(range(77))
    # Poplight: EXCLUDE g16 (42..57), st_ic/st_ip (58..59), and ctr_i (72)!
    pop_cols = list(range(0, 42)) + list(range(60, 72)) + [73, 74, 75, 76]

    def eval_and_save(tag: str, pv: np.ndarray, pt: np.ndarray):
        nd = ndcg_by_group(y_va, pv, m_va, (None,))["ndcg"]
        q = float(qsm_loss_np(pv, y_va, m_va, m_va > 0))
        ql = float(qsm_loss_np(pv, y_va, m_va, late_v))
        print(f"  [RESULT {tag:18s}] VAL ALL={nd.mean():.5f} LATE={nd[late_v].mean():.5f} Q={q:.5f} Ql={ql:.5f} | std={pv.std():.4f}/{pt.std():.4f}", flush=True)
        np.save(out_dir / f"{tag}_val.npy", pv.astype(np.float32))
        np.save(out_dir / f"{tag}_test.npy", pt.astype(np.float32))

    if "lgb_full" in a.models:
        tm = time.time()
        print("\n[1/3] Training GBDT_LGB_full (77 cols, ~20M zero-pos-bias random rows, Exact QSM)...", flush=True)
        dtr = lgb.Dataset(X_tr, label=y_tr, free_raw_data=False)
        des = lgb.Dataset(X_es, label=y_es, reference=dtr, free_raw_data=False)
        params = {
            "boosting_type": "gbdt",
            "learning_rate": 0.05,
            "num_leaves": 95,
            "max_depth": 8,
            "min_child_samples": 400,
            "min_sum_hessian_in_leaf": 5.0,
            "reg_lambda": 20.0,
            "reg_alpha": 1.0,
            "colsample_bytree": 0.65,
            "subsample": 0.80,
            "subsample_freq": 1,
            "max_bin": 255,
            "n_jobs": a.n_jobs,
            "seed": 42,
            "verbose": -1,
            "objective": lambda preds, _d: vec_qsm_obj(preds, meta_tr),
        }
        bst = lgb.train(
            params, dtr, num_boost_round=900,
            valid_sets=[des],
            feval=lambda preds, _d: ("qsm", vec_qsm_eval(preds, meta_es), False),
            callbacks=[lgb.early_stopping(40, verbose=False), lgb.log_evaluation(100)],
        )
        bi = max(1, bst.best_iteration)
        pv = bst.predict(X_va, num_iteration=bi).astype(np.float32)
        pt = bst.predict(X_te, num_iteration=bi).astype(np.float32)
        print(f"  [lgb_full] best_iter={bi} elapsed={time.time()-tm:.1f}s", flush=True)
        eval_and_save("lgb_full_20M", pv, pt)
        del dtr, des, bst

    if "lgb_poplight" in a.models:
        tm = time.time()
        print("\n[2/3] Training GBDT_LGB_poplight (58 lag-proof cols, ZERO g16/st_ic/st_ip, Exact QSM)...", flush=True)
        dtr = lgb.Dataset(X_tr[:, pop_cols], label=y_tr, free_raw_data=False)
        des = lgb.Dataset(X_es[:, pop_cols], label=y_es, reference=dtr, free_raw_data=False)
        params = {
            "boosting_type": "gbdt",
            "learning_rate": 0.05,
            "num_leaves": 95,
            "max_depth": 8,
            "min_child_samples": 400,
            "min_sum_hessian_in_leaf": 5.0,
            "reg_lambda": 25.0,
            "reg_alpha": 1.0,
            "colsample_bytree": 0.65,
            "subsample": 0.80,
            "subsample_freq": 1,
            "max_bin": 255,
            "n_jobs": a.n_jobs,
            "seed": 142,
            "verbose": -1,
            "objective": lambda preds, _d: vec_qsm_obj(preds, meta_tr),
        }
        bst = lgb.train(
            params, dtr, num_boost_round=900,
            valid_sets=[des],
            feval=lambda preds, _d: ("qsm", vec_qsm_eval(preds, meta_es), False),
            callbacks=[lgb.early_stopping(40, verbose=False), lgb.log_evaluation(100)],
        )
        bi = max(1, bst.best_iteration)
        pv = bst.predict(X_va[:, pop_cols], num_iteration=bi).astype(np.float32)
        pt = bst.predict(X_te[:, pop_cols], num_iteration=bi).astype(np.float32)
        print(f"  [lgb_poplight] best_iter={bi} elapsed={time.time()-tm:.1f}s", flush=True)
        eval_and_save("lgb_poplight_20M", pv, pt)
        del dtr, des, bst

    if "xgb_full" in a.models:
        tm = time.time()
        print("\n[3/3] Training GBDT_XGB_full (77 cols, depth=7, Exact QSM)...", flush=True)
        dtr = xgb.DMatrix(X_tr, label=y_tr)
        des = xgb.DMatrix(X_es, label=y_es)
        dva = xgb.DMatrix(X_va)
        dte = xgb.DMatrix(X_te)
        params = {
            "tree_method": "hist",
            "max_bin": 256,
            "learning_rate": 0.05,
            "max_depth": 7,
            "min_child_weight": 5.0,
            "reg_lambda": 25.0,
            "reg_alpha": 1.0,
            "colsample_bytree": 0.65,
            "subsample": 0.80,
            "nthread": a.n_jobs,
            "seed": 242,
            "disable_default_eval_metric": 1,
        }
        bst = xgb.train(
            params, dtr, num_boost_round=800,
            obj=lambda preds, _d: vec_qsm_obj(preds, meta_tr),
            custom_metric=lambda preds, _d: ("qsm", vec_qsm_eval(preds, meta_es)),
            evals=[(des, "es")],
            early_stopping_rounds=40,
            verbose_eval=100,
        )
        bi = int(bst.best_iteration) + 1
        pv = bst.predict(dva, iteration_range=(0, bi)).astype(np.float32)
        pt = bst.predict(dte, iteration_range=(0, bi)).astype(np.float32)
        print(f"  [xgb_full] best_iter={bi} elapsed={time.time()-tm:.1f}s", flush=True)
        eval_and_save("xgb_full_20M", pv, pt)

    print(f"\n[rand_gbdt_s1 ALL DONE] elapsed={time.time()-t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
