#!/usr/bin/env python3
"""Counter-Physics v13 (100% CPU, Zero Past-Bridge, 40 New v060 Context Cols, 5-Family + 3-Pass Cavity BP!).

Upgrades over v12 (tools/train_counter_v12_clean_cpu.py) without touching any existing repo files:
  1. Adds all 40 verified out-of-292k `r7_v060_feats` context cols (BehavMetric-128, SemMarkov, ui_ind4,
     exact decoded f4 age, f5_age_resid, hist_f5_absdiff, exact causal ad_fatigue — zeroing raw col 11!)
     with exact 3-decimal parity across train_292k, val, and test!
  2. Accepts ANY modern sharp Stage-1 prior (`--prior-val`, `--prior-test`) for val/test + Cavity BP
     (and saves trained models to `--out/models/` so `--rescore-only` updates Cavity BP in ~2m when Gen-9 arrives!).
  3. 5 Diverse Orthogonal Families (all Stage-A non-future absorbed + exact X - X_null subtraction):
       - V13_XGB_d6 (depth=6, 2 seeds)
       - V13_XGB_lg63 (lossguide max_leaves=63, 2 seeds)
       - V13_LGB_BCE (leaf-wise leaves=47, 2 seeds)
       - V13_LGB_ExactQSM (TRUE listwise Exact-QSM via C++ lib_v060_292k_ext.so, 2 seeds!)
       - V13_CB_QSM_d7 (CatBoost QuerySoftMax oblivious depth=6, 2 seeds!)
  4. Evaluates Pass-1 (zero BP), Pass-2 Cavity BP (0.65), AND Pass-3 Damped Cavity BP (0.75) with
     strict OBS_ll + QSM + Late + val/pub/priv parity audit!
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
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.future_counter import trajectory_features as old_traj_feats
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.exp_counter_physics import build_context
from tools.f5_future import NN, future_feats as old_future_feats, raw_column
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v043 import fc
from tools.mega_counter_v3 import run_cpp_v3
from tools.train_counter_v11_cavity_gpu import (
    assign_outage_clean_windows,
    clean_cpp3_past_leak_cols,
    get_strict_future_indices_v11,
    load_v11_lib,
    run_cpp_v11,
)
from tools.train_counter_v12_clean_cpu import load_clean_extra_ctx, load_v049_stage1_prior, malloc_trim

BASE = Path("/data/avito_v049_cpu")
GK = Path(__file__).resolve().parents[2] / "runs/v042/causal_292k_graph_ev"
SCRATCH = Path(__file__).resolve().parents[2] / "scratch/gpu_v060"
R7F = SCRATCH / "r7_v060_feats"


def load_v060_ctx40(split: str, row_keep: np.ndarray | None = None) -> np.ndarray:
    arr = np.load(R7F / f"{split}_v060_40c.npy", mmap_mode="r")
    x = np.asarray(arr[row_keep] if row_keep is not None else arr, dtype=np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x[:, 11] = 0.0  # zero raw scale-drifting bp_cos_top1_xgap (keep col 12 exact-parity z-scored!)
    return x


def load_qsm_cpp_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(SCRATCH / "lib_v060_292k_ext.so"))
    F64P = ctypes.POINTER(ctypes.c_double)
    F32P = ctypes.POINTER(ctypes.c_float)
    I64P = ctypes.POINTER(ctypes.c_int64)
    I32P = ctypes.POINTER(ctypes.c_int32)
    lib.qsm_grad_hess_cpp.argtypes = [
        ctypes.c_int64, I32P, I64P, F64P, F32P, F64P, F64P, ctypes.c_int,
    ]
    return lib


def build_vt_v13(
    lib: ctypes.CDLL,
    split: str,
    raw_init: np.ndarray,
    m: np.ndarray,
    phi_knots: np.ndarray,
    o_prob_override: np.ndarray | None = None,
    threads: int = 28,
) -> tuple[np.ndarray, np.ndarray]:
    ts_f = np.load(f"{NN}/{split}/timestamp.npy").astype(np.int64)
    ts = np.repeat(ts_f, m)
    item = np.load(f"{NN}/{split}/item_id.npy")
    cat = np.load(f"{NN}/{split}/category_id.npy")
    f4 = raw_column(split, "f4")
    f5 = raw_column(split, "f5")
    rem_h = ((int(ts_f.max()) - ts) / 3600.0).astype(np.float32)
    m_r = np.repeat(m, m).astype(np.float32)
    win = np.zeros(len(item), dtype=np.int64)
    rid = np.arange(len(item), dtype=np.int64)

    p_prior = expit(np.clip(raw_init, -20.0, 20.0)).astype(np.float32)
    p_obs = p_prior if o_prob_override is None else o_prob_override.astype(np.float32)

    q = dict(item=item, ts=ts, f5=f5, win=win)
    ff = old_future_feats(q, q)
    x_b25 = np.column_stack([*ff.values(), rem_h, f5, f4, m_r]).astype(np.float32)
    x_tj, _ = old_traj_feats(q, q)
    x_c3 = clean_cpp3_past_leak_cols(run_cpp_v3(win, item, ts, f5, p_prior, win, item, ts, f5, p_obs, threads=threads))
    x_v11 = run_cpp_v11(lib, win, item, ts, f5, p_prior, rid, win, item, ts, f5, p_obs, rid, phi_knots, threads=threads)
    ctx = np.hstack([
        build_context(
            ts, cat, np.load(f"{NN}/{split}/st_ic.npy"), np.load(f"{NN}/{split}/st_ip.npy"),
            np.load(f"{NN}/{split}/pq_u.npy"), np.load(f"{NN}/{split}/pq_t1.npy"), np.load(f"{NN}/{split}/pq_tx.npy"),
            raw_init, m,
        ),
        load_clean_extra_ctx(split),
        load_v060_ctx40(split),
    ]).astype(np.float32)
    has_fut = ~np.isnan(x_b25[:, 0])
    return np.hstack([x_b25, x_tj, x_c3, x_v11, ctx]).astype(np.float32), has_fut


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neural-dir", type=Path, default=BASE / "neural_292k")
    ap.add_argument("--out", type=Path, default=SCRATCH / "outputs/counter_v13_v060")
    ap.add_argument("--prior-val", type=Path, default=None)
    ap.add_argument("--prior-test", type=Path, default=None)
    ap.add_argument("--rescore-only", action="store_true", help="Reload saved models & rescore Cavity BP with new sharp prior in ~2m!")
    ap.add_argument("--neg-keep", type=float, default=0.18)
    ap.add_argument("--threads", type=int, default=28)
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    mdir = a.out / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    lib = load_v11_lib()
    qsm_lib = load_qsm_cpp_lib()
    old_cols = json.loads(Path(__file__).resolve().parents[2] / "/artifacts/future_counter/v1/manifest.json"[1:].read_text())["columns"]
    phi_knots = np.load((Path(__file__).resolve().parents[2] / "/runs/v042/f5_physics.npz"[1:]))["phi_knots"].astype(np.float32)
    fut_idx = get_strict_future_indices_v11(old_cols)

    val_m, val_y = np.load(f"{NN}/val/m.npy"), np.load(f"{NN}/val/target.npy")
    test_m = np.load(f"{NN}/test/m.npy")
    ts_tf = np.load(f"{NN}/test/timestamp.npy")
    pub_r = np.repeat(ts_tf <= np.quantile(ts_tf, 0.30), test_m)
    _, _, late_v = val_splits(NN)

    if a.prior_val is not None and a.prior_test is not None and a.prior_val.exists() and a.prior_test.exists():
        val_prior = fc(np.load(a.prior_val).astype(np.float64), val_m)
        test_prior = fc(np.load(a.prior_test).astype(np.float64), test_m)
        print(f"[v13] Loaded custom sharp prior: {a.prior_val.name} (std_v={val_prior.std():.4f}, std_t={test_prior.std():.4f})", flush=True)
    else:
        val_prior, test_prior = load_v049_stage1_prior()
        print(f"[v13] Using default v049 Stage-1 prior (std_v={val_prior.std():.4f})", flush=True)

    Xv_c = np.column_stack([val_prior, np.log(np.repeat(val_m, val_m).astype(np.float64)), np.ones(len(val_y))])
    w_vc = minimize(lambda w: np.mean(np.logaddexp(0.0, Xv_c @ w) - val_y * (Xv_c @ w)), [1.0, 0.0, -3.5], method="BFGS").x
    val_raw_init = (Xv_c @ w_vc).astype(np.float64)
    test_raw_init = (w_vc[0] * test_prior + w_vc[1] * np.log(np.repeat(test_m, test_m).astype(np.float64)) + w_vc[2]).astype(np.float64)
    del Xv_c

    val_xb, has_val = build_vt_v13(lib, "val", val_raw_init, val_m, phi_knots, threads=a.threads)
    test_xb, has_test = build_vt_v13(lib, "test", test_raw_init, test_m, phi_knots, threads=a.threads)
    noobs_ref = val_xb[np.flatnonzero(~has_val)[0]].copy()

    def make_null(X):
        Xn = X.copy()
        Xn[:, fut_idx] = noobs_ref[fut_idx]
        return Xn

    val_xb_null = make_null(val_xb)
    test_xb_null = make_null(test_xb)
    nf_v_diff = np.nanmax(np.abs(np.nan_to_num(val_xb[~has_val][:, fut_idx]) - np.nan_to_num(val_xb_null[~has_val][:, fut_idx])))
    print(f"[v13] X_vt={val_xb.shape} | STRICT fut_idx null invariance on ~has_val: max_diff={nf_v_diff:.6f}", flush=True)

    r_la = np.repeat(late_v, val_m)
    def eval_delta(tag, dv, dt):
        obs_ll = float(np.mean(np.logaddexp(0.0, val_raw_init[has_val] + dv[has_val]) - val_y[has_val] * (val_raw_init[has_val] + dv[has_val])))
        obs_ll_l = float(np.mean(np.logaddexp(0.0, val_raw_init[has_val & r_la] + dv[has_val & r_la]) - val_y[has_val & r_la] * (val_raw_init[has_val & r_la] + dv[has_val & r_la])))
        nd = ndcg_by_group(val_y, val_raw_init + dv, val_m, (None,))["ndcg"]
        q = qsm_loss_np(val_raw_init + dv, val_y, val_m, val_m > 0)
        ql = qsm_loss_np(val_raw_init + dv, val_y, val_m, late_v)
        print(
            f"  [{tag:22s}] VAL={nd.mean():.5f} late={nd[late_v].mean():.5f} Q={q:.5f} Ql={ql:.5f} OBS_ll={obs_ll:.6f} (la={obs_ll_l:.6f}) "
            f"| sd v/tp/pr={dv[has_val].std():.4f}/{dt[pub_r&has_test].std():.4f}/{dt[(~pub_r)&has_test].std():.4f} "
            f"| mu tp/pr={dt[pub_r&has_test].mean():+.4f}/{dt[(~pub_r)&has_test].mean():+.4f}",
            flush=True,
        )

    eval_delta("PRIOR_ONLY", np.zeros(len(val_y)), np.zeros(len(test_raw_init)))

    xgb_d6_models, xgb_lg_models, lgb_bce_models, lgb_qsm_models, cb_models = [], [], [], [], []
    if not a.rescore_only:
        feeds = np.load(GK / "feeds_292k.npy").astype(np.int64)
        m_tr = np.load(BASE / "train_292k_m.npy").astype(np.int32)
        y_tr = np.load(BASE / "train_292k_y.npy").astype(np.float32)
        parts = []
        for nm, w, p in [("MR3", 0.55, a.neural_dir / "train_292k_MR3.npy"), ("DIR2", 0.45, a.neural_dir / "train_292k_DIR2.npy")]:
            if p.exists():
                sc = fc(np.load(p).astype(np.float64), m_tr)
                parts.append((nm, w, sc / (float(sc.std()) + 1e-6)))
        ws = sum(w for _, w, _ in parts)
        s_raw = fc(sum((w / ws) * sc for _, w, sc in parts), m_tr)

        load_tr = lambda n: np.load(f"{NN}/train/{n}.npy", mmap_mode="r")
        m_all = np.asarray(load_tr("m"))
        ts_all = np.asarray(load_tr("timestamp")).astype(np.int64)
        co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
        ts_f = ts_all[feeds]
        win_f, rem_h_f = assign_outage_clean_windows(ts_f)
        keep_f = win_f >= 0
        rows_all = np.concatenate([np.arange(co_all[f], co_all[f + 1], dtype=np.int64) for f in feeds])
        row_keep = np.repeat(keep_f, m_tr)
        m_fk, ts_fk, win_fk, rem_h_fk = m_tr[keep_f], ts_f[keep_f], win_f[keep_f], rem_h_f[keep_f]
        rows_k = rows_all[row_keep]
        s_raw_k = s_raw[row_keep]
        y_r = y_tr[row_keep]
        extra_ctx_all = load_clean_extra_ctx("train_292k")[row_keep]
        v060_ctx_all = load_v060_ctx40("train_292k", row_keep)
        del rows_all, row_keep, s_raw

        n_rows = len(rows_k)
        m_r = np.repeat(m_fk, m_fk).astype(np.float64)
        ts_r = np.repeat(ts_fk, m_fk)
        win_r = np.repeat(win_fk, m_fk)
        rem_h_r = np.repeat(rem_h_fk, m_fk)
        fid_r = np.repeat(np.arange(len(m_fk), dtype=np.int32), m_fk)
        item_r = np.asarray(load_tr("item_id")[rows_k])
        cat_r = np.asarray(load_tr("category_id")[rows_k])
        f4_r = raw_column("train", "f4")[rows_k]
        f5_r = raw_column("train", "f5")[rows_k]

        Xc = np.column_stack([s_raw_k, np.log(m_r), np.ones(n_rows)])
        w_cal = minimize(lambda w: np.mean(np.logaddexp(0.0, Xc[::5] @ w) - y_r[::5] * (Xc[::5] @ w)), [1.1, -0.2, -3.5], method="BFGS").x
        tr_init = (Xc @ w_cal).astype(np.float64)
        tr_prob = expit(np.clip(tr_init, -20.0, 20.0)).astype(np.float32)
        del Xc, s_raw_k

        tr_ctx_all = np.hstack([
            build_context(
                ts_r, cat_r,
                np.asarray(load_tr("st_ic")[rows_k]), np.asarray(load_tr("st_ip")[rows_k]),
                np.asarray(load_tr("pq_u")[rows_k]), np.asarray(load_tr("pq_t1")[rows_k]), np.asarray(load_tr("pq_tx")[rows_k]),
                tr_init, m_fk,
            ),
            extra_ctx_all,
            v060_ctx_all,
        ]).astype(np.float32)
        del cat_r, extra_ctx_all, v060_ctx_all
        malloc_trim()

        n_shards = 2
        rng = np.random.default_rng(202613)
        shard_r = np.repeat(rng.integers(0, n_shards, size=len(m_fk)), m_fk)
        X_parts, y_parts, i_parts, w_parts, win_parts, fid_parts = [], [], [], [], [], []
        for sh in range(n_shards):
            t1 = time.time()
            ms = shard_r == sh
            rid_s = np.arange(int(ms.sum()), dtype=np.int64)
            q = dict(item=item_r[ms], ts=ts_r[ms], f5=f5_r[ms], win=win_r[ms])
            ff = old_future_feats(q, q)
            x_b25 = np.column_stack([*ff.values(), rem_h_r[ms], f5_r[ms], f4_r[ms], m_r[ms].astype(np.float32)]).astype(np.float32)
            x_tj, _ = old_traj_feats(q, q)
            x_c3 = clean_cpp3_past_leak_cols(run_cpp_v3(q["win"], q["item"], q["ts"], q["f5"], tr_prob[ms], q["win"], q["item"], q["ts"], q["f5"], tr_prob[ms], threads=a.threads))
            x_v11 = run_cpp_v11(lib, q["win"], q["item"], q["ts"], q["f5"], tr_prob[ms], rid_s, q["win"], q["item"], q["ts"], q["f5"], tr_prob[ms], rid_s, phi_knots, threads=a.threads)
            has_s = ~np.isnan(x_b25[:, 0])
            keep_s = has_s | (np.random.default_rng(1350 + sh).random(len(has_s)) < a.neg_keep)
            ws_arr = np.where(has_s[keep_s], 1.0, 1.0 / a.neg_keep).astype(np.float32)
            Xs = np.hstack([x_b25[keep_s], x_tj[keep_s], x_c3[keep_s], x_v11[keep_s], tr_ctx_all[ms][keep_s]]).astype(np.float32)
            X_parts.append(Xs); y_parts.append(y_r[ms][keep_s]); i_parts.append(tr_init[ms][keep_s].astype(np.float32))
            w_parts.append(ws_arr); win_parts.append(win_r[ms][keep_s].astype(np.int32)); fid_parts.append(fid_r[ms][keep_s])
            print(f"  Shard {sh+1}/{n_shards}: rows={len(has_s):,} has_obs={has_s.mean():.3f} kept={len(Xs):,} ({time.time()-t1:.1f}s)", flush=True)
            del q, ff, x_b25, x_tj, x_c3, x_v11; malloc_trim()

        del item_r, f4_r, f5_r, tr_ctx_all, tr_init, tr_prob, y_r, m_r, ts_r, rem_h_r, win_r, shard_r, rows_k, fid_r
        all_X = np.concatenate(X_parts, axis=0); del X_parts
        all_y = np.concatenate(y_parts, axis=0); del y_parts
        all_i = np.concatenate(i_parts, axis=0).astype(np.float64); del i_parts
        all_w = np.concatenate(w_parts, axis=0); del w_parts
        all_win = np.concatenate(win_parts, axis=0); del win_parts
        all_fid = np.concatenate(fid_parts, axis=0); del fid_parts
        malloc_trim()
        print(f"[v13] Assembled all_X={all_X.shape} ({all_X.nbytes/1e9:.2f} GB) in {(time.time()-t0)/60:.1f}m", flush=True)

        # Stage-A 4-window OOF non-future prior absorber
        no_fut_mask = np.ones(all_X.shape[1], bool)
        no_fut_mask[fut_idx] = False
        oof_a = np.empty(len(all_y), np.float64)
        p_a = dict(objective="binary:logistic", tree_method="hist", device="cpu", nthread=a.threads,
                   learning_rate=0.04, max_depth=5, min_child_weight=80.0, subsample=0.8,
                   colsample_bytree=0.8, reg_lambda=50.0, max_bin=256)
        t_sa = time.time()
        for w in range(4):
            tr, te = all_win != w, all_win == w
            if not te.any(): continue
            X_tr_nf = np.ascontiguousarray(all_X[tr][:, no_fut_mask])
            dtr = xgb.QuantileDMatrix(X_tr_nf, label=all_y[tr], base_margin=all_i[tr], weight=all_w[tr])
            del X_tr_nf
            bst_a = xgb.train({**p_a, "seed": 1340 + w}, dtr, num_boost_round=320)
            del dtr
            X_te_nf = np.ascontiguousarray(all_X[te][:, no_fut_mask])
            oof_a[te] = all_i[te] + bst_a.predict(xgb.DMatrix(X_te_nf), output_margin=True)
            del X_te_nf, bst_a; malloc_trim()
        print(f"[v13] Stage-A OOF done in {(time.time()-t_sa)/60:.1f}m", flush=True)
        del all_i, all_win; malloc_trim()

        # 1. XGB_d6 + XGB_lg63 (resume-skip if saved!)
        need_xgb = any(not (mdir / f"xgb_d6_s{i}.ubj").exists() or not (mdir / f"xgb_lg63_s{i}.ubj").exists() for i in range(2))
        dtr_b = xgb.QuantileDMatrix(all_X, label=all_y, base_margin=oof_a, weight=all_w, max_bin=256) if need_xgb else None
        p_d6 = dict(objective="binary:logistic", tree_method="hist", device="cpu", nthread=a.threads,
                    learning_rate=0.032, max_depth=6, min_child_weight=80.0, subsample=0.8,
                    colsample_bytree=0.72, reg_lambda=45.0, max_bin=256)
        for i, sd in enumerate((13101, 13102)):
            mp = mdir / f"xgb_d6_s{i}.ubj"
            if mp.exists():
                bst = xgb.Booster(); bst.load_model(str(mp))
                print(f"  [resume skip] loaded {mp.name}", flush=True)
            else:
                bst = xgb.train({**p_d6, "seed": sd}, dtr_b, num_boost_round=850)
                bst.save_model(str(mp))
            xgb_d6_models.append(bst)
        p_lg = dict(objective="binary:logistic", tree_method="hist", device="cpu", nthread=a.threads,
                    grow_policy="lossguide", max_leaves=63, max_depth=0, learning_rate=0.032,
                    min_child_weight=100.0, subsample=0.8, colsample_bytree=0.72, reg_lambda=50.0, max_bin=256)
        for i, sd in enumerate((13201, 13202)):
            mp = mdir / f"xgb_lg63_s{i}.ubj"
            if mp.exists():
                bst = xgb.Booster(); bst.load_model(str(mp))
                print(f"  [resume skip] loaded {mp.name}", flush=True)
            else:
                bst = xgb.train({**p_lg, "seed": sd}, dtr_b, num_boost_round=850)
                bst.save_model(str(mp))
            xgb_lg_models.append(bst)
        del dtr_b; malloc_trim()

        # 2. LGB_BCE (resume-skip if saved!)
        need_lb = any(not (mdir / f"lgb_bce_s{i}.txt").exists() for i in range(2))
        dtr_lgb = lgb.Dataset(all_X, label=all_y, init_score=oof_a, weight=all_w, free_raw_data=False) if need_lb else None
        p_lgb = dict(objective="binary", learning_rate=0.032, num_leaves=47, min_data_in_leaf=300,
                     feature_fraction=0.72, bagging_fraction=0.80, bagging_freq=1,
                     lambda_l2=45.0, max_bin=255, num_threads=a.threads, force_col_wise=True, verbose=-1)
        for i, sd in enumerate((13301, 13302)):
            mp = mdir / f"lgb_bce_s{i}.txt"
            if mp.exists():
                mod = lgb.Booster(model_file=str(mp))
                print(f"  [resume skip] loaded {mp.name}", flush=True)
            else:
                mod = lgb.train({**p_lgb, "seed": sd}, dtr_lgb, num_boost_round=950)
                mod.save_model(str(mp))
            lgb_bce_models.append(mod)
        del dtr_lgb; malloc_trim()

        # 3. Group-sorted subset for TRUE Listwise Exact-QSM (LGB_ExactQSM + CB_QSM_d6!)
        ord_f = np.argsort(all_fid, kind="mergesort")
        fid_s = all_fid[ord_f]
        y_s = all_y[ord_f]
        _, grp_st, grp_cnt = np.unique(fid_s, return_index=True, return_counts=True)
        grp_pos = np.add.reduceat(y_s, grp_st)
        ok_g = (grp_pos > 0) & (grp_cnt >= 2)
        sel_q = ord_f[np.repeat(ok_g, grp_cnt)]
        if len(sel_q) > 4_500_000:
            ok_ids = np.flatnonzero(ok_g)
            cs = np.cumsum(grp_cnt[ok_ids])
            n_g = int(np.searchsorted(cs, 4_500_000))
            km = np.zeros(len(ok_g), dtype=bool); km[ok_ids[:n_g]] = True
            sel_q = ord_f[np.repeat(km, grp_cnt)]
            q_grp_cnt = grp_cnt[km]
        else:
            q_grp_cnt = grp_cnt[ok_g]

        Xq = np.ascontiguousarray(all_X[sel_q])
        yq = np.ascontiguousarray(all_y[sel_q], dtype=np.float32)
        iq = np.ascontiguousarray(oof_a[sel_q], dtype=np.float64)
        mq = np.ascontiguousarray(q_grp_cnt, dtype=np.int32)
        co_q = np.ascontiguousarray(np.r_[0, np.cumsum(q_grp_cnt, dtype=np.int64)[:-1]], dtype=np.int64)
        n_qf = len(q_grp_cnt)

        def qsm_obj(preds, dset):
            sc = np.ascontiguousarray(preds.astype(np.float64) + iq)
            g = np.empty_like(sc); h = np.empty_like(sc)
            qsm_lib.qsm_grad_hess_cpp(
                n_qf,
                mq.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                co_q.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                sc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                yq.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                g.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                h.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                a.threads,
            )
            return g, h

        dtr_qsm = lgb.Dataset(Xq, label=yq, free_raw_data=False)
        p_lq = dict(objective=qsm_obj, learning_rate=0.035, num_leaves=47, min_data_in_leaf=250,
                    feature_fraction=0.72, bagging_fraction=0.80, bagging_freq=1,
                    lambda_l2=40.0, max_bin=255, num_threads=a.threads, force_col_wise=True, verbose=-1)
        for i, sd in enumerate((13401, 13402)):
            mp = mdir / f"lgb_qsm_s{i}.txt"
            if mp.exists():
                mod = lgb.Booster(model_file=str(mp))
                print(f"  [resume skip] loaded {mp.name}", flush=True)
            else:
                t_lq = time.time()
                mod = lgb.train({**p_lq, "seed": sd}, dtr_qsm, num_boost_round=850)
                mod.save_model(str(mp))
                print(f"  [lgb_qsm s{i}] done in {(time.time()-t_lq)/60:.1f}m", flush=True)
            lgb_qsm_models.append(mod)
        del dtr_qsm; malloc_trim()

        # 4. CatBoost QuerySoftMax (2 seeds!)
        ptr_qsm = Pool(Xq, label=yq, group_id=all_fid[sel_q], baseline=iq)
        for i, sd in enumerate((13501, 13502)):
            mp = mdir / f"cb_qsm_s{i}.cbm"
            if mp.exists():
                qm = CatBoostRanker(); qm.load_model(str(mp))
                print(f"  [resume skip] loaded {mp.name}", flush=True)
            else:
                qm = CatBoostRanker(
                    iterations=900, learning_rate=0.055, depth=6, l2_leaf_reg=35.0, rsm=0.50, border_count=64,
                    loss_function="QuerySoftMax", thread_count=a.threads, random_seed=sd, verbose=300,
                )
                qm.fit(ptr_qsm)
                qm.save_model(str(mp))
            cb_models.append(qm)
        del ptr_qsm, Xq, yq, iq, all_X, all_y, all_w, oof_a, all_fid, ord_f, fid_s, sel_q; malloc_trim()
    else:
        for i in range(2):
            b1 = xgb.Booster(); b1.load_model(str(mdir / f"xgb_d6_s{i}.ubj")); xgb_d6_models.append(b1)
            b2 = xgb.Booster(); b2.load_model(str(mdir / f"xgb_lg63_s{i}.ubj")); xgb_lg_models.append(b2)
            lgb_bce_models.append(lgb.Booster(model_file=str(mdir / f"lgb_bce_s{i}.txt")))
            lgb_qsm_models.append(lgb.Booster(model_file=str(mdir / f"lgb_qsm_s{i}.txt")))
            cm = CatBoostRanker(); cm.load_model(str(mdir / f"cb_qsm_s{i}.cbm")); cb_models.append(cm)
        print(f"[v13] Reloaded all 10 saved models from {mdir}!", flush=True)

    def predict_all_5(Xv, Xvn, Xt, Xtn):
        dv, dvn = xgb.DMatrix(Xv), xgb.DMatrix(Xvn)
        dt, dtn = xgb.DMatrix(Xt), xgb.DMatrix(Xtn)
        p_d6 = (
            np.where(has_val, sum(m.predict(dv, output_margin=True) - m.predict(dvn, output_margin=True) for m in xgb_d6_models) / len(xgb_d6_models), 0.0),
            np.where(has_test, sum(m.predict(dt, output_margin=True) - m.predict(dtn, output_margin=True) for m in xgb_d6_models) / len(xgb_d6_models), 0.0),
        )
        p_lg = (
            np.where(has_val, sum(m.predict(dv, output_margin=True) - m.predict(dvn, output_margin=True) for m in xgb_lg_models) / len(xgb_lg_models), 0.0),
            np.where(has_test, sum(m.predict(dt, output_margin=True) - m.predict(dtn, output_margin=True) for m in xgb_lg_models) / len(xgb_lg_models), 0.0),
        )
        p_lb = (
            np.where(has_val, sum(m.predict(Xv, raw_score=True, num_threads=a.threads) - m.predict(Xvn, raw_score=True, num_threads=a.threads) for m in lgb_bce_models) / len(lgb_bce_models), 0.0),
            np.where(has_test, sum(m.predict(Xt, raw_score=True, num_threads=a.threads) - m.predict(Xtn, raw_score=True, num_threads=a.threads) for m in lgb_bce_models) / len(lgb_bce_models), 0.0),
        )
        p_lq = (
            np.where(has_val, sum(m.predict(Xv, raw_score=True, num_threads=a.threads) - m.predict(Xvn, raw_score=True, num_threads=a.threads) for m in lgb_qsm_models) / len(lgb_qsm_models), 0.0),
            np.where(has_test, sum(m.predict(Xt, raw_score=True, num_threads=a.threads) - m.predict(Xtn, raw_score=True, num_threads=a.threads) for m in lgb_qsm_models) / len(lgb_qsm_models), 0.0),
        )
        p_cb = (
            np.where(has_val, sum(m.predict(Xv) - m.predict(Xvn) for m in cb_models) / len(cb_models), 0.0),
            np.where(has_test, sum(m.predict(Xt) - m.predict(Xtn) for m in cb_models) / len(cb_models), 0.0),
        )
        ens_v = 0.22 * p_d6[0] + 0.18 * p_lg[0] + 0.20 * p_lb[0] + 0.20 * p_lq[0] + 0.20 * p_cb[0]
        ens_t = 0.22 * p_d6[1] + 0.18 * p_lg[1] + 0.20 * p_lb[1] + 0.20 * p_lq[1] + 0.20 * p_cb[1]
        return dict(d6=p_d6, lg=p_lg, lb=p_lb, lq=p_lq, cb=p_cb, ens=(ens_v, ens_t))

    # Pass 1
    p1 = predict_all_5(val_xb, val_xb_null, test_xb, test_xb_null)
    for k, lbl in [("d6", "V13_XGB_d6"), ("lg", "V13_XGB_lg63"), ("lb", "V13_LGB_BCE"), ("lq", "V13_LGB_ExactQSM"), ("cb", "V13_CB_QSM"), ("ens", "V13_PASS1_ENS5")]:
        eval_delta(lbl, p1[k][0], p1[k][1])

    # Cavity BP Pass-2 (damp=0.65) & Pass-3 (damp=0.75) using exact hits + hits_anon = 0.95!
    hits_v, _, _ = fixed_hits("val")
    hits_t, _, _ = fixed_hits("test")
    ha_v = np.load(BASE / "session_signals/val_hits_anon.npy")
    ha_t = np.load(BASE / "session_signals/test_hits_anon.npy")
    hv_all = (hits_v > 0.5) | ha_v
    ht_all = (hits_t > 0.5) | ha_t

    def make_cavity_p(raw_init, dp, has_m, hm, damp: float):
        p = expit(np.clip(raw_init + damp * np.where(has_m, dp, 0.0), -20.0, 20.0)).astype(np.float32)
        p[hm] = 0.95
        return p

    v_bp2, _ = build_vt_v13(lib, "val", val_raw_init, val_m, phi_knots, o_prob_override=make_cavity_p(val_raw_init, p1["ens"][0], has_val, hv_all, 0.65), threads=a.threads)
    t_bp2, _ = build_vt_v13(lib, "test", test_raw_init, test_m, phi_knots, o_prob_override=make_cavity_p(test_raw_init, p1["ens"][1], has_test, ht_all, 0.65), threads=a.threads)
    p2 = predict_all_5(v_bp2, make_null(v_bp2), t_bp2, make_null(t_bp2))
    eval_delta("V13_CAVITY_BP2_ENS5", p2["ens"][0], p2["ens"][1])

    v_bp3, _ = build_vt_v13(lib, "val", val_raw_init, val_m, phi_knots, o_prob_override=make_cavity_p(val_raw_init, p2["ens"][0], has_val, hv_all, 0.72), threads=a.threads)
    t_bp3, _ = build_vt_v13(lib, "test", test_raw_init, test_m, phi_knots, o_prob_override=make_cavity_p(test_raw_init, p2["ens"][1], has_test, ht_all, 0.72), threads=a.threads)
    p3 = predict_all_5(v_bp3, make_null(v_bp3), t_bp3, make_null(t_bp3))
    eval_delta("V13_CAVITY_BP3_ENS5", p3["ens"][0], p3["ens"][1])

    for nm, (vp, tp) in [
        ("V13_XGB_d6", p1["d6"]),
        ("V13_XGB_lg63", p1["lg"]),
        ("V13_LGB_BCE", p1["lb"]),
        ("V13_LGB_ExactQSM", p1["lq"]),
        ("V13_CB_QSM", p1["cb"]),
        ("V13_PASS1_ENS5", p1["ens"]),
        ("V13_CAVITY_BP2_ENS5", p2["ens"]),
        ("V13_CAVITY_BP3_ENS5", p3["ens"]),
    ]:
        np.save(a.out / f"val_{nm}.npy", vp.astype(np.float32))
        np.save(a.out / f"test_{nm}.npy", tp.astype(np.float32))
    print(f"[v13] ALL SAVED to {a.out} in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
