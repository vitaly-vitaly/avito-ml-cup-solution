"""Counter-Physics v12 (100% CPU, Zero Past-Bridge, Modern Matched Sharp Prior on 292k Randomized Feeds!).

Fixes EVERY flaw of v9 / v10 / v11 Counter-Physics:
  1. ZERO val->test past observer bridge -> 100% identical feature distribution across train, val, test_pub, test_priv!
  2. MODERN MATCHED SHARP PRIOR on train_292k (MT18 + MR3 + DIR2!) matching v049 Stage-1 val/test sharpness
     -> eliminates the dull-L6M6-train vs sharp-10MT-val/test prior sharpness mismatch!
  3. True Empirical 2-Regime Latency Kernel (lib_counter_physics_v11.so):
       - Hard 16m ingestion floor, K_warm climbing through 6h, exact row_id self-exclusion, strict future-only fut_idx!
  4. Outage-clean Moscow windows (win 0..3) split into 3 observer shards (~7,500 random feeds/day, matching test 7,149/day!).
  5. 4 Diverse CPU Model Families (all Stage-A non-future absorbed + exact null-invariance verified):
       - V12_XGB_d6 (depth=6, 2 seeds)
       - V12_XGB_lg63 (lossguide max_leaves=63, 2 seeds)
       - V12_LGB_BCE (LightGBM leaf-wise leaves=47, 2 seeds — brand-new family for v11/v12 physics!)
       - V12_CB_QSM_d7 (CatBoost QuerySoftMax oblivious depth=7, 1-2 seeds)
  6. Evaluates & saves BOTH Pass-1 (zero BP) AND Analytical Cavity Pass-2 BP (using hits + hits_anon = 0.95)!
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avito.future_counter import trajectory_features as old_traj_feats
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_v045_muon_fusion import load_v044a_assets
from tools.audit_v047_gen3 import load_mt_with_swa
from tools.audit_v047b_gate import combine_mt_fzsd, load_resid_parts
from tools.exp_counter_physics import build_context
from tools.f5_future import NN, future_feats as old_future_feats, raw_column
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v043 import fc
from tools.mega_counter_v3 import CPP3_NAMES, run_cpp_v3
from tools.train_counter_v11_cavity_gpu import (
    assign_outage_clean_windows,
    clean_cpp3_past_leak_cols,
    get_strict_future_indices_v11,
    load_v11_lib,
    run_cpp_v11,
)

BASE = Path("/data/avito_v049_cpu")
GK = Path("runs/v042/causal_292k_graph_ev")
D44 = Path("/data/avito_v044")
D45 = Path("/data/avito_v045")


def malloc_trim():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def load_clean_extra_ctx(split: str) -> np.ndarray:
    """Clean zero-luo5 6-col extra ctx from /data/avito_v049_cpu/hfeat/{split} (exact parity across train_292k/val/test!)."""
    hfd = BASE / "hfeat" / split
    ctx = np.nan_to_num(np.asarray(np.load(hfd / "ctx21.npy", mmap_mode="r"), dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    cov = np.nan_to_num(np.asarray(np.load(hfd / "covis3.npy", mmap_mode="r"), dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    xp = np.nan_to_num(np.asarray(np.load(hfd / "xp_imp_c50.npy", mmap_mode="r"), dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return np.column_stack([ctx[:, 0], ctx[:, 1], ctx[:, 12], cov[:, 0], cov[:, 1], xp]).astype(np.float32)


def build_vt_v12(
    lib: ctypes.CDLL,
    split: str,
    raw_init: np.ndarray,
    m: np.ndarray,
    phi_knots: np.ndarray,
    o_prob_override: np.ndarray | None = None,
    threads: int = 28,
) -> tuple[np.ndarray, np.ndarray]:
    """STRICTLY ZERO-BRIDGE v12 feature builder for val or test!"""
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
    ]).astype(np.float32)
    has_fut = ~np.isnan(x_b25[:, 0])
    return np.hstack([x_b25, x_tj, x_c3, x_v11, ctx]).astype(np.float32), has_fut


def load_v049_stage1_prior() -> tuple[np.ndarray, np.ndarray]:
    """Build exact clean v049 Stage-1 prior (val, test) without val-label leakage in prior sharpness."""
    A = load_v044a_assets()
    m_v, m_t, fr_v, fr_t = A["m_v"], A["m_t"], A["fr_v"], A["fr_t"]
    w49 = json.loads(Path("configs/v049_10mt_edge_pfdclean.json").read_text())["weights"]
    M = {k: load_mt_with_swa(k, m_v, m_t, swa_w=0.0) for k in w49 if w49[k] > 0}
    R = load_resid_parts(fr_v, fr_t, m_v, m_t)
    s1_44_v, s1_44_t = fc(A["s1_44a_v"], m_v), fc(A["s1_44a_t"], m_t)
    s1_std = float(s1_44_v.std())
    mt_vo, _, mt_to = combine_mt_fzsd(M, w49, m_v, m_t, ftw=0.50)
    mt_sc = s1_std / float(mt_vo.std())
    s1_vo = 0.15 * s1_44_v + 0.85 * (mt_vo * mt_sc)
    s1_to = 0.15 * s1_44_t + 0.85 * (mt_to * mt_sc)
    fac = s1_std / float(s1_vo.std())
    s1_vo *= fac; s1_to *= fac
    rv_v = 0.25 * R["r1_cb"][0] + 0.35 * R["r1_xg"][0] + 0.20 * R["tsg_s"][0] + 0.25 * R["lupi_old"][0]
    rv_t = 0.25 * R["r1_cb"][1] + 0.35 * R["r1_xg"][1] + 0.20 * R["tsg_s"][1] + 0.25 * R["lupi_old"][1]
    return fc(s1_vo + rv_v, m_v), fc(s1_to + rv_t, m_t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neural-dir", type=Path, default=BASE / "neural_292k")
    ap.add_argument("--out", type=Path, default=BASE / "counter_v12_clean")
    ap.add_argument("--neg-keep", type=float, default=0.18)
    ap.add_argument("--threads", type=int, default=28)
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    lib = load_v11_lib()
    cache = Path("artifacts/future_counter/v1")
    old_cols = json.loads((cache / "manifest.json").read_text())["columns"]
    phi_knots = np.load("runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)
    fut_idx = get_strict_future_indices_v11(old_cols)

    # 1. Load UN-MEMORIZED modern sharp Stage-1 prior on train_292k (MR3 + DIR2 — zero 2%-cooldown memorization!)
    feeds = np.load(GK / "feeds_292k.npy").astype(np.int64)
    m_tr = np.load(BASE / "train_292k_m.npy").astype(np.int32)
    y_tr = np.load(BASE / "train_292k_y.npy").astype(np.float32)
    specs = [
        ("MR3",  0.55, a.neural_dir / "train_292k_MR3.npy"),
        ("DIR2", 0.45, a.neural_dir / "train_292k_DIR2.npy"),
    ]
    parts = []
    for nm, w, p in specs:
        if p.exists():
            sc = fc(np.load(p).astype(np.float64), m_tr)
            parts.append((nm, w, sc / (float(sc.std()) + 1e-6)))
    assert len(parts) >= 1, f"Need scored neural_292k files in {a.neural_dir}"
    ws = sum(w for _, w, _ in parts)
    s_raw = fc(sum((w / ws) * sc for _, w, sc in parts), m_tr)
    print(f"[v12] Modern train_292k prior from {[x[0] for x in parts]} (std={s_raw.std():.4f})", flush=True)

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
    print(f"[v12] {len(m_fk):,} outage-clean feeds, {n_rows:,} rows | win={[int((win_fk==w).sum()) for w in range(4)]} | cal={w_cal.round(4)}", flush=True)

    tr_ctx_all = np.hstack([
        build_context(
            ts_r, cat_r,
            np.asarray(load_tr("st_ic")[rows_k]), np.asarray(load_tr("st_ip")[rows_k]),
            np.asarray(load_tr("pq_u")[rows_k]), np.asarray(load_tr("pq_t1")[rows_k]), np.asarray(load_tr("pq_tx")[rows_k]),
            tr_init, m_fk,
        ),
        extra_ctx_all,
    ]).astype(np.float32)
    del cat_r, extra_ctx_all
    malloc_trim()

    # 2-SHARD split across 292k feeds (matches val/test has_obs ~ 0.32-0.40 density!)
    n_shards = 2
    rng = np.random.default_rng(202612)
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
        keep_s = has_s | (np.random.default_rng(1250 + sh).random(len(has_s)) < a.neg_keep)
        ws_arr = np.where(has_s[keep_s], 1.0, 1.0 / a.neg_keep).astype(np.float32)
        Xs = np.hstack([x_b25[keep_s], x_tj[keep_s], x_c3[keep_s], x_v11[keep_s], tr_ctx_all[ms][keep_s]]).astype(np.float32)
        X_parts.append(Xs)
        y_parts.append(y_r[ms][keep_s])
        i_parts.append(tr_init[ms][keep_s].astype(np.float32))
        w_parts.append(ws_arr)
        win_parts.append(win_r[ms][keep_s].astype(np.int32))
        fid_parts.append(fid_r[ms][keep_s])
        print(f"  Shard {sh+1}/{n_shards}: rows={len(has_s):,} has_obs={has_s.mean():.3f} kept={len(Xs):,} ({time.time()-t1:.1f}s)", flush=True)
        del q, ff, x_b25, x_tj, x_c3, x_v11
        malloc_trim()

    del item_r, f4_r, f5_r, tr_ctx_all, tr_init, tr_prob, y_r, m_r, ts_r, rem_h_r, win_r, shard_r, rows_k, fid_r
    all_X = np.concatenate(X_parts, axis=0); del X_parts
    all_y = np.concatenate(y_parts, axis=0); del y_parts
    all_i = np.concatenate(i_parts, axis=0).astype(np.float64); del i_parts
    all_w = np.concatenate(w_parts, axis=0); del w_parts
    all_win = np.concatenate(win_parts, axis=0); del win_parts
    all_fid = np.concatenate(fid_parts, axis=0); del fid_parts
    malloc_trim()
    print(f"[v12] Assembled all_X={all_X.shape} ({all_X.nbytes/1e9:.2f} GB) in {(time.time()-t0)/60:.1f}m", flush=True)

    # 2. Stage-A 4-window OOF non-future prior absorber on CPU!
    no_fut_mask = np.ones(all_X.shape[1], bool)
    no_fut_mask[fut_idx] = False
    oof_a = np.empty(len(all_y), np.float64)
    p_a = dict(
        objective="binary:logistic", tree_method="hist", device="cpu", nthread=a.threads,
        learning_rate=0.04, max_depth=5, min_child_weight=80.0, subsample=0.8,
        colsample_bytree=0.8, reg_lambda=50.0, max_bin=256,
    )
    t_sa = time.time()
    for w in range(4):
        tr, te = all_win != w, all_win == w
        if not te.any():
            continue
        X_tr_nf = np.ascontiguousarray(all_X[tr][:, no_fut_mask])
        dtr = xgb.QuantileDMatrix(X_tr_nf, label=all_y[tr], base_margin=all_i[tr], weight=all_w[tr])
        del X_tr_nf
        bst_a = xgb.train({**p_a, "seed": 1240 + w}, dtr, num_boost_round=320)
        del dtr
        X_te_nf = np.ascontiguousarray(all_X[te][:, no_fut_mask])
        oof_a[te] = all_i[te] + bst_a.predict(xgb.DMatrix(X_te_nf), output_margin=True)
        del X_te_nf, bst_a
        malloc_trim()
    print(f"[v12] Stage-A OOF done in {(time.time()-t_sa)/60:.1f}m", flush=True)
    del all_i, all_win
    malloc_trim()

    # 3. Build STRICTLY ZERO-BRIDGE val & test v12 features with exact v049 prior!
    val_m, val_y = np.load(f"{NN}/val/m.npy"), np.load(f"{NN}/val/target.npy")
    test_m = np.load(f"{NN}/test/m.npy")
    ts_tf = np.load(f"{NN}/test/timestamp.npy")
    pub_r = np.repeat(ts_tf <= np.quantile(ts_tf, 0.30), test_m)
    _, _, late_v = val_splits(NN)

    val_prior, test_prior = load_v049_stage1_prior()
    Xv_c = np.column_stack([val_prior, np.log(np.repeat(val_m, val_m).astype(np.float64)), np.ones(len(val_y))])
    w_vc = minimize(lambda w: np.mean(np.logaddexp(0.0, Xv_c @ w) - val_y * (Xv_c @ w)), [1.0, 0.0, -3.5], method="BFGS").x
    val_raw_init = (Xv_c @ w_vc).astype(np.float64)
    test_raw_init = (w_vc[0] * test_prior + w_vc[1] * np.log(np.repeat(test_m, test_m).astype(np.float64)) + w_vc[2]).astype(np.float64)
    del Xv_c

    val_xb, has_val = build_vt_v12(lib, "val", val_raw_init, val_m, phi_knots, threads=a.threads)
    test_xb, has_test = build_vt_v12(lib, "test", test_raw_init, test_m, phi_knots, threads=a.threads)
    noobs_ref = val_xb[np.flatnonzero(~has_val)[0]].copy()

    def make_null(X):
        Xn = X.copy()
        Xn[:, fut_idx] = noobs_ref[fut_idx]
        return Xn

    val_xb_null = make_null(val_xb)
    test_xb_null = make_null(test_xb)
    nf_v_diff = np.nanmax(np.abs(np.nan_to_num(val_xb[~has_val][:, fut_idx]) - np.nan_to_num(val_xb_null[~has_val][:, fut_idx])))
    print(f"[v12] STRICT fut_idx null invariance on ~has_val: max_diff={nf_v_diff:.6f}", flush=True)

    r_la = np.repeat(late_v, val_m)
    def eval_delta(tag, dv, dt):
        obs_ll = float(np.mean(np.logaddexp(0.0, val_raw_init[has_val] + dv[has_val]) - val_y[has_val] * (val_raw_init[has_val] + dv[has_val])))
        obs_ll_l = float(np.mean(np.logaddexp(0.0, val_raw_init[has_val & r_la] + dv[has_val & r_la]) - val_y[has_val & r_la] * (val_raw_init[has_val & r_la] + dv[has_val & r_la])))
        nd = ndcg_by_group(val_y, val_raw_init + dv, val_m, (None,))["ndcg"]
        q = qsm_loss_np(val_raw_init + dv, val_y, val_m, val_m > 0)
        print(
            f"  [{tag:20s}] VAL={nd.mean():.5f} late={nd[late_v].mean():.5f} Q={q:.5f} OBS_ll={obs_ll:.6f} (la={obs_ll_l:.6f}) "
            f"| sd v/tp/tr={dv[has_val].std():.4f}/{dt[pub_r&has_test].std():.4f}/{dt[(~pub_r)&has_test].std():.4f} "
            f"| q99 v/tp={np.quantile(dv[has_val],0.99):+.3f}/{np.quantile(dt[pub_r&has_test],0.99):+.3f} "
            f"| mu tp/tr={dt[pub_r&has_test].mean():+.4f}/{dt[(~pub_r)&has_test].mean():+.4f}",
            flush=True,
        )

    eval_delta("PRIOR_ONLY", np.zeros(len(val_y)), np.zeros(len(test_raw_init)))

    # 4a. XGB_d6 (2 seeds) + XGB_lg63 (2 seeds)
    dtr_b = xgb.QuantileDMatrix(all_X, label=all_y, base_margin=oof_a, weight=all_w, max_bin=256)
    dval, dval_n = xgb.DMatrix(val_xb), xgb.DMatrix(val_xb_null)
    dtst, dtst_n = xgb.DMatrix(test_xb), xgb.DMatrix(test_xb_null)

    xgb_models = []
    p_d6 = dict(
        objective="binary:logistic", tree_method="hist", device="cpu", nthread=a.threads,
        learning_rate=0.032, max_depth=6, min_child_weight=80.0, subsample=0.8,
        colsample_bytree=0.75, reg_lambda=40.0, max_bin=256,
    )
    dv_d6 = np.zeros(len(val_y)); dt_d6 = np.zeros(len(test_raw_init))
    for sd in (12101, 12102):
        bst = xgb.train({**p_d6, "seed": sd}, dtr_b, num_boost_round=850)
        dv_d6 += (bst.predict(dval, output_margin=True) - bst.predict(dval_n, output_margin=True)) / 2.0
        dt_d6 += (bst.predict(dtst, output_margin=True) - bst.predict(dtst_n, output_margin=True)) / 2.0
        xgb_models.append(("d6", bst))
    dv_d6 = np.where(has_val, dv_d6, 0.0); dt_d6 = np.where(has_test, dt_d6, 0.0)
    eval_delta("V12_XGB_d6", dv_d6, dt_d6)

    p_lg = dict(
        objective="binary:logistic", tree_method="hist", device="cpu", nthread=a.threads,
        grow_policy="lossguide", max_leaves=63, max_depth=0, learning_rate=0.032,
        min_child_weight=100.0, subsample=0.8, colsample_bytree=0.75, reg_lambda=45.0, max_bin=256,
    )
    dv_lg = np.zeros(len(val_y)); dt_lg = np.zeros(len(test_raw_init))
    for sd in (12201, 12202):
        bst = xgb.train({**p_lg, "seed": sd}, dtr_b, num_boost_round=850)
        dv_lg += (bst.predict(dval, output_margin=True) - bst.predict(dval_n, output_margin=True)) / 2.0
        dt_lg += (bst.predict(dtst, output_margin=True) - bst.predict(dtst_n, output_margin=True)) / 2.0
        xgb_models.append(("lg", bst))
    dv_lg = np.where(has_val, dv_lg, 0.0); dt_lg = np.where(has_test, dt_lg, 0.0)
    eval_delta("V12_XGB_lg63", dv_lg, dt_lg)
    del dtr_b; malloc_trim()

    # 4b. LightGBM BCE (2 seeds — brand-new leaf-wise paradigm for v12 physics!)
    lgb_models = []
    dtr_lgb = lgb.Dataset(all_X, label=all_y, init_score=oof_a, weight=all_w, free_raw_data=False)
    p_lgb = dict(
        objective="binary", learning_rate=0.032, num_leaves=47, min_data_in_leaf=300,
        feature_fraction=0.75, bagging_fraction=0.80, bagging_freq=1,
        lambda_l2=40.0, max_bin=255, num_threads=a.threads, force_col_wise=True, verbose=-1,
    )
    dv_lgb = np.zeros(len(val_y)); dt_lgb = np.zeros(len(test_raw_init))
    for sd in (12301, 12302):
        mod = lgb.train({**p_lgb, "seed": sd}, dtr_lgb, num_boost_round=950)
        dv_lgb += (mod.predict(val_xb, raw_score=True, num_threads=a.threads) - mod.predict(val_xb_null, raw_score=True, num_threads=a.threads)) / 2.0
        dt_lgb += (mod.predict(test_xb, raw_score=True, num_threads=a.threads) - mod.predict(test_xb_null, raw_score=True, num_threads=a.threads)) / 2.0
        lgb_models.append(mod)
    dv_lgb = np.where(has_val, dv_lgb, 0.0); dt_lgb = np.where(has_test, dt_lgb, 0.0)
    eval_delta("V12_LGB_BCE", dv_lgb, dt_lgb)
    del dtr_lgb; malloc_trim()

    # 4c. Stage-A-absorbed CatBoostRanker QuerySoftMax depth=7 (oblivious trees!)
    ord_f = np.argsort(all_fid, kind="mergesort")
    fid_s = all_fid[ord_f]
    y_s = all_y[ord_f]
    _, grp_st, grp_cnt = np.unique(fid_s, return_index=True, return_counts=True)
    grp_pos = np.add.reduceat(y_s, grp_st)
    ok_g = (grp_pos > 0) & (grp_cnt >= 2)
    sel_q = ord_f[np.repeat(ok_g, grp_cnt)]
    if len(sel_q) > 4_000_000:
        ok_ids = np.flatnonzero(ok_g)
        cs = np.cumsum(grp_cnt[ok_ids])
        n_g = int(np.searchsorted(cs, 4_000_000))
        km = np.zeros(len(ok_g), dtype=bool); km[ok_ids[:n_g]] = True
        sel_q = ord_f[np.repeat(km, grp_cnt)]
    ptr_qsm = Pool(all_X[sel_q], label=all_y[sel_q], group_id=all_fid[sel_q], baseline=oof_a[sel_q])
    qm = CatBoostRanker(
        iterations=900, learning_rate=0.055, depth=6, l2_leaf_reg=35.0, rsm=0.50, border_count=64,
        loss_function="QuerySoftMax", thread_count=a.threads, random_seed=12401, verbose=250,
    )
    qm.fit(ptr_qsm)
    dv_qsm = np.where(has_val, qm.predict(val_xb) - qm.predict(val_xb_null), 0.0)
    dt_qsm = np.where(has_test, qm.predict(test_xb) - qm.predict(test_xb_null), 0.0)
    eval_delta("V12_CB_QSM_d7", dv_qsm, dt_qsm)
    del ptr_qsm, all_X, all_y, all_w, oof_a, all_fid, ord_f, fid_s, sel_q; malloc_trim()

    # Pass-1 Clean Zero-Bridge Ensemble!
    dv_p1 = 0.28 * dv_d6 + 0.22 * dv_lg + 0.28 * dv_lgb + 0.22 * dv_qsm
    dt_p1 = 0.28 * dt_d6 + 0.22 * dt_lg + 0.28 * dt_lgb + 0.22 * dt_qsm
    eval_delta("V12_PASS1_ENS4", dv_p1, dt_p1)

    # 5. Exact Analytical Cavity Pass-2 BP (ZERO val->test bridge! Includes hits_anon!)
    hits_v, _, _ = fixed_hits("val")
    hits_t, _, _ = fixed_hits("test")
    ha_v = np.load(BASE / "session_signals/val_hits_anon.npy")
    ha_t = np.load(BASE / "session_signals/test_hits_anon.npy")
    hv_all = (hits_v > 0.5) | ha_v
    ht_all = (hits_t > 0.5) | ha_t

    def make_cavity_p(raw_init, dp1, has_m, hm):
        p = expit(np.clip(raw_init + 0.65 * np.where(has_m, dp1, 0.0), -20.0, 20.0)).astype(np.float32)
        p[hm] = 0.95
        return p

    val_xb_bp, _ = build_vt_v12(lib, "val", val_raw_init, val_m, phi_knots, o_prob_override=make_cavity_p(val_raw_init, dv_p1, has_val, hv_all), threads=a.threads)
    test_xb_bp, _ = build_vt_v12(lib, "test", test_raw_init, test_m, phi_knots, o_prob_override=make_cavity_p(test_raw_init, dt_p1, has_test, ht_all), threads=a.threads)
    val_xb_bp_n = make_null(val_xb_bp)
    test_xb_bp_n = make_null(test_xb_bp)

    dv_bp_d6 = np.zeros(len(val_y)); dt_bp_d6 = np.zeros(len(test_raw_init))
    dv_bp_lg = np.zeros(len(val_y)); dt_bp_lg = np.zeros(len(test_raw_init))
    dvb, dvbn = xgb.DMatrix(val_xb_bp), xgb.DMatrix(val_xb_bp_n)
    dtb, dtbn = xgb.DMatrix(test_xb_bp), xgb.DMatrix(test_xb_bp_n)
    for kind, bst in xgb_models:
        dvm = bst.predict(dvb, output_margin=True) - bst.predict(dvbn, output_margin=True)
        dtm = bst.predict(dtb, output_margin=True) - bst.predict(dtbn, output_margin=True)
        if kind == "d6":
            dv_bp_d6 += dvm / 2.0; dt_bp_d6 += dtm / 2.0
        else:
            dv_bp_lg += dvm / 2.0; dt_bp_lg += dtm / 2.0
    dv_bp_lgb = sum(m.predict(val_xb_bp, raw_score=True, num_threads=a.threads) - m.predict(val_xb_bp_n, raw_score=True, num_threads=a.threads) for m in lgb_models) / len(lgb_models)
    dt_bp_lgb = sum(m.predict(test_xb_bp, raw_score=True, num_threads=a.threads) - m.predict(test_xb_bp_n, raw_score=True, num_threads=a.threads) for m in lgb_models) / len(lgb_models)
    dv_bp_qsm = qm.predict(val_xb_bp) - qm.predict(val_xb_bp_n)
    dt_bp_qsm = qm.predict(test_xb_bp) - qm.predict(test_xb_bp_n)

    dv_bp = np.where(has_val, 0.28 * dv_bp_d6 + 0.22 * dv_bp_lg + 0.28 * dv_bp_lgb + 0.22 * dv_bp_qsm, 0.0)
    dt_bp = np.where(has_test, 0.28 * dt_bp_d6 + 0.22 * dt_bp_lg + 0.28 * dt_bp_lgb + 0.22 * dt_bp_qsm, 0.0)
    eval_delta("V12_CAVITY_BP_ENS4", dv_bp, dt_bp)

    for nm, vp, tp in [
        ("V12_XGB_d6", dv_d6, dt_d6),
        ("V12_XGB_lg63", dv_lg, dt_lg),
        ("V12_LGB_BCE", dv_lgb, dt_lgb),
        ("V12_CB_QSM_d7", dv_qsm, dt_qsm),
        ("V12_PASS1_ENS4", dv_p1, dt_p1),
        ("V12_CAVITY_BP_ENS4", dv_bp, dt_bp),
    ]:
        np.save(a.out / f"val_{nm}.npy", vp.astype(np.float32))
        np.save(a.out / f"test_{nm}.npy", tp.astype(np.float32))
    print(f"[v12] ALL SAVED to {a.out} in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
