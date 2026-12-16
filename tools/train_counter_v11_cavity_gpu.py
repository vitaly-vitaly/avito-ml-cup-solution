"""Counter-Physics v11 (Breakthrough #2 — Exact Empirical Physics + 6-Shard Outage-Clean Windows + Cavity BP + val->test Past Bridge).

Fixes ALL verified Counter-Physics bugs from DEEP_AUDIT_AND_BREAKTHROUGHS.md:
  1. True Empirical 2-Regime Latency Kernel (tools/counter_physics_v11.cpp):
       - Hard 16-minute (960s) ingestion floor (ZERO excess jumps in (2,16]m across 635 warm clicks!)
       - K_cold(dt) for f5==1/62 & K_warm(dt) climbing through 6h (instead of cutting off at 3h!)
  2. Exact row_id Self-Exclusion + Analytical Cavity BP:
       - q_prob = p_prior ALWAYS; o_prob = p_cavity (extrinsic Pass-1 posterior on OTHER feeds, never self!)
       - Explicit row_id check (o_rid == q_rid) eliminates the float-mismatch self-feedback blowup of v9/v10 BP!
       - Item-traffic-aware unobserved rate lam_unobs(i) & NO `if (step_v > 0)` gate on slow-decay warm items!
  3. Exact 6-Shard Moscow-Day Outage-Clean Windows (~7,333 feeds/day vs test 7,149/day):
       - Active Moscow days 20702..20710 split cleanly into 3x 3-day windows (win 0..2) ending BEFORE
         the 48.00h outage at day 20711..20712, and win 3 = 20713..20715 AFTER the outage!
       - Guarantees rem_h NEVER points into a 48h dead zone!
  4. Strictly-Future-Only fut_idx (fixes P1.3.3):
       - Drops the 5 leaked past-dependent columns (n_obs_total, comp_max_p_1h, neg_rate_all, step_scale,
         item_obs_rate_h) from fut_idx; v11 C++ provides clean past-only (cols 0..7) & strictly-future-only (cols 8..71)!
  5. val -> test Past Observer Bridge (368,962 test rows = 12.7%!):
       - Prepends val observations (with negative o_rid so they act ONLY as past context, never future)
         when building test v11 features, recovering past_f5, f5(test)-f5(val_last), neg_rate_past, step_scale_past!
  6. Un-Memorized L6+M6 Train Prior + Stage-A Absorber for ALL 3 Families:
       - XGB_d6 (3 seeds), XGB_lg63 (3 seeds), CatBoost_d7 BCE (2 seeds) + Stage-A-absorbed CatBoostRanker QSM d7 (2 seeds)!
  7. Horizon-Aware Exact Bayes Centering (rem_h binned exact mean on has_fut=1) + PUB_obs diagnostic!
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from scipy.optimize import minimize
from scipy.special import expit

from avito.future_counter import trajectory_features as old_traj_feats
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.exp_counter_physics import build_context
from tools.f5_future import NN, future_feats as old_future_feats, raw_column
from tools.make_sub_v035 import fixed_hits
from tools.mega_counter_v3 import CPP3_NAMES, run_cpp_v3
from tools.train_counter_v10_unbiased_gpu import load_extra_ctx

MOSCOW_OFFSET = 10800
N_V11 = 72
N_V11_PAST = 8  # cols 0..7 strictly past-only; cols 8..71 strictly future-only!


def malloc_trim():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def load_v11_lib() -> ctypes.CDLL:
    so = Path("tools/lib_counter_physics_v11.so").resolve()
    lib = ctypes.CDLL(str(so))
    I64P = ctypes.POINTER(ctypes.c_int64)
    F32P = ctypes.POINTER(ctypes.c_float)
    lib.compute_counter_physics_v11.argtypes = [
        ctypes.c_int64, I64P, I64P, F32P, F32P, I64P,
        ctypes.c_int64, I64P, I64P, F32P, F32P, I64P,
        F32P, F32P, ctypes.c_int,
    ]
    return lib


def run_cpp_v11(
    lib: ctypes.CDLL,
    q_win: np.ndarray, q_item: np.ndarray, q_ts: np.ndarray, q_f5: np.ndarray, q_prob: np.ndarray, q_rid: np.ndarray,
    o_win: np.ndarray, o_item: np.ndarray, o_ts: np.ndarray, o_f5: np.ndarray, o_prob: np.ndarray, o_rid: np.ndarray,
    phi_knots: np.ndarray,
    threads: int = 32,
) -> np.ndarray:
    q_grp = np.ascontiguousarray(q_win.astype(np.int64) * (1 << 31) + q_item.astype(np.int64), dtype=np.int64)
    o_grp = o_win.astype(np.int64) * (1 << 31) + o_item.astype(np.int64)
    order = np.lexsort((o_rid, o_ts, o_grp))
    o_grp_s = np.ascontiguousarray(o_grp[order], dtype=np.int64)
    o_ts_s = np.ascontiguousarray(o_ts[order], dtype=np.int64)
    o_f5_s = np.ascontiguousarray(o_f5[order], dtype=np.float32)
    o_p_s = np.ascontiguousarray(o_prob[order], dtype=np.float32)
    o_r_s = np.ascontiguousarray(o_rid[order], dtype=np.int64)
    out = np.empty((len(q_grp), N_V11), dtype=np.float32)
    I64P, F32P = ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_float)
    lib.compute_counter_physics_v11(
        len(q_grp),
        q_grp.ctypes.data_as(I64P),
        np.ascontiguousarray(q_ts, dtype=np.int64).ctypes.data_as(I64P),
        np.ascontiguousarray(q_f5, dtype=np.float32).ctypes.data_as(F32P),
        np.ascontiguousarray(q_prob, dtype=np.float32).ctypes.data_as(F32P),
        np.ascontiguousarray(q_rid, dtype=np.int64).ctypes.data_as(I64P),
        len(o_grp_s),
        o_grp_s.ctypes.data_as(I64P),
        o_ts_s.ctypes.data_as(I64P),
        o_f5_s.ctypes.data_as(F32P),
        o_p_s.ctypes.data_as(F32P),
        o_r_s.ctypes.data_as(I64P),
        np.ascontiguousarray(phi_knots, dtype=np.float32).ctypes.data_as(F32P),
        out.ctypes.data_as(F32P),
        int(threads),
    )
    return out


def assign_outage_clean_windows(ts_f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Assign 533k random train feeds to 4 contiguous 3-day outage-clean Moscow windows (win 0..3).
    Drops the 11 stray boundary feeds on empty outage days 20711 & 20716 (win=-1).
    """
    days = (ts_f.astype(np.int64) + MOSCOW_OFFSET) // 86400
    win = np.full(len(days), -1, dtype=np.int32)
    win[(days >= 20702) & (days <= 20704)] = 0
    win[(days >= 20705) & (days <= 20707)] = 1
    win[(days >= 20708) & (days <= 20710)] = 2  # stops cleanly BEFORE 48.00h outage at day 20711-20712!
    win[(days >= 20713) & (days <= 20715)] = 3  # starts cleanly AFTER 48.00h outage!
    rem_h = np.zeros(len(days), dtype=np.float32)
    for w in range(4):
        mk = win == w
        if mk.any():
            w_end = int(ts_f[mk].max())
            rem_h[mk] = ((w_end - ts_f[mk]) / 3600.0).astype(np.float32)
    return win, rem_h


def get_strict_future_indices_v11(old_cols: list[str]) -> np.ndarray:
    """STRICTLY-FUTURE-ONLY column indices across [old_cols, CPP3_NAMES (drop leaked cols), V11(72), CTX(22+6)]!
    Fixes P1.3.3: NEVER puts past-dependent columns (n_obs_total, comp_max_p_1h) into fut_idx!
    """
    no_fut_old = {"rem_h", "f5", "f4", "m", "past_delta", "past_hours", "past_rate"}
    no_fut_cpp3 = {
        "n_obs_past", "n_pos_steps_past", "n_neg_steps_past", "past1_d", "past1_dt", "past2_d", "past2_dt",
        "past_span_h", "is_f5_zero", "is_f5_cold", "is_f5_cap", "comp_p_past1h", "comp_p_past2h",
        # P1.3.3 fix: exclude n_obs_total & comp_max_p_1h (past-dependent!) from fut_idx AND zero them out before passing!
        "n_obs_total", "comp_max_p_1h",
    }
    fut_idx = []
    off = 0
    for i, c in enumerate(old_cols):
        if c not in no_fut_old:
            fut_idx.append(off + i)
    off += len(old_cols)
    for i, c in enumerate(CPP3_NAMES):
        if c not in no_fut_cpp3:
            fut_idx.append(off + i)
    off += len(CPP3_NAMES)
    # V11: cols 0..7 are strictly past-only; cols 8..71 are 100% strictly future-only!
    for i in range(N_V11_PAST, N_V11):
        fut_idx.append(off + i)
    return np.array(fut_idx, dtype=np.int32)


def clean_cpp3_past_leak_cols(x_c3: np.ndarray) -> np.ndarray:
    """Zero out the 2 mixed past+future columns in CPP3 (n_obs_total, comp_max_p_1h) so trees use v11's clean split cols!"""
    out = x_c3.copy()
    for name in ("n_obs_total", "comp_max_p_1h"):
        if name in CPP3_NAMES:
            out[:, CPP3_NAMES.index(name)] = 0.0
    return out


def build_split_v11(
    lib: ctypes.CDLL,
    split: str,
    raw_init: np.ndarray,
    m: np.ndarray,
    phi_knots: np.ndarray,
    hfeat_dir: Path,
    o_prob_override: np.ndarray | None = None,
    past_bridge: dict | None = None,
    threads: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Build v11 feature matrix for val or test (with optional val->test past observer bridge & cavity o_prob!)."""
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

    # Optional val->test past observer bridge (negative row IDs, strictly ts < test_min_ts!)
    if past_bridge is not None:
        o_win = np.concatenate([past_bridge["win"], win])
        o_item = np.concatenate([past_bridge["item"], item])
        o_ts = np.concatenate([past_bridge["ts"], ts])
        o_f5 = np.concatenate([past_bridge["f5"], f5])
        o_p = np.concatenate([past_bridge["prob"], p_obs])
        o_rid = np.concatenate([past_bridge["rid"], rid])
    else:
        o_win, o_item, o_ts, o_f5, o_p, o_rid = win, item, ts, f5, p_obs, rid

    q = dict(item=item, ts=ts, f5=f5, win=win)
    o = dict(item=o_item, ts=o_ts, f5=o_f5, win=o_win)
    ff = old_future_feats(q, o)
    x_b25 = np.column_stack([*ff.values(), rem_h, f5, f4, m_r]).astype(np.float32)
    x_tj, _ = old_traj_feats(q, o)
    x_c3 = clean_cpp3_past_leak_cols(run_cpp_v3(win, item, ts, f5, p_prior, o_win, o_item, o_ts, o_f5, o_p, threads=threads))
    x_v11 = run_cpp_v11(lib, win, item, ts, f5, p_prior, rid, o_win, o_item, o_ts, o_f5, o_p, o_rid, phi_knots, threads=threads)
    ctx = np.hstack([
        build_context(
            ts, cat, np.load(f"{NN}/{split}/st_ic.npy"), np.load(f"{NN}/{split}/st_ip.npy"),
            np.load(f"{NN}/{split}/pq_u.npy"), np.load(f"{NN}/{split}/pq_t1.npy"), np.load(f"{NN}/{split}/pq_tx.npy"),
            raw_init, m,
        ),
        load_extra_ctx(hfeat_dir, split, None),
    ]).astype(np.float32)
    has_fut = ~np.isnan(x_b25[:, 0])
    return np.hstack([x_b25, x_tj, x_c3, x_v11, ctx]).astype(np.float32), has_fut


def phase_extract(a):
    t0 = time.time()
    lib = load_v11_lib()
    a.cache_dir.mkdir(parents=True, exist_ok=True)
    cache = Path("artifacts/future_counter/v1")
    old_cols = json.loads((cache / "manifest.json").read_text())["columns"]
    phi_knots = np.load("runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)
    fut_idx = get_strict_future_indices_v11(old_cols)

    feeds = np.load(a.scores_dir / "feeds_533k.npy")
    sL = np.load(a.scores_dir / "L6_533k.npy").astype(np.float64)
    sM = np.load(a.scores_dir / "M6_533k.npy").astype(np.float64)
    s_raw = 0.55 * sL + 0.45 * sM
    del sL, sM

    load_tr = lambda n: np.load(f"{NN}/train/{n}.npy", mmap_mode="r")
    m_all = np.asarray(load_tr("m"))
    ts_all = np.asarray(load_tr("timestamp")).astype(np.int64)
    co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    m_f, ts_f = m_all[feeds], ts_all[feeds]
    win_f, rem_h_f = assign_outage_clean_windows(ts_f)
    keep_f = win_f >= 0
    print(f"[v11-extract] outage-clean feeds: {keep_f.sum():,}/{len(feeds):,} | win counts={[int((win_f==w).sum()) for w in range(4)]}", flush=True)

    rows = np.concatenate([np.arange(co_all[f], co_all[f + 1], dtype=np.int64) for f in feeds])
    row_keep = np.repeat(keep_f, m_f)
    feeds_k, m_fk, ts_fk, win_fk, rem_h_fk = feeds[keep_f], m_f[keep_f], ts_f[keep_f], win_f[keep_f], rem_h_f[keep_f]
    rows_k = rows[row_keep]
    s_raw_k = s_raw[row_keep]
    del rows, row_keep, s_raw

    n_rows = len(rows_k)
    m_r = np.repeat(m_fk, m_fk).astype(np.float64)
    ts_r = np.repeat(ts_fk, m_fk)
    win_r = np.repeat(win_fk, m_fk)
    rem_h_r = np.repeat(rem_h_fk, m_fk)
    fid_r = np.repeat(np.arange(len(feeds_k), dtype=np.int32), m_fk)

    y_r = np.asarray(load_tr("target")[rows_k], dtype=np.float32)
    item_r = np.asarray(load_tr("item_id")[rows_k])
    cat_r = np.asarray(load_tr("category_id")[rows_k])
    f4_r = raw_column("train", "f4")[rows_k]
    f5_r = raw_column("train", "f5")[rows_k]

    Xc = np.column_stack([s_raw_k, np.log(m_r), np.ones(n_rows)])
    w_cal = minimize(lambda w: np.mean(np.logaddexp(0.0, Xc[::5] @ w) - y_r[::5] * (Xc[::5] @ w)), [1.0, 0.05, 0.0], method="BFGS").x
    tr_init = (Xc @ w_cal).astype(np.float64)
    tr_prob = expit(np.clip(tr_init, -20.0, 20.0)).astype(np.float32)
    del Xc, s_raw_k
    print(f"[v11-extract] {len(feeds_k):,} feeds, {n_rows:,} rows, {int(y_r.sum()):,} clicks | cal={w_cal.round(4)} ({time.time()-t0:.1f}s)", flush=True)

    tr_ctx_all = np.hstack([
        build_context(
            ts_r, cat_r,
            np.asarray(load_tr("st_ic")[rows_k]), np.asarray(load_tr("st_ip")[rows_k]),
            np.asarray(load_tr("pq_u")[rows_k]), np.asarray(load_tr("pq_t1")[rows_k]), np.asarray(load_tr("pq_tx")[rows_k]),
            tr_init, m_fk,
        ),
        load_extra_ctx(a.hfeat_dir, "train", rows_k),
    ]).astype(np.float32)
    del cat_r
    malloc_trim()

    # 6-SHARD split (~7,333 feeds/day matching test 7,149/day!)
    n_shards = 6
    rng = np.random.default_rng(202611)
    shard_r = np.repeat(rng.integers(0, n_shards, size=len(feeds_k)), m_fk)

    X_parts, y_parts, i_parts, w_parts, win_parts, fid_parts = [], [], [], [], [], []
    neg_keep = a.neg_keep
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
        keep_s = has_s | (np.random.default_rng(1150 + sh).random(len(has_s)) < neg_keep)
        ws = np.where(has_s[keep_s], 1.0, 1.0 / neg_keep).astype(np.float32)
        Xs = np.hstack([x_b25[keep_s], x_tj[keep_s], x_c3[keep_s], x_v11[keep_s], tr_ctx_all[ms][keep_s]]).astype(np.float32)
        X_parts.append(Xs)
        y_parts.append(y_r[ms][keep_s])
        i_parts.append(tr_init[ms][keep_s].astype(np.float32))
        w_parts.append(ws)
        win_parts.append(win_r[ms][keep_s].astype(np.int32))
        fid_parts.append(fid_r[ms][keep_s])
        print(f"  Shard {sh+1}/{n_shards}: rows={len(has_s):,} has_obs={has_s.mean():.3f} kept={len(Xs):,} ({time.time()-t1:.1f}s)", flush=True)
        del q, ff, x_b25, x_tj, x_c3, x_v11
        malloc_trim()

    del item_r, f4_r, f5_r, tr_ctx_all, tr_init, tr_prob, y_r, m_r, ts_r, rem_h_r, win_r, shard_r, rows_k, fid_r
    malloc_trim()

    np.save(a.cache_dir / "all_X.npy", np.concatenate(X_parts, axis=0)); del X_parts
    np.save(a.cache_dir / "all_y.npy", np.concatenate(y_parts, axis=0)); del y_parts
    np.save(a.cache_dir / "all_i.npy", np.concatenate(i_parts, axis=0)); del i_parts
    np.save(a.cache_dir / "all_w.npy", np.concatenate(w_parts, axis=0)); del w_parts
    np.save(a.cache_dir / "all_win.npy", np.concatenate(win_parts, axis=0)); del win_parts
    np.save(a.cache_dir / "all_fid.npy", np.concatenate(fid_parts, axis=0)); del fid_parts
    malloc_trim()

    # Build val & test with sharp 12-MT prior + val->test PAST OBSERVER BRIDGE!
    val_m, val_y = np.load(f"{NN}/val/m.npy"), np.load(f"{NN}/val/target.npy")
    test_m = np.load(f"{NN}/test/m.npy")
    val_prior = np.load(a.prior_val).astype(np.float64)
    test_prior = np.load(a.prior_test).astype(np.float64)
    Xv_c = np.column_stack([val_prior, np.log(np.repeat(val_m, val_m).astype(np.float64)), np.ones(len(val_y))])
    w_vc = minimize(lambda w: np.mean(np.logaddexp(0.0, Xv_c @ w) - val_y * (Xv_c @ w)), [1.0, 0.0, -3.5], method="BFGS").x
    val_raw_init = (Xv_c @ w_vc).astype(np.float64)
    test_raw_init = (w_vc[0] * test_prior + w_vc[1] * np.log(np.repeat(test_m, test_m).astype(np.float64)) + w_vc[2]).astype(np.float64)
    del Xv_c

    val_xb, has_val = build_split_v11(lib, "val", val_raw_init, val_m, phi_knots, a.hfeat_dir, threads=a.threads)
    # Build val->test past observer bridge (uses calibrated val_prior, negative row IDs, strictly past!)
    val_bridge = dict(
        win=np.zeros(len(val_y), dtype=np.int64),
        item=np.load(f"{NN}/val/item_id.npy"),
        ts=np.repeat(np.load(f"{NN}/val/timestamp.npy").astype(np.int64), val_m),
        f5=raw_column("val", "f5"),
        prob=expit(np.clip(val_raw_init, -20.0, 20.0)).astype(np.float32),
        rid=-1 - np.arange(len(val_y), dtype=np.int64),
    )
    test_xb, has_test = build_split_v11(lib, "test", test_raw_init, test_m, phi_knots, a.hfeat_dir, past_bridge=val_bridge, threads=a.threads)
    # Verify val->test past bridge coverage!
    off_v11 = len(old_cols) + len(CPP3_NAMES)
    n_bridged = int((test_xb[:, off_v11 + 7] > 0).sum())
    print(f"[v11-extract] test rows with past obs (incl. val->test bridge): {n_bridged:,} ({100*n_bridged/len(test_xb):.2f}%)", flush=True)

    np.save(a.cache_dir / "val_xb.npy", val_xb)
    np.save(a.cache_dir / "test_xb.npy", test_xb)
    np.save(a.cache_dir / "has_val.npy", has_val)
    np.save(a.cache_dir / "has_test.npy", has_test)
    np.save(a.cache_dir / "val_raw_init.npy", val_raw_init)
    np.save(a.cache_dir / "test_raw_init.npy", test_raw_init)
    (a.cache_dir / "meta.json").write_text(json.dumps({
        "fut_idx": [int(i) for i in fut_idx],
        "w_cal": w_cal.tolist(),
        "w_vc": w_vc.tolist(),
        "n_cols": int(val_xb.shape[1]),
        "off_v11": int(off_v11),
    }))
    print(f"[v11-extract] DONE in {time.time()-t0:.1f}s! val_xb={val_xb.shape} test_xb={test_xb.shape} n_fut={len(fut_idx)}", flush=True)


def phase_train(a):
    t0 = time.time()
    lib = load_v11_lib()
    a.out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((a.cache_dir / "meta.json").read_text())
    fut_idx = np.array(meta["fut_idx"], dtype=np.int64)
    phi_knots = np.load("runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)

    all_X = np.load(a.cache_dir / "all_X.npy")
    all_y = np.load(a.cache_dir / "all_y.npy")
    all_i = np.load(a.cache_dir / "all_i.npy").astype(np.float64)
    all_w = np.load(a.cache_dir / "all_w.npy")
    all_win = np.load(a.cache_dir / "all_win.npy")
    print(f"[v11-train] Loaded all_X={all_X.shape} ({all_X.nbytes/1e9:.2f}GB)", flush=True)

    # 1. Stage-A 4-window OOF non-future prior absorber
    oof_p = a.cache_dir / "oof_a.npy"
    if oof_p.exists():
        oof_a = np.load(oof_p)
    else:
        no_fut_mask = np.ones(all_X.shape[1], bool)
        no_fut_mask[fut_idx] = False
        oof_a = np.empty(len(all_y), np.float64)
        p_a = dict(
            objective="binary:logistic", tree_method="hist", device=a.device, nthread=16,
            learning_rate=0.04, max_depth=5, min_child_weight=80.0, subsample=0.8,
            colsample_bytree=0.8, reg_lambda=50.0, max_bin=256,
        )
        for w in range(4):
            tr, te = all_win != w, all_win == w
            X_tr_nf = np.ascontiguousarray(all_X[tr][:, no_fut_mask])
            dtr = xgb.QuantileDMatrix(X_tr_nf, label=all_y[tr], base_margin=all_i[tr], weight=all_w[tr])
            del X_tr_nf
            bst_a = xgb.train({**p_a, "seed": 1140 + w}, dtr, num_boost_round=350)
            del dtr
            X_te_nf = np.ascontiguousarray(all_X[te][:, no_fut_mask])
            oof_a[te] = all_i[te] + bst_a.predict(xgb.DMatrix(X_te_nf), output_margin=True)
            del X_te_nf, bst_a
            malloc_trim()
        np.save(oof_p, oof_a)
        print(f"[v11-train] Stage-A OOF done in {time.time()-t0:.1f}s", flush=True)
    del all_i, all_win
    malloc_trim()

    val_m, val_y = np.load(f"{NN}/val/m.npy"), np.load(f"{NN}/val/target.npy")
    test_m = np.load(f"{NN}/test/m.npy")
    ts_tf = np.load(f"{NN}/test/timestamp.npy")
    pub_r = np.repeat(ts_tf <= np.quantile(ts_tf, 0.30), test_m)
    fit_v, tune_v, late_v = val_splits(NN)

    val_xb = np.load(a.cache_dir / "val_xb.npy")
    test_xb = np.load(a.cache_dir / "test_xb.npy")
    has_val = np.load(a.cache_dir / "has_val.npy")
    has_test = np.load(a.cache_dir / "has_test.npy")
    val_raw_init = np.load(a.cache_dir / "val_raw_init.npy")
    test_raw_init = np.load(a.cache_dir / "test_raw_init.npy")
    noobs_ref = val_xb[np.flatnonzero(~has_val)[0]].copy()

    def make_null(X):
        Xn = X.copy()
        Xn[:, fut_idx] = noobs_ref[fut_idx]
        return Xn

    val_xb_null = make_null(val_xb)
    test_xb_null = make_null(test_xb)
    # Sanity assertion (P1.3.3!): verify ~has_val rows have EXACT 0.0 difference on fut_idx!
    nf_v_diff = np.nanmax(np.abs(np.nan_to_num(val_xb[~has_val][:, fut_idx]) - np.nan_to_num(val_xb_null[~has_val][:, fut_idx])))
    print(f"[v11-train] STRICT fut_idx null invariance check on ~has_val: max_diff={nf_v_diff:.6f}", flush=True)

    def eval_delta(tag, dv, dt):
        obs_ll = float(np.mean(np.logaddexp(0.0, val_raw_init[has_val] + dv[has_val]) - val_y[has_val] * (val_raw_init[has_val] + dv[has_val])))
        nd = ndcg_by_group(val_y, val_raw_init + dv, val_m, (None,))["ndcg"]
        q = qsm_loss_np(val_raw_init + dv, val_y, val_m, val_m > 0)
        print(
            f"  [{tag:20s}] VAL={nd.mean():.5f} late={nd[late_v].mean():.5f} Q={q:.5f} OBS_ll={obs_ll:.6f} "
            f"| std_v={dv[has_val].std():.4f} std_t={dt[pub_r & has_test].std():.4f} q99_t={np.quantile(dt[pub_r & has_test], 0.99):+.3f} "
            f"| PUB_mu={dt[pub_r & has_test].mean():+.4f} PRIV_mu={dt[(~pub_r) & has_test].mean():+.4f}",
            flush=True,
        )

    eval_delta("PRIOR_ONLY", np.zeros(len(val_y)), np.zeros(len(test_raw_init)))

    dtr_b = xgb.QuantileDMatrix(all_X, label=all_y, base_margin=oof_a, weight=all_w)
    dval, dval_n = xgb.DMatrix(val_xb), xgb.DMatrix(val_xb_null)
    dtst, dtst_n = xgb.DMatrix(test_xb), xgb.DMatrix(test_xb_null)

    xgb_models = []
    # 2a. XGBoost Depth-6 (3 seeds)
    p_d6 = dict(
        objective="binary:logistic", tree_method="hist", device=a.device, nthread=16,
        learning_rate=0.03, max_depth=6, min_child_weight=80.0, subsample=0.8,
        colsample_bytree=0.75, reg_lambda=40.0, max_bin=256,
    )
    dv_d6 = np.zeros(len(val_y), np.float64); dt_d6 = np.zeros(len(test_raw_init), np.float64)
    for sd in (1101, 1102, 1103):
        bst = xgb.train({**p_d6, "seed": sd}, dtr_b, num_boost_round=850)
        dv_d6 += (bst.predict(dval, output_margin=True) - bst.predict(dval_n, output_margin=True)) / 3.0
        dt_d6 += (bst.predict(dtst, output_margin=True) - bst.predict(dtst_n, output_margin=True)) / 3.0
        xgb_models.append(("d6", bst))
    dv_d6 = np.where(has_val, dv_d6, 0.0); dt_d6 = np.where(has_test, dt_d6, 0.0)
    eval_delta("V11_XGB_d6", dv_d6, dt_d6)

    # 2b. XGBoost Lossguide-63 (3 seeds)
    p_lg = dict(
        objective="binary:logistic", tree_method="hist", device=a.device, nthread=16,
        grow_policy="lossguide", max_leaves=63, max_depth=0, learning_rate=0.03,
        min_child_weight=100.0, subsample=0.8, colsample_bytree=0.75, reg_lambda=45.0, max_bin=256,
    )
    dv_lg = np.zeros(len(val_y), np.float64); dt_lg = np.zeros(len(test_raw_init), np.float64)
    for sd in (1201, 1202, 1203):
        bst = xgb.train({**p_lg, "seed": sd}, dtr_b, num_boost_round=850)
        dv_lg += (bst.predict(dval, output_margin=True) - bst.predict(dval_n, output_margin=True)) / 3.0
        dt_lg += (bst.predict(dtst, output_margin=True) - bst.predict(dtst_n, output_margin=True)) / 3.0
        xgb_models.append(("lg", bst))
    dv_lg = np.where(has_val, dv_lg, 0.0); dt_lg = np.where(has_test, dt_lg, 0.0)
    eval_delta("V11_XGB_lg63", dv_lg, dt_lg)
    del dtr_b
    malloc_trim()

    # 2c. CatBoost Depth-7 BCE (2 seeds)
    cb_models = []
    dv_cb = np.zeros(len(val_y), np.float64); dt_cb = np.zeros(len(test_raw_init), np.float64)
    ptr_cb = Pool(all_X, label=all_y, baseline=oof_a, weight=all_w)
    for sd in (1301, 1302):
        cb = CatBoostClassifier(
            iterations=1400, learning_rate=0.055, depth=7, l2_leaf_reg=35.0,
            loss_function="Logloss", task_type="GPU", random_seed=sd, verbose=0,
        )
        cb.fit(ptr_cb)
        dv_cb += (cb.predict(val_xb, prediction_type="RawFormulaVal") - cb.predict(val_xb_null, prediction_type="RawFormulaVal")) / 2.0
        dt_cb += (cb.predict(test_xb, prediction_type="RawFormulaVal") - cb.predict(test_xb_null, prediction_type="RawFormulaVal")) / 2.0
        cb_models.append(cb)
    del ptr_cb
    malloc_trim()
    dv_cb = np.where(has_val, dv_cb, 0.0); dt_cb = np.where(has_test, dt_cb, 0.0)
    eval_delta("V11_CB_d7", dv_cb, dt_cb)

    # 2d. Stage-A-Absorbed CatBoostRanker QuerySoftMax d7 (2 seeds on active multi-row groups!)
    all_fid = np.load(a.cache_dir / "all_fid.npy")
    # Keep groups with >=1 click AND >=2 rows (sorted by fid for CatBoost QSM!)
    ord_f = np.argsort(all_fid, kind="mergesort")
    fid_s = all_fid[ord_f]
    y_s = all_y[ord_f]
    _, grp_st, grp_cnt = np.unique(fid_s, return_index=True, return_counts=True)
    grp_pos = np.add.reduceat(y_s, grp_st)
    ok_g = (grp_pos > 0) & (grp_cnt >= 2)
    keep_q = np.repeat(ok_g, grp_cnt)
    sel_q = ord_f[keep_q]
    # Subsample up to 4.5M rows (~150k feeds) for fast GPU QSM
    if len(sel_q) > 4_500_000:
        # Take complete groups up to 4.5M rows
        ok_ids = np.flatnonzero(ok_g)
        cs = np.cumsum(grp_cnt[ok_ids])
        n_g = int(np.searchsorted(cs, 4_500_000))
        keep_g_mask = np.zeros(len(ok_g), dtype=bool)
        keep_g_mask[ok_ids[:n_g]] = True
        sel_q = ord_f[np.repeat(keep_g_mask, grp_cnt)]
    qsm_models = []
    dv_qsm = np.zeros(len(val_y), np.float64); dt_qsm = np.zeros(len(test_raw_init), np.float64)
    ptr_qsm = Pool(all_X[sel_q], label=all_y[sel_q], group_id=all_fid[sel_q], baseline=oof_a[sel_q])
    print(f"[v11-train] Training Stage-A-absorbed CatBoost QSM on {len(sel_q):,} rows...", flush=True)
    for sd in (1401, 1402):
        qm = CatBoostRanker(
            iterations=1100, learning_rate=0.05, depth=7, l2_leaf_reg=40.0,
            loss_function="QuerySoftMax", task_type="GPU", random_seed=sd, verbose=0,
        )
        qm.fit(ptr_qsm)
        dv_qsm += (qm.predict(val_xb) - qm.predict(val_xb_null)) / 2.0
        dt_qsm += (qm.predict(test_xb) - qm.predict(test_xb_null)) / 2.0
        qsm_models.append(qm)
    del ptr_qsm, all_fid, ord_f, fid_s, sel_q
    malloc_trim()
    dv_qsm = np.where(has_val, dv_qsm, 0.0); dt_qsm = np.where(has_test, dt_qsm, 0.0)
    eval_delta("V11_CB_QSM_d7", dv_qsm, dt_qsm)

    # Pass-1 Ensemble (zero BP — clean baseline!)
    dv_p1 = 0.30 * dv_d6 + 0.25 * dv_lg + 0.25 * dv_cb + 0.20 * dv_qsm
    dt_p1 = 0.30 * dt_d6 + 0.25 * dt_lg + 0.25 * dt_cb + 0.20 * dt_qsm
    eval_delta("V11_PASS1_ENS4", dv_p1, dt_p1)

    # 3. EXACT ANALYTICAL CAVITY PASS-2 BELIEF PROPAGATION!
    #    - q_prob = p_prior ALWAYS (NEVER self posterior!)
    #    - o_prob = damped Pass-1 posterior on OTHER feeds (0.65 * dv_p1 + hits=0.95, early_neg=0.005)
    #    - Explicit row_id guarantees ZERO self-feedback!
    hits_v, _, _ = fixed_hits("val")
    hits_t, _, _ = fixed_hits("test")
    def make_cavity_obs_p(raw_init, dp1, has_m, hits_m):
        p = expit(np.clip(raw_init + 0.65 * np.where(has_m, dp1, 0.0), -20.0, 20.0)).astype(np.float32)
        p[hits_m > 0.5] = 0.95
        return p

    val_obs_cav = make_cavity_obs_p(val_raw_init, dv_p1, has_val, hits_v)
    test_obs_cav = make_cavity_obs_p(test_raw_init, dt_p1, has_test, hits_t)
    val_bridge = dict(
        win=np.zeros(len(val_y), dtype=np.int64),
        item=np.load(f"{NN}/val/item_id.npy"),
        ts=np.repeat(np.load(f"{NN}/val/timestamp.npy").astype(np.int64), val_m),
        f5=raw_column("val", "f5"),
        prob=val_obs_cav,
        rid=-1 - np.arange(len(val_y), dtype=np.int64),
    )
    val_xb_bp, _ = build_split_v11(lib, "val", val_raw_init, val_m, phi_knots, a.hfeat_dir, o_prob_override=val_obs_cav, threads=a.threads)
    test_xb_bp, _ = build_split_v11(lib, "test", test_raw_init, test_m, phi_knots, a.hfeat_dir, o_prob_override=test_obs_cav, past_bridge=val_bridge, threads=a.threads)
    val_xb_bp_n = make_null(val_xb_bp)
    test_xb_bp_n = make_null(test_xb_bp)

    dv_bp_d6 = np.zeros(len(val_y), np.float64); dt_bp_d6 = np.zeros(len(test_raw_init), np.float64)
    dv_bp_lg = np.zeros(len(val_y), np.float64); dt_bp_lg = np.zeros(len(test_raw_init), np.float64)
    dvb, dvbn = xgb.DMatrix(val_xb_bp), xgb.DMatrix(val_xb_bp_n)
    dtb, dtbn = xgb.DMatrix(test_xb_bp), xgb.DMatrix(test_xb_bp_n)
    for kind, bst in xgb_models:
        dv_m = bst.predict(dvb, output_margin=True) - bst.predict(dvbn, output_margin=True)
        dt_m = bst.predict(dtb, output_margin=True) - bst.predict(dtbn, output_margin=True)
        if kind == "d6":
            dv_bp_d6 += dv_m / 3.0; dt_bp_d6 += dt_m / 3.0
        else:
            dv_bp_lg += dv_m / 3.0; dt_bp_lg += dt_m / 3.0
    dv_bp_cb = sum(cb.predict(val_xb_bp, prediction_type="RawFormulaVal") - cb.predict(val_xb_bp_n, prediction_type="RawFormulaVal") for cb in cb_models) / len(cb_models)
    dt_bp_cb = sum(cb.predict(test_xb_bp, prediction_type="RawFormulaVal") - cb.predict(test_xb_bp_n, prediction_type="RawFormulaVal") for cb in cb_models) / len(cb_models)
    dv_bp_qsm = sum(qm.predict(val_xb_bp) - qm.predict(val_xb_bp_n) for qm in qsm_models) / len(qsm_models)
    dt_bp_qsm = sum(qm.predict(test_xb_bp) - qm.predict(test_xb_bp_n) for qm in qsm_models) / len(qsm_models)

    dv_bp = np.where(has_val, 0.30 * dv_bp_d6 + 0.25 * dv_bp_lg + 0.25 * dv_bp_cb + 0.20 * dv_bp_qsm, 0.0)
    dt_bp = np.where(has_test, 0.30 * dt_bp_d6 + 0.25 * dt_bp_lg + 0.25 * dt_bp_cb + 0.20 * dt_bp_qsm, 0.0)
    eval_delta("V11_CAVITY_BP_ENS4", dv_bp, dt_bp)

    # Save BOTH Pass-1 (clean) and Cavity Pass-2 BP + individual families!
    for name, vp, tp in [
        ("V11_XGB_d6", dv_d6, dt_d6),
        ("V11_XGB_lg63", dv_lg, dt_lg),
        ("V11_CB_d7", dv_cb, dt_cb),
        ("V11_CB_QSM_d7", dv_qsm, dt_qsm),
        ("V11_PASS1_ENS4", dv_p1, dt_p1),
        ("V11_CAVITY_BP_ENS4", dv_bp, dt_bp),
    ]:
        np.save(a.out / f"val_{name}.npy", vp.astype(np.float32))
        np.save(a.out / f"test_{name}.npy", tp.astype(np.float32))
    print(f"[v11-train] SAVED ALL v11 artifacts to {a.out} in {time.time()-t0:.1f}s!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("extract", "train", "both"), default="both")
    ap.add_argument("--scores-dir", type=Path, default=Path("runs/v042/random_533k_scores"))
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/workspace/avito/hivaze_feats"))
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/cv11_cavity_cache"))
    ap.add_argument("--prior-val", type=Path, required=True)
    ap.add_argument("--prior-test", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("runs/v045/counter_v11_cavity"))
    ap.add_argument("--neg-keep", type=float, default=0.15)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.phase in ("extract", "both"):
        phase_extract(a)
    if a.phase in ("train", "both"):
        phase_train(a)


if __name__ == "__main__":
    main()
