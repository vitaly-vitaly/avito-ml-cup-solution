"""Train Zero-Val-Leak 3-Family LIVE-GRAPH Residual Ensemble on train_292k (100% CPU!).

Architecture & Strict Zero-Leak / Parity Discipline:
  1. Trained 100% on train_292k (outage-clean windows 1, 2, 3; ZERO val labels!).
  2. Base prior = un-memorized modern sharp Stage-1 (0.55*MR3 + 0.45*DIR2) calibrated to log-odds.
  3. Stage-A 3-window OOF absorber absorbs ALL non-LIVE-GRAPH context:
       - Static/popularity/freshness context (build_context + clean_extra_ctx: ctx21, covis3, xp_imp_c50)
       - Exact same-shard f5 Counter-Physics summary (has_fut, d0, dmax, dt_next_h, f5, f4)
     so Stage-B learns STRICTLY the pure orthogonal increment of LIVE-GRAPH above BOTH Stage-1 AND cp5!
  4. Stage-B 3 Diverse CPU Model Families with EXACT null-invariance (delta = f(lg36, ctx) - f(0, ctx),
     strictly 0.0000 on inactive rows where lg_imp_rate == 0 & lg_h_all_rate == 0!):
       - LG_XGB_d6    (XGBoost depth=6, BCE + base_margin=oof_a, 2 seeds)
       - LG_LGB_BCE   (LightGBM leaf-wise num_leaves=47, BCE + init_score=oof_a, 2 seeds)
       - LG_CB_QSM_d7 (CatBoost QuerySoftMax oblivious depth=7 on intact feeds + baseline=oof_a, 2 seeds)
  5. Evaluates strictly out-of-sample on val (on top of exact v049!) across ALL, FRESH, ~has_fut, has_fut,
     late, QSM, OBS_ll, and test_pub/test_priv parity & top-1 flip df5/dcp!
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_v045_muon_fusion import load_v044a_assets
from tools.audit_v046c_waveA import load_cp_pair
from tools.audit_v047_gen3 import load_mt_with_swa
from tools.audit_v047b_gate import D45, NN, combine_mt_fzsd, load_resid_parts
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.build_live_graph_cpu import LG36_NAMES
from tools.exp_counter_physics import build_context
from tools.f5_future import future_feats as old_future_feats
from tools.f5_future import raw_column
from tools.make_sub_v043 import cv_user_qsm, fc
from tools.train_counter_v11_cavity_gpu import assign_outage_clean_windows
from tools.train_counter_v12_clean_cpu import load_clean_extra_ctx

BASE = Path("/data/avito_v049_cpu")
GK = Path("runs/v042/causal_292k_graph_ev")
LG_DIR = BASE / "live_graph"


def malloc_trim():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def compute_f5_summary_cols(item: np.ndarray, ts: np.ndarray, f5: np.ndarray, f4: np.ndarray, win: np.ndarray) -> np.ndarray:
    """Fast 11-col strict-future f5 Counter-Physics summary for Stage-A absorption (zero past-leak, zero cp5 double-counting!)."""
    q = dict(item=item, ts=ts, f5=f5, win=win)
    ff = old_future_feats(q, q)
    has_fut = (~np.isnan(ff["a0_d"])).astype(np.float32)
    a0_d = np.nan_to_num(ff["a0_d"].astype(np.float32), nan=0.0)
    a0_dt = np.nan_to_num(ff["a0_dt"].astype(np.float32), nan=-1.0)
    a2_d = np.nan_to_num(ff["a2_d"].astype(np.float32), nan=0.0)
    a6_d = np.nan_to_num(ff["a6_d"].astype(np.float32), nan=0.0)
    max_d = np.nan_to_num(ff["max_d"].astype(np.float32), nan=0.0)
    last_d = np.nan_to_num(ff["last_d"].astype(np.float32), nan=0.0)
    n_lat = np.log1p(np.maximum(np.nan_to_num(ff["n_later"].astype(np.float32), nan=0.0), 0.0))
    is_cold = (f5 <= (1.0 / 62.0 + 1e-4)).astype(np.float32)
    return np.column_stack([
        has_fut, a0_d, a0_dt, a2_d, a6_d, max_d, last_d, n_lat,
        f5.astype(np.float32), f4.astype(np.float32), is_cold,
    ]).astype(np.float32)


def build_vt_ctx(split: str, raw_init: np.ndarray, m: np.ndarray) -> np.ndarray:
    ts_f = np.load(NN / split / "timestamp.npy").astype(np.int64)
    ts = np.repeat(ts_f, m)
    item = np.load(NN / split / "item_id.npy")
    cat = np.load(NN / split / "category_id.npy")
    f4 = raw_column(split, "f4")
    f5 = raw_column(split, "f5")
    win = np.zeros(len(item), dtype=np.int64)
    f5_sum = compute_f5_summary_cols(item, ts, f5, f4, win)
    ctx = build_context(
        ts, cat,
        np.load(NN / split / "st_ic.npy"), np.load(NN / split / "st_ip.npy"),
        np.load(NN / split / "pq_u.npy"), np.load(NN / split / "pq_t1.npy"), np.load(NN / split / "pq_tx.npy"),
        raw_init, m,
    )
    extra = load_clean_extra_ctx(split)
    # Also include feed history length log1p(H) and is_fresh indicator (st_ic == 0)
    h_r = np.log1p(np.repeat(np.load(NN / split / "h.npy").astype(np.float32), m))
    fr_r = (np.load(NN / split / "st_ic.npy") == 0).astype(np.float32)
    return np.hstack([ctx, extra, f5_sum, h_r[:, None], fr_r[:, None]]).astype(np.float32)


def build_v049_clean_vt() -> dict:
    """Reconstruct exact v049 val/test scores + calibrated val/test raw_init for evaluation."""
    A = load_v044a_assets()
    y_v, m_v, m_t, pub_r, has_v, has_t, fr_v, fr_t = A["y_v"], A["m_v"], A["m_t"], A["pub_r"], A["has_v"], A["has_t"], A["fr_v"], A["fr_t"]
    w49 = json.loads(Path("configs/v049_10mt_edge_pfdclean.json").read_text())["weights"]
    M = {k: load_mt_with_swa(k, m_v, m_t, swa_w=0.0) for k in w49 if w49[k] > 0}
    R = load_resid_parts(fr_v, fr_t, m_v, m_t)
    s1_44_v, s1_44_t = fc(A["s1_44a_v"], m_v), fc(A["s1_44a_t"], m_t)
    s1_std = float(s1_44_v.std())
    mt_vo, _, mt_to = combine_mt_fzsd(M, w49, m_v, m_t, ftw=0.50)
    mt_sc = s1_std / float(mt_vo.std())
    s1_vo = 0.15 * s1_44_v + 0.85 * (mt_vo * mt_sc)
    fac = s1_std / float(s1_vo.std())
    s1_vo *= fac
    s1_to = (0.15 * s1_44_t + 0.85 * (mt_to * mt_sc)) * fac
    rv_v = 0.25 * R["r1_cb"][0] + 0.35 * R["r1_xg"][0] + 0.20 * R["tsg_s"][0] + 0.25 * R["lupi_old"][0]
    rv_t = 0.25 * R["r1_cb"][1] + 0.35 * R["r1_xg"][1] + 0.20 * R["tsg_s"][1] + 0.25 * R["lupi_old"][1]
    fj9_v, fj9_t = load_cp_pair(
        D45 / "f5_traj_v9_muon/val_traj_nn_v9.npy",
        D45 / "f5_traj_v9_muon/test_traj_nn_v9.npy",
        has_v, has_t, pub_r,
    )
    wcp_v = 0.95 * (0.88 * A["cp5_v"] + 0.14 * fj9_v)
    wcp_t = 0.95 * (0.88 * A["cp5_t"] + 0.14 * fj9_t)
    bvo, bto = s1_vo + rv_v + wcp_v, s1_to + rv_t + wcp_t
    evo = bvo + 1e3 * A["hits_v"] - 3.0 * A["neg_v"]
    o1, t1 = cv_user_qsm(evo, A["XQv"], A["XQt"], y_v, m_v, reg=20000.0)
    o2, t2 = cv_user_qsm(evo, A["XQv"], A["XQt"], y_v, m_v, reg=30000.0)
    vc = bvo + fc(0.55 * o1 + 0.45 * o2, m_v)
    tc = fc(bto + fc(0.55 * t1 + 0.45 * t2, m_t), m_t)

    # Calibrate Stage-1+resid prior (pre-cp5, matching train_292k prior!) for val/test context!
    prior_v, prior_t = fc(s1_vo + rv_v, m_v), fc(s1_to + rv_t, m_t)
    Xv_c = np.column_stack([prior_v, np.log(np.repeat(m_v, m_v).astype(np.float64)), np.ones(len(y_v))])
    w_vc = minimize(lambda w: np.mean(np.logaddexp(0.0, Xv_c @ w) - y_v * (Xv_c @ w)), [1.0, 0.0, -3.5], method="BFGS").x
    val_raw_init = (Xv_c @ w_vc).astype(np.float64)
    test_raw_init = (w_vc[0] * prior_t + w_vc[1] * np.log(np.repeat(m_t, m_t).astype(np.float64)) + w_vc[2]).astype(np.float64)
    # Also calibrated v049 full score for OBS_ll check
    Xv_49 = np.column_stack([vc, A["mu_rv"], np.ones(len(y_v))])
    w_49 = minimize(lambda w: np.mean(np.logaddexp(0.0, Xv_49 @ w) - y_v * (Xv_49 @ w)), [1.0, 0.5, -3.5], method="BFGS").x
    val_v49_logit = (Xv_49 @ w_49).astype(np.float64)
    return dict(
        A=A, vc=vc, tc=tc, val_raw_init=val_raw_init, test_raw_init=test_raw_init,
        val_v49_logit=val_v49_logit, f5_t=np.load(NN / "test/f5.npy").astype(np.float64),
        pub_f=np.load(NN / "test/timestamp.npy") <= np.quantile(np.load(NN / "test/timestamp.npy"), 0.30),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=LG_DIR / "models")
    ap.add_argument("--neg-keep", type=float, default=0.15)
    ap.add_argument("--cb-feeds", type=int, default=100000)
    ap.add_argument("--threads", type=int, default=28)
    args = ap.parse_args()

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. Load train_292k outage-clean rows + un-memorized sharp modern prior (MR3 + DIR2)
    feeds = np.load(GK / "feeds_292k.npy").astype(np.int64)
    m_tr = np.load(BASE / "train_292k_m.npy").astype(np.int32)
    y_tr = np.load(BASE / "train_292k_y.npy").astype(np.float32)
    shard_f = np.load(LG_DIR / "train_292k_shard_f.npy").astype(np.int32)
    s_mr3 = fc(np.load(BASE / "neural_292k/train_292k_MR3.npy").astype(np.float64), m_tr)
    s_dir = fc(np.load(BASE / "neural_292k/train_292k_DIR2.npy").astype(np.float64), m_tr)
    s_raw = fc(0.55 * (s_mr3 / (float(s_mr3.std()) + 1e-8)) + 0.45 * (s_dir / (float(s_dir.std()) + 1e-8)), m_tr)
    del s_mr3, s_dir

    def load_tr(n):
        return np.load(NN / "train" / f"{n}.npy", mmap_mode="r")
    m_all = np.asarray(load_tr("m"))
    h_all = np.asarray(load_tr("h"))
    ts_all = np.asarray(load_tr("timestamp")).astype(np.int64)
    co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    ts_f = ts_all[feeds]
    win_f, _ = assign_outage_clean_windows(ts_f)
    keep_f = win_f >= 0
    rows_all = np.concatenate([np.arange(co_all[f], co_all[f + 1], dtype=np.int64) for f in feeds])
    row_keep = np.repeat(keep_f, m_tr)
    m_fk, ts_fk, win_fk, sh_fk, h_fk = m_tr[keep_f], ts_f[keep_f], win_f[keep_f], shard_f[keep_f], h_all[feeds[keep_f]]
    rows_k = rows_all[row_keep]
    s_raw_k = s_raw[row_keep]
    y_r = y_tr[row_keep]
    del rows_all, s_raw

    n_rows = len(rows_k)
    m_r = np.repeat(m_fk, m_fk).astype(np.float64)
    ts_r = np.repeat(ts_fk, m_fk)
    win_r = np.repeat(win_fk, m_fk)
    sh_r = np.repeat(sh_fk, m_fk)
    h_r = np.log1p(np.repeat(h_fk.astype(np.float32), m_fk))
    fid_r = np.repeat(np.arange(len(m_fk), dtype=np.int32), m_fk)
    item_r = np.asarray(load_tr("item_id")[rows_k])
    cat_r = np.asarray(load_tr("category_id")[rows_k])
    st_ic_r = np.asarray(load_tr("st_ic")[rows_k])
    st_ip_r = np.asarray(load_tr("st_ip")[rows_k])
    f4_r = raw_column("train", "f4")[rows_k]
    f5_r = raw_column("train", "f5")[rows_k]
    fr_r = (st_ic_r == 0).astype(np.float32)

    Xc = np.column_stack([s_raw_k, np.log(m_r), np.ones(n_rows)])
    w_cal = minimize(
        lambda w, x=Xc[::5], y=y_r[::5]: np.mean(np.logaddexp(0.0, x @ w) - y * (x @ w)),
        [1.1, -0.2, -3.5],
        method="BFGS",
    ).x
    tr_init = (Xc @ w_cal).astype(np.float64)
    del Xc, s_raw_k
    print(f"[LG] train_292k outage-clean: F={len(m_fk):,} rows={n_rows:,} | cal={np.round(w_cal, 4)}", flush=True)

    # Same-shard f5 summary (win_shard = win * 10 + sh) so Stage-A absorbs f5 Counter-Physics cleanly!
    ws_r = (win_r.astype(np.int64) * 10 + sh_r.astype(np.int64))
    f5_sum_r = compute_f5_summary_cols(item_r, ts_r, f5_r, f4_r, ws_r)
    extra_ctx_r = load_clean_extra_ctx("train_292k")[row_keep]
    ctx_r = np.hstack([
        build_context(
            ts_r, cat_r, st_ic_r, st_ip_r,
            np.asarray(load_tr("pq_u")[rows_k]), np.asarray(load_tr("pq_t1")[rows_k]), np.asarray(load_tr("pq_tx")[rows_k]),
            tr_init, m_fk,
        ),
        extra_ctx_r,
        f5_sum_r,
        h_r[:, None],
        fr_r[:, None],
    ]).astype(np.float32)
    del row_keep, item_r, cat_r, st_ic_r, st_ip_r, f4_r, f5_r, f5_sum_r, extra_ctx_r, h_r, fr_r, ts_r, m_r, ws_r, sh_r, rows_k
    malloc_trim()

    # Load LIVE-GRAPH 36 features for train_292k (slice to keep_f rows!)
    lg_tr_all = np.load(LG_DIR / "train_292k_lg36.npy", mmap_mode="r")
    co_292 = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]
    keep_row_idx = np.concatenate([np.arange(co_292[i], co_292[i + 1], dtype=np.int64) for i in np.flatnonzero(keep_f)])
    lg_r = np.asarray(lg_tr_all[keep_row_idx], dtype=np.float32)
    del lg_tr_all, keep_row_idx
    active_r = (lg_r[:, 0] > 0.0) | (lg_r[:, 11] > 0.0)
    print(f"[LG] Loaded lg_r={lg_r.shape} | active={active_r.mean()*100:.2f}% | ctx_r={ctx_r.shape} ({time.time()-t0:.1f}s)", flush=True)

    # Keep 100% of active rows + neg_keep of inactive rows (exact importance weight!) for BCE models (XGB + LGB)
    # AND keep intact random feeds (cb_feeds) for CatBoost QuerySoftMax!
    rng = np.random.default_rng(2026360)
    keep_bce = active_r | (rng.random(n_rows) < args.neg_keep)
    w_bce = np.where(active_r[keep_bce], 1.0, 1.0 / args.neg_keep).astype(np.float32)
    n_lg = 36
    X_bce = np.hstack([lg_r[keep_bce], ctx_r[keep_bce]]).astype(np.float32)
    y_bce = y_r[keep_bce]
    i_bce = tr_init[keep_bce]
    win_bce = win_r[keep_bce]

    # Sample intact feeds for CatBoost QSM BEFORE freeing full arrays!
    rng_cb = np.random.default_rng(2026361)
    cb_sel_f = np.sort(rng_cb.choice(len(m_fk), size=min(args.cb_feeds, len(m_fk)), replace=False))
    cb_feed_mask = np.zeros(len(m_fk), dtype=bool)
    cb_feed_mask[cb_sel_f] = True
    cb_row_mask = np.repeat(cb_feed_mask, m_fk)
    X_cb = np.hstack([lg_r[cb_row_mask], ctx_r[cb_row_mask]]).astype(np.float32)
    y_cb = y_r[cb_row_mask]
    i_cb = tr_init[cb_row_mask]
    win_cb = win_r[cb_row_mask]
    fid_cb = fid_r[cb_row_mask]
    del lg_r, ctx_r, y_r, tr_init, win_r, fid_r, active_r, keep_bce, cb_row_mask
    malloc_trim()
    print(f"[LG] X_bce={X_bce.shape} ({X_bce.nbytes/1e9:.2f} GB) | X_cb={X_cb.shape} ({X_cb.nbytes/1e9:.2f} GB)", flush=True)

    # 2. Stage-A 3-window OOF non-LIVE-GRAPH absorber (absorbs ctx + f5_summary!)
    oof_a_bce = np.empty(len(y_bce), dtype=np.float64)
    oof_a_cb = np.empty(len(y_cb), dtype=np.float64)
    p_a = dict(
        objective="binary:logistic", tree_method="hist", device="cpu", nthread=args.threads,
        learning_rate=0.04, max_depth=5, min_child_weight=100.0, subsample=0.8,
        colsample_bytree=0.8, reg_lambda=50.0, max_bin=256,
    )
    t_sa = time.time()
    for w in (1, 2, 3):
        tr, te = win_bce != w, win_bce == w
        dtr = xgb.QuantileDMatrix(np.ascontiguousarray(X_bce[tr, n_lg:]), label=y_bce[tr], base_margin=i_bce[tr], weight=w_bce[tr])
        bst_a = xgb.train({**p_a, "seed": 3640 + w}, dtr, num_boost_round=300)
        del dtr
        oof_a_bce[te] = i_bce[te] + bst_a.predict(xgb.DMatrix(np.ascontiguousarray(X_bce[te, n_lg:])), output_margin=True)
        te_cb = win_cb == w
        if te_cb.any():
            oof_a_cb[te_cb] = i_cb[te_cb] + bst_a.predict(xgb.DMatrix(np.ascontiguousarray(X_cb[te_cb, n_lg:])), output_margin=True)
        del bst_a
        malloc_trim()
    print(f"[LG] Stage-A 3-window OOF absorber done in {(time.time()-t_sa):.1f}s", flush=True)
    del i_bce, win_bce, i_cb, win_cb
    malloc_trim()

    # 3. Build val & test feature matrices (exact null-invariance via zeroing lg36!)
    V = build_v049_clean_vt()
    A = V["A"]
    y_v, m_v, m_t, pub_r, has_v, fr_v, fr_t = A["y_v"], A["m_v"], A["m_t"], A["pub_r"], A["has_v"], A["fr_v"], A["fr_t"]
    _, _, late_v = val_splits(str(NN))

    lg_v = np.load(LG_DIR / "val_lg36.npy").astype(np.float32)
    lg_t = np.load(LG_DIR / "test_lg36.npy").astype(np.float32)
    ctx_v = build_vt_ctx("val", V["val_raw_init"], m_v)
    ctx_t = build_vt_ctx("test", V["test_raw_init"], m_t)
    assert ctx_v.shape[1] == X_bce.shape[1] - n_lg, f"ctx dim mismatch: {ctx_v.shape[1]} vs {X_bce.shape[1] - n_lg}"
    X_val = np.hstack([lg_v, ctx_v]).astype(np.float32)
    X_val_null = np.hstack([np.zeros_like(lg_v), ctx_v]).astype(np.float32)
    X_tst = np.hstack([lg_t, ctx_t]).astype(np.float32)
    X_tst_null = np.hstack([np.zeros_like(lg_t), ctx_t]).astype(np.float32)
    act_v = (lg_v[:, 0] > 0.0) | (lg_v[:, 11] > 0.0)
    act_t = (lg_t[:, 0] > 0.0) | (lg_t[:, 11] > 0.0)
    del lg_v, lg_t, ctx_v, ctx_t
    malloc_trim()

    vc_ref, tc_ref = V["vc"], V["tc"]
    nd_ref = ndcg_by_group(y_v, vc_ref, m_v, (None,))["ndcg"]
    q_ref = qsm_loss_np(vc_ref, y_v, m_v, m_v > 0)
    ll_ref = float(np.mean(np.logaddexp(0.0, V["val_v49_logit"][act_v]) - y_v[act_v] * V["val_v49_logit"][act_v]))
    off_v = np.r_[0, np.cumsum(m_v.astype(np.int64))]
    cold_f = np.array([fr_v[off_v[i] : off_v[i + 1]].mean() for i in range(len(m_v))])
    has_f = np.array([has_v[off_v[i] : off_v[i + 1]].any() for i in range(len(m_v))])

    def eval_lg(tag: str, dv: np.ndarray, dt: np.ndarray, alpha: float = 1.0):
        dv_s, dt_s = alpha * dv, alpha * dt
        nd = ndcg_by_group(y_v, vc_ref + dv_s, m_v, (None,))["ndcg"]
        q = qsm_loss_np(vc_ref + dv_s, y_v, m_v, m_v > 0)
        ll = float(np.mean(np.logaddexp(0.0, V["val_v49_logit"][act_v] + dv_s[act_v]) - y_v[act_v] * (V["val_v49_logit"][act_v] + dv_s[act_v])))
        fl = audit_top1_flips_pub(fc(tc_ref + dt_s, m_t), tc_ref, m_t, V["pub_f"], V["f5_t"], A["cp5_t"], fr_t)
        print(
            f"  [{tag:18s} a={alpha:.2f}] dALL={nd.mean()-nd_ref.mean():+.5f} late={nd[late_v].mean()-nd_ref[late_v].mean():+.5f} "
            f"c40={nd[cold_f>=0.4].mean()-nd_ref[cold_f>=0.4].mean():+.5f} nf={nd[~has_f].mean()-nd_ref[~has_f].mean():+.5f} "
            f"dQ={q-q_ref:+.5f} dACT_ll={ll-ll_ref:+.6f} "
            f"| sd(act) v/tp/pr={dv[act_v].std():.4f}/{dt[pub_r&act_t].std():.4f}/{dt[(~pub_r)&act_t].std():.4f} "
            f"| mu(act) v/tp/pr={dv[act_v].mean():+.4f}/{dt[pub_r&act_t].mean():+.4f}/{dt[(~pub_r)&act_t].mean():+.4f} "
            f"| flips={fl['flips']}(df5={fl['df5']:+.4f},dcp={fl['dcp']:+.4f},dfr={fl['dfr']:+.2f}%)",
            flush=True,
        )

    # 4a. Family 1: XGBoost depth=6 (2 seeds)
    t1 = time.time()
    dtr = xgb.QuantileDMatrix(X_bce, label=y_bce, base_margin=oof_a_bce, weight=w_bce, max_bin=256)
    dval, dval_n = xgb.DMatrix(X_val), xgb.DMatrix(X_val_null)
    dtst, dtst_n = xgb.DMatrix(X_tst), xgb.DMatrix(X_tst_null)
    p_xgb = dict(
        objective="binary:logistic", tree_method="hist", device="cpu", nthread=args.threads,
        learning_rate=0.03, max_depth=6, min_child_weight=120.0, subsample=0.8,
        colsample_bytree=0.75, reg_lambda=50.0, reg_alpha=5.0, max_bin=256,
    )
    dv_xgb = np.zeros(len(y_v), dtype=np.float64)
    dt_xgb = np.zeros(len(X_tst), dtype=np.float64)
    for sd in (36101, 36102):
        bst = xgb.train({**p_xgb, "seed": sd}, dtr, num_boost_round=750)
        dv_xgb += (bst.predict(dval, output_margin=True) - bst.predict(dval_n, output_margin=True)) / 2.0
        dt_xgb += (bst.predict(dtst, output_margin=True) - bst.predict(dtst_n, output_margin=True)) / 2.0
        if sd == 36101:
            imp = bst.get_score(importance_type="gain")
            top_lg = sorted([(LG36_NAMES[int(k[1:])], v) for k, v in imp.items() if int(k[1:]) < n_lg], key=lambda x: -x[1])[:10]
            print("  [XGB top10 LG gain]:", [(k, round(v, 1)) for k, v in top_lg], flush=True)
        del bst
    dv_xgb = np.where(act_v, dv_xgb, 0.0)
    dt_xgb = np.where(act_t, dt_xgb, 0.0)
    np.save(args.out / "val_LG_XGB_d6.npy", dv_xgb.astype(np.float32))
    np.save(args.out / "test_LG_XGB_d6.npy", dt_xgb.astype(np.float32))
    print(f"[LG] XGB_d6 done in {(time.time()-t1):.1f}s", flush=True)
    eval_lg("LG_XGB_d6", dv_xgb, dt_xgb, alpha=0.50)
    eval_lg("LG_XGB_d6", dv_xgb, dt_xgb, alpha=1.00)
    del dtr, dval, dval_n, dtst, dtst_n
    malloc_trim()

    # 4b. Family 2: LightGBM leaf-wise (num_leaves=47, 2 seeds)
    t2 = time.time()
    ltr = lgb.Dataset(X_bce, label=y_bce, weight=w_bce, init_score=oof_a_bce, free_raw_data=True)
    p_lgb = dict(
        objective="binary", boosting_type="gbdt", num_leaves=47, max_depth=7,
        learning_rate=0.03, min_child_samples=250, min_child_weight=60.0,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
        reg_lambda=50.0, reg_alpha=5.0, max_bin=255, n_jobs=args.threads, verbose=-1,
    )
    dv_lgb = np.zeros(len(y_v), dtype=np.float64)
    dt_lgb = np.zeros(len(X_tst), dtype=np.float64)
    for sd in (36201, 36202):
        gbm = lgb.train({**p_lgb, "seed": sd, "feature_fraction_seed": sd + 1, "bagging_seed": sd + 2}, ltr, num_boost_round=750)
        dv_lgb += (gbm.predict(X_val, raw_score=True) - gbm.predict(X_val_null, raw_score=True)) / 2.0
        dt_lgb += (gbm.predict(X_tst, raw_score=True) - gbm.predict(X_tst_null, raw_score=True)) / 2.0
        del gbm
    dv_lgb = np.where(act_v, dv_lgb, 0.0)
    dt_lgb = np.where(act_t, dt_lgb, 0.0)
    np.save(args.out / "val_LG_LGB_BCE.npy", dv_lgb.astype(np.float32))
    np.save(args.out / "test_LG_LGB_BCE.npy", dt_lgb.astype(np.float32))
    print(f"[LG] LGB_BCE done in {(time.time()-t2):.1f}s", flush=True)
    eval_lg("LG_LGB_BCE", dv_lgb, dt_lgb, alpha=0.50)
    eval_lg("LG_LGB_BCE", dv_lgb, dt_lgb, alpha=1.00)
    del ltr, X_bce, y_bce, w_bce, oof_a_bce
    malloc_trim()

    # 4c. Family 3: CatBoost QuerySoftMax oblivious depth=6 on intact positive feeds (2 seeds!)
    t3 = time.time()
    _, grp_st, grp_cnt = np.unique(fid_cb, return_index=True, return_counts=True)
    grp_pos = np.add.reduceat(y_cb, grp_st)
    ok_g = (grp_pos > 0) & (grp_cnt >= 2)
    sel_mask = np.repeat(ok_g, grp_cnt)
    sel_idx = np.flatnonzero(sel_mask)
    if len(sel_idx) > 4_000_000:
        ok_ids = np.flatnonzero(ok_g)
        cs = np.cumsum(grp_cnt[ok_ids])
        n_g = int(np.searchsorted(cs, 4_000_000))
        km = np.zeros(len(ok_g), dtype=bool)
        km[ok_ids[:n_g]] = True
        sel_idx = np.flatnonzero(np.repeat(km, grp_cnt))
    cb_tr_pool = Pool(data=X_cb[sel_idx], label=y_cb[sel_idx], group_id=fid_cb[sel_idx], baseline=oof_a_cb[sel_idx])
    del X_cb, y_cb, fid_cb, oof_a_cb
    malloc_trim()
    dv_cb = np.zeros(len(y_v), dtype=np.float64)
    dt_cb = np.zeros(len(X_tst), dtype=np.float64)
    for sd in (36301, 36302):
        cb = CatBoostRanker(
            loss_function="QuerySoftMax", iterations=900, learning_rate=0.055,
            depth=6, l2_leaf_reg=35.0, rsm=0.50, border_count=64,
            thread_count=args.threads, random_seed=sd, verbose=0,
        )
        cb.fit(cb_tr_pool)
        dv_cb += (cb.predict(X_val) - cb.predict(X_val_null)) / 2.0
        dt_cb += (cb.predict(X_tst) - cb.predict(X_tst_null)) / 2.0
        del cb
    dv_cb = np.where(act_v, dv_cb, 0.0)
    dt_cb = np.where(act_t, dt_cb, 0.0)
    np.save(args.out / "val_LG_CB_QSM_d6.npy", dv_cb.astype(np.float32))
    np.save(args.out / "test_LG_CB_QSM_d6.npy", dt_cb.astype(np.float32))
    print(f"[LG] CB_QSM_d6 done in {(time.time()-t3):.1f}s", flush=True)
    eval_lg("LG_CB_QSM_d6", dv_cb, dt_cb, alpha=0.50)
    eval_lg("LG_CB_QSM_d6", dv_cb, dt_cb, alpha=1.00)

    # 5. Clean 3-Family Ensemble (equal blend of XGB + LGB + CB_QSM)
    dv_ens = (dv_xgb + dv_lgb + dv_cb) / 3.0
    dt_ens = (dt_xgb + dt_lgb + dt_cb) / 3.0
    np.save(args.out / "val_LG_ENS3.npy", dv_ens.astype(np.float32))
    np.save(args.out / "test_LG_ENS3.npy", dt_ens.astype(np.float32))
    print("\n=== 3-FAMILY LIVE-GRAPH ENSEMBLE (ZERO VAL LABELS!) ON TOP OF EXACT v049 ===", flush=True)
    for a in (0.35, 0.50, 0.70, 0.85, 1.00):
        eval_lg("LG_ENS3", dv_ens, dt_ens, alpha=a)
    print(f"\n[LG] All 3 families trained & saved to {args.out} in {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
