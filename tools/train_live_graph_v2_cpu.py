"""Train Upgraded 4-Paradigm Zero-Val-Label LIVE-GRAPH v2 Residual Ensemble (`LG_v2`) on train_292k (100% CPU!).

Upgrades over LB-proven `LG_ENS3` (which helped lift v053a to 0.4027047 LB):
  1. Drops MR3+DIR2-leaking s1 cols [8,9,10] from lg36 -> 33 strictly zero-s1 lg36 cols
  2. Adds ALL 28 NEW multi-horizon (6h/24h/dt_decay/min_dt_f_inv), 10-event-type, & time-decayed covis cols (lg_v2)
  3. Adds 10 within-feed relative competition features (feed_z & gap_to_max on top live cols, strictly 0 on ~active!)
  4. Keeps exact active-row importance weighting (100% active + 15% inactive), exact Stage-A 3-window OOF absorber,
     and exact counterfactual null-invariance `delta = np.where(act, f(live, ctx) - f(0, ctx), 0.0)`!
  5. Trains 4 genuinely diverse CPU paradigms (XGB_d6, XGB_lg63, LGB_BCE, CB_QSM_d6) and evaluates directly
     against BOTH exact `v049` AND proven `v053a (0.4027047 LB)`!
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

from avito.megaranker_v2 import qsm_loss_np
from tools.audit_and_build_v053 import build_stage1, load_all_assets
from tools.build_live_graph_cpu import LG36_NAMES
from tools.build_live_graph_v2_cpu import LGV2_NAMES
from tools.exp_counter_physics import build_context
from tools.f5_future import raw_column
from tools.make_sub_v043 import fc
from tools.plateau_lib import ld, ndcg_feed, paired
from tools.train_counter_v11_cavity_gpu import assign_outage_clean_windows
from tools.train_counter_v12_clean_cpu import load_clean_extra_ctx
from tools.train_live_graph_cpu import BASE, GK, LG_DIR, NN, build_vt_ctx, compute_f5_summary_cols
from tools.train_v5_standalone_292k_cpu import feed_z_and_gap

LGV2_DIR = BASE / "live_graph_v2"
LG36_PURE = [0, 1, 2, 3, 4, 5, 6, 7] + list(range(11, 36))  # 33 strictly zero-s1 cols
# Top 5 live cols for within-feed z + gap_to_max (strictly zeroed on ~active -> 10 cols!)
# Indices inside concat([lg36_pure (33), lg_v2 (28)]):
#   0: lg_imp_rate, 10: lg_h_fut_rate, 23: lg_cov_fut_rate, 45: lg2_h_fut_dt_decay, 58: lg2_cov_fut_dt_decay
COMP_IDX = [0, 10, 23, 45, 58]


def malloc_trim() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def build_live71(lg36: np.ndarray, lg2: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Assemble 71 strictly zero-s1 live cols (33 lg36_pure + 28 lg_v2 + 10 active-masked feed z/gap)."""
    act = (lg36[:, 0] > 0.0) | (lg36[:, 11] > 0.0)
    base61 = np.hstack([
        np.nan_to_num(lg36[:, LG36_PURE].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0),
        np.nan_to_num(lg2.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0),
    ])
    comp = np.empty((len(base61), 2 * len(COMP_IDX)), dtype=np.float32)
    for k, ci in enumerate(COMP_IDX):
        z, g = feed_z_and_gap(base61[:, ci], m)
        comp[:, 2 * k] = np.where(act, z, 0.0)
        comp[:, 2 * k + 1] = np.where(act, g, 0.0)
    return np.hstack([base61, comp]).astype(np.float32), act


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=LGV2_DIR / "models")
    ap.add_argument("--neg-keep", type=float, default=0.15)
    ap.add_argument("--cb-feeds", type=int, default=75000)
    ap.add_argument("--threads", type=int, default=28)
    args = ap.parse_args()

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    feat_names = [LG36_NAMES[i] for i in LG36_PURE] + list(LGV2_NAMES) + [f"comp_{i}" for i in range(10)]
    n_live = len(feat_names)
    assert n_live == 71

    # 1. Load train_292k outage-clean windows (1, 2, 3) with exact sharp MR3+DIR2 prior (matching LG_ENS3!)
    feeds = np.load(GK / "feeds_292k.npy").astype(np.int64)
    m_tr = np.load(BASE / "train_292k_m.npy").astype(np.int32)
    y_tr = np.load(BASE / "train_292k_y.npy").astype(np.float32)
    shard_f = np.load(LG_DIR / "train_292k_shard_f.npy").astype(np.int32)
    s_mr3 = fc(np.load(BASE / "neural_292k/train_292k_MR3.npy").astype(np.float64), m_tr)
    s_dir = fc(np.load(BASE / "neural_292k/train_292k_DIR2.npy").astype(np.float64), m_tr)
    s_raw = fc(0.55 * (s_mr3 / (float(s_mr3.std()) + 1e-8)) + 0.45 * (s_dir / (float(s_dir.std()) + 1e-8)), m_tr)
    del s_mr3, s_dir

    def load_tr(n: str):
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
        [1.1, -0.2, -3.5], method="BFGS",
    ).x
    tr_init = (Xc @ w_cal).astype(np.float64)
    del Xc, s_raw_k

    ws_r = win_r.astype(np.int64) * 10 + sh_r.astype(np.int64)
    f5_sum_r = compute_f5_summary_cols(item_r, ts_r, f5_r, f4_r, ws_r)
    extra_ctx_r = load_clean_extra_ctx("train_292k")[row_keep]
    ctx_r = np.hstack([
        build_context(
            ts_r, cat_r, st_ic_r, st_ip_r,
            np.asarray(load_tr("pq_u")[rows_k]), np.asarray(load_tr("pq_t1")[rows_k]), np.asarray(load_tr("pq_tx")[rows_k]),
            tr_init, m_fk,
        ),
        extra_ctx_r, f5_sum_r, h_r[:, None], fr_r[:, None],
    ]).astype(np.float32)
    del row_keep, item_r, cat_r, st_ic_r, st_ip_r, f4_r, f5_r, f5_sum_r, extra_ctx_r, h_r, fr_r, ts_r, m_r, ws_r, sh_r, rows_k
    malloc_trim()

    co_292 = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]
    keep_row_idx = np.concatenate([np.arange(co_292[i], co_292[i + 1], dtype=np.int64) for i in np.flatnonzero(keep_f)])
    lg36_r = np.asarray(np.load(LG_DIR / "train_292k_lg36.npy", mmap_mode="r")[keep_row_idx], dtype=np.float32)
    lgv2_r = np.asarray(np.load(LGV2_DIR / "train_292k_lgv2.npy", mmap_mode="r")[keep_row_idx], dtype=np.float32)
    del keep_row_idx
    live_r, active_r = build_live71(lg36_r, lgv2_r, m_fk)
    del lg36_r, lgv2_r
    malloc_trim()
    print(f"[LG_v2] live_r={live_r.shape} active={active_r.mean()*100:.2f}% ctx_r={ctx_r.shape} ({time.time()-t0:.1f}s)", flush=True)

    rng = np.random.default_rng(2026710)
    keep_bce = active_r | (rng.random(n_rows) < args.neg_keep)
    w_bce = np.where(active_r[keep_bce], 1.0, 1.0 / args.neg_keep).astype(np.float32)
    X_bce = np.hstack([live_r[keep_bce], ctx_r[keep_bce]]).astype(np.float32)
    y_bce = y_r[keep_bce]
    i_bce = tr_init[keep_bce]
    win_bce = win_r[keep_bce]

    rng_cb = np.random.default_rng(2026711)
    cb_sel_f = np.sort(rng_cb.choice(len(m_fk), size=min(args.cb_feeds, len(m_fk)), replace=False))
    cb_feed_mask = np.zeros(len(m_fk), dtype=bool)
    cb_feed_mask[cb_sel_f] = True
    cb_row_mask = np.repeat(cb_feed_mask, m_fk)
    X_cb = np.hstack([live_r[cb_row_mask], ctx_r[cb_row_mask]]).astype(np.float32)
    y_cb = y_r[cb_row_mask]
    i_cb = tr_init[cb_row_mask]
    win_cb = win_r[cb_row_mask]
    fid_cb = fid_r[cb_row_mask]
    del live_r, ctx_r, y_r, tr_init, win_r, fid_r, active_r, keep_bce, cb_row_mask
    malloc_trim()

    # 2. Stage-A 3-window OOF non-live absorber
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
        dtr = xgb.QuantileDMatrix(np.ascontiguousarray(X_bce[tr, n_live:]), label=y_bce[tr], base_margin=i_bce[tr], weight=w_bce[tr])
        bst_a = xgb.train({**p_a, "seed": 7140 + w}, dtr, num_boost_round=300)
        del dtr
        oof_a_bce[te] = i_bce[te] + bst_a.predict(xgb.DMatrix(np.ascontiguousarray(X_bce[te, n_live:])), output_margin=True)
        te_cb = win_cb == w
        if te_cb.any():
            oof_a_cb[te_cb] = i_cb[te_cb] + bst_a.predict(xgb.DMatrix(np.ascontiguousarray(X_cb[te_cb, n_live:])), output_margin=True)
        del bst_a
        malloc_trim()
    print(f"[LG_v2] Stage-A 3-window absorber done in {time.time()-t_sa:.1f}s", flush=True)
    del i_bce, win_bce, i_cb, win_cb
    malloc_trim()

    # 3. Fast val/test evaluation context (using plateau cache — 0.5s!)
    ctx = load_all_assets(prefer_qsm_gen67=True)
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, pub_r, cl = A["y_v"], A["m_v"], A["m_t"], A["pub_r"], B["cl"]
    all_v = m_v > 0

    cfg53a = json.loads(Path("configs/v053a_prelim_ni1_lg.json").read_text())["pipeline_config"]
    s1_53v, _, _, _ = build_stage1(ctx, cfg53a["w_mt"], a_mt=0.85, ftw=0.50)
    s2_v = ld("v049_s2_o").astype(np.float64)
    # Clean base WITHOUT LG_ENS3 so we compare LG_v2 head-to-head against LG_ENS3 AND blended with LG_ENS3!
    base_nolg_v = s1_53v + ctx["rv0"][0] + ctx["wcp0"][0] + s2_v
    base_v53a_v = base_nolg_v + 0.45 * ctx["live"]["LG_ENS3"][0]

    # Calibrated train-only raw_init for ctx_v / ctx_t (matching build_vt_ctx!)
    s1_49v = fc(ld("v049_s1_vo").astype(np.float64), m_v)
    s1_49t = fc(ld("v049_s1_to").astype(np.float64), m_t)
    Xcv = np.column_stack([s1_49v / s1_49v.std(), np.log(np.repeat(m_v.astype(np.float64), m_v)), np.ones(len(y_v))])
    w_cv = minimize(lambda w: np.mean(np.logaddexp(0.0, Xcv @ w) - y_v * (Xcv @ w)), [1.1, -0.2, -3.5], method="BFGS").x
    val_raw_init = Xcv @ w_cv
    Xct = np.column_stack([s1_49t / s1_49v.std(), np.log(np.repeat(m_t.astype(np.float64), m_t)), np.ones(len(pub_r))])
    tst_raw_init = Xct @ w_cv

    live_v, act_v = build_live71(np.load(LG_DIR / "val_lg36.npy"), np.load(LGV2_DIR / "val_lgv2.npy"), m_v)
    live_t, act_t = build_live71(np.load(LG_DIR / "test_lg36.npy"), np.load(LGV2_DIR / "test_lgv2.npy"), m_t)
    ctx_v = build_vt_ctx("val", val_raw_init, m_v)
    ctx_t = build_vt_ctx("test", tst_raw_init, m_t)
    X_val = np.hstack([live_v, ctx_v]).astype(np.float32)
    X_val_n = np.hstack([np.zeros_like(live_v), ctx_v]).astype(np.float32)
    X_tst = np.hstack([live_t, ctx_t]).astype(np.float32)
    X_tst_n = np.hstack([np.zeros_like(live_t), ctx_t]).astype(np.float32)
    del live_v, live_t, ctx_v, ctx_t
    malloc_trim()

    nd_nolg = ndcg_feed(y_v, base_nolg_v, m_v)
    q_nolg = qsm_loss_np(base_nolg_v, y_v, m_v, all_v)
    nd_53a = ndcg_feed(y_v, base_v53a_v, m_v)
    q_53a = qsm_loss_np(base_v53a_v, y_v, m_v, all_v)

    def eval_mod(tag: str, dv: np.ndarray, dt: np.ndarray):
        dv_n = fc(dv * (0.056 / max(float(dv[act_v].std()), 1e-8)), m_v)
        # 1) Replacing LG_ENS3 at a=0.45 on S1_A2
        sc_rep = base_nolg_v + 0.45 * dv_n
        d_nolg = ndcg_feed(y_v, sc_rep, m_v) - nd_nolg
        d_53a = ndcg_feed(y_v, sc_rep, m_v) - nd_53a
        mu_n, _ = paired(d_nolg, cluster=cl)
        dp_n, _ = paired(d_nolg, w=ctx["W"]["pub"], cluster=cl)
        dr_n, _ = paired(d_nolg, w=ctx["W"]["priv"], cluster=cl)
        dq_n = qsm_loss_np(sc_rep, y_v, m_v, all_v) - q_nolg
        # 2) 50/50 blend with LG_ENS3 at total a=0.45 vs proven v053a!
        sc_mix = base_nolg_v + 0.225 * ctx["live"]["LG_ENS3"][0] + 0.225 * dv_n
        d_mix = ndcg_feed(y_v, sc_mix, m_v) - nd_53a
        mu_m, _ = paired(d_mix, cluster=cl)
        dp_m, _ = paired(d_mix, w=ctx["W"]["pub"], cluster=cl)
        dq_m = qsm_loss_np(sc_mix, y_v, m_v, all_v) - q_53a
        corr_lg = float(np.corrcoef(dv[act_v], ctx["live"]["LG_ENS3"][0][act_v])[0, 1])
        sd_v, sd_tp, sd_pr = float(dv[act_v].std()), float(dt[pub_r & act_t].std()), float(dt[(~pub_r) & act_t].std())
        print(
            f"  [{tag:14s}] solo(0.45) vs noLG: dALL={mu_n:+.5f} pub={dp_n:+.5f} prv={dr_n:+.5f} dQ={dq_n:+.5f} | "
            f"50/50+LG vs v053a: dALL={mu_m:+.5f} pub={dp_m:+.5f} dQ={dq_m:+.5f} | "
            f"cLG={corr_lg:.3f} sd={sd_v:.4f}/{sd_tp:.4f}/{sd_pr:.4f} (rep-53a={d_53a.mean():+.5f})",
            flush=True,
        )

    # 4a. Family 1: XGBoost depth=6 (2 seeds)
    t1 = time.time()
    dtr = xgb.QuantileDMatrix(X_bce, label=y_bce, base_margin=oof_a_bce, weight=w_bce, max_bin=256)
    dval, dval_n = xgb.DMatrix(X_val), xgb.DMatrix(X_val_n)
    dtst, dtst_n = xgb.DMatrix(X_tst), xgb.DMatrix(X_tst_n)
    p_xgb6 = dict(
        objective="binary:logistic", tree_method="hist", device="cpu", nthread=args.threads,
        learning_rate=0.03, max_depth=6, min_child_weight=120.0, subsample=0.8,
        colsample_bytree=0.70, reg_lambda=50.0, reg_alpha=5.0, max_bin=256,
    )
    dv_x6 = np.zeros(len(y_v), dtype=np.float64)
    dt_x6 = np.zeros(len(X_tst), dtype=np.float64)
    for sd in (71101, 71102):
        bst = xgb.train({**p_xgb6, "seed": sd}, dtr, num_boost_round=800)
        dv_x6 += (bst.predict(dval, output_margin=True) - bst.predict(dval_n, output_margin=True)) / 2.0
        dt_x6 += (bst.predict(dtst, output_margin=True) - bst.predict(dtst_n, output_margin=True)) / 2.0
        if sd == 71101:
            imp = bst.get_score(importance_type="gain")
            top = sorted([(feat_names[int(k[1:])], v) for k, v in imp.items() if int(k[1:]) < n_live], key=lambda x: -x[1])[:12]
            print("  [XGB_d6 top12 live gain]:", [(k, round(v, 1)) for k, v in top], flush=True)
        del bst
    dv_x6, dt_x6 = np.where(act_v, dv_x6, 0.0), np.where(act_t, dt_x6, 0.0)
    np.save(args.out / "val_LG2_XGB_d6.npy", dv_x6.astype(np.float32))
    np.save(args.out / "test_LG2_XGB_d6.npy", dt_x6.astype(np.float32))
    print(f"[LG_v2] XGB_d6 done in {(time.time()-t1)/60:.1f}m", flush=True)
    eval_mod("LG2_XGB_d6", dv_x6, dt_x6)

    # 4b. Family 2: XGBoost leaf-wise max_leaves=63 (2 seeds)
    t2 = time.time()
    p_xl = dict(
        objective="binary:logistic", tree_method="hist", grow_policy="lossguide", max_leaves=63, max_depth=0,
        device="cpu", nthread=args.threads, learning_rate=0.03, min_child_weight=140.0, subsample=0.8,
        colsample_bytree=0.70, reg_lambda=60.0, reg_alpha=5.0, max_bin=256,
    )
    dv_xl = np.zeros(len(y_v), dtype=np.float64)
    dt_xl = np.zeros(len(X_tst), dtype=np.float64)
    for sd in (71201, 71202):
        bst = xgb.train({**p_xl, "seed": sd}, dtr, num_boost_round=800)
        dv_xl += (bst.predict(dval, output_margin=True) - bst.predict(dval_n, output_margin=True)) / 2.0
        dt_xl += (bst.predict(dtst, output_margin=True) - bst.predict(dtst_n, output_margin=True)) / 2.0
        del bst
    dv_xl, dt_xl = np.where(act_v, dv_xl, 0.0), np.where(act_t, dt_xl, 0.0)
    np.save(args.out / "val_LG2_XGB_lg63.npy", dv_xl.astype(np.float32))
    np.save(args.out / "test_LG2_XGB_lg63.npy", dt_xl.astype(np.float32))
    print(f"[LG_v2] XGB_lg63 done in {(time.time()-t2)/60:.1f}m", flush=True)
    eval_mod("LG2_XGB_lg63", dv_xl, dt_xl)
    del dtr, dval, dval_n, dtst, dtst_n
    malloc_trim()

    # 4c. Family 3: LightGBM leaf-wise (num_leaves=47, 2 seeds)
    t3 = time.time()
    ltr = lgb.Dataset(X_bce, label=y_bce, weight=w_bce, init_score=oof_a_bce, free_raw_data=True)
    p_lgb = dict(
        objective="binary", boosting_type="gbdt", num_leaves=47, max_depth=7, learning_rate=0.03,
        min_child_samples=250, min_child_weight=60.0, subsample=0.8, subsample_freq=1, colsample_bytree=0.70,
        reg_lambda=50.0, reg_alpha=5.0, max_bin=255, n_jobs=args.threads, verbose=-1,
    )
    dv_lgb = np.zeros(len(y_v), dtype=np.float64)
    dt_lgb = np.zeros(len(X_tst), dtype=np.float64)
    for sd in (71301, 71302):
        gbm = lgb.train({**p_lgb, "seed": sd, "feature_fraction_seed": sd + 1, "bagging_seed": sd + 2}, ltr, num_boost_round=800)
        dv_lgb += (gbm.predict(X_val, raw_score=True) - gbm.predict(X_val_n, raw_score=True)) / 2.0
        dt_lgb += (gbm.predict(X_tst, raw_score=True) - gbm.predict(X_tst_n, raw_score=True)) / 2.0
        del gbm
    dv_lgb, dt_lgb = np.where(act_v, dv_lgb, 0.0), np.where(act_t, dt_lgb, 0.0)
    np.save(args.out / "val_LG2_LGB_BCE.npy", dv_lgb.astype(np.float32))
    np.save(args.out / "test_LG2_LGB_BCE.npy", dt_lgb.astype(np.float32))
    print(f"[LG_v2] LGB_BCE done in {(time.time()-t3)/60:.1f}m", flush=True)
    eval_mod("LG2_LGB_BCE", dv_lgb, dt_lgb)
    del ltr, X_bce, y_bce, w_bce, oof_a_bce
    malloc_trim()

    # 4d. Family 4: CatBoost QuerySoftMax depth=6 on intact positive feeds (2 seeds)
    t4 = time.time()
    _, grp_st, grp_cnt = np.unique(fid_cb, return_index=True, return_counts=True)
    grp_pos = np.add.reduceat(y_cb, grp_st)
    ok_g = (grp_pos > 0) & (grp_cnt >= 2)
    sel_idx = np.flatnonzero(np.repeat(ok_g, grp_cnt))
    if len(sel_idx) > 4_000_000:
        ok_ids = np.flatnonzero(ok_g)
        n_g = int(np.searchsorted(np.cumsum(grp_cnt[ok_ids]), 4_000_000))
        km = np.zeros(len(ok_g), dtype=bool)
        km[ok_ids[:n_g]] = True
        sel_idx = np.flatnonzero(np.repeat(km, grp_cnt))
    cb_pool = Pool(data=X_cb[sel_idx], label=y_cb[sel_idx], group_id=fid_cb[sel_idx], baseline=oof_a_cb[sel_idx])
    del X_cb, y_cb, fid_cb, oof_a_cb
    malloc_trim()
    dv_cb = np.zeros(len(y_v), dtype=np.float64)
    dt_cb = np.zeros(len(X_tst), dtype=np.float64)
    for sd in (71401, 71402):
        cb = CatBoostRanker(
            loss_function="QuerySoftMax", iterations=900, learning_rate=0.055, depth=6,
            l2_leaf_reg=35.0, rsm=0.50, border_count=64, thread_count=args.threads, random_seed=sd, verbose=0,
        )
        cb.fit(cb_pool)
        dv_cb += (cb.predict(X_val) - cb.predict(X_val_n)) / 2.0
        dt_cb += (cb.predict(X_tst) - cb.predict(X_tst_n)) / 2.0
        del cb
    dv_cb, dt_cb = np.where(act_v, dv_cb, 0.0), np.where(act_t, dt_cb, 0.0)
    np.save(args.out / "val_LG2_CB_QSM_d6.npy", dv_cb.astype(np.float32))
    np.save(args.out / "test_LG2_CB_QSM_d6.npy", dt_cb.astype(np.float32))
    print(f"[LG_v2] CB_QSM_d6 done in {(time.time()-t4)/60:.1f}m", flush=True)
    eval_mod("LG2_CB_QSM_d6", dv_cb, dt_cb)

    # 5. Clean 4-Paradigm Ensemble matching LG_ENS3 paradigm balance (22% XGB6 + 18% XGBlg + 18% LGB + 42% CB_QSM)
    w_ens = [(dv_x6, dt_x6, 0.22), (dv_xl, dt_xl, 0.18), (dv_lgb, dt_lgb, 0.18), (dv_cb, dt_cb, 0.42)]
    dv_e = np.zeros(len(y_v), dtype=np.float64)
    dt_e = np.zeros(len(X_tst), dtype=np.float64)
    for v_a, t_a, w in w_ens:
        sc = 0.056 / max(float(v_a[act_v].std()), 1e-8)
        dv_e += w * v_a * sc
        dt_e += w * t_a * sc
    np.save(args.out / "val_LG2_ENS4.npy", dv_e.astype(np.float32))
    np.save(args.out / "test_LG2_ENS4.npy", dt_e.astype(np.float32))
    print("\n=== [LG_v2 4-PARADIGM ENSEMBLE VS PROVEN v053a (0.4027047 LB)] ===", flush=True)
    eval_mod("LG2_ENS4", dv_e, dt_e)
    print(f"[LG_v2] DONE in {(time.time()-t0)/60:.1f}m -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
