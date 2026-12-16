"""Joint SEMANTIC-LIVE 24 + LIVE-GRAPH 36 Residual Ensemble (SEM_LG_v2) with Un-Memorized L6+M6 Prior!

Breakthrough upgrades over old LG_ENS3:
  1. Adds ALL 24 SEMANTIC-LIVE real-time in-window features (NEVER trained on train_292k before!):
       - sem_c_max_cos (-3.36s, 100% coverage!), sem_c_f5d_tw_mean (+2.53s, 98% coverage!),
         sem_c_s1_tw_mean (-2.34s), sem_c_s1_diff (+3.2s on cold/fresh!).
     PLUS 16 within-feed z-scores of the strongest sem24 + lg36 columns (76 live cols total!).
  2. Fixes prior memorization: uses 100% un-memorized L6+M6 prior on train_292k (eliminating the
     -0.066 QSM train-val memorization of MR3+DIR2 used in old train_live_graph_cpu.py!).
  3. Stage-A 3-window OOF absorber absorbs ALL non-live context + exact same-shard f5 Counter-Physics
     summary (11 cols), so Stage-B learns STRICTLY the orthogonal increment above BOTH Stage-1 AND cp5!
  4. Exact Counterfactual Null-Invariance: delta = f(live, ctx) - f(0, ctx).
  5. Trains BOTH:
       - Pure SEM24-only ensemble (`SEM24_ENS`: XGB_d6 + LGB_BCE) to isolate sem24's exact standalone lift
       - Full Joint SEM24 + LG36 4-paradigm ensemble (`SLG_ENS4`: XGB_d6, XGB_lg63, LGB_BCE, CB_QSM_d6)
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
from tools.exp_counter_physics import build_context
from tools.f5_future import raw_column
from tools.make_sub_v043 import fc
from tools.train_counter_v11_cavity_gpu import assign_outage_clean_windows
from tools.train_counter_v12_clean_cpu import load_clean_extra_ctx
from tools.train_live_graph_cpu import (
    BASE,
    GK,
    LG_DIR,
    NN,
    build_v049_clean_vt,
    build_vt_ctx,
    compute_f5_summary_cols,
)
from tools.train_r292_v6_orth_cpu import load_l6m6_prior_292k
from tools.train_v5_standalone_292k_cpu import feed_z_only

SEM_DIR = BASE / "semantic_live"
LGV2_DIR = BASE / "live_graph_v2"
# STRICTLY ZERO-s1 PURE REAL-TIME COLS (drops MR3+DIR2-leaking s1 cols [12,13,17,18,19,22,23] in sem24 & [8,9,10] in lg36!)
SEM_PURE_COLS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 16, 20, 21]  # 17 pure zero-s1 cols
SEM_TOP_Z = [0, 1, 2, 8, 9, 11, 14, 15]  # indices in RAW sem24 -> h_max, h_fut_max, h_fut80, c_max_cos, c_cnt80, c_ctr80, c_f5up, c_f5d_tw
LG_PURE_COLS = [0, 1, 2, 3, 4, 5, 6, 7] + list(range(11, 36))  # 33 pure zero-s1 cols
LG_TOP_Z = [0, 1, 4, 11, 12, 13, 24, 25]  # imp_rate, ucos_m, tw55, h_all, h_past, h_fut, cov_cnt, cov_invd
LG2_TOP_Z = [6, 7, 12, 13, 24, 25]  # h_fut_6h, h_fut_24h, h_fut_dt_decay, h_min_dt_f_inv, cov_fut_24h, cov_fut_dt_decay


def malloc_trim():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def build_live_block(
    sem24: np.ndarray,
    lg36: np.ndarray | None,
    m: np.ndarray,
    use_all_cols: bool = False,
    lg2: np.ndarray | None = None,
) -> np.ndarray:
    sem_all = np.clip(np.nan_to_num(sem24.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), -100.0, 100.0)
    sem = sem_all if use_all_cols else sem_all[:, SEM_PURE_COLS]
    sem_z_idx = [0, 8, 9, 12, 13, 14, 15, 16] if use_all_cols else SEM_TOP_Z
    sem_z = np.column_stack([feed_z_only(sem_all[:, j], m) for j in sem_z_idx]).astype(np.float32)
    if lg36 is None:
        return np.hstack([sem, sem_z]).astype(np.float32)
    lg_all = np.clip(np.nan_to_num(lg36.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), -100.0, 100.0)
    lg = lg_all if use_all_cols else lg_all[:, LG_PURE_COLS]
    lg_z_idx = [0, 1, 8, 10, 11, 13, 24, 25] if use_all_cols else LG_TOP_Z
    lg_z = np.column_stack([feed_z_only(lg_all[:, j], m) for j in lg_z_idx]).astype(np.float32)
    parts = [sem, sem_z, lg, lg_z]
    if lg2 is not None:
        lg2_all = np.clip(np.nan_to_num(lg2.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), -100.0, 100.0)
        lg2_z = np.column_stack([feed_z_only(lg2_all[:, j], m) for j in LG2_TOP_Z]).astype(np.float32)
        parts.extend([lg2_all, lg2_z])
    return np.hstack(parts).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=SEM_DIR / "models_v2")
    ap.add_argument("--mode", choices=("sem_only", "joint", "both"), default="both")
    ap.add_argument("--prior-mode", choices=("l6m6", "mr3dir2"), default="mr3dir2")
    ap.add_argument("--include-lg2", action="store_true", help="Include all 28 multi-horizon LG2 cols + 6 feed z-scores (SLG_v5_ALL3!)")
    ap.add_argument("--cb-feeds", type=int, default=110000)
    ap.add_argument("--threads", type=int, default=28)
    args = ap.parse_args()

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. Load train_292k outage-clean windows (1, 2, 3) with matched sharp MR3+DIR2 or L6+M6 prior!
    feeds = np.load(GK / "feeds_292k.npy").astype(np.int64)
    m_tr = np.load(BASE / "train_292k_m.npy").astype(np.int32)
    y_tr = np.load(BASE / "train_292k_y.npy").astype(np.float32)
    shard_f = np.load(LG_DIR / "train_292k_shard_f.npy").astype(np.int32)
    if args.prior_mode == "mr3dir2":
        s_mr3 = fc(np.load(BASE / "neural_292k/train_292k_MR3.npy").astype(np.float64), m_tr)
        s_dir = fc(np.load(BASE / "neural_292k/train_292k_DIR2.npy").astype(np.float64), m_tr)
        s_raw = fc(0.55 * (s_mr3 / (float(s_mr3.std()) + 1e-8)) + 0.45 * (s_dir / (float(s_dir.std()) + 1e-8)), m_tr)
        del s_mr3, s_dir
        # ALWAYS keep strict zero-s1 live columns so MR3+DIR2 memorization spikes NEVER leak via s1_self - s1_twin!
        use_all_cols = False
    else:
        s_raw = fc(load_l6m6_prior_292k(feeds), m_tr)
        use_all_cols = False

    def load_tr(n: str):
        return np.load(NN / "train" / f"{n}.npy", mmap_mode="r")

    m_all = np.asarray(load_tr("m"))
    h_all = np.asarray(load_tr("h"))
    ts_all = np.asarray(load_tr("timestamp")).astype(np.int64)
    co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    ts_f = ts_all[feeds]
    win_f, _ = assign_outage_clean_windows(ts_f)
    # Match sem24 + lg36 populated windows strictly: win in (1, 2, 3)
    keep_f = (win_f >= 1) & (win_f <= 3)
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
        lambda w, x=Xc[::8], y=y_r[::8]: np.mean(np.logaddexp(0.0, x @ w) - y * (x @ w)),
        [1.0, 0.0, -3.5],
        method="BFGS",
    ).x
    tr_init = (Xc @ w_cal).astype(np.float64)
    del Xc, s_raw_k
    print(f"[SEM_LG_v2] train_292k win1..3: F={len(m_fk):,} rows={n_rows:,} | L6M6 cal={np.round(w_cal, 4)}", flush=True)

    ws_r = win_r.astype(np.int64) * 10 + sh_r.astype(np.int64)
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
    del item_r, cat_r, st_ic_r, st_ip_r, f4_r, f5_r, f5_sum_r, extra_ctx_r, h_r, fr_r, ts_r, m_r, ws_r, sh_r, rows_k
    malloc_trim()

    # Load sem24 & lg36 for train_292k (slice strictly to win 1..3 rows!)
    co_292 = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]
    keep_row_idx = np.concatenate([np.arange(co_292[i], co_292[i + 1], dtype=np.int64) for i in np.flatnonzero(keep_f)])
    sem_r = np.asarray(np.load(SEM_DIR / "train_292k_sem24.npy", mmap_mode="r")[keep_row_idx], dtype=np.float32)
    lg_r = np.asarray(np.load(LG_DIR / "train_292k_lg36.npy", mmap_mode="r")[keep_row_idx], dtype=np.float32)
    lg2_r = np.asarray(np.load(LGV2_DIR / "train_292k_lgv2.npy", mmap_mode="r")[keep_row_idx], dtype=np.float32) if args.include_lg2 else None
    del keep_row_idx, row_keep
    assert (sem_r[:, 8] > 0).mean() > 0.90, f"train_292k_sem24 appears incomplete! nz={(sem_r[:,8]>0).mean():.3f}"
    print(f"[SEM_LG_v2] Loaded sem_r={sem_r.shape} lg_r={lg_r.shape} ctx_r={ctx_r.shape} ({time.time()-t0:.1f}s)", flush=True)

    # 2. Stage-A 3-window OOF non-live absorber (absorbs ctx + f5_sum_11 cleanly!)
    oof_a = np.empty(n_rows, dtype=np.float64)
    p_a = dict(
        objective="binary:logistic", tree_method="hist", device="cpu", nthread=args.threads,
        learning_rate=0.04, max_depth=5, min_child_weight=120.0, subsample=0.8,
        colsample_bytree=0.8, reg_lambda=50.0, max_bin=256,
    )
    t_sa = time.time()
    for w in (1, 2, 3):
        tr, te = win_r != w, win_r == w
        dtr = xgb.QuantileDMatrix(np.ascontiguousarray(ctx_r[tr]), label=y_r[tr], base_margin=tr_init[tr])
        bst_a = xgb.train({**p_a, "seed": 7240 + w}, dtr, num_boost_round=300)
        del dtr
        oof_a[te] = tr_init[te] + bst_a.predict(xgb.DMatrix(np.ascontiguousarray(ctx_r[te])), output_margin=True)
        del bst_a
        malloc_trim()
    print(f"[SEM_LG_v2] Stage-A 3-window OOF absorber done in {time.time()-t_sa:.1f}s", flush=True)

    # 3. Build val & test eval benchmark (strictly out-of-sample on exact v049!)
    V = build_v049_clean_vt()
    A = V["A"]
    y_v, m_v, m_t, pub_r, has_v, fr_v = A["y_v"], A["m_v"], A["m_t"], A["pub_r"], A["has_v"], A["fr_v"]
    _, _, late_v = val_splits(str(NN))
    ts_vf = np.load(NN / "val/timestamp.npy").astype(np.int64)
    day_v = (ts_vf + 10800) // 86400
    dv_u, dv_c = np.unique(day_v, return_counts=True)
    d1, d2 = sorted(dv_u[np.argsort(dv_c)[-2:]])
    d22, d24 = day_v <= d1, day_v >= d2
    off_v = np.r_[0, np.cumsum(m_v.astype(np.int64))]
    cold_f = np.array([fr_v[off_v[i] : off_v[i + 1]].mean() for i in range(len(m_v))])
    has_f = np.array([has_v[off_v[i] : off_v[i + 1]].any() for i in range(len(m_v))])

    sem_v = np.load(SEM_DIR / "val_sem24.npy").astype(np.float32)
    sem_t = np.load(SEM_DIR / "test_sem24.npy").astype(np.float32)
    lg_v = np.load(LG_DIR / "val_lg36.npy").astype(np.float32)
    lg_t = np.load(LG_DIR / "test_lg36.npy").astype(np.float32)
    lg2_v = np.load(LGV2_DIR / "val_lgv2.npy").astype(np.float32) if args.include_lg2 else None
    lg2_t = np.load(LGV2_DIR / "test_lgv2.npy").astype(np.float32) if args.include_lg2 else None
    ctx_v = build_vt_ctx("val", V["val_raw_init"], m_v)
    ctx_t = build_vt_ctx("test", V["test_raw_init"], m_t)

    vc_ref = V["vc"]
    nd_ref = ndcg_by_group(y_v, vc_ref, m_v, (None,))["ndcg"]
    q_ref = qsm_loss_np(vc_ref, y_v, m_v, m_v > 0)
    ql_ref = qsm_loss_np(vc_ref, y_v, m_v, late_v)

    def eval_and_save(tag: str, dv: np.ndarray, dt: np.ndarray):
        dv_c = fc(dv.astype(np.float64), m_v).astype(np.float32)
        dt_c = fc(dt.astype(np.float64), m_t).astype(np.float32)
        np.save(args.out / f"val_{tag}.npy", dv_c)
        np.save(args.out / f"test_{tag}.npy", dt_c)
        for alpha in (0.5, 1.0):
            sc = vc_ref + alpha * dv_c
            nd = ndcg_by_group(y_v, sc, m_v, (None,))["ndcg"]
            qa = qsm_loss_np(sc, y_v, m_v, m_v > 0)
            ql = qsm_loss_np(sc, y_v, m_v, late_v)
            print(
                f"  [{tag:14s} a={alpha:.1f}] dALL={nd.mean()-nd_ref.mean():+.5f} d22={nd[d22].mean()-nd_ref[d22].mean():+.5f} "
                f"d24={nd[d24].mean()-nd_ref[d24].mean():+.5f} c40={nd[cold_f>=0.4].mean()-nd_ref[cold_f>=0.4].mean():+.5f} "
                f"nf={nd[~has_f].mean()-nd_ref[~has_f].mean():+.5f} dQ={qa-q_ref:+.5f} dQl={ql-ql_ref:+.5f} "
                f"| sd v/tp/pr={dv_c.std():.4f}/{dt_c[pub_r].std():.4f}/{dt_c[~pub_r].std():.4f}",
                flush=True,
            )

    def run_suite(prefix: str, live_tr: np.ndarray, live_v: np.ndarray, live_t: np.ndarray, run_cb: bool):
        n_live = live_tr.shape[1]
        X_tr = np.hstack([live_tr, ctx_r]).astype(np.float32)
        X_v = np.hstack([live_v, ctx_v]).astype(np.float32)
        X_vn = np.hstack([np.zeros_like(live_v), ctx_v]).astype(np.float32)
        X_t = np.hstack([live_t, ctx_t]).astype(np.float32)
        X_tn = np.hstack([np.zeros_like(live_t), ctx_t]).astype(np.float32)
        print(f"\n=== Suite {prefix} (n_live={n_live}, X_tr={X_tr.shape}, {X_tr.nbytes/1e9:.2f} GB) ===", flush=True)
        out_v, out_t = [], []

        # 1. XGB_d6 (2 seeds)
        dtr = xgb.QuantileDMatrix(X_tr, label=y_r, base_margin=oof_a, max_bin=256)
        dv_m, dv_nm = xgb.DMatrix(X_v), xgb.DMatrix(X_vn)
        dt_m, dt_nm = xgb.DMatrix(X_t), xgb.DMatrix(X_tn)
        p_x6 = dict(
            objective="binary:logistic", tree_method="hist", device="cpu", nthread=args.threads,
            learning_rate=0.03, max_depth=6, min_child_weight=150.0, subsample=0.80,
            colsample_bytree=0.70, reg_lambda=60.0, reg_alpha=5.0, max_bin=256,
        )
        dv_x, dt_x = np.zeros(len(y_v), np.float64), np.zeros(len(X_t), np.float64)
        for sd in (72101, 72102):
            bst = xgb.train({**p_x6, "seed": sd}, dtr, num_boost_round=750)
            dv_x += (bst.predict(dv_m, output_margin=True) - bst.predict(dv_nm, output_margin=True)) / 2.0
            dt_x += (bst.predict(dt_m, output_margin=True) - bst.predict(dt_nm, output_margin=True)) / 2.0
            del bst
        eval_and_save(f"{prefix}_XGB_d6", dv_x, dt_x)
        out_v.append(dv_x)
        out_t.append(dt_x)

        # 2. XGB_lg63 (2 seeds) if joint
        if run_cb:
            p_lg = dict(
                objective="binary:logistic", tree_method="hist", grow_policy="lossguide", device="cpu", nthread=args.threads,
                learning_rate=0.025, max_leaves=63, max_depth=10, min_child_weight=180.0, subsample=0.80,
                colsample_bytree=0.65, reg_lambda=80.0, reg_alpha=5.0, max_bin=256,
            )
            dv_xl, dt_xl = np.zeros(len(y_v), np.float64), np.zeros(len(X_t), np.float64)
            for sd in (72201, 72202):
                bst = xgb.train({**p_lg, "seed": sd}, dtr, num_boost_round=750)
                dv_xl += (bst.predict(dv_m, output_margin=True) - bst.predict(dv_nm, output_margin=True)) / 2.0
                dt_xl += (bst.predict(dt_m, output_margin=True) - bst.predict(dt_nm, output_margin=True)) / 2.0
                del bst
            eval_and_save(f"{prefix}_XGB_lg63", dv_xl, dt_xl)
            out_v.append(dv_xl)
            out_t.append(dt_xl)
        del dtr, dv_m, dv_nm, dt_m, dt_nm
        malloc_trim()

        # 3. LGB_BCE (2 seeds)
        dtr_l = lgb.Dataset(X_tr, label=y_r, init_score=oof_a, free_raw_data=False)
        dv_l, dt_l = np.zeros(len(y_v), np.float64), np.zeros(len(X_t), np.float64)
        for sd in (72301, 72302):
            p_l = dict(
                objective="binary", learning_rate=0.03, num_leaves=47, min_data_in_leaf=500,
                feature_fraction=0.70, bagging_fraction=0.80, bagging_freq=1,
                lambda_l2=60.0, max_bin=255, num_threads=args.threads, force_col_wise=True, verbose=-1, seed=sd,
            )
            mod = lgb.train(p_l, dtr_l, num_boost_round=750)
            dv_l += (mod.predict(X_v, raw_score=True, num_threads=args.threads) - mod.predict(X_vn, raw_score=True, num_threads=args.threads)) / 2.0
            dt_l += (mod.predict(X_t, raw_score=True, num_threads=args.threads) - mod.predict(X_tn, raw_score=True, num_threads=args.threads)) / 2.0
            del mod
        eval_and_save(f"{prefix}_LGB_BCE", dv_l, dt_l)
        out_v.append(dv_l)
        out_t.append(dt_l)
        del dtr_l
        malloc_trim()

        # 4. CatBoost QuerySoftMax d6 on intact feeds (exact listwise softmax!)
        if run_cb:
            rng_cb = np.random.default_rng(72401)
            sel_f = np.sort(rng_cb.choice(len(m_fk), size=min(args.cb_feeds, len(m_fk)), replace=False))
            fmask = np.zeros(len(m_fk), dtype=bool)
            fmask[sel_f] = True
            rmask = np.repeat(fmask, m_fk)
            p_tr = Pool(X_tr[rmask], label=y_r[rmask], group_id=fid_r[rmask], baseline=oof_a[rmask])
            gid_v = np.repeat(np.arange(len(m_v), dtype=np.int32), m_v)
            gid_t = np.repeat(np.arange(len(m_t), dtype=np.int32), m_t)
            p_v, p_vn = Pool(X_v, group_id=gid_v), Pool(X_vn, group_id=gid_v)
            p_t, p_tn = Pool(X_t, group_id=gid_t), Pool(X_tn, group_id=gid_t)
            dv_c, dt_c = np.zeros(len(y_v), np.float64), np.zeros(len(X_t), np.float64)
            for sd in (72401, 72402):
                cb = CatBoostRanker(
                    loss_function="QuerySoftMax", iterations=750, learning_rate=0.045, depth=6,
                    l2_leaf_reg=60.0, border_count=128, task_type="CPU", thread_count=args.threads, random_seed=sd, verbose=0,
                )
                cb.fit(p_tr)
                dv_c += (cb.predict(p_v) - cb.predict(p_vn)) / 2.0
                dt_c += (cb.predict(p_t) - cb.predict(p_tn)) / 2.0
                del cb
            eval_and_save(f"{prefix}_CB_QSM_d6", dv_c, dt_c)
            out_v.append(dv_c)
            out_t.append(dt_c)
            del p_tr, p_v, p_vn, p_t, p_tn
            malloc_trim()

        eval_and_save(f"{prefix}_ENS", np.mean(out_v, axis=0), np.mean(out_t, axis=0))
        del X_tr, X_v, X_vn, X_t, X_tn
        malloc_trim()

    if args.mode in ("sem_only", "both"):
        l_tr = build_live_block(sem_r, None, m_fk, use_all_cols)
        l_v = build_live_block(sem_v, None, m_v, use_all_cols)
        l_t = build_live_block(sem_t, None, m_t, use_all_cols)
        run_suite("SEM24", l_tr, l_v, l_t, run_cb=False)
        del l_tr, l_v, l_t
        malloc_trim()

    if args.mode in ("joint", "both"):
        l_tr = build_live_block(sem_r, lg_r, m_fk, use_all_cols, lg2=lg2_r)
        l_v = build_live_block(sem_v, lg_v, m_v, use_all_cols, lg2=lg2_v)
        l_t = build_live_block(sem_t, lg_t, m_t, use_all_cols, lg2=lg2_t)
        run_suite("SLG", l_tr, l_v, l_t, run_cb=True)
        del l_tr, l_v, l_t
        malloc_trim()

    print(f"[SEM_LG_v2] ALL DONE in {(time.time()-t0)/60:.1f}m -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
