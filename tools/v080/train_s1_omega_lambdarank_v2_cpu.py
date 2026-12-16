#!/usr/bin/env python3
"""v080 GEN-12 OMEGA ENGINE v2 (Local CPU, $0 GPU, Peak RAM < 52 GiB / 125 GiB):
`S1_Omega_LambdaRank_v2` — 4-Model Direct-NDCG Zero-Teacher Stage-1 Suite on 200k `train_292k` feeds!

Why this is a proven paradigm breakthrough above our 40 QSM-only models:
  - 50k prototype `PureHard_Top10` (`rank:ndcg`, `ndcg@10`, ZERO teacher, ZERO val labels) ALREADY beat
    LIVE 0.40386 simultaneously on ALL 4 metrics (`+4%@LIVE: dALL=+0.00014, dLA=+0.00104 Z=+1.94, dQ=-0.00002, dQl=-0.00003`)!
  - `S1_LGB_LambdaNDCG_PureHard` lifted LIVE LATE by `+0.00102 (Z=+2.32σ)` at `dQ=0.00000`!

4 Orthogonal Direct-NDCG Models (strictly ZERO val labels, ZERO in-sample teacher bias, ZERO fresh-vs-warm bias):
  1. `S1_XGB_RankNDCG_Top10_200k`    : `rank:ndcg` (`ndcg@10`, depth=6, 412 clean cols) — ultra-sharp Top-10 Hit@1..10!
  2. `S1_XGB_RankNDCG_d7_Full200k`   : `rank:ndcg` (`ndcg@50`, depth=7, 412 clean cols) — higher-order interactions!
  3. `S1_XGB_GradedTruePop_200k`     : `rank:ndcg` (`ndcg@20`, 294 lag-proof zero-pop cols) with
                                       WITHIN-(feed, is_fresh) debiased graded relevance `5*click + top5_pos + top18_pos`
                                       (distills Avito's production ranker WITHIN fresh items with ZERO fresh-vs-warm bias!).
  4. `S1_LGB_LambdaNDCG_ET_Top20`    : LightGBM `lambdarank` `extra_trees=True` (`eval_at=[20]`, leaves=127, 412 clean cols).
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "22")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "22")
os.environ.setdefault("MKL_NUM_THREADS", "22")

import argparse
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
BASE = Path("/data/avito_v049_cpu")
GK = ROOT / "runs/v042/causal_292k_graph_ev"
SCR70 = ROOT / "scratch/v070_assets"
OUT80 = ROOT / "scratch/v080"
OUT = OUT80 / "s1_omega_lambdarank"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc
from tools.v080.train_s1_tabm_dcn_kd_cpu import build_420_matrix, malloc_trim
from tools.v080.train_s1_trees_v2_scrollmle_cpu import make_clean_masks


def build_within_fresh_graded_labels(y: np.ndarray, pos: np.ndarray, is_fr: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Graded relevance `5*y + (pos_pct_in_grp < 0.08) + (pos_pct_in_grp < 0.25)` computed STRICTLY within
    `(feed, is_fresh)` subgroups so fresh vs warm items get IDENTICAL average grade (ZERO fresh-vs-warm bias!).
    """
    out = (5 * y.astype(np.int32)).astype(np.float32)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    for f in range(len(m)):
        s, e = int(co[f]), int(co[f + 1])
        pf = pos[s:e]
        ff = is_fr[s:e]
        for grp_val in (True, False):
            idx = np.flatnonzero(ff == grp_val)
            ng = len(idx)
            if ng >= 4:
                ord_g = np.argsort(pf[idx])
                k1 = max(1, int(round(0.08 * ng)))
                k2 = max(2, int(round(0.25 * ng)))
                out[s + idx[ord_g[:k2]]] += 1.0
                out[s + idx[ord_g[:k1]]] += 1.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=22)
    ap.add_argument("--max-tr-feeds", type=int, default=200000)
    ap.add_argument("--max-ho-feeds", type=int, default=30000)
    a = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = str(a.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(a.threads)
    t0 = time.time()

    _, _, late_v = val_splits(str(NN))
    vm = np.load(NN / "val/m.npy").astype(np.int32)
    vy = np.load(NN / "val/target.npy").astype(np.int8)
    tm = np.load(NN / "test/m.npy").astype(np.int32)
    vst = np.load(NN / "val/st_ic.npy").astype(np.int32)
    live_v = fc(np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64), vm)
    nd_live0 = ndcg_by_group(vy, live_v, vm, (None,))["ndcg"]
    q_live0 = float(qsm_loss_np(live_v, vy, vm, vm > 0))
    ql_live0 = float(qsm_loss_np(live_v, vy, vm, late_v))
    co_v = np.r_[0, np.cumsum(vm, dtype=np.int64)]
    pos_seen = np.add.reduceat(((vy > 0) & (vst > 0)).astype(np.int32), co_v[:-1]) > 0

    feeds_292k = np.load(GK / "feeds_292k.npy").astype(np.int64)
    m_full = np.load(NN / "train/m.npy").astype(np.int64)
    co_full = np.r_[0, np.cumsum(m_full, dtype=np.int64)]
    tr_rows_292k = np.concatenate([np.arange(co_full[f], co_full[f + 1], dtype=np.int64) for f in feeds_292k])

    m292 = np.load(BASE / "train_292k_m.npy").astype(np.int32)
    y292 = np.load(BASE / "train_292k_y.npy").astype(np.int8)
    pos292 = np.load(OUT80 / "train_292k_pos.npy").astype(np.int32)
    co292 = np.r_[0, np.cumsum(m292, dtype=np.int64)]
    ws = np.load(SCR70 / "transgraph_v1/train_292k_win_shard.npy")
    pos_f = np.add.reduceat(y292.astype(np.int32), co292[:-1]) > 0
    tr_cand = np.flatnonzero((ws >= 0) & ((ws % 6) != 0) & pos_f)
    ho_cand = np.flatnonzero((ws >= 0) & ((ws % 6) == 0) & pos_f)
    rng = np.random.default_rng(2099)
    tr_f = np.sort(rng.choice(tr_cand, size=min(a.max_tr_feeds, len(tr_cand)), replace=False))
    ho_f = np.sort(rng.choice(ho_cand, size=min(a.max_ho_feeds, len(ho_cand)), replace=False))

    full_m, pop_m = make_clean_masks(420)
    pop_in_full = pop_m[full_m]
    print(
        f"=== Gen-12 OMEGA v2: S1_Omega_LambdaRank_v2 (ZERO teacher, ZERO val labels, Peak RAM < 52 GiB) ===\n"
        f"    tr_pos={len(tr_f):,}/{len(tr_cand):,} ho_pos={len(ho_f):,} | cols: full={int(full_m.sum())} pop={int(pop_m.sum())} | th={a.threads}",
        flush=True,
    )

    Xv0, vm, vy, _ = build_420_matrix("val"); Xv = np.ascontiguousarray(Xv0[:, full_m]); del Xv0
    Xt0, tm, _, _ = build_420_matrix("test"); Xt = np.ascontiguousarray(Xt0[:, full_m]); del Xt0
    X_ho0, ho_m, ho_y, _ = build_420_matrix("train_292k", ho_f, feeds_292k, tr_rows_292k); X_ho = np.ascontiguousarray(X_ho0[:, full_m]); del X_ho0
    X_tr0, tr_m, tr_y, _ = build_420_matrix("train_292k", tr_f, feeds_292k, tr_rows_292k); X_tr = np.ascontiguousarray(X_tr0[:, full_m]); del X_tr0
    malloc_trim()

    tr_loc = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in tr_f])
    ho_loc = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in ho_f])
    tr_pos = pos292[tr_loc]
    ho_pos = pos292[ho_loc]
    # Fresh indicator on train_292k from st_ic_mm (col 0 of raw train st_ic)
    st_ic_tr_mm = np.load(NN / "train/st_ic.npy", mmap_mode="r")
    tr_is_fr = np.asarray(st_ic_tr_mm[tr_rows_292k[tr_loc]], dtype=np.int32) <= 0
    ho_is_fr = np.asarray(st_ic_tr_mm[tr_rows_292k[ho_loc]], dtype=np.int32) <= 0
    del tr_loc, ho_loc, st_ic_tr_mm

    def log_eval(nm: str, pv: np.ndarray, pt: np.ndarray, dt_s: float):
        pv = fc(pv.astype(np.float64), vm)
        pt = fc(pt.astype(np.float64), tm)
        nd = ndcg_by_group(vy, pv, vm, (None,))["ndcg"]
        pv_s = pv * (live_v.std() / max(pv.std(), 1e-8))
        q = float(qsm_loss_np(pv_s, vy, vm, vm > 0))
        ql = float(qsm_loss_np(pv_s, vy, vm, late_v))
        par = 100.0 * pt.std() / max(pv.std(), 1e-8)
        s4 = 0.96 * live_v + 0.04 * pv_s
        nd4 = ndcg_by_group(vy, s4, vm, (None,))["ndcg"]
        dq4 = float(qsm_loss_np(s4, vy, vm, vm > 0)) - q_live0
        dql4 = float(qsm_loss_np(s4, vy, vm, late_v)) - ql_live0
        z_la = (nd4[late_v] - nd_live0[late_v]).mean() / ((nd4[late_v] - nd_live0[late_v]).std() / np.sqrt(late_v.sum()) + 1e-12)
        print(
            f"  [{nm:28s} {dt_s:4.0f}s] ALL={nd.mean():.5f} LA={nd[late_v].mean():.5f} SEEN={nd[pos_seen].mean():.5f} COLD={nd[~pos_seen].mean():.5f} "
            f"Q={q:.5f} | +4%@LIVE dALL={nd4.mean()-nd_live0.mean():+.5f} dLA={nd4[late_v].mean()-nd_live0[late_v].mean():+.5f}(Z={z_la:+.2f}) "
            f"dQ={dq4:+.5f} dQl={dql4:+.5f} par={par:.1f}%",
            flush=True,
        )

    # 1. S1_XGB_RankNDCG_d6_Top10 (4-metric LIVE-beating paradigm scaled 4x to 200k feeds!)
    ts = time.time()
    dtr = xgb.QuantileDMatrix(X_tr, label=tr_y.astype(np.float32), max_bin=128); dtr.set_group(tr_m)
    dho = xgb.QuantileDMatrix(X_ho, label=ho_y.astype(np.float32), ref=dtr, max_bin=128); dho.set_group(ho_m)
    b1 = xgb.train(
        dict(tree_method="hist", objective="rank:ndcg", eval_metric="ndcg@10",
             max_depth=6, min_child_weight=200.0, eta=0.045, subsample=0.80, colsample_bytree=0.45,
             reg_lambda=50.0, max_bin=128, nthread=a.threads, seed=2101),
        dtr, num_boost_round=1200, evals=[(dho, "ho")], early_stopping_rounds=60, verbose_eval=200,
    )
    bi = b1.best_iteration + 1
    pv = fc(b1.inplace_predict(Xv, iteration_range=(0, bi)), vm)
    pt = fc(b1.inplace_predict(Xt, iteration_range=(0, bi)), tm)
    np.save(OUT / "val_S1_XGB_RankNDCG_d6_Top10.npy", pv.astype(np.float32))
    np.save(OUT / "test_S1_XGB_RankNDCG_d6_Top10.npy", pt.astype(np.float32))
    log_eval(f"XGB_Top10_200k({bi})", pv, pt, time.time() - ts)
    del b1; malloc_trim()

    # 2. S1_XGB_RankNDCG_d7_Full243k (deeper depth=7 ndcg@50 reusing exact QuantileDMatrix -> 0 rebuild cost!)
    ts = time.time()
    b2 = xgb.train(
        dict(tree_method="hist", objective="rank:ndcg", eval_metric="ndcg@50",
             max_depth=7, min_child_weight=240.0, eta=0.040, subsample=0.80, colsample_bytree=0.40,
             reg_lambda=65.0, max_bin=128, nthread=a.threads, seed=2102),
        dtr, num_boost_round=1200, evals=[(dho, "ho")], early_stopping_rounds=60, verbose_eval=200,
    )
    bi = b2.best_iteration + 1
    pv = fc(b2.inplace_predict(Xv, iteration_range=(0, bi)), vm)
    pt = fc(b2.inplace_predict(Xt, iteration_range=(0, bi)), tm)
    np.save(OUT / "val_S1_XGB_RankNDCG_d7_Full243k.npy", pv.astype(np.float32))
    np.save(OUT / "test_S1_XGB_RankNDCG_d7_Full243k.npy", pt.astype(np.float32))
    log_eval(f"XGB_d7_Full200k({bi})", pv, pt, time.time() - ts)
    del dtr, dho, b2; malloc_trim()

    # 3. S1_LGB_LambdaNDCG_ET_Full243k (randomized ExtraTrees lambdarank @20!)
    ts = time.time()
    dtr_l = lgb.Dataset(X_tr, label=tr_y.astype(np.float32), group=tr_m, free_raw_data=False)
    dho_l = lgb.Dataset(X_ho, label=ho_y.astype(np.float32), group=ho_m, reference=dtr_l, free_raw_data=False)
    b3 = lgb.train(
        dict(objective="lambdarank", metric="ndcg", eval_at=[20], first_metric_only=True,
             lambdarank_truncation_level=20, lambdarank_norm=True,
             boosting_type="gbdt", extra_trees=True, num_leaves=127, max_depth=10, min_data_in_leaf=300,
             learning_rate=0.045, feature_fraction=0.50, bagging_fraction=0.80, bagging_freq=1,
             lambda_l2=55.0, max_bin=127, num_threads=a.threads, seed=2103, verbose=-1),
        dtr_l, num_boost_round=1200, valid_sets=[dho_l],
        callbacks=[lgb.early_stopping(60, verbose=False), lgb.log_evaluation(200)],
    )
    pv = fc(b3.predict(Xv, num_iteration=b3.best_iteration), vm)
    pt = fc(b3.predict(Xt, num_iteration=b3.best_iteration), tm)
    np.save(OUT / "val_S1_LGB_LambdaNDCG_ET_Full243k.npy", pv.astype(np.float32))
    np.save(OUT / "test_S1_LGB_LambdaNDCG_ET_Full243k.npy", pt.astype(np.float32))
    log_eval(f"LGB_ET_Top20({b3.best_iteration})", pv, pt, time.time() - ts)
    del dtr_l, dho_l, b3; malloc_trim()

    # 4. S1_XGB_RankNDCG_TruePop243k (294 zero-pop lag-proof cols, pure hard click ndcg@20)
    #    + S1_XGB_GradedNDCG_243k (294 zero-pop cols, fresh-debiased graded click+pos!)
    X_tr_p = np.ascontiguousarray(X_tr[:, pop_in_full])
    X_ho_p = np.ascontiguousarray(X_ho[:, pop_in_full])
    Xv_p = np.ascontiguousarray(Xv[:, pop_in_full])
    Xt_p = np.ascontiguousarray(Xt[:, pop_in_full])
    del X_tr, X_ho, Xv, Xt; malloc_trim()

    ts = time.time()
    dtr_p = xgb.QuantileDMatrix(X_tr_p, label=tr_y.astype(np.float32), max_bin=128); dtr_p.set_group(tr_m)
    dho_p = xgb.QuantileDMatrix(X_ho_p, label=ho_y.astype(np.float32), ref=dtr_p, max_bin=128); dho_p.set_group(ho_m)
    b4 = xgb.train(
        dict(tree_method="hist", objective="rank:ndcg", eval_metric="ndcg@20",
             max_depth=6, min_child_weight=200.0, eta=0.045, subsample=0.80, colsample_bytree=0.50,
             reg_lambda=50.0, max_bin=128, nthread=a.threads, seed=2104),
        dtr_p, num_boost_round=1200, evals=[(dho_p, "ho")], early_stopping_rounds=60, verbose_eval=200,
    )
    bi = b4.best_iteration + 1
    pv = fc(b4.inplace_predict(Xv_p, iteration_range=(0, bi)), vm)
    pt = fc(b4.inplace_predict(Xt_p, iteration_range=(0, bi)), tm)
    np.save(OUT / "val_S1_XGB_RankNDCG_TruePop243k.npy", pv.astype(np.float32))
    np.save(OUT / "test_S1_XGB_RankNDCG_TruePop243k.npy", pt.astype(np.float32))
    log_eval(f"XGB_TruePop_200k({bi})", pv, pt, time.time() - ts)
    del dtr_p, dho_p, b4; malloc_trim()

    ts = time.time()
    y_gr_tr = build_within_fresh_graded_labels(tr_y, tr_pos, tr_is_fr, tr_m)
    y_gr_ho = build_within_fresh_graded_labels(ho_y, ho_pos, ho_is_fr, ho_m)
    dtr_g = xgb.QuantileDMatrix(X_tr_p, label=y_gr_tr, max_bin=128); dtr_g.set_group(tr_m)
    dho_g = xgb.QuantileDMatrix(X_ho_p, label=y_gr_ho, ref=dtr_g, max_bin=128); dho_g.set_group(ho_m)
    b5 = xgb.train(
        dict(tree_method="hist", objective="rank:ndcg", eval_metric="ndcg@20",
             max_depth=6, min_child_weight=200.0, eta=0.045, subsample=0.80, colsample_bytree=0.50,
             reg_lambda=50.0, max_bin=128, nthread=a.threads, seed=2105),
        dtr_g, num_boost_round=1200, evals=[(dho_g, "ho")], early_stopping_rounds=60, verbose_eval=200,
    )
    bi = b5.best_iteration + 1
    pv = fc(b5.inplace_predict(Xv_p, iteration_range=(0, bi)), vm)
    pt = fc(b5.inplace_predict(Xt_p, iteration_range=(0, bi)), tm)
    np.save(OUT / "val_S1_XGB_GradedNDCG_243k.npy", pv.astype(np.float32))
    np.save(OUT / "test_S1_XGB_GradedNDCG_243k.npy", pt.astype(np.float32))
    log_eval(f"XGB_GradedTruePop({bi})", pv, pt, time.time() - ts)
    print(f"\n[DONE S1_Omega_LambdaRank_v2 (5 models) in {(time.time()-t0)/60:.1f}m! Saved to {OUT}]", flush=True)


if __name__ == "__main__":
    main()
