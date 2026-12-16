#!/usr/bin/env python3
"""v090 WAVE-2 ORTHOGONAL STAGE-1 TREE SUITE (`S1_v090_Wave2`, ZERO val labels!):

Completes the highest-performing Stage-1 zero-val tree topologies discovered in Wave-1:
  1. `S1_v090_LGB_ET_GodKD_WCat_Pop`      : Lag-Proof Poplight twin of our 0.39917 LA record holder (`extra_trees=True`, 191 leaves)!
  2. `S1_v090_XGB_LG_GodKD_WCat_Full`     : XGBoost LossGuide (`max_leaves=127, max_depth=0`) Deconf + God-KD!
  3. `S1_v090_XGB_LG_GodKD_WCat_Pop`      : Lag-Proof Poplight XGBoost LossGuide Deconf + God-KD!
  4. `S1_v090_LGB_ET_DeconfLambda_WCat_Pop`: Zero-Teacher Lag-Proof ExtraTrees LambdaRank (`ndcg@32`)!
  (Also exports `runs/v090/tabm_slate_data/` compact fp16 dataset when `--export-tabm` is passed!)
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "24")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "24")

import argparse
import gc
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
OUT = ROOT / "runs/v090/s1_trees_v090"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc
from tools.v080.train_s1_tabm_dcn_kd_cpu import malloc_trim
from tools.v080.train_s1_trees_v2_scrollmle_cpu import make_clean_masks
from tools.v090.train_s1_v090_deconf_trees_cpu import (
    compute_off_for_subset,
    make_deconf_godkd_obj,
    make_deconf_qsm_eval,
)
from tools.v090.train_s1_v090_wcat_godkd_cpu import build_augmented_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--export-tabm", action="store_true", default=False)
    a = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = str(a.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(a.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    _, _, late_v = val_splits(str(NN))
    vm = np.load(NN / "val/m.npy").astype(np.int32)
    vy = np.load(NN / "val/target.npy").astype(np.int8)
    tm = np.load(NN / "test/m.npy").astype(np.int32)
    live_v = fc(np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64), vm)
    nd_l0 = ndcg_by_group(vy, live_v, vm, (None,))["ndcg"]
    q_l0 = float(qsm_loss_np(live_v, vy, vm, vm > 0))
    ql_l0 = float(qsm_loss_np(live_v, vy, vm, late_v))

    deconf = np.load(ROOT / "runs/v090/v090_deconf_tables.npz")
    delta_end = deconf["delta_end"].astype(np.float32)
    b_pos = deconf["b_pos"].astype(np.float32)
    p_rand_all = np.load(ROOT / "runs/v090/train_p_rand_v2.npy").astype(np.float32)
    god_mm = np.load(ROOT / "runs/v090/v090_god_teacher_fp16.npy", mmap_mode="r")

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
    rng = np.random.default_rng(9393)
    tr_f = np.sort(rng.choice(tr_cand, size=min(185000, len(tr_cand)), replace=False))
    ho_f = np.sort(rng.choice(ho_cand, size=min(30000, len(ho_cand)), replace=False))

    full_m, pop_m = make_clean_masks(420)
    pop_aug = np.concatenate([pop_m[full_m], np.ones(12, dtype=bool)])
    print(f"=== v090 S1_Wave2_Trees (185k tr / 30k ho, full={int(full_m.sum())+12} pop={int(pop_aug.sum())}) ===", flush=True)

    Xv, vm, vy = build_augmented_split("val", full_m)
    Xt, tm, _ = build_augmented_split("test", full_m)
    X_ho, ho_m, ho_y = build_augmented_split("train_292k", full_m, ho_f, feeds_292k, tr_rows_292k, co292)
    X_tr, tr_m, tr_y = build_augmented_split("train_292k", full_m, tr_f, feeds_292k, tr_rows_292k, co292)
    malloc_trim()

    tr_loc = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in tr_f])
    ho_loc = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in ho_f])
    tr_off = compute_off_for_subset(tr_m, pos292[tr_loc], p_rand_all[feeds_292k[tr_f]], delta_end, b_pos)
    ho_off = compute_off_for_subset(ho_m, pos292[ho_loc], p_rand_all[feeds_292k[ho_f]], delta_end, b_pos)
    tr_god = fc(np.asarray(god_mm[tr_rows_292k[tr_loc]], dtype=np.float64), tr_m).astype(np.float32)
    ho_god = fc(np.asarray(god_mm[tr_rows_292k[ho_loc]], dtype=np.float64), ho_m).astype(np.float32)

    if a.export_tabm:
        # Export normalized compact fp16 dataset for TabM-Slate-400-Omega (15m GPU run!)
        tdir = ROOT / "runs/v090/tabm_slate_data"
        tdir.mkdir(parents=True, exist_ok=True)
        # Rank-standardize using 2M random sample of X_tr (mean/std clip [-6, 6] -> clean fp16!)
        sub_i = np.linspace(0, len(X_tr) - 1, 2_000_000, dtype=np.int64)
        mu = np.nanmean(X_tr[sub_i].astype(np.float64), axis=0).astype(np.float32)
        sd = np.maximum(np.nanstd(X_tr[sub_i].astype(np.float64), axis=0).astype(np.float32), 1e-4)
        def norm_fp16(X):
            out = np.empty(X.shape, dtype=np.float16)
            for r0 in range(0, len(X), 2_000_000):
                r1 = min(len(X), r0 + 2_000_000)
                blk = np.nan_to_num(X[r0:r1], nan=0.0, posinf=0.0, neginf=0.0)
                out[r0:r1] = np.clip((blk - mu) / sd, -6.0, 6.0).astype(np.float16)
            return out
        # Use 120k feeds (~11M rows x 396 fp16 = 8.7 GB -> fast upload + 15m L4 training!)
        nf_t = min(120000, len(tr_m))
        nr_t = int(tr_m[:nf_t].sum())
        np.save(tdir / "X_train.npy", norm_fp16(X_tr[:nr_t]))
        np.save(tdir / "X_val.npy", norm_fp16(Xv))
        np.save(tdir / "X_test.npy", norm_fp16(Xt))
        np.save(tdir / "pop_mask.npy", pop_aug)
        cat292 = np.load(SCR70 / "transgraph_v1/train_292k_cat.npy", mmap_mode="r")
        np.save(tdir / "cat_train.npy", np.asarray(cat292[tr_loc[:nr_t]], dtype=np.int32))
        np.save(tdir / "cat_val.npy", np.load(NN / "val/category_id.npy").astype(np.int32))
        np.save(tdir / "cat_test.npy", np.load(NN / "test/category_id.npy").astype(np.int32))
        np.save(tdir / "m_train.npy", tr_m[:nf_t])
        np.save(tdir / "m_val.npy", vm)
        np.save(tdir / "m_test.npy", tm)
        np.save(tdir / "y_train.npy", tr_y[:nr_t])
        np.save(tdir / "y_val.npy", vy)
        np.save(tdir / "off_train.npy", tr_off[:nr_t])
        np.save(tdir / "god_train.npy", tr_god[:nr_t])
        print(f"[EXPORT TABM-SLATE] Saved {nf_t:,} feeds ({nr_t:,}x{X_tr.shape[1]} fp16) to {tdir} in {time.time()-t0:.1f}s!", flush=True)

    del tr_loc, ho_loc; gc.collect()
    obj_fn = make_deconf_godkd_obj(tr_m, tr_y, tr_off, tr_god, tw=0.65)
    ev_fn = make_deconf_qsm_eval(ho_m, ho_y, ho_off)
    def xgb_eval(preds, dmat):
        nm, val, _ = ev_fn(preds, dmat)
        return nm, val

    def save_and_audit(nm: str, pv: np.ndarray, pt: np.ndarray, pho: np.ndarray, dt_s: float):
        pv = fc(pv.astype(np.float64), vm); pt = fc(pt.astype(np.float64), tm); pho = fc(pho.astype(np.float64), ho_m)
        np.save(OUT / f"val_{nm}.npy", pv.astype(np.float32))
        np.save(OUT / f"test_{nm}.npy", pt.astype(np.float32))
        np.save(OUT / f"clone30k_{nm}.npy", pho.astype(np.float32))
        nd = ndcg_by_group(vy, pv, vm, (None,))["ndcg"]
        pv_s = pv * (live_v.std() / max(pv.std(), 1e-8))
        q = float(qsm_loss_np(pv_s, vy, vm, vm > 0)); ql = float(qsm_loss_np(pv_s, vy, vm, late_v))
        par = 100.0 * pt.std() / max(pv.std(), 1e-8)
        s5 = 0.95 * live_v + 0.05 * pv_s
        nd5 = ndcg_by_group(vy, s5, vm, (None,))["ndcg"]
        print(
            f"  [{nm:34s} {dt_s:4.0f}s] ALL={nd.mean():.5f} LA={nd[late_v].mean():.5f} M>160={nd[vm>160].mean():.5f} Q={q:.5f} | "
            f"+5%@LIVE dALL={nd5.mean()-nd_l0.mean():+.5f} dLA={nd5[late_v].mean()-nd_l0[late_v].mean():+.5f} dM160={nd5[vm>160].mean()-nd_l0[vm>160].mean():+.5f} "
            f"dQ={qsm_loss_np(s5,vy,vm,vm>0)-q_l0:+.5f} dQl={qsm_loss_np(s5,vy,vm,late_v)-ql_l0:+.5f} par={par:.1f}%",
            flush=True,
        )

    # 1. XGBoost LossGuide (max_leaves=127) Deconf + God-KD — FULL!
    if not (OUT / "val_S1_v090_XGB_LG_GodKD_WCat_Full.npy").exists():
        ts = time.time()
        dtr_x = xgb.QuantileDMatrix(X_tr, label=tr_y.astype(np.float32), max_bin=128)
        dho_x = xgb.QuantileDMatrix(X_ho, label=ho_y.astype(np.float32), ref=dtr_x, max_bin=128)
        m1 = xgb.train(
            dict(tree_method="hist", grow_policy="lossguide", max_depth=0, max_leaves=127, max_bin=128,
                 learning_rate=0.045, subsample=0.80, colsample_bytree=0.55,
                 min_child_weight=280, reg_alpha=6.0, reg_lambda=28.0, nthread=a.threads, seed=9301, disable_default_eval_metric=1),
            dtr_x, num_boost_round=1600, obj=obj_fn, custom_metric=xgb_eval,
            evals=[(dho_x, "ho")], early_stopping_rounds=70, verbose_eval=200,
        )
        save_and_audit("S1_v090_XGB_LG_GodKD_WCat_Full", m1.inplace_predict(Xv), m1.inplace_predict(Xt), m1.inplace_predict(X_ho), time.time() - ts)
        del dtr_x, dho_x, m1; gc.collect(); malloc_trim()

    # Switch cleanly to Lag-Proof Poplight slice & free Full matrices!
    X_tr_p = np.ascontiguousarray(X_tr[:, pop_aug])
    X_ho_p = np.ascontiguousarray(X_ho[:, pop_aug])
    Xv_p = np.ascontiguousarray(Xv[:, pop_aug])
    Xt_p = np.ascontiguousarray(Xt[:, pop_aug])
    del X_tr, X_ho, Xv, Xt; gc.collect(); malloc_trim()

    # 2. LightGBM ExtraTrees (191 leaves) Deconf + God-KD — LAG-PROOF POPLIGHT!
    if not (OUT / "val_S1_v090_LGB_ET_GodKD_WCat_Pop.npy").exists():
        ts = time.time()
        dtr_l = lgb.Dataset(X_tr_p, label=tr_y.astype(np.float32), free_raw_data=False)
        dho_l = lgb.Dataset(X_ho_p, label=ho_y.astype(np.float32), reference=dtr_l, free_raw_data=False)
        m2 = lgb.train(
            dict(objective=obj_fn, learning_rate=0.045, num_leaves=191, extra_trees=True, min_child_samples=250,
                 subsample=0.80, subsample_freq=1, colsample_bytree=0.60, reg_alpha=5.0, reg_lambda=25.0,
                 max_bin=127, n_jobs=a.threads, verbose=-1, seed=9302),
            dtr_l, num_boost_round=2000, valid_sets=[dho_l], feval=ev_fn,
            callbacks=[lgb.early_stopping(70), lgb.log_evaluation(200)],
        )
        save_and_audit("S1_v090_LGB_ET_GodKD_WCat_Pop", m2.predict(Xv_p), m2.predict(Xt_p), m2.predict(X_ho_p), time.time() - ts)
        del dtr_l, dho_l, m2; gc.collect(); malloc_trim()

    # 3. XGBoost LossGuide (max_leaves=127) Deconf + God-KD — LAG-PROOF POPLIGHT!
    if not (OUT / "val_S1_v090_XGB_LG_GodKD_WCat_Pop.npy").exists():
        ts = time.time()
        dtr_x = xgb.QuantileDMatrix(X_tr_p, label=tr_y.astype(np.float32), max_bin=128)
        dho_x = xgb.QuantileDMatrix(X_ho_p, label=ho_y.astype(np.float32), ref=dtr_x, max_bin=128)
        m3 = xgb.train(
            dict(tree_method="hist", grow_policy="lossguide", max_depth=0, max_leaves=127, max_bin=128,
                 learning_rate=0.045, subsample=0.80, colsample_bytree=0.60,
                 min_child_weight=280, reg_alpha=6.0, reg_lambda=28.0, nthread=a.threads, seed=9303, disable_default_eval_metric=1),
            dtr_x, num_boost_round=1600, obj=obj_fn, custom_metric=xgb_eval,
            evals=[(dho_x, "ho")], early_stopping_rounds=70, verbose_eval=200,
        )
        save_and_audit("S1_v090_XGB_LG_GodKD_WCat_Pop", m3.inplace_predict(Xv_p), m3.inplace_predict(Xt_p), m3.inplace_predict(X_ho_p), time.time() - ts)
        del dtr_x, dho_x, m3; gc.collect(); malloc_trim()

    # 4. Zero-Teacher Lag-Proof ExtraTrees LambdaRank (`ndcg@32`) — POPLIGHT!
    if not (OUT / "val_S1_v090_LGB_ET_DeconfLambda_WCat_Pop.npy").exists():
        ts = time.time()
        dtr_r = lgb.Dataset(X_tr_p, label=tr_y.astype(np.int32), group=tr_m, init_score=tr_off, free_raw_data=False)
        dho_r = lgb.Dataset(X_ho_p, label=ho_y.astype(np.int32), group=ho_m, init_score=ho_off, reference=dtr_r, free_raw_data=False)
        m4 = lgb.train(
            dict(objective="lambdarank", metric="ndcg", eval_at=[10, 32], lambdarank_truncation_level=32,
                 learning_rate=0.04, num_leaves=127, extra_trees=True, min_child_samples=250,
                 subsample=0.80, subsample_freq=1, colsample_bytree=0.60, reg_alpha=6.0, reg_lambda=28.0,
                 max_bin=127, n_jobs=a.threads, verbose=-1, seed=9304),
            dtr_r, num_boost_round=1600, valid_sets=[dho_r],
            callbacks=[lgb.early_stopping(70), lgb.log_evaluation(200)],
        )
        save_and_audit("S1_v090_LGB_ET_DeconfLambda_WCat_Pop", m4.predict(Xv_p), m4.predict(Xt_p), m4.predict(X_ho_p), time.time() - ts)
        del dtr_r, dho_r, m4; gc.collect(); malloc_trim()

    print(f"\n[DONE S1_v090_Wave2_Trees (4 models!) in {(time.time()-t0)/60:.1f}m!]", flush=True)


if __name__ == "__main__":
    main()
