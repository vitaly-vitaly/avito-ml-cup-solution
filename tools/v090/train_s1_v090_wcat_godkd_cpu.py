#!/usr/bin/env python3
"""v090 LOCAL 24-CORE STAGE-1 ORTHOGONAL TREE SUITE #2 (`S1_v090_WCat_GodKD`, ZERO val labels!):

Adds 16 NEW within-category relative & category-density features (`wcat_z(f1..f5)`, `wcat_gap_max(f1,f4,f5)`,
`log1p(cat_cnt)`, `cat_share`, `uemb · iemb` + `wcat_z(uemb·iemb)`) to the clean 384-col matrix, and trains
4 genuinely orthogonal tree architectures distilling our Privileged God-Teacher (`v090_god_teacher_fp16`):
  1. `S1_v090_CB_GodKD_WCat_Full`    : CatBoost Oblivious Trees (depth=7) distilling fc(God-Teacher) (0% pos bias!)
  2. `S1_v090_CB_GodKD_WCat_Pop`     : Lag-Proof TruePop CatBoost Oblivious Trees distilling fc(God-Teacher)!
  3. `S1_v090_XGB_GodKD_WCat_Full`   : XGBoost depth-7 `hist` custom exact Deconfounded `1/IDCG` + `0.65 * God-KD`!
  4. `S1_v090_LGB_ET_GodKD_WCat_Full`: LightGBM ExtraTrees (`extra_trees=True`, 191 leaves) Deconf + God-KD!
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "24")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "24")

import gc
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
COMP = ROOT / "data/competition"
BASE = Path("/data/avito_v049_cpu")
F32 = Path("/data/avito_v042/f32")
GK = ROOT / "runs/v042/causal_292k_graph_ev"
SCR70 = ROOT / "scratch/v070_assets"
OUT80 = ROOT / "scratch/v080"
OUT = ROOT / "runs/v090/s1_trees_v090"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc
from tools.v080.train_s1_tabm_dcn_kd_cpu import build_420_matrix, malloc_trim
from tools.v080.train_s1_trees_v2_scrollmle_cpu import make_clean_masks
from tools.v090.train_s1_v090_deconf_trees_cpu import (
    compute_off_for_subset,
    make_deconf_godkd_obj,
    make_deconf_qsm_eval,
)


def compute_wcat12(m: np.ndarray, cat: np.ndarray, f_cols: list[np.ndarray]) -> np.ndarray:
    """Fast vectorized 12 within-(feed, category) relative features (100% stationary across train/val/test!):
      0..4: wcat_z(f1..f5)
      5..7: wcat_max_gap(f1, f4, f5)
      8..9: wcat_min_gap(f1, f4)
      10  : log1p(cat_cnt_in_feed)
      11  : cat_share_in_feed
    """
    N = int(m.sum())
    rf = np.repeat(np.arange(len(m), dtype=np.int64), m)
    key = rf * 64 + cat.astype(np.int64)
    ord_k = np.argsort(key, kind="mergesort")
    ks = key[ord_k]
    chg = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1], True])
    st = chg[:-1]
    cnt_g = np.diff(chg).astype(np.float64)
    inv_g = np.repeat(np.arange(len(st), dtype=np.int64), np.diff(chg))

    out = np.zeros((N, 12), dtype=np.float32)
    cnt_r = np.empty(N, dtype=np.float64)
    cnt_r[ord_k] = cnt_g[inv_g]
    mr = m[rf].astype(np.float64)
    out[:, 10] = np.log1p(cnt_r).astype(np.float32)
    out[:, 11] = (cnt_r / np.maximum(mr, 1.0)).astype(np.float32)
    multi = cnt_g[inv_g] >= 2.0

    for k_i, arr in enumerate(f_cols):
        vs = np.nan_to_num(arr[ord_k].astype(np.float64), nan=0.0)
        mu = np.add.reduceat(vs, st) / np.maximum(cnt_g, 1.0)
        v2 = np.add.reduceat(vs * vs, st) / np.maximum(cnt_g, 1.0)
        sd = np.sqrt(np.maximum(v2 - mu * mu, 0.0) + 1e-4)
        z = np.where(multi, np.clip((vs - mu[inv_g]) / sd[inv_g], -5.0, 5.0), 0.0)
        out[ord_k, k_i] = z.astype(np.float32)
        if k_i in (0, 3, 4):
            c_idx = {0: 5, 3: 6, 4: 7}[k_i]
            mx = np.maximum.reduceat(vs, st)
            out[ord_k, c_idx] = np.where(multi, np.clip(vs - mx[inv_g], -5.0, 5.0), 0.0).astype(np.float32)
        if k_i in (0, 3):
            c_idx = {0: 8, 3: 9}[k_i]
            mn = np.minimum.reduceat(vs, st)
            out[ord_k, c_idx] = np.where(multi, np.clip(vs - mn[inv_g], -5.0, 5.0), 0.0).astype(np.float32)
    return out


def build_augmented_split(
    split: str, full_m: np.ndarray, fids: np.ndarray | None = None,
    feeds_292k: np.ndarray | None = None, tr_rows_292k: np.ndarray | None = None,
    co292: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    X0, m, y, _ = build_420_matrix(split, fids, feeds_292k, tr_rows_292k)
    Xf = np.ascontiguousarray(X0[:, full_m])
    del X0
    if split in ("val", "test"):
        cat = np.load(NN / split / "category_id.npy").astype(np.int32)
        f_cols = [np.load(F32 / f"{split}_f{k}.npy") for k in range(1, 6)]
    else:
        tg = SCR70 / "transgraph_v1"
        loc = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in fids])
        cat = np.asarray(np.load(tg / "train_292k_cat.npy", mmap_mode="r")[loc], dtype=np.int32)
        f_cols = [np.asarray(np.load(tg / f"train_292k_f{k}.npy", mmap_mode="r")[loc], dtype=np.float32) for k in range(1, 6)]
    w12 = compute_wcat12(m, cat, f_cols)
    X_aug = np.hstack([Xf, w12]).astype(np.float32, copy=False)
    del Xf, w12, f_cols
    return X_aug, m, y


def main():
    t0 = time.time()
    n_threads = 24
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
    rng = np.random.default_rng(9292)
    tr_f = np.sort(rng.choice(tr_cand, size=min(180000, len(tr_cand)), replace=False))
    ho_f = np.sort(rng.choice(ho_cand, size=min(30000, len(ho_cand)), replace=False))

    full_m, pop_m = make_clean_masks(420)
    pop_aug = np.concatenate([pop_m[full_m], np.ones(12, dtype=bool)])
    print(f"=== v090 S1_WCat_GodKD (180k tr / 30k ho, full={int(full_m.sum())+12} pop={int(pop_aug.sum())}) ===", flush=True)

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
    # Softmax importance + M^0.25 row weight for CatBoost God-Teacher regression (focuses capacity on top candidates!)
    tr_st = np.r_[0, np.cumsum(tr_m, dtype=np.int64)][:-1]
    tmx = np.repeat(np.maximum.reduceat(tr_god, tr_st), tr_m)
    tex = np.exp(np.clip(tr_god - tmx, -30.0, 0.0))
    tp_sm = tex / np.maximum(np.repeat(np.add.reduceat(tex, tr_st), tr_m), 1e-12)
    tr_wm = np.repeat(np.clip((tr_m / 64.0) ** 0.25, 0.75, 1.50), tr_m)
    tr_cb_w = (tr_wm * (0.35 + 12.0 * tp_sm) / np.repeat(tr_m, tr_m) * 64.0).astype(np.float32)
    del tr_loc, ho_loc, tmx, tex, tp_sm, tr_wm
    print(f"[READY in {time.time()-t0:.1f}s] X_tr={X_tr.shape} tr_god std={tr_god.std():.3f}", flush=True)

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
            f"  [{nm:30s} {dt_s:4.0f}s] ALL={nd.mean():.5f} LA={nd[late_v].mean():.5f} M>160={nd[vm>160].mean():.5f} Q={q:.5f} | "
            f"+5%@LIVE dALL={nd5.mean()-nd_l0.mean():+.5f} dLA={nd5[late_v].mean()-nd_l0[late_v].mean():+.5f} dM160={nd5[vm>160].mean()-nd_l0[vm>160].mean():+.5f} "
            f"dQ={qsm_loss_np(s5,vy,vm,vm>0)-q_l0:+.5f} dQl={qsm_loss_np(s5,vy,vm,late_v)-ql_l0:+.5f} par={par:.1f}%",
            flush=True,
        )

    # 1. CatBoost Oblivious Trees (depth=7) distilling fc(God-Teacher) (Full)
    if not (OUT / "val_S1_v090_CB_GodKD_WCat_Full.npy").exists():
        ts = time.time()
        cb1 = CatBoostRegressor(
            iterations=2400, depth=7, learning_rate=0.06, l2_leaf_reg=10.0, border_count=128,
            subsample=0.80, rsm=0.60, random_seed=9201, thread_count=n_threads, verbose=400,
        )
        cb1.fit(X_tr, tr_god, sample_weight=tr_cb_w, eval_set=(X_ho, ho_god), early_stopping_rounds=100)
        save_and_audit("S1_v090_CB_GodKD_WCat_Full", cb1.predict(Xv), cb1.predict(Xt), cb1.predict(X_ho), time.time() - ts)
        del cb1; malloc_trim()
    else:
        print("  [SKIP] S1_v090_CB_GodKD_WCat_Full already exists!", flush=True)

    # 2. XGBoost depth-7 `hist` custom exact Deconfounded 1/IDCG + 0.65*God-KD! (FAST ~15m)
    obj_fn = make_deconf_godkd_obj(tr_m, tr_y, tr_off, tr_god, tw=0.65)
    ev_fn = make_deconf_qsm_eval(ho_m, ho_y, ho_off)
    def xgb_eval(preds, dmat):
        nm, val, _ = ev_fn(preds, dmat)
        return nm, val

    if not (OUT / "val_S1_v090_XGB_GodKD_WCat_Full.npy").exists():
        ts = time.time()
        dtr_x = xgb.QuantileDMatrix(X_tr, label=tr_y.astype(np.float32), max_bin=128)
        dho_x = xgb.QuantileDMatrix(X_ho, label=ho_y.astype(np.float32), ref=dtr_x, max_bin=128)
        m3 = xgb.train(
            dict(tree_method="hist", max_depth=7, max_bin=128, learning_rate=0.045, subsample=0.80, colsample_bytree=0.55,
                 min_child_weight=250, reg_alpha=5.0, reg_lambda=25.0, nthread=n_threads, seed=9203, disable_default_eval_metric=1),
            dtr_x, num_boost_round=1600, obj=obj_fn, custom_metric=xgb_eval,
            evals=[(dho_x, "ho")], early_stopping_rounds=70, verbose_eval=200,
        )
        save_and_audit("S1_v090_XGB_GodKD_WCat_Full", m3.inplace_predict(Xv), m3.inplace_predict(Xt), m3.inplace_predict(X_ho), time.time() - ts)
        del dtr_x, dho_x, m3; malloc_trim()
    else:
        print("  [SKIP] S1_v090_XGB_GodKD_WCat_Full already exists!", flush=True)

    # 3. LightGBM ExtraTrees (randomized splits, 191 leaves) exact Deconf + God-KD! (FAST ~20m)
    if not (OUT / "val_S1_v090_LGB_ET_GodKD_WCat_Full.npy").exists():
        ts = time.time()
        dtr_l = lgb.Dataset(X_tr, label=tr_y.astype(np.float32), free_raw_data=False)
        dho_l = lgb.Dataset(X_ho, label=ho_y.astype(np.float32), reference=dtr_l, free_raw_data=False)
        m4 = lgb.train(
            dict(objective=obj_fn, learning_rate=0.045, num_leaves=191, extra_trees=True, min_child_samples=250,
                 subsample=0.80, subsample_freq=1, colsample_bytree=0.55, reg_alpha=5.0, reg_lambda=25.0,
                 max_bin=127, n_jobs=n_threads, verbose=-1, seed=9204),
            dtr_l, num_boost_round=2000, valid_sets=[dho_l], feval=ev_fn,
            callbacks=[lgb.early_stopping(70), lgb.log_evaluation(200)],
        )
        save_and_audit("S1_v090_LGB_ET_GodKD_WCat_Full", m4.predict(Xv), m4.predict(Xt), m4.predict(X_ho), time.time() - ts)
        del dtr_l, dho_l, m4; malloc_trim()
    else:
        print("  [SKIP] S1_v090_LGB_ET_GodKD_WCat_Full already exists!", flush=True)

    # 4. Zero-Teacher Direct-NDCG XGBoost `rank:ndcg` (ndcg@32, depth=8, wcat12) — FULL! (FAST ~15m)
    if not (OUT / "val_S1_v090_XGB_DeconfNDCG32_WCat_Full.npy").exists():
        ts = time.time()
        dtr_n = xgb.QuantileDMatrix(X_tr, label=tr_y.astype(np.float32), base_margin=tr_off, max_bin=128); dtr_n.set_group(tr_m)
        dho_n = xgb.QuantileDMatrix(X_ho, label=ho_y.astype(np.float32), base_margin=ho_off, ref=dtr_n, max_bin=128); dho_n.set_group(ho_m)
        m5 = xgb.train(
            dict(objective="rank:ndcg", eval_metric="ndcg@32", tree_method="hist", max_depth=8, max_bin=128,
                 learning_rate=0.035, subsample=0.80, colsample_bytree=0.50, min_child_weight=250,
                 reg_alpha=8.0, reg_lambda=30.0, nthread=n_threads, seed=9205),
            dtr_n, num_boost_round=1400, evals=[(dho_n, "ho")], early_stopping_rounds=70, verbose_eval=200,
        )
        save_and_audit("S1_v090_XGB_DeconfNDCG32_WCat_Full", m5.inplace_predict(Xv), m5.inplace_predict(Xt), m5.inplace_predict(X_ho), time.time() - ts)
        del dtr_n, dho_n, m5; malloc_trim()
    else:
        print("  [SKIP] S1_v090_XGB_DeconfNDCG32_WCat_Full already exists!", flush=True)

    # 5. Zero-Teacher Direct-NDCG XGBoost `rank:ndcg` (ndcg@32, depth=7, wcat12) — LAG-PROOF POPLIGHT! (FAST ~12m)
    if not (OUT / "val_S1_v090_XGB_DeconfNDCG32_WCat_Pop.npy").exists():
        ts = time.time()
        X_tr_p = np.ascontiguousarray(X_tr[:, pop_aug]); X_ho_p = np.ascontiguousarray(X_ho[:, pop_aug])
        Xv_p = np.ascontiguousarray(Xv[:, pop_aug]); Xt_p = np.ascontiguousarray(Xt[:, pop_aug])
        dtr_np = xgb.QuantileDMatrix(X_tr_p, label=tr_y.astype(np.float32), base_margin=tr_off, max_bin=128); dtr_np.set_group(tr_m)
        dho_np = xgb.QuantileDMatrix(X_ho_p, label=ho_y.astype(np.float32), base_margin=ho_off, ref=dtr_np, max_bin=128); dho_np.set_group(ho_m)
        m6 = xgb.train(
            dict(objective="rank:ndcg", eval_metric="ndcg@32", tree_method="hist", max_depth=7, max_bin=128,
                 learning_rate=0.035, subsample=0.80, colsample_bytree=0.55, min_child_weight=250,
                 reg_alpha=8.0, reg_lambda=30.0, nthread=n_threads, seed=9206),
            dtr_np, num_boost_round=1400, evals=[(dho_np, "ho")], early_stopping_rounds=70, verbose_eval=200,
        )
        save_and_audit("S1_v090_XGB_DeconfNDCG32_WCat_Pop", m6.inplace_predict(Xv_p), m6.inplace_predict(Xt_p), m6.inplace_predict(X_ho_p), time.time() - ts)
        del dtr_np, dho_np, m6, X_tr_p, X_ho_p, Xv_p, Xt_p; malloc_trim()
    else:
        print("  [SKIP] S1_v090_XGB_DeconfNDCG32_WCat_Pop already exists!", flush=True)

    # 6. Lag-Proof TruePop CatBoost Oblivious Trees distilling fc(God-Teacher)
    if not (OUT / "val_S1_v090_CB_GodKD_WCat_Pop.npy").exists():
        ts = time.time()
        X_tr_p = np.ascontiguousarray(X_tr[:, pop_aug]); X_ho_p = np.ascontiguousarray(X_ho[:, pop_aug])
        Xv_p = np.ascontiguousarray(Xv[:, pop_aug]); Xt_p = np.ascontiguousarray(Xt[:, pop_aug])
        cb2 = CatBoostRegressor(
            iterations=2400, depth=7, learning_rate=0.06, l2_leaf_reg=10.0, border_count=128,
            subsample=0.80, rsm=0.65, random_seed=9202, thread_count=n_threads, verbose=400,
        )
        cb2.fit(X_tr_p, tr_god, sample_weight=tr_cb_w, eval_set=(X_ho_p, ho_god), early_stopping_rounds=100)
        save_and_audit("S1_v090_CB_GodKD_WCat_Pop", cb2.predict(Xv_p), cb2.predict(Xt_p), cb2.predict(X_ho_p), time.time() - ts)
        del cb2, X_tr_p, X_ho_p, Xv_p, Xt_p; malloc_trim()
    else:
        print("  [SKIP] S1_v090_CB_GodKD_WCat_Pop already exists!", flush=True)
    print(f"\n[DONE S1_v090_WCat_GodKD (6 models!) in {(time.time()-t0)/60:.1f}m!]", flush=True)


if __name__ == "__main__":
    main()
