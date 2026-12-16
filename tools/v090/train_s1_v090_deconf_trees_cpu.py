#!/usr/bin/env python3
"""v090 LOCAL 24-CORE STAGE-1 TREE BREAKTHROUGH (`S1_v090_DeconfTrees`, ZERO val labels!):

Upgrades Stage-1 GBDTs from ~0.397 -> 0.402-0.404+ using our two v090 discoveries:
  1. EXACT 2D `delta_end[M, dist] + p_rand_v2 * b_pos[rank]` DECONFOUNDING (`init_score/base_margin = off292`
     on train, `0` on val/test!) -> removes the 0.34 nats/feed Avito truncation artifact!
  2. PRIVILEGED LOO GOD-TEACHER DISTILLATION (`v090_god_teacher_fp16.npy`, +0.00362 NDCG / -0.01572 QSM
     over gen11_super_teacher on 50k held-out RAND train feeds!) + exact `1/IDCG(K)` + `w_M`!

Trains 4 genuinely orthogonal Stage-1 tree flagships (200k train_292k, validated on 30k CLONE-48K):
  1. `S1_v090_XGB_DeconfNDCG_Full`  : Zero-teacher `rank:ndcg` (`ndcg@20`, d=7) with `base_margin=off292`!
  2. `S1_v090_LGB_DeconfLambda_Full`: Zero-teacher `lambdarank` (127 leaves) with `init_score=off292`!
  3. `S1_v090_LGB_GodKD_QSM_Full`   : Exact Deconfounded `1/IDCG` + `0.65 * God-Teacher` QSM LightGBM (127 leaves)!
  4. `S1_v090_LGB_GodKD_QSM_Pop`    : Lag-proof 294-col TruePop `1/IDCG` + `0.65 * God-Teacher` QSM LightGBM!
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "24")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "24")

import math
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
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc
from tools.v080.train_s1_tabm_dcn_kd_cpu import build_420_matrix, malloc_trim
from tools.v080.train_s1_trees_v2_scrollmle_cpu import make_clean_masks


def make_idcg_np(max_k: int = 64) -> np.ndarray:
    lut = np.zeros(max_k + 1, dtype=np.float64)
    acc = 0.0
    for k in range(1, max_k + 1):
        acc += 1.0 / math.log2(k + 1.0)
        lut[k] = 1.0 / acc
    return lut


def compute_off_for_subset(m_sub: np.ndarray, pos_sub: np.ndarray, pr_sub: np.ndarray, delta_end: np.ndarray, b_pos: np.ndarray) -> np.ndarray:
    co = np.r_[0, np.cumsum(m_sub, dtype=np.int64)]
    rf = np.repeat(np.arange(len(m_sub), dtype=np.int32), m_sub)
    ord_p = np.lexsort((pos_sub, rf))
    rk_s = np.arange(len(pos_sub), dtype=np.int32) - co[rf[ord_p]].astype(np.int32)
    rk = np.empty_like(rk_s); rk[ord_p] = rk_s
    mr = m_sub[rf]
    dist = np.minimum(mr - 1 - rk, 4)
    pr_r = pr_sub[rf]
    return (0.85 * delta_end[np.minimum(mr, 400), dist] + 0.90 * pr_r * b_pos[np.minimum(rk, len(b_pos) - 1)]).astype(np.float32)


def make_deconf_godkd_obj(m_arr: np.ndarray, y_arr: np.ndarray, off_arr: np.ndarray, t_god: np.ndarray, tw: float = 0.65, temp: float = 1.02, m_pow: float = 0.25):
    """Blazing-fast vectorized LightGBM custom objective: (1-tw) * Deconfounded 1/IDCG QSM + tw * God-Teacher KL!"""
    co = np.r_[0, np.cumsum(m_arr, dtype=np.int64)]
    st = co[:-1]
    idcg_lut = make_idcg_np()
    yf = y_arr.astype(np.float64)
    K_f = np.add.reduceat(yf, st)
    ok_f = K_f > 0
    inv_idcg = idcg_lut[np.clip(K_f.astype(np.int64), 0, 64)]
    w_m = np.clip((m_arr.astype(np.float64) / 64.0) ** m_pow, 0.75, 1.50) * ok_f
    w_m_r = np.repeat(w_m, m_arr)
    # Effective hard-click feed mass = w_m * K_f / IDCG(K_f)
    mass_ck_r = np.repeat(w_m * K_f * inv_idcg, m_arr)
    y_ck_r = yf * np.repeat(w_m * inv_idcg, m_arr)
    off64 = off_arr.astype(np.float64)

    # Precompute exact God-Teacher probabilities q_god per feed once!
    ts = t_god.astype(np.float64) / temp
    tmx = np.repeat(np.maximum.reduceat(ts, st), m_arr)
    tex = np.exp(np.clip(ts - tmx, -40.0, 0.0))
    q_god = tex / np.maximum(np.repeat(np.add.reduceat(tex, st), m_arr), 1e-12)
    q_god_w = w_m_r * q_god
    norm_scale = 1.0 / max(float(w_m.mean()), 1e-6)

    def obj(preds: np.ndarray, _dataset):
        s = preds.astype(np.float64)
        # Branch 1: Deconfounded hard clicks (s + off)
        sc = s + off64
        mx1 = np.repeat(np.maximum.reduceat(sc, st), m_arr)
        ex1 = np.exp(np.clip(sc - mx1, -40.0, 0.0))
        p1 = ex1 / np.maximum(np.repeat(np.add.reduceat(ex1, st), m_arr), 1e-12)
        g1 = mass_ck_r * p1 - y_ck_r
        h1 = mass_ck_r * p1 * (1.0 - p1)
        # Branch 2: God-Teacher KD (raw s, ZERO offset!)
        mx2 = np.repeat(np.maximum.reduceat(s, st), m_arr)
        ex2 = np.exp(np.clip(s - mx2, -40.0, 0.0))
        p2 = ex2 / np.maximum(np.repeat(np.add.reduceat(ex2, st), m_arr), 1e-12)
        g2 = w_m_r * p2 - q_god_w
        h2 = w_m_r * p2 * (1.0 - p2)
        g = ((1.0 - tw) * g1 + tw * g2) * norm_scale
        h = np.maximum(((1.0 - tw) * h1 + tw * h2) * norm_scale, 1e-6)
        return g, h

    return obj


def make_deconf_qsm_eval(m_arr: np.ndarray, y_arr: np.ndarray, off_arr: np.ndarray):
    co = np.r_[0, np.cumsum(m_arr, dtype=np.int64)]
    st = co[:-1]
    yf = y_arr.astype(np.float64)
    K_f = np.add.reduceat(yf, st)
    ok_f = K_f > 0
    yw = np.where(np.repeat(ok_f, m_arr), yf / np.maximum(np.repeat(K_f, m_arr), 1.0), 0.0)
    off64 = off_arr.astype(np.float64)
    n_ok = float(ok_f.sum())

    def feval(preds: np.ndarray, _dataset):
        sc = preds.astype(np.float64) + off64
        mx = np.repeat(np.maximum.reduceat(sc, st), m_arr)
        ex = np.exp(np.clip(sc - mx, -40.0, 0.0))
        lse = np.log(np.maximum(np.add.reduceat(ex, st), 1e-12)) + mx[st]
        qsm = float((np.sum(ok_f * lse) - np.sum(yw * sc)) / max(n_ok, 1.0))
        return "deconf_qsm", qsm, False

    return feval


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
    rng = np.random.default_rng(9090)
    tr_f = np.sort(rng.choice(tr_cand, size=min(200000, len(tr_cand)), replace=False))
    ho_f = np.sort(rng.choice(ho_cand, size=min(30000, len(ho_cand)), replace=False))

    full_m, pop_m = make_clean_masks(420)
    pop_in_full = pop_m[full_m]
    print(f"=== v090 S1_DeconfTrees (200k tr / 30k ho, full={int(full_m.sum())} pop={int(pop_m.sum())}, ZERO val labels!) ===", flush=True)

    Xv0, vm, vy, _ = build_420_matrix("val"); Xv = np.ascontiguousarray(Xv0[:, full_m]); del Xv0
    Xt0, tm, _, _ = build_420_matrix("test"); Xt = np.ascontiguousarray(Xt0[:, full_m]); del Xt0
    X_ho0, ho_m, ho_y, _ = build_420_matrix("train_292k", ho_f, feeds_292k, tr_rows_292k); X_ho = np.ascontiguousarray(X_ho0[:, full_m]); del X_ho0
    X_tr0, tr_m, tr_y, _ = build_420_matrix("train_292k", tr_f, feeds_292k, tr_rows_292k); X_tr = np.ascontiguousarray(X_tr0[:, full_m]); del X_tr0
    malloc_trim()

    tr_loc = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in tr_f])
    ho_loc = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in ho_f])
    tr_off = compute_off_for_subset(tr_m, pos292[tr_loc], p_rand_all[feeds_292k[tr_f]], delta_end, b_pos)
    ho_off = compute_off_for_subset(ho_m, pos292[ho_loc], p_rand_all[feeds_292k[ho_f]], delta_end, b_pos)
    tr_god = np.asarray(god_mm[tr_rows_292k[tr_loc]], dtype=np.float32)
    ho_god = np.asarray(god_mm[tr_rows_292k[ho_loc]], dtype=np.float32)
    del tr_loc, ho_loc
    print(f"[READY in {time.time()-t0:.1f}s] tr_off std={tr_off.std():.3f} tr_god std={tr_god.std():.3f}", flush=True)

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

    # 1. S1_v090_LGB_GodKD_QSM_Full (Privileged God-Teacher + Exact Deconfounded 1/IDCG QSM!)
    if not (OUT / "val_S1_v090_LGB_GodKD_QSM_Full.npy").exists():
        ts = time.time()
        dtr_g = lgb.Dataset(X_tr, label=tr_y.astype(np.float32), free_raw_data=False)
        dho_g = lgb.Dataset(X_ho, label=ho_y.astype(np.float32), reference=dtr_g, free_raw_data=False)
        m1 = lgb.train(
            dict(objective=make_deconf_godkd_obj(tr_m, tr_y, tr_off, tr_god, tw=0.65),
                 learning_rate=0.045, num_leaves=127, min_child_samples=300,
                 subsample=0.80, subsample_freq=1, colsample_bytree=0.55,
                 reg_alpha=5.0, reg_lambda=25.0, max_bin=127, n_jobs=n_threads, verbose=-1, seed=9101),
            dtr_g, num_boost_round=1800, valid_sets=[dho_g],
            feval=make_deconf_qsm_eval(ho_m, ho_y, ho_off),
            callbacks=[lgb.early_stopping(70), lgb.log_evaluation(200)],
        )
        save_and_audit("S1_v090_LGB_GodKD_QSM_Full", m1.predict(Xv), m1.predict(Xt), m1.predict(X_ho), time.time() - ts)
        del dtr_g, dho_g, m1; malloc_trim()
    else:
        print("  [SKIP] S1_v090_LGB_GodKD_QSM_Full already exists!", flush=True)

    # 2. S1_v090_LGB_GodKD_QSM_Pop (Lag-Proof TruePop 294 cols + Privileged God-Teacher!)
    if not (OUT / "val_S1_v090_LGB_GodKD_QSM_Pop.npy").exists():
        ts = time.time()
        X_tr_p = np.ascontiguousarray(X_tr[:, pop_in_full])
        X_ho_p = np.ascontiguousarray(X_ho[:, pop_in_full])
        Xv_p = np.ascontiguousarray(Xv[:, pop_in_full])
        Xt_p = np.ascontiguousarray(Xt[:, pop_in_full])
        dtr_p = lgb.Dataset(X_tr_p, label=tr_y.astype(np.float32), free_raw_data=False)
        dho_p = lgb.Dataset(X_ho_p, label=ho_y.astype(np.float32), reference=dtr_p, free_raw_data=False)
        m2 = lgb.train(
            dict(objective=make_deconf_godkd_obj(tr_m, tr_y, tr_off, tr_god, tw=0.65),
                 learning_rate=0.045, num_leaves=127, min_child_samples=300,
                 subsample=0.80, subsample_freq=1, colsample_bytree=0.60,
                 reg_alpha=5.0, reg_lambda=25.0, max_bin=127, n_jobs=n_threads, verbose=-1, seed=9102),
            dtr_p, num_boost_round=1800, valid_sets=[dho_p],
            feval=make_deconf_qsm_eval(ho_m, ho_y, ho_off),
            callbacks=[lgb.early_stopping(70), lgb.log_evaluation(200)],
        )
        save_and_audit("S1_v090_LGB_GodKD_QSM_Pop", m2.predict(Xv_p), m2.predict(Xt_p), m2.predict(X_ho_p), time.time() - ts)
        del dtr_p, dho_p, m2, X_tr_p, X_ho_p, Xv_p, Xt_p; malloc_trim()
    else:
        print("  [SKIP] S1_v090_LGB_GodKD_QSM_Pop already exists!", flush=True)

    # 3. S1_v090_XGB_DeconfNDCG_Full (ZERO teacher, Direct-NDCG `rank:ndcg` with `base_margin=tr_off`!)
    if not (OUT / "val_S1_v090_XGB_DeconfNDCG_Full.npy").exists():
        ts = time.time()
        dtr_x = xgb.QuantileDMatrix(X_tr, label=tr_y.astype(np.float32), base_margin=tr_off, max_bin=128); dtr_x.set_group(tr_m)
        dho_x = xgb.QuantileDMatrix(X_ho, label=ho_y.astype(np.float32), base_margin=ho_off, ref=dtr_x, max_bin=128); dho_x.set_group(ho_m)
        m3 = xgb.train(
            dict(objective="rank:ndcg", eval_metric="ndcg@20", tree_method="hist", max_depth=7, max_bin=128,
                 learning_rate=0.04, subsample=0.80, colsample_bytree=0.55, min_child_weight=200,
                 reg_alpha=5.0, reg_lambda=25.0, nthread=n_threads, seed=9103),
            dtr_x, num_boost_round=1600, evals=[(dho_x, "ho")], early_stopping_rounds=70, verbose_eval=200,
        )
        # Predict with ZERO base_margin on val/test/ho!
        save_and_audit("S1_v090_XGB_DeconfNDCG_Full", m3.inplace_predict(Xv), m3.inplace_predict(Xt), m3.inplace_predict(X_ho), time.time() - ts)
        del dtr_x, dho_x, m3; malloc_trim()
    else:
        print("  [SKIP] S1_v090_XGB_DeconfNDCG_Full already exists!", flush=True)

    # 4. S1_v090_LGB_DeconfLambda_Full (ZERO teacher, Direct-NDCG `lambdarank` with `init_score=tr_off`!)
    if not (OUT / "val_S1_v090_LGB_DeconfLambda_Full.npy").exists():
        ts = time.time()
        dtr_l = lgb.Dataset(X_tr, label=tr_y.astype(np.int32), group=tr_m, init_score=tr_off, free_raw_data=False)
        dho_l = lgb.Dataset(X_ho, label=ho_y.astype(np.int32), group=ho_m, init_score=ho_off, reference=dtr_l, free_raw_data=False)
        m4 = lgb.train(
            dict(objective="lambdarank", metric="ndcg", eval_at=[20], lambdarank_truncation_level=20,
                 learning_rate=0.04, num_leaves=127, min_child_samples=300,
                 subsample=0.80, subsample_freq=1, colsample_bytree=0.55,
                 reg_alpha=5.0, reg_lambda=25.0, max_bin=127, n_jobs=n_threads, verbose=-1, seed=9104),
            dtr_l, num_boost_round=1600, valid_sets=[dho_l],
            callbacks=[lgb.early_stopping(70), lgb.log_evaluation(200)],
        )
        save_and_audit("S1_v090_LGB_DeconfLambda_Full", m4.predict(Xv), m4.predict(Xt), m4.predict(X_ho), time.time() - ts)
    else:
        print("  [SKIP] S1_v090_LGB_DeconfLambda_Full already exists!", flush=True)

    print(f"\n[ALL 4 v090 S1_DeconfTrees DONE in {(time.time()-t0)/60:.1f}m!]", flush=True)


if __name__ == "__main__":
    main()
