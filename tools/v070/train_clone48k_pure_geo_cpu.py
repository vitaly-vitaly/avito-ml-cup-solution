#!/usr/bin/env python3
"""E13b: `CLONE-48K` PURE TOP-128 SLATE-GEOMETRY & NEAR-DUP CANNIBALIZATION RERANKER (100% ZERO VAL LABELS, ZERO STAGE-2 OVERLAP!).

Scientific fix after E13:
  - In E13, putting Stage-2 physics (`v060_40c`, `crowd8`, `lgv3`) into CLONE-48K caused trees to re-learn Stage-2
    signals that `v070_solo_s2` already contains (creating double-counting + `xgb` scale jump `dz=0.22`).
  - Meanwhile, `v070_solo_s2` is 100% BLIND to Top-128 Slate Geometry & Near-Duplicate Cannibalization!
  - Here we train `LGB-QSM + LGB-ET-QSM + CB-QSM` on `48,951` exact-test-density `CLONE-48K` feeds using ONLY
    strictly distribution-invariant Top-128 Intra-Slate Geometry (`30` cols: `bs_z`, `gap_top1/2`, `p_sm`, `rk`,
    `max_hi_cos`, `cnt_hi85/92`, `gap_hi_dup85/92`, `max_hi_sc`, `mean_cos_t5`, `max_cos_t3`, `rk_in_cat`,
    `gap_best_cat`, `psum_c`, `cnt_c`, `same_top1_cat`, `log1p(M)`, `ent`, `t12_gap`, `f5n`, `same_f2/f1/f4_hi`)!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from catboost import CatBoostRanker, Pool
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ASSETS = ROOT / "scratch/v070_assets"
sys.path.insert(0, str(ASSETS))
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
TG = ASSETS / "transgraph_v1"
OUT = ASSETS / "clone48k_universal_sniper"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_v045_muon_fusion import hit_at_1
from tools.make_sub_v043 import fc
from train_clone48k_universal_sniper_cpu import build_universal_top128, load_qsm_cpp, malloc_trim


def main():
    t0 = time.time()
    m292 = np.load(TG / "train_292k_m.npy").astype(np.int32)
    y292 = np.load(TG / "train_292k_y.npy").astype(np.int8)
    ws = np.load(TG / "train_292k_win_shard.npy").astype(np.int32)
    co292 = np.r_[0, np.cumsum(m292, dtype=np.int64)]
    ho_f = np.flatnonzero((ws >= 0) & ((ws % 6) == 0))
    ho_rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in ho_f])
    ho_m = m292[ho_f]; ho_y = y292[ho_rows]; ho_win = ws[ho_f] // 6

    # Calibrated 10-model base on CLONE-48K (strictly fit on win != 3!)
    pr_ho = fc(np.load(TG / "train_292k_l6m6_prior.npy")[ho_rows].astype(np.float64), ho_m)
    base_parts = [pr_ho]
    for p_rel in [
        "s1_gbdt_384/clone48k_S1_LGB_384_Full_g16v3.npy", "s1_gbdt_384/clone48k_S1_XGB_384_Full_g16v3.npy",
        "s1_gbdt_384/clone48k_S1_LGB_274_Poplight.npy", "r11_v070_orth/clone48k_R11_LGB_Full_g16v3.npy",
        "r11_v070_orth/clone48k_R11_LGB_Poplight.npy", "r11_v070_orth/clone48k_R12_XGB_Full_g16v3.npy",
        "r11_v070_orth/clone48k_R12_CB_Full_g16v3.npy", "cplg_v16_master/clone48k_v16_master_lgb.npy",
        "cplg_v17_bp2_ens3/clone48k_v17_bp2_ens3.npy",
    ]:
        p = ASSETS / p_rel
        if p.exists():
            base_parts.append(fc(np.load(p).astype(np.float64), ho_m))
    B_ho = np.column_stack(base_parts)
    co_ho = np.r_[0, np.cumsum(ho_m, dtype=np.int64)]
    pos_ho = np.add.reduceat(ho_y.astype(np.int32), co_ho[:-1]) > 0
    cal_f = np.flatnonzero((ho_win != 3) & pos_ho)
    cal_r = np.concatenate([np.arange(co_ho[f], co_ho[f + 1], dtype=np.int64) for f in cal_f])
    mc_cal = ho_m[cal_f]; st_cal = np.r_[0, np.cumsum(mc_cal, dtype=np.int64)][:-1]
    Bc = B_ho[cal_r]; yc = ho_y[cal_r].astype(np.float64)
    yp = yc / np.repeat(np.maximum(np.add.reduceat(yc, st_cal), 1.0), mc_cal)
    nf = float(len(mc_cal))
    def cal_lg(w):
        s = Bc @ w
        mx = np.repeat(np.maximum.reduceat(s, st_cal), mc_cal)
        ex = np.exp(np.clip(s - mx, -50.0, 0.0))
        p = ex / np.maximum(np.repeat(np.add.reduceat(ex, st_cal), mc_cal), 1e-12)
        lse = np.log(np.maximum(np.add.reduceat(ex, st_cal), 1e-12)) + mx[st_cal]
        return (np.sum(lse) - np.sum(yp * s)) / nf + 1e-3 * float(np.dot(w, w)), (Bc.T @ (p - yp)) / nf + 2e-3 * w
    w0 = np.zeros(B_ho.shape[1]); w0[0] = 0.8
    w_cal = minimize(cal_lg, w0, jac=True, method="L-BFGS-B", bounds=[(0.0, 2.0)] * B_ho.shape[1], options={"maxiter": 60}).x
    base_ho = fc(B_ho @ w_cal, ho_m).astype(np.float32)
    del B_ho, Bc, base_parts; malloc_trim()

    # PURE 30-col Top-128 Slate Geometry (ZERO extra Stage-2 overlap cols!)
    f5_ho = np.column_stack([np.load(TG / f"train_292k_f{k}.npy", mmap_mode="r")[ho_rows] for k in (1, 2, 3, 4, 5)]).astype(np.float32)
    cat_ho = np.load(TG / "train_292k_cat.npy", mmap_mode="r")[ho_rows].astype(np.int32)
    ei_ho = np.load(TG / "train_292k_eidx_compact.npy", mmap_mode="r")[ho_rows].astype(np.int64)
    emb_ho = np.load(TG / "train_292k_emb_compact.npy", mmap_mode="r")
    ho_tbl = build_universal_top128("clone48k", ho_m, ho_y, base_ho, np.zeros((len(base_ho), 0), dtype=np.float32), f5_ho, cat_ho, ei_ho, emb_ho, K=128)
    del f5_ho, cat_ho, ei_ho; malloc_trim()

    base_v = np.load(ASSETS / "v070_anchors/val_v070_solo_s2.npy").astype(np.float32)
    base_t = np.load(ASSETS / "v070_anchors/test_v070_solo_s2.npy").astype(np.float32)

    def build_vt(sp, bs):
        sd = NN / sp
        m = np.load(sd / "m.npy").astype(np.int32)
        y = np.load(sd / "target.npy").astype(np.int8) if (sd / "target.npy").exists() else None
        f5 = np.column_stack([np.load(F32 / f"{sp}_f{k}.npy").astype(np.float32) for k in (1, 2, 3, 4, 5)])
        cat = np.load(sd / "category_id.npy").astype(np.int32)
        ei = np.load(sd / "item_id__embedding_idx.npy").astype(np.int64)
        meta = json.loads((ROOT / f"data/competition/{sp}/item_embeddings/data.meta").read_text())
        emb = np.memmap(ROOT / f"data/competition/{sp}/item_embeddings/data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))
        return build_universal_top128(sp, m, y, bs, np.zeros((len(bs), 0), dtype=np.float32), f5, cat, ei, emb, K=128)

    val_tbl = build_vt("val", base_v)
    tst_tbl = build_vt("test", base_t)

    co_h = np.r_[0, np.cumsum(ho_tbl["groups"], dtype=np.int64)]
    pos_h = np.add.reduceat(ho_tbl["y"].astype(np.int32), co_h[:-1]) > 0
    tr_f = np.flatnonzero((ho_win != 3) & pos_h); va_f = np.flatnonzero((ho_win == 3) & pos_h)
    tr_r = np.concatenate([np.arange(co_h[f], co_h[f + 1], dtype=np.int64) for f in tr_f])
    va_r = np.concatenate([np.arange(co_h[f], co_h[f + 1], dtype=np.int64) for f in va_f])
    g_tr, g_va = ho_tbl["groups"][tr_f], ho_tbl["groups"][va_f]
    X_tr, y_tr, b_tr = ho_tbl["X"][tr_r], ho_tbl["y"][tr_r], ho_tbl["base"][tr_r]
    X_va, y_va, b_va = ho_tbl["X"][va_r], ho_tbl["y"][va_r], ho_tbl["base"][va_r]
    del ho_tbl; malloc_trim()

    obj_lgb, _ = load_qsm_cpp(g_tr, y_tr, threads=8)
    eval_va = lambda preds, _d: ("qsm", float(qsm_loss_np(preds.astype(np.float64), y_va.astype(np.int8), g_va, g_va > 0)), False)

    vm, vy = val_tbl["m"], np.load(NN / "val/target.npy").astype(np.int8)
    _, _, late_v = val_splits(str(NN))
    co_v = np.r_[0, np.cumsum(vm, dtype=np.int64)]
    viid = np.load(NN / "val/item_id.npy"); hte = np.load(NN / "test/history__item_id.npy")
    in_th = np.isin(viid, np.unique(hte[hte > 0]))
    cln_f = ~np.array([(in_th[co_v[i]:co_v[i + 1]] & (vy[co_v[i]:co_v[i + 1]] > 0)).any() for i in range(len(vm))])
    nd0 = ndcg_by_group(vy, base_v.astype(np.float64), vm, (None,))["ndcg"]
    q0 = float(qsm_loss_np(base_v.astype(np.float64), vy, vm, vm > 0))
    qc0 = float(qsm_loss_np(base_v.astype(np.float64), vy, vm, cln_f))
    ql0 = float(qsm_loss_np(base_v.astype(np.float64), vy, vm, late_v))

    dv, dt = {}, {}
    for nm, et, seed in [("geo_lgb", False, 1311), ("geo_et", True, 1312)]:
        dtr = lgb.Dataset(X_tr, label=y_tr, init_score=b_tr.astype(np.float64), free_raw_data=False)
        dva = lgb.Dataset(X_va, label=y_va, init_score=b_va.astype(np.float64), reference=dtr, free_raw_data=False)
        bst = lgb.train(
            dict(objective=obj_lgb, boosting_type="gbdt", extra_trees=et, num_leaves=23, max_depth=5,
                 min_data_in_leaf=500, learning_rate=0.025, feature_fraction=0.70, bagging_fraction=0.80,
                 bagging_freq=1, lambda_l2=100.0, max_bin=127, num_threads=8, seed=seed, verbose=-1),
            dtr, num_boost_round=800, valid_sets=[dva], valid_names=["w3"],
            feval=eval_va, callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        bi = bst.best_iteration
        av = np.zeros(len(base_v), dtype=np.float32); at = np.zeros(len(base_t), dtype=np.float32)
        av[val_tbl["row_idx"]] = np.clip(bst.predict(val_tbl["X"], num_iteration=bi), -0.8, 0.8)
        at[tst_tbl["row_idx"]] = np.clip(bst.predict(tst_tbl["X"], num_iteration=bi), -0.8, 0.8)
        dv[nm], dt[nm] = av, at
        print(f"  [{nm} bi={bi}] w3 best_qsm={bst.best_score['w3']['qsm']:.5f}", flush=True)

    qid_tr = np.repeat(np.arange(len(g_tr), dtype=np.int32), g_tr)
    qid_va = np.repeat(np.arange(len(g_va), dtype=np.int32), g_va)
    cb = CatBoostRanker(loss_function="QuerySoftMax", eval_metric="QuerySoftMax",
                        iterations=500, learning_rate=0.05, depth=5, l2_leaf_reg=60.0,
                        random_seed=1313, thread_count=8, early_stopping_rounds=50, verbose=False)
    cb.fit(Pool(X_tr, label=y_tr, group_id=qid_tr, baseline=b_tr),
           eval_set=Pool(X_va, label=y_va, group_id=qid_va, baseline=b_va), use_best_model=True)
    av = np.zeros(len(base_v), dtype=np.float32); at = np.zeros(len(base_t), dtype=np.float32)
    av[val_tbl["row_idx"]] = np.clip(cb.predict(val_tbl["X"]), -0.8, 0.8)
    at[tst_tbl["row_idx"]] = np.clip(cb.predict(tst_tbl["X"]), -0.8, 0.8)
    dv["geo_cb"], dt["geo_cb"] = av, at
    print(f"  [geo_cb bi={cb.get_best_iteration()}]", flush=True)

    # Also blend in previous full-cb (`val_clone48k_cb_qsm.npy`) if it exists!
    dv["univ_ens"] = (dv["geo_lgb"] + dv["geo_et"] + dv["geo_cb"]) / 3.0
    dt["univ_ens"] = (dt["geo_lgb"] + dt["geo_et"] + dt["geo_cb"]) / 3.0

    for k in ("geo_lgb", "geo_et", "geo_cb", "univ_ens"):
        np.save(OUT / f"val_clone48k_{k}.npy", dv[k].astype(np.float32))
        np.save(OUT / f"test_clone48k_{k}.npy", dt[k].astype(np.float32))
        sv = base_v.astype(np.float64) + dv[k].astype(np.float64)
        nd = ndcg_by_group(vy, sv, vm, (None,))["ndcg"]
        q = float(qsm_loss_np(sv, vy, vm, vm > 0))
        qc = float(qsm_loss_np(sv, vy, vm, cln_f))
        ql = float(qsm_loss_np(sv, vy, vm, late_v))
        h1 = hit_at_1(vy, sv, vm, vm > 0)
        par = 100.0 * dt[k].std() / max(dv[k].std(), 1e-8)
        print(
            f"  [PURE-GEO {k:9s}] ALL={nd.mean():.5f} ({nd.mean()-nd0.mean():+.5f}) CLN={nd[cln_f].mean()-nd0[cln_f].mean():+.5f} "
            f"LA={nd[late_v].mean()-nd0[late_v].mean():+.5f} M>80={nd[vm>80].mean()-nd0[vm>80].mean():+.5f} | "
            f"dQ={q-q0:+.5f} dQc={qc-qc0:+.5f} dQl={ql-ql0:+.5f} H1={h1:.5f} | dz={dv[k].std():.4f} par={par:.1f}%",
            flush=True,
        )
    print(f"[DONE PURE-GEO CLONE-48K in {(time.time()-t0)/60:.1f}m!]", flush=True)


if __name__ == "__main__":
    main()
