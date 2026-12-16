#!/usr/bin/env python3
"""BREAKTHROUGH ENGINE D: `Tree Sniper v5 Top-128` — Unified Seed-42 4-Family Exact-QSM Stage-3 Meta-Reranker!

Fixes EVERY verified Stage-3 bottleneck in `v060` (`Tree Sniper v4` + `Top-64 Meta v3`):
  1. EXPANDS HORIZON FROM Top-64 -> Top-128 (`--K 128`): fixes the `M > 80` blind spot (51.3% of all NDCG loss!).
  2. STRICTLY UNIFIED `seed=42` 5-FOLD SPLITTER (`val_folds42.npy`, IDENTICAL to `v070` Stage-2 -> ZERO cross-stage OOF fold-leakage!).
  3. BRAND-NEW v070 PANEL & SIGNALS:
       - Pure Non-Neural Stage-1 (`S1_LGB_384_Full_g16v3`, `S1_LGB_274_Poplight`) + neural disagreements
       - `R11_v070_ORTH_g16v3`, `v14_ens`, `CP_LG_v16_Master`, granular `lgv3` (`fav/sim/feed/contact/order/exp_away/cov`), `crowd8`
       - Clean `g16_v3_clean - g16_old` zero-lag delta
       - Explicit Near-Dup Cannibalization (`gap_hi_dup85`, `gap_hi_dup92`, `same_f2_hi_cnt`, `same_f1_cat_hi_cnt`, `f4_burst_cnt`)!
  4. 4 ORTHOGONAL EXACT-QSM TREE FAMILIES (`lgb_qsm5`, `lgb_et_qsm5`, `xgb_qsm5`, `cb_qsm5`)
     strictly <=8 CPU threads, early-stopped on smooth QSM + strict Forward Chronological (`fit+tune -> late`) audit!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostRanker, Pool

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
SCRATCH = ROOT / "scratch/gpu_v060"
ASSETS = ROOT / "scratch/v070_assets"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_v045_muon_fusion import hit_at_1
from tools.make_sub_v043 import fc
from tools.plateau_lib import ld as plateau_ld, paired


def open_emb(split: str) -> np.ndarray:
    d = ROOT / "data/competition" / split / "item_embeddings"
    meta = json.loads((d / "data.meta").read_text())
    return np.memmap(d / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))


def build_top_k_table(split: str, base_s: np.ndarray, panel_x: np.ndarray, fctx: np.ndarray, K: int = 128):
    t0 = time.time()
    sd = NN / split
    m = np.load(sd / "m.npy").astype(np.int32)
    cat = np.load(sd / "category_id.npy").astype(np.int32)
    ei = np.load(sd / "item_id__embedding_idx.npy").astype(np.int64)
    y = np.load(sd / "target.npy").astype(np.float32) if (sd / "target.npy").exists() else None
    emb = open_emb(split)
    f5 = np.column_stack([np.load(F32 / f"{split}_f{k}.npy").astype(np.float32) for k in (1, 2, 3, 4, 5)])

    # Rich zero-leak extra packs + brand-new g16_v3_clean refresh delta!
    g16_v3 = np.load(ASSETS / f"g16_v3_clean/{split}_g16.npy").astype(np.float32)
    g16_old = np.load(f"/data/avito_v042/global16/{split}_g16.npy").astype(np.float32)
    g16_delta = np.clip(g16_v3 - g16_old, -5.0, 5.0)[:, [0, 2, 3, 6, 9, 11, 13, 14]]

    behav3 = np.load(SCRATCH / f"outputs/behav_metric/{split}_behav12.npy").astype(np.float32)[:, [6, 7, 8]]
    found5 = np.load(SCRATCH / f"outputs/foundation_rope_584m/{split}_found12.npy").astype(np.float32)[:, [0, 1, 4, 6, 8]]
    pos_coec8 = np.load(SCRATCH / f"v060_feats_fp16/{split}_pos_coec10.npy").astype(np.float32)[:, [0, 1, 2, 3, 4, 5, 6, 9]]

    packs = [
        panel_x.astype(np.float32),
        g16_delta,
        behav3, found5, pos_coec8,
        np.load(SCRATCH / f"v060_feats_fp16/{split}_behav_ind.npy").astype(np.float32),
        np.load(SCRATCH / f"v060_feats_fp16/{split}_ind_ex10.npy").astype(np.float32),
        np.load(SCRATCH / f"v060_feats_fp16/{split}_slatephys11.npy").astype(np.float32),
        np.load(SCRATCH / f"v060_feats_fp16/{split}_fdecomp6.npy").astype(np.float32),
        np.load(SCRATCH / f"v060_feats_fp16/{split}_markov4.npy").astype(np.float32),
        np.load(SCRATCH / f"v060_feats_fp16/{split}_ui_ind6.npy").astype(np.float32),
        np.load(SCRATCH / f"v060_feats_fp16/{split}_sem_markov.npy").astype(np.float32),
        np.load(SCRATCH / f"r7_v060_feats/{split}_v060_40c.npy").astype(np.float32)[:, 33:40],
        np.load(SCRATCH / f"v060_feats_fp16/{split}_cat_horizon6.npy").astype(np.float32),
        np.load(f"/data/avito_v045/hivaze_feats/{split}/ctx21_f32.npy").astype(np.float32),
        np.load(f"/data/avito_v045/hivaze_feats/{split}/covis3_f32.npy").astype(np.float32),
        np.load(ROOT / f"runs/v042/graph_svd64/{split}_graph_svd64.npy").astype(np.float32),
    ]
    if (ASSETS / f"hgran20_v1/{split}_hgran20.npy").exists():
        packs.append(np.load(ASSETS / f"hgran20_v1/{split}_hgran20.npy").astype(np.float32)[:, [0, 1, 2, 3, 4, 6, 7, 8, 10, 11, 12, 15, 19]])
    if (ASSETS / f"clone48k_universal_sniper/{split}_clone48k_univ_ens.npy").exists():
        packs.append(np.load(ASSETS / f"clone48k_universal_sniper/{split}_clone48k_univ_ens.npy").astype(np.float32)[:, None])
    # Explicit row-level has_fut + cross-paradigm disagreement (S1_GBDT vs Neural, Poplight vs Full)
    has_arr = plateau_ld(f"A_has_{'v' if split == 'val' else 't'}").astype(np.float32)
    h_arr = np.load(sd / "h.npy").astype(np.int32)
    h0_row = np.repeat((h_arr == 0).astype(np.float32), m)
    lm_row = np.repeat(np.log1p(m.astype(np.float32)), m)
    # Panel layout (66 cols): 0..3=FT_NI, 4=MT20, 5..7=Pop, 8=NI2_POP, 20..22=S1_GBDT
    nn_ref = 0.35 * panel_x[:, 0] + 0.25 * panel_x[:, 1] + 0.20 * panel_x[:, 4] + 0.20 * panel_x[:, 5]
    gbdt_ref = 0.45 * panel_x[:, 20] + 0.35 * panel_x[:, 21] + 0.20 * panel_x[:, 22]
    pop_ref = 0.40 * panel_x[:, 5] + 0.30 * panel_x[:, 6] + 0.30 * panel_x[:, 8]
    full_ref = 0.40 * panel_x[:, 0] + 0.30 * panel_x[:, 1] + 0.30 * panel_x[:, 4]
    packs.append(np.column_stack([
        has_arr,
        base_s * has_arr,
        base_s * lm_row,
        base_s * h0_row,
        gbdt_ref - nn_ref,
        pop_ref - full_ref,
    ]).astype(np.float32))
    extra_x = np.hstack([np.nan_to_num(p if p.ndim == 2 else p[:, None], nan=0.0, posinf=0.0, neginf=0.0) for p in packs]).astype(np.float32)

    # 30 intra-feed geometry + explicit near-dup cannibalization + cluster cols!
    N_GEO = 30
    d_fctx = fctx.shape[1]
    d_tot = N_GEO + extra_x.shape[1] + d_fctx
    n_feeds = len(m)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    groups = np.minimum(m, K).astype(np.int32)
    total_rows = int(groups.sum())

    X = np.empty((total_rows, d_tot), dtype=np.float32)
    row_idx = np.empty(total_rows, dtype=np.int64)
    base_top = np.empty(total_rows, dtype=np.float32)
    y_top = np.empty(total_rows, dtype=np.float32) if y is not None else None
    qid_top = np.empty(total_rows, dtype=np.int32)

    pos = 0
    for f in range(n_feeds):
        s, e = int(co[f]), int(co[f + 1])
        M = e - s
        kk = int(groups[f])
        bf = base_s[s:e]
        ord_f = np.argsort(-bf, kind="mergesort")
        sel = s + ord_f[:kk]
        bs = base_s[sel].astype(np.float32)

        row_idx[pos:pos + kk] = sel
        base_top[pos:pos + kk] = bs
        qid_top[pos:pos + kk] = f
        if y is not None:
            y_top[pos:pos + kk] = y[sel]

        eif = ei[sel]
        has_e = eif >= 0
        em = np.asarray(emb[np.maximum(eif, 0)], dtype=np.float32)
        em /= np.maximum(np.linalg.norm(em, axis=1, keepdims=True), 1e-6)
        em *= has_e[:, None].astype(np.float32)
        cos_m = em @ em.T
        cats = cat[sel]
        same_c = cats[:, None] == cats[None, :]
        upper = np.triu(np.ones((kk, kk), dtype=bool), k=1).T
        rk = np.arange(kk, dtype=np.float32)

        cos_hi = np.where(upper, cos_m, -2.0)
        max_hi_cos = np.where(rk > 0, np.maximum(cos_hi.max(axis=1), 0.0), 0.0)
        cnt_hi85 = (upper & (cos_m > 0.85)).sum(axis=1).astype(np.float32)
        cnt_hi92 = (upper & (cos_m > 0.92)).sum(axis=1).astype(np.float32)
        cos_hi_sc = np.where(upper & same_c, cos_m, -2.0)
        max_hi_sc = np.where(rk > 0, np.maximum(cos_hi_sc.max(axis=1), 0.0), 0.0)

        # Explicit Near-Dup Cannibalization: gap to strongest higher-ranked dup85 / dup92!
        hi_bs_85 = np.where(upper & (cos_m > 0.85), bs[None, :], -1e6).max(axis=1)
        gap_hi_dup85 = np.where(cnt_hi85 > 0, bs - hi_bs_85, 0.0)
        hi_bs_92 = np.where(upper & (cos_m > 0.92), bs[None, :], -1e6).max(axis=1)
        gap_hi_dup92 = np.where(cnt_hi92 > 0, bs - hi_bs_92, 0.0)

        cos_ns = cos_m.copy(); np.fill_diagonal(cos_ns, -2.0)
        mean_cos_t5 = np.maximum(cos_ns[:, :min(5, kk)], -1.0).mean(axis=1)
        max_cos_t3 = np.maximum(cos_ns[:, :min(3, kk)].max(axis=1), 0.0)

        b_mean = float(bs.mean()); b_std = max(0.1, float(bs.std()))
        p_sm = np.exp(bs - bs[0]); p_sm /= p_sm.sum()
        ent = float(-(p_sm * np.log(np.maximum(p_sm, 1e-9))).sum())
        gap_top2 = bs - (bs[1] if kk > 1 else bs[0])
        t12_gap = float(bs[0] - (bs[1] if kk > 1 else bs[0]))

        rk_in_cat = np.zeros(kk, dtype=np.float32)
        gap_best_cat = np.zeros(kk, dtype=np.float32)
        uniq_c, inv_c, cnt_c = np.unique(cats, return_inverse=True, return_counts=True)
        psum_c = np.bincount(inv_c, weights=p_sm, minlength=len(uniq_c))
        seen_c: dict[int, tuple[int, float]] = {}
        for i in range(kk):
            c = int(cats[i])
            if c not in seen_c:
                seen_c[c] = (0, float(bs[i]))
            else:
                cp, bb = seen_c[c]; cp += 1; seen_c[c] = (cp, bb)
                rk_in_cat[i] = float(cp); gap_best_cat[i] = float(bs[i] - bb)

        f5s = f5[sel]
        f5n = np.clip((f5s - f5s.mean(0, keepdims=True)) / np.maximum(f5s.std(0, keepdims=True), 1e-4), -5.0, 5.0)
        # Intra-Top-K f2 region, (cat, f1) subcat, and f4 burst higher-ranked peer counts!
        same_f2_hi = (upper & (np.abs(f5s[:, 1:2] - f5s[None, :, 1]) < 1e-5) & (f5s[:, 1:2] > 1e-5)).sum(axis=1).astype(np.float32)
        same_f1_hi = (upper & same_c & (np.abs(f5s[:, 0:1] - f5s[None, :, 0]) < 1e-5)).sum(axis=1).astype(np.float32)
        same_f4_hi = (upper & (np.abs(f5s[:, 3:4] - f5s[None, :, 3]) < 1e-4)).sum(axis=1).astype(np.float32)

        blk = X[pos:pos + kk]
        blk[:, 0] = (bs - b_mean) / b_std
        blk[:, 1] = bs - bs[0]
        blk[:, 2] = gap_top2
        blk[:, 3] = p_sm
        blk[:, 4] = rk / float(K)
        blk[:, 5] = np.log1p(rk)
        blk[:, 6] = max_hi_cos
        blk[:, 7] = cnt_hi85
        blk[:, 8] = max_hi_sc
        blk[:, 9] = mean_cos_t5
        blk[:, 10] = max_cos_t3
        blk[:, 11] = rk_in_cat
        blk[:, 12] = gap_best_cat
        blk[:, 13] = psum_c[inv_c].astype(np.float32)
        blk[:, 14] = cnt_c[inv_c].astype(np.float32) / float(kk)
        blk[:, 15] = (cats == cats[0]).astype(np.float32)
        blk[:, 16] = np.log1p(float(M))
        blk[:, 17] = ent
        blk[:, 18] = t12_gap
        blk[:, 19:24] = f5n
        blk[:, 24] = cnt_hi92
        blk[:, 25] = gap_hi_dup85
        blk[:, 26] = gap_hi_dup92
        blk[:, 27] = np.log1p(same_f2_hi)
        blk[:, 28] = np.log1p(same_f1_hi)
        blk[:, 29] = np.log1p(same_f4_hi)

        ex = extra_x[sel]
        end_ex = N_GEO + extra_x.shape[1]
        blk[:, N_GEO:end_ex] = np.clip((ex - ex.mean(0, keepdims=True)) / np.maximum(ex.std(0, keepdims=True), 1e-4), -5.0, 5.0)
        blk[:, end_ex:] = fctx[f]
        pos += kk

    print(f"  [build_sniper5:{split:4s} K={K}] rows={total_rows:,} cols={d_tot} ({time.time()-t0:.1f}s)", flush=True)
    return {"X": X, "row_idx": row_idx, "base": base_top, "y": y_top, "qid": qid_top, "groups": groups, "m": m}


def slice_feeds(tbl: dict, fids: np.ndarray):
    g = tbl["groups"]
    co = np.r_[0, np.cumsum(g, dtype=np.int64)]
    rows = np.concatenate([np.arange(co[f], co[f + 1], dtype=np.int64) for f in fids])
    gf = g[fids]
    n_f = len(fids)
    qid = np.repeat(np.arange(n_f, dtype=np.int32), gf)
    co_s = np.r_[0, np.cumsum(gf, dtype=np.int64)]
    y_sub = tbl["y"][rows]
    pos_sum = np.bincount(qid, weights=y_sub.astype(np.float64), minlength=n_f)
    has_pos = pos_sum > 0.0
    yp = np.zeros(len(rows), dtype=np.float64)
    hp_row = has_pos[qid]
    yp[hp_row] = y_sub[hp_row].astype(np.float64) / pos_sum[qid[hp_row]]
    return {
        "X": tbl["X"][rows], "base": tbl["base"][rows], "y": y_sub, "yp": yp,
        "row_idx": tbl["row_idx"][rows], "groups": gf, "qid": qid, "co": co_s,
        "has_pos_row": hp_row, "n_pos": float(has_pos.sum()),
    }


def vec_qsm_obj(preds: np.ndarray, tr: dict):
    qid = tr["qid"]; starts = tr["co"][:-1]
    p64 = preds.astype(np.float64)
    gmax = np.maximum.reduceat(p64, starts)
    ex = np.exp(p64 - gmax[qid])
    prob = ex / np.add.reduceat(ex, starts)[qid]
    hp = tr["has_pos_row"]
    return np.where(hp, prob - tr["yp"], 0.0), np.where(hp, np.maximum(prob * (1.0 - prob), 1e-4), 1e-6)


def vec_qsm_loss(preds: np.ndarray, ev: dict) -> float:
    qid = ev["qid"]; starts = ev["co"][:-1]
    p64 = preds.astype(np.float64)
    gmax = np.maximum.reduceat(p64, starts)
    diff = p64 - gmax[qid]
    lse = np.log(np.add.reduceat(np.exp(diff), starts))
    hp = ev["has_pos_row"]
    return -float((ev["yp"][hp] * (diff[hp] - lse[qid[hp]])).sum()) / max(ev["n_pos"], 1.0)


def scatter_pred(base_full: np.ndarray, row_idx: np.ndarray, pred_top: np.ndarray, clip_delta: float = 1.6) -> np.ndarray:
    out = base_full.copy()
    delta = np.clip(pred_top.astype(np.float32) - base_full[row_idx], -clip_delta, clip_delta)
    out[row_idx] = base_full[row_idx] + delta
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v070_solo")
    ap.add_argument("--K", type=int, default=128)
    ap.add_argument("--n-seeds", type=int, default=3)
    a = ap.parse_args()

    t0 = time.time()
    anc_dir = ASSETS / "v070_anchors"
    out_dir = ASSETS / f"tree_sniper_v5_{a.tag}_k{a.K}"
    out_dir.mkdir(parents=True, exist_ok=True)

    base_v = np.load(anc_dir / f"val_{a.tag}_s2.npy").astype(np.float32)
    base_t = np.load(anc_dir / f"test_{a.tag}_s2.npy").astype(np.float32)
    panel_v = np.load(anc_dir / "val_v070_panel.npy")
    panel_t = np.load(anc_dir / "test_v070_panel.npy")
    fctx_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_fctx.npy")
    fctx_t = np.load(SCRATCH / "clean_anchors/test_gen10_final_fctx.npy")
    folds = np.load(anc_dir / "val_folds42.npy")

    vm = np.load(NN / "val/m.npy").astype(np.int32)
    vy = np.load(NN / "val/target.npy").astype(np.int8)
    tm = np.load(NN / "test/m.npy").astype(np.int32)
    uid_v = np.load(NN / "val/user_id.npy")
    fid_v = np.load(NN / "val/feed_id.npy")
    cl = np.where(uid_v > 0, uid_v, -1 - fid_v)
    fit_v, tune_v, late_v = val_splits(str(NN))
    all_v = vm > 0
    co_v = np.r_[0, np.cumsum(vm, dtype=np.int64)]

    # Exact CLEAN75 vs thLk25
    viid = np.load(NN / "val/item_id.npy")
    h_te = np.load(NN / "test/history__item_id.npy")
    in_th = np.isin(viid, np.unique(h_te[h_te > 0]))
    thlk_f = np.array([(in_th[co_v[i]:co_v[i + 1]] & (vy[co_v[i]:co_v[i + 1]] > 0)).any() for i in range(len(vm))])
    cln_f = ~thlk_f

    val_tbl = build_top_k_table("val", base_v, panel_v, fctx_v, K=a.K)
    test_tbl = build_top_k_table("test", base_t, panel_t, fctx_t, K=a.K)

    nd0 = ndcg_by_group(vy, base_v.astype(np.float64), vm, (None,))["ndcg"]
    q0 = float(qsm_loss_np(base_v.astype(np.float64), vy, vm, all_v))
    ql0 = float(qsm_loss_np(base_v.astype(np.float64), vy, vm, late_v))
    print(f"[BASE {a.tag} K={a.K}] ALL={nd0.mean():.5f} CLN={nd0[cln_f].mean():.5f} LA={nd0[late_v].mean():.5f} Q={q0:.5f} Ql={ql0:.5f}", flush=True)

    # Exclude deterministic hit_feed rows from Stage-3 training (P1.4 fix!)
    hits_v = plateau_ld("A_hits_v").astype(np.float32)
    hit_feed = np.add.reduceat((hits_v > 0.5).astype(np.int32), co_v[:-1]) > 0
    co_g = np.r_[0, np.cumsum(val_tbl["groups"], dtype=np.int64)]

    # Strict Forward Chronological check (fit+tune -> late) via LGB Exact-QSM!
    tr_fwd = slice_feeds(val_tbl, np.flatnonzero((fit_v | tune_v) & (~hit_feed)))
    va_fwd = slice_feeds(val_tbl, np.flatnonzero(late_v))
    dtr_fw = lgb.Dataset(tr_fwd["X"], label=tr_fwd["y"], init_score=tr_fwd["base"])
    dva_fw = lgb.Dataset(va_fwd["X"], label=va_fwd["y"], init_score=va_fwd["base"], reference=dtr_fw)
    bst_fw = lgb.train(
        dict(objective=lambda p, _d: vec_qsm_obj(p, tr_fwd), boosting_type="gbdt",
             num_leaves=15, max_depth=4, min_data_in_leaf=300, learning_rate=0.025,
             feature_fraction=0.45, bagging_fraction=0.75, bagging_freq=1, lambda_l2=60.0,
             max_bin=127, num_threads=8, seed=404, verbose=-1),
        dtr_fw, num_boost_round=600, valid_sets=[dva_fw], valid_names=["late"],
        feval=lambda p, _d: ("qsm", vec_qsm_loss(p, va_fwd), False),
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    sv_fw = scatter_pred(base_v, va_fwd["row_idx"], va_fwd["base"] + bst_fw.predict(va_fwd["X"], num_iteration=bst_fw.best_iteration))
    nd_fw = ndcg_by_group(vy, sv_fw.astype(np.float64), vm, (None,))["ndcg"]
    ql_fw = float(qsm_loss_np(sv_fw.astype(np.float64), vy, vm, late_v))
    print(f"  [STRICT FWD (fit+tune->late) bi={bst_fw.best_iteration}] LATE={nd_fw[late_v].mean():.5f} ({nd_fw[late_v].mean()-nd0[late_v].mean():+.5f}) Qlf={ql_fw:.5f} ({ql_fw-ql0:+.5f})", flush=True)
    del tr_fwd, va_fwd, dtr_fw, dva_fw, bst_fw

    fams = ["lgb_qsm5", "lgb_et_qsm5", "lgb_sumsm5", "xgb_qsm5", "cb_qsm5", "cb_yeti5"]
    oof_top = {fm: np.zeros(len(val_tbl["base"]), dtype=np.float64) for fm in fams}
    tst_top = {fm: np.zeros(len(test_tbl["base"]), dtype=np.float64) for fm in fams}
    X_tst, b_tst = test_tbl["X"], test_tbl["base"]

    def vec_sum_sm_obj(preds: np.ndarray, tr: dict):
        qid = tr["qid"]; starts = tr["co"][:-1]
        p64 = preds.astype(np.float64)
        gmax = np.maximum.reduceat(p64, starts)
        ex = np.exp(p64 - gmax[qid])
        prob = ex / np.add.reduceat(ex, starts)[qid]
        hp = tr["has_pos_row"]
        K_r = np.bincount(qid, weights=tr["y"].astype(np.float64), minlength=len(tr["groups"]))[qid]
        return np.where(hp, K_r * prob - tr["y"], 0.0), np.where(hp, K_r * np.maximum(prob * (1.0 - prob), 1e-4), 1e-6)

    for fold in range(5):
        tr_f = np.flatnonzero((folds != fold) & (~hit_feed))
        va_f = np.flatnonzero(folds == fold)
        tr = slice_feeds(val_tbl, tr_f)
        va = slice_feeds(val_tbl, va_f)
        va_pos = np.concatenate([np.arange(co_g[f], co_g[f + 1], dtype=np.int64) for f in va_f])

        # 1, 2, 3: LightGBM Exact-QSM + LightGBM ExtraTrees Exact-QSM + LightGBM Sum-Softmax (E11b!)
        for fm, et, use_ss in [("lgb_qsm5", False, False), ("lgb_et_qsm5", True, False), ("lgb_sumsm5", False, True)]:
            p_va_m = np.zeros(len(va["base"]), dtype=np.float64)
            p_ts_m = np.zeros(len(b_tst), dtype=np.float64)
            obj_fn = (lambda p, _d, t=tr: vec_sum_sm_obj(p, t)) if use_ss else (lambda p, _d, t=tr: vec_qsm_obj(p, t))
            for si in range(a.n_seeds):
                dtr = lgb.Dataset(tr["X"], label=tr["y"], init_score=tr["base"])
                dva = lgb.Dataset(va["X"], label=va["y"], init_score=va["base"], reference=dtr)
                bst = lgb.train(
                    dict(objective=obj_fn, boosting_type="gbdt",
                         extra_trees=et, num_leaves=15 if not et else 23, max_depth=4 if not et else 5,
                         min_data_in_leaf=300, learning_rate=0.025, feature_fraction=0.45,
                         bagging_fraction=0.75, bagging_freq=1, lambda_l2=60.0 if not use_ss else 90.0, max_bin=127,
                         num_threads=8, seed=500 + fold * 31 + si * 7 + (100 if et else (200 if use_ss else 0)), verbose=-1),
                    dtr, num_boost_round=600, valid_sets=[dva], valid_names=["va"],
                    feval=lambda p, _d: ("qsm", vec_qsm_loss(p, va), False),
                    callbacks=[lgb.early_stopping(40, verbose=False)],
                )
                bi = bst.best_iteration
                p_va_m += (va["base"] + bst.predict(va["X"], num_iteration=bi)) / a.n_seeds
                p_ts_m += (b_tst + bst.predict(X_tst, num_iteration=bi)) / (5.0 * a.n_seeds)
            oof_top[fm][va_pos] = p_va_m
            tst_top[fm] += p_ts_m

        # 3: XGBoost Exact-QSM d4
        p_va_x = np.zeros(len(va["base"]), dtype=np.float64)
        p_ts_x = np.zeros(len(b_tst), dtype=np.float64)
        dtr_x = xgb.DMatrix(tr["X"], label=tr["y"]); dtr_x.set_base_margin(tr["base"])
        dva_x = xgb.DMatrix(va["X"], label=va["y"]); dva_x.set_base_margin(va["base"])
        dtst_x = xgb.DMatrix(X_tst); dtst_x.set_base_margin(b_tst)
        for si in range(min(2, a.n_seeds)):
            bst_x = xgb.train(
                dict(tree_method="hist", max_depth=4, min_child_weight=150.0, eta=0.025,
                     subsample=0.75, colsample_bytree=0.45, reg_lambda=60.0, max_bin=128,
                     nthread=8, seed=700 + fold * 17 + si * 5, disable_default_eval_metric=1),
                dtr_x, num_boost_round=500,
                obj=lambda p, _d: tuple(arr.astype(np.float32) for arr in vec_qsm_obj(p, tr)),
                custom_metric=lambda p, _d: ("qsm", vec_qsm_loss(p, va)),
                evals=[(dva_x, "va")], early_stopping_rounds=40, verbose_eval=False,
            )
            bi = bst_x.best_iteration + 1
            p_va_x += bst_x.predict(dva_x, iteration_range=(0, bi)) / min(2, a.n_seeds)
            p_ts_x += bst_x.predict(dtst_x, iteration_range=(0, bi)) / (5.0 * min(2, a.n_seeds))
        oof_top["xgb_qsm5"][va_pos] = p_va_x
        tst_top["xgb_qsm5"] += p_ts_x

        # 4: CatBoost QuerySoftMax d5 (only pos feeds!)
        tr_hp = tr["has_pos_row"]
        va_hp = va["has_pos_row"]
        p_tr_cb = Pool(tr["X"][tr_hp], label=tr["y"][tr_hp], group_id=tr["qid"][tr_hp], baseline=tr["base"][tr_hp])
        p_va_cb = Pool(va["X"][va_hp], label=va["y"][va_hp], group_id=va["qid"][va_hp], baseline=va["base"][va_hp])
        cb = CatBoostRanker(
            loss_function="QuerySoftMax", eval_metric="QuerySoftMax",
            iterations=800, learning_rate=0.03, depth=5, l2_leaf_reg=50.0,
            random_seed=900 + fold * 13, thread_count=8, early_stopping_rounds=50, verbose=False,
        )
        cb.fit(p_tr_cb, eval_set=p_va_cb, use_best_model=True)
        oof_top["cb_qsm5"][va_pos] = va["base"] + cb.predict(va["X"])
        tst_top["cb_qsm5"] += (b_tst + cb.predict(X_tst)) / 5.0

        # 6: CatBoost YetiRank (FIXED 65 iterations -> ZERO noisy discrete-NDCG early-stopping winner's curse! E12b FWD +0.00011!)
        cb_y = CatBoostRanker(
            loss_function="YetiRank", iterations=65, learning_rate=0.04, depth=5, l2_leaf_reg=50.0,
            random_seed=950 + fold * 13, thread_count=8, verbose=False,
        )
        cb_y.fit(p_tr_cb)
        oof_top["cb_yeti5"][va_pos] = va["base"] + cb_y.predict(va["X"])
        tst_top["cb_yeti5"] += (b_tst + cb_y.predict(X_tst)) / 5.0
        print(f"  [fold {fold}/5 done ({time.time()-t0:.0f}s)]", flush=True)

    # Evaluate each family + clean 5-fam QSM/SumSM ensemble + 6-fam (+YetiRank) ensemble!
    qsm5_v = np.mean([oof_top[fm] for fm in ("lgb_qsm5", "lgb_et_qsm5", "lgb_sumsm5", "xgb_qsm5", "cb_qsm5")], axis=0)
    qsm5_t = np.mean([tst_top[fm] for fm in ("lgb_qsm5", "lgb_et_qsm5", "lgb_sumsm5", "xgb_qsm5", "cb_qsm5")], axis=0)
    ens_v_top = 0.85 * qsm5_v + 0.15 * oof_top["cb_yeti5"]
    ens_t_top = 0.85 * qsm5_t + 0.15 * tst_top["cb_yeti5"]
    for fm, ov, tv in [(f, oof_top[f], tst_top[f]) for f in fams] + [("tree_qsm5_only", qsm5_v, qsm5_t), ("tree_qsm5_ens", ens_v_top, ens_t_top)]:
        sv = scatter_pred(base_v, val_tbl["row_idx"], ov)
        st = scatter_pred(base_t, test_tbl["row_idx"], tv)
        np.save(out_dir / f"{fm}_val_oof.npy", sv.astype(np.float32))
        np.save(out_dir / f"{fm}_test_pred.npy", st.astype(np.float32))
        dv_raw = sv.astype(np.float64) - base_v.astype(np.float64)
        dt_raw = st.astype(np.float64) - base_t.astype(np.float64)
        nd = ndcg_by_group(vy, sv.astype(np.float64), vm, (None,))["ndcg"]
        q = float(qsm_loss_np(sv.astype(np.float64), vy, vm, all_v))
        ql = float(qsm_loss_np(sv.astype(np.float64), vy, vm, late_v))
        h1 = hit_at_1(vy, sv.astype(np.float64), vm, all_v)
        dm, se = paired(nd - nd0, cluster=cl)
        par = 100.0 * dt_raw.std() / max(dv_raw.std(), 1e-8)
        m80 = vm > 80
        print(
            f"  [SNIPER5 {fm:14s}] ALL={nd.mean():.5f} ({dm:+.5f}±{se:.5f}) CLN={nd[cln_f].mean():.5f} LA={nd[late_v].mean():.5f} "
            f"M>80={nd[m80].mean()-nd0[m80].mean():+.5f} | Q={q:.5f} ({q-q0:+.5f}) Ql={ql:.5f} ({ql-ql0:+.5f}) H1={h1:.5f} | dz_sd={dv_raw.std():.4f} par={par:.1f}%",
            flush=True,
        )
    print(f"[DONE TREE SNIPER v5 Top-{a.K} in {(time.time()-t0)/60:.1f}m!]", flush=True)


if __name__ == "__main__":
    main()
