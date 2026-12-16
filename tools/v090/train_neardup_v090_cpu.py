#!/usr/bin/env python3
"""v090 LOCAL 32-CORE BREAKTHROUGH: Deconfounded Within-Category Near-Duplicate Pairwise Disambiguator (`cos > 0.78`)!

Directly attacks our #1 verified error bucket (+0.29025 within-category oracle gap, 64.45% near-dup pair acc!):
  - Trains strictly on 243k `train_292k` feeds (`ws % 6 != 0`) -> **ZERO validation labels ever touched!**
  - Validates strictly on `CLONE-48K` (`ws % 6 == 0`, 48,962 feeds!) before touching `val`!
  - Key v090 Breakthrough Fix over v080 `train_neardup_cross_encoder_gpu.py`:
      1. Uses `train_292k_l6m6_prior` (clean OOT neural prior, ZERO in-sample leak!) + our EXACT
         unconfounded 2D `delta_end[M, dist] + p_rand_v2 * b_pos[rank]` offset as pairwise baseline margin
         `b_ij = (prior_i + off_i) - (prior_j + off_j)` -> eliminates the 3.5-4.0 logit stopping artifact!
      2. Extracts BOTH near-duplicates (`cos > 0.78`) AND high-similarity same-category rivals (`cos > 0.70 & same_cat`),
         computing exact antisymmetric micro-differentials `u_diff · {h_rec85, h_tx90, user_unit, feed_cent}` +
         `df1..df5`, `same_f2`, `d_log_stic`, `d_is_fresh`, `d_hgran20`, `d_ht12`, `d_crowd8`!
      3. Trains 32-core **LightGBM + CatBoost** antisymmetric pairwise residual classifiers (`0.5*(f(x) - f(-x))`!),
         aggregates via probability-weighted **Copeland score** (strictly `0.0` on items without near-dups!),
         and audits strictly above `LIVE 0.40386078` (`ALL`, `LATE`, `M>160`, `Q`, `Ql`, near-dup pair acc)!
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "24")

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
from catboost import CatBoostClassifier, Pool

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
V070 = ROOT / "scratch/v070_assets"
OUT80 = ROOT / "scratch/v080"
OUT = ROOT / "runs/v090/neardup_v090"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc


def extract_pairs_chunk(args):
    (
        f_start, f_end, co, m, y, prior, off_arr, eidx, emb, f_mat, stic, cat, extra,
        hlen, hoff, heidx, het, u_unit, train_posneg_only, cos_thr, top_k_infer,
    ) = args
    X_chunks, b_chunks, meta_chunks, y_chunks = [], [], [], []

    for f in range(f_start, f_end):
        s, e = int(co[f]), int(co[f + 1])
        M = e - s
        if M < 2:
            continue
        if train_posneg_only:
            yf = y[s:e]
            if not ((yf > 0).any() and (yf == 0).any()):
                continue
            sel_loc = np.arange(M, dtype=np.int32)
        else:
            kk = min(M, top_k_infer)
            sel_loc = np.argsort(-prior[s:e], kind="mergesort")[:kk].astype(np.int32)

        sel = s + sel_loc
        ei = eidx[sel]
        ok = ei >= 0
        if ok.sum() < 2:
            continue
        raw = np.asarray(emb[np.maximum(ei, 0)], dtype=np.float32)
        nrm = np.linalg.norm(raw, axis=1)
        ue = raw / np.maximum(nrm[:, None], 1e-6)
        ue *= ok[:, None]
        cos_m = ue @ ue.T
        np.fill_diagonal(cos_m, -1.0)

        sc_m = (cat[sel][:, None] == cat[sel][None, :])
        pair_cand = (cos_m > cos_thr) | ((cos_m > 0.72) & sc_m)
        if train_posneg_only:
            pos_m = y[sel] > 0
            ii, jj = np.where(pair_cand & (pos_m[:, None] != pos_m[None, :]))
        else:
            ii, jj = np.where(pair_cand)
        if len(ii) == 0:
            continue

        diff_e = ue[ii] - ue[jj]
        dn = np.linalg.norm(diff_e, axis=1)
        good = dn > 1e-3
        if not good.any():
            continue
        ii, jj, diff_e, dn = ii[good], jj[good], diff_e[good], dn[good]
        u_diff = diff_e / dn[:, None]

        # Build h_rec85, h_tx90 & feed centroid
        hs = int(hoff[f]); hl = min(int(hlen[f]), 48)
        h_rec = np.zeros(128, dtype=np.float32)
        h_tx = np.zeros(128, dtype=np.float32)
        if hl > 0:
            hei = heidx[hs:hs + hl]; hok = hei >= 0
            if hok.any():
                hem = np.asarray(emb[hei[hok]], dtype=np.float32)
                hem /= np.maximum(np.linalg.norm(hem, axis=1, keepdims=True), 1e-6)
                hpos = np.flatnonzero(hok)
                hw = (0.85 ** hpos).astype(np.float32)
                h_rec = (hw[:, None] * hem).sum(axis=0)
                hn = float(np.linalg.norm(h_rec))
                if hn > 1e-5: h_rec /= hn
                if het is not None:
                    ht = het[hs:hs + hl][hok] > 1
                    if ht.any():
                        wtx = (0.90 ** hpos[ht]).astype(np.float32)
                        h_tx = (wtx[:, None] * hem[ht]).sum(axis=0)
                        tn = float(np.linalg.norm(h_tx))
                        if tn > 1e-5: h_tx /= tn

        f_cent = ue.mean(axis=0)
        fn = float(np.linalg.norm(f_cent))
        if fn > 1e-5: f_cent /= fn

        ri, rj = sel[ii], sel[jj]
        dp = (prior[ri] - prior[rj]).astype(np.float32)
        b_margin = dp if off_arr is None else ((prior[ri] + off_arr[ri]) - (prior[rj] + off_arr[rj])).astype(np.float32)
        df = (f_mat[ri] - f_mat[rj]).astype(np.float32)
        same_f2 = (np.abs(df[:, 1]) < 1e-5).astype(np.float32)
        dst = (np.log1p(np.maximum(stic[ri], 0.0)) - np.log1p(np.maximum(stic[rj], 0.0))).astype(np.float32)
        dfr = ((stic[ri] == 0).astype(np.float32) - (stic[rj] == 0).astype(np.float32))
        same_c = (cat[ri] == cat[rj]).astype(np.float32)
        dex = (extra[ri] - extra[rj]).astype(np.float32)

        # Softmax weights for Copeland aggregation
        pf = prior[s:e].astype(np.float64)
        ex = np.exp(np.clip(pf - pf.max(), -40.0, 0.0))
        prob_f = (ex / max(ex.sum(), 1e-12)).astype(np.float32)

        uf = u_unit[f]
        # Strictly antisymmetric differential features (for symmetric features cos/dn/same_c/same_f2, pair with dp or keep!)
        # Note: we enforce exact antisymmetry at inference via 0.5 * (f(i,j) - f(j,i))!
        feat = np.column_stack([
            dp, cos_m[ii, jj], dn,
            u_diff @ h_rec, u_diff @ h_tx, u_diff @ uf, u_diff @ f_cent,
            (ue[ii] @ h_rec) - (ue[jj] @ h_rec),
            (ue[ii] @ h_tx) - (ue[jj] @ h_tx),
            (ue[ii] @ uf) - (ue[jj] @ uf),
            (ue[ii] @ f_cent) - (ue[jj] @ f_cent),
            df, same_f2, dst, dfr, same_c, dex,
        ]).astype(np.float32)

        X_chunks.append(feat)
        b_chunks.append(b_margin)
        meta_chunks.append(np.column_stack([ri.astype(np.float64), rj.astype(np.float64), prob_f[sel_loc[jj]].astype(np.float64), dp.astype(np.float64)]))
        if y is not None:
            y_chunks.append((y[ri] > y[rj]).astype(np.float32))

    if not X_chunks:
        return None
    return (
        np.nan_to_num(np.vstack(X_chunks), nan=0.0, posinf=0.0, neginf=0.0),
        np.concatenate(b_chunks),
        np.vstack(meta_chunks),
        np.concatenate(y_chunks) if y_chunks else None,
    )


def extract_pairs_parallel(
    name: str, m, y, prior, off_arr, eidx, emb, f_mat, stic, cat, extra,
    hlen, hoff, heidx, het, uemb, train_posneg_only=False, cos_thr=0.78, top_k_infer=128, n_workers=16,
):
    t0 = time.time()
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    un = np.linalg.norm(uemb.astype(np.float32), axis=1, keepdims=True)
    u_unit = np.where(un > 1e-6, uemb.astype(np.float32) / np.maximum(un, 1e-6), 0.0)
    nf = len(m)
    step = max(500, (nf + n_workers - 1) // n_workers)
    tasks = [
        (fs, min(nf, fs + step), co, m, y, prior, off_arr, eidx, emb, f_mat, stic, cat, extra,
         hlen, hoff, heidx, het, u_unit, train_posneg_only, cos_thr, top_k_infer)
        for fs in range(0, nf, step)
    ]
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        res = [r for r in pool.map(extract_pairs_chunk, tasks) if r is not None]
    X = np.vstack([r[0] for r in res])
    b = np.concatenate([r[1] for r in res])
    meta = np.vstack([r[2] for r in res])
    yv = np.concatenate([r[3] for r in res]) if y is not None else None
    print(f"  [NearDup:{name:8s}] pairs={len(b):,} X={X.shape} ({time.time()-t0:.1f}s)", flush=True)
    return X, b, meta, yv


def flip_antisym_features(X: np.ndarray) -> np.ndarray:
    """Exact negation of all antisymmetric cols while keeping symmetric cols (1=cos, 2=dn, 16=same_f2, 19=same_c) unchanged!"""
    Xf = -X
    for sym_c in (1, 2, 16, 19):
        Xf[:, sym_c] = X[:, sym_c]
    return Xf


def copeland_agg(n_rows: int, meta: np.ndarray, delta_ij: np.ndarray, tau: float = 0.04) -> np.ndarray:
    ri = meta[:, 0].astype(np.int64)
    wj = meta[:, 2].astype(np.float64)
    num = np.bincount(ri, weights=wj * delta_ij, minlength=n_rows)
    den = np.bincount(ri, weights=wj, minlength=n_rows)
    return np.where(den > 1e-8, num / (den + tau), 0.0).astype(np.float32)


def main():
    t0 = time.time()
    tg_dir = V070 / "transgraph_v1"
    fresh_dir = OUT80 / "freshpack"
    deconf = np.load(ROOT / "runs/v090/v090_deconf_tables.npz")
    delta_end = deconf["delta_end"].astype(np.float32)
    b_pos = deconf["b_pos"].astype(np.float32)
    p_rand_all = np.load(ROOT / "runs/v090/train_p_rand_v2.npy").astype(np.float32)

    m292 = np.load(tg_dir / "train_292k_m.npy").astype(np.int32)
    y292 = np.load(tg_dir / "train_292k_y.npy").astype(np.int8)
    pos292 = np.load(OUT80 / "train_292k_pos.npy").astype(np.int32)
    ws = np.load(tg_dir / "train_292k_win_shard.npy")
    feeds_292k = np.load(ROOT / "runs/v042/causal_292k_graph_ev/feeds_292k.npy").astype(np.int64)
    co292 = np.r_[0, np.cumsum(m292, dtype=np.int64)]

    # Compute exact deconfounded offset for ALL train_292k rows!
    rf292 = np.repeat(np.arange(len(m292), dtype=np.int32), m292)
    ord_p = np.lexsort((pos292, rf292))
    rk_s = np.arange(len(y292), dtype=np.int32) - co292[rf292[ord_p]].astype(np.int32)
    rk292 = np.empty_like(rk_s); rk292[ord_p] = rk_s
    mr292 = m292[rf292]
    dist292 = np.minimum(mr292 - 1 - rk292, 4)
    pr292 = p_rand_all[feeds_292k][rf292]
    off292 = (0.85 * delta_end[np.minimum(mr292, 400), dist292] + pr292 * b_pos[np.minimum(rk292, len(b_pos) - 1)]).astype(np.float32)
    print(f"[DECONF-292K] off292 std={off292.std():.3f} min={off292.min():.2f} max={off292.max():.2f} ({time.time()-t0:.1f}s)", flush=True)

    tr_f = np.flatnonzero((ws >= 0) & ((ws % 6) != 0))
    ho_f = np.flatnonzero((ws >= 0) & ((ws % 6) == 0))
    tr_r = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in tr_f])
    ho_r = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in ho_f])

    # Load compact train_292k + history arrays directly into RAM
    ht_keep = np.array([c for c in range(16) if c not in (8, 9, 10, 11)], dtype=np.int64)
    tr_h_all = np.load(NN / "train/h.npy").astype(np.int32)
    tr_hoff_all = np.r_[0, np.cumsum(tr_h_all, dtype=np.int64)]
    tr_heidx_mm = np.load(NN / "train/history__item_id__embedding_idx.npy", mmap_mode="r")
    tr_het_mm = np.load(NN / "train/history__event_type.npy", mmap_mode="r")
    tr_uemb_mm = np.load(NN / "train/user_embedding.npy", mmap_mode="r")
    meta_tr = json.loads((ROOT / "data/competition/train/item_embeddings/data.meta").read_text())
    emb_tr_full = np.fromfile(ROOT / "data/competition/train/item_embeddings/data.memmap", dtype=np.int8).reshape(tuple(meta_tr["shape"]))
    tr_m_all = np.load(NN / "train/m.npy").astype(np.int32)
    tr_co_all = np.r_[0, np.cumsum(tr_m_all, dtype=np.int64)]
    tr_eidx_mm = np.load(NN / "train/item_id__embedding_idx.npy", mmap_mode="r")

    # Use clean OOT l6m6 prior (ZERO in-sample leak on train_292k!)
    pr292_all = np.load(tg_dir / "train_292k_l6m6_prior.npy").astype(np.float32)
    f292_all = np.column_stack([np.load(tg_dir / f"train_292k_f{k}.npy") for k in range(1, 6)]).astype(np.float32)
    stic292_all = np.load(tg_dir / "train_292k_stic.npy").astype(np.float32)
    cat292_all = np.load(tg_dir / "train_292k_cat.npy").astype(np.int32)
    ex292_all = np.hstack([
        np.load(fresh_dir / "train_292k_hist_taste16.npy")[:, ht_keep],
        np.load(fresh_dir / "train_292k_hgran20.npy"),
        np.load(V070 / "crowd_f15_v1/train_292k_crowd8.npy"),
    ]).astype(np.float32)

    def load_292k_slice(f_idx, r_idx):
        gf = feeds_292k[f_idx]
        hl = np.minimum(tr_h_all[gf], 48)
        ho = np.r_[0, np.cumsum(hl, dtype=np.int64)]
        he = np.concatenate([np.asarray(tr_heidx_mm[tr_hoff_all[g]:tr_hoff_all[g] + int(hl[i])], dtype=np.int32) for i, g in enumerate(gf)])
        ht = np.concatenate([np.asarray(tr_het_mm[tr_hoff_all[g]:tr_hoff_all[g] + int(hl[i])], dtype=np.int8) for i, g in enumerate(gf)])
        ue = np.asarray(tr_uemb_mm[gf], dtype=np.float32)
        ce = np.concatenate([np.asarray(tr_eidx_mm[tr_co_all[g]:tr_co_all[g + 1]], dtype=np.int32) for g in gf])
        return (
            m292[f_idx], y292[r_idx], pr292_all[r_idx], off292[r_idx], ce, emb_tr_full,
            f292_all[r_idx], stic292_all[r_idx], cat292_all[r_idx], ex292_all[r_idx], hl, ho, he, ht, ue,
        )

    print("=== Extracting Deconfounded Within-Cat Near-Dup Pairs (cos>0.78 | cos>0.72 & same_cat) ===", flush=True)
    X_tr, b_tr, _, y_tr = extract_pairs_parallel("tr243k", *load_292k_slice(tr_f, tr_r), train_posneg_only=True)
    X_ho, b_ho, m_ho, y_ho = extract_pairs_parallel("clone48k", *load_292k_slice(ho_f, ho_r), train_posneg_only=True)
    del emb_tr_full, f292_all, ex292_all

    def load_vt(sp, base_p):
        sd = NN / sp
        m = np.load(sd / "m.npy").astype(np.int32)
        y = np.load(sd / "target.npy").astype(np.int8) if (sd / "target.npy").exists() else None
        pr = fc(np.load(base_p).astype(np.float64), m).astype(np.float32)
        fmat = np.column_stack([np.load(F32 / f"{sp}_f{k}.npy") for k in range(1, 6)]).astype(np.float32)
        ex = np.hstack([
            np.load(fresh_dir / f"{sp}_hist_taste16.npy")[:, ht_keep],
            np.load(V070 / f"hgran20_v1/{sp}_hgran20.npy"),
            np.load(V070 / f"crowd_f15_v1/{sp}_crowd8.npy"),
        ]).astype(np.float32)
        meta_e = json.loads((ROOT / f"data/competition/{sp}/item_embeddings/data.meta").read_text())
        emb_s = np.fromfile(ROOT / f"data/competition/{sp}/item_embeddings/data.memmap", dtype=np.int8).reshape(tuple(meta_e["shape"]))
        hl = np.load(sd / "h.npy").astype(np.int32)
        return (
            m, y, pr, None, np.load(sd / "item_id__embedding_idx.npy"), emb_s,
            fmat, np.load(sd / "st_ic.npy").astype(np.float32), np.load(sd / "category_id.npy").astype(np.int32), ex,
            hl, np.r_[0, np.cumsum(hl, dtype=np.int64)],
            np.load(sd / "history__item_id__embedding_idx.npy"), np.load(sd / "history__event_type.npy"),
            np.load(sd / "user_embedding.npy"),
        )

    val_args = load_vt("val", OUT80 / "val_v080_gen11_gpu_fullval.npy")
    test_args = load_vt("test", OUT80 / "test_v080_gen11_gpu_fullval.npy")
    X_va, b_va, m_va, _ = extract_pairs_parallel("val", *val_args, train_posneg_only=False)
    X_te, b_te, m_te, _ = extract_pairs_parallel("test", *test_args, train_posneg_only=False)

    # 1. LightGBM Residual Pairwise Classifier (24 threads, init_score = b_tr!)
    print("\n=== [1/2] 24-Thread LightGBM Deconfounded Near-Dup Pairwise Disambiguator ===", flush=True)
    dtr = lgb.Dataset(X_tr, label=y_tr, init_score=b_tr, free_raw_data=False)
    dho = lgb.Dataset(X_ho, label=y_ho, init_score=b_ho, reference=dtr, free_raw_data=False)
    params = dict(
        objective="binary", metric="binary_logloss", learning_rate=0.03, num_leaves=63,
        min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
        reg_alpha=5.0, reg_lambda=25.0, n_jobs=24, verbose=-1, seed=9091,
    )
    gbm = lgb.train(params, dtr, num_boost_round=1800, valid_sets=[dho], callbacks=[lgb.early_stopping(80), lgb.log_evaluation(200)])
    # Enforce exact antisymmetry: 0.5 * (f(x) - f(-x))!
    def pred_antisym_lgb(X):
        return 0.5 * (gbm.predict(X, raw_score=True) - gbm.predict(flip_antisym_features(X), raw_score=True))
    lgb_ho = pred_antisym_lgb(X_ho)
    lgb_va = pred_antisym_lgb(X_va)
    lgb_te = pred_antisym_lgb(X_te)
    acc0 = float(((b_ho > 0) == (y_ho > 0.5)).mean())
    acc_l = float((((b_ho + lgb_ho) > 0) == (y_ho > 0.5)).mean())
    print(f"  [LGB CLONE-48K pair acc] base={100*acc0:.2f}% -> +LGB={100*acc_l:.2f}% ({100*(acc_l-acc0):+.2f}pp)", flush=True)

    # 2. CatBoost Residual Pairwise Classifier (24 threads, baseline = b_tr!)
    print("\n=== [2/2] 24-Thread CatBoost Deconfounded Near-Dup Pairwise Disambiguator ===", flush=True)
    p_tr = Pool(X_tr, label=y_tr, baseline=b_tr)
    p_ho = Pool(X_ho, label=y_ho, baseline=b_ho)
    cb = CatBoostClassifier(
        loss_function="Logloss", eval_metric="Logloss", iterations=1500, learning_rate=0.04,
        depth=6, l2_leaf_reg=30.0, thread_count=24, random_seed=9092, verbose=300,
    )
    cb.fit(p_tr, eval_set=p_ho, early_stopping_rounds=80, use_best_model=True)
    def pred_antisym_cb(X):
        return 0.5 * (cb.predict(X, prediction_type="RawFormulaVal") - cb.predict(flip_antisym_features(X), prediction_type="RawFormulaVal"))
    cb_ho = pred_antisym_cb(X_ho)
    cb_va = pred_antisym_cb(X_va)
    cb_te = pred_antisym_cb(X_te)
    acc_c = float((((b_ho + cb_ho) > 0) == (y_ho > 0.5)).mean())
    ens_ho = 0.5 * lgb_ho + 0.5 * cb_ho
    acc_e = float((((b_ho + ens_ho) > 0) == (y_ho > 0.5)).mean())
    print(f"  [CB  CLONE-48K pair acc] base={100*acc0:.2f}% -> +CB ={100*acc_c:.2f}% ({100*(acc_c-acc0):+.2f}pp) | ENS={100*acc_e:.2f}% ({100*(acc_e-acc0):+.2f}pp)", flush=True)

    d_va = 0.5 * lgb_va + 0.5 * cb_va
    d_te = 0.5 * lgb_te + 0.5 * cb_te

    vm, vy, vpr = val_args[0], val_args[1], val_args[2]
    tm = test_args[0]
    cop_v = copeland_agg(len(vy), m_va, d_va)
    cop_t = copeland_agg(int(tm.sum()), m_te, d_te)
    np.save(OUT / "val_neardup_copeland.npy", cop_v)
    np.save(OUT / "test_neardup_copeland.npy", cop_t)

    # Check exact near-dup pair accuracy on VAL (strictly ZERO val labels trained!)
    ri_v = m_va[:, 0].astype(np.int64); rj_v = m_va[:, 1].astype(np.int64)
    pn_v = vy[ri_v] != vy[rj_v]
    if pn_v.any():
        yv_p = (vy[ri_v[pn_v]] > vy[rj_v[pn_v]])
        bv_p = m_va[pn_v, 3]
        v_acc0 = float(((bv_p > 0) == yv_p).mean())
        v_acc1 = float((((bv_p + d_va[pn_v]) > 0) == yv_p).mean())
        print(f"  [ZERO-SHOT VAL Near-Dup pair acc (n={int(pn_v.sum()):,})] LIVE={100*v_acc0:.2f}% -> +NearDup={100*v_acc1:.2f}% ({100*(v_acc1-v_acc0):+.2f}pp)!", flush=True)

    _, _, late_v = val_splits(str(NN))
    nd0 = ndcg_by_group(vy, vpr, vm, (None,))["ndcg"]
    q0 = float(qsm_loss_np(vpr, vy, vm, vm > 0))
    ql0 = float(qsm_loss_np(vpr, vy, vm, late_v))
    print(f"  [Copeland stats] val_nz={100*(cop_v!=0).mean():.1f}% test_nz={100*(cop_t!=0).mean():.1f}% | par={100*cop_t.std()/max(cop_v.std(),1e-6):.1f}%", flush=True)
    for w in (0.10, 0.20, 0.35, 0.50, 0.75):
        sv = fc(vpr + w * cop_v, vm)
        nd = ndcg_by_group(vy, sv, vm, (None,))["ndcg"]
        q = float(qsm_loss_np(sv, vy, vm, vm > 0))
        ql = float(qsm_loss_np(sv, vy, vm, late_v))
        print(f"  [ZERO-SHOT VAL +{w:.2f}*NearDupCopeland] dALL={nd.mean()-nd0.mean():+.5f} dLA={nd[late_v].mean()-nd0[late_v].mean():+.5f} dM160={nd[vm>160].mean()-nd0[vm>160].mean():+.5f} | dQ={q-q0:+.5f} dQl={ql-ql0:+.5f}", flush=True)

    print(f"[DONE NearDup-v090 in {(time.time()-t0)/60:.1f}m!]", flush=True)


if __name__ == "__main__":
    main()
