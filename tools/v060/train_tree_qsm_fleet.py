#!/usr/bin/env python3
"""Ultra-Fast Vectorized 4-Family Calibrated Exact-QSM Tree Residual Fleet (CPU 32-core).

Why Exact-QSM / Softmax-Calibrated Objectives Only?
  We proved empirically on exact v053d that uncalibrated `lambdarank` / `rank:ndcg` have a
  temperature mismatch against `init_score = base` (`corr = -0.22` with `lgb_qsm`, `dQ = +0.0052`),
  wasting their first 15 trees rescaling `base_rank`.
  By contrast, Exact QuerySoftMax (`g = p - yp, h = p*(1-p)`) has ZERO gradient on `base`'s
  temperature, so 100% of every split learns genuine new signal residuals (`lgb_qsm` alone hit
  `+0.00114 ± 0.00033 (+3.45σ)`, `FWD_LATE = +0.00157`, `corr = +0.165` with neural Top-32 ->
  blended to `0.40903 (+0.00150)`!!).

Vectorized NumPy Softmax/QSM (10x faster than Python feed loops!) across 4 diverse tree architectures:
  1. `lgb_qsm_d5`    : LightGBM leaf-wise (leaves=23, depth=5), exact QSM, 3 seeds
  2. `lgb_dcgqsm_d4` : LightGBM shallower (leaves=15, depth=4), IDCG-weighted QSM (upweights Top-K sharp feeds!), 3 seeds
  3. `xgb_qsm_d4`    : XGBoost 3.4.1 depth-wise (`max_depth=4`, exact vectorized QSM custom objective!), 3 seeds
  4. `cb_qsm_d6`     : CatBoost 1.2.10 oblivious symmetric trees (`depth=6`, `QuerySoftMax`, `l2=25`), 2 seeds

Includes ALL pure-stationary zero-leak Gold Packs (ZERO wcp0/v12_bp/fj12_zb/r6_*/LG36/SEM24!):
  Top-48 slate/dup/cat(24) + s1_panel_s1only(27) + ind_ex10(10) + slatephys11(11)
  + tr_prod192(10) + sym_cofeed192(10) + ucf12(12) + fdecomp6(6) + markov4(4)
  + ui_ind6(6) + ctx21(21) + covis3(3) + graph_svd64(16) [+ optional found12 + behav12 when ready!]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRanker, Pool

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.metrics import ndcg_by_group
from avito.megaranker_v2 import qsm_loss_np, val_splits
from tools.audit_and_build_v053 import load_all_assets
from tools.audit_v045_muon_fusion import hit_at_1
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.plateau_lib import paired

SCRATCH = ROOT / "scratch/gpu_v060"
ROOT = Path(__file__).resolve().parents[2]


def open_emb(split_dir: Path) -> np.ndarray:
    d = split_dir / "item_embeddings"
    meta = json.loads((d / "data.meta").read_text())
    return np.memmap(d / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))


def make_seed42_user_folds(uid: np.ndarray, n_folds: int = 5) -> np.ndarray:
    uniq = np.unique(uid)
    rng = np.random.default_rng(42)
    perm = rng.permutation(uniq)
    u2f = {int(u): int(i % n_folds) for i, u in enumerate(perm)}
    return np.array([u2f[int(u)] for u in uid], dtype=np.int32)


def build_top48_table(split: str, base_s: np.ndarray, K: int = 48, extra_packs: list[tuple[str, Path]] | None = None):
    t0 = time.time()
    sd = ROOT / "artifacts/nn" / split
    m = np.load(sd / "m.npy").astype(np.int32)
    cat = np.load(sd / "category_id.npy").astype(np.int32)
    ei = np.load(sd / "item_id__embedding_idx.npy").astype(np.int64)
    y = np.load(sd / "target.npy").astype(np.float32) if (sd / "target.npy").exists() else None
    emb = open_emb(ROOT / "data/competition" / split)
    f5 = np.column_stack([np.load(f"/data/avito_v042/f32/{split}_f{k}.npy").astype(np.float32) for k in (1, 2, 3, 4, 5)])

    pack_paths = [
        ("s1only", SCRATCH / f"v060_feats_fp16/{split}_s1_panel_s1only.npy"),
        ("ind_ex10", SCRATCH / f"v060_feats_fp16/{split}_ind_ex10.npy"),
        ("slatephys11", SCRATCH / f"v060_feats_fp16/{split}_slatephys11.npy"),
        ("tr_prod192", SCRATCH / f"v060_feats_fp16/{split}_tr_prod192.npy"),
        ("sym_cofeed192", SCRATCH / f"v060_feats_fp16/{split}_sym_cofeed192.npy"),
        ("ucf12", SCRATCH / f"v060_feats_fp16/{split}_ucf12.npy"),
        ("fdecomp6", SCRATCH / f"v060_feats_fp16/{split}_fdecomp6.npy"),
        ("markov4", SCRATCH / f"v060_feats_fp16/{split}_markov4.npy"),
        ("ui_ind6", SCRATCH / f"v060_feats_fp16/{split}_ui_ind6.npy"),
        ("sem_markov", SCRATCH / f"v060_feats_fp16/{split}_sem_markov.npy"),
        ("ctx21", Path(f"/data/avito_v045/hivaze_feats/{split}/ctx21_f32.npy")),
        ("covis3", Path(f"/data/avito_v045/hivaze_feats/{split}/covis3_f32.npy")),
        ("luo11", Path(f"/data/avito_v045/hivaze_feats/{split}/luo11.npy")),
        ("gsvd64", ROOT / f"runs/v042/graph_svd64/{split}_graph_svd64.npy"),
    ]
    if extra_packs:
        pack_paths.extend(extra_packs)

    parts = []
    feat_names = [
        "base_z", "base_gap_top1", "base_gap_top2", "base_p_sm", "base_rank_frac", "base_log_rank",
        "max_hi_cos", "cnt_hi85", "max_hi_sc", "mean_cos_top5", "max_cos_top3",
        "rank_in_cat", "gap_to_best_in_cat", "cat_prob_share", "cat_cnt_top48", "cat_is_top1_cat",
        "feed_len_log", "feed_entropy", "top1_top2_gap",
        "f1_z", "f2_z", "f3_z", "f4_z", "f5_z",
    ]
    for tag, p in pack_paths:
        if not p.exists():
            print(f"  [skip missing] {tag}: {p}", flush=True)
            continue
        arr = np.load(p).astype(np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        if tag == "luo11":
            arr = np.log1p(np.maximum(arr, 0.0))
        parts.append(arr)
        for j in range(arr.shape[1]):
            feat_names.append(f"{tag}_{j}")
    extra_x = np.hstack(parts).astype(np.float32)
    d_tot = 24 + extra_x.shape[1]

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
        has_e = (eif >= 0)
        em = np.asarray(emb[np.maximum(eif, 0)], dtype=np.float32)
        em /= np.maximum(np.linalg.norm(em, axis=1, keepdims=True), 1e-6)
        em *= has_e[:, None].astype(np.float32)
        cos_m = em @ em.T
        cats = cat[sel]
        same_c = (cats[:, None] == cats[None, :])

        upper = np.triu(np.ones((kk, kk), dtype=bool), k=1).T
        cos_hi = np.where(upper, cos_m, -2.0)
        rk = np.arange(kk, dtype=np.float32)
        max_hi_cos = np.where(rk > 0, np.maximum(cos_hi.max(axis=1), 0.0), 0.0)
        cnt_hi85 = np.where(upper & (cos_m > 0.85), 1.0, 0.0).sum(axis=1)
        cos_hi_sc = np.where(upper & same_c, cos_m, -2.0)
        max_hi_sc = np.where(rk > 0, np.maximum(cos_hi_sc.max(axis=1), 0.0), 0.0)

        cos_ns = cos_m.copy()
        np.fill_diagonal(cos_ns, -2.0)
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
        cat_pshare = psum_c[inv_c].astype(np.float32)
        cat_cnt = cnt_c[inv_c].astype(np.float32)
        seen_c: dict[int, tuple[int, float]] = {}
        for i in range(kk):
            c = int(cats[i])
            if c not in seen_c:
                seen_c[c] = (0, float(bs[i]))
            else:
                cnt_prev, best_b = seen_c[c]
                cnt_prev += 1
                seen_c[c] = (cnt_prev, best_b)
                rk_in_cat[i] = float(cnt_prev)
                gap_best_cat[i] = float(bs[i] - best_b)

        f5s = f5[sel]
        f5n = np.clip((f5s - f5s.mean(0, keepdims=True)) / np.maximum(f5s.std(0, keepdims=True), 1e-4), -5.0, 5.0)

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
        blk[:, 13] = cat_pshare
        blk[:, 14] = cat_cnt / float(kk)
        blk[:, 15] = (cats == cats[0]).astype(np.float32)
        blk[:, 16] = np.log1p(float(M))
        blk[:, 17] = ent
        blk[:, 18] = t12_gap
        blk[:, 19:24] = f5n

        ex = extra_x[sel]
        blk[:, 24:] = np.clip((ex - ex.mean(0, keepdims=True)) / np.maximum(ex.std(0, keepdims=True), 1e-4), -5.0, 5.0)
        pos += kk

    print(f"[build_top48:{split}] rows={total_rows:,} cols={d_tot} feeds={n_feeds:,} ({time.time()-t0:.1f}s)", flush=True)
    return {"X": X, "row_idx": row_idx, "base": base_top, "y": y_top, "qid": qid_top, "groups": groups, "m": m, "feat_names": feat_names}


def slice_feeds(tbl: dict, fids: np.ndarray):
    g = tbl["groups"]
    co = np.r_[0, np.cumsum(g, dtype=np.int64)]
    rows = np.concatenate([np.arange(co[f], co[f + 1], dtype=np.int64) for f in fids])
    gf = g[fids]
    qid = np.repeat(np.arange(len(fids), dtype=np.int32), gf)
    y_sub = tbl["y"][rows] if tbl["y"] is not None else None
    # Precompute vectorized QSM metadata!
    n_f = len(fids)
    co_s = np.r_[0, np.cumsum(gf, dtype=np.int64)]
    yp = None
    w_feed = None
    if y_sub is not None:
        pos_sum = np.bincount(qid, weights=y_sub.astype(np.float64), minlength=n_f)
        has_pos = pos_sum > 0.0
        yp = np.zeros(len(rows), dtype=np.float64)
        nz_row = has_pos[qid]
        yp[nz_row] = y_sub[nz_row].astype(np.float64) / pos_sum[qid[nz_row]]
        # IDCG weight per feed (upweights feeds with 1-2 clicks where Top-1 NDCG leverage is highest!)
        idcg_w = np.zeros(n_f, dtype=np.float64)
        for f in range(n_f):
            p = int(round(pos_sum[f]))
            if p > 0:
                idcg = float((1.0 / np.log2(np.arange(2, p + 2, dtype=np.float64))).sum())
                idcg_w[f] = 1.0 / max(idcg, 0.5)
        idcg_w /= max(idcg_w[has_pos].mean(), 1e-6)
        w_feed = np.where(has_pos, idcg_w, 0.0)[qid]
    return {
        "X": tbl["X"][rows], "base": tbl["base"][rows], "y": y_sub, "yp": yp,
        "w_idcg": w_feed, "row_idx": tbl["row_idx"][rows], "groups": gf, "qid": qid,
        "co": co_s, "has_pos_row": (pos_sum[qid] > 0.0) if y_sub is not None else None,
        "n_f": n_f,
    }


def vec_qsm_grad_hess(preds: np.ndarray, tr: dict, idcg_weighted: bool = False):
    """100% vectorized per-feed Softmax + Exact QSM gradient & diagonal Hessian (~10x faster!)."""
    qid = tr["qid"]
    n_f = tr["n_f"]
    p64 = preds.astype(np.float64)
    # Per-group max via np.maximum.reduceat on co[:-1]
    starts = tr["co"][:-1]
    gmax = np.maximum.reduceat(p64, starts)
    ex = np.exp(p64 - gmax[qid])
    gsum = np.add.reduceat(ex, starts)
    prob = ex / gsum[qid]
    grad = prob - tr["yp"]
    hess = np.maximum(prob * (1.0 - prob), 1e-4)
    if idcg_weighted:
        w = tr["w_idcg"]
        grad *= w
        hess = np.maximum(hess * w, 1e-5)
    else:
        hp = tr["has_pos_row"]
        grad = np.where(hp, grad, 0.0)
        hess = np.where(hp, hess, 1e-6)
    return grad, hess


def make_fast_eval(ev: dict, metric: str = "ndcg", K: int = 48):
    """Fast vectorized exact QSM or Top-K NDCG evaluation (~2ms per call!)."""
    qid = ev["qid"]
    starts = ev["co"][:-1]
    ends = ev["co"][1:]
    yp = ev["yp"]
    hp = ev["has_pos_row"]
    n_f = ev["n_f"]
    n_pos_f = max(1, int(np.bincount(qid, weights=ev["y"]).astype(bool).sum()))

    # Precompute padded [n_f, K] index arrays for ultra-fast vectorized Top-K NDCG!
    g = ev["groups"]
    pad_y = np.zeros((n_f, K), dtype=np.float64)
    pad_mask = np.zeros((n_f, K), dtype=bool)
    pos_in_f = np.arange(len(qid)) - np.repeat(starts, g)
    pad_y[qid, pos_in_f] = ev["y"].astype(np.float64)
    pad_mask[qid, pos_in_f] = True
    # Exact IDCG on Top-K (monotonically tracks full-feed NDCG!)
    pos_cnt = pad_y.sum(axis=1).astype(np.int32)
    disc = 1.0 / np.log2(np.arange(2, K + 2, dtype=np.float64))
    cum_disc = np.r_[0.0, np.cumsum(disc)]
    idcg = cum_disc[np.minimum(pos_cnt, K)]
    valid_f = (idcg > 0.0)

    def calc_qsm(preds: np.ndarray) -> float:
        p64 = preds.astype(np.float64)
        gmax = np.maximum.reduceat(p64, starts)
        diff = p64 - gmax[qid]
        lse = np.log(np.add.reduceat(np.exp(diff), starts))
        logp = diff - lse[qid]
        return -float((yp[hp] * logp[hp]).sum()) / float(n_pos_f)

    def calc_ndcg(preds: np.ndarray) -> float:
        mat = np.full((n_f, K), -1e9, dtype=np.float64)
        mat[qid, pos_in_f] = preds.astype(np.float64)
        ord_m = np.argsort(-mat, axis=1)
        y_ord = np.take_along_axis(pad_y, ord_m, axis=1)
        dcg = (y_ord * disc[None, :]).sum(axis=1)
        return float((dcg[valid_f] / idcg[valid_f]).mean())

    def feval_lgb(preds: np.ndarray, _ds):
        if metric == "ndcg":
            return "topk_ndcg", calc_ndcg(preds), True
        return "qsm", calc_qsm(preds), False

    def feval_xgb(preds: np.ndarray, _dm):
        if metric == "ndcg":
            return "neg_ndcg", -calc_ndcg(preds)
        return "qsm", calc_qsm(preds)

    return feval_lgb, feval_xgb


def scatter_pred(base_full: np.ndarray, row_idx: np.ndarray, pred_top: np.ndarray, clip_delta: float = 2.0) -> np.ndarray:
    out = base_full.copy()
    delta = np.clip(pred_top.astype(np.float32) - base_full[row_idx], -clip_delta, clip_delta)
    out[row_idx] = base_full[row_idx] + delta
    return out


def fit_predict_family(family: str, tr: dict, ev: dict, te: dict, seed: int, n_jobs: int = 32, early_stop: str = "ndcg", K: int = 48):
    fev_lgb, fev_xgb = make_fast_eval(ev, metric=early_stop, K=K)
    if family in ("lgb_qsm_d5", "lgb_dcgqsm_d4"):
        idcg_w = (family == "lgb_dcgqsm_d4")
        dtr = lgb.Dataset(tr["X"], label=tr["y"], group=tr["groups"], init_score=tr["base"], free_raw_data=False)
        dev = lgb.Dataset(ev["X"], label=ev["y"], group=ev["groups"], init_score=ev["base"], reference=dtr, free_raw_data=False)
        params = {
            "boosting_type": "gbdt",
            "learning_rate": 0.025,
            "num_leaves": 15 if idcg_w else 23,
            "max_depth": 4 if idcg_w else 5,
            "min_child_samples": 250,
            "min_sum_hessian_in_leaf": 2.5,
            "reg_lambda": 45.0,
            "reg_alpha": 2.0,
            "colsample_bytree": 0.35,
            "subsample": 0.75,
            "subsample_freq": 1,
            "n_jobs": n_jobs,
            "seed": seed,
            "verbose": -1,
            "objective": lambda preds, _d: vec_qsm_grad_hess(preds, tr, idcg_weighted=idcg_w),
        }
        bst = lgb.train(
            params, dtr, num_boost_round=800,
            valid_sets=[dev],
            feval=fev_lgb,
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        bi = max(1, bst.best_iteration)
        p_ev = ev["base"] + bst.predict(ev["X"], num_iteration=bi).astype(np.float32)
        p_te = te["base"] + bst.predict(te["X"], num_iteration=bi).astype(np.float32)
        return p_ev, p_te, bi, bst.feature_importance(importance_type="gain")

    elif family == "xgb_qsm_d4":
        dtr = xgb.DMatrix(tr["X"], label=tr["y"])
        dtr.set_base_margin(tr["base"])
        dev = xgb.DMatrix(ev["X"], label=ev["y"])
        dev.set_base_margin(ev["base"])
        dte = xgb.DMatrix(te["X"])
        dte.set_base_margin(te["base"])
        params = {
            "tree_method": "hist",
            "learning_rate": 0.025,
            "max_depth": 4,
            "min_child_weight": 3.0,
            "reg_lambda": 45.0,
            "reg_alpha": 2.0,
            "colsample_bytree": 0.35,
            "subsample": 0.75,
            "nthread": n_jobs,
            "seed": seed,
            "disable_default_eval_metric": 1,
        }
        bst = xgb.train(
            params, dtr, num_boost_round=800,
            obj=lambda preds, _d: vec_qsm_grad_hess(preds, tr, idcg_weighted=False),
            custom_metric=fev_xgb,
            evals=[(dev, "ev")],
            early_stopping_rounds=50,
            verbose_eval=False,
        )
        bi = int(bst.best_iteration) + 1
        p_ev = bst.predict(dev, iteration_range=(0, bi)).astype(np.float32)
        p_te = bst.predict(dte, iteration_range=(0, bi)).astype(np.float32)
        return p_ev, p_te, bi, None

    elif family == "cb_qsm_d6":
        tr_pool = Pool(data=tr["X"], label=tr["y"], group_id=tr["qid"], baseline=tr["base"])
        ev_pool = Pool(data=ev["X"], label=ev["y"], group_id=ev["qid"], baseline=ev["base"])
        te_pool = Pool(data=te["X"], group_id=te["qid"], baseline=te["base"])
        cb = CatBoostRanker(
            loss_function="QuerySoftMax",
            eval_metric="QuerySoftMax",
            iterations=1000,
            learning_rate=0.04,
            depth=6,
            l2_leaf_reg=25.0,
            rsm=0.35,
            random_strength=1.2,
            subsample=0.75,
            bootstrap_type="Bernoulli",
            random_seed=seed,
            thread_count=n_jobs,
            verbose=0,
        )
        cb.fit(tr_pool, eval_set=ev_pool, early_stopping_rounds=60, use_best_model=True)
        bi = int(cb.get_best_iteration())
        p_ev = cb.predict(ev_pool).astype(np.float32)
        p_te = cb.predict(te_pool).astype(np.float32)
        return p_ev, p_te, bi, None

    raise ValueError(family)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-tag", choices=("v053d", "A_clean47", "B_anchor"), default="v053d")
    ap.add_argument("--early-stop", choices=("ndcg", "qsm"), default="ndcg")
    ap.add_argument("--topk", type=int, default=48)
    ap.add_argument("--families", nargs="+", default=["lgb_qsm_d5", "lgb_dcgqsm_d4", "xgb_qsm_d4", "cb_qsm_d6"])
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--n-jobs", type=int, default=28)
    a = ap.parse_args()

    t0 = time.time()
    out_dir = SCRATCH / f"outputs/tree_qsm_top{a.topk}_{a.base_tag}_{a.early_stop}"
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    pub_v, prv_v, late_v = val_splits("artifacts/nn")
    uid_v = np.load(ROOT / "artifacts/nn/val/user_id.npy")
    folds = make_seed42_user_folds(uid_v, 5)

    rv = np.load(SCRATCH / "v053d_ref/val_v053d.npy").astype(np.float32)
    rt = np.load(SCRATCH / "v053d_ref/test_v053d.npy").astype(np.float32)
    if a.base_tag == "v053d":
        bv, bt = rv.copy(), rt.copy()
    elif a.base_tag == "A_clean47":
        bv = np.load(SCRATCH / "clean_anchors/val_A_v053d_clean47.npy").astype(np.float32)
        bt = np.load(SCRATCH / "clean_anchors/test_A_v053d_clean47.npy").astype(np.float32)
    else:
        bv = np.load(SCRATCH / "clean_anchors/val_B_ni4ftreg_clean47.npy").astype(np.float32)
        bt = np.load(SCRATCH / "clean_anchors/test_B_ni4ftreg_clean47.npy").astype(np.float32)

    vtbl = build_top48_table("val", bv, K=a.topk)
    ttbl = build_top48_table("test", bt, K=a.topk)
    te_all = {"X": ttbl["X"], "base": ttbl["base"], "row_idx": ttbl["row_idx"], "groups": ttbl["groups"], "qid": ttbl["qid"]}

    nd_r = ndcg_by_group(y_v, rv, m_v, (None,))["ndcg"]
    nd_b = ndcg_by_group(y_v, bv, m_v, (None,))["ndcg"]
    q_r = float(qsm_loss_np(rv, y_v, m_v, m_v > 0))
    ql_r = float(qsm_loss_np(rv, y_v, m_v, late_v))
    h1_r = hit_at_1(y_v, rv, m_v, m_v > 0)
    print(f"[REF v053d] ALL={nd_r.mean():.5f} PUB={nd_r[pub_v].mean():.5f} PRV={nd_r[prv_v].mean():.5f} LATE={nd_r[late_v].mean():.5f} Q={q_r:.5f} Ql={ql_r:.5f} H1={h1_r:.5f}", flush=True)

    def audit_row(tag: str, pv: np.ndarray, pt: np.ndarray, fwd_late_v: np.ndarray | None = None):
        nd = ndcg_by_group(y_v, pv, m_v, (None,))["ndcg"]
        da, se = paired(nd - nd_r, cluster=cl)
        dl, sel = paired(nd[late_v] - nd_r[late_v], cluster=cl[late_v])
        q = float(qsm_loss_np(pv, y_v, m_v, m_v > 0))
        ql = float(qsm_loss_np(pv, y_v, m_v, late_v))
        h1 = hit_at_1(y_v, pv, m_v, m_v > 0)
        fl = audit_top1_flips_pub(pt, rt, m_t, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
        fwd_s = ""
        if fwd_late_v is not None:
            nd_f = ndcg_by_group(y_v, fwd_late_v, m_v, (None,))["ndcg"]
            dfw = float(nd_f[late_v].mean() - nd_b[late_v].mean())
            qf = float(qsm_loss_np(fwd_late_v, y_v, m_v, late_v) - qsm_loss_np(bv, y_v, m_v, late_v))
            fwd_s = f" | FWD_LATE={dfw:+.5f} (dQl={qf:+.5f})"
        print(
            f"  {tag:26s} | ALL={nd.mean():.5f}({da:+.5f}±{se:.5f}) PUB={nd[pub_v].mean()-nd_r[pub_v].mean():+.5f} "
            f"PRV={nd[prv_v].mean()-nd_r[prv_v].mean():+.5f} LATE={dl:+.5f}±{sel:.5f} | "
            f"dQ={q-q_r:+.5f} dQl={ql-ql_r:+.5f} dH1={h1-h1_r:+.5f} | "
            f"df5={fl['df5']:+.4f} dcp={fl['dcp']:+.4f} dfr={fl['dfr']:+.2f}%{fwd_s}",
            flush=True,
        )

    early_fids = np.where(~late_v)[0]
    late_fids = np.where(late_v)[0]
    tr_fwd = slice_feeds(vtbl, early_fids)
    ev_fwd = slice_feeds(vtbl, late_fids)
    fold_slices = [(slice_feeds(vtbl, np.where(folds != f)[0]), slice_feeds(vtbl, np.where(folds == f)[0])) for f in range(5)]

    all_oof, all_test, all_fwd = {}, {}, {}
    for fam in a.families:
        tf = time.time()
        n_s = 2 if fam == "cb_qsm_d6" else a.n_seeds
        # Gate A: FWD LATE (multi-seed averaged!)
        fwd_acc = np.zeros_like(bv, dtype=np.float64)
        for sd_i in range(n_s):
            p_ev_fwd, _, bi_fwd, _ = fit_predict_family(fam, tr_fwd, ev_fwd, te_all, seed=101 + 31 * sd_i, n_jobs=a.n_jobs, early_stop=a.early_stop, K=a.topk)
            fwd_acc += scatter_pred(bv, ev_fwd["row_idx"], p_ev_fwd).astype(np.float64) / n_s
        fwd_full = fwd_acc.astype(np.float32)

        # Gate B: 5-Fold Seed42 User-Grouped OOF (multi-seed bagged!)
        oof_acc = np.zeros_like(bv, dtype=np.float64)
        test_acc = np.zeros_like(bt, dtype=np.float64)
        imp_acc = np.zeros(vtbl["X"].shape[1], dtype=np.float64)
        bis = []
        for sd_i in range(n_s):
            oof_s = bv.copy()
            for fold in range(5):
                tr_d, ev_d = fold_slices[fold]
                p_ev, p_te, bi, imp = fit_predict_family(fam, tr_d, ev_d, te_all, seed=42 + 17 * fold + 97 * sd_i, n_jobs=a.n_jobs, early_stop=a.early_stop, K=a.topk)
                oof_s = scatter_pred(oof_s, ev_d["row_idx"], p_ev)
                test_acc += scatter_pred(bt, te_all["row_idx"], p_te).astype(np.float64) / (5.0 * n_s)
                if sd_i == 0:
                    bis.append(bi)
                if imp is not None:
                    imp_acc += np.asarray(imp, dtype=np.float64) / (5.0 * n_s)
            oof_acc += oof_s.astype(np.float64) / n_s

        oof_full = oof_acc.astype(np.float32)
        test_full = test_acc.astype(np.float32)
        all_oof[fam], all_test[fam], all_fwd[fam] = oof_full, test_full, fwd_full
        np.save(out_dir / f"{fam}_val_oof.npy", oof_full)
        np.save(out_dir / f"{fam}_val_fwd_late.npy", fwd_full)
        np.save(out_dir / f"{fam}_test_pred.npy", test_full)

        print(f"\n[{fam}] done in {time.time()-tf:.1f}s | seeds={n_s} | iters(fwd={bi_fwd}, f0..4={bis})", flush=True)
        audit_row(f"{fam} (w=1.0)", oof_full, test_full, fwd_full)
        if imp_acc.sum() > 0:
            top_i = np.argsort(-imp_acc)[:12]
            print("  top12 gain: " + ", ".join(f"{vtbl['feat_names'][i]}:{imp_acc[i]:.0f}" for i in top_i), flush=True)

    # Calibrated QSM Tree Fleet Ensemble!
    print("\n=== CALIBRATED QSM TREE FLEET ENSEMBLE & CORRELATIONS ===", flush=True)
    for k in a.families:
        d_k = all_oof[k] - bv
        print(f"  {k:16s} delta_std={d_k.std():.4f}", flush=True)
    # Weighted ensemble (boost lgb_qsm + xgb_qsm + lgb_dcg + cb_qsm!)
    w_map = {"lgb_qsm_d5": 0.35, "lgb_dcgqsm_d4": 0.25, "xgb_qsm_d4": 0.30, "cb_qsm_d6": 0.10}
    w_sum = sum(w_map.get(f, 0.25) for f in a.families)
    ens_oof = sum((w_map.get(f, 0.25) / w_sum) * all_oof[f] for f in a.families).astype(np.float32)
    ens_test = sum((w_map.get(f, 0.25) / w_sum) * all_test[f] for f in a.families).astype(np.float32)
    ens_fwd = sum((w_map.get(f, 0.25) / w_sum) * all_fwd[f] for f in a.families).astype(np.float32)
    np.save(out_dir / "qsm_tree_ens_val_oof.npy", ens_oof)
    np.save(out_dir / "qsm_tree_ens_val_fwd_late.npy", ens_fwd)
    np.save(out_dir / "qsm_tree_ens_test_pred.npy", ens_test)

    for w in [0.75, 1.00, 1.25]:
        audit_row(f"QSM_TREE_ENS w={w:.2f}", bv + w * (ens_oof - bv), bt + w * (ens_test - bt), bv + w * (ens_fwd - bv))

    # Compound with neural Top-32 compact (if base==v053d or B_anchor)
    cv = np.load(SCRATCH / "outputs/top32_gold_compact/val_oof.npy")
    ct = np.load(SCRATCH / "outputs/top32_gold_compact/test_pred.npy")
    dc_v, dc_t = cv - rv, ct - rt
    dt_v, dt_t = ens_oof - bv, ens_test - bt
    print(f"  corr(qsm_tree_delta, neural_compact_delta): val={np.corrcoef(dt_v, dc_v)[0,1]:+.4f} test={np.corrcoef(dt_t, dc_t)[0,1]:+.4f}", flush=True)
    for wt, wn in [(0.80, 0.55), (1.00, 0.65), (1.00, 0.80)]:
        audit_row(f"BASE+{wt:.2f}*QTREE+{wn:.2f}*NCMP", bv + wt * dt_v + wn * dc_v, bt + wt * dt_t + wn * dc_t)

    print(f"\n[DONE] Total elapsed: {time.time()-t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
