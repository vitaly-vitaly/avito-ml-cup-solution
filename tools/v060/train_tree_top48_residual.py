#!/usr/bin/env python3
"""Orthogonal 4-Family Tree-Based Residual Top-48 Ranker Ensemble (CPU 32-core).

Families (ALL trained as shrunk residuals directly on top of `init_score = base`):
  1. LGB_ExactQSM    : LightGBM with exact per-feed QuerySoftMax gradient/hessian
  2. LGB_LambdaRank  : LightGBM LambdaRank (truncation=16)
  3. CB_QuerySoftMax : CatBoost oblivious trees (depth=5) with QuerySoftMax
  4. XGB_RankNDCG    : XGBoost rank:ndcg (ndcg_exp_gain=False, depth=4)

Strict Zero-Leak & Zero-Shift Discipline:
  - ZERO wcp0 / v12_bp / fj12_zb / r6_* / LG36 / SEM24 columns (avoids undoing wcp0 -> preserves test_pub dcp!)
  - Pure-stationary Gold Feature Pack (154 cols):
      24 Top-48 slate/duplicate/category/entropy cols + s1_panel_s1only(27) + ind_ex10(10)
      + slatephys11(11) + tr_prod192(10) + sym_cofeed192(10) + ucf12(12) + fdecomp6(6)
      + markov4(4) + ctx21(21) + covis3(3) + graph_svd64(16)
  - Strict Dual Validation:
      Gate A: Chronological Forward Validation (train ~late_v -> eval late_v)
      Gate B: Exact 5-Fold Seed42 User-Grouped OOF + Full 6-Gate test_pub audit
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


def build_top48_table(split: str, base_s: np.ndarray, K: int = 48):
    t0 = time.time()
    sd = ROOT / "artifacts/nn" / split
    m = np.load(sd / "m.npy").astype(np.int32)
    cat = np.load(sd / "category_id.npy").astype(np.int32)
    ei = np.load(sd / "item_id__embedding_idx.npy").astype(np.int64)
    y = np.load(sd / "target.npy").astype(np.float32) if (sd / "target.npy").exists() else None
    emb = open_emb(ROOT / "data/competition" / split)

    f5 = np.column_stack([
        np.load(f"/data/avito_v042/f32/{split}_f{k}.npy").astype(np.float32)
        for k in (1, 2, 3, 4, 5)
    ])

    pack_paths = [
        ("s1only", SCRATCH / f"v060_feats_fp16/{split}_s1_panel_s1only.npy"),
        ("ind_ex10", SCRATCH / f"v060_feats_fp16/{split}_ind_ex10.npy"),
        ("slatephys11", SCRATCH / f"v060_feats_fp16/{split}_slatephys11.npy"),
        ("tr_prod192", SCRATCH / f"v060_feats_fp16/{split}_tr_prod192.npy"),
        ("sym_cofeed192", SCRATCH / f"v060_feats_fp16/{split}_sym_cofeed192.npy"),
        ("ucf12", SCRATCH / f"v060_feats_fp16/{split}_ucf12.npy"),
        ("fdecomp6", SCRATCH / f"v060_feats_fp16/{split}_fdecomp6.npy"),
        ("markov4", SCRATCH / f"v060_feats_fp16/{split}_markov4.npy"),
        ("ctx21", Path(f"/data/avito_v045/hivaze_feats/{split}/ctx21_f32.npy")),
        ("covis3", Path(f"/data/avito_v045/hivaze_feats/{split}/covis3_f32.npy")),
        ("gsvd64", ROOT / f"runs/v042/graph_svd64/{split}_graph_svd64.npy"),
    ]
    parts = []
    feat_names = [
        "base_z", "base_gap_top1", "base_gap_top2", "base_p_sm", "base_rank_frac", "base_log_rank",
        "max_hi_cos", "cnt_hi85", "max_hi_sc", "mean_cos_top5", "max_cos_top3",
        "rank_in_cat", "gap_to_best_in_cat", "cat_prob_share", "cat_cnt_top48", "cat_is_top1_cat",
        "feed_len_log", "feed_entropy", "top1_top2_gap",
        "f1_z", "f2_z", "f3_z", "f4_z", "f5_z",
    ]
    for tag, p in pack_paths:
        arr = np.load(p).astype(np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        parts.append(arr)
        for j in range(arr.shape[1]):
            feat_names.append(f"{tag}_{j}")
    extra_x = np.hstack(parts).astype(np.float32)
    d_ex = extra_x.shape[1]
    d_tot = 24 + d_ex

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

        # Safe content embeddings
        eif = ei[sel]
        has_e = (eif >= 0)
        em = np.asarray(emb[np.maximum(eif, 0)], dtype=np.float32)
        em /= np.maximum(np.linalg.norm(em, axis=1, keepdims=True), 1e-6)
        em *= has_e[:, None].astype(np.float32)
        cos_m = em @ em.T
        cats = cat[sel]
        same_c = (cats[:, None] == cats[None, :])

        # Higher-rank duplicate cannibalization (j < i)
        upper = np.triu(np.ones((kk, kk), dtype=bool), k=1).T
        cos_hi = np.where(upper, cos_m, -2.0)
        rk = np.arange(kk, dtype=np.float32)
        max_hi_cos = np.where(rk > 0, np.maximum(cos_hi.max(axis=1), 0.0), 0.0)
        cnt_hi85 = np.where(upper & (cos_m > 0.85), 1.0, 0.0).sum(axis=1)
        cos_hi_sc = np.where(upper & same_c, cos_m, -2.0)
        max_hi_sc = np.where(rk > 0, np.maximum(cos_hi_sc.max(axis=1), 0.0), 0.0)

        # Similarity to top-3 / top-5 peers (excluding self)
        cos_ns = cos_m.copy()
        np.fill_diagonal(cos_ns, -2.0)
        t5 = min(5, kk)
        t3 = min(3, kk)
        mean_cos_t5 = np.maximum(cos_ns[:, :t5], -1.0).mean(axis=1)
        max_cos_t3 = np.maximum(cos_ns[:, :t3].max(axis=1), 0.0)

        # Base stats & feed entropy
        b_mean = float(bs.mean())
        b_std = max(0.1, float(bs.std()))
        p_sm = np.exp(bs - bs[0]); p_sm /= p_sm.sum()
        ent = float(-(p_sm * np.log(np.maximum(p_sm, 1e-9))).sum())
        gap_top2 = bs - (bs[1] if kk > 1 else bs[0])
        t12_gap = float(bs[0] - (bs[1] if kk > 1 else bs[0]))

        # Within-category competition in Top-K
        rk_in_cat = np.zeros(kk, dtype=np.float32)
        gap_best_cat = np.zeros(kk, dtype=np.float32)
        cat_pshare = np.zeros(kk, dtype=np.float32)
        cat_cnt = np.zeros(kk, dtype=np.float32)
        seen_c: dict[int, tuple[int, float]] = {}
        # Precompute cat prob sum and count
        uniq_c, inv_c, cnt_c = np.unique(cats, return_inverse=True, return_counts=True)
        psum_c = np.bincount(inv_c, weights=p_sm, minlength=len(uniq_c))
        cat_pshare[:] = psum_c[inv_c]
        cat_cnt[:] = cnt_c[inv_c]
        for i in range(kk):
            c = int(cats[i])
            if c not in seen_c:
                seen_c[c] = (0, float(bs[i]))
                rk_in_cat[i] = 0.0
                gap_best_cat[i] = 0.0
            else:
                cnt_prev, best_b = seen_c[c]
                cnt_prev += 1
                seen_c[c] = (cnt_prev, best_b)
                rk_in_cat[i] = float(cnt_prev)
                gap_best_cat[i] = float(bs[i] - best_b)

        # f1..f5 z-scored within Top-K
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
    return {
        "X": X, "row_idx": row_idx, "base": base_top, "y": y_top,
        "qid": qid_top, "groups": groups, "m": m, "feat_names": feat_names,
    }


def make_lgb_qsm_obj(groups: np.ndarray):
    """Exact per-feed QuerySoftMax gradient & diagonal Hessian for LightGBM."""
    co = np.r_[0, np.cumsum(groups, dtype=np.int64)]
    n_f = len(groups)

    def fobj(preds: np.ndarray, train_data: lgb.Dataset):
        y = train_data.get_label()
        grad = np.zeros_like(preds, dtype=np.float64)
        hess = np.full_like(preds, 1e-6, dtype=np.float64)
        for f in range(n_f):
            s, e = int(co[f]), int(co[f + 1])
            yf = y[s:e]
            pf = yf.sum()
            if pf <= 0.0:
                continue
            bf = preds[s:e].astype(np.float64)
            bf = bf - bf.max()
            p = np.exp(bf)
            p /= p.sum()
            # Weight by 1.0 per feed (exact QSM average across positive feeds)
            grad[s:e] = p - (yf / pf)
            hess[s:e] = np.maximum(p * (1.0 - p), 1e-4)
        return grad, hess

    return fobj


def make_lgb_full_ndcg_eval(y_full: np.ndarray, base_full: np.ndarray, m_full: np.ndarray,
                            ev_row_idx: np.ndarray, ev_fids: np.ndarray):
    ev_mask = np.zeros(len(m_full), dtype=bool)
    ev_mask[ev_fids] = True

    def feval(preds: np.ndarray, eval_data: lgb.Dataset):
        sc = base_full.copy()
        sc[ev_row_idx] = preds.astype(np.float32)
        nd = ndcg_by_group(y_full, sc, m_full, (None,))["ndcg"]
        return "full_ndcg", float(nd[ev_mask].mean()), True

    return feval


def slice_feeds(tbl: dict, fids: np.ndarray):
    g = tbl["groups"]
    co = np.r_[0, np.cumsum(g, dtype=np.int64)]
    idx_list = [np.arange(co[f], co[f + 1], dtype=np.int64) for f in fids]
    rows = np.concatenate(idx_list)
    return {
        "X": tbl["X"][rows],
        "base": tbl["base"][rows],
        "y": tbl["y"][rows] if tbl["y"] is not None else None,
        "row_idx": tbl["row_idx"][rows],
        "groups": g[fids],
        "qid": np.repeat(np.arange(len(fids), dtype=np.int32), g[fids]),
    }


def scatter_pred(base_full: np.ndarray, row_idx: np.ndarray, pred_top: np.ndarray, clip_delta: float = 2.0) -> np.ndarray:
    out = base_full.copy()
    delta = np.clip(pred_top.astype(np.float32) - base_full[row_idx], -clip_delta, clip_delta)
    out[row_idx] = base_full[row_idx] + delta
    return out


def fit_predict_family(family: str, tr: dict, ev: dict, te: dict,
                       y_full: np.ndarray, base_val: np.ndarray, m_val: np.ndarray,
                       ev_fids: np.ndarray, seed: int, n_jobs: int = 32):
    if family == "lgb_qsm":
        dtr = lgb.Dataset(tr["X"], label=tr["y"], group=tr["groups"], init_score=tr["base"], free_raw_data=False)
        dev = lgb.Dataset(ev["X"], label=ev["y"], group=ev["groups"], init_score=ev["base"], reference=dtr, free_raw_data=False)
        params = {
            "boosting_type": "gbdt",
            "learning_rate": 0.03,
            "num_leaves": 23,
            "max_depth": 5,
            "min_child_samples": 250,
            "min_sum_hessian_in_leaf": 2.0,
            "reg_lambda": 40.0,
            "reg_alpha": 2.0,
            "colsample_bytree": 0.35,
            "subsample": 0.75,
            "subsample_freq": 1,
            "n_jobs": n_jobs,
            "seed": seed,
            "verbose": -1,
            "objective": make_lgb_qsm_obj(tr["groups"]),
        }
        bst = lgb.train(
            params, dtr, num_boost_round=600,
            valid_sets=[dev],
            feval=make_lgb_full_ndcg_eval(y_full, base_val, m_val, ev["row_idx"], ev_fids),
            callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        bi = max(1, bst.best_iteration)
        p_ev = ev["base"] + bst.predict(ev["X"], num_iteration=bi).astype(np.float32)
        p_te = te["base"] + bst.predict(te["X"], num_iteration=bi).astype(np.float32)
        return p_ev, p_te, bi, bst.feature_importance(importance_type="gain")

    elif family == "lgb_lambda":
        dtr = lgb.Dataset(tr["X"], label=tr["y"], group=tr["groups"], init_score=tr["base"], free_raw_data=False)
        dev = lgb.Dataset(ev["X"], label=ev["y"], group=ev["groups"], init_score=ev["base"], reference=dtr, free_raw_data=False)
        params = {
            "objective": "lambdarank",
            "metric": "None",
            "lambdarank_truncation_level": 16,
            "label_gain": [0, 1],
            "learning_rate": 0.02,
            "num_leaves": 23,
            "max_depth": 5,
            "min_child_samples": 250,
            "reg_lambda": 35.0,
            "reg_alpha": 2.0,
            "colsample_bytree": 0.35,
            "subsample": 0.75,
            "subsample_freq": 1,
            "n_jobs": n_jobs,
            "seed": seed,
            "verbose": -1,
        }
        bst = lgb.train(
            params, dtr, num_boost_round=600,
            valid_sets=[dev],
            feval=make_lgb_full_ndcg_eval(y_full, base_val, m_val, ev["row_idx"], ev_fids),
            callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        bi = max(1, bst.best_iteration)
        p_ev = ev["base"] + bst.predict(ev["X"], num_iteration=bi).astype(np.float32)
        p_te = te["base"] + bst.predict(te["X"], num_iteration=bi).astype(np.float32)
        return p_ev, p_te, bi, bst.feature_importance(importance_type="gain")

    elif family == "cb_qsm":
        tr_pool = Pool(data=tr["X"], label=tr["y"], group_id=tr["qid"], baseline=tr["base"])
        ev_pool = Pool(data=ev["X"], label=ev["y"], group_id=ev["qid"], baseline=ev["base"])
        te_pool = Pool(data=te["X"], group_id=te["qid"], baseline=te["base"])
        cb = CatBoostRanker(
            loss_function="QuerySoftMax",
            eval_metric="QuerySoftMax",
            iterations=900,
            learning_rate=0.03,
            depth=5,
            l2_leaf_reg=45.0,
            rsm=0.35,
            random_strength=1.5,
            subsample=0.75,
            bootstrap_type="Bernoulli",
            random_seed=seed,
            thread_count=n_jobs,
            verbose=0,
        )
        cb.fit(tr_pool, eval_set=ev_pool, early_stopping_rounds=70, use_best_model=True)
        bi = int(cb.get_best_iteration())
        p_ev = cb.predict(ev_pool).astype(np.float32)
        p_te = cb.predict(te_pool).astype(np.float32)
        return p_ev, p_te, bi, cb.get_feature_importance(tr_pool)

    elif family == "xgb_ndcg":
        dtr = xgb.DMatrix(tr["X"], label=tr["y"])
        dtr.set_group(tr["groups"])
        dtr.set_base_margin(tr["base"])
        dev = xgb.DMatrix(ev["X"], label=ev["y"])
        dev.set_group(ev["groups"])
        dev.set_base_margin(ev["base"])
        dte = xgb.DMatrix(te["X"])
        dte.set_group(te["groups"])
        dte.set_base_margin(te["base"])
        params = {
            "objective": "rank:ndcg",
            "eval_metric": "ndcg@16",
            "ndcg_exp_gain": False,
            "tree_method": "hist",
            "learning_rate": 0.02,
            "max_depth": 4,
            "min_child_weight": 100.0,
            "reg_lambda": 40.0,
            "reg_alpha": 2.0,
            "colsample_bytree": 0.35,
            "subsample": 0.75,
            "nthread": n_jobs,
            "seed": seed,
        }
        bst = xgb.train(
            params, dtr, num_boost_round=600,
            evals=[(dev, "ev")],
            early_stopping_rounds=60,
            verbose_eval=False,
        )
        bi = int(bst.best_iteration) + 1
        p_ev = bst.predict(dev, iteration_range=(0, bi)).astype(np.float32)
        p_te = bst.predict(dte, iteration_range=(0, bi)).astype(np.float32)
        return p_ev, p_te, bi, None

    raise ValueError(family)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-tag", choices=("v053d", "B_anchor"), default="v053d")
    ap.add_argument("--topk", type=int, default=48)
    ap.add_argument("--families", nargs="+", default=["lgb_qsm", "lgb_lambda", "cb_qsm", "xgb_ndcg"])
    ap.add_argument("--n-jobs", type=int, default=32)
    a = ap.parse_args()

    t0 = time.time()
    out_dir = SCRATCH / f"outputs/tree_top{a.topk}_{a.base_tag}"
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
    else:
        bv = np.load(SCRATCH / "clean_anchors/val_B_ni4ftreg_clean47.npy").astype(np.float32)
        bt = np.load(SCRATCH / "clean_anchors/test_B_ni4ftreg_clean47.npy").astype(np.float32)

    vtbl = build_top48_table("val", bv, K=a.topk)
    ttbl = build_top48_table("test", bt, K=a.topk)
    te_all = {
        "X": ttbl["X"], "base": ttbl["base"], "row_idx": ttbl["row_idx"],
        "groups": ttbl["groups"], "qid": ttbl["qid"],
    }

    nd_r = ndcg_by_group(y_v, rv, m_v, (None,))["ndcg"]
    nd_b = ndcg_by_group(y_v, bv, m_v, (None,))["ndcg"]
    q_r = float(qsm_loss_np(rv, y_v, m_v, m_v > 0))
    ql_r = float(qsm_loss_np(rv, y_v, m_v, late_v))
    h1_r = hit_at_1(y_v, rv, m_v, m_v > 0)
    print(f"[REF v053d] ALL={nd_r.mean():.5f} PUB={nd_r[pub_v].mean():.5f} PRV={nd_r[prv_v].mean():.5f} LATE={nd_r[late_v].mean():.5f} Q={q_r:.5f} Ql={ql_r:.5f} H1={h1_r:.5f}", flush=True)
    if a.base_tag != "v053d":
        print(f"[BASE {a.base_tag}] ALL={nd_b.mean():.5f} PUB={nd_b[pub_v].mean():.5f} PRV={nd_b[prv_v].mean():.5f} LATE={nd_b[late_v].mean():.5f}", flush=True)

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
            f"  {tag:24s} | ALL={nd.mean():.5f}({da:+.5f}±{se:.5f}) PUB={nd[pub_v].mean()-nd_r[pub_v].mean():+.5f} "
            f"PRV={nd[prv_v].mean()-nd_r[prv_v].mean():+.5f} LATE={dl:+.5f}±{sel:.5f} | "
            f"dQ={q-q_r:+.5f} dQl={ql-ql_r:+.5f} dH1={h1-h1_r:+.5f} | "
            f"df5={fl['df5']:+.4f} dcp={fl['dcp']:+.4f} dfr={fl['dfr']:+.2f}%{fwd_s}",
            flush=True,
        )

    early_fids = np.where(~late_v)[0]
    late_fids = np.where(late_v)[0]
    tr_fwd = slice_feeds(vtbl, early_fids)
    ev_fwd = slice_feeds(vtbl, late_fids)

    all_oof = {}
    all_test = {}
    all_fwd = {}

    for fam in a.families:
        tf = time.time()
        # Gate A: Strict Chronological Forward Validation (early -> late)
        p_ev_fwd, _, bi_fwd, _ = fit_predict_family(fam, tr_fwd, ev_fwd, te_all, y_v, bv, m_v, late_fids, seed=101, n_jobs=a.n_jobs)
        fwd_full = scatter_pred(bv, ev_fwd["row_idx"], p_ev_fwd)
        all_fwd[fam] = fwd_full

        # Gate B: Exact 5-Fold Seed42 User-Grouped OOF
        oof_full = bv.copy()
        test_acc = np.zeros_like(bt, dtype=np.float64)
        bis = []
        imp_acc = np.zeros(vtbl["X"].shape[1], dtype=np.float64)
        for fold in range(5):
            tr_f = np.where(folds != fold)[0]
            ev_f = np.where(folds == fold)[0]
            tr_d = slice_feeds(vtbl, tr_f)
            ev_d = slice_feeds(vtbl, ev_f)
            p_ev, p_te, bi, imp = fit_predict_family(fam, tr_d, ev_d, te_all, y_v, bv, m_v, ev_f, seed=42 + 17 * fold, n_jobs=a.n_jobs)
            oof_full = scatter_pred(oof_full, ev_d["row_idx"], p_ev)
            test_acc += scatter_pred(bt, te_all["row_idx"], p_te).astype(np.float64) / 5.0
            bis.append(bi)
            if imp is not None:
                imp_acc += np.asarray(imp, dtype=np.float64) / 5.0

        test_full = test_acc.astype(np.float32)
        all_oof[fam] = oof_full
        all_test[fam] = test_full
        np.save(out_dir / f"{fam}_val_oof.npy", oof_full)
        np.save(out_dir / f"{fam}_val_fwd_late.npy", fwd_full)
        np.save(out_dir / f"{fam}_test_pred.npy", test_full)

        print(f"\n[{fam}] done in {time.time()-tf:.1f}s | best_iters(fwd={bi_fwd}, folds={bis})", flush=True)
        audit_row(f"{fam} (w=1.0)", oof_full, test_full, fwd_full)
        if imp_acc.sum() > 0:
            top_i = np.argsort(-imp_acc)[:12]
            top_str = ", ".join(f"{vtbl['feat_names'][i]}:{imp_acc[i]:.0f}" for i in top_i)
            print(f"  top12 gain: {top_str}", flush=True)

    # Equal-weight & calibrated Tree Ensemble
    print("\n=== TREE ENSEMBLE & NEURAL+TREE ORTHOGONAL META-AUDIT ===", flush=True)
    ens_oof = np.mean([all_oof[f] for f in a.families], axis=0).astype(np.float32)
    ens_test = np.mean([all_test[f] for f in a.families], axis=0).astype(np.float32)
    ens_fwd = np.mean([all_fwd[f] for f in a.families], axis=0).astype(np.float32)
    np.save(out_dir / "tree_ens_val_oof.npy", ens_oof)
    np.save(out_dir / "tree_ens_val_fwd_late.npy", ens_fwd)
    np.save(out_dir / "tree_ens_test_pred.npy", ens_test)

    for w in [0.50, 0.75, 1.00]:
        audit_row(f"TREE_ENS w={w:.2f}", bv + w * (ens_oof - bv), bt + w * (ens_test - bt), bv + w * (ens_fwd - bv))

    # Blend with our neural Top-32 compact & panel (exact same 5-fold user split!)
    cv = np.load(SCRATCH / "outputs/top32_gold_compact/val_oof.npy")
    ct = np.load(SCRATCH / "outputs/top32_gold_compact/test_pred.npy")
    dc_v, dc_t = cv - rv, ct - rt
    dt_v, dt_t = ens_oof - bv, ens_test - bt
    print(f"  corr(tree_delta, neural_compact_delta): val={np.corrcoef(dt_v, dc_v)[0,1]:.4f} test={np.corrcoef(dt_t, dc_t)[0,1]:.4f}", flush=True)
    for wt, wn in [(0.50, 0.50), (0.65, 0.55), (0.75, 0.65), (1.00, 0.70)]:
        audit_row(f"BASE+{wt:.2f}*TREE+{wn:.2f}*NEUR", bv + wt * dt_v + wn * dc_v, bt + wt * dt_t + wn * dc_t)

    print(f"\n[DONE] Total elapsed: {time.time()-t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
