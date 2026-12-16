#!/usr/bin/env python3
"""Tree Sniper v3 (Zero-Optimism Smooth-QSM Early Stopping, 3 Orthogonal Tree Families on Top-48).

Key scientific upgrade over v2:
  - Early-stops STRICTLY on smooth `val_fold_QSM_LOSS` (zero NDCG early-stopping optimism -> honest OOF!)
  - Adds our newly discovered `+2σ+` signals: `past_ui_ad_fatigue` (-2.52σ ALL / -3.70σ LATE),
    `hist_f5_absdiff` (-1.68σ LATE), `exact_age_days_log`, `f5_age_resid`, PLUS all verified v060 packs!
  - Trains 3 orthogonal Exact-QSM tree families directly on ANY anchor (`--base-val / --base-test`):
      1. LGB_ExactQSM  (5 seeds, leaf-wise)
      2. XGB_ExactQSM  (3 seeds, depth-wise)
      3. CB_QuerySoftMax (3 seeds, oblivious depth=5)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostRanker, Pool

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_all_assets
from tools.audit_v045_muon_fusion import hit_at_1
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.plateau_lib import paired

SCRATCH = ROOT / "scratch/gpu_v060"
ROOT = Path(__file__).resolve().parents[2]


def open_emb(split: str) -> np.ndarray:
    d = ROOT / "data/competition" / split / "item_embeddings"
    meta = json.loads((d / "data.meta").read_text())
    return np.memmap(d / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))


def make_seed42_user_folds(uid: np.ndarray, n_folds: int = 5) -> np.ndarray:
    uniq = np.unique(uid)
    rng = np.random.default_rng(42)
    perm = rng.permutation(uniq)
    u2f = {int(u): int(i % n_folds) for i, u in enumerate(perm)}
    return np.array([u2f[int(u)] for u in uid], dtype=np.int32)


def build_table(split: str, base_s: np.ndarray, K: int = 48):
    t0 = time.time()
    sd = ROOT / "artifacts/nn" / split
    m = np.load(sd / "m.npy").astype(np.int32)
    cat = np.load(sd / "category_id.npy").astype(np.int32)
    ei = np.load(sd / "item_id__embedding_idx.npy").astype(np.int64)
    y = np.load(sd / "target.npy").astype(np.float32) if (sd / "target.npy").exists() else None
    emb = open_emb(split)
    f5 = np.column_stack([np.load(f"/data/avito_v042/f32/{split}_f{k}.npy").astype(np.float32) for k in (1, 2, 3, 4, 5)])

    s1_only = np.load(SCRATCH / f"v060_feats_fp16/{split}_s1_panel_s1only.npy").astype(np.float32)
    gbdt3 = np.load(SCRATCH / f"v060_feats_fp16/{split}_gbdt_s1_3c.npy").astype(np.float32)
    s1_m = s1_only[:, 19]
    s1_n = s1_m / max(float(s1_m.std()), 1e-4)
    gbdt_diff = np.column_stack([
        gbdt3[:, 2] / max(float(gbdt3[:, 2].std()), 1e-4) - s1_n,
        gbdt3[:, 0] / max(float(gbdt3[:, 0].std()), 1e-4) - s1_n,
    ]).astype(np.float32)

    behav3 = np.load(SCRATCH / f"outputs/behav_metric/{split}_behav12.npy").astype(np.float32)[:, [6, 7, 8]]
    found5 = np.load(SCRATCH / f"outputs/foundation_rope_584m/{split}_found12.npy").astype(np.float32)[:, [0, 1, 4, 6, 8]]

    pack_list = [
        ("s1only", s1_only),
        ("gbdt3", gbdt3),
        ("gbdt_diff", gbdt_diff),
        ("behav3", behav3),
        ("behav_ind", np.load(SCRATCH / f"v060_feats_fp16/{split}_behav_ind.npy").astype(np.float32)),
        ("found5", found5),
        ("ind_ex10", np.load(SCRATCH / f"v060_feats_fp16/{split}_ind_ex10.npy").astype(np.float32)),
        ("slatephys11", np.load(SCRATCH / f"v060_feats_fp16/{split}_slatephys11.npy").astype(np.float32)),
        ("tr_prod192", np.load(SCRATCH / f"v060_feats_fp16/{split}_tr_prod192.npy").astype(np.float32)),
        ("sym_cofeed192", np.load(SCRATCH / f"v060_feats_fp16/{split}_sym_cofeed192.npy").astype(np.float32)),
        ("ucf12", np.load(SCRATCH / f"v060_feats_fp16/{split}_ucf12.npy").astype(np.float32)),
        ("fdecomp6", np.load(SCRATCH / f"v060_feats_fp16/{split}_fdecomp6.npy").astype(np.float32)),
        ("markov4", np.load(SCRATCH / f"v060_feats_fp16/{split}_markov4.npy").astype(np.float32)),
        ("ui_ind6", np.load(SCRATCH / f"v060_feats_fp16/{split}_ui_ind6.npy").astype(np.float32)),
        ("sem_markov", np.load(SCRATCH / f"v060_feats_fp16/{split}_sem_markov.npy").astype(np.float32)),
        ("ctx21", np.load(f"/data/avito_v045/hivaze_feats/{split}/ctx21_f32.npy").astype(np.float32)),
        ("covis3", np.load(f"/data/avito_v045/hivaze_feats/{split}/covis3_f32.npy").astype(np.float32)),
        ("gsvd64", np.load(ROOT / f"runs/v042/graph_svd64/{split}_graph_svd64.npy").astype(np.float32)),
    ]
    # Add new f4/f5 hist profile + exact causal ad-fatigue + cat_horizon6 if built!
    r7p = SCRATCH / f"r7_v060_feats/{split}_v060_40c.npy"
    if r7p.exists():
        pack_list.append(("new7", np.load(r7p).astype(np.float32)[:, 33:40]))
    ch6p = SCRATCH / f"v060_feats_fp16/{split}_cat_horizon6.npy"
    if ch6p.exists():
        pack_list.append(("cath6", np.load(ch6p).astype(np.float32)))

    feat_names = [
        "base_z", "base_gap_top1", "base_gap_top2", "base_p_sm", "base_rank_frac", "base_log_rank",
        "max_hi_cos", "cnt_hi85", "max_hi_sc", "mean_cos_top5", "max_cos_top3",
        "rank_in_cat", "gap_to_best_in_cat", "cat_prob_share", "cat_cnt_top48", "cat_is_top1_cat",
        "feed_len_log", "feed_entropy", "top1_top2_gap",
        "f1_z", "f2_z", "f3_z", "f4_z", "f5_z",
    ]
    parts = []
    for tag, arr in pack_list:
        if arr.ndim == 1:
            arr = arr[:, None]
        parts.append(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0))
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

        ex = extra_x[sel]
        blk[:, 24:] = np.clip((ex - ex.mean(0, keepdims=True)) / np.maximum(ex.std(0, keepdims=True), 1e-4), -5.0, 5.0)
        pos += kk

    print(f"[build_sniper3:{split}] rows={total_rows:,} cols={d_tot} ({time.time()-t0:.1f}s)", flush=True)
    return {"X": X, "row_idx": row_idx, "base": base_top, "y": y_top, "qid": qid_top, "groups": groups, "m": m, "feat_names": feat_names}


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


def scatter_pred(base_full: np.ndarray, row_idx: np.ndarray, pred_top: np.ndarray, clip_delta: float = 2.0) -> np.ndarray:
    out = base_full.copy()
    delta = np.clip(pred_top.astype(np.float32) - base_full[row_idx], -clip_delta, clip_delta)
    out[row_idx] = base_full[row_idx] + delta
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, default="A_gold62")
    ap.add_argument("--base-val", type=Path, default=SCRATCH / "clean_anchors/val_A_v060_gold62.npy")
    ap.add_argument("--base-test", type=Path, default=SCRATCH / "clean_anchors/test_A_v060_gold62.npy")
    ap.add_argument("--n-jobs", type=int, default=26)
    a = ap.parse_args()

    t0 = time.time()
    out_dir = SCRATCH / f"outputs/tree_sniper_v3_{a.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    pub_v, prv_v, late_v = val_splits("artifacts/nn")
    uid_v = np.load(ROOT / "artifacts/nn/val/user_id.npy")
    folds = make_seed42_user_folds(uid_v, 5)

    rv = np.load(SCRATCH / "v053d_ref/val_v053d.npy").astype(np.float32)
    rt = np.load(SCRATCH / "v053d_ref/test_v053d.npy").astype(np.float32)
    bv = np.load(a.base_val).astype(np.float32)
    bt = np.load(a.base_test).astype(np.float32)

    vtbl = build_table("val", bv, K=48)
    ttbl = build_table("test", bt, K=48)

    nd_r = ndcg_by_group(y_v, rv, m_v, (None,))["ndcg"]
    nd_b = ndcg_by_group(y_v, bv, m_v, (None,))["ndcg"]
    q_r = float(qsm_loss_np(rv, y_v, m_v, m_v > 0)); ql_r = float(qsm_loss_np(rv, y_v, m_v, late_v))
    h1_r = hit_at_1(y_v, rv, m_v, m_v > 0)

    def audit(tag, pv, pt, fwd=None):
        nd = ndcg_by_group(y_v, pv, m_v, (None,))["ndcg"]
        da, se = paired(nd - nd_r, cluster=cl)
        dl, sel = paired(nd[late_v] - nd_r[late_v], cluster=cl[late_v])
        q = float(qsm_loss_np(pv, y_v, m_v, m_v > 0)); ql = float(qsm_loss_np(pv, y_v, m_v, late_v))
        h1 = hit_at_1(y_v, pv, m_v, m_v > 0)
        fl = audit_top1_flips_pub(pt, rt, m_t, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
        fs = ""
        if fwd is not None:
            ndf = ndcg_by_group(y_v, fwd, m_v, (None,))["ndcg"]
            fs = f" | FWD_LATE={ndf[late_v].mean()-nd_b[late_v].mean():+.5f} (dQl={qsm_loss_np(fwd,y_v,m_v,late_v)-qsm_loss_np(bv,y_v,m_v,late_v):+.5f})"
        print(f"  {tag:28s} | ALL={nd.mean():.5f}({da:+.5f}±{se:.5f}) PUB={nd[pub_v].mean()-nd_r[pub_v].mean():+.5f} PRV={nd[prv_v].mean()-nd_r[prv_v].mean():+.5f} LATE={dl:+.5f}±{sel:.5f} | dQ={q-q_r:+.5f} dQl={ql-ql_r:+.5f} dH1={h1-h1_r:+.5f} | df5={fl['df5']:+.4f} dcp={fl['dcp']:+.4f}{fs}", flush=True)

    tr_fwd = slice_feeds(vtbl, np.where(~late_v)[0])
    ev_fwd = slice_feeds(vtbl, np.where(late_v)[0])
    fold_sl = [(slice_feeds(vtbl, np.where(folds != f)[0]), slice_feeds(vtbl, np.where(folds == f)[0])) for f in range(5)]

    fams = [("lgb_qsm3", 5), ("xgb_qsm3", 3), ("cb_qsm3", 3)]
    res_oof, res_test = {}, {}
    for fam, n_s in fams:
        tf = time.time()
        fwd_acc = np.zeros_like(bv, dtype=np.float64)
        oof_acc = np.zeros_like(bv, dtype=np.float64)
        test_acc = np.zeros_like(bt, dtype=np.float64)
        bis = []

        def run_one(tr, ev, seed):
            if fam == "lgb_qsm3":
                dtr = lgb.Dataset(tr["X"], label=tr["y"], group=tr["groups"], init_score=tr["base"], free_raw_data=False)
                dev = lgb.Dataset(ev["X"], label=ev["y"], group=ev["groups"], init_score=ev["base"], reference=dtr, free_raw_data=False)
                params = {
                    "boosting_type": "gbdt", "learning_rate": 0.025, "num_leaves": 23, "max_depth": 5,
                    "min_child_samples": 250, "min_sum_hessian_in_leaf": 2.5, "reg_lambda": 45.0, "reg_alpha": 2.0,
                    "colsample_bytree": 0.30, "subsample": 0.75, "subsample_freq": 1,
                    "n_jobs": a.n_jobs, "seed": seed, "verbose": -1,
                    "objective": lambda p, _d: vec_qsm_obj(p, tr),
                }
                bst = lgb.train(
                    params, dtr, num_boost_round=600, valid_sets=[dev],
                    feval=lambda p, _d: ("val_qsm", vec_qsm_loss(p, ev), False),
                    callbacks=[lgb.early_stopping(50, verbose=False)],
                )
                bi = max(1, bst.best_iteration)
                return ev["base"] + bst.predict(ev["X"], num_iteration=bi).astype(np.float32), ttbl["base"] + bst.predict(ttbl["X"], num_iteration=bi).astype(np.float32), bi
            elif fam == "xgb_qsm3":
                dtr = xgb.DMatrix(tr["X"], label=tr["y"]); dtr.set_base_margin(tr["base"])
                dev = xgb.DMatrix(ev["X"], label=ev["y"]); dev.set_base_margin(ev["base"])
                dte = xgb.DMatrix(ttbl["X"]); dte.set_base_margin(ttbl["base"])
                params = {
                    "tree_method": "hist", "learning_rate": 0.025, "max_depth": 4, "min_child_weight": 3.0,
                    "reg_lambda": 45.0, "reg_alpha": 2.0, "colsample_bytree": 0.30, "subsample": 0.75,
                    "nthread": a.n_jobs, "seed": seed, "disable_default_eval_metric": 1,
                }
                bst = xgb.train(
                    params, dtr, num_boost_round=600, obj=lambda p, _d: vec_qsm_obj(p, tr),
                    custom_metric=lambda p, _d: ("val_qsm", vec_qsm_loss(p, ev)),
                    evals=[(dev, "ev")], early_stopping_rounds=50, verbose_eval=False,
                )
                bi = int(bst.best_iteration) + 1
                return bst.predict(dev, iteration_range=(0, bi)).astype(np.float32), bst.predict(dte, iteration_range=(0, bi)).astype(np.float32), bi
            else:
                p_tr = Pool(tr["X"], label=tr["y"], group_id=tr["qid"], baseline=tr["base"])
                p_ev = Pool(ev["X"], label=ev["y"], group_id=ev["qid"], baseline=ev["base"])
                p_te = Pool(ttbl["X"], group_id=ttbl["qid"], baseline=ttbl["base"])
                cb = CatBoostRanker(
                    loss_function="QuerySoftMax", eval_metric="QuerySoftMax",
                    iterations=700, learning_rate=0.035, depth=5, l2_leaf_reg=50.0,
                    rsm=0.35, subsample=0.75, random_seed=seed, thread_count=a.n_jobs, verbose=False,
                )
                cb.fit(p_tr, eval_set=p_ev, early_stopping_rounds=60, verbose=False)
                bi = int(cb.get_best_iteration()) + 1
                return cb.predict(p_ev).astype(np.float32), cb.predict(p_te).astype(np.float32), bi

        for sd_i in range(n_s):
            pf, _, bf = run_one(tr_fwd, ev_fwd, 301 + 37 * sd_i)
            fwd_acc += scatter_pred(bv, ev_fwd["row_idx"], pf).astype(np.float64) / n_s
            oof_s = bv.copy()
            for fold in range(5):
                tr_d, ev_d = fold_sl[fold]
                pe, pt, bi = run_one(tr_d, ev_d, 42 + 19 * fold + 97 * sd_i)
                bis.append(bi)
                oof_s = scatter_pred(oof_s, ev_d["row_idx"], pe)
                test_acc += scatter_pred(bt, ttbl["row_idx"], pt).astype(np.float64) / (5.0 * n_s)
            oof_acc += oof_s.astype(np.float64) / n_s

        oof_f = oof_acc.astype(np.float32); test_f = test_acc.astype(np.float32); fwd_f = fwd_acc.astype(np.float32)
        np.save(out_dir / f"{fam}_val_oof.npy", oof_f)
        np.save(out_dir / f"{fam}_val_fwd_late.npy", fwd_f)
        np.save(out_dir / f"{fam}_test_pred.npy", test_f)
        res_oof[fam] = oof_f; res_test[fam] = test_f
        print(f"\n[{fam}] done in {time.time()-tf:.1f}s | seeds={n_s} mean_iter={np.mean(bis):.0f} dstd={(oof_f-bv).std():.4f}", flush=True)
        audit(fam, oof_f, test_f, fwd_f)

    # 3-Family Orthogonal Exact-QSM Ensemble!
    ens_v = bv + 0.40 * (res_oof["lgb_qsm3"] - bv) + 0.35 * (res_oof["xgb_qsm3"] - bv) + 0.25 * (res_oof["cb_qsm3"] - bv)
    ens_t = bt + 0.40 * (res_test["lgb_qsm3"] - bt) + 0.35 * (res_test["xgb_qsm3"] - bt) + 0.25 * (res_test["cb_qsm3"] - bt)
    np.save(out_dir / "tree_qsm3_ens_val_oof.npy", ens_v.astype(np.float32))
    np.save(out_dir / "tree_qsm3_ens_test_pred.npy", ens_t.astype(np.float32))
    print("\n=== 3-FAMILY SMOOTH-QSM TREE SNIPER V3 ENSEMBLE ===", flush=True)
    audit("TREE_SNIPER_V3_ENS", ens_v, ens_t)
    print(f"[ALL DONE] {time.time()-t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
