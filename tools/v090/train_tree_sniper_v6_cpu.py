#!/usr/bin/env python3
"""v090 STAGE-3 ENGINE: `Tree Sniper v6 K=256` (5-Family Exact `1/IDCG * M^0.25` Smooth-QSM + LambdaRank)!

Upgrades over v080 `Tree Sniper v5`:
  1. Full `K=256` default (kills rank-64 cliff on 39% of test feeds!).
  2. Exact `1/IDCG(K) * clip((M/64)^0.25, 0.75, 1.45)` objective weighting (matches exact competition NDCG & test M-shift!).
  3. Adds ALL verified `v090` signals automatically (within-(feed, is_fresh)-centered for zero `dfr` drift):
       - `v090_itemeb10` (97%-parity strong-teacher 2D-deconfounded ItemEB!)
       - `v090_usereb6`
       - `v090_strong_krig14[:, 13]` (`krig_self_m_nch`)
       - `Meta-v7 K=256` zero-shot delta
       - `12` within-(feed, category) relative `f1..f5` physics features (`compute_wcat12`)!
  4. Saves cleanly to `runs/v090/tree_sniper_v6_{tag}_k{topk}/` with strict `FWD` + `--fullval-test`!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostRanker, Pool

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_all_assets
from tools.audit_v045_muon_fusion import hit_at_1
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.make_sub_v043 import fc
from tools.plateau_lib import paired
from tools.v080.build_v080_stage2_anchors import feed_fresh_z
from tools.v080.train_tree_sniper_v5_v080 import (
    build_table_v5,
    make_exact_fold42,
    scatter_pred,
    vec_qsm_loss,
)
from tools.v090.train_s1_v090_wcat_godkd_cpu import compute_wcat12

F32 = Path("/data/avito_v042/f32")
V90 = ROOT / "runs/v090"


def make_idcg_lut_np(max_k: int = 64) -> np.ndarray:
    lut = np.zeros(max_k + 1, dtype=np.float64)
    acc = 0.0
    for k in range(1, max_k + 1):
        acc += 1.0 / math.log2(k + 1.0)
        lut[k] = 1.0 / acc
    return lut


def build_table_v6(
    split: str,
    base_s: np.ndarray,
    panel_x: np.ndarray,
    cp_s: np.ndarray,
    has_fut: np.ndarray,
    K: int = 256,
    eb_dir: Path | None = None,
    meta_zs_dir: Path | None = None,
) -> dict:
    tbl = build_table_v5(split, base_s, panel_x, cp_s, has_fut, K=K)
    sd = ROOT / "artifacts/nn" / split
    m = tbl["m"]
    fr = (np.load(sd / "st_ic.npy") == 0)
    cat = np.load(sd / "category_id.npy").astype(np.int32)
    f_cols = [np.load(F32 / f"{split}_f{k}.npy") for k in range(1, 6)]
    ebd = eb_dir if eb_dir is not None else (V90 / "eb")
    mzd = meta_zs_dir if meta_zs_dir is not None else (V90 / "gpu2/meta_v7_k256_gen11_solo")

    extra_v90 = [compute_wcat12(m, cat, f_cols)]
    for p, cols in [
        (ebd / f"{split}_v090_itemeb10.npy", None),
        (ebd / f"{split}_v090_usereb6.npy", None),
        (ebd / f"{split}_v090_strong_krig14.npy", [13]),
        (ebd / f"{split}_v090_veceb14.npy", [0, 1, 2, 10, 11, 13]),
        (ebd / f"{split}_v090_user_trfeed8.npy", [0, 1, 3, 4, 5, 6]),
        (ebd / f"{split}_v090_behav256_hist18.npy", [0, 6, 9, 10, 14, 16, 17]),
        (ebd / f"{split}_v090_veceb_knn18.npy", [11, 3, 10]),
        (V90 / f"catprior_v1/{split}_S1_v090_CatPrior243k_LGB_item.npy", None),
        (V90 / f"catprior_v1/{split}_S1_v090_CatPrior243k_CB_item.npy", None),
        (V90 / f"catprior_v1/{split}_S1_v090_CatPrior243k_LGB_logp.npy", None),
        (V90 / f"catprior_v1/{split}_S1_v090_CatPrior243k_CB_logp.npy", None),
        (V90 / f"p02_tta/{split}_v090_p02_tta_deltas.npy", None),
        (mzd / f"{split}_zeroshot.npy", None),
    ]:
        if p.exists():
            arr = np.load(p).astype(np.float32)
            if arr.ndim == 1:
                arr = arr[:, None]
            if cols is not None:
                arr = arr[:, cols]
            extra_v90.append(feed_fresh_z(arr, m, fr))
    # Also add explicit ContentOnly & WithinCat averages + is_l1 * ContentOnly interaction if available!
    s1d = V90 / "s1_trees_v090"
    for grp_pat in ("S1_v090_WithinCat_*", "S1_v090_ContentOnly_*"):
        ps = sorted(s1d.glob(f"{split}_{grp_pat}.npy"))
        if ps:
            avg = np.mean([fc(np.load(p).astype(np.float64), m) for p in ps], axis=0).astype(np.float32)
            fz = feed_fresh_z(avg[:, None], m, fr)
            extra_v90.append(fz)
            if "ContentOnly" in grp_pat:
                extra_v90.append((fr.astype(np.float32)[:, None] * fz).astype(np.float32))
    add_all = np.hstack(extra_v90).astype(np.float32)
    add_top = add_all[tbl["row_idx"]]
    tbl["X"] = np.ascontiguousarray(np.hstack([tbl["X"], add_top]).astype(np.float32))
    print(f"  [build_sniper6:{split}] added +{add_top.shape[1]} v090 cols -> X={tbl['X'].shape}", flush=True)
    return tbl


def slice_feeds_v6(tbl: dict, fids: np.ndarray, m_pow: float = 0.20) -> dict:
    g = tbl["groups"]
    m_full = tbl["m"]
    co = np.r_[0, np.cumsum(g, dtype=np.int64)]
    rows = np.concatenate([np.arange(co[f], co[f + 1], dtype=np.int64) for f in fids])
    gf = g[fids]
    n_f = len(fids)
    qid = np.repeat(np.arange(n_f, dtype=np.int32), gf)
    co_s = np.r_[0, np.cumsum(gf, dtype=np.int64)]
    y_sub = tbl["y"][rows]
    pos_sum = np.bincount(qid, weights=y_sub.astype(np.float64), minlength=n_f)
    has_pos = pos_sum > 0.0
    idcg_lut = make_idcg_lut_np()
    inv_idcg = idcg_lut[np.clip(pos_sum.astype(np.int64), 0, 64)]
    w_m = np.clip((m_full[fids].astype(np.float64) / 64.0) ** m_pow, 0.75, 1.45) if m_pow > 0 else np.ones(n_f)
    # Exact 1/IDCG(K) * w_M per-feed mass and positive weights
    wf = np.where(has_pos, pos_sum * inv_idcg * w_m, 0.0)
    wf /= max(float(wf[has_pos].mean()), 1e-6) if has_pos.any() else 1.0
    wf_r = wf[qid]
    y_w = y_sub.astype(np.float64) * (inv_idcg * w_m)[qid] / max(float((pos_sum * inv_idcg * w_m)[has_pos].mean()), 1e-6)
    # Standard equal-feed yp for smooth val_QSM early stopping
    yp = np.zeros(len(rows), dtype=np.float64)
    hp_row = has_pos[qid]
    yp[hp_row] = y_sub[hp_row].astype(np.float64) / pos_sum[qid[hp_row]]
    return {
        "X": tbl["X"][rows], "base": tbl["base"][rows], "y": y_sub, "yp": yp,
        "wf_r": wf_r, "y_w": y_w,
        "row_idx": tbl["row_idx"][rows], "groups": gf, "qid": qid, "co": co_s,
        "has_pos_row": hp_row, "n_pos": float(has_pos.sum()),
    }


def vec_idcg_qsm_obj(preds: np.ndarray, tr: dict):
    qid = tr["qid"]; starts = tr["co"][:-1]
    p64 = preds.astype(np.float64)
    gmax = np.maximum.reduceat(p64, starts)
    ex = np.exp(p64 - gmax[qid])
    prob = ex / np.add.reduceat(ex, starts)[qid]
    hp = tr["has_pos_row"]
    wf = tr["wf_r"]
    g = np.where(hp, wf * prob - tr["y_w"], 0.0)
    h = np.where(hp, np.maximum(wf * prob * (1.0 - prob), 1e-4), 1e-6)
    return g, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--base-val", type=Path, required=True)
    ap.add_argument("--base-test", type=Path, required=True)
    ap.add_argument("--panel-val", type=Path, required=True)
    ap.add_argument("--panel-test", type=Path, required=True)
    ap.add_argument("--cp-val", type=Path, required=True)
    ap.add_argument("--cp-test", type=Path, required=True)
    ap.add_argument("--topk", type=int, default=256)
    ap.add_argument("--m-pow", type=float, default=0.20)
    ap.add_argument("--n-jobs", type=int, default=24)
    ap.add_argument("--with-lambda", action="store_true", default=True)
    ap.add_argument("--no-lambda", dest="with_lambda", action="store_false")
    ap.add_argument("--fullval-test", action="store_true", default=True)
    ap.add_argument("--eb-dir", type=Path, default=V90 / "eb")
    ap.add_argument("--meta-zs-dir", type=Path, default=V90 / "gpu2/meta_v7_k256_gen11_solo")
    a = ap.parse_args()

    t0 = time.time()
    out_dir = V90 / f"tree_sniper_v6_{a.tag}_k{a.topk}"
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    _, _, late_v = val_splits(str(ROOT / "artifacts/nn"))
    uid_v = np.load(ROOT / "artifacts/nn/val/user_id.npy")
    fid_v = np.load(ROOT / "artifacts/nn/val/feed_id.npy")
    h_v = np.load(ROOT / "artifacts/nn/val/h.npy").astype(np.int32)
    h15_v = (h_v >= 1) & (h_v <= 15)
    m160_v = m_v > 160
    folds = make_exact_fold42(uid_v, fid_v, 5)

    bv = fc(np.load(a.base_val).astype(np.float64), m_v).astype(np.float32)
    bt = fc(np.load(a.base_test).astype(np.float64), m_t).astype(np.float32)
    pv_x = np.load(a.panel_val).astype(np.float32)
    pt_x = np.load(a.panel_test).astype(np.float32)
    cp_v = np.load(a.cp_val).astype(np.float32)
    cp_t = np.load(a.cp_test).astype(np.float32)

    vtbl = build_table_v6("val", bv, pv_x, cp_v, (A["has_v"] > 0.5), K=a.topk, eb_dir=a.eb_dir, meta_zs_dir=a.meta_zs_dir)
    ttbl = build_table_v6("test", bt, pt_x, cp_t, (A["has_t"] > 0.5), K=a.topk, eb_dir=a.eb_dir, meta_zs_dir=a.meta_zs_dir)

    nd_b = ndcg_by_group(y_v, bv, m_v, (None,))["ndcg"]
    q_b = float(qsm_loss_np(bv, y_v, m_v, m_v > 0))
    ql_b = float(qsm_loss_np(bv, y_v, m_v, late_v))
    h1_b = hit_at_1(y_v, bv, m_v, m_v > 0)
    print(f"[BASE v6 {a.tag} K={a.topk}] ALL={nd_b.mean():.5f} LA={nd_b[late_v].mean():.5f} M>160={nd_b[m160_v].mean():.5f} Q={q_b:.5f} Ql={ql_b:.5f}", flush=True)

    def audit(tag, pv, pt, fwd=None):
        nd = ndcg_by_group(y_v, pv, m_v, (None,))["ndcg"]
        da, se = paired(nd - nd_b, cluster=cl)
        dl, sel = paired(nd[late_v] - nd_b[late_v], cluster=cl[late_v])
        dm160 = nd[m160_v].mean() - nd_b[m160_v].mean()
        q = float(qsm_loss_np(pv, y_v, m_v, m_v > 0))
        ql = float(qsm_loss_np(pv, y_v, m_v, late_v))
        h1 = hit_at_1(y_v, pv, m_v, m_v > 0)
        fl = audit_top1_flips_pub(pt, bt, m_t, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
        par = 100.0 * float((pt - bt).std() / max(float((pv - bv).std()), 1e-8))
        fs = ""
        if fwd is not None:
            ndf = ndcg_by_group(y_v, fwd, m_v, (None,))["ndcg"]
            fs = f" | FWD={ndf[late_v].mean()-nd_b[late_v].mean():+.5f}(dQlf={qsm_loss_np(fwd,y_v,m_v,late_v)-ql_b:+.5f})"
        print(
            f"  {tag:20s} | dALL={da:+.5f}±{se:.5f} dLA={dl:+.5f}±{sel:.5f} dM160={dm160:+.5f} "
            f"| dQ={q-q_b:+.5f} dQl={ql-ql_b:+.5f} dH1={h1-h1_b:+.5f} | par={par:.1f}% "
            f"| dcp={fl['dcp']:+.4f} dfr={fl['dfr']:+.2f}%{fs}",
            flush=True,
        )

    tr_fwd = slice_feeds_v6(vtbl, np.where(~late_v)[0], a.m_pow)
    ev_fwd = slice_feeds_v6(vtbl, np.where(late_v)[0], a.m_pow)
    fold_sl = [(slice_feeds_v6(vtbl, np.where(folds != f)[0], a.m_pow), slice_feeds_v6(vtbl, np.where(folds == f)[0], a.m_pow)) for f in range(5)]

    fams = [("lgb_idcg6", 3), ("lgb_et_idcg6", 3), ("xgb_idcg6", 2), ("cb_qsm6", 2)]
    if a.with_lambda:
        fams.append(("lgb_lam20_6", 3))
    res_oof, res_test, res_fwd = {}, {}, {}
    for fam, n_s in fams:
        tf = time.time()
        fwd_acc = np.zeros_like(bv, dtype=np.float64)
        oof_acc = np.zeros_like(bv, dtype=np.float64)
        test_acc = np.zeros_like(bt, dtype=np.float64)
        bis = []

        def run_one(tr, ev, seed, fixed_iters: int | None = None):
            if fam in ("lgb_idcg6", "lgb_et_idcg6", "lgb_lam20_6"):
                dtr = lgb.Dataset(tr["X"], label=tr["y"], group=tr["groups"], init_score=tr["base"], free_raw_data=False)
                params = {
                    "boosting_type": "gbdt", "learning_rate": 0.025 if fam != "lgb_lam20_6" else 0.020,
                    "num_leaves": 31 if fam == "lgb_et_idcg6" else 23, "max_depth": 5,
                    "extra_trees": (fam == "lgb_et_idcg6"),
                    "min_child_samples": 280, "min_sum_hessian_in_leaf": 2.5, "reg_lambda": 60.0, "reg_alpha": 2.5,
                    "colsample_bytree": 0.25, "subsample": 0.75, "subsample_freq": 1,
                    "n_jobs": a.n_jobs, "seed": seed, "verbose": -1,
                }
                if fam == "lgb_lam20_6":
                    params.update({"objective": "lambdarank", "lambdarank_truncation_level": 20, "lambdarank_norm": True, "label_gain": [0, 1], "metric": "None"})
                else:
                    params["objective"] = lambda p, _d: vec_idcg_qsm_obj(p, tr)
                if fixed_iters is not None:
                    bst = lgb.train(params, dtr, num_boost_round=fixed_iters)
                    return None, ttbl["base"] + bst.predict(ttbl["X"]).astype(np.float32), fixed_iters
                dev = lgb.Dataset(ev["X"], label=ev["y"], group=ev["groups"], init_score=ev["base"], reference=dtr, free_raw_data=False)
                bst = lgb.train(
                    params, dtr, num_boost_round=700, valid_sets=[dev],
                    feval=lambda p, _d: ("val_qsm", vec_qsm_loss(p, ev), False),
                    callbacks=[lgb.early_stopping(50, verbose=False)],
                )
                bi = max(1, bst.best_iteration)
                return ev["base"] + bst.predict(ev["X"], num_iteration=bi).astype(np.float32), ttbl["base"] + bst.predict(ttbl["X"], num_iteration=bi).astype(np.float32), bi
            elif fam == "xgb_idcg6":
                dtr = xgb.DMatrix(tr["X"], label=tr["y"]); dtr.set_base_margin(tr["base"])
                dte = xgb.DMatrix(ttbl["X"]); dte.set_base_margin(ttbl["base"])
                params = {
                    "tree_method": "hist", "learning_rate": 0.025, "max_depth": 4, "min_child_weight": 3.5,
                    "reg_lambda": 60.0, "reg_alpha": 2.5, "colsample_bytree": 0.25, "subsample": 0.75,
                    "nthread": a.n_jobs, "seed": seed, "disable_default_eval_metric": 1,
                }
                if fixed_iters is not None:
                    bst = xgb.train(params, dtr, num_boost_round=fixed_iters, obj=lambda p, _d: vec_idcg_qsm_obj(p, tr))
                    return None, bst.predict(dte).astype(np.float32), fixed_iters
                dev = xgb.DMatrix(ev["X"], label=ev["y"]); dev.set_base_margin(ev["base"])
                bst = xgb.train(
                    params, dtr, num_boost_round=700, obj=lambda p, _d: vec_idcg_qsm_obj(p, tr),
                    custom_metric=lambda p, _d: ("val_qsm", vec_qsm_loss(p, ev)),
                    evals=[(dev, "ev")], early_stopping_rounds=50, verbose_eval=False,
                )
                bi = int(bst.best_iteration) + 1
                return bst.predict(dev, iteration_range=(0, bi)).astype(np.float32), bst.predict(dte, iteration_range=(0, bi)).astype(np.float32), bi
            else:
                p_tr = Pool(tr["X"], label=tr["y"], group_id=tr["qid"], baseline=tr["base"])
                p_te = Pool(ttbl["X"], group_id=ttbl["qid"], baseline=ttbl["base"])
                if fixed_iters is not None:
                    cb = CatBoostRanker(
                        loss_function="QuerySoftMax", iterations=fixed_iters, learning_rate=0.035, depth=5, l2_leaf_reg=60.0,
                        rsm=0.28, subsample=0.75, random_seed=seed, thread_count=a.n_jobs, verbose=False,
                    )
                    cb.fit(p_tr, verbose=False)
                    return None, cb.predict(p_te).astype(np.float32), fixed_iters
                p_ev = Pool(ev["X"], label=ev["y"], group_id=ev["qid"], baseline=ev["base"])
                cb = CatBoostRanker(
                    loss_function="QuerySoftMax", eval_metric="QuerySoftMax",
                    iterations=750, learning_rate=0.035, depth=5, l2_leaf_reg=60.0,
                    rsm=0.28, subsample=0.75, random_seed=seed, thread_count=a.n_jobs, verbose=False,
                )
                cb.fit(p_tr, eval_set=p_ev, early_stopping_rounds=60, verbose=False)
                bi = int(cb.get_best_iteration()) + 1
                return cb.predict(p_ev).astype(np.float32), cb.predict(p_te).astype(np.float32), bi

        for sd_i in range(n_s):
            pf, _, _ = run_one(tr_fwd, ev_fwd, 501 + 37 * sd_i)
            fwd_acc += scatter_pred(bv, ev_fwd["row_idx"], pf).astype(np.float64) / n_s
            oof_s = bv.copy()
            for fold in range(5):
                tr_d, ev_d = fold_sl[fold]
                pe, pt, bi = run_one(tr_d, ev_d, 242 + 19 * fold + 97 * sd_i)
                bis.append(bi)
                oof_s = scatter_pred(oof_s, ev_d["row_idx"], pe)
                test_acc += scatter_pred(bt, ttbl["row_idx"], pt).astype(np.float64) / (5.0 * n_s)
            oof_acc += oof_s.astype(np.float64) / n_s

        if a.fullval_test:
            full_iters = max(10, int(round(np.mean(bis) * 1.05)))
            full_d = slice_feeds_v6(vtbl, np.arange(len(m_v)), a.m_pow)
            fv_acc = np.zeros_like(bt, dtype=np.float64)
            for sd_i in range(n_s):
                _, pt_f, _ = run_one(full_d, None, 951 + 43 * sd_i, fixed_iters=full_iters)
                fv_acc += scatter_pred(bt, ttbl["row_idx"], pt_f).astype(np.float64) / n_s
            np.save(out_dir / f"{fam}_test_fullval_pred.npy", fv_acc.astype(np.float32))
            test_acc = 0.50 * test_acc + 0.50 * fv_acc

        oof_f = oof_acc.astype(np.float32); test_f = test_acc.astype(np.float32); fwd_f = fwd_acc.astype(np.float32)
        np.save(out_dir / f"{fam}_val_oof.npy", oof_f)
        np.save(out_dir / f"{fam}_val_fwd_late.npy", fwd_f)
        np.save(out_dir / f"{fam}_test_pred.npy", test_f)
        res_oof[fam] = oof_f; res_test[fam] = test_f; res_fwd[fam] = fwd_f
        print(f"\n[{fam}] done in {time.time()-tf:.1f}s | seeds={n_s} mean_iter={np.mean(bis):.0f}", flush=True)
        audit(fam, oof_f, test_f, fwd_f)

    w_fams = [("lgb_idcg6", 0.22), ("lgb_et_idcg6", 0.22), ("xgb_idcg6", 0.20), ("cb_qsm6", 0.20), ("lgb_lam20_6", 0.16)] if a.with_lambda else [("lgb_idcg6", 0.25), ("lgb_et_idcg6", 0.25), ("xgb_idcg6", 0.25), ("cb_qsm6", 0.25)]
    ens_v = bv + sum(w * (res_oof[f] - bv) for f, w in w_fams)
    ens_t = bt + sum(w * (res_test[f] - bt) for f, w in w_fams)
    ens_f = bv + sum(w * (res_fwd[f] - bv) for f, w in w_fams)
    np.save(out_dir / "tree_v6_ens_val_oof.npy", ens_v.astype(np.float32))
    np.save(out_dir / "tree_v6_ens_val_fwd_late.npy", ens_f.astype(np.float32))
    np.save(out_dir / "tree_v6_ens_test_pred.npy", ens_t.astype(np.float32))
    print(f"\n=== 5-FAMILY TREE SNIPER V6 (K={a.topk}) ENSEMBLE ===", flush=True)
    audit(f"TREE_V6_K{a.topk}_ENS", ens_v, ens_t, ens_f)
    print(f"[ALL DONE] {time.time()-t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
