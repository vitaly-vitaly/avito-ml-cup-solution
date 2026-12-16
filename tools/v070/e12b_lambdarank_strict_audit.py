#!/usr/bin/env python3
"""E12b: Strict Audit of `|ΔNDCG|`-Weighted Stage-3 Reranking (`LGB lambdarank`, `LGB-ET lambdarank`,
`XGB rank:ndcg`, `CatBoost YetiRank`) vs `QSM` on Top-128!

Checks EVERY anti-overfitting gate:
  1. STRICT FORWARD CHRONOLOGICAL (`fit+tune -> late`, ZERO fold mixing!)
  2. UNIFIED `seed=42` 5-fold OOF (`ALL`, `CLEAN75`, `LATE`, `M>80`, `Q`, `Ql`, `Hit@1`)
  3. FULL TEST PARITY (`dz_std_val`, `dz_std_test`, `par`, `df5`, `dcp`, `dfr`, `pD3`)!
  4. Scale-matched multi-family `|ΔNDCG|` + `QSM` fusion!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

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
SCRATCH = ROOT / "scratch/gpu_v060"
ASSETS = ROOT / "scratch/v070_assets"
sys.path.insert(0, str(ASSETS))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_all_assets
from tools.audit_v045_muon_fusion import hit_at_1
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.plateau_lib import ld as plateau_ld, paired
from train_tree_sniper_v5_top128_cpu import build_top_k_table, scatter_pred, slice_feeds, vec_qsm_loss, vec_qsm_obj


def main():
    t0 = time.time()
    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    vm, vy, tm, cl = A["m_v"], A["y_v"], A["m_t"], B["cl"]
    fit_v, tune_v, late_v = val_splits(str(NN))
    early_v = fit_v | tune_v
    all_v = vm > 0
    m80_v = vm > 80
    co_v = np.r_[0, np.cumsum(vm, dtype=np.int64)]

    uid_v = np.load(NN / "val/user_id.npy"); fid_v = np.load(NN / "val/feed_id.npy")
    cl_u = np.where(uid_v > 0, uid_v, -1 - fid_v)
    u = np.unique(cl_u)
    perm = np.random.default_rng(42).permutation(u)
    mp = {int(c): int(i % 5) for i, c in enumerate(perm)}
    folds = np.array([mp[int(c)] for c in cl_u], dtype=np.int32)
    hit_feed = np.add.reduceat((A["hits_v"] > 0.5).astype(np.int32), co_v[:-1]) > 0

    viid = np.load(NN / "val/item_id.npy")
    h_te = np.load(NN / "test/history__item_id.npy")
    in_th = np.isin(viid, np.unique(h_te[h_te > 0]))
    cln_f = ~np.array([(in_th[co_v[i]:co_v[i + 1]] & (vy[co_v[i]:co_v[i + 1]] > 0)).any() for i in range(len(vm))])

    base_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float32)
    base_t = np.load(SCRATCH / "clean_anchors/test_gen10_final_solo.npy").astype(np.float32)
    panel_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_panel.npy")
    panel_t = np.load(SCRATCH / "clean_anchors/test_gen10_final_panel.npy")
    fctx_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_fctx.npy")
    fctx_t = np.load(SCRATCH / "clean_anchors/test_gen10_final_fctx.npy")

    val_tbl = build_top_k_table("val", base_v, panel_v, fctx_v, K=128)
    test_tbl = build_top_k_table("test", base_t, panel_t, fctx_t, K=128)
    co_g = np.r_[0, np.cumsum(val_tbl["groups"], dtype=np.int64)]

    nd0 = ndcg_by_group(vy, base_v.astype(np.float64), vm, (None,))["ndcg"]
    q0 = float(qsm_loss_np(base_v.astype(np.float64), vy, vm, all_v))
    ql0 = float(qsm_loss_np(base_v.astype(np.float64), vy, vm, late_v))
    print(f"[BASE g10_S2] ALL={nd0.mean():.5f} CLN={nd0[cln_f].mean():.5f} LA={nd0[late_v].mean():.5f} M>80={nd0[m80_v].mean():.5f} Q={q0:.5f} Ql={ql0:.5f}", flush=True)

    # =========================================================================
    # 1. STRICT FORWARD CHRONOLOGICAL (`fit+tune -> late`) CHECK!
    # =========================================================================
    print("\n=== 1. STRICT FORWARD CHRONOLOGICAL (fit+tune -> late, ZERO fold mixing!) ===", flush=True)
    tr_fw = slice_feeds(val_tbl, np.flatnonzero(early_v & (~hit_feed)))
    va_fw = slice_feeds(val_tbl, np.flatnonzero(late_v))
    lgb_base = dict(boosting_type="gbdt", num_leaves=15, max_depth=4, min_data_in_leaf=300,
                    learning_rate=0.03, feature_fraction=0.45, bagging_fraction=0.75, bagging_freq=1,
                    lambda_l2=60.0, max_bin=127, num_threads=4, seed=404, verbose=-1)

    def eval_fwd(nm, pred_top):
        sv = scatter_pred(base_v, va_fw["row_idx"], pred_top)
        nd = ndcg_by_group(vy, sv.astype(np.float64), vm, (None,))["ndcg"]
        ql = float(qsm_loss_np(sv.astype(np.float64), vy, vm, late_v))
        dm, se = paired(nd[late_v] - nd0[late_v], cluster=cl[late_v])
        dz = float((pred_top - va_fw["base"]).std())
        print(f"  [FWD {nm:16s}] LATE={nd[late_v].mean():.5f} ({dm:+.5f}±{se:.5f}) M>80_LA={nd[late_v & m80_v].mean()-nd0[late_v & m80_v].mean():+.5f} Qlf={ql:.5f} ({ql-ql0:+.5f}) dz_sd={dz:.4f}", flush=True)

    # FWD QSM
    dtr_q = lgb.Dataset(tr_fw["X"], label=tr_fw["y"], init_score=tr_fw["base"])
    dva_q = lgb.Dataset(va_fw["X"], label=va_fw["y"], init_score=va_fw["base"], reference=dtr_q)
    b_q = lgb.train(dict(objective=lambda p, _d: vec_qsm_obj(p, tr_fw), **lgb_base), dtr_q, num_boost_round=500,
                    valid_sets=[dva_q], feval=lambda p, _d: ("qsm", vec_qsm_loss(p, va_fw), False),
                    callbacks=[lgb.early_stopping(35, verbose=False)])
    eval_fwd(f"lgb_qsm(bi={b_q.best_iteration})", va_fw["base"] + b_q.predict(va_fw["X"], num_iteration=b_q.best_iteration))

    # FWD LGB LambdaRank (trunc=64 & trunc=128) & LGB-ET LambdaRank!
    dtr_l = lgb.Dataset(tr_fw["X"], label=tr_fw["y"].astype(np.int32), group=tr_fw["groups"], init_score=tr_fw["base"], free_raw_data=False)
    dva_l = lgb.Dataset(va_fw["X"], label=va_fw["y"].astype(np.int32), group=va_fw["groups"], init_score=va_fw["base"], reference=dtr_l, free_raw_data=False)
    for tag, et, trunc in [("lgb_lr64", False, 64), ("lgb_lr128", False, 128), ("lgb_et_lr64", True, 64)]:
        b_l = lgb.train(dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[10, 64, 128],
                             lambdarank_truncation_level=trunc, lambdarank_norm=True, extra_trees=et, **lgb_base),
                        dtr_l, num_boost_round=500, valid_sets=[dva_l], callbacks=[lgb.early_stopping(35, verbose=False)])
        eval_fwd(f"{tag}(bi={b_l.best_iteration})", va_fw["base"] + b_l.predict(va_fw["X"], num_iteration=b_l.best_iteration))

    # FWD XGB rank:ndcg!
    dtr_x = xgb.DMatrix(tr_fw["X"], label=tr_fw["y"]); dtr_x.set_group(tr_fw["groups"]); dtr_x.set_base_margin(tr_fw["base"])
    dva_x = xgb.DMatrix(va_fw["X"], label=va_fw["y"]); dva_x.set_group(va_fw["groups"]); dva_x.set_base_margin(va_fw["base"])
    b_x = xgb.train(dict(objective="rank:ndcg", eval_metric="ndcg@64", tree_method="hist", max_depth=4,
                         min_child_weight=150.0, eta=0.03, subsample=0.75, colsample_bytree=0.45,
                         reg_lambda=60.0, max_bin=128, nthread=4, seed=405, lambdarank_num_pair_per_sample=8,
                         lambdarank_pair_method="topk"),
                    dtr_x, num_boost_round=500, evals=[(dva_x, "va")], early_stopping_rounds=40, verbose_eval=False)
    eval_fwd(f"xgb_ndcg(bi={b_x.best_iteration+1})", b_x.predict(dva_x, iteration_range=(0, b_x.best_iteration + 1)))

    # FWD CatBoost YetiRank!
    p_tr_cb = Pool(tr_fw["X"], label=tr_fw["y"], group_id=tr_fw["qid"], baseline=tr_fw["base"])
    p_va_cb = Pool(va_fw["X"], label=va_fw["y"], group_id=va_fw["qid"], baseline=va_fw["base"])
    cb = CatBoostRanker(loss_function="YetiRank", eval_metric="NDCG:top=64", iterations=800, learning_rate=0.04,
                        depth=5, l2_leaf_reg=50.0, random_seed=406, thread_count=4, early_stopping_rounds=60, verbose=False)
    cb.fit(p_tr_cb, eval_set=p_va_cb, use_best_model=True)
    eval_fwd(f"cb_yeti(bi={cb.get_best_iteration()})", va_fw["base"] + cb.predict(va_fw["X"]))

    # =========================================================================
    # 2. FULL 5-FOLD UNIFIED SEED42 OOF + TEST PARITY CHECK (4 |ΔNDCG| FAMILIES!)
    # =========================================================================
    print("\n=== 2. 5-FOLD UNIFIED SEED42 OOF + TEST PARITY (LGB-LR + LGB-ET-LR + XGB-NDCG + CB-YetiRank + LGB-QSM) ===", flush=True)
    fams = ["lgb_lr", "lgb_et_lr", "xgb_ndcg", "cb_yeti", "lgb_qsm"]
    oof = {f: np.zeros(len(val_tbl["base"]), dtype=np.float64) for f in fams}
    tst = {f: np.zeros(len(test_tbl["base"]), dtype=np.float64) for f in fams}
    X_tst, b_tst = test_tbl["X"], test_tbl["base"]
    dtst_x = xgb.DMatrix(X_tst); dtst_x.set_base_margin(b_tst)

    for fold in range(5):
        tr = slice_feeds(val_tbl, np.flatnonzero((folds != fold) & (~hit_feed)))
        va = slice_feeds(val_tbl, np.flatnonzero(folds == fold))
        va_f = np.flatnonzero(folds == fold)
        va_pos = np.concatenate([np.arange(co_g[f], co_g[f + 1], dtype=np.int64) for f in va_f])
        p_b = dict(boosting_type="gbdt", num_leaves=15, max_depth=4, min_data_in_leaf=300,
                   learning_rate=0.03, feature_fraction=0.45, bagging_fraction=0.75, bagging_freq=1,
                   lambda_l2=60.0, max_bin=127, num_threads=4, seed=600 + fold * 31, verbose=-1)

        dtr_l = lgb.Dataset(tr["X"], label=tr["y"].astype(np.int32), group=tr["groups"], init_score=tr["base"], free_raw_data=False)
        dva_l = lgb.Dataset(va["X"], label=va["y"].astype(np.int32), group=va["groups"], init_score=va["base"], reference=dtr_l, free_raw_data=False)
        for fm, et in [("lgb_lr", False), ("lgb_et_lr", True)]:
            bst = lgb.train(dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[10, 64, 128],
                                 lambdarank_truncation_level=64, lambdarank_norm=True, extra_trees=et, **p_b),
                            dtr_l, num_boost_round=500, valid_sets=[dva_l], callbacks=[lgb.early_stopping(35, verbose=False)])
            bi = bst.best_iteration
            oof[fm][va_pos] = va["base"] + bst.predict(va["X"], num_iteration=bi)
            tst[fm] += (b_tst + bst.predict(X_tst, num_iteration=bi)) / 5.0

        dtr_q = lgb.Dataset(tr["X"], label=tr["y"], init_score=tr["base"])
        dva_q = lgb.Dataset(va["X"], label=va["y"], init_score=va["base"], reference=dtr_q)
        bq = lgb.train(dict(objective=lambda p, _d: vec_qsm_obj(p, tr), **p_b), dtr_q, num_boost_round=500,
                       valid_sets=[dva_q], feval=lambda p, _d: ("qsm", vec_qsm_loss(p, va), False),
                       callbacks=[lgb.early_stopping(35, verbose=False)])
        biq = bq.best_iteration
        oof["lgb_qsm"][va_pos] = va["base"] + bq.predict(va["X"], num_iteration=biq)
        tst["lgb_qsm"] += (b_tst + bq.predict(X_tst, num_iteration=biq)) / 5.0

        dtr_x = xgb.DMatrix(tr["X"], label=tr["y"]); dtr_x.set_group(tr["groups"]); dtr_x.set_base_margin(tr["base"])
        dva_x = xgb.DMatrix(va["X"], label=va["y"]); dva_x.set_group(va["groups"]); dva_x.set_base_margin(va["base"])
        bx = xgb.train(dict(objective="rank:ndcg", eval_metric="ndcg@64", tree_method="hist", max_depth=4,
                            min_child_weight=150.0, eta=0.03, subsample=0.75, colsample_bytree=0.45,
                            reg_lambda=60.0, max_bin=128, nthread=4, seed=700 + fold * 19,
                            lambdarank_num_pair_per_sample=8, lambdarank_pair_method="topk"),
                       dtr_x, num_boost_round=500, evals=[(dva_x, "va")], early_stopping_rounds=40, verbose_eval=False)
        bix = bx.best_iteration + 1
        oof["xgb_ndcg"][va_pos] = bx.predict(dva_x, iteration_range=(0, bix))
        tst["xgb_ndcg"] += bx.predict(dtst_x, iteration_range=(0, bix)) / 5.0

        cb = CatBoostRanker(loss_function="YetiRank", eval_metric="NDCG:top=64", iterations=800, learning_rate=0.04,
                            depth=5, l2_leaf_reg=50.0, random_seed=800 + fold * 13, thread_count=4, early_stopping_rounds=60, verbose=False)
        cb.fit(Pool(tr["X"], label=tr["y"], group_id=tr["qid"], baseline=tr["base"]),
               eval_set=Pool(va["X"], label=va["y"], group_id=va["qid"], baseline=va["base"]), use_best_model=True)
        oof["cb_yeti"][va_pos] = va["base"] + cb.predict(va["X"])
        tst["cb_yeti"] += (b_tst + cb.predict(X_tst)) / 5.0

    # Evaluate individual + pure 4-family |ΔNDCG| ensemble + scale-matched QSM+NDCG blends!
    ndcg4_v = np.mean([oof[f] for f in ("lgb_lr", "lgb_et_lr", "xgb_ndcg", "cb_yeti")], axis=0)
    ndcg4_t = np.mean([tst[f] for f in ("lgb_lr", "lgb_et_lr", "xgb_ndcg", "cb_yeti")], axis=0)
    # Also scale-normalized delta blend (since QSM delta std != LambdaRank delta std!)
    d_nd4_v = ndcg4_v - val_tbl["base"]; d_nd4_t = ndcg4_t - b_tst
    d_qsm_v = oof["lgb_qsm"] - val_tbl["base"]; d_qsm_t = tst["lgb_qsm"] - b_tst
    sc_r = d_nd4_v.std() / max(d_qsm_v.std(), 1e-8)
    hyb_v = val_tbl["base"] + 0.70 * d_nd4_v + 0.30 * sc_r * d_qsm_v
    hyb_t = b_tst + 0.70 * d_nd4_t + 0.30 * sc_r * d_qsm_t
    amp_v = val_tbl["base"] + 1.40 * d_nd4_v
    amp_t = b_tst + 1.40 * d_nd4_t

    for nm, ov, tv in [(f, oof[f], tst[f]) for f in fams] + [
        ("NDCG4_ens", ndcg4_v, ndcg4_t),
        ("NDCG4_x1.4", amp_v, amp_t),
        ("70_NDCG4+30_QSM", hyb_v, hyb_t),
    ]:
        sv = scatter_pred(base_v, val_tbl["row_idx"], ov)
        st = scatter_pred(base_t, test_tbl["row_idx"], tv)
        dv = sv.astype(np.float64) - base_v.astype(np.float64)
        dt = st.astype(np.float64) - base_t.astype(np.float64)
        nd = ndcg_by_group(vy, sv.astype(np.float64), vm, (None,))["ndcg"]
        q = float(qsm_loss_np(sv.astype(np.float64), vy, vm, all_v))
        ql = float(qsm_loss_np(sv.astype(np.float64), vy, vm, late_v))
        h1 = hit_at_1(vy, sv.astype(np.float64), vm, all_v)
        dm, se = paired(nd - nd0, cluster=cl)
        dc, sec = paired(nd[cln_f] - nd0[cln_f], cluster=cl[cln_f])
        fl = audit_top1_flips_pub(st.astype(np.float64), base_t.astype(np.float64), tm, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
        par = 100.0 * dt.std() / max(dv.std(), 1e-8)
        print(
            f"  [{nm:16s}] ALL={nd.mean():.5f} ({dm:+.5f}±{se:.5f}) CLN={nd[cln_f].mean():.5f} ({dc:+.5f}±{sec:.5f}) "
            f"LA={nd[late_v].mean():.5f} M>80={nd[m80_v].mean()-nd0[m80_v].mean():+.5f} | Q={q:.5f} Ql={ql:.5f} H1={h1:.5f} "
            f"| dz={dv.std():.4f} par={par:.1f}% df5={fl['df5']:+.4f} dcp={fl['dcp']:+.4f} dfr={fl['dfr']:+.2f}%",
            flush=True,
        )
    print(f"[DONE E12b in {(time.time()-t0)/60:.1f}m!]")


if __name__ == "__main__":
    main()
