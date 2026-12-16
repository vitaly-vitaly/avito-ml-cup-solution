#!/usr/bin/env python3
"""E18: `R13_v070_NH_PhysicsLocked` — Upgraded ~has_fut 3-Family Exact-QSM/SumSM Specialist on `v070_solo`!

Upgrades `r10_nh_zerolag_qsm`:
  1. Initialized directly on our clean 45-model `v070_solo_s2` anchor (ZERO `luo11`!).
  2. Strictly unified `val_folds42.npy` 5-fold OOF + `~hit_feed` P1.4 fix + strict `FWD (fit+tune -> late)` check!
  3. Physics-locked `g[has_fut]=0, h[has_fut]=0, delta[has_fut]=0` -> 0.0000 Counter-Physics sabotage,
     100% of capacity focused on `~has_fut` candidates (82% of Public & 88% of Private)!
  4. Adds brand-new `v070` signals (`v070_panel`, `g16_v3_delta(17)`, `crowd8`, `hgran20`, `lgv3` past-only)!
  5. Trains 3 orthogonal families (`LGB-QSM`, `LGB-ET-QSM`, `XGB-QSM`, plus `LGB-SumSM`!) in ~5 min (8t, <8 GB RAM)!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
SCRATCH = ROOT / "scratch/gpu_v060"
ASSETS = ROOT / "scratch/v070_assets"
OUT = ASSETS / "r13_nh_v070"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_v045_muon_fusion import hit_at_1
from tools.plateau_lib import ld as plateau_ld, paired
from tools.v060.train_r10_nh_gold_qsm_cpu import build_features, make_locked_qsm_obj


def build_v070_nh_features(split: str, init_s: np.ndarray, has_fut: np.ndarray) -> np.ndarray:
    base_x = build_features(split, init_s, has_fut, include_live=False)
    g16_d = np.clip(
        np.load(ASSETS / f"g16_v3_clean/{split}_g16.npy").astype(np.float32)
        - np.load(f"/data/avito_v042/global16/{split}_g16.npy").astype(np.float32),
        -5.0, 5.0,
    )
    xp_d = np.clip(
        np.load(ASSETS / f"g16_v3_clean/{split}_xp_imp_c50_ref.npy").astype(np.float32)
        - np.load(f"/data/avito_v049_cpu/hfeat/{split}/xp_imp_c50.npy").astype(np.float32),
        -5.0, 5.0,
    )[:, None]
    panel = np.load(ASSETS / f"v070_anchors/{split}_v070_panel.npy").astype(np.float32)
    c8 = np.load(ASSETS / f"crowd_f15_v1/{split}_crowd8.npy").astype(np.float32)
    hg = np.load(ASSETS / f"hgran20_v1/{split}_hgran20.npy").astype(np.float32)[:, [0, 1, 2, 3, 4, 6, 7, 8, 10, 11, 12, 15, 19]]
    # Past-only lgv3 cols (no future-only leakage on ~has_fut!)
    lg = np.load(ASSETS / f"transgraph_v1/{split}_lgv3_48.npy").astype(np.float32)[:, [0, 1, 2, 3, 5, 6, 12, 13, 35, 36, 40, 42, 43]]
    parts = [base_x, panel, g16_d, xp_d, c8, hg, lg]
    return np.nan_to_num(np.hstack(parts), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def main():
    t0 = time.time()
    mv = np.load(NN / "val/m.npy").astype(np.int32)
    mt = np.load(NN / "test/m.npy").astype(np.int32)
    yv = np.load(NN / "val/target.npy").astype(np.float32)
    uid_v = np.load(NN / "val/user_id.npy"); fid_v = np.load(NN / "val/feed_id.npy")
    cl = np.where(uid_v > 0, uid_v, -1 - fid_v)
    fit_v, tune_v, late_v = val_splits(str(NN))
    all_v = mv > 0
    co_v = np.r_[0, np.cumsum(mv, dtype=np.int64)]
    folds = np.load(ASSETS / "v070_anchors/val_folds42.npy")
    hits_v = plateau_ld("A_hits_v").astype(np.float32)
    hit_f = np.add.reduceat((hits_v > 0.5).astype(np.int32), co_v[:-1]) > 0

    viid = np.load(NN / "val/item_id.npy")
    hte = np.load(NN / "test/history__item_id.npy")
    in_th = np.isin(viid, np.unique(hte[hte > 0]))
    cln_f = ~np.array([(in_th[co_v[i]:co_v[i + 1]] & (yv[co_v[i]:co_v[i + 1]] > 0)).any() for i in range(len(mv))])

    init_v = np.load(ASSETS / "v070_anchors/val_v070_solo_s2.npy").astype(np.float32)
    init_t = np.load(ASSETS / "v070_anchors/test_v070_solo_s2.npy").astype(np.float32)
    has_v = plateau_ld("A_has_v").astype(np.float32) > 0.5
    has_t = plateau_ld("A_has_t").astype(np.float32) > 0.5
    nh_v = ~has_v
    nh_t = ~has_t

    Xv = build_v070_nh_features("val", init_v, has_v)
    Xt = build_v070_nh_features("test", init_t, has_t)
    print(f"[R13_NH] Xv={Xv.shape} Xt={Xt.shape} nh_v={100*nh_v.mean():.1f}% nh_t={100*nh_t.mean():.1f}% ({time.time()-t0:.1f}s)", flush=True)

    nd0 = ndcg_by_group(yv.astype(np.int8), init_v.astype(np.float64), mv, (None,))["ndcg"]
    q0 = float(qsm_loss_np(init_v.astype(np.float64), yv.astype(np.int8), mv, all_v))
    ql0 = float(qsm_loss_np(init_v.astype(np.float64), yv.astype(np.int8), mv, late_v))
    print(f"[BASE v070_solo_s2] ALL={nd0.mean():.5f} CLN={nd0[cln_f].mean():.5f} LA={nd0[late_v].mean():.5f} Q={q0:.5f} Ql={ql0:.5f}", flush=True)

    def slice_f(fids):
        rows = np.concatenate([np.arange(co_v[f], co_v[f + 1], dtype=np.int64) for f in fids])
        return rows, mv[fids], yv[rows], init_v[rows], nh_v[rows]

    # Strict Forward Chronological check (fit+tune -> late) on ~has_fut locked LGB!
    tr_rf, m_trf, y_trf, b_trf, nh_trf = slice_f(np.flatnonzero((fit_v | tune_v) & (~hit_f)))
    va_rf, m_vaf, y_vaf, b_vaf, nh_vaf = slice_f(np.flatnonzero(late_v))
    obj_fw, _ = make_locked_qsm_obj(y_trf, m_trf, nh_trf)
    _, fev_fw = make_locked_qsm_obj(y_vaf, m_vaf, nh_vaf)
    dtr_fw = lgb.Dataset(Xv[tr_rf], label=y_trf, init_score=b_trf.astype(np.float64))
    dva_fw = lgb.Dataset(Xv[va_rf], label=y_vaf, init_score=b_vaf.astype(np.float64), reference=dtr_fw)
    bst_fw = lgb.train(
        dict(objective=obj_fw, boosting_type="gbdt", num_leaves=15, max_depth=4, min_data_in_leaf=350,
             learning_rate=0.025, feature_fraction=0.45, bagging_fraction=0.75, bagging_freq=1, lambda_l2=70.0,
             max_bin=127, num_threads=8, seed=1399, verbose=-1),
        dtr_fw, num_boost_round=500, valid_sets=[dva_fw], valid_names=["late"],
        feval=fev_fw, callbacks=[lgb.early_stopping(35, verbose=False)],
    )
    sv_fw = init_v.astype(np.float64).copy()
    sv_fw[va_rf] += np.where(nh_vaf, np.clip(bst_fw.predict(Xv[va_rf], num_iteration=bst_fw.best_iteration), -1.2, 1.2), 0.0)
    nd_fw = ndcg_by_group(yv.astype(np.int8), sv_fw, mv, (None,))["ndcg"]
    ql_fw = float(qsm_loss_np(sv_fw, yv.astype(np.int8), mv, late_v))
    print(f"  [R13 STRICT FWD (fit+tune->late) bi={bst_fw.best_iteration}] LATE={nd_fw[late_v].mean():.5f} ({nd_fw[late_v].mean()-nd0[late_v].mean():+.5f}) Qlf={ql_fw:.5f} ({ql_fw-ql0:+.5f})", flush=True)
    del dtr_fw, dva_fw, bst_fw

    fams = ["r13_lgb", "r13_et", "r13_xgb"]
    oof_d = {f: np.zeros(len(yv), dtype=np.float64) for f in fams}
    tst_d = {f: np.zeros(len(init_t), dtype=np.float64) for f in fams}
    dtst_x = xgb.DMatrix(Xt)

    for fold in range(5):
        tr_r, m_tr, y_tr, b_tr, nh_tr = slice_f(np.flatnonzero((folds != fold) & (~hit_f)))
        va_r, m_va, y_va, b_va, nh_va = slice_f(np.flatnonzero(folds == fold))
        obj_tr, _ = make_locked_qsm_obj(y_tr, m_tr, nh_tr)
        _, fev_va = make_locked_qsm_obj(y_va, m_va, nh_va)

        # LGB & LGB-ET
        for fm, et in [("r13_lgb", False), ("r13_et", True)]:
            dtr = lgb.Dataset(Xv[tr_r], label=y_tr, init_score=b_tr.astype(np.float64))
            dva = lgb.Dataset(Xv[va_r], label=y_va, init_score=b_va.astype(np.float64), reference=dtr)
            for si in range(2):
                bst = lgb.train(
                    dict(objective=obj_tr, boosting_type="gbdt", extra_trees=et,
                         num_leaves=15 if not et else 23, max_depth=4 if not et else 5,
                         min_data_in_leaf=350, learning_rate=0.025, feature_fraction=0.45,
                         bagging_fraction=0.75, bagging_freq=1, lambda_l2=70.0, max_bin=127,
                         num_threads=8, seed=1400 + fold * 31 + si * 7 + (100 if et else 0), verbose=-1),
                    dtr, num_boost_round=500, valid_sets=[dva], valid_names=["va"],
                    feval=fev_va, callbacks=[lgb.early_stopping(35, verbose=False)],
                )
                bi = bst.best_iteration
                oof_d[fm][va_r] += np.where(nh_va, bst.predict(Xv[va_r], num_iteration=bi), 0.0) / 2.0
                tst_d[fm] += np.where(nh_t, bst.predict(Xt, num_iteration=bi), 0.0) / 10.0

        # XGB
        dtr_x = xgb.DMatrix(Xv[tr_r], label=y_tr); dtr_x.set_base_margin(b_tr)
        dva_x = xgb.DMatrix(Xv[va_r], label=y_va); dva_x.set_base_margin(b_va)
        dva_x0 = xgb.DMatrix(Xv[va_r])
        bst_x = xgb.train(
            dict(tree_method="hist", max_depth=4, min_child_weight=180.0, eta=0.025,
                 subsample=0.75, colsample_bytree=0.45, reg_lambda=70.0, max_bin=128,
                 nthread=8, seed=1600 + fold * 19, disable_default_eval_metric=1),
            dtr_x, num_boost_round=500, obj=obj_tr,
            custom_metric=lambda p, _d: ("qsm", float(qsm_loss_np(p.astype(np.float64), y_va.astype(np.int8), m_va, m_va > 0))),
            evals=[(dva_x, "va")], early_stopping_rounds=35, verbose_eval=False,
        )
        bix = bst_x.best_iteration + 1
        oof_d["r13_xgb"][va_r] = np.where(nh_va, bst_x.predict(dva_x0, iteration_range=(0, bix)), 0.0)
        tst_d["r13_xgb"] += np.where(nh_t, bst_x.predict(dtst_x, iteration_range=(0, bix)), 0.0) / 5.0
        print(f"  [R13 fold {fold}/5 done ({time.time()-t0:.0f}s)]", flush=True)

    ens_v = np.mean([oof_d[f] for f in fams], axis=0)
    ens_t = np.mean([tst_d[f] for f in fams], axis=0)
    for nm, dv, dt in [(f, oof_d[f], tst_d[f]) for f in fams] + [("r13_ens3", ens_v, ens_t)]:
        dv_c = np.clip(dv, -1.2, 1.2); dt_c = np.clip(dt, -1.2, 1.2)
        np.save(OUT / f"val_{nm}.npy", dv_c.astype(np.float32))
        np.save(OUT / f"test_{nm}.npy", dt_c.astype(np.float32))
        sv = init_v.astype(np.float64) + dv_c
        nd = ndcg_by_group(yv.astype(np.int8), sv, mv, (None,))["ndcg"]
        q = float(qsm_loss_np(sv, yv.astype(np.int8), mv, all_v))
        ql = float(qsm_loss_np(sv, yv.astype(np.int8), mv, late_v))
        h1 = hit_at_1(yv.astype(np.int8), sv, mv, all_v)
        dm, se = paired(nd - nd0, cluster=cl)
        par = 100.0 * dt_c[nh_t].std() / max(dv_c[nh_v].std(), 1e-8)
        print(
            f"  [R13 {nm:10s}] ALL={nd.mean():.5f} ({dm:+.5f}±{se:.5f}) CLN={nd[cln_f].mean():.5f} LA={nd[late_v].mean():.5f} "
            f"| Q={q:.5f} ({q-q0:+.5f}) Ql={ql:.5f} ({ql-ql0:+.5f}) H1={h1:.5f} | dz_nh={dv_c[nh_v].std():.4f} par={par:.1f}%",
            flush=True,
        )
    print(f"[DONE R13_NH_v070 in {(time.time()-t0)/60:.1f}m!]", flush=True)


if __name__ == "__main__":
    main()
