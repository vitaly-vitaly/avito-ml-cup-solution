#!/usr/bin/env python3
"""GPU Exact-QSM Listwise GBDT (`CP_LG_v15_GBDT`) on `lgv3_48 + stationary ctx + peer-propagation summaries`!

Complementary non-neural twin to `TransGraph-Net v1`:
  - Trained on the EXACT same 20 outage-clean exact-test-density shards (243,792 feeds, 22.6M rows)
    using un-memorized L6+M6 base_margin!
  - Strictly held out on Shard 0 (`CLONE-48K`, 48,951 feeds!) + `VAL` (ZERO val labels ever touched!).
  - Uses BOTH GPU `CatBoostRanker(QuerySoftMax)` (depth 7, 2 seeds) AND GPU `XGBoost(Custom ExactQSM)` (depth 7 + lossguide, 2 seeds)!
  - Exact Counterfactual Null-Invariance: `delta = f(X_full) - f(X_null)` where `X_null` zeroes all transductive cols!
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from catboost import CatBoostRanker, Pool

sys.path.insert(0, "/content/avito")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group


def build_features(lgv3: np.ndarray, m: np.ndarray, prior: np.ndarray,
                   f1: np.ndarray, f2: np.ndarray, f3: np.ndarray, f4: np.ndarray, f5: np.ndarray,
                   cat: np.ndarray, stic: np.ndarray, null_transductive: bool = False) -> np.ndarray:
    """Build 70-col matrix: [ctx16, lgv3_48, peer_prop6]. Zeroes cols [16:70] when null_transductive=True!"""
    N = len(prior)
    co = np.r_[0, np.cumsum(m.astype(np.int64))]
    st = co[:-1]

    def _fz(arr):
        a64 = arr.astype(np.float64)
        mu = np.repeat(np.add.reduceat(a64, st) / m, m)
        sd = np.repeat(np.sqrt(np.add.reduceat((a64 - mu) ** 2, st) / m) + 1e-4, m)
        return np.clip((a64 - mu) / sd, -5.0, 5.0).astype(np.float32)

    pr64 = prior.astype(np.float64)
    mx = np.repeat(np.maximum.reduceat(pr64, st), m)
    ctx = np.column_stack([
        prior, _fz(prior), np.clip(mx - pr64, 0.0, 12.0),
        np.log(np.repeat(m, m).astype(np.float32)),
        f1, f2, f3, f4, f5,
        (stic == 0).astype(np.float32),
        np.log1p(np.maximum(stic, 0).astype(np.float32)),
        ((f5 > 0.001) & (f5 < 0.017)).astype(np.float32),
        (f5 > 0.983).astype(np.float32),
        _fz(f5), _fz(f4),
        cat.astype(np.float32),
    ]).astype(np.float32)

    if null_transductive:
        return np.hstack([ctx, np.zeros((N, 54), dtype=np.float32)])

    lg = np.nan_to_num(lgv3.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    # 6 feed-level peer-propagation summaries (strictly transductive, zeroed in null!)
    # lg cols: 1=fut_fav, 2=fut_sim, 20=df5_next, 21=dphi_next, 44=has_fut_feed, 45=has_fut_hist
    def _fmean(v):
        v64 = v.astype(np.float64)
        s = np.repeat(np.add.reduceat(v64, st), m)
        return ((s - v64) / np.maximum(np.repeat(m, m) - 1, 1)).astype(np.float32)

    def _fmax(v):
        return np.repeat(np.maximum.reduceat(v.astype(np.float32), st), m)

    prop6 = np.column_stack([
        _fmean(lg[:, 44]),  # peer has_fut_feed fraction
        _fmean(lg[:, 45]),  # peer has_fut_hist fraction
        _fmean(lg[:, 21]),  # peer mean dphi_next
        _fmax(lg[:, 21]),   # feed max dphi_next
        _fmean(lg[:, 1] + lg[:, 2]),  # peer mean fav+sim future hist
        _fmax(lg[:, 1] + lg[:, 2]),   # feed max fav+sim future hist
    ]).astype(np.float32)

    return np.hstack([ctx, lg, prop6])


def exact_qsm_obj_factory(m: np.ndarray, y: np.ndarray):
    co = np.r_[0, np.cumsum(m.astype(np.int64))]
    st = co[:-1]
    y64 = y.astype(np.float64)
    pos_cnt = np.add.reduceat(y64, st)
    has_pos = (pos_cnt > 0).astype(np.float64)
    y_norm = np.where(np.repeat(pos_cnt, m) > 0, y64 / np.maximum(np.repeat(pos_cnt, m), 1.0), 0.0)
    w_feed = np.repeat(has_pos, m)
    inv_f = 1.0 / max(float(has_pos.sum()), 1.0)

    def _obj(preds: np.ndarray, dtrain: xgb.DMatrix):
        p64 = preds.astype(np.float64)
        mx = np.repeat(np.maximum.reduceat(p64, st), m)
        ex = np.exp(np.clip(p64 - mx, -40.0, 0.0))
        sm = np.repeat(np.add.reduceat(ex, st), m)
        prob = ex / np.maximum(sm, 1e-12)
        g = (prob - y_norm) * w_feed * inv_f * 1e5
        h = np.maximum(prob * (1.0 - prob), 1e-6) * w_feed * inv_f * 1e5
        return g.astype(np.float32), h.astype(np.float32)

    return _obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=Path("/content/avito"))
    ap.add_argument("--tg-dir", type=Path, default=Path("/content/avito/v070/transgraph_v1"))
    ap.add_argument("--out", type=Path, default=Path("/content/avito/runs/v070/cplg_v15_gbdt"))
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    nn_dir = a.base / "artifacts/nn"
    f32_dir = a.base / "f32"
    _, _, late_v = val_splits(str(nn_dir))

    def load_vt(sp: str):
        sd = nn_dir / sp
        m = np.load(sd / "m.npy").astype(np.int32)
        y = np.load(sd / "target.npy").astype(np.int8) if (sd / "target.npy").exists() else None
        pr = np.load(a.tg_dir / f"{sp}_sharp_prior.npy").astype(np.float32)
        lg = np.load(a.tg_dir / f"{sp}_lgv3_48.npy")
        f1 = np.load(f32_dir / f"{sp}_f1.npy"); f2 = np.load(f32_dir / f"{sp}_f2.npy")
        f3 = np.load(f32_dir / f"{sp}_f3.npy"); f4 = np.load(f32_dir / f"{sp}_f4.npy"); f5 = np.load(f32_dir / f"{sp}_f5.npy")
        cat = np.load(sd / "category_id.npy"); stic = np.load(sd / "st_ic.npy")
        Xf = build_features(lg, m, pr, f1, f2, f3, f4, f5, cat, stic, False)
        Xn = build_features(lg, m, pr, f1, f2, f3, f4, f5, cat, stic, True)
        return m, y, pr, Xf, Xn

    vm, vy, vpr, Xv_f, Xv_n = load_vt("val")
    tm, _, tpr, Xt_f, Xt_n = load_vt("test")

    # Load train_292k -> split strictly into Train (shards 1..5, 243,792 feeds) & Held-Out Clone-48K (shard 0, 48,951 feeds)!
    m292 = np.load(a.tg_dir / "train_292k_m.npy").astype(np.int32)
    y292 = np.load(a.tg_dir / "train_292k_y.npy").astype(np.int8)
    ws = np.load(a.tg_dir / "train_292k_win_shard.npy")
    pr292 = np.load(a.tg_dir / "train_292k_l6m6_prior.npy").astype(np.float32)
    lg292 = np.load(a.tg_dir / "train_292k_lgv3_48.npy")
    X292 = build_features(
        lg292, m292, pr292,
        np.load(a.tg_dir / "train_292k_f1.npy"), np.load(a.tg_dir / "train_292k_f2.npy"),
        np.load(a.tg_dir / "train_292k_f3.npy"), np.load(a.tg_dir / "train_292k_f4.npy"),
        np.load(a.tg_dir / "train_292k_f5.npy"), np.load(a.tg_dir / "train_292k_cat.npy"),
        np.load(a.tg_dir / "train_292k_stic.npy"), False,
    )
    del lg292; gc.collect()

    ok_f = ws >= 0
    tr_f = np.flatnonzero(ok_f & ((ws % 6) != 0))
    ho_f = np.flatnonzero(ok_f & ((ws % 6) == 0))
    co292 = np.r_[0, np.cumsum(m292, dtype=np.int64)]

    def slice_feeds(fids):
        rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in fids])
        return m292[fids], y292[rows], pr292[rows], X292[rows]

    tr_m, tr_y, tr_pr, X_tr = slice_feeds(tr_f)
    ho_m, ho_y, ho_pr, X_ho_f = slice_feeds(ho_f)
    X_ho_n = X_ho_f.copy(); X_ho_n[:, 16:] = 0.0
    del X292; gc.collect()

    v_nd0 = ndcg_by_group(vy, vpr.astype(np.float64), vm, (None,))["ndcg"].mean()
    v_q0 = float(qsm_loss_np(vpr.astype(np.float64), vy, vm, vm > 0))
    v_ql0 = float(qsm_loss_np(vpr.astype(np.float64), vy, vm, late_v))
    ho_nd0 = ndcg_by_group(ho_y, ho_pr.astype(np.float64), ho_m, (None,))["ndcg"].mean()
    ho_q0 = float(qsm_loss_np(ho_pr.astype(np.float64), ho_y, ho_m, ho_m > 0))
    print(f"[BASE] CLONE48K ALL={ho_nd0:.5f} Q={ho_q0:.5f} | VAL ALL={v_nd0:.5f} Q={v_q0:.5f} Ql={v_ql0:.5f}", flush=True)

    # =========================================================================
    # MODEL 1: CatBoostRanker(QuerySoftMax, GPU, depth=7, 2 seeds)
    # =========================================================================
    gid_tr = np.repeat(np.arange(len(tr_m), dtype=np.int32), tr_m)
    gid_ho = np.repeat(np.arange(len(ho_m), dtype=np.int32), ho_m)
    # CatBoost QuerySoftMax requires positive label feeds only!
    tr_pos_f = np.add.reduceat(tr_y.astype(np.int32), np.r_[0, np.cumsum(tr_m)[:-1]]) > 0
    tr_pos_r = np.repeat(tr_pos_f, tr_m)
    ho_pos_f = np.add.reduceat(ho_y.astype(np.int32), np.r_[0, np.cumsum(ho_m)[:-1]]) > 0
    ho_pos_r = np.repeat(ho_pos_f, ho_m)

    pool_tr = Pool(X_tr[tr_pos_r], label=tr_y[tr_pos_r].astype(np.float32), group_id=gid_tr[tr_pos_r], baseline=tr_pr[tr_pos_r])
    pool_ho = Pool(X_ho_f[ho_pos_r], label=ho_y[ho_pos_r].astype(np.float32), group_id=gid_ho[ho_pos_r], baseline=ho_pr[ho_pos_r])

    cb_v = np.zeros(len(vy), dtype=np.float64)
    cb_t = np.zeros(len(tpr), dtype=np.float64)
    cb_ho = np.zeros(len(ho_y), dtype=np.float64)
    for sd in (711, 712):
        t1 = time.time()
        cb = CatBoostRanker(
            loss_function="QuerySoftMax", eval_metric="QuerySoftMax",
            iterations=2200, learning_rate=0.045, depth=7, l2_leaf_reg=12.0,
            random_seed=sd, task_type="GPU", early_stopping_rounds=120, verbose=400,
        )
        cb.fit(pool_tr, eval_set=pool_ho, use_best_model=True)
        # Exact counterfactual null subtraction (no baseline passed during predict -> raw delta!)
        d_ho = cb.predict(X_ho_f) - cb.predict(X_ho_n)
        d_v = cb.predict(Xv_f) - cb.predict(Xv_n)
        d_t = cb.predict(Xt_f) - cb.predict(Xt_n)
        cb_ho += d_ho / 2.0; cb_v += d_v / 2.0; cb_t += d_t / 2.0
        print(f"  [CB-QSM sd={sd} best_it={cb.get_best_iteration()} {time.time()-t1:.0f}s] "
              f"CLONE Q={qsm_loss_np(ho_pr+d_ho, ho_y, ho_m, ho_m>0):.5f} | "
              f"VAL ALL={ndcg_by_group(vy, vpr+d_v, vm, (None,))['ndcg'].mean():.5f} Q={qsm_loss_np(vpr+d_v, vy, vm, vm>0):.5f}", flush=True)
    del pool_tr, pool_ho; gc.collect()
    np.save(a.out / "val_v15_cb_qsm.npy", cb_v.astype(np.float32))
    np.save(a.out / "test_v15_cb_qsm.npy", cb_t.astype(np.float32))
    np.save(a.out / "clone48k_v15_cb_qsm.npy", cb_ho.astype(np.float32))

    # =========================================================================
    # MODEL 2: XGBoost GPU Exact-QSM (depth=7 + lossguide, 2 seeds)
    # =========================================================================
    dtr = xgb.DMatrix(X_tr, label=tr_y.astype(np.float32))
    dtr.set_base_margin(tr_pr)
    dho_f = xgb.DMatrix(X_ho_f, label=ho_y.astype(np.float32)); dho_f.set_base_margin(ho_pr)
    dho_n = xgb.DMatrix(X_ho_n)
    dv_f = xgb.DMatrix(Xv_f); dv_n = xgb.DMatrix(Xv_n)
    dt_f = xgb.DMatrix(Xt_f); dt_n = xgb.DMatrix(Xt_n)
    dho_f0 = xgb.DMatrix(X_ho_f)

    obj_tr = exact_qsm_obj_factory(tr_m, tr_y)
    co_ho = np.r_[0, np.cumsum(ho_m.astype(np.int64))]
    def eval_ho_qsm(preds, dmat):
        return "qsm", float(qsm_loss_np(preds.astype(np.float64), ho_y, ho_m, ho_m > 0))

    xgb_v = np.zeros(len(vy), dtype=np.float64)
    xgb_t = np.zeros(len(tpr), dtype=np.float64)
    xgb_ho = np.zeros(len(ho_y), dtype=np.float64)
    specs = [
        ("d7", dict(max_depth=7, grow_policy="depthwise", min_child_weight=80.0, subsample=0.80, colsample_bytree=0.75, reg_lambda=25.0, eta=0.04, seed=721)),
        ("lg63", dict(max_depth=0, max_leaves=63, grow_policy="lossguide", min_child_weight=100.0, subsample=0.80, colsample_bytree=0.75, reg_lambda=30.0, eta=0.04, seed=722)),
    ]
    for nm, p in specs:
        t1 = time.time()
        params = dict(tree_method="hist", device="cuda", max_bin=256, disable_default_eval_metric=1, **p)
        bst = xgb.train(
            params, dtr, num_boost_round=1600, obj=obj_tr, custom_metric=eval_ho_qsm,
            evals=[(dho_f, "clone")], early_stopping_rounds=80, verbose_eval=200,
        )
        bi = bst.best_iteration + 1
        d_ho = bst.predict(dho_f0, iteration_range=(0, bi)) - bst.predict(dho_n, iteration_range=(0, bi))
        d_v = bst.predict(dv_f, iteration_range=(0, bi)) - bst.predict(dv_n, iteration_range=(0, bi))
        d_t = bst.predict(dt_f, iteration_range=(0, bi)) - bst.predict(dt_n, iteration_range=(0, bi))
        xgb_ho += d_ho / len(specs); xgb_v += d_v / len(specs); xgb_t += d_t / len(specs)
        print(f"  [XGB-QSM {nm:4s} best_it={bi} {time.time()-t1:.0f}s] "
              f"CLONE Q={qsm_loss_np(ho_pr+d_ho, ho_y, ho_m, ho_m>0):.5f} | "
              f"VAL ALL={ndcg_by_group(vy, vpr+d_v, vm, (None,))['ndcg'].mean():.5f} Q={qsm_loss_np(vpr+d_v, vy, vm, vm>0):.5f}", flush=True)

    np.save(a.out / "val_v15_xgb_qsm.npy", xgb_v.astype(np.float32))
    np.save(a.out / "test_v15_xgb_qsm.npy", xgb_t.astype(np.float32))
    np.save(a.out / "clone48k_v15_xgb_qsm.npy", xgb_ho.astype(np.float32))

    ens_v = 0.50 * cb_v + 0.50 * xgb_v
    ens_t = 0.50 * cb_t + 0.50 * xgb_t
    ens_ho = 0.50 * cb_ho + 0.50 * xgb_ho
    np.save(a.out / "val_v15_gbdt_ens.npy", ens_v.astype(np.float32))
    np.save(a.out / "test_v15_gbdt_ens.npy", ens_t.astype(np.float32))
    np.save(a.out / "clone48k_v15_gbdt_ens.npy", ens_ho.astype(np.float32))

    v_nd = ndcg_by_group(vy, vpr + ens_v, vm, (None,))["ndcg"].mean()
    v_q = float(qsm_loss_np(vpr + ens_v, vy, vm, vm > 0))
    v_ql = float(qsm_loss_np(vpr + ens_v, vy, vm, late_v))
    ho_nd = ndcg_by_group(ho_y, ho_pr + ens_ho, ho_m, (None,))["ndcg"].mean()
    ho_q = float(qsm_loss_np(ho_pr + ens_ho, ho_y, ho_m, ho_m > 0))
    print(
        f"\n[DONE CP_LG_v15_GBDT in {(time.time()-t0)/60:.1f}m!]\n"
        f"  CLONE48K: ALL={ho_nd:.5f} ({ho_nd-ho_nd0:+.5f}) Q={ho_q:.5f} ({ho_q-ho_q0:+.5f})\n"
        f"  VAL     : ALL={v_nd:.5f} ({v_nd-v_nd0:+.5f}) Q={v_q:.5f} ({v_q-v_q0:+.5f}) Ql={v_ql:.5f} ({v_ql-v_ql0:+.5f})\n"
        f"  PARITY  : std_v={ens_v.std():.4f} std_t={ens_t.std():.4f} (par={100*ens_t.std()/max(ens_v.std(),1e-8):.1f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
