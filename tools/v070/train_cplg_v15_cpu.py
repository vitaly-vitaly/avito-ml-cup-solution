#!/usr/bin/env python3
"""Local CPU (strictly <=8 threads, <14 GB RAM!) Listwise Exact-QSM LightGBM (`CP_LG_v15_LGB`) on `lgv3_48 + ctx + peer_prop6`!

Trained 100% on outage-clean exact-test-density train_292k shards 1..5 (243,792 feeds),
early-stopped strictly on held-out Shard 0 (`CLONE-48K`, 48,951 feeds — ZERO val labels!).
Evaluated on BOTH `CLONE-48K` and `VAL` (and tested directly blended into `v060_FINAL`!).
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

import gc
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
ASSETS = ROOT / "scratch/v070_assets"
TG = ASSETS / "transgraph_v1"
OUT = ASSETS / "cplg_v15_cpu"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group


def build_features(lgv3: np.ndarray, m: np.ndarray, prior: np.ndarray,
                   f1: np.ndarray, f2: np.ndarray, f3: np.ndarray, f4: np.ndarray, f5: np.ndarray,
                   cat: np.ndarray, stic: np.ndarray, null_transductive: bool = False) -> np.ndarray:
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

    def _fmean(v):
        v64 = v.astype(np.float64)
        s = np.repeat(np.add.reduceat(v64, st), m)
        return ((s - v64) / np.maximum(np.repeat(m, m) - 1, 1)).astype(np.float32)

    def _fmax(v):
        return np.repeat(np.maximum.reduceat(v.astype(np.float32), st), m)

    prop6 = np.column_stack([
        _fmean(lg[:, 44]),
        _fmean(lg[:, 45]),
        _fmean(lg[:, 21]),
        _fmax(lg[:, 21]),
        _fmean(lg[:, 1] + lg[:, 2]),
        _fmax(lg[:, 1] + lg[:, 2]),
    ]).astype(np.float32)
    return np.hstack([ctx, lg, prop6])


def exact_qsm_lgb_obj(m: np.ndarray, y: np.ndarray):
    co = np.r_[0, np.cumsum(m.astype(np.int64))]
    st = co[:-1]
    y64 = y.astype(np.float64)
    pos_cnt = np.add.reduceat(y64, st)
    has_pos = (pos_cnt > 0).astype(np.float64)
    y_norm = np.where(np.repeat(pos_cnt, m) > 0, y64 / np.maximum(np.repeat(pos_cnt, m), 1.0), 0.0)
    w_feed = np.repeat(has_pos, m)
    inv_f = 1.0 / max(float(has_pos.sum()), 1.0)

    def _obj(preds: np.ndarray, train_data: lgb.Dataset):
        p64 = preds.astype(np.float64)
        mx = np.repeat(np.maximum.reduceat(p64, st), m)
        ex = np.exp(np.clip(p64 - mx, -40.0, 0.0))
        sm = np.repeat(np.add.reduceat(ex, st), m)
        prob = ex / np.maximum(sm, 1e-12)
        g = (prob - y_norm) * w_feed * inv_f * 1e5
        h = np.maximum(prob * (1.0 - prob), 1e-6) * w_feed * inv_f * 1e5
        return g, h

    return _obj


def main():
    t0 = time.time()
    _, _, late_v = val_splits(str(NN))

    def load_vt(sp: str):
        sd = NN / sp
        m = np.load(sd / "m.npy").astype(np.int32)
        y = np.load(sd / "target.npy").astype(np.int8) if (sd / "target.npy").exists() else None
        pr = np.load(TG / f"{sp}_sharp_prior.npy").astype(np.float32)
        lg = np.load(TG / f"{sp}_lgv3_48.npy")
        f1 = np.load(F32 / f"{sp}_f1.npy"); f2 = np.load(F32 / f"{sp}_f2.npy")
        f3 = np.load(F32 / f"{sp}_f3.npy"); f4 = np.load(F32 / f"{sp}_f4.npy"); f5 = np.load(F32 / f"{sp}_f5.npy")
        cat = np.load(sd / "category_id.npy"); stic = np.load(sd / "st_ic.npy")
        Xf = build_features(lg, m, pr, f1, f2, f3, f4, f5, cat, stic, False)
        Xn = build_features(lg, m, pr, f1, f2, f3, f4, f5, cat, stic, True)
        return m, y, pr, Xf, Xn, lg

    vm, vy, vpr, Xv_f, Xv_n, lg_v = load_vt("val")
    tm, _, tpr, Xt_f, Xt_n, lg_t = load_vt("test")

    m292 = np.load(TG / "train_292k_m.npy").astype(np.int32)
    y292 = np.load(TG / "train_292k_y.npy").astype(np.int8)
    ws = np.load(TG / "train_292k_win_shard.npy")
    pr292 = np.load(TG / "train_292k_l6m6_prior.npy").astype(np.float32)
    co292 = np.r_[0, np.cumsum(m292, dtype=np.int64)]

    # Restrict strictly to feeds with >=1 positive (Exact QSM only uses pos feeds!) & >=1 active transductive candidate
    # Wait: keep ALL positive feeds in shards 1..5 so zero selection bias on peer propagation!
    ok_f = ws >= 0
    pos_f = np.add.reduceat(y292.astype(np.int32), co292[:-1]) > 0
    tr_f = np.flatnonzero(ok_f & ((ws % 6) != 0) & pos_f)
    ho_f = np.flatnonzero(ok_f & ((ws % 6) == 0))
    print(f"[CP_LG_v15_CPU] tr_pos_feeds={len(tr_f):,} ho_feeds={len(ho_f):,}", flush=True)

    # Slice directly from memmapped arrays to keep RAM super low (<12 GB)!
    lg_mm = np.load(TG / "train_292k_lgv3_48.npy", mmap_mode="r")
    f1_mm = np.load(TG / "train_292k_f1.npy", mmap_mode="r")
    f2_mm = np.load(TG / "train_292k_f2.npy", mmap_mode="r")
    f3_mm = np.load(TG / "train_292k_f3.npy", mmap_mode="r")
    f4_mm = np.load(TG / "train_292k_f4.npy", mmap_mode="r")
    f5_mm = np.load(TG / "train_292k_f5.npy", mmap_mode="r")
    cat_mm = np.load(TG / "train_292k_cat.npy", mmap_mode="r")
    stic_mm = np.load(TG / "train_292k_stic.npy", mmap_mode="r")

    def extract_split(fids):
        mf = m292[fids]
        rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in fids])
        X = build_features(
            np.asarray(lg_mm[rows]), mf, pr292[rows],
            np.asarray(f1_mm[rows]), np.asarray(f2_mm[rows]), np.asarray(f3_mm[rows]),
            np.asarray(f4_mm[rows]), np.asarray(f5_mm[rows]),
            np.asarray(cat_mm[rows]), np.asarray(stic_mm[rows]), False,
        )
        return mf, y292[rows], pr292[rows], X

    tr_m, tr_y, tr_pr, X_tr = extract_split(tr_f)
    ho_m, ho_y, ho_pr, X_ho_f = extract_split(ho_f)
    X_ho_n = X_ho_f.copy(); X_ho_n[:, 16:] = 0.0
    print(f"[CP_LG_v15_CPU] Built X_tr={X_tr.shape} ({X_tr.nbytes/1e9:.2f} GB) X_ho={X_ho_f.shape} ({time.time()-t0:.1f}s)", flush=True)

    v_nd0 = ndcg_by_group(vy, vpr.astype(np.float64), vm, (None,))["ndcg"].mean()
    v_q0 = float(qsm_loss_np(vpr.astype(np.float64), vy, vm, vm > 0))
    v_ql0 = float(qsm_loss_np(vpr.astype(np.float64), vy, vm, late_v))
    ho_nd0 = ndcg_by_group(ho_y, ho_pr.astype(np.float64), ho_m, (None,))["ndcg"].mean()
    ho_q0 = float(qsm_loss_np(ho_pr.astype(np.float64), ho_y, ho_m, ho_m > 0))
    print(f"[BASE] CLONE48K ALL={ho_nd0:.5f} Q={ho_q0:.5f} | VAL ALL={v_nd0:.5f} Q={v_q0:.5f} Ql={v_ql0:.5f}", flush=True)

    # IMPORTANT: init_score must be passed in Dataset; LightGBM predicts raw margin delta when pred without init_score!
    dtr = lgb.Dataset(X_tr, label=tr_y.astype(np.float32), init_score=tr_pr.astype(np.float64), free_raw_data=True)
    dho = lgb.Dataset(X_ho_f, label=ho_y.astype(np.float32), init_score=ho_pr.astype(np.float64), reference=dtr, free_raw_data=False)
    del X_tr; gc.collect()

    obj_fn = exact_qsm_lgb_obj(tr_m, tr_y)
    def eval_ho_qsm(preds, ds):
        return "qsm", float(qsm_loss_np(preds.astype(np.float64), ho_y, ho_m, ho_m > 0)), False

    ens_ho = np.zeros(len(ho_y), dtype=np.float64)
    ens_v = np.zeros(len(vy), dtype=np.float64)
    ens_t = np.zeros(len(tpr), dtype=np.float64)

    for idx_s, (nl, lr, mc, sd) in enumerate([(63, 0.045, 200, 751), (127, 0.035, 300, 752)]):
        ts1 = time.time()
        params = dict(
            objective=obj_fn, boosting_type="gbdt",
            num_leaves=nl, max_depth=9, min_data_in_leaf=mc,
            learning_rate=lr, feature_fraction=0.75, bagging_fraction=0.80, bagging_freq=1,
            lambda_l2=30.0, max_bin=127, num_threads=8, seed=sd, verbose=-1,
        )
        bst = lgb.train(
            params, dtr, num_boost_round=1200, valid_sets=[dho], valid_names=["clone"],
            feval=eval_ho_qsm, callbacks=[lgb.early_stopping(60, verbose=False), lgb.log_evaluation(100)],
        )
        bi = bst.best_iteration
        # Exact counterfactual null subtraction!
        d_ho = bst.predict(X_ho_f, num_iteration=bi) - bst.predict(X_ho_n, num_iteration=bi)
        d_v = bst.predict(Xv_f, num_iteration=bi) - bst.predict(Xv_n, num_iteration=bi)
        d_t = bst.predict(Xt_f, num_iteration=bi) - bst.predict(Xt_n, num_iteration=bi)
        ens_ho += d_ho / 2.0; ens_v += d_v / 2.0; ens_t += d_t / 2.0
        print(
            f"  [LGB-QSM nl={nl:3d} best_it={bi:4d} {time.time()-ts1:.0f}s] "
            f"CLONE ALL={ndcg_by_group(ho_y, ho_pr+d_ho, ho_m, (None,))['ndcg'].mean():.5f} Q={qsm_loss_np(ho_pr+d_ho, ho_y, ho_m, ho_m>0):.5f} | "
            f"VAL ALL={ndcg_by_group(vy, vpr+d_v, vm, (None,))['ndcg'].mean():.5f} Q={qsm_loss_np(vpr+d_v, vy, vm, vm>0):.5f}",
            flush=True,
        )

    np.save(OUT / "val_v15_lgb_qsm.npy", ens_v.astype(np.float32))
    np.save(OUT / "test_v15_lgb_qsm.npy", ens_t.astype(np.float32))
    np.save(OUT / "clone48k_v15_lgb_qsm.npy", ens_ho.astype(np.float32))

    # Print feature importances (top 20) & full val/clone report!
    v_nd = ndcg_by_group(vy, vpr + ens_v, vm, (None,))["ndcg"].mean()
    v_q = float(qsm_loss_np(vpr + ens_v, vy, vm, vm > 0))
    v_ql = float(qsm_loss_np(vpr + ens_v, vy, vm, late_v))
    ho_nd = ndcg_by_group(ho_y, ho_pr + ens_ho, ho_m, (None,))["ndcg"].mean()
    ho_q = float(qsm_loss_np(ho_pr + ens_ho, ho_y, ho_m, ho_m > 0))
    pure_prop = (lg_v[:, 44] < 0.5) & (lg_v[:, 45] < 0.5)
    v_nd_prop = ndcg_by_group(vy, vpr + np.where(pure_prop, ens_v, 0.0), vm, (None,))["ndcg"].mean()
    print(
        f"\n[DONE CP_LG_v15_LGB_CPU in {(time.time()-t0)/60:.1f}m!]\n"
        f"  CLONE48K: ALL={ho_nd:.5f} ({ho_nd-ho_nd0:+.5f}) Q={ho_q:.5f} ({ho_q-ho_q0:+.5f})\n"
        f"  VAL     : ALL={v_nd:.5f} ({v_nd-v_nd0:+.5f}) Q={v_q:.5f} ({v_q-v_q0:+.5f}) Ql={v_ql:.5f} ({v_ql-v_ql0:+.5f})\n"
        f"  PROP-ONLY (~fut_f & ~fut_h): dALL={v_nd_prop-v_nd0:+.5f} std={ens_v[pure_prop].std():.4f}\n"
        f"  PARITY  : std_v={ens_v.std():.4f} std_t={ens_t.std():.4f} (par={100*ens_t.std()/max(ens_v.std(),1e-8):.1f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
