#!/usr/bin/env python3
"""v090 PILLAR-3 BREAKTHROUGH ENGINE: Exact 2D-Deconfounded `CP_LG_v24_Omega` (LGB + XGB + CB)!

Fixes the exact flaw that limited `CP_LG_v23`:
  - `CP_LG_v23` applied confounded 1D `0.85 * beta_mle[pos]` to ALL PROD feeds AND used the weak CleanKD prior!
  - `CP_LG_v24_Omega` uses our **EXACT 2D `v090_deconf_tables.npz`**:
      `off = 0.85 * delta_end[M, dist_from_end]` (ALL feeds, unconfounded!)
          `+ 0.90 * p_rand_v2 * b_pos[compact_rank]` (strictly RAND feeds only, ZERO prod confounding!)
  - Upgrades objective to exact `1/IDCG(K) * clip((M/64)^0.20, 0.75, 1.45)` smooth-QSM (matching NDCG + test M-shift!)
  - Enforces exact Counterfactual Null-Invariance (`delta = f(X_full) - f(X_null)`) across LightGBM, XGBoost (depthwise+lossguide),
    and optional CatBoost, evaluated cleanly on `CLONE48K` + `VAL` (`ALL`, `LATE`, `Q`, `Ql`)!
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostRanker, Pool
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.v080.gpu.train_cplg_v23_round2_gpu import build_features_v23, calibrate_prior_temp

OUT80 = ROOT / "scratch/v080"
V070 = ROOT / "scratch/v070_assets"


def make_idcg_lut(max_k: int = 64) -> np.ndarray:
    lut = np.zeros(max_k + 1, dtype=np.float64)
    acc = 0.0
    for k in range(1, max_k + 1):
        acc += 1.0 / math.log2(k + 1.0)
        lut[k] = 1.0 / acc
    return lut


def compute_2d_deconf_292k(
    nn_dir: Path,
    deconf_npz: Path,
    p_rand_path: Path,
    fids_292k: np.ndarray,
    m292: np.ndarray,
    end_alpha: float = 0.85,
    pos_alpha: float = 0.90,
) -> np.ndarray:
    """Compute exact 2D deconfounding offset for every row of train_292k directly from train/{m,pos}.npy!"""
    deconf = np.load(deconf_npz)
    delta_end = deconf["delta_end"].astype(np.float64)
    b_pos = deconf["b_pos"].astype(np.float64)
    p_rand = np.load(p_rand_path).astype(np.float64)

    m_tr = np.load(nn_dir / "train/m.npy").astype(np.int32)
    co_tr = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]
    pos_mm = np.load(nn_dir / "train/pos.npy", mmap_mode="r")
    assert np.array_equal(m_tr[fids_292k], m292), "m292 mismatch vs train/m.npy[fids_292k]!"

    n_rows = int(m292.sum())
    pos292 = np.empty(n_rows, dtype=np.int32)
    cur = 0
    for f in fids_292k:
        s, e = int(co_tr[f]), int(co_tr[f + 1])
        ln = e - s
        pos292[cur:cur + ln] = pos_mm[s:e]
        cur += ln

    co = np.r_[0, np.cumsum(m292, dtype=np.int64)]
    rf = np.repeat(np.arange(len(m292), dtype=np.int32), m292)
    ord_p = np.lexsort((pos292, rf))
    rk_s = np.arange(n_rows, dtype=np.int32) - co[rf[ord_p]].astype(np.int32)
    rk = np.empty_like(rk_s); rk[ord_p] = rk_s
    mr = m292[rf]
    dist = np.minimum(mr - 1 - rk, 4)
    mb = np.minimum(mr, 400)
    pr_r = p_rand[fids_292k][rf]
    off = end_alpha * delta_end[mb, dist] + pos_alpha * pr_r * b_pos[np.minimum(rk, len(b_pos) - 1)]
    return off.astype(np.float32)


def exact_idcg_qsm_obj_factory(m: np.ndarray, y: np.ndarray, m_pow: float = 0.20):
    co = np.r_[0, np.cumsum(m.astype(np.int64))]
    st = co[:-1]
    y64 = y.astype(np.float64)
    pos_cnt = np.add.reduceat(y64, st)
    has_pos = pos_cnt > 0
    lut = make_idcg_lut()
    inv_idcg = lut[np.clip(pos_cnt.astype(np.int64), 0, 64)]
    wm = np.clip((m.astype(np.float64) / 64.0) ** m_pow, 0.75, 1.45) if m_pow > 0 else np.ones(len(m))
    wf = np.where(has_pos, pos_cnt * inv_idcg * wm, 0.0)
    scale = 1e5 / max(float(wf.sum()), 1.0)
    wf_r = np.repeat(wf, m) * scale
    y_w = y64 * np.repeat(inv_idcg * wm, m) * scale

    def _obj(preds: np.ndarray, dtrain):
        p64 = preds.astype(np.float64)
        mx = np.repeat(np.maximum.reduceat(p64, st), m)
        ex = np.exp(np.clip(p64 - mx, -40.0, 0.0))
        sm = np.repeat(np.add.reduceat(ex, st), m)
        prob = ex / np.maximum(sm, 1e-12)
        g = wf_r * prob - y_w
        h = np.maximum(wf_r * prob * (1.0 - prob), 1e-6)
        return g.astype(np.float32), h.astype(np.float32)

    return _obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nn-dir", type=Path, default=ROOT / "artifacts/nn")
    ap.add_argument("--f32-dir", type=Path, default=Path("/data/avito_v042/f32"))
    ap.add_argument("--tg1-dir", type=Path, default=V070 / "transgraph_v1")
    ap.add_argument("--tg2-dir", type=Path, default=OUT80 / "transgraph_v2")
    ap.add_argument("--fids-292k", type=Path, default=ROOT / "runs/v042/causal_292k_graph_ev/feeds_292k.npy")
    ap.add_argument("--deconf-npz", type=Path, default=ROOT / "runs/v090/v090_deconf_tables.npz")
    ap.add_argument("--p-rand", type=Path, default=ROOT / "runs/v090/train_p_rand_v2.npy")
    ap.add_argument("--prior-292k", type=Path, default=None)
    ap.add_argument("--prior-val", type=Path, default=None)
    ap.add_argument("--prior-test", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "runs/v090/cplg_v24_omega")
    ap.add_argument("--m-pow", type=float, default=0.20)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--skip-cb", action="store_true", default=False)
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    _, _, late_v = val_splits(str(a.nn_dir))

    def load_vt(sp: str, pr_override: Path | None):
        sd = a.nn_dir / sp
        m = np.load(sd / "m.npy").astype(np.int32)
        y = np.load(sd / "target.npy").astype(np.int8) if (sd / "target.npy").exists() else None
        pr = np.load(pr_override).astype(np.float32) if pr_override else np.load(a.tg2_dir / f"{sp}_clean_prior.npy").astype(np.float32)
        lg64 = np.load(a.tg2_dir / f"{sp}_lgv4_64.npy").astype(np.float32)
        f1 = np.load(a.f32_dir / f"{sp}_f1.npy"); f2 = np.load(a.f32_dir / f"{sp}_f2.npy")
        f3 = np.load(a.f32_dir / f"{sp}_f3.npy"); f4 = np.load(a.f32_dir / f"{sp}_f4.npy"); f5 = np.load(a.f32_dir / f"{sp}_f5.npy")
        cat = np.load(sd / "category_id.npy"); stic = np.load(sd / "st_ic.npy")
        Xf = build_features_v23(lg64, m, pr, f1, f2, f3, f4, f5, cat, stic, False)
        Xn = build_features_v23(lg64, m, pr, f1, f2, f3, f4, f5, cat, stic, True)
        return m, y, pr, Xf, Xn

    vm, vy, vpr, Xv_f, Xv_n = load_vt("val", a.prior_val)
    tm, _, tpr, Xt_f, Xt_n = load_vt("test", a.prior_test)

    m292 = np.load(a.tg1_dir / "train_292k_m.npy").astype(np.int32)
    y292 = np.load(a.tg1_dir / "train_292k_y.npy").astype(np.int8)
    ws = np.load(a.tg2_dir / "train_292k_win_shard_4d.npy")
    fids292 = np.load(a.fids_292k).astype(np.int64)
    pr292_raw = np.load(a.prior_292k).astype(np.float32) if a.prior_292k else np.load(a.tg2_dir / "train_292k_clean_prior.npy").astype(np.float32)

    off_292k = compute_2d_deconf_292k(a.nn_dir, a.deconf_npz, a.p_rand, fids292, m292)
    print(f"[CP_LG_v24_Omega] Built exact 2D deconf offset: mean={off_292k.mean():+.4f} std={off_292k.std():.4f} ({time.time()-t0:.1f}s)", flush=True)

    ok_f = ws >= 0
    tr_f = np.flatnonzero(ok_f & ((ws % 6) != 0))
    ho_f = np.flatnonzero(ok_f & ((ws % 6) == 0))
    co292 = np.r_[0, np.cumsum(m292, dtype=np.int64)]

    tr_sample_rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in tr_f[:40000]])
    T_opt = calibrate_prior_temp(pr292_raw[tr_sample_rows], y292[tr_sample_rows], m292[tr_f[:40000]], offset=off_292k[tr_sample_rows])
    pr292 = (pr292_raw * T_opt).astype(np.float32)
    print(f"[CP_LG_v24_Omega] T_opt={T_opt:.4f} tr_f={len(tr_f):,} ho_f={len(ho_f):,} X_dim={Xv_f.shape[1]}", flush=True)

    lg292 = np.load(a.tg2_dir / "train_292k_lgv4_64.npy")
    X292 = build_features_v23(
        lg292, m292, pr292,
        np.load(a.tg1_dir / "train_292k_f1.npy"), np.load(a.tg1_dir / "train_292k_f2.npy"),
        np.load(a.tg1_dir / "train_292k_f3.npy"), np.load(a.tg1_dir / "train_292k_f4.npy"),
        np.load(a.tg1_dir / "train_292k_f5.npy"), np.load(a.tg1_dir / "train_292k_cat.npy"),
        np.load(a.tg1_dir / "train_292k_stic.npy"), False,
    )
    del lg292; gc.collect()

    def slice_feeds(fids):
        rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in fids])
        return m292[fids], y292[rows], pr292[rows], X292[rows], rows

    tr_m, tr_y, tr_pr, X_tr, tr_rows = slice_feeds(tr_f)
    ho_m, ho_y, ho_pr, X_ho_f, ho_rows = slice_feeds(ho_f)
    X_ho_n = X_ho_f.copy(); X_ho_n[:, 16:] = 0.0
    del X292; gc.collect()

    tr_pr_fit = (tr_pr + off_292k[tr_rows]).astype(np.float32)
    ho_pr_fit = (ho_pr + off_292k[ho_rows]).astype(np.float32)
    ho_q0 = float(qsm_loss_np(ho_pr_fit.astype(np.float64), ho_y, ho_m, ho_m > 0))
    v_nd0 = float(ndcg_by_group(vy, vpr.astype(np.float64), vm, (None,))["ndcg"].mean())
    v_q0 = float(qsm_loss_np(vpr.astype(np.float64), vy, vm, vm > 0))
    v_ql0 = float(qsm_loss_np(vpr.astype(np.float64), vy, vm, late_v))
    print(f"[BASE] CLONE48K_deconf Q={ho_q0:.5f} | VAL ALL={v_nd0:.5f} Q={v_q0:.5f} Ql={v_ql0:.5f}", flush=True)

    obj_tr = exact_idcg_qsm_obj_factory(tr_m, tr_y, m_pow=a.m_pow)

    # 1. XGBoost CPU Hist Exact 1/IDCG*M^0.20 QSM (depthwise d7 + lossguide lg63)
    dtr = xgb.QuantileDMatrix(X_tr, label=tr_y.astype(np.float32), max_bin=256)
    dtr.set_base_margin(tr_pr_fit)
    dho = xgb.QuantileDMatrix(X_ho_f, label=ho_y.astype(np.float32), ref=dtr, max_bin=256)
    dho.set_base_margin(ho_pr_fit)
    def eval_ho_qsm(preds, dmat):
        return "qsm", float(qsm_loss_np(preds.astype(np.float64), ho_y, ho_m, ho_m > 0))

    xgb_v = np.zeros(len(vy), dtype=np.float64)
    xgb_t = np.zeros(len(tpr), dtype=np.float64)
    xgb_ho = np.zeros(len(ho_y), dtype=np.float64)
    specs = [
        ("d7", dict(max_depth=7, grow_policy="depthwise", min_child_weight=80.0, subsample=0.80, colsample_bytree=0.72, reg_lambda=25.0, eta=0.04, seed=941)),
        ("lg63", dict(max_depth=0, max_leaves=63, grow_policy="lossguide", min_child_weight=100.0, subsample=0.80, colsample_bytree=0.72, reg_lambda=30.0, eta=0.04, seed=942)),
    ]
    for nm, p in specs:
        t1 = time.time()
        params = dict(tree_method="hist", device="cpu", nthread=a.threads, max_bin=256, disable_default_eval_metric=1, **p)
        bst = xgb.train(params, dtr, num_boost_round=1600, obj=obj_tr, custom_metric=eval_ho_qsm, evals=[(dho, "clone")], early_stopping_rounds=70, verbose_eval=200)
        bi = bst.best_iteration + 1
        d_ho = bst.inplace_predict(X_ho_f, iteration_range=(0, bi)) - bst.inplace_predict(X_ho_n, iteration_range=(0, bi))
        d_v = bst.inplace_predict(Xv_f, iteration_range=(0, bi)) - bst.inplace_predict(Xv_n, iteration_range=(0, bi))
        d_t = bst.inplace_predict(Xt_f, iteration_range=(0, bi)) - bst.inplace_predict(Xt_n, iteration_range=(0, bi))
        xgb_ho += d_ho / len(specs); xgb_v += d_v / len(specs); xgb_t += d_t / len(specs)
        print(f"  [XGB-v24 {nm:4s} it={bi} {time.time()-t1:.0f}s] CLONE Q={qsm_loss_np(ho_pr_fit+d_ho, ho_y, ho_m, ho_m>0):.5f} | VAL ALL={ndcg_by_group(vy, vpr+d_v, vm, (None,))['ndcg'].mean():.5f} Q={qsm_loss_np(vpr+d_v, vy, vm, vm>0):.5f} Ql={qsm_loss_np(vpr+d_v, vy, vm, late_v):.5f}", flush=True)
    del dtr, dho; gc.collect()
    np.save(a.out / "val_v24_xgb_qsm.npy", xgb_v.astype(np.float32))
    np.save(a.out / "test_v24_xgb_qsm.npy", xgb_t.astype(np.float32))

    # 2. LightGBM Leaf-Wise Exact 1/IDCG*M^0.20 QSM
    t1 = time.time()
    ds_tr = lgb.Dataset(X_tr, label=tr_y.astype(np.float32), init_score=tr_pr_fit, free_raw_data=False)
    ds_ho = lgb.Dataset(X_ho_f, label=ho_y.astype(np.float32), init_score=ho_pr_fit, reference=ds_tr, free_raw_data=False)
    def eval_lgb(preds, dset):
        return "qsm", float(qsm_loss_np(preds.astype(np.float64), ho_y, ho_m, ho_m > 0)), False
    bst_l = lgb.train(
        dict(objective=obj_tr, learning_rate=0.045, num_leaves=63, min_child_samples=400,
             subsample=0.80, subsample_freq=1, colsample_bytree=0.72, reg_lambda=25.0,
             num_threads=a.threads, seed=943, verbose=-1),
        ds_tr, num_boost_round=1400, valid_sets=[ds_ho], valid_names=["clone"],
        feval=eval_lgb, callbacks=[lgb.early_stopping(70, verbose=False), lgb.log_evaluation(200)],
    )
    bi = bst_l.best_iteration
    lgb_ho = bst_l.predict(X_ho_f, num_iteration=bi) - bst_l.predict(X_ho_n, num_iteration=bi)
    lgb_v = bst_l.predict(Xv_f, num_iteration=bi) - bst_l.predict(Xv_n, num_iteration=bi)
    lgb_t = bst_l.predict(Xt_f, num_iteration=bi) - bst_l.predict(Xt_n, num_iteration=bi)
    del ds_tr, ds_ho; gc.collect()
    np.save(a.out / "val_v24_lgb_qsm.npy", lgb_v.astype(np.float32))
    np.save(a.out / "test_v24_lgb_qsm.npy", lgb_t.astype(np.float32))
    print(f"  [LGB-v24 it={bi} {time.time()-t1:.0f}s] CLONE Q={qsm_loss_np(ho_pr_fit+lgb_ho, ho_y, ho_m, ho_m>0):.5f} | VAL ALL={ndcg_by_group(vy, vpr+lgb_v, vm, (None,))['ndcg'].mean():.5f} Q={qsm_loss_np(vpr+lgb_v, vy, vm, vm>0):.5f} Ql={qsm_loss_np(vpr+lgb_v, vy, vm, late_v):.5f}", flush=True)

    # 3. Optional CatBoost Oblivious d=7 QuerySoftMax
    if not a.skip_cb:
        t1 = time.time()
        gid_tr = np.repeat(np.arange(len(tr_m), dtype=np.int32), tr_m)
        gid_ho = np.repeat(np.arange(len(ho_m), dtype=np.int32), ho_m)
        tr_pc = np.add.reduceat(tr_y.astype(np.int32), np.r_[0, np.cumsum(tr_m)[:-1]])
        ho_pc = np.add.reduceat(ho_y.astype(np.int32), np.r_[0, np.cumsum(ho_m)[:-1]])
        tr_pos_r = np.repeat(tr_pc > 0, tr_m)
        ho_pos_r = np.repeat(ho_pc > 0, ho_m)
        tr_yn = (tr_y.astype(np.float32) / np.maximum(np.repeat(tr_pc, tr_m), 1.0)).astype(np.float32)
        ho_yn = (ho_y.astype(np.float32) / np.maximum(np.repeat(ho_pc, ho_m), 1.0)).astype(np.float32)
        pool_tr = Pool(X_tr[tr_pos_r], label=tr_yn[tr_pos_r], group_id=gid_tr[tr_pos_r], baseline=tr_pr_fit[tr_pos_r])
        pool_ho = Pool(X_ho_f[ho_pos_r], label=ho_yn[ho_pos_r], group_id=gid_ho[ho_pos_r], baseline=ho_pr_fit[ho_pos_r])
        cb = CatBoostRanker(
            loss_function="QuerySoftMax", eval_metric="QuerySoftMax",
            iterations=2000, learning_rate=0.05, depth=7, l2_leaf_reg=15.0,
            random_seed=944, task_type="CPU", thread_count=a.threads,
            early_stopping_rounds=100, verbose=400,
        )
        cb.fit(pool_tr, eval_set=pool_ho, use_best_model=True)
        cb_ho = cb.predict(X_ho_f) - cb.predict(X_ho_n)
        cb_v = cb.predict(Xv_f) - cb.predict(Xv_n)
        cb_t = cb.predict(Xt_f) - cb.predict(Xt_n)
        np.save(a.out / "val_v24_cb_qsm.npy", cb_v.astype(np.float32))
        np.save(a.out / "test_v24_cb_qsm.npy", cb_t.astype(np.float32))
        print(f"  [CB-v24  it={cb.get_best_iteration()} {time.time()-t1:.0f}s] CLONE Q={qsm_loss_np(ho_pr_fit+cb_ho, ho_y, ho_m, ho_m>0):.5f} | VAL ALL={ndcg_by_group(vy, vpr+cb_v, vm, (None,))['ndcg'].mean():.5f} Q={qsm_loss_np(vpr+cb_v, vy, vm, vm>0):.5f} Ql={qsm_loss_np(vpr+cb_v, vy, vm, late_v):.5f}", flush=True)
        ens_ho = 0.40 * xgb_ho + 0.35 * lgb_ho + 0.25 * cb_ho
        ens_v = 0.40 * xgb_v + 0.35 * lgb_v + 0.25 * cb_v
        ens_t = 0.40 * xgb_t + 0.35 * lgb_t + 0.25 * cb_t
    else:
        ens_ho = 0.55 * xgb_ho + 0.45 * lgb_ho
        ens_v = 0.55 * xgb_v + 0.45 * lgb_v
        ens_t = 0.55 * xgb_t + 0.45 * lgb_t

    np.save(a.out / "val_v24_ens_qsm.npy", ens_v.astype(np.float32))
    np.save(a.out / "test_v24_ens_qsm.npy", ens_t.astype(np.float32))
    print(f"\n[DONE CP_LG_v24_Omega in {(time.time()-t0)/60:.1f}m] "
          f"CLONE Q={qsm_loss_np(ho_pr_fit+ens_ho, ho_y, ho_m, ho_m>0):.5f} ({qsm_loss_np(ho_pr_fit+ens_ho, ho_y, ho_m, ho_m>0)-ho_q0:+.5f}) | "
          f"VAL ALL={ndcg_by_group(vy, vpr+ens_v, vm, (None,))['ndcg'].mean():.5f} "
          f"Q={qsm_loss_np(vpr+ens_v, vy, vm, vm>0):.5f} ({qsm_loss_np(vpr+ens_v, vy, vm, vm>0)-v_q0:+.5f}) "
          f"Ql={qsm_loss_np(vpr+ens_v, vy, vm, late_v):.5f} ({qsm_loss_np(vpr+ens_v, vy, vm, late_v)-v_ql0:+.5f})", flush=True)


if __name__ == "__main__":
    main()
