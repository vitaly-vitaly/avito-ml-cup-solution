#!/usr/bin/env python3
"""R10_NH_GOLD_QSM: Physics-Locked ~has_fut 3-Family Exact-QSM Residual GBDT!

Key Innovation:
  1. `init_score` = `gen10_s1_prior + V13_CAVITY_BP2_ENS5` (Counter-Physics frozen inside the softmax!).
  2. Exact Query-Softmax (QSM) gradients `g_i = p_i - y_tilde_i`, `h_i = p_i*(1 - p_i)` are computed across
     the ENTIRE feed (so `~has_fut` items know the exact Counter-Physics probability mass `sum_{k in has_fut} p_k`),
     and then strictly LOCKED on `has_fut` rows (`g[has_fut] = 0, h[has_fut] = 0`, inference `delta[has_fut] = 0`)!
  3. Zero `luo11`, zero `f5` Counter-Physics sabotage (`dcp >= 0` guaranteed by construction!), 100% of tree splits
     dedicated to `~has_fut` candidates using ALL verified zero-lag signals:
     `gold_ft23` (`pos_coec8 + b2_evict + blg7_fz + r7_new7`) + `lg36_pure` + `sem24_pure` + `found12` + `behav12`
     + `behav_ind` + `graph_svd64` + `ctx21` + `covis3` + `cat_horizon6` + `slatephys11` + `ind_ex10` + `fdecomp6`
     + `markov4` + `ui_ind6` + `sem_markov` + feed-level CP-mass & init-score context!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_all_assets
from tools.audit_v045_muon_fusion import hit_at_1
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.plateau_lib import paired

ROOT = Path(__file__).resolve().parents[2]
SCRATCH = ROOT / "scratch/gpu_v060"
LG_PURE_COLS = [0, 1, 2, 3, 4, 5, 6, 7] + list(range(11, 36))
SEM_PURE_COLS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 16, 20, 21]


def make_exact_fold42(uid: np.ndarray, fid: np.ndarray, n_folds: int = 5) -> np.ndarray:
    cl = np.where(uid > 0, uid, -1 - fid)
    uniq = np.unique(cl)
    rng = np.random.default_rng(42)
    perm = rng.permutation(uniq)
    c2f = {int(c): int(i % n_folds) for i, c in enumerate(perm)}
    return np.array([c2f[int(c)] for c in cl], dtype=np.int32)


def feed_softmax_and_ctx(init_s: np.ndarray, has_fut: np.ndarray, m: np.ndarray, h: np.ndarray) -> np.ndarray:
    n = len(init_s)
    out = np.zeros((n, 9), dtype=np.float32)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    for f in range(len(m)):
        s, e = int(co[f]), int(co[f + 1])
        sc = init_s[s:e].astype(np.float64)
        hf = has_fut[s:e]
        sc_m = sc.max()
        ex = np.exp(np.clip(sc - sc_m, -30.0, 0.0))
        p = ex / np.maximum(ex.sum(), 1e-12)
        sd = max(float(sc.std()), 1e-5)
        mu = float(sc.mean())
        cp_mass = float(p[hf].sum()) if hf.any() else 0.0
        nh_max = float(sc[~hf].max()) if (~hf).any() else sc_m
        hf_frac = float(hf.mean())
        out[s:e, 0] = (sc - mu) / sd
        out[s:e, 1] = sc - sc_m
        out[s:e, 2] = sc - nh_max
        out[s:e, 3] = np.log(np.maximum(p, 1e-9))
        out[s:e, 4] = p
        out[s:e, 5] = cp_mass
        out[s:e, 6] = hf_frac
        out[s:e, 7] = np.log1p(float(h[f]))
        out[s:e, 8] = np.log1p(float(m[f]))
    return out


def build_features(split: str, init_s: np.ndarray, has_fut: np.ndarray, include_live: bool = False) -> np.ndarray:
    sd = ROOT / "artifacts/nn" / split
    m = np.load(sd / "m.npy").astype(np.int32)
    h = np.load(sd / "h.npy").astype(np.int32)
    f14 = np.column_stack([np.load(f"/data/avito_v042/f32/{split}_f{k}.npy").astype(np.float32) for k in (1, 2, 3, 4)])
    parts = [
        feed_softmax_and_ctx(init_s, has_fut, m, h),
        f14,
        np.load(SCRATCH / f"v060_feats_fp16/{split}_gold_ft23.npy").astype(np.float32),
        np.load(SCRATCH / f"outputs/foundation_rope_584m/{split}_found12.npy").astype(np.float32),
        np.load(SCRATCH / f"outputs/behav_metric/{split}_behav12.npy").astype(np.float32),
        np.load(SCRATCH / f"v060_feats_fp16/{split}_behav_ind.npy").astype(np.float32),
        np.load(ROOT / f"runs/v042/graph_svd64/{split}_graph_svd64.npy").astype(np.float32),
        np.load(f"/data/avito_v045/hivaze_feats/{split}/ctx21_f32.npy").astype(np.float32),
        np.load(f"/data/avito_v045/hivaze_feats/{split}/covis3_f32.npy").astype(np.float32),
        np.load(SCRATCH / f"v060_feats_fp16/{split}_cat_horizon6.npy").astype(np.float32),
        np.load(SCRATCH / f"v060_feats_fp16/{split}_slatephys11.npy").astype(np.float32),
        np.load(SCRATCH / f"v060_feats_fp16/{split}_ind_ex10.npy").astype(np.float32),
        np.load(SCRATCH / f"v060_feats_fp16/{split}_fdecomp6.npy").astype(np.float32),
        np.load(SCRATCH / f"v060_feats_fp16/{split}_markov4.npy").astype(np.float32),
        np.load(SCRATCH / f"v060_feats_fp16/{split}_ui_ind6.npy").astype(np.float32),
        np.load(SCRATCH / f"v060_feats_fp16/{split}_sem_markov.npy").astype(np.float32),
    ]
    if include_live:
        parts.append(np.load(f"/data/avito_v049_cpu/live_graph/{split}_lg36.npy").astype(np.float32)[:, LG_PURE_COLS])
        parts.append(np.load(f"/data/avito_v049_cpu/semantic_live/{split}_sem24.npy").astype(np.float32)[:, SEM_PURE_COLS])
    X = np.hstack([np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0) for p in parts]).astype(np.float32)
    return X


def make_locked_qsm_obj(y: np.ndarray, m_sub: np.ndarray, nh_mask: np.ndarray):
    """Exact feed-level Query-Softmax grad/hess, strictly locked to 0 on has_fut rows!"""
    co = np.r_[0, np.cumsum(m_sub, dtype=np.int64)]
    fid_of_row = np.repeat(np.arange(len(m_sub), dtype=np.int32), m_sub)
    y_sum = np.add.reduceat(y.astype(np.float64), co[:-1])
    y_sum_safe = np.maximum(y_sum, 1.0)
    y_tilde = y.astype(np.float64) / y_sum_safe[fid_of_row]
    has_pos = (y_sum > 0).astype(np.float64)[fid_of_row]
    nh_f = nh_mask.astype(np.float64)

    def obj(preds: np.ndarray, _dset=None):
        s = preds.astype(np.float64)
        fmax = np.maximum.reduceat(s, co[:-1])[fid_of_row]
        ex = np.exp(np.clip(s - fmax, -35.0, 0.0))
        denom = np.add.reduceat(ex, co[:-1])[fid_of_row]
        p = ex / np.maximum(denom, 1e-12)
        g = (p - y_tilde) * has_pos * nh_f
        h = np.maximum(p * (1.0 - p), 1e-5) * has_pos * nh_f
        return g.astype(np.float32), h.astype(np.float32)

    def feval(preds: np.ndarray, _dset=None):
        # Strictly evaluate with delta zeroed on has_fut? Note preds ALREADY has init + tree_delta;
        # tree_delta is trained with g=h=0 on has_fut, still apply exact mask on val preds outside!
        q = qsm_loss_np(preds.astype(np.float64), y, m_sub, m_sub > 0)
        return "qsm", float(q), False

    return obj, feval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=SCRATCH / "outputs/r10_nh_zerolag_qsm")
    ap.add_argument("--threads", type=int, default=28)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--include-live", type=int, default=0)
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    sd_v = ROOT / "artifacts/nn/val"
    sd_t = ROOT / "artifacts/nn/test"
    mv = np.load(sd_v / "m.npy").astype(np.int32)
    mt = np.load(sd_t / "m.npy").astype(np.int32)
    yv = np.load(sd_v / "target.npy").astype(np.float32)
    uid_v = np.load(sd_v / "user_id.npy").astype(np.int64)
    fid_v = np.load(sd_v / "feed_id.npy").astype(np.int64)
    fit_v, tune_v, late_v = val_splits(str(ROOT / "artifacts/nn"))
    all_v = mv > 0
    folds = make_exact_fold42(uid_v, fid_v, 5)
    co_v = np.r_[0, np.cumsum(mv, dtype=np.int64)]

    # Load exact init_score = gen10_s1_prior + V13_CAVITY_BP2_ENS5
    s1_v = np.load(SCRATCH / "clean_anchors/val_gen10_s1_prior.npy").astype(np.float64)
    s1_t = np.load(SCRATCH / "clean_anchors/test_gen10_s1_prior.npy").astype(np.float64)
    cp_v = np.load(SCRATCH / "outputs/counter_v13_v060/val_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    cp_t = np.load(SCRATCH / "outputs/counter_v13_v060/test_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    init_v = s1_v + cp_v
    init_t = s1_t + cp_t
    has_v = np.abs(cp_v) > 1e-8
    has_t = np.abs(cp_t) > 1e-8
    nh_v = ~has_v
    nh_t = ~has_t
    print(f"[R10_NH] has_fut rate: val={100*has_v.mean():.2f}% test={100*has_t.mean():.2f}%", flush=True)

    nd0 = ndcg_by_group(yv, init_v, mv, (None,))["ndcg"]
    q0 = qsm_loss_np(init_v, yv, mv, all_v)
    ql0 = qsm_loss_np(init_v, yv, mv, late_v)
    print(f"[R10_NH] INIT (gen10_S1+V13_BP2): ALL={nd0.mean():.5f} late={nd0[late_v].mean():.5f} Q={q0:.5f} Ql={ql0:.5f}", flush=True)

    Xv = build_features("val", init_v, has_v, include_live=bool(a.include_live))
    Xt = build_features("test", init_t, has_t, include_live=bool(a.include_live))
    print(f"[R10_NH] Built clean features: Xv={Xv.shape} Xt={Xt.shape} in {time.time()-t0:.1f}s", flush=True)

    # Precompute row slices per fold
    fold_rows = []
    for k in range(5):
        va_f = np.flatnonzero(folds == k)
        tr_f = np.flatnonzero(folds != k)
        tr_idx = np.concatenate([np.arange(co_v[f], co_v[f + 1], dtype=np.int64) for f in tr_f])
        va_idx = np.concatenate([np.arange(co_v[f], co_v[f + 1], dtype=np.int64) for f in va_f])
        fold_rows.append((tr_f, va_f, tr_idx, va_idx))

    # Strict Forward split (fit+tune -> late)
    fwd_tr_f = np.flatnonzero(fit_v | tune_v)
    fwd_va_f = np.flatnonzero(late_v)
    fwd_tr_idx = np.concatenate([np.arange(co_v[f], co_v[f + 1], dtype=np.int64) for f in fwd_tr_f])
    fwd_va_idx = np.concatenate([np.arange(co_v[f], co_v[f + 1], dtype=np.int64) for f in fwd_va_f])

    def run_lgb_family(name: str, extra_trees: bool, num_leaves: int, colsample: float, min_child: int):
        tf0 = time.time()
        oof = np.zeros(len(yv), dtype=np.float64)
        pred_t = np.zeros(len(init_t), dtype=np.float64)
        fwd_o = np.zeros(len(yv), dtype=np.float64)

        # Forward check (1 seed)
        obj_f, _ = make_locked_qsm_obj(yv[fwd_tr_idx], mv[fwd_tr_f], nh_v[fwd_tr_idx])
        _, ev_f = make_locked_qsm_obj(yv[fwd_va_idx], mv[fwd_va_f], nh_v[fwd_va_idx])
        dtr = lgb.Dataset(Xv[fwd_tr_idx], label=yv[fwd_tr_idx], init_score=init_v[fwd_tr_idx], free_raw_data=False)
        dva = lgb.Dataset(Xv[fwd_va_idx], label=yv[fwd_va_idx], init_score=init_v[fwd_va_idx], reference=dtr, free_raw_data=False)
        params = dict(
            boosting_type="gbdt", learning_rate=0.035, num_leaves=num_leaves, max_depth=8,
            min_child_samples=min_child, subsample=0.8, subsample_freq=1, colsample_bytree=colsample,
            reg_alpha=8.0, reg_lambda=40.0, extra_trees=extra_trees, n_jobs=a.threads, verbose=-1,
            seed=777, objective=obj_f,
        )
        bst = lgb.train(params, dtr, num_boost_round=550, valid_sets=[dva], feval=ev_f,
                        callbacks=[lgb.early_stopping(45, verbose=False)])
        dv_f = bst.predict(Xv[fwd_va_idx], num_iteration=bst.best_iteration) * nh_v[fwd_va_idx]
        fwd_o[fwd_va_idx] = dv_f
        nd_f = ndcg_by_group(yv, init_v + fwd_o, mv, (None,))["ndcg"]
        ql_f = qsm_loss_np(init_v + fwd_o, yv, mv, late_v)
        print(f"  [{name:14s} FWD] it={bst.best_iteration:3d} late={nd_f[late_v].mean():.5f} ({nd_f[late_v].mean()-nd0[late_v].mean():+.5f}) Ql={ql_f:.5f} ({ql_f-ql0:+.5f})", flush=True)

        # 5-fold OOF x n_seeds
        best_its = []
        for k, (tr_f, va_f, tr_idx, va_idx) in enumerate(fold_rows):
            obj_k, _ = make_locked_qsm_obj(yv[tr_idx], mv[tr_f], nh_v[tr_idx])
            _, ev_k = make_locked_qsm_obj(yv[va_idx], mv[va_f], nh_v[va_idx])
            dtr = lgb.Dataset(Xv[tr_idx], label=yv[tr_idx], init_score=init_v[tr_idx], free_raw_data=False)
            dva = lgb.Dataset(Xv[va_idx], label=yv[va_idx], init_score=init_v[va_idx], reference=dtr, free_raw_data=False)
            for si in range(a.n_seeds):
                p = dict(params, seed=100 + k * 31 + si * 13, feature_fraction_seed=200 + k * 31 + si * 13,
                         bagging_seed=300 + k * 31 + si * 13, objective=obj_k)
                bst = lgb.train(p, dtr, num_boost_round=550, valid_sets=[dva], feval=ev_k,
                                callbacks=[lgb.early_stopping(45, verbose=False)])
                best_its.append(bst.best_iteration)
                oof[va_idx] += (bst.predict(Xv[va_idx], num_iteration=bst.best_iteration) * nh_v[va_idx]) / a.n_seeds
                pred_t += (bst.predict(Xt, num_iteration=bst.best_iteration) * nh_t) / (5 * a.n_seeds)
        nd = ndcg_by_group(yv, init_v + oof, mv, (None,))["ndcg"]
        q = qsm_loss_np(init_v + oof, yv, mv, all_v)
        ql = qsm_loss_np(init_v + oof, yv, mv, late_v)
        par = 100.0 * pred_t[nh_t].std() / max(oof[nh_v].std(), 1e-6)
        print(f"  [{name:14s} OOF] mean_it={np.mean(best_its):.0f} ALL={nd.mean():.5f} ({nd.mean()-nd0.mean():+.5f}) "
              f"late={nd[late_v].mean():.5f} ({nd[late_v].mean()-nd0[late_v].mean():+.5f}) "
              f"Q={q:.5f} ({q-q0:+.5f}) Ql={ql:.5f} ({ql-ql0:+.5f}) par_nh={par:.1f}% ({(time.time()-tf0)/60:.1f}m)", flush=True)
        np.save(a.out / f"val_{name}.npy", oof.astype(np.float32))
        np.save(a.out / f"test_{name}.npy", pred_t.astype(np.float32))
        return oof, pred_t

    def run_xgb_family(name: str):
        tf0 = time.time()
        oof = np.zeros(len(yv), dtype=np.float64)
        pred_t = np.zeros(len(init_t), dtype=np.float64)
        dte = xgb.DMatrix(Xt)
        best_its = []
        for k, (tr_f, va_f, tr_idx, va_idx) in enumerate(fold_rows):
            obj_k, _ = make_locked_qsm_obj(yv[tr_idx], mv[tr_f], nh_v[tr_idx])
            m_va = mv[va_f]
            y_va = yv[va_idx]
            def ev_xgb(preds, _dmat):
                return "qsm", float(qsm_loss_np(preds.astype(np.float64), y_va, m_va, m_va > 0))
            dtr = xgb.DMatrix(Xv[tr_idx], label=yv[tr_idx], base_margin=init_v[tr_idx].astype(np.float32))
            dva = xgb.DMatrix(Xv[va_idx], label=yv[va_idx], base_margin=init_v[va_idx].astype(np.float32))
            for si in range(a.n_seeds):
                params = dict(
                    tree_method="hist", max_depth=5, learning_rate=0.04, base_score=0.0,
                    subsample=0.8, colsample_bytree=0.45, min_child_weight=80.0,
                    reg_alpha=8.0, reg_lambda=40.0, nthread=a.threads,
                    seed=500 + k * 31 + si * 13, disable_default_eval_metric=1,
                )
                bst = xgb.train(params, dtr, num_boost_round=500, obj=obj_k, custom_metric=ev_xgb,
                                evals=[(dva, "va")], early_stopping_rounds=45, verbose_eval=False)
                bi = bst.best_iteration + 1
                best_its.append(bi)
                # Predict raw delta (zero base_margin!)
                dva_z = xgb.DMatrix(Xv[va_idx])
                oof[va_idx] += (bst.predict(dva_z, iteration_range=(0, bi), output_margin=True) * nh_v[va_idx]) / a.n_seeds
                pred_t += (bst.predict(dte, iteration_range=(0, bi), output_margin=True) * nh_t) / (5 * a.n_seeds)
        nd = ndcg_by_group(yv, init_v + oof, mv, (None,))["ndcg"]
        q = qsm_loss_np(init_v + oof, yv, mv, all_v)
        ql = qsm_loss_np(init_v + oof, yv, mv, late_v)
        par = 100.0 * pred_t[nh_t].std() / max(oof[nh_v].std(), 1e-6)
        print(f"  [{name:14s} OOF] mean_it={np.mean(best_its):.0f} ALL={nd.mean():.5f} ({nd.mean()-nd0.mean():+.5f}) "
              f"late={nd[late_v].mean():.5f} ({nd[late_v].mean()-nd0[late_v].mean():+.5f}) "
              f"Q={q:.5f} ({q-q0:+.5f}) Ql={ql:.5f} ({ql-ql0:+.5f}) par_nh={par:.1f}% ({(time.time()-tf0)/60:.1f}m)", flush=True)
        np.save(a.out / f"val_{name}.npy", oof.astype(np.float32))
        np.save(a.out / f"test_{name}.npy", pred_t.astype(np.float32))
        return oof, pred_t

    o1, t1 = run_lgb_family("r10_lgb_nh", False, 47, 0.45, 250)
    o2, t2 = run_lgb_family("r10_et_nh", True, 63, 0.55, 200)
    o3, t3 = run_xgb_family("r10_xgb_nh")

    ens_v = (o1 + o2 + o3) / 3.0
    ens_t = (t1 + t2 + t3) / 3.0
    assert np.all(ens_v[has_v] == 0.0) and np.all(ens_t[has_t] == 0.0), "Physics lock violated!"
    np.save(a.out / "val_r10_ens3_nh.npy", ens_v.astype(np.float32))
    np.save(a.out / "test_r10_ens3_nh.npy", ens_t.astype(np.float32))

    # Full audit on init AND on v060m1_final!
    nd = ndcg_by_group(yv, init_v + ens_v, mv, (None,))["ndcg"]
    q = qsm_loss_np(init_v + ens_v, yv, mv, all_v)
    ql = qsm_loss_np(init_v + ens_v, yv, mv, late_v)
    print(f"\n[DONE R10_ENS3_NH] on INIT: ALL={nd.mean():.5f} ({nd.mean()-nd0.mean():+.5f}) late={nd[late_v].mean():.5f} "
          f"({nd[late_v].mean()-nd0[late_v].mean():+.5f}) Q={q:.5f} ({q-q0:+.5f}) Ql={ql:.5f} ({ql-ql0:+.5f}) in {(time.time()-t0)/60:.1f}m!", flush=True)

    # Audit against v060m1_final with full gates!
    m1_v = np.load(SCRATCH / "clean_anchors/val_v060m1_final.npy").astype(np.float64)
    m1_t = np.load(SCRATCH / "clean_anchors/test_v060m1_final.npy").astype(np.float64)
    A = load_all_assets()
    cp5_t = np.load(SCRATCH / "outputs/counter_v13_v060/test_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    fr_t = (np.load("/data/avito_v042/f32/test_f1.npy").astype(np.float32) <= 0.5)
    nd_m1 = ndcg_by_group(yv, m1_v, mv, (None,))["ndcg"]
    q_m1 = qsm_loss_np(m1_v, yv, mv, all_v)
    ql_m1 = qsm_loss_np(m1_v, yv, mv, late_v)
    for w in [0.15, 0.30, 0.45, 0.60]:
        sv = m1_v + w * ens_v
        st = m1_t + w * ens_t
        ndw = ndcg_by_group(yv, sv, mv, (None,))["ndcg"]
        da, sa = paired(ndw - nd_m1)
        dp, _ = paired(ndw[late_v] - nd_m1[late_v])
        qw = qsm_loss_np(sv, yv, mv, all_v) - q_m1
        qlw = qsm_loss_np(sv, yv, mv, late_v) - ql_m1
        fl = audit_top1_flips_pub(st, m1_t, mt, A["pub_f"], A["f5_t"], cp5_t, fr_t)
        print(f"  v060m1 + {w:.2f}*R10_NH | dALL={da:+.5f}±{sa:.5f} dLATE={dp:+.5f} dQ={qw:+.5f} dQl={qlw:+.5f} "
              f"| fl={fl['n_flips']} dcp={fl['d_cp']:+.4f} dfr={fl['d_fresh_pct']:+.2f}%", flush=True)


if __name__ == "__main__":
    main()
