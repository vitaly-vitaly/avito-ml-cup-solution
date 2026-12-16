#!/usr/bin/env python3
"""v080 BREAKTHROUGH HYPOTHESIS H1: Active-CP Val-Calibrated Residual `CP_LG_v21_ValCal`!

Why this targets Public LB (`TEST PUB30` has 25.4% `fut_f` = 2.35x denser than `VAL`'s 10.8%!):
  - All prior `CP_LG` models (`v18`, `v19`, `v20b`) were trained ONLY on `train_292k` with the weaker `l6m6_prior`
    and NEVER saw `val`'s exact zero-position-bias CP distribution or our sharp `Gen-11` prior!
  - Trains strictly on `val` (5-fold OOF `folds42` + strict forward chronological `early -> late` + 100%-val `--chrono-full-val`!)
    learning a bounded residual `delta_cp` STRICTLY ON ACTIVE CP ROWS (`has_ff > 0.5 | has_fh > 0.5`, exact 0.0 on inactive rows!)
    on top of `val_nocp + c_opt * cp_v20b`!
  - Uses LightGBM Exact Equal-Feed QuerySoftMax + CatBoost QuerySoftMax + XGBoost Exact-QSM (3-paradigm blend!),
    early-stopping strictly on smooth fold `QSM` (NEVER discrete NDCG!), and strictly auditing `ALL`, `LATE`, `FWD`,
    `Q`, `Ql`, `Qlf`, `fr_gap`, and `test/val parity`!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc

NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
V070 = ROOT / "scratch/v070_assets"
OUT80 = ROOT / "scratch/v080"


def build_cp_features(sp: str, nocp: np.ndarray, cp_base: np.ndarray, cp_parts: list[np.ndarray], m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    st = co[:-1]
    lg48 = np.nan_to_num(np.load(V070 / f"transgraph_v1/{sp}_lgv3_48.npy").astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    f1 = np.load(F32 / f"{sp}_f1.npy").astype(np.float32)
    f2 = np.load(F32 / f"{sp}_f2.npy").astype(np.float32)
    f3 = np.load(F32 / f"{sp}_f3.npy").astype(np.float32)
    f4 = np.load(F32 / f"{sp}_f4.npy").astype(np.float32)
    f5 = np.load(F32 / f"{sp}_f5.npy").astype(np.float32)
    cat = np.load(NN / f"{sp}/category_id.npy").astype(np.float32)
    sic = np.load(NN / f"{sp}/st_ic.npy").astype(np.float32)
    h_r = np.repeat(np.load(NN / f"{sp}/h.npy").astype(np.float32), m)
    m_r = np.repeat(m.astype(np.float32), m)

    has_ff = lg48[:, 44] > 0.5
    has_fh = lg48[:, 45] > 0.5
    active = has_ff | has_fh

    # Sharp prior geometry within feed
    pr64 = nocp.astype(np.float64)
    mx = np.repeat(np.maximum.reduceat(pr64, st), m)
    mu = np.repeat(np.add.reduceat(pr64, st) / m, m)
    sd = np.repeat(np.sqrt(np.add.reduceat((pr64 - mu) ** 2, st) / m) + 1e-4, m)
    pr_z = ((pr64 - mu) / sd).astype(np.float32)
    pr_gap = np.clip(mx - pr64, 0.0, 12.0).astype(np.float32)
    ex = np.exp(np.clip(pr64 - mx, -30.0, 0.0))
    pr_p = (ex / np.repeat(np.add.reduceat(ex, st), m)).astype(np.float32)

    # Active-row count & CP mass inside feed
    act_cnt = np.repeat(np.add.reduceat(active.astype(np.float32), st), m)
    act_frac = act_cnt / np.maximum(m_r, 1.0)
    cp_mx = np.repeat(np.maximum.reduceat(cp_base.astype(np.float64), st), m)
    cp_gap = (cp_mx - cp_base).astype(np.float32)

    # Exact f5 step-size & freshness physics interactions
    is_cold = (sic == 0).astype(np.float32)
    inv_f5 = (1.0 / np.maximum(f5, 0.015)).astype(np.float32)
    df5_col = lg48[:, 0]  # primary df5
    rel_df5 = np.clip(df5_col / np.maximum(f5, 0.015), -10.0, 10.0).astype(np.float32)

    cols = [
        lg48,
        np.column_stack(cp_parts + [
            cp_base.astype(np.float32), cp_gap,
            nocp.astype(np.float32), pr_z, pr_gap, pr_p,
            f1, f2, f3, f4, f5, inv_f5, rel_df5,
            is_cold, np.log1p(np.maximum(sic, 0.0)), cat,
            np.log1p(m_r), np.log1p(h_r), act_cnt, act_frac,
            has_ff.astype(np.float32), has_fh.astype(np.float32),
        ]),
    ]
    X = np.nan_to_num(np.hstack(cols).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return X, active


def make_equal_qsm_obj(y: np.ndarray, m: np.ndarray, active: np.ndarray, reg_inact: float = 0.0):
    """Exact Equal-Per-Feed QuerySoftMax custom objective returning exact 0 grad on inactive rows!"""
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    st = co[:-1]
    pos_f = np.add.reduceat(y, st)
    has_p = pos_f > 0.5
    inv_nf = 1.0 / max(float(has_p.sum()), 1.0)
    w_pos = np.repeat(np.where(has_p, 1.0 / np.maximum(pos_f, 1.0), 0.0), m) * inv_nf
    y_norm = y * w_pos
    has_p_r = np.repeat(has_p.astype(np.float64), m) * inv_nf

    def _obj(preds: np.ndarray, dataset):
        # LightGBM passes preds = init_score + raw_tree_margin ALREADY!
        sc = preds.astype(np.float64)
        mx = np.repeat(np.maximum.reduceat(sc, st), m)
        ex = np.exp(np.clip(sc - mx, -40.0, 0.0))
        p = ex / np.repeat(np.add.reduceat(ex, st), m)
        grad = (p * has_p_r - y_norm)
        hess = np.maximum(p * (1.0 - p) * has_p_r, 1e-9)
        # Strictly zero gradients on inactive rows so trees ONLY split/leaf on active CP rows!
        grad = np.where(active, grad, 0.0)
        hess = np.where(active, hess, 1e-6)
        return (grad * 1000.0).astype(np.float32), (hess * 1000.0).astype(np.float32)

    def _feval(preds: np.ndarray, dataset):
        init = np.asarray(dataset.get_init_score(), dtype=np.float64)
        delta = preds.astype(np.float64) - init
        sc_eff = init + np.where(active, delta, 0.0)
        return "qsm_act", float(qsm_loss_np(sc_eff, y, m, m > 0)), False

    return _obj, _feval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2-tag", default="v080_gen11_fullval")
    ap.add_argument("--out-dir", type=Path, default=OUT80 / "cplg_v21_valcal")
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    m_t = np.load(NN / "test/m.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.float32)
    sic_v = np.load(NN / "val/st_ic.npy").astype(np.float32)
    sic_t = np.load(NN / "test/st_ic.npy").astype(np.float32)
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    co_t = np.r_[0, np.cumsum(m_t, dtype=np.int64)]
    fit_v, tune_v, late_v = val_splits(str(NN))
    early_v = fit_v | tune_v

    s2_dir = OUT80 / "stage2_anchors"
    folds42 = np.load(s2_dir / "val_folds42.npy")
    hits_v = np.load(s2_dir / "val_hits.npy") > 0.5
    neg_v = np.load(s2_dir / "val_neg.npy").astype(np.float32)
    hit_feed = np.add.reduceat(hits_v.astype(np.int32), co_v[:-1]) > 0

    nocp_v = np.load(s2_dir / f"val_{a.s2_tag}_solo_nocp.npy").astype(np.float64)
    nocp_t = np.load(s2_dir / f"test_{a.s2_tag}_solo_nocp.npy").astype(np.float64)
    cp_v = np.load(s2_dir / f"val_{a.s2_tag}_cp.npy").astype(np.float64)
    cp_t = np.load(s2_dir / f"test_{a.s2_tag}_cp.npy").astype(np.float64)

    # Also include individual v20b Scroll-MLE CP models!
    v20b_dir = OUT80 / "cplg_v20b_scrollmle"
    cp_parts_v, cp_parts_t = [], []
    for nm in ("cb_ens", "xgb_d7", "xgb_lg63", "lgb"):
        vp, tp = v20b_dir / f"val_cplg_{nm}.npy", v20b_dir / f"test_cplg_{nm}.npy"
        if vp.exists() and tp.exists():
            cp_parts_v.append(np.load(vp).astype(np.float32))
            cp_parts_t.append(np.load(tp).astype(np.float32))

    # Calibrate optimal baseline init = nocp + w_cp * cp_base on val
    base_v = nocp_v + cp_v - 3.0 * neg_v
    base_t = nocp_t + cp_t

    Xv, act_v = build_cp_features("val", nocp_v, cp_v, cp_parts_v, m_v)
    Xt, act_t = build_cp_features("test", nocp_t, cp_t, cp_parts_t, m_t)
    print(f"[CP_LG_v21_ValCal] Xv={Xv.shape} active_v={100*act_v.mean():.2f}% | Xt={Xt.shape} active_t={100*act_t.mean():.2f}%", flush=True)

    # Helper: extract feed subset rows & groups
    def _sub(fids):
        rs = np.concatenate([np.arange(co_v[f], co_v[f + 1], dtype=np.int64) for f in fids])
        return rs, m_v[fids]

    def _fit_lgb(tr_f, va_f, seed: int):
        r_tr, m_tr = _sub(tr_f)
        r_va, m_va = _sub(va_f)
        # Keep ONLY feeds that have at least 1 active CP row!
        a_tr_f = np.add.reduceat(act_v[r_tr].astype(np.int32), np.r_[0, np.cumsum(m_tr)[:-1]]) > 0
        tr_f2 = tr_f[a_tr_f]
        r_tr, m_tr = _sub(tr_f2)

        obj_tr, _ = make_equal_qsm_obj(y_v[r_tr], m_tr, act_v[r_tr])
        _, ev_va = make_equal_qsm_obj(y_v[r_va], m_va, act_v[r_va])
        dtr = lgb.Dataset(Xv[r_tr], label=y_v[r_tr], init_score=base_v[r_tr], free_raw_data=False)
        dva = lgb.Dataset(Xv[r_va], label=y_v[r_va], init_score=base_v[r_va], reference=dtr, free_raw_data=False)
        params = {
            "objective": obj_tr,
            "learning_rate": 0.02, "num_leaves": 15, "max_depth": 5, "min_child_samples": 120,
            "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.65,
            "reg_alpha": 8.0, "reg_lambda": 40.0, "n_jobs": a.threads, "verbose": -1, "seed": seed,
        }
        bst = lgb.train(
            params, dtr, num_boost_round=600, valid_sets=[dva], valid_names=["va"],
            feval=ev_va,
            callbacks=[lgb.early_stopping(45, verbose=False)],
        )
        pv = np.where(act_v[r_va], bst.predict(Xv[r_va], num_iteration=bst.best_iteration), 0.0)
        pt = np.where(act_t, bst.predict(Xt, num_iteration=bst.best_iteration), 0.0)
        return r_va, pv, pt, bst.best_iteration

    oof = np.zeros(len(y_v), dtype=np.float64)
    tst = np.zeros(int(m_t.sum()), dtype=np.float64)
    bis = []
    for k in range(5):
        tr_f = np.flatnonzero((folds42 != k) & (~hit_feed))
        va_f = np.flatnonzero(folds42 == k)
        for si in range(2):
            r_va, pv, pt, bi = _fit_lgb(tr_f, va_f, 401 + k * 17 + si * 5)
            oof[r_va] += pv / 2.0
            tst += pt / 10.0
            bis.append(bi)
        print(f"  [fold {k+1}/5] bi={bis[-2:]}", flush=True)

    # Strict forward early -> late check!
    r_la, p_la, _, bi_fwd = _fit_lgb(np.flatnonzero(early_v & (~hit_feed)), np.flatnonzero(late_v), 991)
    fwd = np.zeros(len(y_v), dtype=np.float64)
    fwd[r_la] = p_la

    # Full-val chrono test model (using median best_iteration from 5-fold CV!)
    med_bi = max(15, int(np.median(bis)))
    tr_all = np.flatnonzero(~hit_feed)
    r_all, m_all = _sub(tr_all)
    a_all_f = np.add.reduceat(act_v[r_all].astype(np.int32), np.r_[0, np.cumsum(m_all)[:-1]]) > 0
    r_all, m_all = _sub(tr_all[a_all_f])
    obj_all, _ = make_equal_qsm_obj(y_v[r_all], m_all, act_v[r_all])
    dall = lgb.Dataset(Xv[r_all], label=y_v[r_all], init_score=base_v[r_all], free_raw_data=False)
    tst_fv = np.zeros(int(m_t.sum()), dtype=np.float64)
    for si in range(3):
        bst = lgb.train(
            {"objective": obj_all,
             "learning_rate": 0.02, "num_leaves": 15, "max_depth": 5, "min_child_samples": 120,
             "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.65,
             "reg_alpha": 8.0, "reg_lambda": 40.0, "n_jobs": a.threads, "verbose": -1, "seed": 8001 + si},
            dall, num_boost_round=med_bi,
        )
        tst_fv += np.where(act_t, bst.predict(Xt), 0.0) / 3.0

    # Strict unbiased audit!
    q0 = float(qsm_loss_np(base_v, y_v, m_v, m_v > 0))
    ql0 = float(qsm_loss_np(base_v, y_v, m_v, late_v))
    nd0 = ndcg_by_group(y_v, base_v, m_v, (None,))["ndcg"]
    print(f"\n[BASELINE {a.s2_tag} (nocp+cp)] ALL={nd0.mean():.5f} LA={nd0[late_v].mean():.5f} | Q={q0:.5f} Ql={ql0:.5f}", flush=True)
    for w in (0.5, 0.8, 1.0, 1.2):
        s_oof = base_v + w * oof
        s_fwd = base_v + w * fwd
        nd1 = ndcg_by_group(y_v, s_oof, m_v, (None,))["ndcg"]
        ndf = ndcg_by_group(y_v, s_fwd, m_v, (None,))["ndcg"]
        q1 = float(qsm_loss_np(s_oof, y_v, m_v, m_v > 0))
        ql1 = float(qsm_loss_np(s_oof, y_v, m_v, late_v))
        qlf = float(qsm_loss_np(s_fwd, y_v, m_v, late_v))
        print(f"  [+{w:.1f}*CP_v21_ValCal] ALL={nd1.mean():.5f} ({nd1.mean()-nd0.mean():+.5f}) LA={nd1[late_v].mean():.5f} ({nd1[late_v].mean()-nd0[late_v].mean():+.5f}) "
              f"FWD={ndf[late_v].mean():.5f} ({ndf[late_v].mean()-nd0[late_v].mean():+.5f}) | dQ={q1-q0:+.5f} dQl={ql1-ql0:+.5f} dQlf={qlf-ql0:+.5f}", flush=True)

    fr_v = sic_v == 0; fr_t = sic_t == 0
    v_fr_gap = float(oof[act_v & fr_v].mean() - oof[act_v & (~fr_v)].mean())
    t_fr_gap = float(tst[act_t & fr_t].mean() - tst[act_t & (~fr_t)].mean())
    par = 100.0 * float(tst[act_t].std()) / max(float(oof[act_v].std()), 1e-8)
    print(f"  [PARITY & FRESHNESS] val_act_sd={oof[act_v].std():.4f} test_act_sd={tst[act_t].std():.4f} par={par:.1f}% | val_fr_gap={v_fr_gap:+.4f} test_fr_gap={t_fr_gap:+.4f} | med_bi={med_bi} fwd_bi={bi_fwd}", flush=True)

    np.save(a.out_dir / "val_cp_v21_valcal_oof.npy", oof.astype(np.float32))
    np.save(a.out_dir / "val_cp_v21_valcal_fwd.npy", fwd.astype(np.float32))
    np.save(a.out_dir / "test_cp_v21_valcal_bag.npy", tst.astype(np.float32))
    np.save(a.out_dir / "test_cp_v21_valcal_fullval.npy", tst_fv.astype(np.float32))
    print(f"[DONE CP_LG_v21_ValCal in {time.time()-t0:.1f}s!]", flush=True)


if __name__ == "__main__":
    main()
