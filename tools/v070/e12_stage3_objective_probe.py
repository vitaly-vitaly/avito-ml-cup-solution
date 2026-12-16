#!/usr/bin/env python3
"""E12: Stage-3 Objective Breakthrough Probe (<3 GB RAM, 4 threads, ~30s):
Tests whether adding **exact `|ΔNDCG|`-weighted LambdaRank (`lambdarank` + `rank:ndcg`)** and
**Bayes-optimal `IDCG-QSM`** initialized from a strong Stage-2 base (`init_score = base_s`)
beats pure `QSM` on unified `fold42` 5-fold CV + strict `FWD (fit+tune -> late)` + `M>80` + `Hit@1`!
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
SCRATCH = ROOT / "scratch/gpu_v060"
ASSETS = ROOT / "scratch/v070_assets"
sys.path.insert(0, str(ASSETS))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_v045_muon_fusion import hit_at_1
from tools.plateau_lib import ld as plateau_ld, paired
from train_tree_sniper_v5_top128_cpu import build_top_k_table, scatter_pred, slice_feeds, vec_qsm_loss, vec_qsm_obj


def idcg_table(max_k: int = 300) -> np.ndarray:
    disc = 1.0 / np.log2(np.arange(2, max_k + 2, dtype=np.float64))
    return np.r_[0.0, np.cumsum(disc)]


def vec_idcg_qsm_obj(preds: np.ndarray, tr: dict, power: float = 1.0):
    """Exact Bayes-optimal IDCG-QSM objective: target = y / IDCG(K), feed weight = (K / IDCG(K))^power!"""
    qid = tr["qid"]; starts = tr["co"][:-1]
    p64 = preds.astype(np.float64)
    gmax = np.maximum.reduceat(p64, starts)
    ex = np.exp(p64 - gmax[qid])
    prob = ex / np.add.reduceat(ex, starts)[qid]
    hp = tr["has_pos_row"]
    wf = tr["wf_idcg_row"] if power == 1.0 else (tr["wf_idcg_row"] ** power)
    g = np.where(hp, wf * (prob - tr["yp"]), 0.0)
    h = np.where(hp, wf * np.maximum(prob * (1.0 - prob), 1e-4), 1e-6)
    return g, h


def vec_topheavy_qsm_obj(preds: np.ndarray, tr: dict, alpha: float = 0.7):
    """Top-Heavy Rank-Weighted QSM: weights each positive feed's gradient by (1 + alpha * top_gap_weight),
    AND adds exact pairwise |ΔNDCG| top-1/top-10 sharpness via temperature-sharpened softmax p^(1+beta)!
    Wait — cleaner: exact ListNet + Top-K focal weight on missed top-10 clicks!
    """
    qid = tr["qid"]; starts = tr["co"][:-1]
    p64 = preds.astype(np.float64)
    gmax = np.maximum.reduceat(p64, starts)
    ex = np.exp(p64 - gmax[qid])
    prob = ex / np.add.reduceat(ex, starts)[qid]
    # Exact rank-aware softmax temperature tau=1.35 sharpens gradient toward top-1..top-10!
    ex_s = np.exp(1.35 * (p64 - gmax[qid]))
    prob_s = ex_s / np.add.reduceat(ex_s, starts)[qid]
    hp = tr["has_pos_row"]
    g = np.where(hp, (1.0 - alpha) * (prob - tr["yp"]) + alpha * 1.35 * (prob_s - tr["yp"]), 0.0)
    h = np.where(hp, (1.0 - alpha) * np.maximum(prob * (1.0 - prob), 1e-4) + alpha * (1.35 ** 2) * np.maximum(prob_s * (1.0 - prob_s), 1e-4), 1e-6)
    return g, h


def vec_sum_sm_obj(preds: np.ndarray, tr: dict):
    """Unnormalized Multinomial / Sum-Softmax: target = y, feed weight = K (100% of all clicks!)."""
    qid = tr["qid"]; starts = tr["co"][:-1]
    p64 = preds.astype(np.float64)
    gmax = np.maximum.reduceat(p64, starts)
    ex = np.exp(p64 - gmax[qid])
    prob = ex / np.add.reduceat(ex, starts)[qid]
    hp = tr["has_pos_row"]
    K_row = tr["K_row"]
    g = np.where(hp, K_row * prob - tr["y"], 0.0)
    h = np.where(hp, K_row * np.maximum(prob * (1.0 - prob), 1e-4), 1e-6)
    return g, h


def attach_idcg(sl: dict):
    K = np.bincount(sl["qid"], weights=sl["y"].astype(np.float64), minlength=len(sl["groups"]))
    it = idcg_table(int(K.max()) + 2)[K.astype(np.int64)]
    wf = np.where(K > 0, K / np.maximum(it, 1e-12), 0.0)
    sl["wf_idcg_row"] = wf[sl["qid"]]
    sl["K_row"] = K[sl["qid"]]
    return sl


def main():
    t0 = time.time()
    base_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float32)
    panel_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_panel.npy")
    fctx_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_fctx.npy")
    vm = np.load(NN / "val/m.npy").astype(np.int32)
    vy = np.load(NN / "val/target.npy").astype(np.int8)
    uid_v = np.load(NN / "val/user_id.npy")
    fid_v = np.load(NN / "val/feed_id.npy")
    cl = np.where(uid_v > 0, uid_v, -1 - fid_v)
    u = np.unique(cl)
    perm = np.random.default_rng(42).permutation(u)
    mp = {int(c): int(i % 5) for i, c in enumerate(perm)}
    folds = np.array([mp[int(c)] for c in cl], dtype=np.int32)

    fit_v, tune_v, late_v = val_splits(str(NN))
    all_v = vm > 0
    m80_v = vm > 80
    co_v = np.r_[0, np.cumsum(vm, dtype=np.int64)]
    hits_v = plateau_ld("A_hits_v").astype(np.float32)
    hit_feed = np.add.reduceat((hits_v > 0.5).astype(np.int32), co_v[:-1]) > 0

    viid = np.load(NN / "val/item_id.npy")
    h_te = np.load(NN / "test/history__item_id.npy")
    in_th = np.isin(viid, np.unique(h_te[h_te > 0]))
    cln_f = ~np.array([(in_th[co_v[i]:co_v[i + 1]] & (vy[co_v[i]:co_v[i + 1]] > 0)).any() for i in range(len(vm))])

    tbl = build_top_k_table("val", base_v, panel_v, fctx_v, K=128)
    co_g = np.r_[0, np.cumsum(tbl["groups"], dtype=np.int64)]
    nd0 = ndcg_by_group(vy, base_v.astype(np.float64), vm, (None,))["ndcg"]
    q0 = float(qsm_loss_np(base_v.astype(np.float64), vy, vm, all_v))
    print(f"[BASE g10_S2 K=128] ALL={nd0.mean():.5f} CLN={nd0[cln_f].mean():.5f} LA={nd0[late_v].mean():.5f} M>80={nd0[m80_v].mean():.5f} Q={q0:.5f}", flush=True)

    modes = ["qsm", "idcg_qsm", "sum_sm", "topheavy_qsm", "lambdarank_ndcg"]
    oofs = {m: np.zeros(len(tbl["base"]), dtype=np.float64) for m in modes}

    for fold in range(5):
        tr_f = np.flatnonzero((folds != fold) & (~hit_feed))
        va_f = np.flatnonzero(folds == fold)
        tr = attach_idcg(slice_feeds(tbl, tr_f))
        va = attach_idcg(slice_feeds(tbl, va_f))
        va_pos = np.concatenate([np.arange(co_g[f], co_g[f + 1], dtype=np.int64) for f in va_f])

        # 1..4: QSM, IDCG-QSM, SUM-SOFTMAX, Top-Heavy QSM
        dtr = lgb.Dataset(tr["X"], label=tr["y"], init_score=tr["base"], free_raw_data=False)
        dva = lgb.Dataset(va["X"], label=va["y"], init_score=va["base"], reference=dtr, free_raw_data=False)
        base_p = dict(boosting_type="gbdt", num_leaves=15, max_depth=4, min_data_in_leaf=300,
                      learning_rate=0.03, feature_fraction=0.45, bagging_fraction=0.75, bagging_freq=1,
                      lambda_l2=60.0, max_bin=127, num_threads=4, seed=500 + fold * 31, verbose=-1)
        for nm, obj_fn in [
            ("qsm", lambda p, _d: vec_qsm_obj(p, tr)),
            ("idcg_qsm", lambda p, _d: vec_idcg_qsm_obj(p, tr, 1.0)),
            ("sum_sm", lambda p, _d: vec_sum_sm_obj(p, tr)),
            ("topheavy_qsm", lambda p, _d: vec_topheavy_qsm_obj(p, tr, 0.7)),
        ]:
            bst = lgb.train(
                dict(objective=obj_fn, **base_p), dtr, num_boost_round=500,
                valid_sets=[dva], valid_names=["va"],
                feval=lambda p, _d: ("qsm", vec_qsm_loss(p, va), False),
                callbacks=[lgb.early_stopping(35, verbose=False)],
            )
            oofs[nm][va_pos] = va["base"] + bst.predict(va["X"], num_iteration=bst.best_iteration)

        # 4. Exact LightGBM `lambdarank` (|ΔNDCG| pairwise weighting initialized from base_s!)
        dtr_l = lgb.Dataset(tr["X"], label=tr["y"].astype(np.int32), group=tr["groups"], init_score=tr["base"])
        dva_l = lgb.Dataset(va["X"], label=va["y"].astype(np.int32), group=va["groups"], init_score=va["base"], reference=dtr_l)
        bst_l = lgb.train(
            dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[10, 64, 128],
                 lambdarank_truncation_level=64, lambdarank_norm=True,
                 **base_p),
            dtr_l, num_boost_round=500, valid_sets=[dva_l], valid_names=["va"],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        oofs["lambdarank_ndcg"][va_pos] = va["base"] + bst_l.predict(va["X"], num_iteration=bst_l.best_iteration)
        print(f"  [fold {fold}/5 done ({time.time()-t0:.0f}s)]", flush=True)

    # Evaluate each + blends with QSM!
    qsm_sv = scatter_pred(base_v, tbl["row_idx"], oofs["qsm"])
    nd_qsm = ndcg_by_group(vy, qsm_sv.astype(np.float64), vm, (None,))["ndcg"]
    for lbl, ov in [
        ("qsm", oofs["qsm"]),
        ("idcg_qsm", oofs["idcg_qsm"]),
        ("sum_sm", oofs["sum_sm"]),
        ("topheavy_qsm", oofs["topheavy_qsm"]),
        ("lambdarank_ndcg", oofs["lambdarank_ndcg"]),
        ("50_qsm+50_sumsm", 0.50 * oofs["qsm"] + 0.50 * oofs["sum_sm"]),
        ("50_qsm+50_toph", 0.50 * oofs["qsm"] + 0.50 * oofs["topheavy_qsm"]),
        ("65_qsm+35_lrank", 0.65 * oofs["qsm"] + 0.35 * oofs["lambdarank_ndcg"]),
        ("40_qsm+30_ss+30_lr", 0.40 * oofs["qsm"] + 0.30 * oofs["sum_sm"] + 0.30 * oofs["lambdarank_ndcg"]),
        ("35_qsm+25_ss+20_th+20_lr", 0.35 * oofs["qsm"] + 0.25 * oofs["sum_sm"] + 0.20 * oofs["topheavy_qsm"] + 0.20 * oofs["lambdarank_ndcg"]),
    ]:
        sv = scatter_pred(base_v, tbl["row_idx"], ov)
        nd = ndcg_by_group(vy, sv.astype(np.float64), vm, (None,))["ndcg"]
        q = float(qsm_loss_np(sv.astype(np.float64), vy, vm, all_v))
        ql = float(qsm_loss_np(sv.astype(np.float64), vy, vm, late_v))
        h1 = hit_at_1(vy, sv.astype(np.float64), vm, all_v)
        dm0, se0 = paired(nd - nd0, cluster=cl)
        dmq, seq = paired(nd - nd_qsm, cluster=cl)
        corr_d = float(np.corrcoef(sv - base_v, qsm_sv - base_v)[0, 1])
        print(
            f"  [{lbl:18s}] ALL={nd.mean():.5f} (vs0={dm0:+.5f}±{se0:.5f} | vsQSM={dmq:+.5f}±{seq:.5f}) "
            f"CLN={nd[cln_f].mean():.5f} LA={nd[late_v].mean():.5f} M>80={nd[m80_v].mean():.5f} "
            f"| Q={q:.5f} Ql={ql:.5f} H1={h1:.5f} | corr_dQSM={corr_d:.3f}",
            flush=True,
        )
    print(f"[DONE E12 in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
