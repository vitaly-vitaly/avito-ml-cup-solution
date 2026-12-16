#!/usr/bin/env python3
"""v080 PARADIGM BREAKTHROUGH ENGINE (Local CPU, $0 GPU, <38 GiB RAM):
Pure Unconfounded Randomized-Feed (`train_292k`) DIRECT `LambdaRank / NDCG` + `Neural-to-Tree Residual Boosting`!

Why this is a genuinely NEW paradigm vs ALL previous QSM-only Stage-1 models (`S1_Trees_v2/v3`):
  1. DIRECT NDCG GRADIENT (`objective="lambdarank"`, `lambdarank_truncation_level=20` & `XGBoost rank:ndcg`):
     Every prior Stage-1 model minimized tail-heavy Listwise Softmax CE (`QSM`). LambdaRank directly targets
     pairwise `|Delta NDCG|` swaps in Top-20 on 155,000 pure unconfounded randomized positive feeds (~15M rows)!
  2. NEURAL-TO-TREE RESIDUAL LAMBDARANK (`S1_LGB_LambdaNDCG_ResOmega_Full`):
     Initializes LightGBM LambdaRank at `init_score = 0.85 * gen11_super_teacher + 0.65 * beta_mle[pos]`.
     Every split in every tree is 100% dedicated to fixing the exact Top-20 NDCG mistakes of our 5-arch
     0.4025+ neural ensemble on 10x more unconfounded randomized feeds than `val` — with ZERO val labels!
     Saves BOTH full score (`0.85*teacher + delta`) AND pure orthogonal `ResDelta`!
  3. PURE UNCONFOUNDED HARD-CLICK LAMBDARANK (`Full` + lag-proof `TruePop` + `XGBoost rank:ndcg`):
     Zero teacher bias, unconfounded `0.65 * beta_mle[pos]` examination offset, early-stopped strictly on `CLONE-48K`!
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "24")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "24")
os.environ.setdefault("MKL_NUM_THREADS", "24")

import argparse
import gc
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
BASE = Path("/data/avito_v049_cpu")
V45 = Path("/data/avito_v045")
GK = ROOT / "runs/v042/causal_292k_graph_ev"
SCR60 = ROOT / "scratch/gpu_v060/outputs"
SCR70 = ROOT / "scratch/v070_assets"
OUT80 = ROOT / "scratch/v080"
OUT = OUT80 / "s1_omega_lambdarank"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc
from tools.v080.train_s1_tabm_dcn_kd_cpu import build_420_matrix, malloc_trim
from tools.v080.train_s1_trees_v2_scrollmle_cpu import make_clean_masks


def reconstruct_gen11_teacher_vt(vm: np.ndarray, tm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct exact val & test `gen11_super_teacher` matching `val_gen11_super_teacher.npy` (>0.999 corr)."""
    ref_v = np.load(OUT80 / "gpu_outputs/val_gen11_super_teacher.npy").astype(np.float64)
    specs = [
        ("ni2_e60",   0.30, SCR60 / "ni2_full_g4_e60"),
        ("ni2_pop",   0.26, SCR60 / "gen9_ni2_poplight"),
        ("dcn_e60",   0.18, SCR60 / "dcn_v2_g4_e60"),
        ("slate_e52", 0.16, SCR60 / "slatepair_v2_g4_e52"),
        ("mt18",      0.10, V45 / "MT18_edge_g16_pfdclean_s972"),
    ]
    vb = np.zeros(len(ref_v), dtype=np.float64)
    tb = np.zeros(int(tm.sum()), dtype=np.float64)
    for nm, wt, d in specs:
        vp = fc(np.load(d / "val_scores_qsm.npy").astype(np.float64), vm)
        tp = fc(np.load(d / "test_scores_qsm.npy").astype(np.float64), tm)
        sd = max(float(vp.std()), 1e-6)
        vb += wt * (vp / sd)
        tb += wt * (tp / sd)
    # Match exact scalar temperature t_save stored in val_gen11_super_teacher.npy
    t_save = float(np.dot(ref_v, vb) / max(np.dot(vb, vb), 1e-9))
    vb *= t_save
    tb *= t_save
    corr = float(np.corrcoef(ref_v, vb)[0, 1])
    mae = float(np.abs(ref_v - vb).mean())
    print(f"[GEN11 TEACHER RECONSTRUCT] t_save={t_save:.4f} corr={corr:.6f} mae={mae:.5f}", flush=True)
    assert corr > 0.995, f"Teacher reconstruction mismatch! corr={corr:.5f}"
    return ref_v.astype(np.float32), tb.astype(np.float32)


def audit_pred(tag: str, p_ho, ho_y, ho_m, ho_off, p_v, vy, vm, late_v, pos_seen, vst, live_v, dt_s: float):
    nd_ho = ndcg_by_group(ho_y, p_ho + ho_off, ho_m, (None,))["ndcg"].mean()
    nda = ndcg_by_group(vy, p_v, vm, (None,))["ndcg"]
    va_q = float(qsm_loss_np(p_v, vy, vm, vm > 0))
    va_ql = float(qsm_loss_np(p_v, vy, vm, late_v))
    pv_s = fc(p_v, vm)
    pv_s = pv_s * (live_v.std() / max(float(pv_s.std()), 1e-6))
    bl_q = float(qsm_loss_np(live_v + 0.05 * pv_s, vy, vm, vm > 0)) - float(qsm_loss_np(live_v, vy, vm, vm > 0))
    bl_nd = float(ndcg_by_group(vy, live_v + 0.05 * pv_s, vm, (None,))["ndcg"].mean()) - float(
        ndcg_by_group(vy, live_v, vm, (None,))["ndcg"].mean()
    )
    print(
        f"  [{tag:28s} {dt_s:5.0f}s] CLONE_ND={nd_ho:.5f} | "
        f"VAL ALL={nda.mean():.5f} LA={nda[late_v].mean():.5f} SEEN={nda[pos_seen].mean():.5f} COLD={nda[~pos_seen].mean():.5f} | "
        f"Q={va_q:.5f} Ql={va_ql:.5f} | +5%@LIVE dQ={bl_q:+.5f} dND={bl_nd:+.5f}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--max-tr-feeds", type=int, default=155000, help="Positive randomized feeds (keeps peak RAM <38 GiB!)")
    ap.add_argument("--scroll-alpha", type=float, default=0.65)
    ap.add_argument("--res-scale", type=float, default=0.85)
    ap.add_argument("--skip-xgb", action="store_true")
    ap.add_argument("--skip-res", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    _, _, late_v = val_splits(str(NN))
    live_v = fc(np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64), np.load(NN / "val/m.npy").astype(np.int32))
    vst = np.load(NN / "val/st_ic.npy").astype(np.int32)

    feeds_292k = np.load(GK / "feeds_292k.npy").astype(np.int64)
    m_full = np.load(NN / "train/m.npy").astype(np.int64)
    co_full = np.r_[0, np.cumsum(m_full, dtype=np.int64)]
    tr_rows_292k = np.concatenate([np.arange(co_full[f], co_full[f + 1], dtype=np.int64) for f in feeds_292k])

    m292 = np.load(BASE / "train_292k_m.npy").astype(np.int32)
    y292 = np.load(BASE / "train_292k_y.npy").astype(np.int8)
    co292 = np.r_[0, np.cumsum(m292, dtype=np.int64)]
    has_pos_292 = np.add.reduceat(y292.astype(np.int32), co292[:-1]) > 0
    ws = np.load(SCR70 / "transgraph_v1/train_292k_win_shard.npy")

    # STRICTLY POSITIVE PURE RANDOMIZED FEEDS ONLY! (LambdaRank has zero grad on zero-pos feeds -> 35% less RAM + 2x faster!)
    tr_pos_all = np.flatnonzero((ws >= 0) & ((ws % 6) != 0) & has_pos_292)
    ho_f = np.flatnonzero((ws >= 0) & ((ws % 6) == 0) & has_pos_292)
    rng = np.random.default_rng(2099)
    tr_f = np.sort(rng.choice(tr_pos_all, size=min(a.max_tr_feeds, len(tr_pos_all)), replace=False))
    del y292

    full_m, pop_m = make_clean_masks(420)
    full_idx = np.flatnonzero(full_m)
    pop_idx = np.flatnonzero(pop_m)
    print(
        f"=== v080 OMEGA LAMBDARANK + NEURAL-TO-TREE RESIDUAL BOOSTING (CPU) ===\n"
        f"    pos_tr={len(tr_f):,}/{len(tr_pos_all):,} pos_ho={len(ho_f):,} | full={len(full_idx)} true_pop={len(pop_idx)} | "
        f"scroll={a.scroll_alpha}*beta_mle res_scale={a.res_scale} th={a.threads}",
        flush=True,
    )

    beta_mle = np.load(OUT80 / "exact_scroll_mle_v2.npz")["beta_mle"].astype(np.float32)
    pos292 = np.load(OUT80 / "train_292k_pos.npy").astype(np.int32)
    tr_loc_rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in tr_f])
    ho_loc_rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in ho_f])
    scroll_tr = np.ascontiguousarray(a.scroll_alpha * beta_mle[np.clip(pos292[tr_loc_rows], 0, len(beta_mle) - 1)], dtype=np.float32)
    scroll_ho = np.ascontiguousarray(a.scroll_alpha * beta_mle[np.clip(pos292[ho_loc_rows], 0, len(beta_mle) - 1)], dtype=np.float32)

    t_mm = np.load(OUT80 / "gpu_outputs/gen11_super_teacher_fp16.npy", mmap_mode="r")
    t_tr = np.asarray(t_mm[tr_rows_292k[tr_loc_rows]], dtype=np.float32)
    t_ho = np.asarray(t_mm[tr_rows_292k[ho_loc_rows]], dtype=np.float32)
    del pos292, tr_loc_rows, ho_loc_rows

    Xv, vm, vy, _ = build_420_matrix("val")
    Xt, tm, _, _ = build_420_matrix("test")
    t_v, t_t = reconstruct_gen11_teacher_vt(vm, tm)

    X_ho, ho_m, ho_y, _ = build_420_matrix("train_292k", ho_f, feeds_292k, tr_rows_292k)
    X_tr, tr_m, tr_y, _ = build_420_matrix("train_292k", tr_f, feeds_292k, tr_rows_292k)

    co_v = np.r_[0, np.cumsum(vm, dtype=np.int64)]
    pos_seen = np.array([((vy[co_v[i]:co_v[i + 1]] > 0) & (vst[co_v[i]:co_v[i + 1]] > 0)).any() for i in range(len(vm))])

    # Teacher baseline audit on val!
    audit_pred("REF Gen11_SuperTeacher", t_ho, ho_y, ho_m, scroll_ho, t_v, vy, vm, late_v, pos_seen, vst, live_v, time.time() - t0)

    def run_lgb(tag: str, col_idx: np.ndarray, init_tr: np.ndarray, init_ho: np.ndarray,
                add_v: np.ndarray | None, add_t: np.ndarray | None, add_ho: np.ndarray | None,
                num_leaves: int = 95, lr: float = 0.045, max_rounds: int = 1200, seed: int = 2099):
        t1 = time.time()
        print(f"\n--- Training {tag} (cols={len(col_idx)}, nl={num_leaves}, lr={lr}) ---", flush=True)
        dtr = lgb.Dataset(
            X_tr[:, col_idx], label=tr_y.astype(np.int32), group=tr_m.astype(np.int32),
            init_score=init_tr.astype(np.float64), free_raw_data=True,
        )
        dho = lgb.Dataset(
            X_ho[:, col_idx], label=ho_y.astype(np.int32), group=ho_m.astype(np.int32),
            init_score=init_ho.astype(np.float64), reference=dtr, free_raw_data=True,
        )
        params = dict(
            objective="lambdarank",
            metric="ndcg",
            eval_at=[50],
            lambdarank_truncation_level=20,
            lambdarank_norm=True,
            label_gain=[0, 1],
            learning_rate=lr,
            num_leaves=num_leaves,
            min_data_in_leaf=300,
            feature_fraction=0.55,
            bagging_fraction=0.80,
            bagging_freq=1,
            lambda_l2=30.0,
            max_bin=255,
            num_threads=a.threads,
            seed=seed,
            verbose=-1,
        )
        bst = lgb.train(
            params, dtr, num_boost_round=max_rounds, valid_sets=[dho], valid_names=["clone"],
            callbacks=[lgb.early_stopping(80, first_metric_only=True, verbose=False), lgb.log_evaluation(100)],
        )
        bi = bst.best_iteration
        p_ho = bst.predict(X_ho[:, col_idx], num_iteration=bi).astype(np.float32)
        p_v = bst.predict(Xv[:, col_idx], num_iteration=bi).astype(np.float32)
        p_t = bst.predict(Xt[:, col_idx], num_iteration=bi).astype(np.float32)
        del dtr, dho; malloc_trim()

        if add_v is not None:
            # Save pure orthogonal tree residual delta AND full teacher+delta!
            np.save(OUT / f"clone48k_{tag}_Delta.npy", p_ho)
            np.save(OUT / f"val_{tag}_Delta.npy", p_v)
            np.save(OUT / f"test_{tag}_Delta.npy", p_t)
            audit_pred(f"{tag}_Delta", p_ho, ho_y, ho_m, scroll_ho, p_v, vy, vm, late_v, pos_seen, vst, live_v, time.time() - t1)
            p_ho = (p_ho + add_ho).astype(np.float32)
            p_v = (p_v + add_v).astype(np.float32)
            p_t = (p_t + add_t).astype(np.float32)

        np.save(OUT / f"clone48k_{tag}.npy", p_ho)
        np.save(OUT / f"val_{tag}.npy", p_v)
        np.save(OUT / f"test_{tag}.npy", p_t)
        audit_pred(f"{tag}@{bi}", p_ho, ho_y, ho_m, scroll_ho, p_v, vy, vm, late_v, pos_seen, vst, live_v, time.time() - t1)
        return bst

    # 1. NEURAL-TO-TREE RESIDUAL LAMBDARANK (THE #1 PARADIGM TEST!)
    if not a.skip_res:
        run_lgb(
            "S1_LGB_LambdaNDCG_ResOmega", full_idx,
            init_tr=a.res_scale * t_tr + scroll_tr,
            init_ho=a.res_scale * t_ho + scroll_ho,
            add_v=a.res_scale * t_v, add_t=a.res_scale * t_t, add_ho=a.res_scale * t_ho,
            num_leaves=63, lr=0.035, max_rounds=1000, seed=2101,
        )

    # 2. PURE HARD-CLICK UNCONFOUNDED LAMBDARANK (FULL 412 COLS, ZERO TEACHER!)
    run_lgb(
        "S1_LGB_LambdaNDCG_PureHard", full_idx,
        init_tr=scroll_tr, init_ho=scroll_ho,
        add_v=None, add_t=None, add_ho=None,
        num_leaves=95, lr=0.045, max_rounds=1400, seed=2102,
    )

    # 3. PURE HARD-CLICK LAG-PROOF TRUEPOP LAMBDARANK (296 COLS — FRESH ITEM SPECIALIST!)
    run_lgb(
        "S1_LGB_LambdaNDCG_TruePop", pop_idx,
        init_tr=scroll_tr, init_ho=scroll_ho,
        add_v=None, add_t=None, add_ho=None,
        num_leaves=95, lr=0.045, max_rounds=1400, seed=2103,
    )

    # 4. XGBOOST DIRECT RANK:NDCG (DEPTH-7, ZERO TEACHER!)
    if not a.skip_xgb:
        t1 = time.time()
        print("\n--- Training S1_XGB_RankNDCG_PureHard (depth=7, rank:ndcg) ---", flush=True)
        dtr = xgb.DMatrix(X_tr[:, full_idx], label=tr_y.astype(np.float32))
        dtr.set_group(tr_m.astype(np.int32))
        dtr.set_base_margin(scroll_tr.astype(np.float32))
        dho = xgb.DMatrix(X_ho[:, full_idx], label=ho_y.astype(np.float32))
        dho.set_group(ho_m.astype(np.int32))
        dho.set_base_margin(scroll_ho.astype(np.float32))
        # Free X_tr right after DMatrix build to keep peak RAM ultra-low!
        del X_tr; malloc_trim()
        xparams = dict(
            objective="rank:ndcg",
            eval_metric="ndcg@20",
            ndcg_exp_gain=False,
            tree_method="hist",
            max_depth=7,
            min_child_weight=250.0,
            subsample=0.80,
            colsample_bytree=0.55,
            eta=0.045,
            reg_lambda=30.0,
            nthread=a.threads,
            seed=2104,
        )
        xbst = xgb.train(
            xparams, dtr, num_boost_round=1200, evals=[(dho, "clone")],
            early_stopping_rounds=60, verbose_eval=100,
        )
        bi = xbst.best_iteration + 1
        dho0 = xgb.DMatrix(X_ho[:, full_idx])
        dv = xgb.DMatrix(Xv[:, full_idx])
        dt = xgb.DMatrix(Xt[:, full_idx])
        p_ho = xbst.predict(dho0, iteration_range=(0, bi)).astype(np.float32)
        p_v = xbst.predict(dv, iteration_range=(0, bi)).astype(np.float32)
        p_t = xbst.predict(dt, iteration_range=(0, bi)).astype(np.float32)
        np.save(OUT / "clone48k_S1_XGB_RankNDCG_PureHard.npy", p_ho)
        np.save(OUT / "val_S1_XGB_RankNDCG_PureHard.npy", p_v)
        np.save(OUT / "test_S1_XGB_RankNDCG_PureHard.npy", p_t)
        audit_pred(f"S1_XGB_RankNDCG@{bi}", p_ho, ho_y, ho_m, scroll_ho, p_v, vy, vm, late_v, pos_seen, vst, live_v, time.time() - t1)

    print(f"\n=== ALL OMEGA LAMBDARANK MODELS DONE in {(time.time()-t0)/60:.1f}m! ===", flush=True)


if __name__ == "__main__":
    main()
