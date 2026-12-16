#!/usr/bin/env python3
"""v080 BREAKTHROUGH ENGINE 2C (Local CPU, $0 GPU):
Clean De-Leaked, Split-Branch `Scroll-MLE v2` (`0.85 * beta_mle`) + `Gen-11 Super-Teacher` Stage-1 Tree Fleet!

Fixes ALL FIVE limitations discovered in v080 Engine 2B (`S1_Trees_KD420`):
  1. KILLS the `+8.08σ` cold-item train->val->test leak (`hist_taste16[8..11]` = cols 392..395 + drifted `pq_u` cols 95..97, 146)!
  2. TRUE LAG-PROOF POPLIGHT (`~296` cols): ALSO masks leaked `pq_u` (95:101, 116, 145:148), `covis3` (277:280, 285:287),
     and `hist_taste16[8..11]` (392:396) — EVERY column verified `< 0.21σ` shift across train_292k -> val -> test!
  3. EXACT SPLIT-BRANCH `Scroll-MLE v2` C++/OpenMP KERNEL:
       - Hard-click branch: `p_hard = softmax(s + 0.85 * beta_mle[pos])` (exact causal Plackett-Luce scroll de-biasing!)
       - Soft-teacher branch: `p_soft = softmax(s)` (ZERO scroll offset on teacher KD!)
       - Unbiased `CLONE-48K` early stopping: `QSM(s + 0.85 * beta_mle[pos_ho], ho_y)`!
  4. UPGRADED `Gen-11 Super-Teacher` (`gen11_super_teacher_fp16.npy`: VAL ALL=0.40201, LA=0.40196, COLD=0.39652!)
  5. FULL `243k` train_292k shards 1..5 (`+43%` more feeds than Engine 2B's `170k`) + pure-hard Scroll-MLE CatBoost!
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "24")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "24")
os.environ.setdefault("MKL_NUM_THREADS", "24")

import argparse
import ctypes
import subprocess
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
BASE = Path("/data/avito_v049_cpu")
GK = ROOT / "runs/v042/causal_292k_graph_ev"
SCR70 = ROOT / "scratch/v070_assets"
OUT80 = ROOT / "scratch/v080"
OUT = OUT80 / "s1_trees_v2_scrollmle"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc
from tools.v070.train_s1_gbdt_384_cpu import make_poplight_mask
from tools.v080.train_s1_tabm_dcn_kd_cpu import build_420_matrix, malloc_trim

CPP_SPLIT_SCROLL_KD = r"""
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <omp.h>

extern "C" void split_scroll_kd_f64(
    int64_t n_feeds,
    const int64_t* co,
    const double* preds,
    const float* scroll_off,
    const float* q_hard,
    const float* q_soft,
    const int8_t* has_pos,
    double alpha_kd,
    double w_zero,
    double scale,
    double* grad,
    double* hess,
    int n_threads
) {
    const double w_hard = 1.0 - alpha_kd;
    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int64_t f = 0; f < n_feeds; ++f) {
        int64_t s = co[f], e = co[f + 1];
        if (e <= s) continue;
        bool hp = (has_pos[f] != 0);
        if (!hp && (alpha_kd <= 0.0 || w_zero <= 0.0)) {
            for (int64_t i = s; i < e; ++i) { grad[i] = 0.0; hess[i] = 1e-6; }
            continue;
        }
        // Soft branch: softmax(preds) (ZERO scroll offset!)
        double w_s = (hp ? alpha_kd : w_zero) * scale;
        double mx_s = preds[s];
        for (int64_t i = s + 1; i < e; ++i) if (preds[i] > mx_s) mx_s = preds[i];
        double sm_s = 0.0;
        for (int64_t i = s; i < e; ++i) {
            double ex = std::exp(std::max(preds[i] - mx_s, -40.0));
            grad[i] = ex;
            sm_s += ex;
        }
        double inv_s = 1.0 / std::max(sm_s, 1e-12);
        for (int64_t i = s; i < e; ++i) {
            double ps = grad[i] * inv_s;
            grad[i] = (ps - (double)q_soft[i]) * w_s;
            hess[i] = std::max(ps * (1.0 - ps), 1e-6) * w_s;
        }
        if (hp && w_hard > 0.0) {
            // Hard branch: softmax(preds + scroll_off) (EXACT causal Scroll-MLE!)
            double w_h = w_hard * scale;
            double mx_h = preds[s] + (double)scroll_off[s];
            for (int64_t i = s + 1; i < e; ++i) {
                double v = preds[i] + (double)scroll_off[i];
                if (v > mx_h) mx_h = v;
            }
            double sm_h = 0.0;
            for (int64_t i = s; i < e; ++i) {
                sm_h += std::exp(std::max(preds[i] + (double)scroll_off[i] - mx_h, -40.0));
            }
            double inv_h = 1.0 / std::max(sm_h, 1e-12);
            for (int64_t i = s; i < e; ++i) {
                double ph = std::exp(std::max(preds[i] + (double)scroll_off[i] - mx_h, -40.0)) * inv_h;
                grad[i] += (ph - (double)q_hard[i]) * w_h;
                hess[i] += std::max(ph * (1.0 - ph), 1e-6) * w_h;
            }
        }
    }
}

extern "C" void split_scroll_kd_f32(
    int64_t n_feeds,
    const int64_t* co,
    const float* preds,
    const float* scroll_off,
    const float* q_hard,
    const float* q_soft,
    const int8_t* has_pos,
    float alpha_kd,
    float w_zero,
    float scale,
    float* grad,
    float* hess,
    int n_threads
) {
    const double w_hard = 1.0 - (double)alpha_kd;
    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int64_t f = 0; f < n_feeds; ++f) {
        int64_t s = co[f], e = co[f + 1];
        if (e <= s) continue;
        bool hp = (has_pos[f] != 0);
        if (!hp && (alpha_kd <= 0.0f || w_zero <= 0.0f)) {
            for (int64_t i = s; i < e; ++i) { grad[i] = 0.0f; hess[i] = 1e-6f; }
            continue;
        }
        double w_s = (hp ? (double)alpha_kd : (double)w_zero) * (double)scale;
        double mx_s = (double)preds[s];
        for (int64_t i = s + 1; i < e; ++i) if ((double)preds[i] > mx_s) mx_s = (double)preds[i];
        double sm_s = 0.0;
        for (int64_t i = s; i < e; ++i) {
            double ex = std::exp(std::max((double)preds[i] - mx_s, -40.0));
            grad[i] = (float)ex;
            sm_s += ex;
        }
        double inv_s = 1.0 / std::max(sm_s, 1e-12);
        for (int64_t i = s; i < e; ++i) {
            double ps = (double)grad[i] * inv_s;
            grad[i] = (float)((ps - (double)q_soft[i]) * w_s);
            hess[i] = (float)(std::max(ps * (1.0 - ps), 1e-6) * w_s);
        }
        if (hp && w_hard > 0.0) {
            double w_h = w_hard * (double)scale;
            double mx_h = (double)preds[s] + (double)scroll_off[s];
            for (int64_t i = s + 1; i < e; ++i) {
                double v = (double)preds[i] + (double)scroll_off[i];
                if (v > mx_h) mx_h = v;
            }
            double sm_h = 0.0;
            for (int64_t i = s; i < e; ++i) {
                sm_h += std::exp(std::max((double)preds[i] + (double)scroll_off[i] - mx_h, -40.0));
            }
            double inv_h = 1.0 / std::max(sm_h, 1e-12);
            for (int64_t i = s; i < e; ++i) {
                double ph = std::exp(std::max((double)preds[i] + (double)scroll_off[i] - mx_h, -40.0)) * inv_h;
                grad[i] += (float)((ph - (double)q_hard[i]) * w_h);
                hess[i] += (float)(std::max(ph * (1.0 - ph), 1e-6) * w_h);
            }
        }
    }
}
"""


def compile_split_lib() -> ctypes.CDLL:
    so_p = OUT / "lib_split_scroll_kd_v2.so"
    cpp_p = OUT / "split_scroll_kd_v2.cpp"
    cpp_p.write_text(CPP_SPLIT_SCROLL_KD)
    subprocess.check_call(["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(cpp_p), "-o", str(so_p)])
    lib = ctypes.CDLL(str(so_p))
    c64 = ctypes.POINTER(ctypes.c_int64)
    cf = ctypes.POINTER(ctypes.c_float)
    cd = ctypes.POINTER(ctypes.c_double)
    ci8 = ctypes.POINTER(ctypes.c_int8)
    lib.split_scroll_kd_f64.argtypes = [ctypes.c_int64, c64, cd, cf, cf, cf, ci8, ctypes.c_double, ctypes.c_double, ctypes.c_double, cd, cd, ctypes.c_int]
    lib.split_scroll_kd_f32.argtypes = [ctypes.c_int64, c64, cf, cf, cf, cf, ci8, ctypes.c_float, ctypes.c_float, ctypes.c_float, cf, cf, ctypes.c_int]
    return lib


def make_clean_masks(n_cols: int = 420) -> tuple[np.ndarray, np.ndarray]:
    """Return (full_clean_mask, true_poplight_mask) purging ALL out-of-time leaks and >0.35s drifted cols."""
    full_m = np.ones(n_cols, dtype=bool)
    # Purge verified train->val/test leaks:
    # - cols 392..395: hist_taste16[8..11] (sess_rec +1.0s drift, u_neg_lpos/u_top10/u_min_inv OOT train-table leak!)
    # - cols 95, 96, 97, 146: pq_u/p1/px window-length shifted cols (+0.78s / -0.48s train->test!)
    full_m[[95, 96, 97, 146, 392, 393, 394, 395]] = False

    pop_m = make_poplight_mask(n_cols) & full_m
    # Purge ALL remaining train-era popularity / pq_u / covis3 cols forgotten by old make_poplight_mask!
    pop_m[95:101] = False     # pq_u/t1/tx rates & ratios
    pop_m[116] = False        # pqu_r diffusion
    pop_m[145:148] = False    # pqu_r mean/max/rank
    pop_m[277:280] = False    # covis3 raw
    pop_m[285:287] = False    # covis3 z/gap
    return full_m, pop_m


def build_split_targets(m: np.ndarray, y: np.ndarray, teacher: np.ndarray, temp_kd: float):
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    st = co[:-1]
    y64 = y.astype(np.float64)
    pos_cnt = np.add.reduceat(y64, st)
    has_pos = (pos_cnt > 0).astype(np.int8)
    q_hard = np.where(np.repeat(has_pos > 0, m), y64 / np.maximum(np.repeat(pos_cnt, m), 1.0), 0.0).astype(np.float32)

    t64 = teacher.astype(np.float64) / temp_kd
    mx = np.repeat(np.maximum.reduceat(t64, st), m)
    ex = np.exp(np.clip(t64 - mx, -40.0, 0.0))
    q_soft = (ex / np.maximum(np.repeat(np.add.reduceat(ex, st), m), 1e-12)).astype(np.float32)
    return np.ascontiguousarray(q_hard), np.ascontiguousarray(q_soft), np.ascontiguousarray(has_pos)


def log_full_audit(tag: str, p_ho, ho_y, ho_m, ho_off, p_v, vy, vm, late_v, pos_seen, vst, live_v, dt_s: float):
    ho_q0 = float(qsm_loss_np(p_ho, ho_y, ho_m, ho_m > 0))
    ho_qm = float(qsm_loss_np(p_ho + ho_off, ho_y, ho_m, ho_m > 0))
    nda = ndcg_by_group(vy, p_v, vm, (None,))["ndcg"]
    va_q = float(qsm_loss_np(p_v, vy, vm, vm > 0))
    va_ql = float(qsm_loss_np(p_v, vy, vm, late_v))
    # Cold-item calibration z-score!
    co = np.r_[0, np.cumsum(vm, dtype=np.int64)]; st = co[:-1]
    mx = np.repeat(np.maximum.reduceat(p_v, st), vm)
    ex = np.exp(np.clip(p_v - mx, -40.0, 0.0))
    pr = ex / np.repeat(np.add.reduceat(ex, st), vm)
    k = np.add.reduceat(vy.astype(np.float64), st)
    yn = vy.astype(np.float64) / np.repeat(np.maximum(k, 1.0), vm)
    cold = vst == 0
    z_cold = float((yn[cold] - pr[cold]).sum() / np.sqrt(max((pr[cold] * (1.0 - pr[cold])).sum(), 1.0)))
    pv_s = p_v * (live_v.std() / max(p_v.std(), 1e-6))
    bl_q = float(qsm_loss_np(live_v + 0.05 * pv_s, vy, vm, vm > 0)) - float(qsm_loss_np(live_v, vy, vm, vm > 0))
    print(
        f"  [{tag:24s} {dt_s:5.0f}s] CLONE Qm={ho_qm:.5f} (Q0={ho_q0:.5f}) | "
        f"VAL ALL={nda.mean():.5f} LA={nda[late_v].mean():.5f} SEEN={nda[pos_seen].mean():.5f} COLD={nda[~pos_seen].mean():.5f} | "
        f"Q={va_q:.5f} Ql={va_ql:.5f} cold_z={z_cold:+5.2f} | +5%@LIVE dQ={bl_q:+.5f}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--max-tr-feeds", type=int, default=245000)
    ap.add_argument("--alpha-kd", type=float, default=0.50)
    ap.add_argument("--temp-kd", type=float, default=1.20)
    ap.add_argument("--scroll-alpha", type=float, default=0.85)
    ap.add_argument("--w-zero", type=float, default=0.35)
    ap.add_argument("--teacher", type=Path, default=OUT80 / "gpu_outputs/gen11_super_teacher_fp16.npy")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--skip-xgb", action="store_true")
    ap.add_argument("--skip-cb", action="store_true")
    a = ap.parse_args()
    global OUT
    if a.out_dir is not None:
        OUT = a.out_dir
        OUT.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    lib = compile_split_lib()
    _, _, late_v = val_splits(str(NN))
    live_v = np.load(OUT80 / "candidates/val_v080_pregpu_eqqsm_hgate.npy").astype(np.float64)
    vst = np.load(NN / "val/st_ic.npy").astype(np.int32)

    feeds_292k = np.load(GK / "feeds_292k.npy").astype(np.int64)
    m_full = np.load(NN / "train/m.npy").astype(np.int64)
    co_full = np.r_[0, np.cumsum(m_full, dtype=np.int64)]
    tr_rows_292k = np.concatenate([np.arange(co_full[f], co_full[f + 1], dtype=np.int64) for f in feeds_292k])

    m292 = np.load(BASE / "train_292k_m.npy").astype(np.int32)
    ws = np.load(SCR70 / "transgraph_v1/train_292k_win_shard.npy")
    tr_all = np.flatnonzero((ws >= 0) & ((ws % 6) != 0))
    ho_f = np.flatnonzero((ws >= 0) & ((ws % 6) == 0))
    rng = np.random.default_rng(2082)
    tr_f = np.sort(rng.choice(tr_all, size=min(a.max_tr_feeds, len(tr_all)), replace=False))

    full_m, pop_m = make_clean_masks(420)
    print(
        f"=== v080 Engine 2C: CLEAN Split-Branch Scroll-MLE v2 + Gen-11 Super-Teacher Stage-1 Trees ===\n"
        f"    tr={len(tr_f):,}/{len(tr_all):,} ho={len(ho_f):,} | cols: full={full_m.sum()} true_pop={pop_m.sum()} | "
        f"a_kd={a.alpha_kd} T={a.temp_kd} scroll={a.scroll_alpha}*beta_mle | th={a.threads}",
        flush=True,
    )

    # Load exact Plackett-Luce Scroll-MLE v2 curve + aligned train_292k_pos
    beta_mle = np.load(OUT80 / "exact_scroll_mle_v2.npz")["beta_mle"].astype(np.float32)
    pos292 = np.load(OUT80 / "train_292k_pos.npy").astype(np.int32)
    co292 = np.r_[0, np.cumsum(m292, dtype=np.int64)]
    tr_loc_rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in tr_f])
    ho_loc_rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in ho_f])
    scroll_tr = np.ascontiguousarray(a.scroll_alpha * beta_mle[np.clip(pos292[tr_loc_rows], 0, len(beta_mle) - 1)], dtype=np.float32)
    scroll_ho = np.ascontiguousarray(a.scroll_alpha * beta_mle[np.clip(pos292[ho_loc_rows], 0, len(beta_mle) - 1)], dtype=np.float64)
    print(f"    [Scroll-MLE v2] tr mean={scroll_tr.mean():+.4f} std={scroll_tr.std():.4f} | ho mean={scroll_ho.mean():+.4f}", flush=True)

    # Load Gen-11 Super-Teacher aligned to tr_f
    tr_glob_rows = tr_rows_292k[tr_loc_rows]
    t_mm = np.load(a.teacher, mmap_mode="r")
    tr_t = np.asarray(t_mm[tr_glob_rows], dtype=np.float32)
    del pos292, tr_loc_rows, ho_loc_rows, tr_glob_rows

    Xv, vm, vy, _ = build_420_matrix("val")
    Xt, tm, _, _ = build_420_matrix("test")
    X_ho, ho_m, ho_y, _ = build_420_matrix("train_292k", ho_f, feeds_292k, tr_rows_292k)
    X_tr, tr_m, tr_y, _ = build_420_matrix("train_292k", tr_f, feeds_292k, tr_rows_292k)

    co_v = np.r_[0, np.cumsum(vm, dtype=np.int64)]
    pos_seen = np.array([((vy[co_v[i]:co_v[i + 1]] > 0) & (vst[co_v[i]:co_v[i + 1]] > 0)).any() for i in range(len(vm))])

    q_hard, q_soft, has_pos = build_split_targets(tr_m, tr_y, tr_t, a.temp_kd)
    del tr_t; malloc_trim()

    co_tr = np.ascontiguousarray(np.r_[0, np.cumsum(tr_m, dtype=np.int64)], dtype=np.int64)
    nf_tr = len(tr_m)
    eff_f = float(has_pos.sum()) + float((has_pos == 0).sum()) * (a.w_zero if a.alpha_kd > 0 else 0.0)
    scale_tr = 1e5 / max(eff_f, 1.0)

    c64 = ctypes.POINTER(ctypes.c_int64)
    cf = ctypes.POINTER(ctypes.c_float)
    cd = ctypes.POINTER(ctypes.c_double)
    ci8 = ctypes.POINTER(ctypes.c_int8)

    g64 = np.empty(len(tr_y), dtype=np.float64)
    h64 = np.empty(len(tr_y), dtype=np.float64)

    def make_obj_lgb(alpha_k: float):
        wz = a.w_zero if alpha_k > 0 else 0.0
        eff = float(has_pos.sum()) + float((has_pos == 0).sum()) * wz
        sc = 1e5 / max(eff, 1.0)
        def _obj(preds, _ds):
            p64 = np.ascontiguousarray(preds, dtype=np.float64)
            lib.split_scroll_kd_f64(
                ctypes.c_int64(nf_tr), co_tr.ctypes.data_as(c64), p64.ctypes.data_as(cd),
                scroll_tr.ctypes.data_as(cf), q_hard.ctypes.data_as(cf), q_soft.ctypes.data_as(cf),
                has_pos.ctypes.data_as(ci8), ctypes.c_double(alpha_k), ctypes.c_double(wz),
                ctypes.c_double(sc), g64.ctypes.data_as(cd), h64.ctypes.data_as(cd), ctypes.c_int(a.threads),
            )
            return g64, h64
        return _obj

    def eval_ho_unbiased(preds, _ds):
        # Exact unbiased counterfactual likelihood on CLONE-48K!
        return "qsm_mle", float(qsm_loss_np(preds.astype(np.float64) + scroll_ho, ho_y, ho_m, ho_m > 0)), False

    # Slice FULL clean columns in-place (frees leaked cols immediately!)
    X_tr_f = np.ascontiguousarray(X_tr[:, full_m])
    X_ho_f = np.ascontiguousarray(X_ho[:, full_m])
    Xv_f = np.ascontiguousarray(Xv[:, full_m])
    Xt_f = np.ascontiguousarray(Xt[:, full_m])
    pop_in_full = pop_m[full_m]
    del X_tr, X_ho, Xv, Xt; malloc_trim()

    # =========================================================================
    # 1. LightGBM Clean Split-Branch Scroll-MLE + Gen-11 KD (Full 412 cols: nl=127 + nl=63)
    # =========================================================================
    print("\n=== [1/5] S1_LGB_v2_CleanScroll_Full (412 clean cols, nl=127 + nl=63) ===", flush=True)
    dtr = lgb.Dataset(X_tr_f, label=tr_y.astype(np.float32), params={"feature_pre_filter": False}, free_raw_data=False)
    dho = lgb.Dataset(X_ho_f, label=ho_y.astype(np.float32), reference=dtr, params={"feature_pre_filter": False}, free_raw_data=False)
    obj_kd = make_obj_lgb(a.alpha_kd)
    lgb_ho = np.zeros(len(ho_y), dtype=np.float64)
    lgb_v = np.zeros(len(vy), dtype=np.float64)
    lgb_t = np.zeros(int(tm.sum()), dtype=np.float64)
    for nl, md, mc, lr, sd in [(127, 10, 250, 0.055, 2901), (63, 8, 250, 0.060, 2902)]:
        ts = time.time()
        bst = lgb.train(
            dict(objective=obj_kd, boosting_type="gbdt", feature_pre_filter=False,
                 num_leaves=nl, max_depth=md, min_data_in_leaf=mc, learning_rate=lr,
                 feature_fraction=0.58, bagging_fraction=0.80, bagging_freq=1,
                 lambda_l2=35.0, max_bin=127, num_threads=a.threads, seed=sd, verbose=-1),
            dtr, num_boost_round=1600, valid_sets=[dho], valid_names=["clone"],
            feval=eval_ho_unbiased, callbacks=[lgb.early_stopping(65, verbose=False), lgb.log_evaluation(200)],
        )
        bi = bst.best_iteration
        ph = fc(bst.predict(X_ho_f, num_iteration=bi), ho_m)
        pv = fc(bst.predict(Xv_f, num_iteration=bi), vm)
        pt = fc(bst.predict(Xt_f, num_iteration=bi), tm)
        np.save(OUT / f"clone48k_S1_LGB_v2_Full_nl{nl}.npy", ph.astype(np.float32))
        np.save(OUT / f"val_S1_LGB_v2_Full_nl{nl}.npy", pv.astype(np.float32))
        np.save(OUT / f"test_S1_LGB_v2_Full_nl{nl}.npy", pt.astype(np.float32))
        lgb_ho += 0.5 * ph; lgb_v += 0.5 * pv; lgb_t += 0.5 * pt
        log_full_audit(f"LGB_v2_Full_nl{nl}(bi={bi})", ph, ho_y, ho_m, scroll_ho, pv, vy, vm, late_v, pos_seen, vst, live_v, time.time() - ts)
    np.save(OUT / "clone48k_S1_LGB_v2_CleanScroll_Full.npy", lgb_ho.astype(np.float32))
    np.save(OUT / "val_S1_LGB_v2_CleanScroll_Full.npy", lgb_v.astype(np.float32))
    np.save(OUT / "test_S1_LGB_v2_CleanScroll_Full.npy", lgb_t.astype(np.float32))
    log_full_audit("LGB_v2_CleanScroll_Full", lgb_ho, ho_y, ho_m, scroll_ho, lgb_v, vy, vm, late_v, pos_seen, vst, live_v, time.time() - t0)

    # =========================================================================
    # 2. Pure-Hard Scroll-MLE LightGBM (alpha_kd=0.0, ZERO teacher inheritance -> 100% orthogonal!)
    # =========================================================================
    print("\n=== [2/5] S1_LGB_v2_PureHardScroll_Full (alpha_kd=0.0, ZERO teacher!) ===", flush=True)
    ts = time.time()
    obj_hard = make_obj_lgb(0.0)
    bst_h = lgb.train(
        dict(objective=obj_hard, boosting_type="gbdt", feature_pre_filter=False,
             num_leaves=95, max_depth=9, min_data_in_leaf=300, learning_rate=0.045,
             feature_fraction=0.55, bagging_fraction=0.80, bagging_freq=1,
             lambda_l2=45.0, max_bin=127, num_threads=a.threads, seed=2911, verbose=-1),
        dtr, num_boost_round=1400, valid_sets=[dho], valid_names=["clone"],
        feval=eval_ho_unbiased, callbacks=[lgb.early_stopping(60, verbose=False), lgb.log_evaluation(200)],
    )
    bih = bst_h.best_iteration
    hh = fc(bst_h.predict(X_ho_f, num_iteration=bih), ho_m)
    hv = fc(bst_h.predict(Xv_f, num_iteration=bih), vm)
    ht = fc(bst_h.predict(Xt_f, num_iteration=bih), tm)
    np.save(OUT / "clone48k_S1_LGB_v2_PureHardScroll_Full.npy", hh.astype(np.float32))
    np.save(OUT / "val_S1_LGB_v2_PureHardScroll_Full.npy", hv.astype(np.float32))
    np.save(OUT / "test_S1_LGB_v2_PureHardScroll_Full.npy", ht.astype(np.float32))
    log_full_audit(f"LGB_v2_HardScroll(bi={bih})", hh, ho_y, ho_m, scroll_ho, hv, vy, vm, late_v, pos_seen, vst, live_v, time.time() - ts)
    del dtr, dho, bst_h; malloc_trim()

    # =========================================================================
    # 3. XGBoost Depth-Wise Clean Split-Branch Scroll-MLE + Gen-11 KD (412 cols)
    # =========================================================================
    if not a.skip_xgb:
        print("\n=== [3/5] S1_XGB_v2_CleanScroll_Full (depth=7, exact split-branch Scroll-MLE!) ===", flush=True)
        ts = time.time()
        g32 = np.empty(len(tr_y), dtype=np.float32)
        h32 = np.empty(len(tr_y), dtype=np.float32)
        def obj_xgb(preds, _d):
            p32 = np.ascontiguousarray(preds, dtype=np.float32)
            lib.split_scroll_kd_f32(
                ctypes.c_int64(nf_tr), co_tr.ctypes.data_as(c64), p32.ctypes.data_as(cf),
                scroll_tr.ctypes.data_as(cf), q_hard.ctypes.data_as(cf), q_soft.ctypes.data_as(cf),
                has_pos.ctypes.data_as(ci8), ctypes.c_float(a.alpha_kd), ctypes.c_float(a.w_zero),
                ctypes.c_float(scale_tr), g32.ctypes.data_as(cf), h32.ctypes.data_as(cf), ctypes.c_int(a.threads),
            )
            return g32, h32
        dtr_x = xgb.QuantileDMatrix(X_tr_f, label=tr_y.astype(np.float32), max_bin=128)
        dho_x = xgb.QuantileDMatrix(X_ho_f, label=ho_y.astype(np.float32), ref=dtr_x, max_bin=128)
        bst_x = xgb.train(
            dict(tree_method="hist", max_depth=7, min_child_weight=150.0, eta=0.055,
                 subsample=0.80, colsample_bytree=0.55, reg_lambda=40.0, max_bin=128,
                 nthread=a.threads, seed=2921, disable_default_eval_metric=1),
            dtr_x, num_boost_round=1500, obj=obj_xgb,
            custom_metric=lambda p, _d: ("qsm_mle", float(qsm_loss_np(p.astype(np.float64) + scroll_ho, ho_y, ho_m, ho_m > 0))),
            evals=[(dho_x, "clone")], early_stopping_rounds=65, verbose_eval=200,
        )
        bix = bst_x.best_iteration + 1
        xh = fc(bst_x.predict(dho_x, iteration_range=(0, bix)), ho_m)
        xv = fc(bst_x.predict(xgb.DMatrix(Xv_f), iteration_range=(0, bix)), vm)
        xt = fc(bst_x.predict(xgb.DMatrix(Xt_f), iteration_range=(0, bix)), tm)
        np.save(OUT / "clone48k_S1_XGB_v2_CleanScroll_Full.npy", xh.astype(np.float32))
        np.save(OUT / "val_S1_XGB_v2_CleanScroll_Full.npy", xv.astype(np.float32))
        np.save(OUT / "test_S1_XGB_v2_CleanScroll_Full.npy", xt.astype(np.float32))
        log_full_audit(f"XGB_v2_Scroll(bi={bix})", xh, ho_y, ho_m, scroll_ho, xv, vy, vm, late_v, pos_seen, vst, live_v, time.time() - ts)
        del dtr_x, dho_x, bst_x, g32, h32; malloc_trim()

    # =========================================================================
    # 4 & 5. TRUE LAG-PROOF PRIVATE-SHIELD POPLIGHT (~296 cols, ZERO leak, Split-Branch Scroll-MLE!)
    # =========================================================================
    print(f"\n=== [4/5] S1_LGB_v2_CleanScroll_TruePop ({int(pop_in_full.sum())} TRUE zero-drift cols!) ===", flush=True)
    X_tr_p = np.ascontiguousarray(X_tr_f[:, pop_in_full])
    del X_tr_f; malloc_trim()
    X_ho_p = np.ascontiguousarray(X_ho_f[:, pop_in_full])
    del X_ho_f; malloc_trim()
    Xv_p = np.ascontiguousarray(Xv_f[:, pop_in_full])
    Xt_p = np.ascontiguousarray(Xt_f[:, pop_in_full])
    del Xv_f, Xt_f; malloc_trim()

    dtr_p = lgb.Dataset(X_tr_p, label=tr_y.astype(np.float32), params={"feature_pre_filter": False}, free_raw_data=False)
    dho_p = lgb.Dataset(X_ho_p, label=ho_y.astype(np.float32), reference=dtr_p, params={"feature_pre_filter": False}, free_raw_data=False)
    lp_ho = np.zeros(len(ho_y), dtype=np.float64)
    lp_v = np.zeros(len(vy), dtype=np.float64)
    lp_t = np.zeros(int(tm.sum()), dtype=np.float64)
    for nl, md, lr, sd in [(127, 10, 0.055, 2941), (63, 8, 0.060, 2942)]:
        ts = time.time()
        bst_p = lgb.train(
            dict(objective=obj_kd, boosting_type="gbdt", feature_pre_filter=False,
                 num_leaves=nl, max_depth=md, min_data_in_leaf=250, learning_rate=lr,
                 feature_fraction=0.62, bagging_fraction=0.80, bagging_freq=1,
                 lambda_l2=35.0, max_bin=127, num_threads=a.threads, seed=sd, verbose=-1),
            dtr_p, num_boost_round=1600, valid_sets=[dho_p], valid_names=["clone"],
            feval=eval_ho_unbiased, callbacks=[lgb.early_stopping(65, verbose=False), lgb.log_evaluation(200)],
        )
        bip = bst_p.best_iteration
        ph = fc(bst_p.predict(X_ho_p, num_iteration=bip), ho_m)
        pv = fc(bst_p.predict(Xv_p, num_iteration=bip), vm)
        pt = fc(bst_p.predict(Xt_p, num_iteration=bip), tm)
        lp_ho += 0.5 * ph; lp_v += 0.5 * pv; lp_t += 0.5 * pt
        log_full_audit(f"LGB_v2_TruePop_nl{nl}({bip})", ph, ho_y, ho_m, scroll_ho, pv, vy, vm, late_v, pos_seen, vst, live_v, time.time() - ts)
    np.save(OUT / "clone48k_S1_LGB_v2_CleanScroll_TruePop.npy", lp_ho.astype(np.float32))
    np.save(OUT / "val_S1_LGB_v2_CleanScroll_TruePop.npy", lp_v.astype(np.float32))
    np.save(OUT / "test_S1_LGB_v2_CleanScroll_TruePop.npy", lp_t.astype(np.float32))
    log_full_audit("LGB_v2_CleanScroll_Pop", lp_ho, ho_y, ho_m, scroll_ho, lp_v, vy, vm, late_v, pos_seen, vst, live_v, time.time() - t0)
    del dtr_p, dho_p; malloc_trim()

    if not a.skip_cb:
        print(f"\n=== [5/5] S1_CB_v2_PureHardScroll_TruePop ({int(pop_in_full.sum())} cols, Oblivious d7, Pure-Hard Exact Scroll-MLE!) ===", flush=True)
        ts = time.time()
        # Use strictly positive feeds with exact baseline=scroll_off -> 100% mathematically exact Scroll-MLE Oblivious Trees!
        pos_f = np.flatnonzero(has_pos > 0)
        cb_f = pos_f[:min(140000, len(pos_f))]
        cb_rows = np.concatenate([np.arange(co_tr[f], co_tr[f + 1], dtype=np.int64) for f in cb_f])
        cb_gid = np.repeat(np.arange(len(cb_f), dtype=np.int32), tr_m[cb_f])
        ho_pos = np.add.reduceat(ho_y.astype(np.float64), np.r_[0, np.cumsum(ho_m[:-1], dtype=np.int64)])
        ho_pf = np.flatnonzero(ho_pos > 0)
        co_ho = np.r_[0, np.cumsum(ho_m, dtype=np.int64)]
        ho_rows = np.concatenate([np.arange(co_ho[f], co_ho[f + 1], dtype=np.int64) for f in ho_pf])
        ho_gid = np.repeat(np.arange(len(ho_pf), dtype=np.int32), ho_m[ho_pf])
        ho_qh = (ho_y[ho_rows].astype(np.float32) / np.repeat(ho_pos[ho_pf], ho_m[ho_pf]).astype(np.float32))

        p_tr_cb = Pool(data=X_tr_p[cb_rows], label=q_hard[cb_rows], group_id=cb_gid, baseline=scroll_tr[cb_rows])
        p_ho_cb = Pool(data=X_ho_p[ho_rows], label=ho_qh, group_id=ho_gid, baseline=scroll_ho[ho_rows].astype(np.float32))
        cbp = CatBoostRanker(
            loss_function="QuerySoftMax", eval_metric="QuerySoftMax",
            iterations=1800, learning_rate=0.060, depth=7, l2_leaf_reg=22.0,
            random_strength=1.0, border_count=128, rsm=0.60,
            thread_count=a.threads, random_seed=2951, verbose=200,
        )
        cbp.fit(p_tr_cb, eval_set=p_ho_cb, early_stopping_rounds=80, use_best_model=True)
        cph = fc(cbp.predict(X_ho_p), ho_m)
        cpv = fc(cbp.predict(Xv_p), vm)
        cpt = fc(cbp.predict(Xt_p), tm)
        np.save(OUT / "clone48k_S1_CB_v2_PureHardScroll_TruePop.npy", cph.astype(np.float32))
        np.save(OUT / "val_S1_CB_v2_PureHardScroll_TruePop.npy", cpv.astype(np.float32))
        np.save(OUT / "test_S1_CB_v2_PureHardScroll_TruePop.npy", cpt.astype(np.float32))
        log_full_audit(f"CB_v2_HardScroll_Pop({cbp.get_best_iteration()})", cph, ho_y, ho_m, scroll_ho, cpv, vy, vm, late_v, pos_seen, vst, live_v, time.time() - ts)

    print(f"\n[DONE Engine 2C CLEAN Split-Branch Scroll-MLE v2 in {(time.time()-t0)/60:.1f}m!]", flush=True)


if __name__ == "__main__":
    main()
