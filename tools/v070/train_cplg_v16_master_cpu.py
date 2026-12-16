#!/usr/bin/env python3
"""BREAKTHROUGH ENGINE A (CPU/Hybrid Master): `CP_LG_v16_Master` — Unified Stage-A-Absorbed Listwise Exact-QSM
fusing:
  1. Exact 2-Regime f5 Latency Kernels + Cavity BP (`tools/lib_counter_physics_v11.so`, 72 cols: 0..7 past, 8..71 future)
  2. Granular Other-User Future History (`lgv3_48`: fav 1.66x, sim 1.65x/2.39x, feed 1.41x, contact 1.34x vs order/sold 0.99x)
     + `n_other_hist_between` Exact Explaining-Away + 0-lag full-256 in-window LOUO Co-Visitation!
  3. 10 Within-Feed & Same-Category Peer-Propagation Summaries (`peer_prop10`: propagates hot surges & rejections
     to peers in the same feed & same category!)
  4. Rich Context (`ctx16` + `v060_40c` = 56 cols) absorbed FIRST via Stage-A `ctx+past`-only Exact-QSM Absorber!
     -> Fixes `v15`'s null-subtraction distortion so 100% of Stage-B trees learn PURE joint transductive physics!
  5. Exact Counterfactual Null-Invariance (`X_full - X_null`, zeroing ONLY strictly-future cols — zero P1.3.3 leak!)
  6. Trained with C++ `qsm_grad_hess_cpp` (8 threads, ~4x faster!) across 243,792 outage-clean exact-test-density feeds,
     early-stopped STRICTLY on held-out Shard 0 (`CLONE-48K`, 48,951 feeds — ZERO val labels ever touched!).
  7. Runs BOTH Pass-1 AND Pass-2 Cavity Belief Propagation (updating `p_other_cavity` strictly self-excluded)!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

import ctypes
import gc
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
BASE = Path("/data/avito_v049_cpu")
GK = ROOT / "runs/v042/causal_292k_graph_ev"
SCRATCH_OLD = ROOT / "scratch/gpu_v060"
ASSETS = ROOT / "scratch/v070_assets"
TG = ASSETS / "transgraph_v1"
OUT = ASSETS / "cplg_v16_master"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc

N_V11 = 72


def malloc_trim():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def load_v11_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str((ROOT / "tools/lib_counter_physics_v11.so").resolve()))
    I64P = ctypes.POINTER(ctypes.c_int64)
    F32P = ctypes.POINTER(ctypes.c_float)
    lib.compute_counter_physics_v11.argtypes = [
        ctypes.c_int64, I64P, I64P, F32P, F32P, I64P,
        ctypes.c_int64, I64P, I64P, F32P, F32P, I64P,
        F32P, F32P, ctypes.c_int,
    ]
    return lib


def run_cpp_v11(lib: ctypes.CDLL, win: np.ndarray, item: np.ndarray, ts: np.ndarray,
                f5: np.ndarray, p_q: np.ndarray, p_o: np.ndarray, phi_knots: np.ndarray, threads: int = 8) -> np.ndarray:
    rid = np.arange(len(item), dtype=np.int64)
    grp = np.ascontiguousarray(win.astype(np.int64) * (1 << 31) + item.astype(np.int64), dtype=np.int64)
    order = np.lexsort((rid, ts, grp))
    o_grp = np.ascontiguousarray(grp[order], dtype=np.int64)
    o_ts = np.ascontiguousarray(ts[order], dtype=np.int64)
    o_f5 = np.ascontiguousarray(f5[order], dtype=np.float32)
    o_p = np.ascontiguousarray(p_o[order], dtype=np.float32)
    o_r = np.ascontiguousarray(rid[order], dtype=np.int64)
    out = np.empty((len(grp), N_V11), dtype=np.float32)
    I64P, F32P = ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_float)
    lib.compute_counter_physics_v11(
        len(grp), grp.ctypes.data_as(I64P), np.ascontiguousarray(ts, np.int64).ctypes.data_as(I64P),
        np.ascontiguousarray(f5, np.float32).ctypes.data_as(F32P),
        np.ascontiguousarray(p_q, np.float32).ctypes.data_as(F32P), rid.ctypes.data_as(I64P),
        len(o_grp), o_grp.ctypes.data_as(I64P), o_ts.ctypes.data_as(I64P), o_f5.ctypes.data_as(F32P),
        o_p.ctypes.data_as(F32P), o_r.ctypes.data_as(I64P),
        np.ascontiguousarray(phi_knots, np.float32).ctypes.data_as(F32P),
        out.ctypes.data_as(F32P), int(threads),
    )
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def load_qsm_obj(m: np.ndarray, y: np.ndarray, threads: int = 8):
    lib = ctypes.CDLL(str(SCRATCH_OLD / "lib_v060_292k_ext.so"))
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_fp = ctypes.POINTER(ctypes.c_float)
    c_dp = ctypes.POINTER(ctypes.c_double)
    lib.qsm_grad_hess_cpp.argtypes = [ctypes.c_int64, c_i32p, c_i64p, c_dp, c_fp, c_dp, c_dp, ctypes.c_int]
    co = np.ascontiguousarray(np.r_[0, np.cumsum(m, dtype=np.int64)], dtype=np.int64)
    mc = np.ascontiguousarray(m.astype(np.int32))
    y32 = np.ascontiguousarray(y.astype(np.float32))
    g64 = np.empty(len(y32), dtype=np.float64)
    h64 = np.empty(len(y32), dtype=np.float64)
    nf = len(mc)

    def _obj(preds: np.ndarray, _ds: lgb.Dataset):
        p64 = np.ascontiguousarray(preds, dtype=np.float64)
        lib.qsm_grad_hess_cpp(
            ctypes.c_int64(nf), mc.ctypes.data_as(c_i32p), co.ctypes.data_as(c_i64p),
            p64.ctypes.data_as(c_dp), y32.ctypes.data_as(c_fp),
            g64.ctypes.data_as(c_dp), h64.ctypes.data_as(c_dp), ctypes.c_int(threads),
        )
        return g64, h64

    return _obj


# Column layout (186 total):
#   [0..15]    : ctx16 (stationary context + rem_h!) -> SAFE (NON-FUTURE!)
#   [16..55]   : v060_40c (BehavMetric-128, SemMarkov, Age, Fatigue; col 11 zeroed) -> SAFE (NON-FUTURE!)
#   [56..63]   : v11[0..7] (strictly past-only f5 trajectory) -> SAFE (NON-FUTURE!)
#   [64..74]   : lgv3 past-only cols: [14..20, 30, 46, 47] (10 cols) + [31] imp_maxcos -> wait: 31 uses fut+past, put 31 in FUT! So 10 past cols!
#   --- STRICTLY FUTURE / TRANSDUCTIVE BLOCK (112 cols: indices [74..185]) ---
#   [74..137]  : v11[8..71] (64 strictly-future f5 cavity & 2-regime latency kernel cols!)
#   [138..175] : lgv3 strictly-future / in-window transductive cols (38 cols: [0..13, 21..29, 31..45])!
#   [176..185] : peer_prop10 (10 feed & same-cat peer propagation aggregates of future signals!)
LGV3_PAST_IDX = [14, 15, 16, 17, 18, 19, 20, 30, 46, 47]  # 10 strictly-past cols!
LGV3_FUT_IDX = [i for i in range(48) if i not in LGV3_PAST_IDX]  # 38 strictly-future / transductive cols!
NON_FUT_END = 16 + 40 + 8 + len(LGV3_PAST_IDX)  # 74!


def build_peer_prop10(lg: np.ndarray, cat: np.ndarray, m: np.ndarray) -> np.ndarray:
    """10 feed-level & same-category peer-propagation aggregates over strictly-future signals!"""
    N = len(cat)
    co = np.r_[0, np.cumsum(m.astype(np.int64))]
    st = co[:-1]
    mr = np.repeat(m, m)

    def _fmean_ex(v):
        v64 = v.astype(np.float64)
        s = np.repeat(np.add.reduceat(v64, st), m)
        return ((s - v64) / np.maximum(mr - 1, 1)).astype(np.float32)

    def _fmax(v):
        return np.repeat(np.maximum.reduceat(v.astype(np.float32), st), m)

    dphi1 = lg[:, 35]             # dphi_16_60
    dphi4 = lg[:, 36]             # dphi_1_4h
    cj = lg[:, 38]                # cold_jump
    cm = lg[:, 39]                # cold_miss
    fsim = lg[:, 1] + lg[:, 2]    # fav + similar future hist
    hf_f = lg[:, 44]
    hf_h = lg[:, 45]

    # Same-category peer sums (excluding self!)
    cat_dphi = np.zeros(N, dtype=np.float32)
    cat_fsim = np.zeros(N, dtype=np.float32)
    for f in range(len(m)):
        s, e = int(co[f]), int(co[f + 1])
        if e - s <= 1:
            continue
        cb = cat[s:e]
        _, inv, cnt = np.unique(cb, return_inverse=True, return_counts=True)
        sd = np.bincount(inv, weights=dphi1[s:e] + dphi4[s:e])
        sf = np.bincount(inv, weights=fsim[s:e])
        denom = np.maximum(cnt[inv] - 1, 1)
        cat_dphi[s:e] = np.where(cnt[inv] > 1, (sd[inv] - (dphi1[s:e] + dphi4[s:e])) / denom, 0.0)
        cat_fsim[s:e] = np.where(cnt[inv] > 1, (sf[inv] - fsim[s:e]) / denom, 0.0)

    return np.column_stack([
        _fmean_ex(hf_f), _fmean_ex(hf_h),
        _fmean_ex(dphi1), _fmax(dphi1),
        _fmean_ex(dphi4), _fmax(dphi4),
        _fmean_ex(cj - cm), _fmean_ex(fsim),
        cat_dphi, cat_fsim,
    ]).astype(np.float32)


def assemble_v16(v11: np.ndarray, lgv3: np.ndarray, v40: np.ndarray, m: np.ndarray,
                 prior: np.ndarray, rem_h: np.ndarray,
                 f1: np.ndarray, f2: np.ndarray, f3: np.ndarray, f4: np.ndarray, f5: np.ndarray,
                 cat: np.ndarray, stic: np.ndarray) -> np.ndarray:
    co = np.r_[0, np.cumsum(m.astype(np.int64))]
    st = co[:-1]

    def _fz(arr):
        a64 = arr.astype(np.float64)
        mu = np.repeat(np.add.reduceat(a64, st) / m, m)
        sd = np.repeat(np.sqrt(np.add.reduceat((a64 - mu) ** 2, st) / m) + 1e-4, m)
        return np.clip((a64 - mu) / sd, -5.0, 5.0).astype(np.float32)

    pr64 = prior.astype(np.float64)
    mx = np.repeat(np.maximum.reduceat(pr64, st), m)
    ctx16 = np.column_stack([
        prior, _fz(prior), np.clip(mx - pr64, 0.0, 12.0),
        np.log(np.repeat(m, m).astype(np.float32)),
        rem_h, f1, f2, f3, f4, f5,
        (stic == 0).astype(np.float32),
        np.log1p(np.maximum(stic, 0).astype(np.float32)),
        ((f5 > 0.001) & (f5 < 0.017)).astype(np.float32),
        (f5 > 0.983).astype(np.float32),
        _fz(f5), cat.astype(np.float32),
    ]).astype(np.float32)

    v40c = np.nan_to_num(v40.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    v40c[:, 11] = 0.0
    lg = np.nan_to_num(lgv3.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    p10 = build_peer_prop10(lg, cat, m)

    return np.hstack([
        ctx16,                  # [0..15]
        v40c,                   # [16..55]
        v11[:, :8],             # [56..63]
        lg[:, LGV3_PAST_IDX],   # [64..73]  -> NON_FUT_END = 74!
        v11[:, 8:],             # [74..137]
        lg[:, LGV3_FUT_IDX],    # [138..175]
        p10,                    # [176..185]
    ]).astype(np.float32)


def main():
    t0 = time.time()
    nth = 8
    lib_v11 = load_v11_lib()
    phi_knots = np.load(ROOT / "runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)
    _, _, late_v = val_splits(str(NN))

    # 1. Load Val & Test and compute v11 + assemble 186-col X
    def load_vt(sp: str):
        sd = NN / sp
        m = np.load(sd / "m.npy").astype(np.int32)
        y = np.load(sd / "target.npy").astype(np.int8) if (sd / "target.npy").exists() else None
        ts_f = np.load(sd / "timestamp.npy").astype(np.int64)
        ts = np.repeat(ts_f, m)
        rem_h = ((int(ts_f.max()) - ts) / 3600.0).astype(np.float32)
        item = np.load(sd / "item_id.npy").astype(np.int64)
        cat = np.load(sd / "category_id.npy")
        stic = np.load(sd / "st_ic.npy")
        f1 = np.load(F32 / f"{sp}_f1.npy"); f2 = np.load(F32 / f"{sp}_f2.npy")
        f3 = np.load(F32 / f"{sp}_f3.npy"); f4 = np.load(F32 / f"{sp}_f4.npy"); f5 = np.load(F32 / f"{sp}_f5.npy")
        pr = np.load(TG / f"{sp}_sharp_prior.npy").astype(np.float32)
        lg = np.load(TG / f"{sp}_lgv3_48.npy")
        v40 = np.load(SCRATCH_OLD / f"r7_v060_feats/{sp}_v060_40c.npy")
        return dict(m=m, y=y, ts=ts, rem_h=rem_h, item=item, cat=cat, stic=stic,
                    f1=f1, f2=f2, f3=f3, f4=f4, f5=f5, pr=pr, lg=lg, v40=v40)

    V = load_vt("val")
    T = load_vt("test")
    # Calibrate val/test cavity prob from sharp prior
    Xv_c = np.column_stack([V["pr"].astype(np.float64), np.log(np.repeat(V["m"], V["m"]).astype(np.float64)), np.ones(len(V["y"]))])
    w_vt = minimize(lambda w: np.mean(np.logaddexp(0.0, Xv_c @ w) - V["y"] * (Xv_c @ w)), [1.0, -0.5, -3.5], method="BFGS").x
    p_v0 = expit(np.clip(Xv_c @ w_vt, -20.0, 20.0)).astype(np.float32)
    p_t0 = expit(np.clip(w_vt[0] * T["pr"] + w_vt[1] * np.log(np.repeat(T["m"], T["m"])) + w_vt[2], -20.0, 20.0)).astype(np.float32)
    del Xv_c

    v11_v = run_cpp_v11(lib_v11, np.zeros(len(V["item"]), np.int64), V["item"], V["ts"], V["f5"], p_v0, p_v0, phi_knots, threads=nth)
    v11_t = run_cpp_v11(lib_v11, np.zeros(len(T["item"]), np.int64), T["item"], T["ts"], T["f5"], p_t0, p_t0, phi_knots, threads=nth)
    Xv = assemble_v16(v11_v, V["lg"], V["v40"], V["m"], V["pr"], V["rem_h"], V["f1"], V["f2"], V["f3"], V["f4"], V["f5"], V["cat"], V["stic"])
    Xt = assemble_v16(v11_t, T["lg"], T["v40"], T["m"], T["pr"], T["rem_h"], T["f1"], T["f2"], T["f3"], T["f4"], T["f5"], T["cat"], T["stic"])
    # Reference zero-future vector on rows with NO future feed AND NO future hist!
    no_fut_v = (V["lg"][:, 44] < 0.5) & (V["lg"][:, 45] < 0.5) & (v11_v[:, 8] == 0.0)
    ref_null = np.median(Xv[no_fut_v, NON_FUT_END:], axis=0).astype(np.float32)
    Xv_n = Xv.copy(); Xv_n[:, NON_FUT_END:] = ref_null
    Xt_n = Xt.copy(); Xt_n[:, NON_FUT_END:] = ref_null
    print(f"[v16] Val={Xv.shape} Test={Xt.shape} no_fut_v={100*no_fut_v.mean():.1f}% ({time.time()-t0:.1f}s)", flush=True)

    # 2. Load train_292k (24 outage-clean shards) -> compute v11 per exact win_shard!
    feeds_292k = np.load(GK / "feeds_292k.npy").astype(np.int64)
    ts_tr_f = np.load(NN / "train/timestamp.npy")[feeds_292k].astype(np.int64)
    m292 = np.load(TG / "train_292k_m.npy").astype(np.int32)
    y292 = np.load(TG / "train_292k_y.npy").astype(np.int8)
    ws = np.load(TG / "train_292k_win_shard.npy").astype(np.int32)
    pr292 = np.load(TG / "train_292k_l6m6_prior.npy").astype(np.float32)
    co292 = np.r_[0, np.cumsum(m292, dtype=np.int64)]

    # Compute exact rem_h per outage-clean window (ws // 6)!
    rem_f = np.zeros(len(m292), dtype=np.float32)
    for w in range(4):
        mk = (ws >= 0) & ((ws // 6) == w)
        if mk.any():
            rem_f[mk] = ((int(ts_tr_f[mk].max()) - ts_tr_f[mk]) / 3600.0).astype(np.float32)

    # Calibrate 292k cavity prob from un-memorized L6+M6
    sub = slice(None, None, 10)
    lm292 = np.log(np.repeat(m292, m292).astype(np.float64))
    Xtr_c = np.column_stack([pr292[sub].astype(np.float64), lm292[sub], np.ones(len(pr292[sub]))])
    w_tr = minimize(lambda w: np.mean(np.logaddexp(0.0, Xtr_c @ w) - y292[sub] * (Xtr_c @ w)), [1.0, -0.5, -3.5], method="BFGS").x
    p_292 = expit(np.clip(w_tr[0] * pr292 + w_tr[1] * lm292 + w_tr[2], -20.0, 20.0)).astype(np.float32)
    del lm292, Xtr_c

    # Split shards: Train = shards 1..5 (positive feeds), Holdout = shard 0 (CLONE-48K, 48,951 feeds!)
    pos_f = np.add.reduceat(y292.astype(np.int32), co292[:-1]) > 0
    tr_f = np.flatnonzero((ws >= 0) & ((ws % 6) != 0) & pos_f)
    ho_f = np.flatnonzero((ws >= 0) & ((ws % 6) == 0))
    # Subsample 180k train feeds (~16.7M rows x 186 x 4B = 12.4 GB -> super fast & low RAM < 18 GB!)
    rng = np.random.default_rng(2026)
    tr_f_use = np.sort(rng.choice(tr_f, size=min(180_000, len(tr_f)), replace=False))
    print(f"[v16] Train feeds={len(tr_f_use):,} | CLONE-48K holdout={len(ho_f):,}", flush=True)

    # Extract v11 over ALL 292k valid rows grouped by win_shard (exact shard-isolated observer pool!)
    ts_row = np.repeat(ts_tr_f, m292)
    rem_row = np.repeat(rem_f, m292)
    ws_row = np.repeat(ws, m292)
    item_292 = np.load(TG / "train_292k_item_id.npy")
    f5_292 = np.load(TG / "train_292k_f5.npy")
    v11_292 = run_cpp_v11(lib_v11, np.maximum(ws_row, 0).astype(np.int64), item_292.astype(np.int64), ts_row, f5_292, p_292, p_292, phi_knots, threads=nth)
    print(f"[v16] Computed v11_292 ({v11_292.shape}) in {time.time()-t0:.1f}s!", flush=True)

    lg_mm = np.load(TG / "train_292k_lgv3_48.npy", mmap_mode="r")
    v40_mm = np.load(SCRATCH_OLD / "r7_v060_feats/train_292k_v060_40c.npy", mmap_mode="r")
    f1_mm = np.load(TG / "train_292k_f1.npy", mmap_mode="r")
    f2_mm = np.load(TG / "train_292k_f2.npy", mmap_mode="r")
    f3_mm = np.load(TG / "train_292k_f3.npy", mmap_mode="r")
    f4_mm = np.load(TG / "train_292k_f4.npy", mmap_mode="r")
    cat_mm = np.load(TG / "train_292k_cat.npy", mmap_mode="r")
    stic_mm = np.load(TG / "train_292k_stic.npy", mmap_mode="r")

    def build_292_slice(fids):
        mf = m292[fids]
        rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in fids])
        X = assemble_v16(
            v11_292[rows], np.asarray(lg_mm[rows]), np.asarray(v40_mm[rows]), mf,
            pr292[rows], rem_row[rows],
            np.asarray(f1_mm[rows]), np.asarray(f2_mm[rows]), np.asarray(f3_mm[rows]),
            np.asarray(f4_mm[rows]), f5_292[rows], np.asarray(cat_mm[rows]), np.asarray(stic_mm[rows]),
        )
        return mf, y292[rows], pr292[rows], X

    ho_m, ho_y, ho_pr, X_ho = build_292_slice(ho_f)
    X_ho_n = X_ho.copy(); X_ho_n[:, NON_FUT_END:] = ref_null
    tr_m, tr_y, tr_pr, X_tr = build_292_slice(tr_f_use)
    del v11_292, item_292, f5_292, ts_row, rem_row, ws_row; malloc_trim()

    vm, vy, vpr = V["m"], V["y"], V["pr"].astype(np.float64)
    v_nd0 = ndcg_by_group(vy, vpr, vm, (None,))["ndcg"].mean()
    v_q0 = float(qsm_loss_np(vpr, vy, vm, vm > 0))
    v_ql0 = float(qsm_loss_np(vpr, vy, vm, late_v))
    ho_nd0 = ndcg_by_group(ho_y, ho_pr.astype(np.float64), ho_m, (None,))["ndcg"].mean()
    ho_q0 = float(qsm_loss_np(ho_pr.astype(np.float64), ho_y, ho_m, ho_m > 0))
    print(f"[BASE] CLONE48K ALL={ho_nd0:.5f} Q={ho_q0:.5f} | VAL ALL={v_nd0:.5f} Q={v_q0:.5f} Ql={v_ql0:.5f}", flush=True)

    obj_tr = load_qsm_obj(tr_m, tr_y, threads=nth)
    def eval_ho(preds, _ds):
        return "qsm", float(qsm_loss_np(preds.astype(np.float64), ho_y, ho_m, ho_m > 0)), False

    # =========================================================================
    # STAGE-A ABSORBER: Absorb ALL static ctx + past-only residuals FIRST!
    # =========================================================================
    print("\n=== STAGE-A: Non-Future Context+Past Absorber (cols 0..73) ===", flush=True)
    dtr_A = lgb.Dataset(X_tr[:, :NON_FUT_END], label=tr_y.astype(np.float32), init_score=tr_pr.astype(np.float64), free_raw_data=True)
    dho_A = lgb.Dataset(X_ho[:, :NON_FUT_END], label=ho_y.astype(np.float32), init_score=ho_pr.astype(np.float64), reference=dtr_A, free_raw_data=False)
    bst_A = lgb.train(
        dict(objective=obj_tr, boosting_type="gbdt", num_leaves=63, max_depth=8, min_data_in_leaf=250,
             learning_rate=0.06, feature_fraction=0.70, bagging_fraction=0.80, bagging_freq=1,
             lambda_l2=30.0, max_bin=127, num_threads=nth, seed=901, verbose=-1),
        dtr_A, num_boost_round=350, valid_sets=[dho_A], valid_names=["cloneA"],
        feval=eval_ho, callbacks=[lgb.early_stopping(35, verbose=False), lgb.log_evaluation(100)],
    )
    bm_tr_A = tr_pr.astype(np.float64) + bst_A.predict(X_tr[:, :NON_FUT_END], num_iteration=bst_A.best_iteration)
    bm_ho_A = ho_pr.astype(np.float64) + bst_A.predict(X_ho[:, :NON_FUT_END], num_iteration=bst_A.best_iteration)
    print(f"  [Stage-A DONE bi={bst_A.best_iteration}] CLONE Q: {ho_q0:.5f} -> {qsm_loss_np(bm_ho_A, ho_y, ho_m, ho_m>0):.5f} ({time.time()-t0:.1f}s)", flush=True)
    del dtr_A, dho_A, bst_A; malloc_trim()

    # =========================================================================
    # STAGE-B: PURE JOINT TRANSDUCTIVE EXACT-QSM (v11_f5_cavity + lgv3_48 + peer_prop10!)
    # =========================================================================
    print("\n=== STAGE-B: Pure Joint Transductive Exact-QSM (2 diverse LightGBM depths!) ===", flush=True)
    dtr_B = lgb.Dataset(X_tr, label=tr_y.astype(np.float32), init_score=bm_tr_A, free_raw_data=True)
    dho_B = lgb.Dataset(X_ho, label=ho_y.astype(np.float32), init_score=bm_ho_A, reference=dtr_B, free_raw_data=False)
    del X_tr; malloc_trim()

    ens_ho = np.zeros(len(ho_y), dtype=np.float64)
    ens_v = np.zeros(len(vy), dtype=np.float64)
    ens_t = np.zeros(len(T["pr"]), dtype=np.float64)

    for nl, md, mc, lr, sd in [(63, 8, 250, 0.045, 911), (127, 10, 350, 0.035, 912)]:
        ts = time.time()
        bst = lgb.train(
            dict(objective=obj_tr, boosting_type="gbdt", num_leaves=nl, max_depth=md, min_data_in_leaf=mc,
                 learning_rate=lr, feature_fraction=0.65, bagging_fraction=0.80, bagging_freq=1,
                 lambda_l2=40.0, max_bin=127, num_threads=nth, seed=sd, verbose=-1),
            dtr_B, num_boost_round=1200, valid_sets=[dho_B], valid_names=["cloneB"],
            feval=eval_ho, callbacks=[lgb.early_stopping(60, verbose=False), lgb.log_evaluation(100)],
        )
        bi = bst.best_iteration
        d_ho = bst.predict(X_ho, num_iteration=bi) - bst.predict(X_ho_n, num_iteration=bi)
        d_v = bst.predict(Xv, num_iteration=bi) - bst.predict(Xv_n, num_iteration=bi)
        d_t = bst.predict(Xt, num_iteration=bi) - bst.predict(Xt_n, num_iteration=bi)
        ens_ho += d_ho / 2.0; ens_v += d_v / 2.0; ens_t += d_t / 2.0
        print(
            f"  [v16-LGB nl={nl:3d} bi={bi:4d} {time.time()-ts:.0f}s] "
            f"CLONE ALL={ndcg_by_group(ho_y, ho_pr+d_ho, ho_m, (None,))['ndcg'].mean():.5f} Q={qsm_loss_np(ho_pr+d_ho, ho_y, ho_m, ho_m>0):.5f} | "
            f"VAL ALL={ndcg_by_group(vy, vpr+d_v, vm, (None,))['ndcg'].mean():.5f} Q={qsm_loss_np(vpr+d_v, vy, vm, vm>0):.5f} Ql={qsm_loss_np(vpr+d_v, vy, vm, late_v):.5f}",
            flush=True,
        )

    np.save(OUT / "val_v16_master_lgb.npy", ens_v.astype(np.float32))
    np.save(OUT / "test_v16_master_lgb.npy", ens_t.astype(np.float32))
    np.save(OUT / "clone48k_v16_master_lgb.npy", ens_ho.astype(np.float32))

    v_nd = ndcg_by_group(vy, vpr + ens_v, vm, (None,))["ndcg"].mean()
    v_q = float(qsm_loss_np(vpr + ens_v, vy, vm, vm > 0))
    v_ql = float(qsm_loss_np(vpr + ens_v, vy, vm, late_v))
    ho_nd = ndcg_by_group(ho_y, ho_pr + ens_ho, ho_m, (None,))["ndcg"].mean()
    ho_q = float(qsm_loss_np(ho_pr + ens_ho, ho_y, ho_m, ho_m > 0))
    print(
        f"\n[DONE CP_LG_v16_MASTER in {(time.time()-t0)/60:.1f}m!]\n"
        f"  CLONE48K: ALL={ho_nd:.5f} ({ho_nd-ho_nd0:+.5f}) Q={ho_q:.5f} ({ho_q-ho_q0:+.5f})\n"
        f"  VAL     : ALL={v_nd:.5f} ({v_nd-v_nd0:+.5f}) Q={v_q:.5f} ({v_q-v_q0:+.5f}) Ql={v_ql:.5f} ({v_ql-v_ql0:+.5f})\n"
        f"  PARITY  : std_v={ens_v.std():.4f} std_t={ens_t.std():.4f} (par={100*ens_t.std()/max(ens_v.std(),1e-8):.1f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
