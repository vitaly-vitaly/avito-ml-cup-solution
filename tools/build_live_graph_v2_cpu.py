"""Build & Parity-Audit 28 NEW Multi-Horizon Event-Type LIVE-GRAPH v2 Physics Features (val, test, train_292k).

Reuses the exact 6-shard stratification (`train_292k_shard_f.npy`) of `lg36` so `lg_v2` aligns 1-to-1 with `lg36`!
Audits exact `val -> test_pub -> test_priv` parity AND orthogonal `+sigma` lift strictly above proven `v053a (0.4027047 LB)`!
"""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.audit_and_build_v053 import build_stage1, load_all_assets
from tools.plateau_lib import ld
from tools.train_counter_v11_cavity_gpu import assign_outage_clean_windows

NN = Path("artifacts/nn")
BASE = Path("/data/avito_v049_cpu")
GK = Path("runs/v042/causal_292k_graph_ev")
LG_DIR = BASE / "live_graph"
LIB_PATH = Path(__file__).resolve().parents[1] / "tools/lib_live_graph_v2.so"

LGV2_NAMES = [
    "lg2_imp_f24_rate",
    "lg2_imp_p24_rate",
    "lg2_imp_24h_surge",
    "lg2_imp_min_dt_f_inv",
    "lg2_coret_fut_rate",
    "lg2_coret_past_rate",
    "lg2_h_fut_6h_rate",
    "lg2_h_fut_24h_rate",
    "lg2_h_past_6h_rate",
    "lg2_h_past_24h_rate",
    "lg2_h_6h_surge",
    "lg2_h_24h_surge",
    "lg2_h_fut_dt_decay",
    "lg2_h_min_dt_f_inv",
    "lg2_h_min_dt_p_inv",
    "lg2_h_fut_et1_rate",
    "lg2_h_fut_et2_rate",
    "lg2_h_fut_et3_rate",
    "lg2_h_fut_et4_rate",
    "lg2_h_fut_et56_rate",
    "lg2_h_fut_et78_rate",
    "lg2_h_fut_et910_rate",
    "lg2_h_fut_tx_frac",
    "lg2_cov_fut_6h_rate",
    "lg2_cov_fut_24h_rate",
    "lg2_cov_fut_dt_decay",
    "lg2_cov_fut_txmatch",
    "lg2_cov_fut_k04_rate",
]
assert len(LGV2_NAMES) == 28


def load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(LIB_PATH))
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_i8_p = ctypes.POINTER(ctypes.c_int8)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    lib.compute_live_graph_v2.argtypes = [
        ctypes.c_int32, c_i64_p, c_i64_p, c_i32_p, c_i32_p, c_i32_p, c_i32_p, c_i8_p, c_f32_p, ctypes.c_int,
    ]
    lib.compute_live_graph_v2.restype = None
    return lib


def run_lg_v2(
    lib: ctypes.CDLL,
    m: np.ndarray,
    h: np.ndarray,
    feed_user: np.ndarray,
    feed_ts: np.ndarray,
    cand_item: np.ndarray,
    hist_item: np.ndarray,
    hist_et: np.ndarray,
    n_threads: int = 28,
) -> np.ndarray:
    F = int(len(m))
    co = np.ascontiguousarray(np.r_[0, np.cumsum(m, dtype=np.int64)], dtype=np.int64)
    ho = np.ascontiguousarray(np.r_[0, np.cumsum(h, dtype=np.int64)], dtype=np.int64)
    fu = np.ascontiguousarray(feed_user, dtype=np.int32)
    ts_rel = np.ascontiguousarray((feed_ts.astype(np.int64) - int(feed_ts.min())), dtype=np.int32)
    ci = np.ascontiguousarray(cand_item, dtype=np.int32)
    hi = np.ascontiguousarray(hist_item, dtype=np.int32)
    he = np.ascontiguousarray(hist_et, dtype=np.int8)
    out = np.zeros((int(co[F]), 28), dtype=np.float32)
    lib.compute_live_graph_v2(
        F,
        co.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ho.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        fu.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ts_rel.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ci.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        hi.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        he.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(n_threads),
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=BASE / "live_graph_v2")
    ap.add_argument("--threads", type=int, default=28)
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    lib = load_lib()

    vt = {}
    for sp in ("val", "test"):
        t1 = time.time()
        m_sp = np.load(NN / sp / "m.npy").astype(np.int32)
        h_sp = np.load(NN / sp / "h.npy").astype(np.int32)
        fu_sp = np.load(NN / sp / "user_id.npy").astype(np.int32)
        ts_sp = np.load(NN / sp / "timestamp.npy").astype(np.int64)
        ci_sp = np.load(NN / sp / "item_id.npy").astype(np.int32)
        hi_sp = np.load(NN / sp / "history__item_id.npy").astype(np.int32)
        he_sp = np.load(NN / sp / "history__event_type.npy").astype(np.int8)
        lg2 = run_lg_v2(lib, m_sp, h_sp, fu_sp, ts_sp, ci_sp, hi_sp, he_sp, n_threads=args.threads)
        assert np.isfinite(lg2).all(), f"Non-finite in {sp}_lgv2!"
        np.save(args.out / f"{sp}_lgv2.npy", lg2.astype(np.float32))
        vt[sp] = lg2
        print(f"[LG_v2] {sp:5s}: shape={lg2.shape} nz_f6={(lg2[:,6]>0).mean()*100:.2f}% nz_f24={(lg2[:,7]>0).mean()*100:.2f}% nz_cov_f6={(lg2[:,23]>0).mean()*100:.2f}% ({time.time()-t1:.1f}s)", flush=True)

    # Audit orthogonal +sigma lift strictly above PROVEN v053a (0.4027047 LB, incl. LG_ENS3!) + val/pub/priv parity!
    ctx = load_all_assets(prefer_qsm_gen67=True)
    A = ctx["A"]
    y_v, pub_r = A["y_v"], A["pub_r"]
    cfg53a = json.loads(Path("configs/v053a_prelim_ni1_lg.json").read_text())["pipeline_config"]
    s1_v, _, _, _ = build_stage1(ctx, cfg53a["w_mt"], a_mt=0.85, ftw=0.50)
    sc53a = s1_v + ctx["rv0"][0] + ctx["wcp0"][0] + 0.45 * ctx["live"]["LG_ENS3"][0] + ld("v049_s2_o").astype(np.float64)
    mu_rv = A["mu_rv"]
    cal = minimize(
        lambda w: np.mean(np.logaddexp(0.0, w[0] * sc53a + w[1] * mu_rv + w[2]) - y_v * (w[0] * sc53a + w[1] * mu_rv + w[2])),
        [1.0, 0.5, -3.5], method="BFGS",
    ).x
    p53a = expit(np.clip(cal[0] * sc53a + cal[1] * mu_rv + cal[2], -20.0, 20.0))
    res_y = y_v.astype(np.float64) - p53a
    var_y = p53a * (1.0 - p53a)

    lg_v, lg_t = vt["val"], vt["test"]
    print("\n=== [LG_v2 PARITY & ORTHOGONAL +SIGMA STRICTLY ABOVE v053a (0.4027047 LB, ALREADY HAS LG_ENS3!)] ===", flush=True)
    print(f"  {'Feature':24s} | {'nz_v%':>6s} {'nz_tp%':>6s} {'nz_pr%':>6s} | {'sd_v':>6s} {'sd_tp':>6s} {'sd_pr':>6s} | {'z_v53a':>7s} {'z_nh':>7s}", flush=True)
    nh = ~A["has_v"]
    for j, nm in enumerate(LGV2_NAMES):
        xv, xt = lg_v[:, j].astype(np.float64), lg_t[:, j].astype(np.float64)
        nz_v, nz_tp, nz_pr = (xv != 0).mean() * 100, (xt[pub_r] != 0).mean() * 100, (xt[~pub_r] != 0).mean() * 100
        # Score-test z-stat strictly orthogonal to calibrated v053a!
        xc = xv - xv.mean()
        z_all = float(np.sum(xc * res_y) / np.sqrt(max(float(np.sum(xc * xc * var_y)), 1e-12)))
        xc_nh = xv[nh] - xv[nh].mean()
        z_nh = float(np.sum(xc_nh * res_y[nh]) / np.sqrt(max(float(np.sum(xc_nh * xc_nh * var_y[nh])), 1e-12)))
        sd_v = float(xv[xv != 0].std()) if (xv != 0).any() else 0.0
        sd_tp = float(xt[pub_r & (xt != 0)].std()) if (xt[pub_r] != 0).any() else 0.0
        sd_pr = float(xt[(~pub_r) & (xt != 0)].std()) if (xt[~pub_r] != 0).any() else 0.0
        print(f"  {nm:24s} | {nz_v:6.2f} {nz_tp:6.2f} {nz_pr:6.2f} | {sd_v:6.3f} {sd_tp:6.3f} {sd_pr:6.3f} | {z_all:+7.2f} {z_nh:+7.2f}", flush=True)

    if args.skip_train:
        return

    # Build train_292k aligned to EXACT same train_292k_shard_f.npy as lg36!
    t_tr = time.time()
    feeds = np.load(GK / "feeds_292k.npy").astype(np.int64)
    m_tr = np.load(BASE / "train_292k_m.npy").astype(np.int32)
    co_292 = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]
    shard_f = np.load(LG_DIR / "train_292k_shard_f.npy").astype(np.int32)
    n_shards = int(shard_f.max()) + 1

    m_all = np.load(NN / "train/m.npy", mmap_mode="r")
    h_all = np.load(NN / "train/h.npy", mmap_mode="r")
    co_all = np.r_[0, np.cumsum(np.asarray(m_all, dtype=np.int64))]
    ho_all = np.r_[0, np.cumsum(np.asarray(h_all, dtype=np.int64))]
    fu_tr = np.asarray(np.load(NN / "train/user_id.npy", mmap_mode="r")[feeds], dtype=np.int32)
    ts_tr = np.asarray(np.load(NN / "train/timestamp.npy", mmap_mode="r")[feeds], dtype=np.int64)
    h_tr = np.asarray(h_all[feeds], dtype=np.int32)
    ci_all = np.load(NN / "train/item_id.npy", mmap_mode="r")
    hi_all = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
    he_all = np.load(NN / "train/history__event_type.npy", mmap_mode="r")

    win_f, _ = assign_outage_clean_windows(ts_tr)
    out_tr = np.zeros((int(co_292[-1]), 28), dtype=np.float16)
    for w in (1, 2, 3):
        for sh in range(n_shards):
            t_s = time.time()
            idx_local = np.flatnonzero((win_f == w) & (shard_f == sh))
            if len(idx_local) == 0:
                continue
            orig_f = feeds[idx_local]
            m_s = m_tr[idx_local]
            h_s = h_tr[idx_local]
            ci_s = np.concatenate([ci_all[co_all[f] : co_all[f + 1]] for f in orig_f]).astype(np.int32, copy=False)
            hi_s = np.concatenate([hi_all[ho_all[f] : ho_all[f + 1]] for f in orig_f]).astype(np.int32, copy=False)
            he_s = np.concatenate([he_all[ho_all[f] : ho_all[f + 1]] for f in orig_f]).astype(np.int8, copy=False)
            lg_s = run_lg_v2(lib, m_s, h_s, fu_tr[idx_local], ts_tr[idx_local], ci_s, hi_s, he_s, n_threads=args.threads)
            assert np.isfinite(lg_s).all(), f"Non-finite in win={w} sh={sh}"
            pos = 0
            for i, ml in zip(idx_local, m_s):
                ml_i = int(ml)
                out_tr[co_292[i] : co_292[i + 1]] = lg_s[pos : pos + ml_i].astype(np.float16)
                pos += ml_i
            print(f"  [train win={w} sh={sh+1}/{n_shards}] F={len(idx_local):,} rows={len(lg_s):,} ({time.time()-t_s:.1f}s)", flush=True)
            del ci_s, hi_s, he_s, lg_s
    np.save(args.out / "train_292k_lgv2.npy", out_tr)
    print(f"[LG_v2] Saved train_292k_lgv2.npy {out_tr.shape} float16 in {(time.time()-t_tr):.1f}s (total {(time.time()-t0):.1f}s)", flush=True)


if __name__ == "__main__":
    main()
