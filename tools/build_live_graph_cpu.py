"""Build & Parity-Audit 36 Real-Time In-Window LIVE-GRAPH Physics Features (train_292k, val, test).

Zero val-label leakage, strictly Leave-One-User-Out, bounded +/-72h local horizon,
rate-normalized per 10k local window feeds, and deduplicated per-feed history CSR.
train_292k outage-clean windows (win 1, 2, 3) are split into 6 stratified shards
(~6,900 feeds/day per shard) matching val (7,210/active-day) and test (7,151/day)!
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.audit_v045_muon_fusion import load_v044a_assets
from tools.audit_v046c_waveA import load_cp_pair
from tools.audit_v047_gen3 import load_mt_with_swa
from tools.audit_v047b_gate import D45, NN, combine_mt_fzsd, load_resid_parts
from tools.make_sub_v043 import cv_user_qsm, fc
from tools.train_counter_v11_cavity_gpu import assign_outage_clean_windows

BASE = Path("/data/avito_v049_cpu")
GK = Path("runs/v042/causal_292k_graph_ev")
LIB_PATH = Path(__file__).resolve().parents[1] / "tools/lib_live_graph_physics.so"

LG36_NAMES = [
    # Group A: Real-Time Taste-Twin Co-Retrieval (0..10)
    "lg_imp_rate",
    "lg_imp_ucos_m",
    "lg_imp_ucos_sh",
    "lg_imp_ucos_max",
    "lg_imp_tw55_rate",
    "lg_imp_tw65_rate",
    "lg_imp_hcos_max",
    "lg_imp_hcos_m",
    "lg_imp_s1_m",
    "lg_imp_s1_tw",
    "lg_imp_s1_diff",
    # Group B: Cross-User Real-Time & Future-History Counter-Physics (11..23)
    "lg_h_all_rate",
    "lg_h_past_rate",
    "lg_h_fut_rate",
    "lg_h_fut_k04_rate",
    "lg_h_fut_k515_rate",
    "lg_h_fut_es1_rate",
    "lg_h_fut_tx_rate",
    "lg_h_min_k_fut_inv",
    "lg_h_min_k_past_inv",
    "lg_h_fut_past_surge",
    "lg_h_ucos_m",
    "lg_h_ucos_max",
    "lg_h_hcos_max",
    # Group C: Real-Time Distance-Weighted Co-Visitation & Co-Retrieval (24..31)
    "lg_cov_cnt_rate",
    "lg_cov_invd_rate",
    "lg_cov_fut_rate",
    "lg_cov_past_rate",
    "lg_cov_min_d_inv",
    "lg_cov_tx_rate",
    "lg_cov_max_ucos",
    "lg_coret_rate",
    # Group A/B+ Taste-Twin x Future-History & Scale-Invariant Fractions (32..35)
    "lg_h_fut_twin_rate",
    "lg_h_past_twin_rate",
    "lg_h_fut_ucos_m",
    "lg_imp_twin_frac",
]
assert len(LG36_NAMES) == 36


def load_live_graph_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(LIB_PATH))
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_i8_p = ctypes.POINTER(ctypes.c_int8)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    lib.compute_live_graph_36.argtypes = [
        ctypes.c_int32,
        c_i64_p,
        c_i64_p,
        c_i32_p,
        c_i32_p,
        c_f32_p,
        c_f32_p,
        c_i32_p,
        c_f32_p,
        c_i32_p,
        c_i8_p,
        c_i8_p,
        c_f32_p,
        ctypes.c_int,
    ]
    lib.compute_live_graph_36.restype = None
    return lib


def run_live_graph_36(
    lib: ctypes.CDLL,
    m: np.ndarray,
    h: np.ndarray,
    feed_user: np.ndarray,
    feed_ts: np.ndarray,
    user_unit: np.ndarray,
    hdec_unit: np.ndarray,
    cand_item: np.ndarray,
    cand_s1: np.ndarray,
    hist_item: np.ndarray,
    hist_et: np.ndarray,
    hist_es: np.ndarray,
    n_threads: int = 28,
) -> np.ndarray:
    F = int(len(m))
    co = np.ascontiguousarray(np.r_[0, np.cumsum(m, dtype=np.int64)], dtype=np.int64)
    ho = np.ascontiguousarray(np.r_[0, np.cumsum(h, dtype=np.int64)], dtype=np.int64)
    fu = np.ascontiguousarray(feed_user, dtype=np.int32)
    ts_rel = np.ascontiguousarray((feed_ts.astype(np.int64) - int(feed_ts.min())), dtype=np.int32)
    uu = np.ascontiguousarray(user_unit, dtype=np.float32)
    hu = np.ascontiguousarray(hdec_unit, dtype=np.float32)
    ci = np.ascontiguousarray(cand_item, dtype=np.int32)
    cs = np.ascontiguousarray(cand_s1, dtype=np.float32)
    hi = np.ascontiguousarray(hist_item, dtype=np.int32)
    he = np.ascontiguousarray(hist_et, dtype=np.int8)
    hs = np.ascontiguousarray(hist_es, dtype=np.int8)
    out = np.zeros((int(co[F]), 36), dtype=np.float32)
    lib.compute_live_graph_36(
        F,
        co.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ho.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        fu.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ts_rel.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        uu.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        hu.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ci.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        cs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        hi.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        he.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        hs.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(n_threads),
    )
    return out


def unit_norm_rows(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    nrm = np.linalg.norm(a, axis=1, keepdims=True)
    return np.where(nrm > 1e-6, a / np.maximum(nrm, 1e-6), 0.0).astype(np.float32)


def build_zero_val_leak_s1_vt(m_v: np.ndarray, m_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Strictly train-only MT_tr ensemble (ZERO FT = ZERO val labels!), feed-centered & std=1.0."""
    w49 = json.loads(Path("configs/v049_10mt_edge_pfdclean.json").read_text())["weights"]
    sv = np.zeros(int(m_v.sum()), dtype=np.float64)
    st = np.zeros(int(m_t.sum()), dtype=np.float64)
    wsum = 0.0
    for k, w in w49.items():
        if w <= 0:
            continue
        p = D45 / k
        tv = fc(np.load(p / "val_scores.npy").astype(np.float64), m_v)
        tt = fc(np.load(p / "test_scores.npy").astype(np.float64), m_t)
        sd = float(tv.std()) + 1e-8
        sv += w * (tv / sd)
        st += w * (tt / sd)
        wsum += w
    sv = fc(sv / wsum, m_v)
    st = fc(st / wsum, m_t)
    g_sd = float(sv.std()) + 1e-8
    return (sv / g_sd).astype(np.float32), (st / g_sd).astype(np.float32)


def build_train_292k_s1(m_tr: np.ndarray) -> np.ndarray:
    """Un-memorized modern sharp Stage-1 prior on train_292k (MR3 + DIR2), feed-centered & std=1.0."""
    nd = BASE / "neural_292k"
    s1 = fc(np.load(nd / "train_292k_MR3.npy").astype(np.float64), m_tr)
    s2 = fc(np.load(nd / "train_292k_DIR2.npy").astype(np.float64), m_tr)
    s = fc(0.55 * (s1 / (float(s1.std()) + 1e-8)) + 0.45 * (s2 / (float(s2.std()) + 1e-8)), m_tr)
    return (s / (float(s.std()) + 1e-8)).astype(np.float32)


def compute_v049_val_prob(m_v: np.ndarray, m_t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct exact v049 val calibrated probability p49 for residual lift auditing."""
    A = load_v044a_assets()
    y_v, pub_r, has_v, has_t, fr_v, fr_t = A["y_v"], A["pub_r"], A["has_v"], A["has_t"], A["fr_v"], A["fr_t"]
    w49 = json.loads(Path("configs/v049_10mt_edge_pfdclean.json").read_text())["weights"]
    M = {k: load_mt_with_swa(k, m_v, m_t, swa_w=0.0) for k in w49 if w49[k] > 0}
    R = load_resid_parts(fr_v, fr_t, m_v, m_t)
    s1_44_v = fc(A["s1_44a_v"], m_v)
    s1_std = float(s1_44_v.std())
    mt_vo, _, mt_to = combine_mt_fzsd(M, w49, m_v, m_t, ftw=0.50)
    mt_sc = s1_std / float(mt_vo.std())
    s1_vo = 0.15 * s1_44_v + 0.85 * (mt_vo * mt_sc)
    fac = s1_std / float(s1_vo.std())
    s1_vo *= fac
    fj9_v, _ = load_cp_pair(
        D45 / "f5_traj_v9_muon/val_traj_nn_v9.npy",
        D45 / "f5_traj_v9_muon/test_traj_nn_v9.npy",
        has_v, has_t, pub_r,
    )
    wcp_v = 0.95 * (0.88 * A["cp5_v"] + 0.14 * fj9_v)
    rv0_v = 0.25 * R["r1_cb"][0] + 0.35 * R["r1_xg"][0] + 0.20 * R["tsg_s"][0] + 0.25 * R["lupi_old"][0]
    bvo = s1_vo + rv0_v + wcp_v
    evo = bvo + 1e3 * A["hits_v"] - 3.0 * A["neg_v"]
    o1, _ = cv_user_qsm(evo, A["XQv"], A["XQt"], y_v, m_v, reg=20000.0)
    o2, _ = cv_user_qsm(evo, A["XQv"], A["XQt"], y_v, m_v, reg=30000.0)
    vc = bvo + fc(0.55 * o1 + 0.45 * o2, m_v)
    mu_rv = A["mu_rv"]
    cal = minimize(
        lambda w: np.mean(np.logaddexp(0.0, w[0] * vc + w[1] * mu_rv + w[2]) - y_v * (w[0] * vc + w[1] * mu_rv + w[2])),
        [1.0, 0.5, -3.5],
        method="BFGS",
    ).x
    p49 = expit(np.clip(cal[0] * vc + cal[1] * mu_rv + cal[2], -20.0, 20.0))
    return p49, y_v, fr_v, has_v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=BASE / "live_graph")
    ap.add_argument("--n-shards", type=int, default=6)
    ap.add_argument("--threads", type=int, default=28)
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    lib = load_live_graph_lib()
    emb_dir = BASE / "emb_292k"

    # 1. Build val and test LIVE-GRAPH 36 features (strictly in-split, zero val-label s1!)
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    m_t = np.load(NN / "test/m.npy").astype(np.int32)
    s1_v, s1_t = build_zero_val_leak_s1_vt(m_v, m_t)
    print(f"[LG36] Built strictly train-only s1: val sd={s1_v.std():.4f}, test sd={s1_t.std():.4f} ({time.time()-t0:.1f}s)", flush=True)

    vt_res = {}
    for sp, m_sp, s1_sp in [("val", m_v, s1_v), ("test", m_t, s1_t)]:
        t1 = time.time()
        h_sp = np.load(NN / sp / "h.npy").astype(np.int32)
        fu_sp = np.load(NN / sp / "user_id.npy").astype(np.int32)
        ts_sp = np.load(NN / sp / "timestamp.npy").astype(np.int64)
        uu_sp = unit_norm_rows(np.load(emb_dir / f"{sp}_user_emb.npy"))
        hu_sp = unit_norm_rows(np.load(emb_dir / f"{sp}_hrec_emb.npy"))
        ci_sp = np.load(NN / sp / "item_id.npy").astype(np.int32)
        hi_sp = np.load(NN / sp / "history__item_id.npy").astype(np.int32)
        he_sp = np.load(NN / sp / "history__event_type.npy").astype(np.int8)
        hs_sp = np.load(NN / sp / "history__event_source.npy").astype(np.int8)
        lg = run_live_graph_36(lib, m_sp, h_sp, fu_sp, ts_sp, uu_sp, hu_sp, ci_sp, s1_sp, hi_sp, he_sp, hs_sp, n_threads=args.threads)
        assert np.isfinite(lg).all(), f"Non-finite values in {sp}_lg36!"
        np.save(args.out / f"{sp}_lg36.npy", lg.astype(np.float32))
        vt_res[sp] = lg
        print(f"[LG36] {sp:5s}: shape={lg.shape} active_imp={(lg[:,0]>0).mean()*100:.2f}% active_h={(lg[:,11]>0).mean()*100:.2f}% active_cov={(lg[:,24]>0).mean()*100:.2f}% ({time.time()-t1:.1f}s)", flush=True)

    # 2. Build train_292k LIVE-GRAPH 36 features across 6 shards per outage-clean window (1, 2, 3)!
    tr_sample_for_audit = None
    if not args.skip_train:
        t_tr = time.time()
        feeds = np.load(GK / "feeds_292k.npy").astype(np.int64)
        m_tr = np.load(BASE / "train_292k_m.npy").astype(np.int32)
        co_292 = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]
        s1_tr = build_train_292k_s1(m_tr)
        print(f"[LG36] Built train_292k s1: sd={s1_tr.std():.4f}", flush=True)

        m_all = np.load(NN / "train/m.npy", mmap_mode="r")
        h_all = np.load(NN / "train/h.npy", mmap_mode="r")
        co_all = np.r_[0, np.cumsum(np.asarray(m_all, dtype=np.int64))]
        ho_all = np.r_[0, np.cumsum(np.asarray(h_all, dtype=np.int64))]
        fu_tr = np.asarray(np.load(NN / "train/user_id.npy", mmap_mode="r")[feeds], dtype=np.int32)
        ts_tr = np.asarray(np.load(NN / "train/timestamp.npy", mmap_mode="r")[feeds], dtype=np.int64)
        h_tr = np.asarray(h_all[feeds], dtype=np.int32)
        uu_tr = unit_norm_rows(np.load(emb_dir / "train_292k_user_emb.npy"))
        hu_tr = unit_norm_rows(np.load(emb_dir / "train_292k_hrec_emb.npy"))
        ci_all = np.load(NN / "train/item_id.npy", mmap_mode="r")
        hi_all = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
        he_all = np.load(NN / "train/history__event_type.npy", mmap_mode="r")
        hs_all = np.load(NN / "train/history__event_source.npy", mmap_mode="r")

        win_f, _ = assign_outage_clean_windows(ts_tr)
        rng = np.random.default_rng(202636)
        shard_f = rng.integers(0, args.n_shards, size=len(feeds))
        out_tr = np.zeros((int(co_292[-1]), 36), dtype=np.float16)

        for w in (1, 2, 3):
            for sh in range(args.n_shards):
                t_s = time.time()
                idx_local = np.flatnonzero((win_f == w) & (shard_f == sh))
                if len(idx_local) == 0:
                    continue
                orig_f = feeds[idx_local]
                m_s = m_tr[idx_local]
                h_s = h_tr[idx_local]
                # Gather candidate items & s1
                ci_s = np.concatenate([ci_all[co_all[f] : co_all[f + 1]] for f in orig_f]).astype(np.int32, copy=False)
                s1_s = np.concatenate([s1_tr[co_292[i] : co_292[i + 1]] for i in idx_local]).astype(np.float32, copy=False)
                # Gather histories
                hi_s = np.concatenate([hi_all[ho_all[f] : ho_all[f + 1]] for f in orig_f]).astype(np.int32, copy=False)
                he_s = np.concatenate([he_all[ho_all[f] : ho_all[f + 1]] for f in orig_f]).astype(np.int8, copy=False)
                hs_s = np.concatenate([hs_all[ho_all[f] : ho_all[f + 1]] for f in orig_f]).astype(np.int8, copy=False)
                lg_s = run_live_graph_36(
                    lib, m_s, h_s, fu_tr[idx_local], ts_tr[idx_local],
                    uu_tr[idx_local], hu_tr[idx_local], ci_s, s1_s, hi_s, he_s, hs_s,
                    n_threads=args.threads,
                )
                assert np.isfinite(lg_s).all(), f"Non-finite in win={w} sh={sh}"
                # Scatter back into train_292k row order
                pos = 0
                for i, ml in zip(idx_local, m_s):
                    ml_i = int(ml)
                    out_tr[co_292[i] : co_292[i + 1]] = lg_s[pos : pos + ml_i].astype(np.float16)
                    pos += ml_i
                if w == 2 and sh == 0:
                    tr_sample_for_audit = lg_s.copy()
                print(
                    f"  [train win={w} sh={sh+1}/{args.n_shards}] F={len(idx_local):,} rows={len(lg_s):,} "
                    f"imp={(lg_s[:,0]>0).mean()*100:.1f}% h={(lg_s[:,11]>0).mean()*100:.1f}% cov={(lg_s[:,24]>0).mean()*100:.1f}% ({time.time()-t_s:.1f}s)",
                    flush=True,
                )
                del ci_s, s1_s, hi_s, he_s, hs_s, lg_s
        np.save(args.out / "train_292k_lg36.npy", out_tr)
        np.save(args.out / "train_292k_shard_f.npy", shard_f.astype(np.int8))
        print(f"[LG36] Saved train_292k_lg36.npy {out_tr.shape} float16 in {(time.time()-t_tr):.1f}s", flush=True)
        del out_tr
        gc.collect()

    # 3. MANDATORY PARITY & ORTHOGONAL RESIDUAL LIFT AUDIT ABOVE CALIBRATED v049!
    lg_v = vt_res["val"]
    lg_t = vt_res["test"]
    ts_tf = np.load(NN / "test/timestamp.npy")
    pub_r = np.repeat(ts_tf <= np.quantile(ts_tf, 0.30), m_t)
    lg_tp, lg_trv = lg_t[pub_r], lg_t[~pub_r]
    p49, y_v, fr_v, has_v = compute_v049_val_prob(m_v, m_t)
    resid = y_v.astype(np.float64) - p49

    print("\n=== MANDATORY 36-COLUMN PARITY & ORTHOGONAL LIFT AUDIT (vs calibrated v049 p49!) ===", flush=True)
    hdr = f"{'idx':>3s} {'name':22s} | {'act_tr':>6s} {'act_v':>6s} {'act_tp':>6s} {'act_pr':>6s} | {'sd_tr':>6s} {'sd_v':>6s} {'sd_tp':>6s} {'tp/v':>5s} | {'z_ALL':>6s} {'z_FR':>6s} {'z_NF':>6s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    audit_rows = []
    for j, nm in enumerate(LG36_NAMES):
        xv = lg_v[:, j].astype(np.float64)
        xtp = lg_tp[:, j].astype(np.float64)
        xpr = lg_trv[:, j].astype(np.float64)
        xtr = tr_sample_for_audit[:, j].astype(np.float64) if tr_sample_for_audit is not None else xv
        act_tr = 100.0 * float((xtr != 0).mean())
        act_v = 100.0 * float((xv != 0).mean())
        act_tp = 100.0 * float((xtp != 0).mean())
        act_pr = 100.0 * float((xpr != 0).mean())
        sd_tr, sd_v, sd_tp = float(xtr.std()), float(xv.std()), float(xtp.std())
        ratio = sd_tp / max(sd_v, 1e-8)

        def z_corr(mask):
            xm = xv[mask]
            rm = resid[mask]
            if xm.std() < 1e-9:
                return 0.0
            c = float(np.corrcoef(xm, rm)[0, 1])
            return c * np.sqrt(len(xm))

        za = z_corr(np.ones(len(xv), dtype=bool))
        zf = z_corr(fr_v)
        zn = z_corr(~has_v)
        print(
            f"{j:3d} {nm:22s} | {act_tr:5.1f}% {act_v:5.1f}% {act_tp:5.1f}% {act_pr:5.1f}% | "
            f"{sd_tr:6.3f} {sd_v:6.3f} {sd_tp:6.3f} {ratio:5.2f} | {za:+6.2f} {zf:+6.2f} {zn:+6.2f}",
            flush=True,
        )
        audit_rows.append(dict(idx=j, name=nm, act_tr=act_tr, act_v=act_v, act_tp=act_tp, act_pr=act_pr, sd_tr=sd_tr, sd_v=sd_v, sd_tp=sd_tp, ratio_tp_v=ratio, z_all=za, z_fresh=zf, z_nfut=zn))

    meta = dict(columns=LG36_NAMES, n_shards=args.n_shards, elapsed_s=round(time.time() - t0, 1), audit=audit_rows)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\n[LG36] Complete in {(time.time()-t0):.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
