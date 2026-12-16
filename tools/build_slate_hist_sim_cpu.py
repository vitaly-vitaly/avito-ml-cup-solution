"""Build & Parity/Lift-Audit 28 SLATE-HIST-SIM Pairwise Semantic Features (val, test, train_292k).

Zero labels, strictly per-feed (ZERO cross-feed horizon/density dependency -> 100.00% parity across
train_292k, val, test_pub, and test_priv!), strictly excludes hist_item == cand_item (ZERO in_hist overlap!).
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.audit_v047b_gate import DATA, NN
from tools.build_live_graph_cpu import build_train_292k_s1, build_zero_val_leak_s1_vt, compute_v049_val_prob

BASE = Path("/data/avito_v049_cpu")
GK = Path("runs/v042/causal_292k_graph_ev")
LIB_PATH = Path(__file__).resolve().parents[1] / "tools/lib_slate_hist_sim.so"

SH28_NAMES = [
    # Group 1: Individual Top-64 History-Item Pairwise Semantic Matching (diff item_id only!)
    "sh_h64_max_cos",
    "sh_h64_top3_mean",
    "sh_h16_max_cos",
    "sh_h4_max_cos",
    "sh_h64_rec_w_max",
    "sh_h64_rec_w_sum80",
    "sh_h64_cnt80",
    "sh_h64_cnt85",
    "sh_h64_cnt90",
    "sh_h64_min_k80_inv",
    "sh_h64_samecat_max",
    "sh_h64_samecat_cnt80",
    "sh_h64_tx_max",
    "sh_h64_es1_max",
    "sh_h64_max_rel",
    "sh_h64_cnt80_rel",
    # Group 2: Within-Feed Slate Cluster Leadership, Duplicate Cannibalization, & Same-Cat Competition
    "sl_max_cos_any",
    "sl_top3_cos_any",
    "sl_max_cos_hi",
    "sl_leader_gap",
    "sl_cnt80_all",
    "sl_cnt85_hi",
    "sl_s1_minus_tw_max",
    "sl_s1_minus_tw_wmean",
    "sl_mean_cos_top5",
    "sl_samecat_frac",
    "sl_samecat_s1_diff",
    "sl_hmax_minus_chi",
]
assert len(SH28_NAMES) == 28


def load_slate_hist_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(LIB_PATH))
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_i8_p = ctypes.POINTER(ctypes.c_int8)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    lib.compute_slate_hist_sim_28.argtypes = [
        ctypes.c_int32,
        c_i64_p,
        c_i64_p,
        c_i32_p,
        c_i8_p,
        c_i32_p,
        c_f32_p,
        c_i32_p,
        c_i8_p,
        c_i32_p,
        c_i8_p,
        c_i8_p,
        c_i8_p,
        ctypes.c_int64,
        c_f32_p,
        ctypes.c_int,
    ]
    lib.compute_slate_hist_sim_28.restype = None
    return lib


def run_slate_hist_sim_28(
    lib: ctypes.CDLL,
    m: np.ndarray,
    h: np.ndarray,
    cand_item: np.ndarray,
    cand_cat: np.ndarray,
    cand_eidx: np.ndarray,
    cand_s1: np.ndarray,
    hist_item: np.ndarray,
    hist_cat: np.ndarray,
    hist_eidx: np.ndarray,
    hist_et: np.ndarray,
    hist_es: np.ndarray,
    emb_table: np.ndarray,
    n_threads: int = 16,
) -> np.ndarray:
    F = int(len(m))
    co = np.ascontiguousarray(np.r_[0, np.cumsum(m, dtype=np.int64)], dtype=np.int64)
    ho = np.ascontiguousarray(np.r_[0, np.cumsum(h, dtype=np.int64)], dtype=np.int64)
    ci = np.ascontiguousarray(cand_item, dtype=np.int32)
    cc = np.ascontiguousarray(cand_cat, dtype=np.int8)
    ce = np.ascontiguousarray(cand_eidx, dtype=np.int32)
    cs = np.ascontiguousarray(cand_s1, dtype=np.float32)
    hi = np.ascontiguousarray(hist_item, dtype=np.int32)
    hc = np.ascontiguousarray(hist_cat, dtype=np.int8)
    he = np.ascontiguousarray(hist_eidx, dtype=np.int32)
    het = np.ascontiguousarray(hist_et, dtype=np.int8)
    hes = np.ascontiguousarray(hist_es, dtype=np.int8)
    out = np.zeros((int(co[F]), 28), dtype=np.float32)
    lib.compute_slate_hist_sim_28(
        F,
        co.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ho.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ci.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        cc.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        ce.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        cs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        hi.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        hc.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        he.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        het.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        hes.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        emb_table.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        int(emb_table.shape[0]),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(n_threads),
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=BASE / "slate_hist_sim")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    lib = load_slate_hist_lib()

    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    m_t = np.load(NN / "test/m.npy").astype(np.int32)
    s1_v, s1_t = build_zero_val_leak_s1_vt(m_v, m_t)

    vt = {}
    for sp, m_sp, s1_sp in [("val", m_v, s1_v), ("test", m_t, s1_t)]:
        t1 = time.time()
        meta = json.loads((DATA / sp / "item_embeddings/data.meta").read_text())
        emb_mm = np.memmap(DATA / sp / "item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))
        h_sp = np.load(NN / sp / "h.npy").astype(np.int32)
        ci_sp = np.load(NN / sp / "item_id.npy").astype(np.int32)
        cc_sp = np.load(NN / sp / "category_id.npy").astype(np.int8)
        ce_sp = np.load(NN / sp / "item_id__embedding_idx.npy").astype(np.int32)
        hi_sp = np.load(NN / sp / "history__item_id.npy").astype(np.int32)
        hc_sp = np.load(NN / sp / "history__category_id.npy").astype(np.int8)
        he_sp = np.load(NN / sp / "history__item_id__embedding_idx.npy").astype(np.int32)
        het_sp = np.load(NN / sp / "history__event_type.npy").astype(np.int8)
        hes_sp = np.load(NN / sp / "history__event_source.npy").astype(np.int8)
        sh = run_slate_hist_sim_28(
            lib, m_sp, h_sp, ci_sp, cc_sp, ce_sp, s1_sp,
            hi_sp, hc_sp, he_sp, het_sp, hes_sp, emb_mm, n_threads=args.threads,
        )
        assert np.isfinite(sh).all()
        np.save(args.out / f"{sp}_sh28.npy", sh.astype(np.float32))
        vt[sp] = sh
        print(f"[SH28] {sp:5s}: shape={sh.shape} ({time.time()-t1:.1f}s)", flush=True)

    # Extract train_292k in 10 clean chunks (~29k feeds each, ~2-3s/chunk -> ~25s total!)
    tr_sample = None
    if not args.skip_train:
        t_tr = time.time()
        meta = json.loads((DATA / "train/item_embeddings/data.meta").read_text())
        emb_mm = np.memmap(DATA / "train/item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))
        feeds = np.load(GK / "feeds_292k.npy").astype(np.int64)
        m_tr = np.load(BASE / "train_292k_m.npy").astype(np.int32)
        co_292 = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]
        s1_tr = build_train_292k_s1(m_tr)
        m_all = np.load(NN / "train/m.npy", mmap_mode="r")
        h_all = np.load(NN / "train/h.npy", mmap_mode="r")
        co_all = np.r_[0, np.cumsum(np.asarray(m_all, dtype=np.int64))]
        ho_all = np.r_[0, np.cumsum(np.asarray(h_all, dtype=np.int64))]
        h_tr = np.asarray(h_all[feeds], dtype=np.int32)
        ci_all = np.load(NN / "train/item_id.npy", mmap_mode="r")
        cc_all = np.load(NN / "train/category_id.npy", mmap_mode="r")
        ce_all = np.load(NN / "train/item_id__embedding_idx.npy", mmap_mode="r")
        hi_all = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
        hc_all = np.load(NN / "train/history__category_id.npy", mmap_mode="r")
        he_all = np.load(NN / "train/history__item_id__embedding_idx.npy", mmap_mode="r")
        het_all = np.load(NN / "train/history__event_type.npy", mmap_mode="r")
        hes_all = np.load(NN / "train/history__event_source.npy", mmap_mode="r")

        out_tr = np.zeros((int(co_292[-1]), 28), dtype=np.float16)
        chunk = 30000
        for st in range(0, len(feeds), chunk):
            tc = time.time()
            en = min(len(feeds), st + chunk)
            orig_f = feeds[st:en]
            m_c = m_tr[st:en]
            h_c = h_tr[st:en]
            ci_c = np.concatenate([ci_all[co_all[f] : co_all[f + 1]] for f in orig_f]).astype(np.int32, copy=False)
            cc_c = np.concatenate([cc_all[co_all[f] : co_all[f + 1]] for f in orig_f]).astype(np.int8, copy=False)
            ce_c = np.concatenate([ce_all[co_all[f] : co_all[f + 1]] for f in orig_f]).astype(np.int32, copy=False)
            s1_c = s1_tr[co_292[st] : co_292[en]]
            hi_c = np.concatenate([hi_all[ho_all[f] : ho_all[f + 1]] for f in orig_f]).astype(np.int32, copy=False)
            hc_c = np.concatenate([hc_all[ho_all[f] : ho_all[f + 1]] for f in orig_f]).astype(np.int8, copy=False)
            he_c = np.concatenate([he_all[ho_all[f] : ho_all[f + 1]] for f in orig_f]).astype(np.int32, copy=False)
            het_c = np.concatenate([het_all[ho_all[f] : ho_all[f + 1]] for f in orig_f]).astype(np.int8, copy=False)
            hes_c = np.concatenate([hes_all[ho_all[f] : ho_all[f + 1]] for f in orig_f]).astype(np.int8, copy=False)
            sh_c = run_slate_hist_sim_28(
                lib, m_c, h_c, ci_c, cc_c, ce_c, s1_c,
                hi_c, hc_c, he_c, het_c, hes_c, emb_mm, n_threads=args.threads,
            )
            assert np.isfinite(sh_c).all()
            out_tr[co_292[st] : co_292[en]] = sh_c.astype(np.float16)
            if st == 0:
                tr_sample = sh_c.copy()
            print(f"  [train chunk {st:6d}..{en:6d}] rows={len(sh_c):,} ({time.time()-tc:.1f}s)", flush=True)
            del ci_c, cc_c, ce_c, hi_c, hc_c, he_c, het_c, hes_c, sh_c
        np.save(args.out / "train_292k_sh28.npy", out_tr)
        print(f"[SH28] Saved train_292k_sh28.npy {out_tr.shape} float16 in {time.time()-t_tr:.1f}s", flush=True)
        del out_tr
        gc.collect()

    # Parity & orthogonal lift audit above calibrated v049!
    sv, st_arr = vt["val"], vt["test"]
    ts_tf = np.load(NN / "test/timestamp.npy")
    pub_r = np.repeat(ts_tf <= np.quantile(ts_tf, 0.30), m_t)
    stp, spr = st_arr[pub_r], st_arr[~pub_r]
    p49, y_v, fr_v, has_v = compute_v049_val_prob(m_v, m_t)
    lg_v = np.load(BASE / "live_graph/val_lg36.npy")
    no_lg = (lg_v[:, 0] == 0.0) & (lg_v[:, 11] == 0.0)
    resid = y_v.astype(np.float64) - p49

    print("\n=== MANDATORY 28-COLUMN SLATE-HIST-SIM PARITY & LIFT AUDIT (above calibrated v049 p49!) ===", flush=True)
    hdr = f"{'idx':>3s} {'name':22s} | {'sd_tr':>6s} {'sd_v':>6s} {'sd_tp':>6s} {'sd_pr':>6s} {'tp/v':>5s} | {'z_ALL':>6s} {'z_FR':>6s} {'z_NF':>6s} {'z_NoLG':>6s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for j, nm in enumerate(SH28_NAMES):
        xv = sv[:, j].astype(np.float64)
        xtp = stp[:, j].astype(np.float64)
        xpr = spr[:, j].astype(np.float64)
        xtr = tr_sample[:, j].astype(np.float64) if tr_sample is not None else xv
        sd_tr, sd_v, sd_tp, sd_pr = float(xtr.std()), float(xv.std()), float(xtp.std()), float(xpr.std())

        def zc(m):
            xm, rm = xv[m], resid[m]
            return 0.0 if xm.std() < 1e-9 else float(np.corrcoef(xm, rm)[0, 1]) * np.sqrt(len(xm))

        print(
            f"{j:3d} {nm:22s} | {sd_tr:6.3f} {sd_v:6.3f} {sd_tp:6.3f} {sd_pr:6.3f} {sd_tp/max(sd_v,1e-8):5.2f} | "
            f"{zc(np.ones(len(xv), bool)):+6.2f} {zc(fr_v):+6.2f} {zc(~has_v):+6.2f} {zc(no_lg):+6.2f}",
            flush=True,
        )
    print(f"\n[SH28] Complete in {time.time()-t0:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
