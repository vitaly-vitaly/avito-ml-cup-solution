#!/usr/bin/env python3
"""Compile & run Exact Non-Linear Twin-User CF (UserCF-12) across ALL 3.19M Users (591M Events).

Zero targets touched! Deduplicates train sources to latest feed per known user + all anon,
adds val+test histories (strictly non-self & causal_vt=1 for zero temporal leak!), extracts
val_ucf12.npy & test_ucf12.npy, and immediately runs unbiased yp-Rao audit on exact v053d!
"""
from __future__ import annotations

import ctypes
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.megaranker_v2 import val_splits

NN = Path(__file__).resolve().parents[2] / "artifacts/nn"
SCRATCH = Path(__file__).resolve().parents[2] / "scratch/gpu_v060"
OUT = SCRATCH / "twin_ucf"
V053D_REF = SCRATCH / "v053d_ref"
THREADS = 30
MAX_IID = 111_320_000

UCF_NAMES = [
    "ucf_score_p2", "ucf_score_p3", "ucf_max_sim", "ucf_cnt_ov2",
    "ucf_es1_p2", "ucf_et1_p2", "ucf_rec_p2", "ucf_vt_p2",
    "ucf_norm_p2", "ucf_feed_rel", "ucf_cat_share", "ucf_cat_es1",
]


def select_latest_train(u: np.ndarray, ts: np.ndarray, h: np.ndarray) -> np.ndarray:
    ok = h > 0
    anon = np.flatnonzero(ok & (u == 0))
    kn = np.flatnonzero(ok & (u > 0))
    order = np.lexsort((kn, ts[kn], u[kn]))
    kn_s = kn[order]
    u_s = u[kn_s]
    is_last = np.r_[u_s[:-1] != u_s[1:], True]
    return np.sort(np.concatenate([kn_s[is_last], anon])).astype(np.int64)


def exact_rao_z(x: np.ndarray, base: np.ndarray, y: np.ndarray, m: np.ndarray,
                late_m: np.ndarray, cold_row: np.ndarray) -> tuple[float, float, float, float]:
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    nf = len(m)
    ga = np.zeros(nf); va = np.zeros(nf)
    gc = np.zeros(nf); vc = np.zeros(nf)
    for f in range(nf):
        s, e = int(co[f]), int(co[f + 1])
        yf = y[s:e].astype(np.float64)
        pf = yf.sum()
        if pf <= 0:
            continue
        bf = base[s:e].astype(np.float64); bf -= bf.max()
        p = np.exp(bf); p /= p.sum()
        xf = np.nan_to_num(x[s:e].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        xf -= (p * xf).sum()
        r = yf / pf - p
        ga[f] = float((r * xf).sum()); va[f] = float((p * xf * xf).sum())
        cm = cold_row[s:e]
        if cm.any():
            xc = xf * cm; xc -= (p * xc).sum()
            gc[f] = float((r * xc).sum()); vc[f] = float((p * xc * xc).sum())
    def _z(g, v, mk=None):
        ok = (v > 1e-12) if mk is None else ((v > 1e-12) & mk)
        num = g[ok].sum(); se = np.sqrt((g[ok] ** 2).sum())
        z = num / max(se, 1e-12)
        dq = -0.5 * (num ** 2) / max(v[ok].sum(), 1e-12) / max(1, int(ok.sum()))
        return float(z), float(dq)
    za, dqa = _z(ga, va)
    zl, _ = _z(ga, va, late_m)
    zc, _ = _z(gc, vc)
    return za, dqa, zl, zc


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    so_path = SCRATCH / "lib_twin_user_cf.so"
    subprocess.run(
        ["g++", "-O3", "-fopenmp", "-march=native", "-shared", "-fPIC",
         str(SCRATCH / "twin_user_cf.cpp"), "-o", str(so_path)],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    p64 = ctypes.POINTER(ctypes.c_int64)
    p32 = ctypes.POINTER(ctypes.c_int32)
    p8 = ctypes.POINTER(ctypes.c_int8)
    pu8 = ctypes.POINTER(ctypes.c_uint8)
    pf = ctypes.POINTER(ctypes.c_float)
    lib.compute_twin_user_cf.argtypes = [
        ctypes.c_int64, p64, p32, p8, p64, p32, p32, p32,
        ctypes.c_int64, p64, p32, p8, p8, p8, p32, p32, pf, pu8, pf,
        ctypes.c_int64, p64, p32, pf, pf,
        pf, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.compute_twin_user_cf.restype = None

    # 1. Unified vocab of ALL val+test candidates + histories -> O(1) LUT
    v_hi, t_hi = np.load(NN / "val/history__item_id.npy"), np.load(NN / "test/history__item_id.npy")
    v_ci, t_ci = np.load(NN / "val/item_id.npy"), np.load(NN / "test/item_id.npy")
    vocab = np.unique(np.concatenate([v_hi[v_hi > 0], t_hi[t_hi > 0], v_ci[v_ci > 0], t_ci[t_ci > 0]]))
    n_V = len(vocab)
    lut = np.full(MAX_IID, -1, dtype=np.int32)
    lut[vocab] = np.arange(n_V, dtype=np.int32)
    print(f"[ucf] Vocab={n_V:,} built in {time.time()-t0:.1f}s", flush=True)

    # 2. Collect latest train sources + ALL val/test sources (cap each source to newest 80 events for speed & recency!)
    CAP_S = 80
    s_hi_l, s_hc_l, s_hes_l, s_het_l = [], [], [], []
    s_len_l, s_uid_l, s_ts_l, s_rec_l, s_vt_l = [], [], [], [], []

    tr_ts = np.load(NN / "train/timestamp.npy").astype(np.int32)
    ts_max = float(tr_ts.max())

    for sp in ("train", "val", "test"):
        sd = NN / sp
        u = np.load(sd / "user_id.npy").astype(np.int32)
        ts = np.load(sd / "timestamp.npy").astype(np.int32)
        h = np.load(sd / "h.npy").astype(np.int32)
        ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
        sel = select_latest_train(u, ts, h) if sp == "train" else np.flatnonzero(h > 0).astype(np.int64)
        hl = np.minimum(h[sel], CAP_S).astype(np.int32)
        tot = int(hl.sum())
        cum = np.r_[0, np.cumsum(hl[:-1], dtype=np.int64)]
        idx = np.repeat(ho[sel] - cum, hl) + np.arange(tot, dtype=np.int64)

        hi_mm = np.load(sd / "history__item_id.npy", mmap_mode="r")
        hc_mm = np.load(sd / "history__category_id.npy", mmap_mode="r")
        es_mm = np.load(sd / "history__event_source.npy", mmap_mode="r")
        et_mm = np.load(sd / "history__event_type.npy", mmap_mode="r")

        # Gather in chunks to avoid peak RAM spikes on train
        hi_sp = np.empty(tot, dtype=np.int32)
        hc_sp = np.empty(tot, dtype=np.int8)
        es_sp = np.empty(tot, dtype=np.int8)
        et_sp = np.empty(tot, dtype=np.int8)
        for c0 in range(0, tot, 20_000_000):
            c1 = min(tot, c0 + 20_000_000)
            sl_i = idx[c0:c1]
            hi_sp[c0:c1] = lut[hi_mm[sl_i]]
            hc_sp[c0:c1] = hc_mm[sl_i]
            es_sp[c0:c1] = es_mm[sl_i]
            et_sp[c0:c1] = et_mm[sl_i]

        rec = np.maximum(0.20, np.exp(-np.maximum(0.0, ts_max - ts[sel].astype(np.float64)) / (7.0 * 86400.0))).astype(np.float32)
        is_vt = np.full(len(sel), 0 if sp == "train" else 1, dtype=np.uint8)
        s_hi_l.append(hi_sp); s_hc_l.append(hc_sp); s_hes_l.append(es_sp); s_het_l.append(et_sp)
        s_len_l.append(hl); s_uid_l.append(u[sel]); s_ts_l.append(ts[sel]); s_rec_l.append(rec); s_vt_l.append(is_vt)
        print(f"  [src {sp:5s}] users={len(sel):,} events={tot:,} mapped={(hi_sp>=0).mean():.3f} ({time.time()-t0:.1f}s)", flush=True)

    s_hi = np.ascontiguousarray(np.concatenate(s_hi_l), dtype=np.int32)
    s_hc = np.ascontiguousarray(np.concatenate(s_hc_l), dtype=np.int8)
    s_hes = np.ascontiguousarray(np.concatenate(s_hes_l), dtype=np.int8)
    s_het = np.ascontiguousarray(np.concatenate(s_het_l), dtype=np.int8)
    s_len = np.concatenate(s_len_l)
    s_ho = np.ascontiguousarray(np.r_[0, np.cumsum(s_len, dtype=np.int64)], dtype=np.int64)
    s_uid = np.ascontiguousarray(np.concatenate(s_uid_l), dtype=np.int32)
    s_ts = np.ascontiguousarray(np.concatenate(s_ts_l), dtype=np.int32)
    s_rec = np.ascontiguousarray(np.concatenate(s_rec_l), dtype=np.float32)
    s_vt = np.ascontiguousarray(np.concatenate(s_vt_l), dtype=np.uint8)
    s_inv_sqrt = np.ascontiguousarray(1.0 / np.sqrt(s_len.astype(np.float32) + 4.0), dtype=np.float32)
    n_src = len(s_len)
    del s_hi_l, s_hc_l, s_hes_l, s_het_l, s_len_l, s_uid_l, s_ts_l, s_rec_l, s_vt_l

    # 3. Build deduplicated inverted index: vocab_id -> unique source user indices!
    ok = s_hi >= 0
    src_for_ev = np.repeat(np.arange(n_src, dtype=np.int32), s_len)[ok]
    vid_for_ev = s_hi[ok]
    # Dedup (vid, src) via 64-bit code
    code = (vid_for_ev.astype(np.uint64) << 24) | src_for_ev.astype(np.uint64)
    del src_for_ev, vid_for_ev, ok
    code.sort()
    is_f = np.r_[True, code[1:] != code[:-1]]
    code = code[is_f]
    del is_f
    inv_vid = (code >> 24).astype(np.int32)
    inv_src = np.ascontiguousarray((code & 0xFFFFFF).astype(np.int32))
    del code
    df = np.bincount(inv_vid, minlength=n_V).astype(np.int64)
    del inv_vid
    inv_ptr = np.ascontiguousarray(np.r_[0, np.cumsum(df, dtype=np.int64)], dtype=np.int64)
    item_idf = np.ascontiguousarray(np.log(float(n_src) / (df.astype(np.float64) + 5.0)).astype(np.float32))
    item_df_inv = np.ascontiguousarray((1.0 / (np.sqrt(df.astype(np.float64)) + 2.0)).astype(np.float32))
    print(f"[ucf] Built inverted index: n_src={n_src:,} unique_pairs={len(inv_src):,} active_items={(df>=2).sum():,} in {time.time()-t0:.1f}s", flush=True)

    # 4. Run C++ OpenMP Twin-User CF on val & test!
    res = {}
    for sp in ("val", "test"):
        t1 = time.time()
        sd = NN / sp
        m = np.load(sd / "m.npy").astype(np.int32)
        h = np.load(sd / "h.npy").astype(np.int32)
        co = np.ascontiguousarray(np.r_[0, np.cumsum(m, dtype=np.int64)], dtype=np.int64)
        ho = np.ascontiguousarray(np.r_[0, np.cumsum(h, dtype=np.int64)], dtype=np.int64)
        ci = np.ascontiguousarray(lut[np.load(sd / "item_id.npy")], dtype=np.int32)
        ccat = np.ascontiguousarray(np.load(sd / "category_id.npy"), dtype=np.int8)
        hi = np.ascontiguousarray(lut[np.load(sd / "history__item_id.npy")], dtype=np.int32)
        uid = np.ascontiguousarray(np.load(sd / "user_id.npy"), dtype=np.int32)
        ts = np.ascontiguousarray(np.load(sd / "timestamp.npy"), dtype=np.int32)

        out = np.empty((len(ci), 12), dtype=np.float32)
        lib.compute_twin_user_cf(
            len(m), co.ctypes.data_as(p64), ci.ctypes.data_as(p32), ccat.ctypes.data_as(p8),
            ho.ctypes.data_as(p64), hi.ctypes.data_as(p32), uid.ctypes.data_as(p32), ts.ctypes.data_as(p32),
            n_src, s_ho.ctypes.data_as(p64), s_hi.ctypes.data_as(p32), s_hc.ctypes.data_as(p8),
            s_hes.ctypes.data_as(p8), s_het.ctypes.data_as(p8), s_uid.ctypes.data_as(p32),
            s_ts.ctypes.data_as(p32), s_rec.ctypes.data_as(pf), s_vt.ctypes.data_as(pu8), s_inv_sqrt.ctypes.data_as(pf),
            n_V, inv_ptr.ctypes.data_as(p64), inv_src.ctypes.data_as(p32),
            item_idf.ctypes.data_as(pf), item_df_inv.ctypes.data_as(pf),
            out.ctypes.data_as(pf), 48, 6000, 160, 1, THREADS,
        )
        np.save(OUT / f"{sp}_ucf12.npy", out)
        res[sp] = out
        print(f"  [ucf {sp:4s}] shape={out.shape} nz_p2={(out[:,0]>0).mean():.4f} nz_ov2={(out[:,3]>0).mean():.4f} nz_cat={(out[:,10]>0).mean():.4f} in {time.time()-t1:.1f}s", flush=True)

    # 5. Immediate Exact Unbiased yp-Rao Audit ON TOP OF Exact v053d & Stage-1!
    base = np.load(V053D_REF / "val_v053d.npy").astype(np.float32)
    s1 = np.load(V053D_REF / "val_s1.npy").astype(np.float32)
    y = np.load(NN / "val/target.npy").astype(np.float32)
    m = np.load(NN / "val/m.npy").astype(np.int64)
    xp = np.load("/data/avito_v045/hivaze_feats/val/xp_imp_c50.npy").astype(np.float32)
    cold = (xp <= 0.01)
    _, _, late_m = val_splits(str(NN))

    print("\n=== UNBIASED yp-RAO AUDIT: TWIN-USER CF-12 ON TOP OF EXACT v053d (and Stage-1) ===", flush=True)
    Xv = res["val"]
    for j, nm in enumerate(UCF_NAMES):
        za, dqa, zl, zc = exact_rao_z(Xv[:, j], base, y, m, late_m, cold)
        zs1, dqs1, _, _ = exact_rao_z(Xv[:, j], s1, y, m, late_m, cold)
        print(f"  {nm:16s} | vs_v053d z={za:+6.2f}σ (dQ≈{dqa:+.5f}) late={zl:+5.2f}σ cold={zc:+5.2f}σ | vs_S1 z={zs1:+6.2f}σ (dQ≈{dqs1:+.5f})", flush=True)
    print(f"\n[TWIN-USER CF COMPLETE in {time.time()-t0:.1f}s -> {OUT}]", flush=True)


if __name__ == "__main__":
    main()
