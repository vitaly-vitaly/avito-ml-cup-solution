#!/usr/bin/env python3
"""v090 BREAKTHROUGH ENGINE: 128-D Vector-Valued Residual Empirical Bayes (`VecEB-128`)!

Accumulates across ALL 246.7M train candidate rows + 583.6M train history events (strictly zero val labels!):
  - `U_y[item]`   (128-d sum of unit user_embs of ACTUAL clickers of `item`)
  - `U_p[item]`   (128-d sum of exact 2D-deconfounded expected click probabilities * user_emb)
  - `U_exp[item]` (128-d sum of all exposed users of `item`)
  - `U_hall[item]`, `U_hhi[item]` (128-d sums of 583.6M train history all / high-intent `et>=2` users)

Produces 14 personalized directional Empirical Bayes signals on `val` & `test` (strictly < 4.5 GB RAM, ~35s!)
and audits every single signal via exact Rao-Z, direct NDCG/QSM lift ABOVE full 3-stage LIVE (`0.40819`),
and exact `val` vs `test` distribution parity!
"""
from __future__ import annotations

import ctypes as C
import gc
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group

NN = ROOT / "artifacts/nn"
DATA = ROOT / "data/competition"
OUT_EB = ROOT / "runs/v090/eb"
OUT_EB.mkdir(parents=True, exist_ok=True)

FEAT_NAMES = [
    "veceb_resid_dot",
    "veceb_resid_perp",
    "veceb_resid_cos",
    "veceb_click_cos",
    "veceb_exp_cos",
    "veceb_click_m_exp",
    "veceb_resid_h85_dot",
    "veceb_click_h85_cos",
    "veceb_hall_cos",
    "veceb_hhi_cos",
    "veceb_hhi_m_hall",
    "veceb_h_perp",
    "veceb_h85_hall_cos",
    "veceb_h85_hhi_cos",
]


def load_lib() -> C.CDLL:
    src = Path(__file__).parent / "veceb_128.cpp"
    so = Path(__file__).parent / "lib_veceb_128.so"
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        subprocess.check_call(["g++", "-O3", "-fopenmp", "-march=native", "-shared", "-fPIC", str(src), "-o", str(so)])
    lib = C.CDLL(str(so))
    I32P = C.POINTER(C.c_int32)
    I8P = C.POINTER(C.c_int8)
    U8P = C.POINTER(C.c_uint8)
    F32P = C.POINTER(C.c_float)
    lib.normalize_i8_128.argtypes = [C.c_int64, I8P, F32P, U8P, C.c_int]
    lib.accum_click_veceb_chunk.argtypes = [
        C.c_int64, I32P, I32P, I8P, F32P, F32P, U8P, C.c_int64,
        F32P, F32P, F32P, F32P, F32P, F32P, C.c_int,
    ]
    lib.accum_hist_veceb_chunk.argtypes = [
        C.c_int64, I32P, I32P, I8P, F32P, U8P, C.c_int64,
        F32P, F32P, F32P, F32P, C.c_int,
    ]
    lib.query_click_veceb.argtypes = [
        C.c_int64, I32P, I32P, F32P, U8P, F32P, U8P,
        F32P, F32P, F32P, F32P, F32P, F32P, F32P, C.c_int,
    ]
    lib.query_hist_veceb.argtypes = [
        C.c_int64, I32P, I32P, F32P, U8P, F32P, U8P,
        F32P, F32P, F32P, F32P, F32P, C.c_int,
    ]
    return lib


def p_i32(a): return a.ctypes.data_as(C.POINTER(C.c_int32))
def p_i8(a):  return a.ctypes.data_as(C.POINTER(C.c_int8))
def p_u8(a):  return a.ctypes.data_as(C.POINTER(C.c_uint8))
def p_f32(a): return a.ctypes.data_as(C.POINTER(C.c_float))


def compute_h85_unit(sp: str) -> tuple[np.ndarray, np.ndarray]:
    """Compute recency-weighted 0.85^k unit history item-embedding centroid [n_feeds, 128] for val/test."""
    sd = NN / sp
    h = np.load(sd / "h.npy").astype(np.int32)
    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
    he = np.load(sd / "history__item_id__embedding_idx.npy").astype(np.int32)
    meta = json.loads((DATA / sp / "item_embeddings/data.meta").read_text())
    emb_mm = np.memmap(DATA / sp / "item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta["shape"]))
    n_f = len(h)
    out = np.zeros((n_f, 128), dtype=np.float32)
    ok = np.zeros(n_f, dtype=np.uint8)
    dec = (0.85 ** np.arange(32, dtype=np.float32))[:, None]
    for f in range(n_f):
        k = min(int(h[f]), 32)
        if k == 0:
            continue
        idx = he[ho[f]:ho[f] + k]
        v = idx >= 0
        if not v.any():
            continue
        em = emb_mm[idx[v]].astype(np.float32)
        nrm = np.linalg.norm(em, axis=1, keepdims=True)
        good = nrm[:, 0] > 1e-3
        if not good.any():
            continue
        em = em[good] / nrm[good]
        w = dec[:k][v][good]
        c = (em * w).sum(axis=0)
        cn = float(np.linalg.norm(c))
        if cn > 1e-5:
            out[f] = c / cn
            ok[f] = 1
    return out, ok


def feed_z(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    st = co[:-1]
    mu = np.add.reduceat(x, st) / np.maximum(m, 1)
    xc = x - np.repeat(mu, m)
    var = np.add.reduceat(xc * xc, st) / np.maximum(m, 1)
    return np.clip(xc / np.repeat(np.sqrt(var) + 1e-6, m), -5.0, 5.0)


def main():
    t0 = time.time()
    threads = 6
    lib = load_lib()

    # 1. Build compact lookup for ONLY items present in val U test AND seen in train (saves 2x RAM!)
    iid_v = np.load(NN / "val/item_id.npy").astype(np.int32)
    iid_t = np.load(NN / "test/item_id.npy").astype(np.int32)
    u_vt = np.unique(np.concatenate([iid_v, iid_t]))
    max_iid = int(max(
        u_vt[-1],
        int(np.load(NN / "train/item_id.npy", mmap_mode="r").max()),
        int(np.load(NN / "train/history__item_id.npy", mmap_mode="r").max()),
    ))
    # Build temporary presence bitmask in train (cand OR hist) to keep only train-seen val+test items!
    # Actually val+test unique items total is ~3.3M; filter to items in train -> ~1.6M -> 820 MB/table!
    in_vt = np.zeros(max_iid + 1, dtype=np.bool_)
    in_vt[u_vt] = True
    seen_tr = np.zeros(max_iid + 1, dtype=np.bool_)
    tr_iid_mm = np.load(NN / "train/item_id.npy", mmap_mode="r")
    for r0 in range(0, len(tr_iid_mm), 40_000_000):
        c = np.asarray(tr_iid_mm[r0:r0 + 40_000_000], dtype=np.int32)
        m_c = (c >= 0) & (c <= max_iid)
        c = c[m_c]
        seen_tr[c[in_vt[c]]] = True
    tr_hi_mm = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
    for r0 in range(0, len(tr_hi_mm), 60_000_000):
        c = np.asarray(tr_hi_mm[r0:r0 + 60_000_000], dtype=np.int32)
        m_c = (c >= 0) & (c <= max_iid)
        c = c[m_c]
        seen_tr[c[in_vt[c]]] = True
    del in_vt
    u_keep = np.flatnonzero(seen_tr).astype(np.int32)
    del seen_tr
    n_u = len(u_keep)
    lut = np.full(max_iid + 1, -1, dtype=np.int32)
    lut[u_keep] = np.arange(n_u, dtype=np.int32)
    print(f"[LUT] val+test unique={len(u_vt):,} -> seen in train={n_u:,} ({n_u*128*4/1e9:.2f} GB/table) in {time.time()-t0:.1f}s", flush=True)

    # Pre-load val & test user/h85 unit vectors and compact item indices
    sp_data = {}
    for sp, iid_s in [("val", iid_v), ("test", iid_t)]:
        sd = NN / sp
        m_s = np.load(sd / "m.npy").astype(np.int32)
        rf_s = np.repeat(np.arange(len(m_s), dtype=np.int32), m_s)
        ue_i8 = np.ascontiguousarray(np.load(sd / "user_embedding.npy"), dtype=np.int8)
        u_unit = np.empty((len(m_s), 128), dtype=np.float32)
        u_ok = np.empty(len(m_s), dtype=np.uint8)
        lib.normalize_i8_128(len(m_s), p_i8(ue_i8), p_f32(u_unit), p_u8(u_ok), threads)
        h85_u, h85_ok = compute_h85_unit(sp)
        ci_s = np.ascontiguousarray(lut[iid_s], dtype=np.int32)
        sp_data[sp] = dict(m=m_s, rf=rf_s, u_unit=u_unit, u_ok=u_ok, h85_u=h85_u, h85_ok=h85_ok, ci=ci_s)
        print(f"  [{sp}] rows={len(iid_s):,} in_lut={100*(ci_s>=0).mean():.1f}% u_ok={100*u_ok.mean():.1f}% h85_ok={100*h85_ok.mean():.1f}%", flush=True)

    # -------------------------------------------------------------------------
    # PASS 1: 246.7M TRAIN CLICKS + EXACT 2D DECONFOUNDED GOD-TEACHER PROBS!
    # -------------------------------------------------------------------------
    t1 = time.time()
    deconf = np.load(ROOT / "runs/v090/v090_deconf_tables.npz")
    delta_end = deconf["delta_end"].astype(np.float64)
    b_pos = deconf["b_pos"].astype(np.float64)
    p_rand_v2 = np.load(ROOT / "runs/v090/train_p_rand_v2.npy").astype(np.float64)

    m_tr = np.load(NN / "train/m.npy").astype(np.int32)
    co_tr = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]
    n_feeds_tr = len(m_tr)
    y_mm = np.load(NN / "train/target.npy", mmap_mode="r")
    pos_mm = np.load(NN / "train/pos.npy", mmap_mode="r")
    tc_mm = np.load(ROOT / "runs/v090/v090_god_teacher_fp16.npy", mmap_mode="r")
    ue_tr_mm = np.load(NN / "train/user_embedding.npy", mmap_mode="r")

    U_y = np.zeros((n_u, 128), dtype=np.float32)
    U_p = np.zeros((n_u, 128), dtype=np.float32)
    U_exp = np.zeros((n_u, 128), dtype=np.float32)
    S_y = np.zeros(n_u, dtype=np.float32)
    S_p = np.zeros(n_u, dtype=np.float32)
    S_n = np.zeros(n_u, dtype=np.float32)

    chunk_f = 200_000
    for f0 in range(0, n_feeds_tr, chunk_f):
        f1 = min(n_feeds_tr, f0 + chunk_f)
        r0, r1 = int(co_tr[f0]), int(co_tr[f1])
        mc = m_tr[f0:f1]
        fco = np.r_[0, np.cumsum(mc, dtype=np.int64)]
        st = fco[:-1]
        rf = np.repeat(np.arange(len(mc), dtype=np.int32), mc)

        yc = np.ascontiguousarray(y_mm[r0:r1], dtype=np.int8)
        posc = np.asarray(pos_mm[r0:r1], dtype=np.int32)
        tc = np.asarray(tc_mm[r0:r1], dtype=np.float64)
        ci = np.ascontiguousarray(lut[np.asarray(tr_iid_mm[r0:r1], dtype=np.int32)], dtype=np.int32)

        ord_p = np.lexsort((posc, rf))
        rk_s = np.arange(len(yc), dtype=np.int32) - fco[rf[ord_p]].astype(np.int32)
        rk = np.empty_like(rk_s); rk[ord_p] = rk_s
        mr = mc[rf]
        off = 0.85 * delta_end[np.minimum(mr, 400), np.minimum(mr - 1 - rk, 4)] + p_rand_v2[f0:f1][rf] * b_pos[np.minimum(rk, len(b_pos) - 1)]
        sc = tc + off
        mx = np.repeat(np.maximum.reduceat(sc, st), mc)
        ex = np.exp(np.clip(sc - mx, -50.0, 0.0))
        sm = np.repeat(np.add.reduceat(ex, st), mc)
        K = np.repeat(np.add.reduceat(yc.astype(np.float64), st), mc)
        prob = np.ascontiguousarray(np.clip(K * (ex / np.maximum(sm, 1e-12)), 0.0, 0.999), dtype=np.float32)

        ue_c = np.ascontiguousarray(ue_tr_mm[f0:f1], dtype=np.int8)
        u_unit_c = np.empty((len(mc), 128), dtype=np.float32)
        u_ok_c = np.empty(len(mc), dtype=np.uint8)
        lib.normalize_i8_128(len(mc), p_i8(ue_c), p_f32(u_unit_c), p_u8(u_ok_c), threads)

        lib.accum_click_veceb_chunk(
            len(yc), p_i32(ci), p_i32(rf), p_i8(yc), p_f32(prob),
            p_f32(u_unit_c), p_u8(u_ok_c), n_u,
            p_f32(U_y), p_f32(U_p), p_f32(U_exp), p_f32(S_y), p_f32(S_p), p_f32(S_n), threads,
        )
        if f0 == 0 or (f1 % 1_000_000 == 0) or f1 == n_feeds_tr:
            print(f"  [PASS 1 clicks] {f1:,}/{n_feeds_tr:,} feeds ({time.time()-t1:.1f}s)", flush=True)

    out_click = {}
    for sp in ("val", "test"):
        d = sp_data[sp]
        o8 = np.empty((len(d["ci"]), 8), dtype=np.float32)
        lib.query_click_veceb(
            len(d["ci"]), p_i32(d["ci"]), p_i32(d["rf"]),
            p_f32(d["u_unit"]), p_u8(d["u_ok"]), p_f32(d["h85_u"]), p_u8(d["h85_ok"]),
            p_f32(U_y), p_f32(U_p), p_f32(U_exp), p_f32(S_y), p_f32(S_p), p_f32(S_n), p_f32(o8), threads,
        )
        out_click[sp] = o8
    del U_y, U_p, U_exp, S_y, S_p, S_n
    gc.collect()
    print(f"[PASS 1 DONE in {time.time()-t1:.1f}s]", flush=True)

    # -------------------------------------------------------------------------
    # PASS 2: 583.6M TRAIN HISTORIES (dedup latest feed per user, ALL + et>=2!)
    # -------------------------------------------------------------------------
    t2 = time.time()
    h_tr = np.load(NN / "train/h.npy").astype(np.int32)
    ho_tr = np.r_[0, np.cumsum(h_tr, dtype=np.int64)]
    uid_tr = np.load(NN / "train/user_id.npy").astype(np.int64)
    ts_tr = np.load(NN / "train/timestamp.npy").astype(np.int64)
    het_mm = np.load(NN / "train/history__event_type.npy", mmap_mode="r")

    keep_f = np.ones(n_feeds_tr, dtype=bool)
    kn = np.flatnonzero(uid_tr > 0)
    ord_u = np.lexsort((kn, ts_tr[kn], uid_tr[kn]))
    ks = kn[ord_u]; us = uid_tr[ks]
    keep_f[ks[~np.r_[us[:-1] != us[1:], True]]] = False

    U_hall = np.zeros((n_u, 128), dtype=np.float32)
    U_hhi = np.zeros((n_u, 128), dtype=np.float32)
    C_hall = np.zeros(n_u, dtype=np.float32)
    C_hhi = np.zeros(n_u, dtype=np.float32)

    for f0 in range(0, n_feeds_tr, 250_000):
        f1 = min(n_feeds_tr, f0 + 250_000)
        kf = keep_f[f0:f1]
        hc = h_tr[f0:f1]
        h0, h1 = int(ho_tr[f0]), int(ho_tr[f1])
        hkeep = np.repeat(kf, hc)
        hi = np.asarray(tr_hi_mm[h0:h1], dtype=np.int32)
        ev_f = np.repeat(np.arange(f1 - f0, dtype=np.int32), hc)
        et = np.asarray(het_mm[h0:h1], dtype=np.int8)
        ok = hkeep & (hi >= 0) & (hi <= max_iid)
        if not ok.any():
            continue
        hi_ok = hi[ok]
        ci_h = lut[hi_ok]
        hit = ci_h >= 0
        if not hit.any():
            continue
        ci_h = np.ascontiguousarray(ci_h[hit], dtype=np.int32)
        ev_f_h = np.ascontiguousarray(ev_f[ok][hit], dtype=np.int32)
        et_h = np.ascontiguousarray(et[ok][hit], dtype=np.int8)

        ue_c = np.ascontiguousarray(ue_tr_mm[f0:f1], dtype=np.int8)
        u_unit_c = np.empty((f1 - f0, 128), dtype=np.float32)
        u_ok_c = np.empty(f1 - f0, dtype=np.uint8)
        lib.normalize_i8_128(f1 - f0, p_i8(ue_c), p_f32(u_unit_c), p_u8(u_ok_c), threads)

        lib.accum_hist_veceb_chunk(
            len(ci_h), p_i32(ci_h), p_i32(ev_f_h), p_i8(et_h),
            p_f32(u_unit_c), p_u8(u_ok_c), n_u,
            p_f32(U_hall), p_f32(U_hhi), p_f32(C_hall), p_f32(C_hhi), threads,
        )
        if f0 == 0 or (f1 % 1_000_000 == 0) or f1 == n_feeds_tr:
            print(f"  [PASS 2 hist  ] {f1:,}/{n_feeds_tr:,} feeds ({time.time()-t2:.1f}s)", flush=True)

    out_hist = {}
    for sp in ("val", "test"):
        d = sp_data[sp]
        o6 = np.empty((len(d["ci"]), 6), dtype=np.float32)
        lib.query_hist_veceb(
            len(d["ci"]), p_i32(d["ci"]), p_i32(d["rf"]),
            p_f32(d["u_unit"]), p_u8(d["u_ok"]), p_f32(d["h85_u"]), p_u8(d["h85_ok"]),
            p_f32(U_hall), p_f32(U_hhi), p_f32(C_hall), p_f32(C_hhi), p_f32(o6), threads,
        )
        out_hist[sp] = o6
    del U_hall, U_hhi, C_hall, C_hhi
    gc.collect()
    print(f"[PASS 2 DONE in {time.time()-t2:.1f}s]", flush=True)

    Xv = np.hstack([out_click["val"], out_hist["val"]]).astype(np.float32)
    Xt = np.hstack([out_click["test"], out_hist["test"]]).astype(np.float32)
    np.save(OUT_EB / "val_v090_veceb14.npy", Xv)
    np.save(OUT_EB / "test_v090_veceb14.npy", Xt)
    print(f"[SAVED] {OUT_EB}/{{val,test}}_v090_veceb14.npy shapes={Xv.shape}, {Xt.shape}", flush=True)

    # -------------------------------------------------------------------------
    # FORENSIC AUDIT STRICTLY ABOVE FULL 3-STAGE LIVE (`0.40819`)!
    # -------------------------------------------------------------------------
    m_v = sp_data["val"]["m"]
    y_v = np.load(NN / "val/target.npy").astype(np.float64)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    _, _, late_v = val_splits(str(NN))
    all_v = m_v > 0
    long_v = m_v > 160
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    st_v = co_v[:-1]
    xcold_v = (np.add.reduceat(fr_v.astype(np.float64), st_v) / m_v) >= 0.50

    live = np.load(ROOT / "runs/v090/repro/val_v090_repro_g3.npy").astype(np.float64)
    mx = np.repeat(np.maximum.reduceat(live, st_v), m_v)
    ex = np.exp(np.clip(live - mx, -50.0, 0.0))
    p_l = ex / np.repeat(np.maximum(np.add.reduceat(ex, st_v), 1e-12), m_v)
    K = np.add.reduceat(y_v, st_v)
    ok = K > 0
    yw = np.where(np.repeat(ok, m_v), y_v / np.maximum(np.repeat(K, m_v), 1.0), 0.0)
    resid = yw - np.where(np.repeat(ok, m_v), p_l, 0.0)

    nd0 = ndcg_by_group(y_v, live, m_v, (None,))["ndcg"]
    a0, l0, m160_0, xc0 = float(nd0.mean()), float(nd0[late_v].mean()), float(nd0[long_v].mean()), float(nd0[xcold_v].mean())
    q0, ql0 = float(qsm_loss_np(live, y_v, m_v, all_v)), float(qsm_loss_np(live, y_v, m_v, late_v))
    print(f"\n[LIVE REF] ALL={a0:.5f} LA={l0:.5f} M>160={m160_0:.5f} XC={xc0:.5f} | Q={q0:.5f} Ql={ql0:.5f}", flush=True)
    print(f"{'Signal':22s} | {'nz%':5s} {'par':5s} | {'Z_ALL':>7s} {'Z_LA':>7s} {'Z_XC':>7s} | {'a':>5s} {'dALL':>8s} {'dLA':>8s} {'dM160':>8s} {'dQ':>8s} {'dQl':>8s}", flush=True)
    print("-" * 116, flush=True)

    for j, nm in enumerate(FEAT_NAMES):
        xv = np.nan_to_num(Xv[:, j].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        xt = np.nan_to_num(Xt[:, j].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        nz = 100.0 * float((np.abs(xv) > 1e-7).mean())
        par = 100.0 * float(xt.std()) / max(float(xv.std()), 1e-8)
        xz = feed_z(xv, m_v)
        gf = np.add.reduceat(resid * xz, st_v)
        def zs(fm):
            g = gf[fm & ok]
            return float(g.mean() / (g.std() / np.sqrt(len(g)) + 1e-12))
        za, zl, zxc = zs(all_v), zs(late_v), zs(xcold_v)
        extra = ""
        if max(abs(za), abs(zl), abs(zxc)) >= 2.5:
            sgn = 1.0 if za >= 0 else -1.0
            best = None
            for a in (0.015, 0.03, 0.05, 0.08):
                sc = live + (sgn * a) * xz
                ql = float(qsm_loss_np(sc, y_v, m_v, late_v))
                if best is None or ql < best[0]:
                    qa = float(qsm_loss_np(sc, y_v, m_v, all_v))
                    nd = ndcg_by_group(y_v, sc, m_v, (None,))["ndcg"]
                    best = (ql, sgn * a, float(nd.mean()) - a0, float(nd[late_v].mean()) - l0, float(nd[long_v].mean()) - m160_0, qa - q0, ql - ql0)
            _, ba, da, dl, dm, dq, dql = best
            extra = f" | {ba:+5.2f} {da:+8.5f} {dl:+8.5f} {dm:+8.5f} {dq:+8.5f} {dql:+8.5f}"
        print(f"{nm:22s} | {nz:4.1f}% {par:4.1f}% | {za:+7.2f} {zl:+7.2f} {zxc:+7.2f}{extra}", flush=True)

    print(f"\n[ALL DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
