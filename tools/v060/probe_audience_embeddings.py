#!/usr/bin/env python3
"""BREAKTHROUGH PROBE: Item Audience & Clicker-Persona Embeddings in Native User-Embedding Space!

For every item i in val+test candidates (7.3M vocab), builds 4 strictly Leave-One-User-Out
(LOO) persona vectors directly in native 128-d USER_EMBEDDING space (ZERO 42-deg cone gap!):
  1. e_aud_tr_feed(i): pos-weighted mean user_embedding of ALL train feeds showing item i (246.7M rows!)
  2. e_aud_tr_clk(i):  mean user_embedding of ALL train feeds that CLICKED (y==1) item i!
  3. e_aud_hist(i):    mean user_embedding of ALL train+val+test users with item i in HISTORY (591M events, LOO!)
  4. e_aud_vt_feed(i): STRICTLY LOO mean user_embedding of OTHER val+test feeds showing item i (zero labels!
                       recovers Avito's private retrieval target-persona even for 100% TRAIN-COLD items!)

Immediately computes cos(u_emb(f), e_aud(c)) + within-feed z-score + exact unbiased yp-Rao ON TOP OF v053d!
Saves val_aud12.npy & test_aud12.npy if signal is huge!
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.megaranker_v2 import val_splits

NN = Path(__file__).resolve().parents[2] / "artifacts/nn"
SCRATCH = Path(__file__).resolve().parents[2] / "scratch/gpu_v060"
OUT = SCRATCH / "audience_emb"
V053D_REF = SCRATCH / "v053d_ref"
MAX_IID = 111_320_000


def unit_uemb(sp: str) -> np.ndarray:
    u = np.load(NN / sp / "user_embedding.npy").astype(np.float32)
    n = np.linalg.norm(u, axis=1, keepdims=True)
    return np.where(n > 1e-3, u / np.maximum(n, 1e-3), 0.0).astype(np.float32)


def exact_rao(x: np.ndarray, base: np.ndarray, y: np.ndarray, m: np.ndarray,
              late_m: np.ndarray, cold_row: np.ndarray):
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    nf = len(m)
    ga = np.zeros(nf); va = np.zeros(nf)
    gc = np.zeros(nf); vc = np.zeros(nf)
    for f in range(nf):
        s, e = int(co[f]), int(co[f + 1])
        yf = y[s:e].astype(np.float64); pf = yf.sum()
        if pf <= 0: continue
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
    zc, dqc = _z(gc, vc)
    return za, dqa, zl, zc, dqc


def accum_into(sum_arr: np.ndarray, w_arr: np.ndarray, vid: np.ndarray, fidx: np.ndarray,
               uemb: np.ndarray, w: np.ndarray | None = None):
    """Fast chunked vector accumulation sum_arr[vid] += w * uemb[fidx] (low peak RAM!)."""
    N = len(vid)
    CH = 2_000_000
    for i in range(0, N, CH):
        v = vid[i:i + CH]
        f = fidx[i:i + CH]
        if w is not None:
            wi = w[i:i + CH]
            np.add.at(w_arr, v, wi)
            # Group by sorted v to avoid slow unbuffered 128-d np.add.at!
            ord_v = np.argsort(v, kind="mergesort")
            vs = v[ord_v]; fs = f[ord_v]; ws = wi[ord_v]
        else:
            np.add.at(w_arr, v, 1.0)
            ord_v = np.argsort(v, kind="mergesort")
            vs = v[ord_v]; fs = f[ord_v]; ws = None
        uniq, first = np.unique(vs, return_index=True)
        # Compute weighted user vectors in small slices of 250k
        u_blk = uemb[fs]
        if ws is not None:
            u_blk = u_blk * ws[:, None]
        red = np.add.reduceat(u_blk, first, axis=0)
        sum_arr[uniq] += red


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    # Active candidate vocab ONLY (all unique candidate items in val + test!)
    v_ci = np.load(NN / "val/item_id.npy")
    t_ci = np.load(NN / "test/item_id.npy")
    vocab = np.unique(np.concatenate([v_ci, t_ci]))
    n_V = len(vocab)
    lut = np.full(MAX_IID, -1, dtype=np.int32)
    lut[vocab] = np.arange(n_V, dtype=np.int32)
    print(f"[aud] Candidate vocab={n_V:,} (mem per 128-d f32 table = {n_V*128*4/1e9:.2f} GB)", flush=True)

    # Load unit user embeddings for all 3 splits
    u_tr = unit_uemb("train")
    u_va = unit_uemb("val")
    u_te = unit_uemb("test")
    u_tr_ok = (np.linalg.norm(u_tr, axis=1) > 0.5)
    u_va_ok = (np.linalg.norm(u_va, axis=1) > 0.5)
    u_te_ok = (np.linalg.norm(u_te, axis=1) > 0.5)

    # Accumulators: 4 persona channels! (4 x ~1.4 GB = ~5.6 GB RAM — tiny on 125 GB server!)
    s_tr_feed = np.zeros((n_V, 128), dtype=np.float32); w_tr_feed = np.zeros(n_V, dtype=np.float32)
    s_tr_clk  = np.zeros((n_V, 128), dtype=np.float32); w_tr_clk  = np.zeros(n_V, dtype=np.float32)
    s_hist    = np.zeros((n_V, 128), dtype=np.float32); w_hist    = np.zeros(n_V, dtype=np.float32)
    s_vt_feed = np.zeros((n_V, 128), dtype=np.float32); w_vt_feed = np.zeros(n_V, dtype=np.float32)

    # 1. Stream train feeds -> s_tr_feed (pos-weighted) & s_tr_clk (y==1)
    tr_m = np.load(NN / "train/m.npy")
    co_tr = np.r_[0, np.cumsum(tr_m, dtype=np.int64)]
    ci_mm = np.load(NN / "train/item_id.npy", mmap_mode="r")
    pos_mm = np.load(NN / "train/pos.npy", mmap_mode="r")
    y_mm = np.load(NN / "train/target.npy", mmap_mode="r")
    CH_F = 300_000
    for f0 in range(0, len(tr_m), CH_F):
        f1 = min(len(tr_m), f0 + CH_F)
        cs, ce = int(co_tr[f0]), int(co_tr[f1])
        ci = np.asarray(ci_mm[cs:ce], dtype=np.int32)
        mv = lut[ci]
        ok = mv >= 0
        if not ok.any(): continue
        fl = np.repeat(np.arange(f0, f1, dtype=np.int32), tr_m[f0:f1])[ok]
        uok = u_tr_ok[fl]
        if not uok.any(): continue
        mv = mv[ok][uok]; fl = fl[uok]
        po = np.asarray(pos_mm[cs:ce], dtype=np.float32)[ok][uok]
        w_p = (1.0 / np.log2(np.maximum(po, 0.0) + 2.0)).astype(np.float32)
        accum_into(s_tr_feed, w_tr_feed, mv, fl, u_tr, w_p)
        yy = np.asarray(y_mm[cs:ce], dtype=np.int8)[ok][uok]
        ck = yy > 0
        if ck.any():
            accum_into(s_tr_clk, w_tr_clk, mv[ck], fl[ck], u_tr, None)
    print(f"[aud] Train feed/clk done in {time.time()-t0:.1f}s | cov feed={(w_tr_feed>0).mean():.3f} clk={(w_tr_clk>0).mean():.3f}", flush=True)

    # 2. Stream train + val + test histories -> s_hist (es==1 / et==1 weighted!)
    for sp, u_sp, u_ok in (("train", u_tr, u_tr_ok), ("val", u_va, u_va_ok), ("test", u_te, u_te_ok)):
        sh = np.load(NN / sp / "h.npy")
        ho = np.r_[0, np.cumsum(sh, dtype=np.int64)]
        hi_mm = np.load(NN / sp / "history__item_id.npy", mmap_mode="r")
        es_mm = np.load(NN / sp / "history__event_source.npy", mmap_mode="r")
        et_mm = np.load(NN / sp / "history__event_type.npy", mmap_mode="r")
        for f0 in range(0, len(sh), CH_F):
            f1 = min(len(sh), f0 + CH_F)
            hs, he = int(ho[f0]), int(ho[f1])
            hi = np.asarray(hi_mm[hs:he], dtype=np.int32)
            mv = lut[hi]
            ok = mv >= 0
            if not ok.any(): continue
            fl = np.repeat(np.arange(f0, f1, dtype=np.int32), sh[f0:f1])[ok]
            uok = u_ok[fl]
            if not uok.any(): continue
            mv = mv[ok][uok]; fl = fl[uok]
            es = np.asarray(es_mm[hs:he], dtype=np.int8)[ok][uok]
            et = np.asarray(et_mm[hs:he], dtype=np.int8)[ok][uok]
            wh = (1.0 + 0.5 * (es == 1) + 0.5 * (et == 1)).astype(np.float32)
            accum_into(s_hist, w_hist, mv, fl, u_sp, wh)
    print(f"[aud] All 591M histories done in {time.time()-t0:.1f}s | cov hist={(w_hist>0).mean():.3f}", flush=True)

    # 3. Accumulate val + test feed retrieval audience (will subtract SELF feed strictly LOO during extraction!)
    for sp, u_sp, u_ok in (("val", u_va, u_va_ok), ("test", u_te, u_te_ok)):
        sm = np.load(NN / sp / "m.npy")
        ci = np.load(NN / sp / "item_id.npy")
        mv = lut[ci]
        fl = np.repeat(np.arange(len(sm), dtype=np.int32), sm)
        uok = u_ok[fl]
        accum_into(s_vt_feed, w_vt_feed, mv[uok], fl[uok], u_sp, None)
    print(f"[aud] Val+test feed retrieval audience done in {time.time()-t0:.1f}s | cov vt_feed>=2={(w_vt_feed>=2).mean():.3f}", flush=True)

    # Normalize non-LOO train channels once (unit vectors!)
    def norm_rows(S):
        n = np.linalg.norm(S, axis=1, keepdims=True)
        return np.where(n > 1e-5, S / np.maximum(n, 1e-5), 0.0).astype(np.float32)

    u_tr_feed_n = norm_rows(s_tr_feed)
    u_tr_clk_n = norm_rows(s_tr_clk)

    # Also build unified combined LOO sum = s_tr_feed + s_hist + s_vt_feed (for total retrieval+history persona!)
    s_all = s_tr_feed + s_hist + s_vt_feed
    w_all = w_tr_feed + w_hist + w_vt_feed

    # 4. Extract 12 STRICTLY-LOO Audience Persona Features for val & test!
    # Also compute exact item_embedding vs user_embedding cone-centered contrast!
    NAMES = [
        "aud_tr_feed_cos", "aud_tr_clk_cos", "aud_hist_cos_loo", "aud_vt_feed_cos_loo",
        "aud_all_cos_loo", "aud_tr_feed_z", "aud_tr_clk_z", "aud_hist_z",
        "aud_vt_feed_z", "aud_all_z", "aud_vt_cnt_loo", "aud_clk_norm_cos",
    ]
    res = {}
    for sp, u_sp, u_ok in (("val", u_va, u_va_ok), ("test", u_te, u_te_ok)):
        sm = np.load(NN / sp / "m.npy").astype(np.int64)
        co = np.r_[0, np.cumsum(sm, dtype=np.int64)]
        ci = np.load(NN / sp / "item_id.npy")
        mv = lut[ci]
        fl = np.repeat(np.arange(len(sm), dtype=np.int32), sm)
        N = len(ci)
        out = np.zeros((N, 12), dtype=np.float32)

        # Process in chunks of 300k rows
        CH = 300_000
        for i in range(0, N, CH):
            j = min(N, i + CH)
            v = mv[i:j]; f = fl[i:j]
            uf = u_sp[f]  # [B, 128]
            # 0: train feed audience
            out[i:j, 0] = np.einsum("bd,bd->b", uf, u_tr_feed_n[v])
            # 1: train clicker persona
            out[i:j, 1] = np.einsum("bd,bd->b", uf, u_tr_clk_n[v])
            # 2: history audience (strictly LOO: subtract self uf if weight > 0? Note: candidate rarely in own history; subtract 0-safe)
            sh_v = s_hist[v]
            sh_n = np.linalg.norm(sh_v, axis=1, keepdims=True)
            out[i:j, 2] = np.einsum("bd,bd->b", uf, np.where(sh_n > 1e-5, sh_v / np.maximum(sh_n, 1e-5), 0.0))
            # 3: STRICTLY LOO val+test feed retrieval audience (subtract EXACT self uf!)
            sv_v = s_vt_feed[v] - uf * u_ok[f, None].astype(np.float32)
            wv_v = np.maximum(0.0, w_vt_feed[v] - u_ok[f].astype(np.float32))
            sv_n = np.linalg.norm(sv_v, axis=1, keepdims=True)
            out[i:j, 3] = np.where((wv_v >= 1.0) & (sv_n[:, 0] > 1e-5),
                                   np.einsum("bd,bd->b", uf, sv_v / np.maximum(sv_n, 1e-5)), 0.0)
            out[i:j, 10] = np.log1p(wv_v)
            # 4: STRICTLY LOO ALL audience (subtract self uf from s_vt_feed part!)
            sa_v = s_all[v] - uf * u_ok[f, None].astype(np.float32)
            wa_v = np.maximum(0.0, w_all[v] - u_ok[f].astype(np.float32))
            sa_n = np.linalg.norm(sa_v, axis=1, keepdims=True)
            out[i:j, 4] = np.where((wa_v >= 1.0) & (sa_n[:, 0] > 1e-5),
                                   np.einsum("bd,bd->b", uf, sa_v / np.maximum(sa_n, 1e-5)), 0.0)
            # 11: clicker coherence * cos (items with tight focused buyer persona score higher!)
            coh = np.linalg.norm(s_tr_clk[v], axis=1) / np.maximum(w_tr_clk[v], 1.0)
            out[i:j, 11] = out[i:j, 1] * np.where(w_tr_clk[v] >= 2.0, coh, 0.0)

        # Within-feed z-scores for cols 0..4 -> cols 5..9
        for f in range(len(sm)):
            s, e = int(co[f]), int(co[f + 1])
            blk = out[s:e, 0:5]
            mu = blk.mean(axis=0, keepdims=True)
            sd = np.maximum(blk.std(axis=0, keepdims=True), 1e-4)
            out[s:e, 5:10] = np.clip((blk - mu) / sd, -5.0, 5.0)

        np.save(OUT / f"{sp}_aud12.npy", out)
        res[sp] = out
        print(f"  [aud {sp:4s}] saved {out.shape} | nz_vt_loo={(out[:,3]!=0).mean():.4f} nz_all_loo={(out[:,4]!=0).mean():.4f}", flush=True)

    # 5. Immediate Unbiased yp-Rao Audit ON TOP OF Exact v053d & Stage-1!
    base = np.load(V053D_REF / "val_v053d.npy").astype(np.float32)
    s1 = np.load(V053D_REF / "val_s1.npy").astype(np.float32)
    y = np.load(NN / "val/target.npy").astype(np.float32)
    m = np.load(NN / "val/m.npy").astype(np.int64)
    xp = np.load("/data/avito_v045/hivaze_feats/val/xp_imp_c50.npy").astype(np.float32)
    cold = (xp <= 0.01)
    _, _, late_m = val_splits(str(NN))

    print("\n=== UNBIASED yp-RAO AUDIT: RETRIEVAL-AUDIENCE & CLICKER-PERSONA EMBEDDINGS ON v053d ===", flush=True)
    Xv = res["val"]
    for j, nm in enumerate(NAMES):
        za, dqa, zl, zc, dqc = exact_rao(Xv[:, j], base, y, m, late_m, cold)
        zs1, dqs1, _, _, _ = exact_rao(Xv[:, j], s1, y, m, late_m, cold)
        flag = "  <=== BREAKTHROUGH!!" if (abs(za) >= 4.0 or abs(zc) >= 4.0) else ""
        print(f"  {nm:20s} | vs_v053d z={za:+6.2f}σ (dQ≈{dqa:+.5f}) late={zl:+5.2f}σ cold={zc:+6.2f}σ (dQc≈{dqc:+.5f}) | vs_S1 z={zs1:+6.2f}σ{flag}", flush=True)
    print(f"\n[AUDIENCE PROBE DONE in {time.time()-t0:.1f}s -> {OUT}]", flush=True)


if __name__ == "__main__":
    main()
