#!/usr/bin/env python3
"""AudiencePersona-v2: Cone-Centered Dual-Space (User-Emb + History-Centroid) Strictly-LOO Item Personas!

Upgrades over v1 (+3.03σ / +3.05σ late / +3.44σ cold on exact v053d):
  1. Removes the giant ||mu_user||=0.646 & ||mu_item||=0.561 common cone BEFORE aggregating & dotting!
  2. Builds personas in TWO orthogonal 128-d spaces:
       Space A (u_c): Centered user_embedding (long-term user/geo/profile)
       Space B (h_c): Centered exp-decay recent history item centroid (real-time session intent + works for anon!)
  3. Separates POSITIVE engagement/retrieval channels (hist + val/test retrieval + train clickers) from
     NEGATIVE passive-exposure channel (train exposed feeds) -> explicit CTR persona contrast!
  4. Strictly Leave-One-User/Feed-Out (LOO) on ALL val/test channels!

Saves val_aud20.npy & test_aud20.npy + immediate unbiased yp-Rao audit on exact v053d!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.megaranker_v2 import val_splits

NN = Path(__file__).resolve().parents[2] / "artifacts/nn"
DATA = Path(__file__).resolve().parents[2] / "data/competition"
SCRATCH = Path(__file__).resolve().parents[2] / "scratch/gpu_v060"
OUT = SCRATCH / "audience_v2"
V053D_REF = SCRATCH / "v053d_ref"
MAX_IID = 111_320_000


def norm_rows(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return np.where(n > 1e-4, X / np.maximum(n, 1e-4), 0.0).astype(np.float32)


def load_centered_uemb(sp: str, mu_u: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = np.load(NN / sp / "user_embedding.npy").astype(np.float32)
    ok = (np.linalg.norm(u, axis=1) > 1e-3)
    uu = norm_rows(u)
    if mu_u is None:
        mu_u = uu[ok].mean(axis=0, dtype=np.float64).astype(np.float32)
    uc = np.where(ok[:, None], norm_rows(uu - mu_u[None, :]), 0.0).astype(np.float32)
    return uc, ok, mu_u


def build_centered_hist_centroids(sp: str, mu_i: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exp-decay recent history item centroid per feed (storage newest=0..oldest=H-1!)."""
    sd = NN / sp
    h = np.load(sd / "h.npy").astype(np.int32)
    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
    heidx = np.load(sd / "history__item_id__embedding_idx.npy", mmap_mode="r")
    meta = json.loads((DATA / sp / "item_embeddings/data.meta").read_text())
    emb_mm = np.memmap(DATA / sp / "item_embeddings/data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))

    # Estimate global item cone mean on first 200k valid embeddings if not provided
    if mu_i is None:
        samp = np.asarray(emb_mm[:250_000], dtype=np.float32)
        sn = np.linalg.norm(samp, axis=1, keepdims=True)
        sok = sn[:, 0] > 1e-3
        mu_i = (samp[sok] / sn[sok]).mean(axis=0, dtype=np.float64).astype(np.float32)

    n_f = len(h)
    cent = np.zeros((n_f, 128), dtype=np.float32)
    ok_f = np.zeros(n_f, dtype=np.bool_)
    CAP = 12  # newest 12 history items capture sharp current-session taste!
    w_tab = np.exp(-np.arange(CAP, dtype=np.float32) / 4.0)

    CH_F = 100_000
    for f0 in range(0, n_f, CH_F):
        f1 = min(n_f, f0 + CH_F)
        hc = h[f0:f1]
        hl = np.minimum(hc, CAP)
        has = hl > 0
        if not has.any():
            continue
        f_act = np.flatnonzero(has)
        hl_a = hl[f_act]
        tot = int(hl_a.sum())
        cum = np.r_[0, np.cumsum(hl_a[:-1], dtype=np.int64)]
        pos = np.arange(tot, dtype=np.int64) - np.repeat(cum, hl_a)
        idx = np.repeat(ho[f0 + f_act], hl_a) + pos
        eidx = np.asarray(heidx[idx], dtype=np.int64)
        valid_e = eidx >= 0
        eidx_s = np.where(valid_e, eidx, 0)
        vecs = np.asarray(emb_mm[eidx_s], dtype=np.float32)
        vn = np.linalg.norm(vecs, axis=1, keepdims=True)
        v_ok = valid_e & (vn[:, 0] > 1e-3)
        vecs = np.where(v_ok[:, None], vecs / np.maximum(vn, 1e-3) - mu_i[None, :], 0.0)
        vecs *= (w_tab[pos] * v_ok.astype(np.float32))[:, None]
        red = np.add.reduceat(vecs, cum, axis=0)
        rn = np.linalg.norm(red, axis=1)
        good = rn > 1e-4
        g_idx = f0 + f_act[good]
        cent[g_idx] = (red[good] / rn[good, None]).astype(np.float32)
        ok_f[g_idx] = True
    return cent, ok_f, mu_i


def accum_into(sum_arr: np.ndarray, w_arr: np.ndarray, vid: np.ndarray, fidx: np.ndarray,
               vec_tbl: np.ndarray, w: np.ndarray | None = None):
    N = len(vid)
    CH = 2_000_000
    for i in range(0, N, CH):
        v = vid[i:i + CH]; f = fidx[i:i + CH]
        ord_v = np.argsort(v, kind="mergesort")
        vs = v[ord_v]; fs = f[ord_v]
        if w is not None:
            ws = w[i:i + CH][ord_v]
            np.add.at(w_arr, vs, ws)
        else:
            ws = None
            np.add.at(w_arr, vs, 1.0)
        uniq, first = np.unique(vs, return_index=True)
        blk = vec_tbl[fs]
        if ws is not None:
            blk = blk * ws[:, None]
        sum_arr[uniq] += np.add.reduceat(blk, first, axis=0)


def exact_rao(x: np.ndarray, base: np.ndarray, y: np.ndarray, m: np.ndarray, late_m: np.ndarray, cold_row: np.ndarray):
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


def build_space_features(space_tag: str, v_tr, ok_tr, v_va, ok_va, v_te, ok_te, lut: np.ndarray, n_V: int):
    t0 = time.time()
    s_tr_f = np.zeros((n_V, 128), dtype=np.float32); w_tr_f = np.zeros(n_V, dtype=np.float32)
    s_tr_c = np.zeros((n_V, 128), dtype=np.float32); w_tr_c = np.zeros(n_V, dtype=np.float32)
    s_hist = np.zeros((n_V, 128), dtype=np.float32); w_hist = np.zeros(n_V, dtype=np.float32)
    s_vt_f = np.zeros((n_V, 128), dtype=np.float32); w_vt_f = np.zeros(n_V, dtype=np.float32)

    tr_m = np.load(NN / "train/m.npy")
    co_tr = np.r_[0, np.cumsum(tr_m, dtype=np.int64)]
    ci_mm = np.load(NN / "train/item_id.npy", mmap_mode="r")
    pos_mm = np.load(NN / "train/pos.npy", mmap_mode="r")
    y_mm = np.load(NN / "train/target.npy", mmap_mode="r")
    CH_F = 300_000
    for f0 in range(0, len(tr_m), CH_F):
        f1 = min(len(tr_m), f0 + CH_F)
        cs, ce = int(co_tr[f0]), int(co_tr[f1])
        mv = lut[np.asarray(ci_mm[cs:ce], dtype=np.int32)]
        ok = mv >= 0
        if not ok.any(): continue
        fl = np.repeat(np.arange(f0, f1, dtype=np.int32), tr_m[f0:f1])[ok]
        uok = ok_tr[fl]
        if not uok.any(): continue
        mv = mv[ok][uok]; fl = fl[uok]
        po = np.asarray(pos_mm[cs:ce], dtype=np.float32)[ok][uok]
        accum_into(s_tr_f, w_tr_f, mv, fl, v_tr, (1.0 / np.log2(np.maximum(po, 0.0) + 2.0)).astype(np.float32))
        ck = np.asarray(y_mm[cs:ce], dtype=np.int8)[ok][uok] > 0
        if ck.any():
            accum_into(s_tr_c, w_tr_c, mv[ck], fl[ck], v_tr, None)

    for sp, v_sp, ok_sp in (("train", v_tr, ok_tr), ("val", v_va, ok_va), ("test", v_te, ok_te)):
        sh = np.load(NN / sp / "h.npy")
        ho = np.r_[0, np.cumsum(sh, dtype=np.int64)]
        hi_mm = np.load(NN / sp / "history__item_id.npy", mmap_mode="r")
        es_mm = np.load(NN / sp / "history__event_source.npy", mmap_mode="r")
        et_mm = np.load(NN / sp / "history__event_type.npy", mmap_mode="r")
        for f0 in range(0, len(sh), CH_F):
            f1 = min(len(sh), f0 + CH_F)
            hs, he = int(ho[f0]), int(ho[f1])
            mv = lut[np.asarray(hi_mm[hs:he], dtype=np.int32)]
            ok = mv >= 0
            if not ok.any(): continue
            fl = np.repeat(np.arange(f0, f1, dtype=np.int32), sh[f0:f1])[ok]
            uok = ok_sp[fl]
            if not uok.any(): continue
            mv = mv[ok][uok]; fl = fl[uok]
            es = np.asarray(es_mm[hs:he], dtype=np.int8)[ok][uok]
            et = np.asarray(et_mm[hs:he], dtype=np.int8)[ok][uok]
            wh = (1.0 + 0.5 * (es == 1) + 0.5 * (et == 1)).astype(np.float32)
            accum_into(s_hist, w_hist, mv, fl, v_sp, wh)

    for sp, v_sp, ok_sp in (("val", v_va, ok_va), ("test", v_te, ok_te)):
        sm = np.load(NN / sp / "m.npy")
        mv = lut[np.load(NN / sp / "item_id.npy")]
        fl = np.repeat(np.arange(len(sm), dtype=np.int32), sm)
        uok = ok_sp[fl]
        accum_into(s_vt_f, w_vt_f, mv[uok], fl[uok], v_sp, None)

    # Positive-only engagement+retrieval sum (ZERO negative train exposure!)
    s_pos = s_hist + 1.5 * s_vt_f + 2.0 * s_tr_c
    w_pos = w_hist + 1.5 * w_vt_f + 2.0 * w_tr_c
    u_trf_n = norm_rows(s_tr_f)
    u_trc_n = norm_rows(s_tr_c)
    u_hist_n = norm_rows(s_hist)

    out_d = {}
    for sp, v_sp, ok_sp in (("val", v_va, ok_va), ("test", v_te, ok_te)):
        sm = np.load(NN / sp / "m.npy").astype(np.int64)
        co = np.r_[0, np.cumsum(sm, dtype=np.int64)]
        mv = lut[np.load(NN / sp / "item_id.npy")]
        fl = np.repeat(np.arange(len(sm), dtype=np.int32), sm)
        N = len(mv)
        # 10 features per space: [hist, vt_loo, pos_loo, tr_clk, tr_feed, contrast=pos-trf, z(hist), z(vt), z(pos), z(contrast)]
        out = np.zeros((N, 10), dtype=np.float32)
        CH = 300_000
        for i in range(0, N, CH):
            j = min(N, i + CH)
            v = mv[i:j]; f = fl[i:j]
            uf = v_sp[f]; uok = ok_sp[f].astype(np.float32)
            out[i:j, 0] = np.einsum("bd,bd->b", uf, u_hist_n[v])
            sv = s_vt_f[v] - uf * uok[:, None]
            wv = np.maximum(0.0, w_vt_f[v] - uok)
            sn = np.linalg.norm(sv, axis=1, keepdims=True)
            out[i:j, 1] = np.where((wv >= 1.0) & (sn[:, 0] > 1e-4), np.einsum("bd,bd->b", uf, sv / np.maximum(sn, 1e-4)), 0.0)

            sp_v = s_pos[v] - 1.5 * uf * uok[:, None]
            wp_v = np.maximum(0.0, w_pos[v] - 1.5 * uok)
            sp_n = np.linalg.norm(sp_v, axis=1, keepdims=True)
            out[i:j, 2] = np.where((wp_v >= 0.9) & (sp_n[:, 0] > 1e-4), np.einsum("bd,bd->b", uf, sp_v / np.maximum(sp_n, 1e-4)), 0.0)

            out[i:j, 3] = np.einsum("bd,bd->b", uf, u_trc_n[v])
            out[i:j, 4] = np.einsum("bd,bd->b", uf, u_trf_n[v])
            # Explicit CTR persona contrast: positive engaged persona MINUS passive exposed persona!
            out[i:j, 5] = out[i:j, 2] - 0.5 * out[i:j, 4]

        for f in range(len(sm)):
            s, e = int(co[f]), int(co[f + 1])
            blk = out[s:e, [0, 1, 2, 5]]
            mu = blk.mean(0, keepdims=True); sd = np.maximum(blk.std(0, keepdims=True), 1e-4)
            out[s:e, 6:10] = np.clip((blk - mu) / sd, -5.0, 5.0)
        out_d[sp] = out
    print(f"[aud2 {space_tag}] done in {time.time()-t0:.1f}s | val nz_pos={(out_d['val'][:,2]!=0).mean():.4f} test nz_pos={(out_d['test'][:,2]!=0).mean():.4f}", flush=True)
    return out_d


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    v_ci = np.load(NN / "val/item_id.npy"); t_ci = np.load(NN / "test/item_id.npy")
    vocab = np.unique(np.concatenate([v_ci, t_ci]))
    n_V = len(vocab)
    lut = np.full(MAX_IID, -1, dtype=np.int32)
    lut[vocab] = np.arange(n_V, dtype=np.int32)

    # Space A: Cone-centered user_embedding
    u_tr, ok_utr, mu_u = load_centered_uemb("train")
    u_va, ok_uva, _ = load_centered_uemb("val", mu_u)
    u_te, ok_ute, _ = load_centered_uemb("test", mu_u)
    print(f"[aud2] Space A cone ||mu_u||={np.linalg.norm(mu_u):.4f}", flush=True)
    dA = build_space_features("U_CENTERED", u_tr, ok_utr, u_va, ok_uva, u_te, ok_ute, lut, n_V)
    del u_tr, u_va, u_te

    # Space B: Cone-centered recent-history item centroid (2-hop continuous persona!)
    h_tr, ok_htr, mu_i = build_centered_hist_centroids("train")
    h_va, ok_hva, _ = build_centered_hist_centroids("val", mu_i)
    h_te, ok_hte, _ = build_centered_hist_centroids("test", mu_i)
    print(f"[aud2] Space B cone ||mu_i||={np.linalg.norm(mu_i):.4f} | hist_ok tr/va/te={ok_htr.mean():.3f}/{ok_hva.mean():.3f}/{ok_hte.mean():.3f}", flush=True)
    dB = build_space_features("H_CENTROID", h_tr, ok_htr, h_va, ok_hva, h_te, ok_hte, lut, n_V)
    del h_tr, h_va, h_te

    Xv = np.hstack([dA["val"], dB["val"]]).astype(np.float32)
    Xt = np.hstack([dA["test"], dB["test"]]).astype(np.float32)
    np.save(OUT / "val_aud20.npy", Xv)
    np.save(OUT / "test_aud20.npy", Xt)

    base = np.load(V053D_REF / "val_v053d.npy").astype(np.float32)
    s1 = np.load(V053D_REF / "val_s1.npy").astype(np.float32)
    y = np.load(NN / "val/target.npy").astype(np.float32)
    m = np.load(NN / "val/m.npy").astype(np.int64)
    xp = np.load("/data/avito_v045/hivaze_feats/val/xp_imp_c50.npy").astype(np.float32)
    cold = (xp <= 0.01)
    _, _, late_m = val_splits(str(NN))

    sub_names = ["hist", "vt_loo", "pos_loo", "tr_clk", "tr_feed", "contrast", "z_hist", "z_vt", "z_pos", "z_contr"]
    names = [f"U_{n}" for n in sub_names] + [f"H_{n}" for n in sub_names]
    print("\n=== UNBIASED yp-RAO AUDIT: CONE-CENTERED DUAL-SPACE AUDIENCE PERSONAS (20 COLS) ON v053d ===", flush=True)
    for j, nm in enumerate(names):
        za, dqa, zl, zc, dqc = exact_rao(Xv[:, j], base, y, m, late_m, cold)
        zs1, _, _, _, _ = exact_rao(Xv[:, j], s1, y, m, late_m, cold)
        flag = "  <=== GOLD!!" if (abs(za) >= 3.5 or abs(zc) >= 3.5) else ""
        print(f"  {nm:14s} | vs_v053d z={za:+6.2f}σ (dQ≈{dqa:+.5f}) late={zl:+5.2f}σ cold={zc:+6.2f}σ (dQc≈{dqc:+.5f}) | vs_S1 z={zs1:+6.2f}σ{flag}", flush=True)
    print(f"\n[AUDIENCE-v2 COMPLETE in {time.time()-t0:.1f}s -> {OUT}]", flush=True)


if __name__ == "__main__":
    main()
