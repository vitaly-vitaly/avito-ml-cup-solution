#!/usr/bin/env python3
"""100.000% STRICT ZERO-FUTURE-LEAK AudiencePersona-v3 (Cone-Centered Dual-Space User + History Personas).

Zero val/test history leak! Zero test->val leak!
  - s_tr_hist:       STRICTLY train histories ONLY (583.6M, 100% past!)
  - s_tr_clk:        STRICTLY train clicks ONLY (y==1, 100% past!)
  - s_tr_feed:       STRICTLY train feeds ONLY (246.7M, pos-weighted, 100% past!)
  - s_same_sp_feed:  STRICTLY SAME-SPLIT unlabeled feeds ONLY, LOO (val sees ONLY other val feeds;
                     test sees ONLY other test feeds; ZERO val/test histories!)

Saves strict val_aud_strict20.npy & test_aud_strict20.npy + exact unbiased yp-Rao ON TOP OF exact v053d!
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from avito.megaranker_v2 import val_splits
from probe_audience_v2_centered import (
    MAX_IID,
    NN,
    V053D_REF,
    accum_into,
    build_centered_hist_centroids,
    exact_rao,
    load_centered_uemb,
    norm_rows,
)

OUT = Path(__file__).resolve().parents[2] / "scratch/gpu_v060/audience_v3_strict"


def build_strict_space(space_tag: str, v_tr, ok_tr, v_va, ok_va, v_te, ok_te, lut: np.ndarray, n_V: int):
    t0 = time.time()
    s_tr_f = np.zeros((n_V, 128), dtype=np.float32); w_tr_f = np.zeros(n_V, dtype=np.float32)
    s_tr_c = np.zeros((n_V, 128), dtype=np.float32); w_tr_c = np.zeros(n_V, dtype=np.float32)
    s_tr_h = np.zeros((n_V, 128), dtype=np.float32); w_tr_h = np.zeros(n_V, dtype=np.float32)

    # 1. STRICTLY past train feeds + train clicks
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

    # 2. STRICTLY past train histories ONLY (ZERO val or test histories!)
    sh = np.load(NN / "train/h.npy")
    ho = np.r_[0, np.cumsum(sh, dtype=np.int64)]
    hi_mm = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
    es_mm = np.load(NN / "train/history__event_source.npy", mmap_mode="r")
    et_mm = np.load(NN / "train/history__event_type.npy", mmap_mode="r")
    for f0 in range(0, len(sh), CH_F):
        f1 = min(len(sh), f0 + CH_F)
        hs, he = int(ho[f0]), int(ho[f1])
        mv = lut[np.asarray(hi_mm[hs:he], dtype=np.int32)]
        ok = mv >= 0
        if not ok.any(): continue
        fl = np.repeat(np.arange(f0, f1, dtype=np.int32), sh[f0:f1])[ok]
        uok = ok_tr[fl]
        if not uok.any(): continue
        mv = mv[ok][uok]; fl = fl[uok]
        es = np.asarray(es_mm[hs:he], dtype=np.int8)[ok][uok]
        et = np.asarray(et_mm[hs:he], dtype=np.int8)[ok][uok]
        accum_into(s_tr_h, w_tr_h, mv, fl, v_tr, (1.0 + 0.5 * (es == 1) + 0.5 * (et == 1)).astype(np.float32))

    u_trf_n = norm_rows(s_tr_f)
    u_trc_n = norm_rows(s_tr_c)
    u_trh_n = norm_rows(s_tr_h)

    # 3. Extract STRICTLY SAME-SPLIT LOO unlabeled feed persona + train-only personas!
    out_d = {}
    for sp, v_sp, ok_sp in (("val", v_va, ok_va), ("test", v_te, ok_te)):
        sm = np.load(NN / sp / "m.npy").astype(np.int64)
        co = np.r_[0, np.cumsum(sm, dtype=np.int64)]
        mv = lut[np.load(NN / sp / "item_id.npy")]
        fl = np.repeat(np.arange(len(sm), dtype=np.int32), sm)
        uok_all = ok_sp[fl]

        # Same-split unlabeled feed sum ONLY (val never sees test; test never sees val!)
        s_sp = np.zeros((n_V, 128), dtype=np.float32); w_sp = np.zeros(n_V, dtype=np.float32)
        accum_into(s_sp, w_sp, mv[uok_all], fl[uok_all], v_sp, None)

        s_pos = s_tr_h + 1.5 * s_sp + 2.0 * s_tr_c
        w_pos = w_tr_h + 1.5 * w_sp + 2.0 * w_tr_c

        N = len(mv)
        out = np.zeros((N, 10), dtype=np.float32)
        for i in range(0, N, 300_000):
            j = min(N, i + 300_000)
            v = mv[i:j]; f = fl[i:j]
            uf = v_sp[f]; uok = ok_sp[f].astype(np.float32)
            out[i:j, 0] = np.einsum("bd,bd->b", uf, u_trh_n[v])
            sv = s_sp[v] - uf * uok[:, None]
            wv = np.maximum(0.0, w_sp[v] - uok)
            sn = np.linalg.norm(sv, axis=1, keepdims=True)
            out[i:j, 1] = np.where((wv >= 1.0) & (sn[:, 0] > 1e-4), np.einsum("bd,bd->b", uf, sv / np.maximum(sn, 1e-4)), 0.0)

            sp_v = s_pos[v] - 1.5 * uf * uok[:, None]
            wp_v = np.maximum(0.0, w_pos[v] - 1.5 * uok)
            sp_n = np.linalg.norm(sp_v, axis=1, keepdims=True)
            out[i:j, 2] = np.where((wp_v >= 0.9) & (sp_n[:, 0] > 1e-4), np.einsum("bd,bd->b", uf, sp_v / np.maximum(sp_n, 1e-4)), 0.0)

            out[i:j, 3] = np.einsum("bd,bd->b", uf, u_trc_n[v])
            out[i:j, 4] = np.einsum("bd,bd->b", uf, u_trf_n[v])
            out[i:j, 5] = out[i:j, 2] - 0.5 * out[i:j, 4]

        for f in range(len(sm)):
            s, e = int(co[f]), int(co[f + 1])
            blk = out[s:e, [0, 1, 2, 5]]
            mu = blk.mean(0, keepdims=True); sd = np.maximum(blk.std(0, keepdims=True), 1e-4)
            out[s:e, 6:10] = np.clip((blk - mu) / sd, -5.0, 5.0)
        out_d[sp] = out
    print(f"[strict_aud {space_tag}] done in {time.time()-t0:.1f}s | nz_sp_loo v/t={(out_d['val'][:,1]!=0).mean():.3f}/{(out_d['test'][:,1]!=0).mean():.3f}", flush=True)
    return out_d


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    v_ci = np.load(NN / "val/item_id.npy"); t_ci = np.load(NN / "test/item_id.npy")
    vocab = np.unique(np.concatenate([v_ci, t_ci]))
    n_V = len(vocab)
    lut = np.full(MAX_IID, -1, dtype=np.int32); lut[vocab] = np.arange(n_V, dtype=np.int32)

    u_tr, ok_utr, mu_u = load_centered_uemb("train")
    u_va, ok_uva, _ = load_centered_uemb("val", mu_u)
    u_te, ok_ute, _ = load_centered_uemb("test", mu_u)
    dA = build_strict_space("U_STRICT", u_tr, ok_utr, u_va, ok_uva, u_te, ok_ute, lut, n_V)
    del u_tr, u_va, u_te

    h_tr, ok_htr, mu_i = build_centered_hist_centroids("train")
    h_va, ok_hva, _ = build_centered_hist_centroids("val", mu_i)
    h_te, ok_hte, _ = build_centered_hist_centroids("test", mu_i)
    dB = build_strict_space("H_STRICT", h_tr, ok_htr, h_va, ok_hva, h_te, ok_hte, lut, n_V)
    del h_tr, h_va, h_te

    Xv = np.hstack([dA["val"], dB["val"]]).astype(np.float32)
    Xt = np.hstack([dA["test"], dB["test"]]).astype(np.float32)
    np.save(OUT / "val_aud_strict20.npy", Xv)
    np.save(OUT / "test_aud_strict20.npy", Xt)

    base = np.load(V053D_REF / "val_v053d.npy").astype(np.float32)
    s1 = np.load(V053D_REF / "val_s1.npy").astype(np.float32)
    y = np.load(NN / "val/target.npy").astype(np.float32)
    m = np.load(NN / "val/m.npy").astype(np.int64)
    xp = np.load("/data/avito_v045/hivaze_feats/val/xp_imp_c50.npy").astype(np.float32)
    cold = (xp <= 0.01)
    _, _, late_m = val_splits(str(NN))

    sub_names = ["tr_hist", "sp_feed_loo", "pos_loo", "tr_clk", "tr_feed", "contrast", "z_trh", "z_sploo", "z_pos", "z_contr"]
    names = [f"U_{n}" for n in sub_names] + [f"H_{n}" for n in sub_names]
    print("\n=== 100% STRICT ZERO-LEAK yp-RAO: AUDIENCE PERSONAS (20 COLS) ON v053d ===", flush=True)
    for j, nm in enumerate(names):
        za, dqa, zl, zc, dqc = exact_rao(Xv[:, j], base, y, m, late_m, cold)
        zs1, _, _, _, _ = exact_rao(Xv[:, j], s1, y, m, late_m, cold)
        flag = "  <=== REAL GOLD!!" if (abs(za) >= 3.0 or abs(zc) >= 3.0) else ""
        print(f"  {nm:14s} | vs_v053d z={za:+6.2f}σ (dQ≈{dqa:+.5f}) late={zl:+5.2f}σ cold={zc:+6.2f}σ (dQc≈{dqc:+.5f}) | vs_S1 z={zs1:+6.2f}σ{flag}", flush=True)
    print(f"\n[STRICT AUDIENCE-v3 DONE in {time.time()-t0:.1f}s -> {OUT}]", flush=True)


if __name__ == "__main__":
    main()
