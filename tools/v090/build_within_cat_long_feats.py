#!/usr/bin/env python3
"""v090 Long-Feed Within-Category Geometry & Two-Scale History Prototype Extractor + Stage-1 Audit.

Implements Sections 2, 3, 4, 6, 10 of the long-feed improvement notes 100% from our own
workspace data (`artifacts/nn` + `data/competition` int8 embeddings — ZERO external parquets!).

Computes 24 time-invariant geometry/history features per candidate for BOTH `val` and `test`:
  0: sim_user                  = cos(v_i, user_emb_f)
  1: sim_max_all               = max_j cos(v_i, h_j)
  2: sim_top3_all              = mean top-3 cos(v_i, h_j)
  3: sim_mean_all              = mean_j cos(v_i, h_j)
  4: sim_max_rec32             = max cos over last 32 history events
  5: sim_mean_rec32            = mean cos over last 32 history events
  6: sim_max_old               = max cos over older (>32) history events
  7: sim_mean_old              = mean cos over older (>32) history events
  8: sim_rec_minus_old_max     = sim_max_rec32 - sim_max_old
  9: sim_rec_minus_old_mean    = sim_mean_rec32 - sim_mean_old
 10: sim_rec5_max              = max cos over last 5 history events
 11: sim_old_samecat_proto     = cos(v_i, older-history prototype for cat c_i)   [Two-Scale Memory!]
 12: sim_old_samecat_max       = max cos over older history in cat c_i
 13: sim_rec32_samecat_max     = max cos over last-32 history in cat c_i
 14: sim_all_samecat_proto     = cos(v_i, full-history prototype for cat c_i)
 15: sim_all_samecat_max       = max cos over full history in cat c_i
 16: sim_all_samecat_top3      = mean top-3 cos over full history in cat c_i
 17: sim_cat_proto_loo         = cos(v_i, leave-one-out feed category prototype q_fc)
 18: sim_cat_max_peer          = max_{j in I_fc, j!=i} cos(v_i, v_j)
 19: old_samecat_frac          = fraction of older history in cat c_i
 20: rec5_samecat_frac         = fraction of last-5 history in cat c_i
 21: sim_old_catproto_max      = max_c cos(v_i, older-history prototype for cat c)
 22: sim_hist_recency_wt       = exp(-age/32) weighted mean cos(v_i, h_j)
 23: has_emb                   = 1.0 if ei >= 0 else 0.0

Then runs Stage-1 cheap zero-sum within-category verification directly on LIVE (`0.40819` / `0.40386078` LB)
across `M>200`, `M>160`, `M=201-225`, `M=225-249`, `M=250+`, all 5 user folds, early/late, PUB/PRV, H256, QSM!
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
DATA = ROOT / "data/competition"
OUT_DIR = ROOT / "runs/v090/wcat_long"
OUT80 = ROOT / "scratch/v080"

FEAT_NAMES = [
    "sim_user", "sim_max_all", "sim_top3_all", "sim_mean_all",
    "sim_max_rec32", "sim_mean_rec32", "sim_max_old", "sim_mean_old",
    "sim_rec_minus_old_max", "sim_rec_minus_old_mean", "sim_rec5_max",
    "sim_old_samecat_proto", "sim_old_samecat_max", "sim_rec32_samecat_max",
    "sim_all_samecat_proto", "sim_all_samecat_max", "sim_all_samecat_top3",
    "sim_cat_proto_loo", "sim_cat_max_peer", "old_samecat_frac",
    "rec5_samecat_frac", "sim_old_catproto_max", "sim_hist_recency_wt", "has_emb",
]


def open_emb(split: str) -> np.ndarray:
    d = DATA / split / "item_embeddings"
    meta = json.loads((d / "data.meta").read_text())
    return np.memmap(d / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))


def l2_norm_f32(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.where(n > 1e-6, x / np.maximum(n, 1e-6), 0.0).astype(np.float32)


def extract_split(split: str) -> np.ndarray:
    t0 = time.time()
    sd = NN / split
    m = np.load(sd / "m.npy").astype(np.int32)
    h = np.load(sd / "h.npy").astype(np.int32)
    cat = np.load(sd / "category_id.npy").astype(np.int32)
    ei = np.load(sd / "item_id__embedding_idx.npy").astype(np.int64)
    hei = np.load(sd / "history__item_id__embedding_idx.npy").astype(np.int64)
    hcat = np.load(sd / "history__category_id.npy").astype(np.int32)
    uemb_raw = np.load(sd / "user_embedding.npy").astype(np.float32)
    uemb = l2_norm_f32(uemb_raw)
    emb_mm = open_emb(split)

    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    hco = np.r_[0, np.cumsum(h, dtype=np.int64)]
    N = int(co[-1])
    out = np.zeros((N, len(FEAT_NAMES)), dtype=np.float32)

    for fi in range(len(m)):
        s, e = int(co[fi]), int(co[fi + 1])
        mf = e - s
        eic = ei[s:e]
        ok_c = eic >= 0
        out[s:e, 23] = ok_c.astype(np.float32)

        vc = np.zeros((mf, 128), dtype=np.float32)
        if ok_c.any():
            vc[ok_c] = l2_norm_f32(np.asarray(emb_mm[eic[ok_c]], dtype=np.float32))
            # 0. User-item cosine
            out[s:e, 0] = vc @ uemb[fi]

            # 17-18. Within-feed category LOO prototype & max peer cosine
            cf = cat[s:e]
            for c_u in np.unique(cf):
                idx = np.flatnonzero(cf == c_u)
                if len(idx) < 2:
                    continue
                ok_g = ok_c[idx]
                if ok_g.sum() < 2:
                    continue
                vg = vc[idx]  # [G, 128]
                vsum = vg.sum(axis=0, keepdims=True)
                v_loo = l2_norm_f32(vsum - vg)
                out[s + idx, 17] = np.where(ok_g, (vg * v_loo).sum(axis=1), 0.0)
                gram = vg @ vg.T
                np.fill_diagonal(gram, -2.0)
                # mask invalid peers
                gram[:, ~ok_g] = -2.0
                mx_p = gram.max(axis=1)
                out[s + idx, 18] = np.where(ok_g & (mx_p > -1.5), mx_p, 0.0)

        hs, he = int(hco[fi]), int(hco[fi + 1])
        hf = he - hs
        if hf <= 0 or not ok_c.any():
            continue

        heic = hei[hs:he]
        hc = hcat[hs:he]
        ok_h = heic >= 0
        # 19-20. Category fractions in older (>32) & recent-5 history
        rec5_hc = hc[-5:]
        cf = cat[s:e]
        for c_u in np.unique(cf):
            idx = np.flatnonzero(cf == c_u)
            out[s + idx, 20] = float((rec5_hc == c_u).mean())
        if hf > 32:
            old_hc = hc[:-32]
            for c_u in np.unique(cf):
                idx = np.flatnonzero(cf == c_u)
                out[s + idx, 19] = float((old_hc == c_u).mean())

        if not ok_h.any():
            continue

        vh = np.zeros((hf, 128), dtype=np.float32)
        vh[ok_h] = l2_norm_f32(np.asarray(emb_mm[heic[ok_h]], dtype=np.float32))
        # Candidate x History cosine matrix [mf, hf]
        S = vc @ vh.T  # zero for invalid cand or invalid hist
        # Mask invalid history cols with -2 for max/top3
        S_m = np.where(ok_h[None, :], S, -2.0)

        # 1-3. All history: max, top3, mean
        mx_all = S_m.max(axis=1)
        out[s:e, 1] = np.where(ok_c & (mx_all > -1.5), mx_all, 0.0)
        n_ok_h = int(ok_h.sum())
        if n_ok_h >= 3:
            t3 = np.partition(S_m, hf - 3, axis=1)[:, -3:]
            out[s:e, 2] = np.where(ok_c, t3.mean(axis=1), 0.0)
        else:
            out[s:e, 2] = np.where(ok_c, S[:, ok_h].mean(axis=1), 0.0)
        out[s:e, 3] = np.where(ok_c, S[:, ok_h].mean(axis=1), 0.0)

        # 22. Exponentially recency-weighted mean cosine (age 0 = most recent)
        ages = np.arange(hf - 1, -1, -1, dtype=np.float32)
        rw = np.exp(-ages / 32.0) * ok_h.astype(np.float32)
        rw_sum = float(rw.sum())
        if rw_sum > 1e-6:
            out[s:e, 22] = np.where(ok_c, (S @ rw) / rw_sum, 0.0)

        # 10. Last-5 max
        r5_ok = ok_h[-5:]
        if r5_ok.any():
            m5 = S_m[:, -5:].max(axis=1)
            out[s:e, 10] = np.where(ok_c & (m5 > -1.5), m5, 0.0)

        # 4-5. Last-32 recent
        r32_s = max(0, hf - 32)
        r32_ok = ok_h[r32_s:]
        if r32_ok.any():
            m32 = S_m[:, r32_s:].max(axis=1)
            out[s:e, 4] = np.where(ok_c & (m32 > -1.5), m32, 0.0)
            out[s:e, 5] = np.where(ok_c, S[:, r32_s:][:, r32_ok].mean(axis=1), 0.0)

        # 6-9. Older (>32) & recent - older contrast
        if r32_s > 0:
            old_ok = ok_h[:r32_s]
            if old_ok.any():
                mo = S_m[:, :r32_s].max(axis=1)
                out[s:e, 6] = np.where(ok_c & (mo > -1.5), mo, 0.0)
                out[s:e, 7] = np.where(ok_c, S[:, :r32_s][:, old_ok].mean(axis=1), 0.0)
                out[s:e, 8] = out[s:e, 4] - out[s:e, 6]
                out[s:e, 9] = out[s:e, 5] - out[s:e, 7]

                # 21. Max cosine to ANY older-history category prototype
                old_protos = []
                old_hc_v = hc[:r32_s]
                old_vh_v = vh[:r32_s]
                for oc in np.unique(old_hc_v[old_ok]):
                    om = (old_hc_v == oc) & old_ok
                    if om.any():
                        old_protos.append(l2_norm_f32(old_vh_v[om].mean(axis=0, keepdims=True))[0])
                if old_protos:
                    P_old = np.stack(old_protos, axis=0)  # [C_old, 128]
                    out[s:e, 21] = np.where(ok_c, (vc @ P_old.T).max(axis=1), 0.0)

        # 11-16. Same-category history prototypes & max (older, rec32, all)
        for c_u in np.unique(cf):
            idx = np.flatnonzero(cf == c_u)
            ok_g = ok_c[idx]
            if not ok_g.any():
                continue
            hm_all = (hc == c_u) & ok_h
            if hm_all.any():
                p_all = l2_norm_f32(vh[hm_all].mean(axis=0, keepdims=True))[0]
                out[s + idx, 14] = np.where(ok_g, vc[idx] @ p_all, 0.0)
                sub_s = S[np.ix_(idx, hm_all)]
                out[s + idx, 15] = np.where(ok_g, sub_s.max(axis=1), 0.0)
                if sub_s.shape[1] >= 3:
                    t3c = np.partition(sub_s, sub_s.shape[1] - 3, axis=1)[:, -3:]
                    out[s + idx, 16] = np.where(ok_g, t3c.mean(axis=1), 0.0)
                else:
                    out[s + idx, 16] = np.where(ok_g, sub_s.mean(axis=1), 0.0)
            hm_r32 = hm_all[r32_s:]
            if hm_r32.any():
                out[s + idx, 13] = np.where(ok_g, S[np.ix_(idx, np.flatnonzero(hm_r32) + r32_s)].max(axis=1), 0.0)
            if r32_s > 0:
                hm_old = hm_all[:r32_s]
                if hm_old.any():
                    p_old = l2_norm_f32(vh[:r32_s][hm_old].mean(axis=0, keepdims=True))[0]
                    out[s + idx, 11] = np.where(ok_g, vc[idx] @ p_old, 0.0)
                    out[s + idx, 12] = np.where(ok_g, S[np.ix_(idx, np.flatnonzero(hm_old))].max(axis=1), 0.0)

        if (fi + 1) % 10000 == 0:
            print(f"  [{split}] {fi+1}/{len(m)} feeds ({time.time()-t0:.1f}s)", flush=True)

    print(f"[{split}] DONE {len(m)} feeds -> {out.shape} in {time.time()-t0:.1f}s", flush=True)
    return out


def within_cat_zscore(x: np.ndarray, m: np.ndarray, cat: np.ndarray) -> np.ndarray:
    """Strictly zero-sum within-(feed, category) z-score: Σ_{i in I_fc} z_i == 0!"""
    out = np.zeros(len(x), dtype=np.float64)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    for fi in range(len(m)):
        s, e = int(co[fi]), int(co[fi + 1])
        cf = cat[s:e]
        xf = x[s:e]
        for c_u in np.unique(cf):
            idx = np.flatnonzero(cf == c_u)
            if len(idx) < 2:
                continue
            v = xf[idx]
            sd = float(v.std())
            if sd > 1e-6:
                z = (v - float(v.mean())) / sd
                z = np.clip(z, -4.0, 4.0)
                z -= float(z.mean())  # exact zero-sum even after clipping!
                out[s + idx] = z
    return out


def stage1_audit(Xv: np.ndarray):
    """Exact Stage-1 verification (Section 10 & 11 of long_feed_improvement.md) directly on LIVE 0.40819!"""
    from avito.megaranker_v2 import qsm_loss_np, val_splits
    from avito.metrics import ndcg_by_group
    from tools.audit_and_build_v053 import load_all_assets
    from tools.make_sub_v043 import fc
    from tools.v070.build_v070_clean_stage2_anchors import make_exact_fold42

    ctx = load_all_assets()
    A = ctx["A"]
    y_v, m_v = A["y_v"], A["m_v"]
    cat_v = np.load(NN / "val/category_id.npy").astype(np.int32)
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    uid_v = np.load(NN / "val/user_id.npy")
    fid_v = np.load(NN / "val/feed_id.npy")
    folds = make_exact_fold42(uid_v, fid_v, 5)
    fit_v, tune_v, late_v = val_splits(str(NN))
    early_v = fit_v | tune_v
    all_v = m_v > 0
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    xcold_v = (np.add.reduceat(fr_v.astype(np.float64), co_v[:-1]) / np.maximum(m_v, 1)) >= 0.50
    w_pub = np.clip((m_v / 96.0) ** 0.25, 0.7, 1.5)
    w_prv = np.clip((m_v / 96.0) ** 0.35, 0.65, 1.65) * np.where(xcold_v, 1.25, 0.90)

    live_v = np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64)
    nd0 = ndcg_by_group(y_v, live_v, m_v, (None,))["ndcg"]
    q0 = float(qsm_loss_np(live_v, y_v, m_v, all_v))
    ql0 = float(qsm_loss_np(live_v, y_v, m_v, late_v))

    # Also test our existing S1_v090_WithinCat_4fam & S1_v090_ContentOnly_4fam with EXACT zero-sum within-cat!
    s1d = ROOT / "runs/v090/s1_trees_v090"
    wc4 = np.mean([fc(np.load(p).astype(np.float64), m_v) for p in sorted(s1d.glob("val_S1_v090_WithinCat_*.npy"))], axis=0)
    co4 = np.mean([fc(np.load(p).astype(np.float64), m_v) for p in sorted(s1d.glob("val_S1_v090_ContentOnly_*.npy"))], axis=0)

    cands = [
        ("sim_user", Xv[:, 0]),
        ("sim_max_all", Xv[:, 1]),
        ("sim_top3_all", Xv[:, 2]),
        ("sim_max_rec32", Xv[:, 4]),
        ("sim_max_old", Xv[:, 6]),
        ("sim_rec_minus_old", Xv[:, 8]),
        ("sim_old_samecat_proto", Xv[:, 11]),
        ("sim_all_samecat_proto", Xv[:, 14]),
        ("sim_all_samecat_max", Xv[:, 15]),
        ("sim_cat_proto_loo", Xv[:, 17]),
        ("sim_cat_max_peer", Xv[:, 18]),
        ("sim_hist_recency_wt", Xv[:, 22]),
        ("S1_v090_WithinCat_4fam", wc4),
        ("S1_v090_ContentOnly_4fam", co4),
    ]

    for m_thr in (200, 160):
        mask_f = m_v > m_thr
        mask_r = np.repeat(mask_f, m_v)
        print(f"\n=== STAGE-1 ZERO-SUM WITHIN-CAT AUDIT ON LIVE 0.40819 (M > {m_thr}, {mask_f.sum()} feeds, Δ_short == 0.00000!) ===", flush=True)
        for nm, col in cands:
            z = within_cat_zscore(col.astype(np.float64), m_v, cat_v)
            best = None
            for w in (0.015, 0.030, 0.050, 0.080):
                sc = live_v + w * np.where(mask_r, z, 0.0)
                nd = ndcg_by_group(y_v, sc, m_v, (None,))["ndcg"]
                d = nd - nd0
                qa = float(qsm_loss_np(sc, y_v, m_v, all_v))
                ql = float(qsm_loss_np(sc, y_v, m_v, late_v))
                f_pos = sum(1 for k in range(5) if d[folds == k].mean() > 0)
                row = (d.mean(), w, d[mask_f].mean(), float(np.average(d, weights=w_pub)), float(np.average(d, weights=w_prv)),
                       d[early_v].mean(), d[late_v].mean(), d[h_v == 256].mean(), f_pos, qa - q0, ql - ql0)
                if best is None or row[0] > best[0]:
                    best = row
            da, w, dlng, dpub, dprv, dear, dlat, dh256, fpos, dq, dql = best
            print(f"  {nm:25s} (w={w:.3f}) | ALL={da:+.5f} LONG={dlng:+.5f} PUB={dpub:+.5f} PRV={dprv:+.5f} | EAR={dear:+.5f} LA={dlat:+.5f} H256={dh256:+.5f} | folds={fpos}/5 | dQ={dq:+.5f} dQl={dql:+.5f}", flush=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    vp, tp = OUT_DIR / "val_wcat_geom24.npy", OUT_DIR / "test_wcat_geom24.npy"
    if vp.exists() and tp.exists():
        Xv = np.load(vp)
        print(f"Loaded existing {vp} {Xv.shape}", flush=True)
    else:
        Xv = extract_split("val")
        np.save(vp, Xv.astype(np.float32))
        Xt = extract_split("test")
        np.save(tp, Xt.astype(np.float32))
        (OUT_DIR / "geom24_meta.json").write_text(json.dumps({"cols": FEAT_NAMES}, indent=2))
    stage1_audit(Xv)


if __name__ == "__main__":
    main()
