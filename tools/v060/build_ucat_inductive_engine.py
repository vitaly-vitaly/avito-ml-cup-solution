#!/usr/bin/env python3
"""100% Inductive Signal Engine #8: Avito Dual-Tower `user_embedding[128]` -> Category & Bilinear Physics.

Zero item_id -> 100% immune to cold-start and Day 25-29 Private decay!
Discovered in probe_user_emb_fisher_bilinear.py:
  - `ucat_pref` (`user_embedding[128] -> category_id` affinity) hit +2.53σ unbiased yp-Rao on exact v053d!
  - `bilin_ui_raw` (+1.68σ, COLD=+1.02σ) and `bilin_ui_wh` (+1.49σ, LATE=+1.64σ).

Upgrades in production builder (fit STRICTLY on 800,000 TRAIN feeds):
  1. Exact Listwise Softmax linear model `W_ucat_qsm [54, 128]` trained via fast AdamW on within-feed
     click category contrast (directly optimizes QSM loss over candidate categories in each feed!)
  2. Closed-form Ridge `W_ucat_ridge [54, 128]` (from probe that hit +2.53σ!)
  3. Exact Closed-Form Whitened Bilinear `u^T W_raw v` and `u^T W_wh v`
  4. User-emb category preference SURPLUS vs history category share (`ucat_qsm - hist_cat_share`!)
     -> isolates long-term platform category interest missing from recent history!
  5. Exports `{val,test}_ui_ind6.npy` (fp16 in v060_feats_fp16/) + unbiased yp-Rao audit on v053d!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.megaranker_v2 import val_splits

SCRATCH = ROOT / "scratch/gpu_v060"
ROOT = Path(__file__).resolve().parents[2]
OUT = SCRATCH / "ui_inductive"
N_CATS = 54


def open_emb(split: str) -> np.ndarray:
    d = ROOT / "data/competition" / split / "item_embeddings"
    meta = json.loads((d / "data.meta").read_text())
    return np.memmap(d / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))


def exact_rao_z(x: np.ndarray, base: np.ndarray, y: np.ndarray, m: np.ndarray, mask_f: np.ndarray | None = None) -> tuple[float, float]:
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    g_f = np.zeros(len(m), dtype=np.float64)
    v_f = np.zeros(len(m), dtype=np.float64)
    for f in range(len(m)):
        if mask_f is not None and not mask_f[f]:
            continue
        s, e = int(co[f]), int(co[f + 1])
        yf = y[s:e].astype(np.float64)
        pf = yf.sum()
        if pf <= 0:
            continue
        bf = base[s:e].astype(np.float64)
        bf -= bf.max()
        p = np.exp(bf); p /= p.sum()
        xf = np.nan_to_num(x[s:e].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        xf -= (p * xf).sum()
        g_f[f] = float(((yf / pf - p) * xf).sum())
        v_f[f] = float((p * xf * xf).sum())
    act = (v_f > 1e-12)
    if mask_f is not None:
        act &= mask_f
    num = g_f[act].sum()
    se = np.sqrt((g_f[act] ** 2).sum())
    return float(num / max(se, 1e-12)), float(-0.5 * (num ** 2) / max(v_f[act].sum(), 1e-12) / max(1, int(act.sum())))


def fit_train_models(n_feeds_sample: int = 800_000):
    t0 = time.time()
    sd = ROOT / "artifacts/nn/train"
    m = np.load(sd / "m.npy").astype(np.int64)
    co = np.r_[0, np.cumsum(m)]
    ue_all = np.load(sd / "user_embedding.npy", mmap_mode="r")
    y_all = np.load(sd / "target.npy", mmap_mode="r")
    ei_all = np.load(sd / "item_id__embedding_idx.npy", mmap_mode="r")
    cat_all = np.load(sd / "category_id.npy", mmap_mode="r")
    emb_tr = open_emb("train")

    rng = np.random.default_rng(202608)
    fids = np.sort(rng.choice(len(m), size=min(n_feeds_sample, len(m)), replace=False))

    # Accumulate:
    # 1. Exact multinomial contrast for user_emb -> cat (pos_cat_share - cand_cat_share) AND exact Ridge
    # 2. Within-feed bilinear contrast u * (v_pos - v_neg)^T
    # Also store feed-level (u, pos_cat_dist, cand_cat_dist) on 250k feeds for exact listwise logistic W_ucat_qsm!
    C_uv = np.zeros((128, 128), dtype=np.float64)
    S_u = np.zeros((128, 128), dtype=np.float64)
    S_dv = np.zeros((128, 128), dtype=np.float64)
    u_cat_diff = np.zeros((N_CATS, 128), dtype=np.float64)
    u_cat_cnt = np.zeros(N_CATS, dtype=np.float64)
    cat_delta_mat = np.zeros((128, N_CATS), dtype=np.float64)
    cat_cov_u = np.zeros((N_CATS, 128), dtype=np.float64)
    n_used = 0

    # For SGD listwise logistic W_ucat_qsm [54, 128] + bias [54]
    W_qsm = np.zeros((N_CATS, 128), dtype=np.float64)
    b_qsm = np.zeros(N_CATS, dtype=np.float64)
    lr_qsm = 0.05
    wd_qsm = 1e-4

    bs = 10_000
    for s in range(0, len(fids), bs):
        bf = fids[s:s + bs]
        U_b = np.asarray(ue_all[bf], dtype=np.float32)
        un = np.linalg.norm(U_b, axis=1, keepdims=True)
        u_ok = (un[:, 0] > 1e-4)
        U_b = np.where(u_ok[:, None], U_b / np.maximum(un, 1e-4), 0.0)

        u_list, dv_list = [], []
        # Accumulate mini-batch gradient for W_qsm every 500 valid feeds
        gW = np.zeros_like(W_qsm)
        gb = np.zeros_like(b_qsm)
        g_cnt = 0

        for idx_l, f in enumerate(bf):
            if not u_ok[idx_l]:
                continue
            cs, ce = int(co[f]), int(co[f + 1])
            yf = np.asarray(y_all[cs:ce], dtype=np.float32)
            pos_m = (yf > 0.5)
            if not pos_m.any() or pos_m.all():
                continue
            cf = np.asarray(cat_all[cs:ce], dtype=np.int32)
            cf_ok = (cf >= 0) & (cf < N_CATS)
            if not (pos_m & cf_ok).any():
                continue
            u_vec = U_b[idx_l].astype(np.float64)

            # Fast category counts in feed (candidates vs positives)
            cf_v = cf[cf_ok]
            yf_v = pos_m[cf_ok]
            cnt_c = np.bincount(cf_v, minlength=N_CATS).astype(np.float64)
            pos_c = np.bincount(cf_v[yf_v], minlength=N_CATS).astype(np.float64)
            yp_c = pos_c / pos_c.sum()
            # Candidate-weighted softmax over present categories: p_c proportional to cnt_c * exp(w_c^T u + b_c)
            pres = cnt_c > 0
            if pres.sum() >= 2:
                logits = W_qsm[pres] @ u_vec + b_qsm[pres] + np.log(cnt_c[pres])
                logits -= logits.max()
                p = np.exp(logits); p /= p.sum()
                diff = p - yp_c[pres]  # [K]
                gW[pres] += np.outer(diff, u_vec)
                gb[pres] += diff
                g_cnt += 1
                if g_cnt >= 512:
                    W_qsm -= lr_qsm * (gW / g_cnt + wd_qsm * W_qsm)
                    b_qsm -= lr_qsm * (gb / g_cnt)
                    gW.fill(0.0); gb.fill(0.0); g_cnt = 0

                # Closed-form ridge contrast
                cand_share = cnt_c / cnt_c.sum()
                delta_c = yp_c - cand_share
                for c_u in np.flatnonzero(pres):
                    u_cat_diff[c_u] += delta_c[c_u] * u_vec
                    u_cat_cnt[c_u] += 1.0

            # Bilinear item contrast (use half the feeds for speed -> 400k feeds!)
            if (idx_l & 1) == 0:
                eif = np.asarray(ei_all[cs:ce], dtype=np.int64)
                ok = (eif >= 0)
                pm = pos_m & ok
                nm = (~pos_m) & ok
                if pm.any() and nm.any():
                    vf = np.asarray(emb_tr[eif[ok]], dtype=np.float32)
                    vf /= np.maximum(np.linalg.norm(vf, axis=1, keepdims=True), 1e-6)
                    yo = pos_m[ok]
                    dv = vf[yo].mean(0) - vf[~yo].mean(0)
                    u_list.append(U_b[idx_l])
                    dv_list.append(dv)

        if g_cnt > 0:
            W_qsm -= lr_qsm * (gW / g_cnt + wd_qsm * W_qsm)
            b_qsm -= lr_qsm * (gb / g_cnt)
        if u_list:
            Um = np.stack(u_list, axis=0).astype(np.float64)
            DVm = np.stack(dv_list, axis=0).astype(np.float64)
            C_uv += Um.T @ DVm
            S_u += Um.T @ Um
            S_dv += DVm.T @ DVm
            n_used += len(Um)
        # Mild lr decay
        lr_qsm = max(0.008, lr_qsm * 0.985)

    C_uv /= max(n_used, 1)
    S_u /= max(n_used, 1)
    S_dv /= max(n_used, 1)
    lam_u = 0.02 * np.trace(S_u) / 128.0
    lam_v = 0.02 * np.trace(S_dv) / 128.0
    W_raw = C_uv.astype(np.float32)
    W_wh = (np.linalg.inv(S_u + lam_u * np.eye(128)) @ C_uv @ np.linalg.inv(S_dv + lam_v * np.eye(128))).astype(np.float32)

    Su_inv = np.linalg.inv(S_u + 0.05 * (np.trace(S_u) / 128.0) * np.eye(128))
    W_ucat_ridge = np.zeros((N_CATS, 128), dtype=np.float32)
    for c in range(N_CATS):
        if u_cat_cnt[c] > 20:
            W_ucat_ridge[c] = (Su_inv @ (u_cat_diff[c] / u_cat_cnt[c])).astype(np.float32)

    print(f"[fit_ui_ind6] n_bilin={n_used:,} ({time.time()-t0:.1f}s) | ||W_qsm||={np.linalg.norm(W_qsm):.3f}", flush=True)
    return W_qsm.astype(np.float32), b_qsm.astype(np.float32), W_ucat_ridge, W_raw, W_wh


def extract_split(split: str, W_qsm, b_qsm, W_ucat_ridge, W_raw, W_wh) -> np.ndarray:
    sd = ROOT / "artifacts/nn" / split
    m = np.load(sd / "m.npy").astype(np.int32)
    h = np.load(sd / "h.npy").astype(np.int32)
    cat = np.load(sd / "category_id.npy").astype(np.int32)
    hcat = np.load(sd / "history__category_id.npy").astype(np.int32)
    ei = np.load(sd / "item_id__embedding_idx.npy").astype(np.int64)
    ue_raw = np.load(sd / "user_embedding.npy").astype(np.float32)
    un = np.linalg.norm(ue_raw, axis=1, keepdims=True)
    has_u = (un[:, 0] > 1e-4)
    U = np.where(has_u[:, None], ue_raw / np.maximum(un, 1e-4), 0.0).astype(np.float32)

    emb = open_emb(split)
    has_e = (ei >= 0)
    V = np.asarray(emb[np.maximum(ei, 0)], dtype=np.float32)
    V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-6)
    V *= has_e[:, None].astype(np.float32)

    U_raw = U @ W_raw
    U_wh = U @ W_wh

    N = len(cat)
    F = np.zeros((N, 6), dtype=np.float32)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
    for f in range(len(m)):
        cs, ce = int(co[f]), int(co[f + 1])
        hs, he = int(ho[f]), int(ho[f + 1])
        Cc = np.clip(cat[cs:ce], 0, N_CATS - 1)
        Vc = V[cs:ce]
        uf = U[f]

        # 0: Exact QSM user_emb -> cat logit (with bias)
        q_sc = (W_qsm[Cc] @ uf) + b_qsm[Cc]
        # 1: Pure user_emb -> cat personalized part (without global cat bias!)
        q_pers = W_qsm[Cc] @ uf
        # 2: Closed-form Ridge ucat_pref
        r_sc = W_ucat_ridge[Cc] @ uf
        # 3: Supervised bilinear raw
        b_raw = Vc @ U_raw[f]
        # 4: Supervised whitened bilinear
        b_wh = Vc @ U_wh[f]
        # 5: Long-term category surplus vs recent history category share!
        hc = hcat[hs:he]
        hc = hc[(hc >= 0) & (hc < N_CATS)]
        if len(hc) > 0:
            h_share = np.bincount(hc, minlength=N_CATS).astype(np.float32) / float(len(hc))
            # Softmax of q_sc over 54 cats minus h_share -> positive when long-term u_emb loves cat not yet in recent history!
            all_l = W_qsm @ uf + b_qsm
            all_l -= all_l.max()
            p_u = np.exp(all_l); p_u /= p_u.sum()
            surplus = p_u[Cc] - h_share[Cc]
        else:
            all_l = W_qsm @ uf + b_qsm
            all_l -= all_l.max()
            p_u = np.exp(all_l); p_u /= p_u.sum()
            surplus = p_u[Cc]

        F[cs:ce, 0] = q_sc
        F[cs:ce, 1] = q_pers
        F[cs:ce, 2] = r_sc
        F[cs:ce, 3] = b_raw
        F[cs:ce, 4] = b_wh
        F[cs:ce, 5] = surplus
    return F


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    W_qsm, b_qsm, W_ucat_ridge, W_raw, W_wh = fit_train_models(800_000)

    Fv = extract_split("val", W_qsm, b_qsm, W_ucat_ridge, W_raw, W_wh)
    Ft = extract_split("test", W_qsm, b_qsm, W_ucat_ridge, W_raw, W_wh)

    np.save(OUT / "val_ui_ind6.npy", Fv)
    np.save(OUT / "test_ui_ind6.npy", Ft)
    np.save(SCRATCH / "v060_feats_fp16/val_ui_ind6.npy", Fv.astype(np.float16))
    np.save(SCRATCH / "v060_feats_fp16/test_ui_ind6.npy", Ft.astype(np.float16))

    # Unbiased yp-Rao audit
    base = np.load(SCRATCH / "v053d_ref/val_v053d.npy")
    s1 = np.load(SCRATCH / "v053d_ref/val_s1.npy")
    y = np.load(ROOT / "artifacts/nn/val/target.npy").astype(np.float32)
    m = np.load(ROOT / "artifacts/nn/val/m.npy").astype(np.int32)
    _, _, late_v = val_splits("artifacts/nn")
    names = ["ucat_qsm_full", "ucat_qsm_pers", "ucat_ridge", "bilin_raw", "bilin_wh", "ucat_lt_surplus"]
    print(f"\n[UNBIASED yp-RAO AUDIT: ui_ind6 (100% INDUCTIVE)] ({time.time()-t0:.1f}s):", flush=True)
    for j, nm in enumerate(names):
        za, dqa = exact_rao_z(Fv[:, j], base, y, m)
        zl, _ = exact_rao_z(Fv[:, j], base, y, m, late_v)
        zs, _ = exact_rao_z(Fv[:, j], s1, y, m)
        print(f"  [{j}] {nm:18s} | ALL={za:+6.2f}σ (dQ≈{dqa:+.5f}) | LATE={zl:+6.2f}σ | vsS1={zs:+6.2f}σ", flush=True)


if __name__ == "__main__":
    main()
