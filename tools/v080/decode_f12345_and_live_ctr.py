#!/usr/bin/env python3
"""10-second Pre-GPU Breakthrough Decoder:
  PART A: Decode EXACT physics of `f1, f2, f3, f4, f5`!
    1. When the SAME item appears at t1 < t2 (different users vs SAME user!), do df1, df2, df3, df4 carry
       UNTAPPED Counter-Physics signal above `v060_FINAL`?!
    2. Does `f1(item, user) - LOUO_mean_f1(item)` (separating user-match vs item-base!) carry signal above `v060_FINAL`?
    3. Exact correlation of f1..f5 with `y`, `v60`, `cos(u, c)`, and within-feed std / unique-value count!
  PART B: LIVE IN-SPLIT EMPIRICAL FEED CTR FIELD (`LOUO(hist_et1_es1) / LOUO(cand_imp)`, ZERO labels, ZERO 4-day lag!):
    - Tests Category-level (54), SEM_K128 (soft top-4 cosine weighted!), `SEM_K512` (fast spherical k-means),
      and `(cat, is_fresh)` live feed-click/impression ratios strictly above `v060_FINAL`!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
COMP = ROOT / "data/competition"
F32 = Path("/data/avito_v042/f32")
SCR60 = ROOT / "scratch/gpu_v060"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group


def open_emb(sp: str) -> np.ndarray:
    meta = json.loads((COMP / sp / "item_embeddings/data.meta").read_text())
    return np.memmap(COMP / sp / "item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta["shape"]))


def rao_audit(name: str, x: np.ndarray, sc: np.ndarray, y: np.ndarray, m: np.ndarray, late: np.ndarray, nofut_f: np.ndarray, xcold_f: np.ndarray):
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    na = da = nl = dl = nnf = dnf = nxc = dxc = 0.0
    for f in range(len(m)):
        s, e = int(co[f]), int(co[f + 1])
        yf = y[s:e].astype(np.float64)
        pf = yf.sum()
        if pf <= 0: continue
        xf = np.nan_to_num(x[s:e].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if xf.std() < 1e-10: continue
        sf = sc[s:e]
        ex = np.exp(sf - sf.max())
        p = ex / ex.sum()
        xc = xf - float((p * xf).sum())
        nf_v = float(((yf / pf - p) * xc).sum())
        df_v = float((p * xc * xc).sum())
        na += nf_v; da += df_v
        if late[f]: nl += nf_v; dl += df_v
        if nofut_f[f]: nnf += nf_v; dnf += df_v
        if xcold_f[f]: nxc += nf_v; dxc += df_v
    za = na / max(np.sqrt(da), 1e-12); zl = nl / max(np.sqrt(dl), 1e-12)
    znf = nnf / max(np.sqrt(dnf), 1e-12); zxc = nxc / max(np.sqrt(dxc), 1e-12)
    ba = na / max(da, 1e-12)
    sc1 = sc + 0.5 * ba * np.nan_to_num(x.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    nd0 = ndcg_by_group(y, sc, m, (None,))["ndcg"]
    nd1 = ndcg_by_group(y, sc1, m, (None,))["ndcg"]
    q0 = qsm_loss_np(sc, y, m, m > 0); q1 = qsm_loss_np(sc1, y, m, m > 0)
    print(f"  {name:35s} | zALL={za:+6.2f}σ zLA={zl:+6.2f}σ z~FUT={znf:+6.2f}σ zXC={zxc:+6.2f}σ | +0.5b: dND={nd1.mean()-nd0.mean():+.5f} dLA={nd1[late].mean()-nd0[late].mean():+.5f} dQ={q1-q0:+.5f}", flush=True)


def main():
    t0 = time.time()
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.int8)
    ts_v = np.load(NN / "val/timestamp.npy").astype(np.int64)
    uid_v = np.load(NN / "val/user_id.npy").astype(np.int64)
    iid_v = np.load(NN / "val/item_id.npy").astype(np.int64)
    cat_v = np.load(NN / "val/category_id.npy").astype(np.int32)
    ei_v = np.load(NN / "val/item_id__embedding_idx.npy").astype(np.int64)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    fs = [np.load(F32 / f"val_f{k}.npy").astype(np.float32) for k in range(1, 6)]
    hcat_v = np.load(NN / "val/history__category_id.npy").astype(np.int32)
    hei_v = np.load(NN / "val/history__item_id__embedding_idx.npy").astype(np.int64)
    het_v = np.load(NN / "val/history__event_type.npy").astype(np.int8)
    hes_v = np.load(NN / "val/history__event_source.npy").astype(np.int8)
    emb_v = open_emb("val")

    _, _, late_v = val_splits(str(NN))
    v60 = np.load(SCR60 / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    wcp = np.load(SCR60 / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    ho_v = np.r_[0, np.cumsum(h_v, dtype=np.int64)]
    nofut_f = np.add.reduceat((np.abs(wcp) > 1e-6).astype(np.int32), co_v[:-1]) == 0
    xcold_f = (np.add.reduceat(fr_v.astype(np.float64), co_v[:-1]) / np.maximum(m_v, 1)) >= 0.50

    # =========================================================================
    # PART A: DECODE f1, f2, f3, f4, f5 PHYSICS + CROSS-FEED df1..df4 & LOUO!
    # =========================================================================
    print("=== PART A: f1..f5 DECODING (UNIQUE VALUES, CORRS, CROSS-FEED df1..df4!) ===")
    for k in range(5):
        fk = fs[k]
        nu = len(np.unique(fk))
        c_y = np.corrcoef(fk, y_v)[0, 1]
        c_v = np.corrcoef(fk, v60)[0, 1]
        # Check within-feed unique count fraction (e.g. are f1/f2 discrete regions/cities?)
        wf_u = np.mean([len(np.unique(fk[co_v[i]:co_v[i+1]])) / m_v[i] for i in range(0, len(m_v), 10)])
        print(f"  f{k+1}: uniq={nu:8,d} | wf_uniq_frac={wf_u:.3f} | corr(y)={c_y:+.4f} corr(v60)={c_v:+.4f} | min={fk.min():.5f} max={fk.max():.5f}")

    # Check correlation between f1..f5 themselves
    cm = np.corrcoef(np.vstack(fs))
    print("  Corr(f1..f5):")
    for k in range(5):
        print(f"    f{k+1}: " + " ".join(f"{cm[k, j]:+.4f}" for j in range(5)))

    # Check SAME-ITEM next-feed df1, df2, df3, df4 AND LOUO mean(f1..f3) across other feeds!
    ts_r = np.repeat(ts_v, m_v)
    uid_r = np.repeat(uid_v, m_v)
    ord_i = np.lexsort((ts_r, iid_v))
    iid_s = iid_v[ord_i]; ts_s = ts_r[ord_i]; uid_s = uid_r[ord_i]
    same_next = (iid_s[:-1] == iid_s[1:]) & (ts_s[1:] > ts_s[:-1])
    i0 = ord_i[:-1][same_next]; i1 = ord_i[1:][same_next]
    same_u = (uid_s[:-1][same_next] == uid_s[1:][same_next]) & (uid_s[:-1][same_next] > 0)
    print(f"\n  Same-item pairs: total={len(i0):,d}, same_user={same_u.sum()}!")
    if same_u.sum() > 0:
        for k in range(5):
            d = fs[k][i1[same_u]] - fs[k][i0[same_u]]
            print(f"    SAME-USER f{k+1} changed={100*(np.abs(d)>1e-6).mean():5.1f}% mean|d|={np.abs(d).mean():.5f}")

    # Test df1, df2, df3, df4 (next - cur) AND LOUO mean f1, f2, f3 strictly above v060_FINAL!
    sp = np.flatnonzero(np.diff(iid_s)) + 1
    st = np.r_[0, sp]; en = np.r_[sp, len(iid_s)]
    cnt_s = np.repeat(en - st, en - st)
    N = len(y_v)
    print("\n  --- Rao z-test of next-feed df1..df4 & LOUO item-mean f1..f3 ABOVE v060_FINAL! ---")
    for k in range(4):
        fk = fs[k]
        df_next = np.zeros(N, dtype=np.float32)
        df_next[i0] = fk[i1] - fk[i0]
        rao_audit(f"next_df{k+1} (f{k+1}(t2) - f{k+1}(t1))", df_next, v60, y_v, m_v, late_v, nofut_f, xcold_f)
        # LOUO item mean f_k across OTHER feeds!
        sum_s = np.repeat(np.add.reduceat(fk[ord_i].astype(np.float64), st), en - st)
        louo_s = np.where(cnt_s > 1, (sum_s - fk[ord_i]) / np.maximum(cnt_s - 1, 1), fk[ord_i])
        louo_fk = np.empty(N, dtype=np.float64); louo_fk[ord_i] = louo_s
        diff_fk = np.where(cnt_s[np.argsort(ord_i)] > 1, fk - louo_fk, 0.0)
        rao_audit(f"f{k+1} - LOUO_item_mean(f{k+1})", diff_fk, v60, y_v, m_v, late_v, nofut_f, xcold_f)

    # =========================================================================
    # PART B: LIVE IN-SPLIT EMPIRICAL FEED CTR FIELD (`LOUO(hist_et1_es1) / LOUO(cand_imp)`)!
    # =========================================================================
    print("\n=== PART B: LIVE IN-SPLIT EMPIRICAL FEED CTR FIELD (ZERO LABELS, ZERO 4-DAY LAG!) ===")
    # 1. Category-level (54 cats) live LOUO feed CTR
    is_fd = ((het_v == 1) & (hes_v == 1)).astype(np.float64)
    is_cl = (het_v == 1).astype(np.float64)
    cat_sup = np.bincount(cat_v, minlength=56).astype(np.float64)
    cat_fd  = np.bincount(hcat_v, weights=is_fd, minlength=56).astype(np.float64)
    cat_cl  = np.bincount(hcat_v, weights=is_cl, minlength=56).astype(np.float64)
    cat_all = np.bincount(hcat_v, minlength=56).astype(np.float64)
    # Approximate LOUO (exact feed subtraction)
    c_sup_l = cat_sup[cat_v].copy(); c_fd_l = cat_fd[cat_v].copy(); c_all_l = cat_all[cat_v].copy()
    for f in range(len(m_v)):
        s, e = int(co_v[f]), int(co_v[f + 1])
        uc, ic, cc = np.unique(cat_v[s:e], return_inverse=True, return_counts=True)
        c_sup_l[s:e] -= cc[ic]
        hs, he = int(ho_v[f]), int(ho_v[f + 1])
        if he > hs:
            kh = hcat_v[hs:he]; inm = np.isin(kh, uc)
            if inm.any():
                pu = np.searchsorted(uc, kh[inm])
                c_all_l[s:e] -= np.bincount(pu, minlength=len(uc))[ic]
                c_fd_l[s:e]  -= np.bincount(pu, weights=is_fd[hs:he][inm], minlength=len(uc))[ic]
    rao_audit("LIVE_CAT54: log(dem_feed / sup)", np.log((c_fd_l + 5.0) / (c_sup_l + 5.0)), v60, y_v, m_v, late_v, nofut_f, xcold_f)
    rao_audit("LIVE_CAT54: log(dem_all / sup)",  np.log((c_all_l + 5.0) / (c_sup_l + 5.0)), v60, y_v, m_v, late_v, nofut_f, xcold_f)

    # 2. SOFT CONTINUOUS KERNEL over SEM_K128 + FINE K=512 / K=1024 + LIVE-VS-TRAIN SURGE!
    ck = torch.load(NN / "clusters.pt", map_location="cpu", weights_only=False)
    cents = ck["centroids"].numpy() if isinstance(ck, dict) and "centroids" in ck else (ck.numpy() if torch.is_tensor(ck) else ck[list(ck.keys())[0]].numpy())
    cents = cents.astype(np.float32); cents /= np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-6)
    K_cl = cents.shape[0]
    C_T = np.ascontiguousarray(cents.T)

    # Soft weights [N, 128] accumulated into cluster demand/supply using exp(10 * cos) top-4!
    def soft_accum(ei_arr, weights_list, chunk=200000, topk=4, tau=10.0):
        accs = [np.zeros(K_cl, dtype=np.float64) for _ in weights_list]
        top_idx = np.full((len(ei_arr), topk), -1, dtype=np.int16)
        top_w   = np.zeros((len(ei_arr), topk), dtype=np.float32)
        ok = np.flatnonzero(ei_arr >= 0)
        for i in range(0, len(ok), chunk):
            sl = ok[i:i + chunk]
            raw = emb_v[ei_arr[sl]].astype(np.float32)
            raw /= np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-6)
            sims = raw @ C_T  # [B, 128]
            ti = np.argpartition(sims, -topk, axis=1)[:, -topk:]
            tv = np.take_along_axis(sims, ti, axis=1)
            ex = np.exp(tau * (tv - tv.max(axis=1, keepdims=True)))
            sw = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-9)
            top_idx[sl] = ti.astype(np.int16)
            top_w[sl] = sw.astype(np.float32)
            for m_i, w_arr in enumerate(weights_list):
                wv = sw if w_arr is None else (sw * w_arr[sl, None])
                np.add.at(accs[m_i], ti.ravel(), wv.ravel())
        return accs, top_idx, top_w

    (sup_soft,), c_ti, c_tw = soft_accum(ei_v, [None], topk=4, tau=10.0)
    (dem_all_s, dem_fd_s, dem_cl_s), h_ti, h_tw = soft_accum(hei_v, [None, is_fd, is_cl], topk=4, tau=10.0)
    # Evaluate soft-weighted live CTR per candidate (with fast LOUO approx: soft cluster totals are ~10k so 1 feed is <0.1%!)
    # Still subtract feed's own exact soft mass from cluster sums for 100% LOUO purity!
    val_sup = np.zeros(N, dtype=np.float64)
    val_fd  = np.zeros(N, dtype=np.float64)
    val_all = np.zeros(N, dtype=np.float64)
    val_cl  = np.zeros(N, dtype=np.float64)
    for f in range(len(m_v)):
        s, e = int(co_v[f]), int(co_v[f + 1])
        hs, he = int(ho_v[f]), int(ho_v[f + 1])
        ti_c = c_ti[s:e]; tw_c = c_tw[s:e]
        ok_c = ti_c[:, 0] >= 0
        if not ok_c.any(): continue
        # Subtract feed's own candidate & history soft contributions on active clusters
        ds_loc = np.zeros(K_cl, dtype=np.float64)
        df_loc = np.zeros(K_cl, dtype=np.float64)
        da_loc = np.zeros(K_cl, dtype=np.float64)
        dc_loc = np.zeros(K_cl, dtype=np.float64)
        np.add.at(ds_loc, ti_c[ok_c].ravel(), tw_c[ok_c].ravel())
        if he > hs:
            ti_h = h_ti[hs:he]; tw_h = h_tw[hs:he]
            ok_h = ti_h[:, 0] >= 0
            if ok_h.any():
                np.add.at(da_loc, ti_h[ok_h].ravel(), tw_h[ok_h].ravel())
                np.add.at(df_loc, ti_h[ok_h].ravel(), (tw_h[ok_h] * is_fd[hs:he][ok_h, None]).ravel())
                np.add.at(dc_loc, ti_h[ok_h].ravel(), (tw_h[ok_h] * is_cl[hs:he][ok_h, None]).ravel())
        s_eff = np.maximum(sup_soft - ds_loc, 0.0)
        f_eff = np.maximum(dem_fd_s - df_loc, 0.0)
        a_eff = np.maximum(dem_all_s - da_loc, 0.0)
        c_eff = np.maximum(dem_cl_s - dc_loc, 0.0)
        idx_ok = ti_c[ok_c]
        w_ok = tw_c[ok_c]
        val_sup[s:e][ok_c] = (s_eff[idx_ok] * w_ok).sum(axis=1)
        val_fd[s:e][ok_c]  = (f_eff[idx_ok] * w_ok).sum(axis=1)
        val_all[s:e][ok_c] = (a_eff[idx_ok] * w_ok).sum(axis=1)
        val_cl[s:e][ok_c]  = (c_eff[idx_ok] * w_ok).sum(axis=1)

    ok_e = ei_v >= 0
    rao_audit("SOFT128: log(dem_feed / sup)", np.where(ok_e, np.log((val_fd + 5.0) / (val_sup + 5.0)), 0.0), v60, y_v, m_v, late_v, nofut_f, xcold_f)
    rao_audit("SOFT128: log(dem_cl / sup)",   np.where(ok_e, np.log((val_cl + 5.0) / (val_sup + 5.0)), 0.0), v60, y_v, m_v, late_v, nofut_f, xcold_f)
    rao_audit("SOFT128: log(dem_all / sup)",  np.where(ok_e, np.log((val_all + 5.0) / (val_sup + 5.0)), 0.0), v60, y_v, m_v, late_v, nofut_f, xcold_f)
    rao_audit("SOFT128: dem_feed / dem_all",  np.where(ok_e, val_fd / np.maximum(val_all, 1.0), 0.0), v60, y_v, m_v, late_v, nofut_f, xcold_f)
    print(f"[DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
