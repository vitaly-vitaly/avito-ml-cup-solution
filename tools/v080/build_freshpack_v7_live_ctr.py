#!/usr/bin/env python3
"""v080 FreshPack v7: Live In-Split Exact-LOUO Semantic & Behavioral Micro-Niche Feed-CTR Field!

Zero labels, zero 4-day lag, 100% coverage on cold `st_ic == 0` items, strictly scale-invariant
across `val` (14.4k feeds) and `test` (30.3k feeds = 2.1x density) via Empirical Bayes shrinkage
toward each split's global rate `r0 = sum(dem) / sum(sup)`:
    log((dem + m * r0) / (sup + m)) - log(r0)

Builds 10 clean float32 columns saved to:
  OUT_V80/freshpack/val_live_ctr_v7.npy   (1,389,971 x 10)
  OUT_V80/freshpack/test_live_ctr_v7.npy  (2,904,806 x 10)
and audits EVERY column via Rao z-test above `v060_FINAL` + strict val-vs-test parity check!
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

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
OUT_FP = ROOT / "scratch/v080/freshpack"
OUT_FP.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.v060.train_collab_item2vec_gpu import BehavioralContentEncoder

COLS = [
    "sem128_log_rel_feed_ctr",
    "sem128_log_rel_all_ctr",
    "sem128_log_rel_tx_ctr",
    "sem128_feed_share_lift",
    "soft128_log_rel_feed_ctr",
    "cat_x_sem128_log_rel_feed_ctr",
    "behav128_log_rel_feed_ctr",
    "behav128_log_rel_tx_ctr",
    "sem128_f5_resid_live",
    "sem128_wf_ctr_z",
]


def open_emb(sp: str) -> np.ndarray:
    meta = json.loads((COMP / sp / "item_embeddings/data.meta").read_text())
    return np.memmap(COMP / sp / "item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta["shape"]))


def rao_audit(name: str, x: np.ndarray, sc: np.ndarray, y: np.ndarray, m: np.ndarray,
              late: np.ndarray, nofut_f: np.ndarray, xcold_f: np.ndarray):
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    na = da = nl = dl = nnf = dnf = nxc = dxc = 0.0
    xf_all = np.nan_to_num(x.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    for f in range(len(m)):
        s, e = int(co[f]), int(co[f + 1])
        yf = y[s:e].astype(np.float64)
        pf = yf.sum()
        if pf <= 0:
            continue
        xf = xf_all[s:e]
        if xf.std() < 1e-10:
            continue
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
    sc1 = sc + 0.5 * ba * xf_all
    nd0 = ndcg_by_group(y, sc, m, (None,))["ndcg"]
    nd1 = ndcg_by_group(y, sc1, m, (None,))["ndcg"]
    q0 = qsm_loss_np(sc, y, m, m > 0); q1 = qsm_loss_np(sc1, y, m, m > 0)
    print(f"  {name:32s} | zALL={za:+6.2f}σ zLA={zl:+6.2f}σ z~FUT={znf:+6.2f}σ zXC={zxc:+6.2f}σ | +0.5b: dND={nd1.mean()-nd0.mean():+.5f} dLA={nd1[late].mean()-nd0[late].mean():+.5f} dQ={q1-q0:+.5f}", flush=True)


def load_sem_centroids() -> np.ndarray:
    ck = torch.load(NN / "clusters.pt", map_location="cpu", weights_only=False)
    cents = ck["centroids"].numpy() if isinstance(ck, dict) and "centroids" in ck else (
        ck.numpy() if torch.is_tensor(ck) else ck[list(ck.keys())[0]].numpy()
    )
    cents = cents.astype(np.float32)
    cents /= np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-6)
    return cents


def load_behav_encoder() -> BehavioralContentEncoder:
    bck = torch.load(SCR60 / "outputs/behav_metric/behav_pure_encoder.pt", map_location="cpu", weights_only=False)
    enc = BehavioralContentEncoder(
        d_hid=int(bck.get("d_hid", 384)),
        d_out=int(bck.get("d_out", 128)),
        use_id=False,
    )
    enc.load_state_dict(bck["pure_state"], strict=False)
    enc.eval()
    return enc


def fit_joint_behav_centroids(enc: BehavioralContentEncoder, K: int = 128) -> np.ndarray:
    """Unsupervised K=128 spherical centroids fit jointly on 60k val + 60k test candidate embeddings."""
    rng = np.random.default_rng(2026)
    parts = []
    with torch.no_grad():
        for sp in ("val", "test"):
            ei = np.load(NN / f"{sp}/item_id__embedding_idx.npy").astype(np.int64)
            cat = np.load(NN / f"{sp}/category_id.npy").astype(np.int64)
            emb = open_emb(sp)
            ok = np.flatnonzero(ei >= 0)
            sel = rng.choice(ok, size=min(60000, len(ok)), replace=False)
            raw = emb[ei[sel]].astype(np.float32) * (1.0 / 127.0)
            z = enc.encode_pure(torch.from_numpy(raw), torch.from_numpy(cat[sel])).numpy()
            parts.append(z)
    X = np.vstack(parts).astype(np.float32)
    C = X[rng.choice(len(X), size=K, replace=False)].copy()
    for _ in range(10):
        a = np.argmax(X @ C.T, axis=1)
        for k in range(K):
            mk = (a == k)
            if mk.any():
                v = X[mk].mean(axis=0)
                nrm = float(np.linalg.norm(v))
                if nrm > 1e-6:
                    C[k] = v / nrm
    return C.astype(np.float32)


def assign_behav_clusters(ei: np.ndarray, cat: np.ndarray, emb: np.ndarray,
                          enc: BehavioralContentEncoder, C_T: np.ndarray, chunk: int = 131072) -> np.ndarray:
    out = np.full(len(ei), -1, dtype=np.int32)
    ok = np.flatnonzero(ei >= 0)
    with torch.no_grad():
        for i in range(0, len(ok), chunk):
            sl = ok[i:i + chunk]
            raw = emb[ei[sl]].astype(np.float32) * (1.0 / 127.0)
            z = enc.encode_pure(torch.from_numpy(raw), torch.from_numpy(cat[sl].astype(np.int64))).numpy()
            out[sl] = np.argmax(z @ C_T, axis=1).astype(np.int32)
    return out


def compute_split_features(sp: str, C_sem: np.ndarray, enc: BehavioralContentEncoder, C_behav: np.ndarray) -> np.ndarray:
    t0 = time.time()
    m = np.load(NN / f"{sp}/m.npy").astype(np.int32)
    h = np.load(NN / f"{sp}/h.npy").astype(np.int32)
    cat = np.load(NN / f"{sp}/category_id.npy").astype(np.int32)
    ei = np.load(NN / f"{sp}/item_id__embedding_idx.npy").astype(np.int64)
    f5 = np.load(F32 / f"{sp}_f5.npy").astype(np.float32)

    hcat = np.load(NN / f"{sp}/history__category_id.npy").astype(np.int32)
    hei = np.load(NN / f"{sp}/history__item_id__embedding_idx.npy").astype(np.int64)
    het = np.load(NN / f"{sp}/history__event_type.npy").astype(np.int8)
    hes = np.load(NN / f"{sp}/history__event_source.npy").astype(np.int8)
    emb = open_emb(sp)

    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
    N = len(ei)
    K_cl = C_sem.shape[0]
    C_sem_T = np.ascontiguousarray(C_sem.T)
    C_beh_T = np.ascontiguousarray(C_behav.T)

    is_fd = ((het == 1) & (hes == 1)).astype(np.float64)
    is_tx = np.isin(het, [2, 3, 4, 5]).astype(np.float64)

    # 1. Assign hard SEM_K128 + soft top-4 (tau=10) in a single pass per array!
    def sem_hard_and_soft(ei_arr, weights_list=None, chunk=200000, topk=4, tau=10.0):
        hard = np.full(len(ei_arr), -1, dtype=np.int32)
        top_idx = np.full((len(ei_arr), topk), -1, dtype=np.int16)
        top_w = np.zeros((len(ei_arr), topk), dtype=np.float32)
        accs = [np.zeros(K_cl, dtype=np.float64) for _ in (weights_list or [])]
        ok = np.flatnonzero(ei_arr >= 0)
        for i in range(0, len(ok), chunk):
            sl = ok[i:i + chunk]
            raw = emb[ei_arr[sl]].astype(np.float32)
            raw /= np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-6)
            sims = raw @ C_sem_T
            ti = np.argpartition(sims, -topk, axis=1)[:, -topk:]
            tv = np.take_along_axis(sims, ti, axis=1)
            hard[sl] = ti[np.arange(len(sl)), np.argmax(tv, axis=1)].astype(np.int32)
            ex = np.exp(tau * (tv - tv.max(axis=1, keepdims=True)))
            sw = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-9)
            top_idx[sl] = ti.astype(np.int16)
            top_w[sl] = sw.astype(np.float32)
            if weights_list is not None:
                for mi, w_arr in enumerate(weights_list):
                    wv = sw if w_arr is None else (sw * w_arr[sl, None])
                    np.add.at(accs[mi], ti.ravel(), wv.ravel())
        return hard, top_idx, top_w, accs

    cl_c, c_ti, c_tw, (sup_soft,) = sem_hard_and_soft(ei, [None])
    cl_h, h_ti, h_tw, (dem_fd_soft,) = sem_hard_and_soft(hei, [is_fd])
    print(f"  [{sp}] SEM_K128 + SOFT128 assigned in {time.time()-t0:.1f}s", flush=True)

    # 2. Exact LOUO hard SEM_K128 (sup, dem_fd, dem_all, dem_tx, sum_f5)
    kc = np.where(cl_c >= 0, cl_c, K_cl)
    kh = np.where(cl_h >= 0, cl_h, K_cl)
    n_sem = K_cl + 1
    sup_tot = np.bincount(kc, minlength=n_sem).astype(np.float64)
    f5_tot = np.bincount(kc, weights=f5.astype(np.float64), minlength=n_sem)
    fd_tot = np.bincount(kh, weights=is_fd, minlength=n_sem)
    all_tot = np.bincount(kh, minlength=n_sem).astype(np.float64)
    tx_tot = np.bincount(kh, weights=is_tx, minlength=n_sem)

    # Fine CAT x SEM_K128 (54 x 128 = 6912 keys)
    n_cs = 54 * K_cl + 1
    kcs_c = np.where(cl_c >= 0, np.clip(cat, 0, 53) * K_cl + cl_c, 54 * K_cl)
    kcs_h = np.where(cl_h >= 0, np.clip(hcat, 0, 53) * K_cl + cl_h, 54 * K_cl)
    cs_sup_tot = np.bincount(kcs_c, minlength=n_cs).astype(np.float64)
    cs_fd_tot = np.bincount(kcs_h, weights=is_fd, minlength=n_cs)

    # 3. Assign BehavMetric-128 clusters
    t1 = time.time()
    bcl_c = assign_behav_clusters(ei, cat, emb, enc, C_beh_T)
    bcl_h = assign_behav_clusters(hei, hcat, emb, enc, C_beh_T)
    kb_c = np.where(bcl_c >= 0, bcl_c, 128)
    kb_h = np.where(bcl_h >= 0, bcl_h, 128)
    bs_tot = np.bincount(kb_c, minlength=129).astype(np.float64)
    bfd_tot = np.bincount(kb_h, weights=is_fd, minlength=129)
    btx_tot = np.bincount(kb_h, weights=is_tx, minlength=129)
    print(f"  [{sp}] BEHAV_K128 assigned in {time.time()-t1:.1f}s", flush=True)

    # 4. Exact LOUO subtraction per feed for all 4 spaces!
    s_l = sup_tot[kc].copy(); f5_l = f5_tot[kc].copy()
    fd_l = fd_tot[kc].copy(); all_l = all_tot[kc].copy(); tx_l = tx_tot[kc].copy()
    cs_s_l = cs_sup_tot[kcs_c].copy(); cs_fd_l = cs_fd_tot[kcs_c].copy()
    bs_l = bs_tot[kb_c].copy(); bfd_l = bfd_tot[kb_c].copy(); btx_l = btx_tot[kb_c].copy()
    soft_s_l = np.zeros(N, dtype=np.float64)
    soft_fd_l = np.zeros(N, dtype=np.float64)

    for f in range(len(m)):
        s, e = int(co[f]), int(co[f + 1])
        hs, he = int(ho[f]), int(ho[f + 1])

        # Hard SEM_K128 LOUO
        uc, ic, cc = np.unique(kc[s:e], return_inverse=True, return_counts=True)
        s_l[s:e] -= cc[ic]
        f5_l[s:e] -= np.bincount(ic, weights=f5[s:e].astype(np.float64), minlength=len(uc))[ic]

        # Fine CAT x SEM_K128 LOUO
        ucs, ics, ccs = np.unique(kcs_c[s:e], return_inverse=True, return_counts=True)
        cs_s_l[s:e] -= ccs[ics]

        # Hard BEHAV_K128 LOUO
        ub, ib, cb = np.unique(kb_c[s:e], return_inverse=True, return_counts=True)
        bs_l[s:e] -= cb[ib]

        # Soft SEM_K128 LOUO
        ti_c = c_ti[s:e]; tw_c = c_tw[s:e]
        ok_c = ti_c[:, 0] >= 0
        ds_loc = np.zeros(K_cl, dtype=np.float64)
        df_loc = np.zeros(K_cl, dtype=np.float64)
        if ok_c.any():
            np.add.at(ds_loc, ti_c[ok_c].ravel(), tw_c[ok_c].ravel())

        if he > hs:
            # Hard SEM_K128 history LOUO
            kh_f = kh[hs:he]; inm = np.isin(kh_f, uc)
            if inm.any():
                pu = np.searchsorted(uc, kh_f[inm])
                all_l[s:e] -= np.bincount(pu, minlength=len(uc))[ic]
                fd_l[s:e] -= np.bincount(pu, weights=is_fd[hs:he][inm], minlength=len(uc))[ic]
                tx_l[s:e] -= np.bincount(pu, weights=is_tx[hs:he][inm], minlength=len(uc))[ic]
            # Fine CAT x SEM history LOUO
            khcs = kcs_h[hs:he]; inm_cs = np.isin(khcs, ucs)
            if inm_cs.any():
                pu_cs = np.searchsorted(ucs, khcs[inm_cs])
                cs_fd_l[s:e] -= np.bincount(pu_cs, weights=is_fd[hs:he][inm_cs], minlength=len(ucs))[ics]
            # Hard BEHAV_K128 history LOUO
            khb = kb_h[hs:he]; inm_b = np.isin(khb, ub)
            if inm_b.any():
                pu_b = np.searchsorted(ub, khb[inm_b])
                bfd_l[s:e] -= np.bincount(pu_b, weights=is_fd[hs:he][inm_b], minlength=len(ub))[ib]
                btx_l[s:e] -= np.bincount(pu_b, weights=is_tx[hs:he][inm_b], minlength=len(ub))[ib]
            # Soft SEM_K128 history LOUO
            ti_h = h_ti[hs:he]; tw_h = h_tw[hs:he]
            ok_h = ti_h[:, 0] >= 0
            if ok_h.any():
                np.add.at(df_loc, ti_h[ok_h].ravel(), (tw_h[ok_h] * is_fd[hs:he][ok_h, None]).ravel())

        if ok_c.any():
            s_eff = np.maximum(sup_soft - ds_loc, 0.0)
            f_eff = np.maximum(dem_fd_soft - df_loc, 0.0)
            soft_s_l[s:e][ok_c] = (s_eff[ti_c[ok_c]] * tw_c[ok_c]).sum(axis=1)
            soft_fd_l[s:e][ok_c] = (f_eff[ti_c[ok_c]] * tw_c[ok_c]).sum(axis=1)

    # 5. Strictly scale-invariant Empirical Bayes log relative CTR lift!
    ok_e = ei >= 0
    s_tot_ok = max(sup_tot[:K_cl].sum(), 1.0)
    r_fd = max(fd_tot[:K_cl].sum() / s_tot_ok, 1e-6)
    r_all = max(all_tot[:K_cl].sum() / s_tot_ok, 1e-6)
    r_tx = max(tx_tot[:K_cl].sum() / s_tot_ok, 1e-6)
    r_fs = max(fd_tot[:K_cl].sum() / max(all_tot[:K_cl].sum(), 1.0), 1e-6)
    r_soft = max(dem_fd_soft.sum() / max(sup_soft.sum(), 1.0), 1e-6)
    r_bfd = max(bfd_tot[:128].sum() / max(bs_tot[:128].sum(), 1.0), 1e-6)
    r_btx = max(btx_tot[:128].sum() / max(bs_tot[:128].sum(), 1.0), 1e-6)

    def eb_log_lift(dem, sup, r_prior, m_sh=20.0):
        rate = (np.maximum(dem, 0.0) + m_sh * r_prior) / (np.maximum(sup, 0.0) + m_sh)
        return np.where(ok_e, np.log(np.maximum(rate, 1e-7) / np.maximum(r_prior, 1e-7)), 0.0)

    c0 = eb_log_lift(fd_l, s_l, r_fd, 20.0)
    c1 = eb_log_lift(all_l, s_l, r_all, 20.0)
    c2 = eb_log_lift(tx_l, s_l, r_tx, 20.0)
    c3 = eb_log_lift(fd_l, all_l, r_fs, 20.0)
    c4 = eb_log_lift(soft_fd_l, soft_s_l, r_soft, 20.0)
    # Hierarchical shrinkage: shrink CAT x SEM_K128 toward SEM_K128's own LOUO rate!
    sem_rate_loc = (np.maximum(fd_l, 0.0) + 20.0 * r_fd) / (np.maximum(s_l, 0.0) + 20.0)
    cs_rate = (np.maximum(cs_fd_l, 0.0) + 30.0 * sem_rate_loc) / (np.maximum(cs_s_l, 0.0) + 30.0)
    c5 = np.where(ok_e, np.log(np.maximum(cs_rate, 1e-7) / r_fd), 0.0)
    c6 = eb_log_lift(bfd_l, bs_l, r_bfd, 20.0)
    c7 = eb_log_lift(btx_l, bs_l, r_btx, 20.0)
    c8 = np.where(ok_e & (s_l >= 5.0), f5.astype(np.float64) - (f5_l / np.maximum(s_l, 1.0)), 0.0)

    # Within-feed centered c0
    f_mean = np.add.reduceat(c0, co[:-1]) / np.maximum(m, 1)
    c9 = c0 - np.repeat(f_mean, m)

    X = np.column_stack([c0, c1, c2, c3, c4, c5, c6, c7, c8, c9]).astype(np.float32)
    X = np.clip(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
    print(f"  [{sp}] Built live_ctr_v7 {X.shape} in {time.time()-t0:.1f}s (r_fd={r_fd:.4f}, r_all={r_all:.4f}, r_tx={r_tx:.4f})", flush=True)
    return X


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    print("=== Building FreshPack v7: Live In-Split LOUO Semantic & Behavioral Feed-CTR Field ===")
    C_sem = load_sem_centroids()
    enc = load_behav_encoder()
    C_beh = fit_joint_behav_centroids(enc, K=128)
    print(f"  Fitted joint unsupervised BEHAV_K128 centroids in {time.time()-t0:.1f}s", flush=True)

    Xv = compute_split_features("val", C_sem, enc, C_beh)
    Xt = compute_split_features("test", C_sem, enc, C_beh)

    np.save(OUT_FP / "val_live_ctr_v7.npy", Xv)
    np.save(OUT_FP / "test_live_ctr_v7.npy", Xt)
    (OUT_FP / "live_ctr_v7_meta.json").write_text(json.dumps({
        "cols": COLS,
        "val_shape": list(Xv.shape),
        "test_shape": list(Xt.shape),
        "val_means": [round(float(Xv[:, j].mean()), 5) for j in range(len(COLS))],
        "test_means": [round(float(Xt[:, j].mean()), 5) for j in range(len(COLS))],
        "val_stds": [round(float(Xv[:, j].std()), 5) for j in range(len(COLS))],
        "test_stds": [round(float(Xt[:, j].std()), 5) for j in range(len(COLS))],
    }, indent=2))

    print("\n=== VAL vs TEST PARITY CHECK (scale-invariant check!) ===")
    for j, nm in enumerate(COLS):
        print(f"  [{j:2d}] {nm:30s} | val: mean={Xv[:,j].mean():+.4f} sd={Xv[:,j].std():.4f} | test: mean={Xt[:,j].mean():+.4f} sd={Xt[:,j].std():.4f}")

    # Full Rao z-test on val ABOVE v060_FINAL!
    print("\n=== RAO Z-TEST ON VAL ABOVE v060_FINAL ===")
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.int8)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    _, _, late_v = val_splits(str(NN))
    v60 = np.load(SCR60 / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    wcp = np.load(SCR60 / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    nofut_f = np.add.reduceat((np.abs(wcp) > 1e-6).astype(np.int32), co_v[:-1]) == 0
    xcold_f = (np.add.reduceat(fr_v.astype(np.float64), co_v[:-1]) / np.maximum(m_v, 1)) >= 0.50
    for j, nm in enumerate(COLS):
        rao_audit(nm, Xv[:, j], v60, y_v, m_v, late_v, nofut_f, xcold_f)
    print(f"[DONE in {time.time()-t0:.1f}s -> {OUT_FP}]")


if __name__ == "__main__":
    main()
