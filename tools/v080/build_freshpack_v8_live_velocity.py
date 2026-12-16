#!/usr/bin/env python3
"""v080 FreshPack v8: Live In-Split K=1024 Hierarchical Micro-Niche CTR + Recent-8 Trending Velocity + K=1024 Live f1..f5 Bargain Residuals!

100% ZERO labels, 100% exact LOUO, 100% cold-item (`st_ic==0`) coverage, strictly scale-invariant
across `val` (14.4k feeds) and `test` (28.6k feeds) via Empirical Bayes shrinkage toward split priors!
Audits EVERY column via Rao z-test ABOVE `v080_pregpu_eqqsm_hgate` (`0.4037038` LB!) + val/test parity!
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")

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
OUT80 = ROOT / "scratch/v080"
OUT_FP = OUT80 / "freshpack"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.v060.train_collab_item2vec_gpu import BehavioralContentEncoder

COLS = [
    "sem1024_hier_feed_ctr",        # K=1024 hierarchical shrunk live feed CTR (es==1 & et==1)
    "sem1024_hier_rec8_feed_ctr",   # K=1024 live RECENT-8-slots feed CTR (today's demand!)
    "sem1024_rec8_velocity",        # log((rec8_dem/all_dem) / r0): niche TRENDING UP vs DYING!
    "sem1024_hier_tx_ctr",          # K=1024 live tx conversion CTR
    "sem1024_rec8_tx_velocity",     # recent-8 tx velocity
    "sem1024_feed_share_lift",      # K=1024 feed-click share vs search/other
    "behav1024_hier_feed_ctr",      # K=1024 BehavMetric live feed CTR
    "behav1024_rec8_feed_ctr",      # K=1024 BehavMetric RECENT-8 live feed CTR
    "behav1024_rec8_velocity",      # K=1024 BehavMetric trending velocity
    "sem1024_f1_z_live",            # candidate f1 z-score inside its K=1024 live micro-niche!
    "sem1024_f2_z_live",            # candidate f2 z-score inside its K=1024 live micro-niche!
    "sem1024_f3_z_live",            # candidate f3 z-score inside its K=1024 live micro-niche!
    "sem1024_f4_z_live",            # candidate f4 z-score inside its K=1024 live micro-niche!
    "sem1024_f5_z_live",            # candidate f5 z-score inside its K=1024 live micro-niche!
    "sem1024_rec8_ctr_wf_z",        # within-feed centered rec8 feed CTR
    "behav1024_rec8_ctr_wf_z",      # within-feed centered behav rec8 feed CTR
]


def open_emb(sp: str) -> np.ndarray:
    meta = json.loads((COMP / sp / "item_embeddings/data.meta").read_text())
    return np.memmap(COMP / sp / "item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta["shape"]))


def fit_spherical_kmeans(X: np.ndarray, K: int, iters: int = 12, seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), size=K, replace=False)].copy()
    for _ in range(iters):
        # Chunked matmul for low RAM & fast BLAS
        a = np.empty(len(X), dtype=np.int32)
        CT = np.ascontiguousarray(C.T)
        for i in range(0, len(X), 32768):
            a[i:i + 32768] = np.argmax(X[i:i + 32768] @ CT, axis=1)
        sums = np.zeros_like(C, dtype=np.float64)
        np.add.at(sums, a, X)
        nrm = np.linalg.norm(sums, axis=1, keepdims=True)
        ok = (nrm[:, 0] > 1e-6)
        C[ok] = (sums[ok] / nrm[ok]).astype(np.float32)
    return C.astype(np.float32)


def build_joint_centroids(enc: BehavioralContentEncoder, K: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(2088)
    s_parts, b_parts = [], []
    with torch.no_grad():
        for sp in ("val", "test"):
            ei = np.load(NN / f"{sp}/item_id__embedding_idx.npy").astype(np.int64)
            cat = np.load(NN / f"{sp}/category_id.npy").astype(np.int64)
            emb = open_emb(sp)
            ok = np.flatnonzero(ei >= 0)
            sel = rng.choice(ok, size=min(80000, len(ok)), replace=False)
            raw = emb[ei[sel]].astype(np.float32)
            u_raw = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-6)
            s_parts.append(u_raw)
            z = enc.encode_pure(torch.from_numpy(raw * (1.0 / 127.0)), torch.from_numpy(cat[sel])).numpy()
            b_parts.append(z)
    X_s = np.vstack(s_parts).astype(np.float32)
    X_b = np.vstack(b_parts).astype(np.float32)
    return fit_spherical_kmeans(X_s, K, iters=10, seed=2088), fit_spherical_kmeans(X_b, K, iters=10, seed=2089)


def assign_sem(ei: np.ndarray, emb: np.ndarray, CT: np.ndarray, chunk: int = 131072) -> np.ndarray:
    out = np.full(len(ei), -1, dtype=np.int32)
    ok = np.flatnonzero(ei >= 0)
    for i in range(0, len(ok), chunk):
        sl = ok[i:i + chunk]
        raw = emb[ei[sl]].astype(np.float32)
        raw /= np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-6)
        out[sl] = np.argmax(raw @ CT, axis=1).astype(np.int32)
    return out


def assign_behav(ei: np.ndarray, cat: np.ndarray, emb: np.ndarray, enc: BehavioralContentEncoder, CT: np.ndarray, chunk: int = 131072) -> np.ndarray:
    out = np.full(len(ei), -1, dtype=np.int32)
    ok = np.flatnonzero(ei >= 0)
    with torch.no_grad():
        for i in range(0, len(ok), chunk):
            sl = ok[i:i + chunk]
            raw = emb[ei[sl]].astype(np.float32) * (1.0 / 127.0)
            z = enc.encode_pure(torch.from_numpy(raw), torch.from_numpy(cat[sl].astype(np.int64))).numpy()
            out[sl] = np.argmax(z @ CT, axis=1).astype(np.int32)
    return out


def compute_split(sp: str, C_sem1024: np.ndarray, C_sem128: np.ndarray, enc: BehavioralContentEncoder, C_beh1024: np.ndarray) -> np.ndarray:
    t0 = time.time()
    K = C_sem1024.shape[0]
    m = np.load(NN / f"{sp}/m.npy").astype(np.int32)
    h = np.load(NN / f"{sp}/h.npy").astype(np.int32)
    cat = np.load(NN / f"{sp}/category_id.npy").astype(np.int32)
    ei = np.load(NN / f"{sp}/item_id__embedding_idx.npy").astype(np.int64)
    fmat = np.column_stack([np.load(F32 / f"{sp}_f{k}.npy").astype(np.float64) for k in range(1, 6)])

    hcat = np.load(NN / f"{sp}/history__category_id.npy").astype(np.int32)
    hei = np.load(NN / f"{sp}/history__item_id__embedding_idx.npy").astype(np.int64)
    het = np.load(NN / f"{sp}/history__event_type.npy").astype(np.int8)
    hes = np.load(NN / f"{sp}/history__event_source.npy").astype(np.int8)
    emb = open_emb(sp)

    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
    N = len(ei)

    # Exact history slot index (0 = NEWEST!) for recent-8 indicator!
    h_slot = np.arange(len(hei), dtype=np.int64) - np.repeat(ho[:-1], h)
    is_rec8 = (h_slot < 8).astype(np.float64)
    is_fd = ((het == 1) & (hes == 1)).astype(np.float64)
    is_tx = np.isin(het, [2, 3, 4, 5]).astype(np.float64)
    is_rec8_fd = is_rec8 * is_fd
    is_rec8_tx = is_rec8 * is_tx

    # Assign K=1024 sem, K=128 sem (parent prior!), and K=1024 behav
    CS1024_T = np.ascontiguousarray(C_sem1024.T)
    CS128_T = np.ascontiguousarray(C_sem128.T)
    CB1024_T = np.ascontiguousarray(C_beh1024.T)
    sc_c = assign_sem(ei, emb, CS1024_T)
    sc_h = assign_sem(hei, emb, CS1024_T)
    p128_c = assign_sem(ei, emb, CS128_T)
    p128_h = assign_sem(hei, emb, CS128_T)
    bc_c = assign_behav(ei, cat, emb, enc, CB1024_T)
    bc_h = assign_behav(hei, hcat, emb, enc, CB1024_T)
    print(f"  [{sp}] Assigned SEM1024 + SEM128 + BEHAV1024 in {time.time()-t0:.1f}s", flush=True)

    kc = np.where(sc_c >= 0, sc_c, K); kh = np.where(sc_h >= 0, sc_h, K)
    pc = np.where(p128_c >= 0, p128_c, 128); ph = np.where(p128_h >= 0, p128_h, 128)
    bkc = np.where(bc_c >= 0, bc_c, K); bkh = np.where(bc_h >= 0, bc_h, K)

    # Global totals
    sup = np.bincount(kc, minlength=K + 1).astype(np.float64)
    fd = np.bincount(kh, weights=is_fd, minlength=K + 1)
    r8_fd = np.bincount(kh, weights=is_rec8_fd, minlength=K + 1)
    r8_all = np.bincount(kh, weights=is_rec8, minlength=K + 1)
    h_all = np.bincount(kh, minlength=K + 1).astype(np.float64)
    tx = np.bincount(kh, weights=is_tx, minlength=K + 1)
    r8_tx = np.bincount(kh, weights=is_rec8_tx, minlength=K + 1)

    p_sup = np.bincount(pc, minlength=129).astype(np.float64)
    p_fd = np.bincount(ph, weights=is_fd, minlength=129)
    p_r8_fd = np.bincount(ph, weights=is_rec8_fd, minlength=129)
    p_tx = np.bincount(ph, weights=is_tx, minlength=129)

    bsup = np.bincount(bkc, minlength=K + 1).astype(np.float64)
    bfd = np.bincount(bkh, weights=is_fd, minlength=K + 1)
    br8_fd = np.bincount(bkh, weights=is_rec8_fd, minlength=K + 1)
    br8_all = np.bincount(bkh, weights=is_rec8, minlength=K + 1)
    bh_all = np.bincount(bkh, minlength=K + 1).astype(np.float64)

    # K=1024 f1..f5 sum & sumsq for exact LOUO micro-niche bargain z-score!
    f_sum = np.zeros((K + 1, 5), dtype=np.float64)
    f_sq = np.zeros((K + 1, 5), dtype=np.float64)
    for j in range(5):
        f_sum[:, j] = np.bincount(kc, weights=fmat[:, j], minlength=K + 1)
        f_sq[:, j] = np.bincount(kc, weights=fmat[:, j] ** 2, minlength=K + 1)

    # LOUO copies
    s_l = sup[kc].copy(); fd_l = fd[kc].copy(); r8fd_l = r8_fd[kc].copy()
    r8a_l = r8_all[kc].copy(); ha_l = h_all[kc].copy(); tx_l = tx[kc].copy(); r8tx_l = r8_tx[kc].copy()
    ps_l = p_sup[pc].copy(); pfd_l = p_fd[pc].copy(); pr8_l = p_r8_fd[pc].copy(); ptx_l = p_tx[pc].copy()
    bs_l = bsup[bkc].copy(); bfd_l = bfd[bkc].copy(); br8fd_l = br8_fd[bkc].copy()
    br8a_l = br8_all[bkc].copy(); bha_l = bh_all[bkc].copy()
    fs_l = f_sum[kc].copy(); fsq_l = f_sq[kc].copy()

    for f in range(len(m)):
        s, e = int(co[f]), int(co[f + 1])
        hs, he = int(ho[f]), int(ho[f + 1])

        uc, ic, cc = np.unique(kc[s:e], return_inverse=True, return_counts=True)
        s_l[s:e] -= cc[ic]
        for j in range(5):
            fj = fmat[s:e, j]
            fs_l[s:e, j] -= np.bincount(ic, weights=fj, minlength=len(uc))[ic]
            fsq_l[s:e, j] -= np.bincount(ic, weights=fj * fj, minlength=len(uc))[ic]

        up, ip, cp = np.unique(pc[s:e], return_inverse=True, return_counts=True)
        ps_l[s:e] -= cp[ip]
        ub, ib, cb = np.unique(bkc[s:e], return_inverse=True, return_counts=True)
        bs_l[s:e] -= cb[ib]

        if he > hs:
            kh_f = kh[hs:he]; inm = np.isin(kh_f, uc)
            if inm.any():
                pu = np.searchsorted(uc, kh_f[inm])
                ha_l[s:e] -= np.bincount(pu, minlength=len(uc))[ic]
                fd_l[s:e] -= np.bincount(pu, weights=is_fd[hs:he][inm], minlength=len(uc))[ic]
                r8fd_l[s:e] -= np.bincount(pu, weights=is_rec8_fd[hs:he][inm], minlength=len(uc))[ic]
                r8a_l[s:e] -= np.bincount(pu, weights=is_rec8[hs:he][inm], minlength=len(uc))[ic]
                tx_l[s:e] -= np.bincount(pu, weights=is_tx[hs:he][inm], minlength=len(uc))[ic]
                r8tx_l[s:e] -= np.bincount(pu, weights=is_rec8_tx[hs:he][inm], minlength=len(uc))[ic]
            ph_f = ph[hs:he]; inmp = np.isin(ph_f, up)
            if inmp.any():
                pup = np.searchsorted(up, ph_f[inmp])
                pfd_l[s:e] -= np.bincount(pup, weights=is_fd[hs:he][inmp], minlength=len(up))[ip]
                pr8_l[s:e] -= np.bincount(pup, weights=is_rec8_fd[hs:he][inmp], minlength=len(up))[ip]
                ptx_l[s:e] -= np.bincount(pup, weights=is_tx[hs:he][inmp], minlength=len(up))[ip]
            bh_f = bkh[hs:he]; inmb = np.isin(bh_f, ub)
            if inmb.any():
                pub = np.searchsorted(ub, bh_f[inmb])
                bha_l[s:e] -= np.bincount(pub, minlength=len(ub))[ib]
                bfd_l[s:e] -= np.bincount(pub, weights=is_fd[hs:he][inmb], minlength=len(ub))[ib]
                br8fd_l[s:e] -= np.bincount(pub, weights=is_rec8_fd[hs:he][inmb], minlength=len(ub))[ib]
                br8a_l[s:e] -= np.bincount(pub, weights=is_rec8[hs:he][inmb], minlength=len(ub))[ib]

    ok_e = ei >= 0
    s_tot = max(sup[:K].sum(), 1.0)
    r_fd = max(fd[:K].sum() / s_tot, 1e-6)
    r_r8fd = max(r8_fd[:K].sum() / s_tot, 1e-6)
    r_vel = max(r8_all[:K].sum() / max(h_all[:K].sum(), 1.0), 1e-6)
    r_tx = max(tx[:K].sum() / s_tot, 1e-6)
    r_r8tx_vel = max(r8_tx[:K].sum() / max(tx[:K].sum(), 1.0), 1e-6)
    r_fsh = max(fd[:K].sum() / max(h_all[:K].sum(), 1.0), 1e-6)
    r_bfd = max(bfd[:K].sum() / max(bsup[:K].sum(), 1.0), 1e-6)
    r_br8fd = max(br8_fd[:K].sum() / max(bsup[:K].sum(), 1.0), 1e-6)
    r_bvel = max(br8_all[:K].sum() / max(bh_all[:K].sum(), 1.0), 1e-6)

    # Hierarchical shrinkage: K=1024 -> K=128 -> global prior!
    p_fd_rate = (np.maximum(pfd_l, 0.0) + 20.0 * r_fd) / (np.maximum(ps_l, 0.0) + 20.0)
    p_r8_rate = (np.maximum(pr8_l, 0.0) + 20.0 * r_r8fd) / (np.maximum(ps_l, 0.0) + 20.0)
    p_tx_rate = (np.maximum(ptx_l, 0.0) + 20.0 * r_tx) / (np.maximum(ps_l, 0.0) + 20.0)

    def _lift(dem, sup_v, prior_r, r_glob, m_sh=25.0):
        rt = (np.maximum(dem, 0.0) + m_sh * prior_r) / (np.maximum(sup_v, 0.0) + m_sh)
        return np.where(ok_e, np.log(np.maximum(rt, 1e-7) / max(r_glob, 1e-7)), 0.0)

    c0 = _lift(fd_l, s_l, p_fd_rate, r_fd, 25.0)
    c1 = _lift(r8fd_l, s_l, p_r8_rate, r_r8fd, 25.0)
    c2 = _lift(r8a_l, ha_l, r_vel, r_vel, 30.0)
    c3 = _lift(tx_l, s_l, p_tx_rate, r_tx, 25.0)
    c4 = _lift(r8tx_l, tx_l, r_r8tx_vel, r_r8tx_vel, 15.0)
    c5 = _lift(fd_l, ha_l, r_fsh, r_fsh, 30.0)
    c6 = _lift(bfd_l, bs_l, r_bfd, r_bfd, 25.0)
    c7 = _lift(br8fd_l, bs_l, r_br8fd, r_br8fd, 25.0)
    c8 = _lift(br8a_l, bha_l, r_bvel, r_bvel, 30.0)

    # K=1024 exact LOUO f1..f5 bargain z-scores!
    f_z = np.zeros((N, 5), dtype=np.float64)
    valid_s = ok_e & (s_l >= 10.0)
    cnt_safe = np.maximum(s_l, 1.0)
    for j in range(5):
        mu = fs_l[:, j] / cnt_safe
        var = np.maximum(fsq_l[:, j] / cnt_safe - mu * mu, 1e-6)
        f_z[:, j] = np.where(valid_s, np.clip((fmat[:, j] - mu) / np.sqrt(var), -5.0, 5.0), 0.0)

    c14 = c1 - np.repeat(np.add.reduceat(c1, co[:-1]) / np.maximum(m, 1), m)
    c15 = c7 - np.repeat(np.add.reduceat(c7, co[:-1]) / np.maximum(m, 1), m)

    X = np.column_stack([c0, c1, c2, c3, c4, c5, c6, c7, c8, f_z, c14, c15]).astype(np.float32)
    X = np.clip(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
    print(f"  [{sp}] Built live_vel_v8 {X.shape} in {time.time()-t0:.1f}s", flush=True)
    return X


def main():
    t0 = time.time()
    torch.set_num_threads(16)
    print("=== Building FreshPack v8: K=1024 Hierarchical Live CTR + Recent-8 Trending Velocity + K=1024 f1..f5 Bargain ===")
    from tools.v080.build_freshpack_v7_live_ctr import load_sem_centroids
    C_sem128 = load_sem_centroids()

    bck_p = OUT80 / "gpu_outputs/behav_metric_256/behav_pure_encoder.pt"
    if not bck_p.exists():
        bck_p = SCR60 / "outputs/behav_metric/behav_pure_encoder.pt"
    print(f"  Using BehavMetric encoder: {bck_p}", flush=True)
    bck = torch.load(bck_p, map_location="cpu", weights_only=False)
    enc = BehavioralContentEncoder(d_hid=int(bck.get("d_hid", 384)), d_out=int(bck.get("d_out", 128)), use_id=False)
    enc.load_state_dict(bck["pure_state"], strict=False); enc.eval()

    C_sem1024, C_beh1024 = build_joint_centroids(enc, K=1024)
    print(f"  Fitted joint K=1024 SEM + BEHAV centroids in {time.time()-t0:.1f}s", flush=True)

    Xv = compute_split("val", C_sem1024, C_sem128, enc, C_beh1024)
    Xt = compute_split("test", C_sem1024, C_sem128, enc, C_beh1024)
    np.save(OUT_FP / "val_live_vel_v8.npy", Xv)
    np.save(OUT_FP / "test_live_vel_v8.npy", Xt)

    print("\n=== VAL vs TEST PARITY CHECK ===")
    for j, nm in enumerate(COLS):
        print(f"  [{j:2d}] {nm:28s} | val: {Xv[:,j].mean():+.4f} ± {Xv[:,j].std():.4f} | test: {Xt[:,j].mean():+.4f} ± {Xt[:,j].std():.4f}")

    # Rao z-test ABOVE our NEW BEST LIVE LB BASELINE (`v080_pregpu_eqqsm_hgate` = 0.4037038 LB!)
    from tools.v080.build_freshpack_v7_live_ctr import rao_audit
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.int8)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    _, _, late_v = val_splits(str(NN))
    ref_p = OUT80 / "candidates/val_v080_pregpu_eqqsm_hgate.npy"
    ref_v = np.load(ref_p).astype(np.float64) if ref_p.exists() else np.load(SCR60 / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    wcp = np.load(SCR60 / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    nofut_f = np.add.reduceat((np.abs(wcp) > 1e-6).astype(np.int32), co_v[:-1]) == 0
    xcold_f = (np.add.reduceat(fr_v.astype(np.float64), co_v[:-1]) / np.maximum(m_v, 1)) >= 0.50
    print(f"\n=== RAO Z-TEST ON VAL ABOVE {ref_p.name if ref_p.exists() else 'v060_FINAL'} ===")
    for j, nm in enumerate(COLS):
        rao_audit(nm, Xv[:, j], ref_v, y_v, m_v, late_v, nofut_f, xcold_f)
    print(f"[DONE FreshPack v8 in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
