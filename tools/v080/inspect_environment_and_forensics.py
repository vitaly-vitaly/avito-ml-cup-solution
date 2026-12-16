#!/usr/bin/env python3
"""v080 Phase 1: Comprehensive Raw-Data & Physics Breakthrough Forensics + Hardware/Checkpoint Audit.

Tests 6 untried high-ceiling breakthrough hypotheses directly ABOVE `v060_gen10_final_solo` (0.40357 LB):
  A. Global `f2` Region Equivalence Graph & `f1` Subcat Graph (connecting candidate -> user history items!)
  B. Short-dt [0.1m, 20m) `f5` drop physics conditioned on `s1_prior` & `f5` (on 45k random train feeds!)
  C. Item Embedding Drift (`e_val - e_train`: norm, `dot(u, de)`, `dot(hrec, de)`) above v060_FINAL
  D. Transductive Co-Retrieval Audience Graph (`LOO_other_s1`, `LOO_other_uemb`, `LOO_other_M`, `LOO_other_f1/f3`)
  E. Untapped existing packs (`b2_stitched_hist`, `hgran20`, `crowd8`, `g16_v3 - g16_old`, `BehavMetric`, `FoundRoPE`)
  F. Exact saved `.pt` checkpoint inventory & PyTorch CPU throughput benchmark (24 threads)
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "16"
os.environ["OPENBLAS_NUM_THREADS"] = "16"
os.environ["MKL_NUM_THREADS"] = "16"

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
COMP = ROOT / "data/competition"
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
D42 = Path("/data/avito_v042")
D45 = Path("/data/avito_v045")
D49 = Path("/data/avito_v049_cpu")
SCR60 = ROOT / "scratch/gpu_v060"
SCR70 = ROOT / "scratch/v070_assets"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group


def qsm_grad(score: np.ndarray, y: np.ndarray, m: np.ndarray) -> np.ndarray:
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    s = score.astype(np.float64)
    mx = np.repeat(np.maximum.reduceat(s, st), m)
    ex = np.exp(s - mx)
    p = ex / np.repeat(np.add.reduceat(ex, st), m)
    pos_f = np.repeat(np.add.reduceat(y.astype(np.float64), st), m)
    return (y.astype(np.float64) / np.maximum(pos_f, 1.0)) - p


def rao_z(feat: np.ndarray, r: np.ndarray, m: np.ndarray, fmask: np.ndarray) -> tuple[float, float]:
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    f = np.nan_to_num(feat.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    g = np.add.reduceat(r * f, st)[fmask]
    sd = float(g.std())
    if sd < 1e-12:
        return 0.0, 0.0
    z = float(g.mean() / (sd / np.sqrt(len(g))))
    return z, float(g.mean())


def fz_np(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    x64 = np.nan_to_num(x.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mu = np.repeat(np.add.reduceat(x64, st) / m, m)
    xc = x64 - mu
    sd = np.repeat(np.sqrt(np.add.reduceat(xc * xc, st) / m) + 1e-6, m)
    return np.clip(xc / sd, -5.0, 5.0)


def main():
    t0 = time.time()
    print("=== 0. CHECKPOINT & HARDWARE INVENTORY ===", flush=True)
    print(f"PyTorch {torch.__version__}, CPU threads={torch.get_num_threads()}, MKL={torch.backends.mkl.is_available()}, MKLDNN={torch.backends.mkldnn.is_available()}", flush=True)
    pt_files = []
    for base in (D45, SCR60, SCR70, ROOT / "runs"):
        if not base.exists():
            continue
        for p in base.rglob("*.pt"):
            try:
                sz_mb = p.stat().st_size / (1024 * 1024)
                pt_files.append((sz_mb, str(p)))
            except Exception:
                pass
    pt_files.sort(key=lambda x: -x[0])
    print(f"Found {len(pt_files)} .pt checkpoints (top 25 by size):", flush=True)
    for sz, path in pt_files[:25]:
        print(f"  {sz:7.1f} MB | {path}", flush=True)

    # Load core VAL arrays & v060_FINAL anchor
    vm = np.load(NN / "val/m.npy").astype(np.int32)
    vh = np.load(NN / "val/h.npy").astype(np.int32)
    vts_f = np.load(NN / "val/timestamp.npy").astype(np.int64)
    vuid_f = np.load(NN / "val/user_id.npy").astype(np.int32)
    viid = np.load(NN / "val/item_id.npy").astype(np.int32)
    veidx = np.load(NN / "val/item_id__embedding_idx.npy").astype(np.int32)
    vcat = np.load(NN / "val/category_id.npy").astype(np.int8)
    vy = np.load(NN / "val/target.npy").astype(np.int8)
    v_stic = np.load(NN / "val/st_ic.npy").astype(np.int32)
    vuemb = np.load(NN / "val/user_embedding.npy").astype(np.float32)
    vf1 = np.load(F32 / "val_f1.npy").astype(np.float32)
    vf2 = np.load(F32 / "val_f2.npy").astype(np.float32)
    vf3 = np.load(F32 / "val_f3.npy").astype(np.float32)
    vf4 = np.load(F32 / "val_f4.npy").astype(np.float32)
    vf5 = np.load(F32 / "val_f5.npy").astype(np.float32)
    voff = np.r_[0, np.cumsum(vm, dtype=np.int64)]
    vts = np.repeat(vts_f, vm)
    vfidx = np.repeat(np.arange(len(vm), dtype=np.int32), vm)
    vuid = np.repeat(vuid_f, vm)
    _, _, late_v = val_splits(str(NN))
    all_v = vm > 0

    fin_v = np.load(SCR60 / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    fin_t = np.load(SCR60 / "clean_anchors/test_v060_solo_final.npy").astype(np.float64)
    s2_v = np.load(SCR60 / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    panel_v = np.load(SCR60 / "clean_anchors/val_gen10_final_panel.npy").astype(np.float64)
    ni2_v = panel_v[:, 0]  # NI2_E60_FTg4
    ni2_t = np.load(SCR60 / "clean_anchors/test_gen10_final_panel.npy")[:, 0]
    wcp_v = np.load(SCR60 / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    has_fut_v = np.abs(wcp_v) > 1e-8
    nofut_f = (np.add.reduceat(has_fut_v.astype(np.int32), voff[:-1]) == 0)

    # CLEAN75 mask
    thiid = np.load(NN / "test/history__item_id.npy").astype(np.int32)
    in_th = np.isin(viid, np.unique(thiid[thiid > 0]))
    thlk_f = np.array([(in_th[voff[i]:voff[i + 1]] & (vy[voff[i]:voff[i + 1]] > 0)).any() for i in range(len(vm))])
    cln_f = ~thlk_f

    r_fin = qsm_grad(fin_v, vy, vm)
    r_s2 = qsm_grad(s2_v, vy, vm)

    def rep(name: str, feat: np.ndarray, use_fz: bool = False):
        x = fz_np(feat, vm) if use_fz else feat
        z_a, _ = rao_z(x, r_fin, vm, all_v)
        z_c, _ = rao_z(x, r_fin, vm, cln_f)
        z_l, _ = rao_z(x, r_fin, vm, late_v)
        z_nf, _ = rao_z(x, r_fin, vm, nofut_f)
        z_s2, _ = rao_z(x, r_s2, vm, all_v)
        nz = float((np.abs(feat) > 1e-7).mean())
        print(f"  {name:38s} | nz={100*nz:5.1f}% | z_S2={z_s2:+6.2f} | z_FIN: ALL={z_a:+6.2f} CLN={z_c:+6.2f} LA={z_l:+6.2f} ~FUT={z_nf:+6.2f}", flush=True)

    # =========================================================================
    # PROBE D: TRANSDUCTIVE CO-RETRIEVAL AUDIENCE GRAPH (LOO_other_s1, uemb, M)
    # =========================================================================
    print(f"\n=== PROBE D: TRANSDUCTIVE CO-RETRIEVAL AUDIENCE GRAPH ({time.time()-t0:.1f}s) ===", flush=True)
    # Normalize user_embedding
    unorm = np.linalg.norm(vuemb, axis=1, keepdims=True)
    uunit = np.where(unorm > 1e-3, vuemb / np.maximum(unorm, 1e-3), 0.0).astype(np.float32)

    # Also test coverage on TEST
    tm = np.load(NN / "test/m.npy").astype(np.int32)
    tiid = np.load(NN / "test/item_id.npy").astype(np.int32)
    tuid_f = np.load(NN / "test/user_id.npy").astype(np.int32)
    tu_cnt_i, tu_cnt = np.unique(tiid, return_counts=True)
    t_multi = np.isin(tiid, tu_cnt_i[tu_cnt >= 2])
    print(f"  [TEST] rows whose item appears in >=2 test feeds: {100*t_multi.mean():.2f}%", flush=True)

    # Compute LOO co-retrieval features on VAL using NO-CP score (`nocp_v = fin_v - wcp_v`), `ni2_v`, `log(M)`, `uunit`, `f1`, `f3`, `f5`
    nocp_v = fin_v - wcp_v
    nocp_fz = fz_np(nocp_v, vm)
    ni2_fz = fz_np(ni2_v, vm)
    logm_r = np.log(np.repeat(vm, vm).astype(np.float64))

    ord_i = np.argsort(viid, kind="mergesort")
    si = viid[ord_i]
    sf = vfidx[ord_i]
    su = vuid[ord_i]
    chg = np.flatnonzero(np.r_[True, si[1:] != si[:-1], True])
    seg_len = np.diff(chg)

    loo_nocp = np.zeros(len(viid), dtype=np.float64)
    loo_nocp_fz = np.zeros(len(viid), dtype=np.float64)
    loo_ni2_fz = np.zeros(len(viid), dtype=np.float64)
    loo_logm = np.zeros(len(viid), dtype=np.float64)
    loo_u_cos = np.zeros(len(viid), dtype=np.float64)
    loo_u_max = np.zeros(len(viid), dtype=np.float64)
    loo_cnt = np.zeros(len(viid), dtype=np.float64)
    # Weighted by cos(u_q, u_other)+0.2!
    loo_nocp_ucos = np.zeros(len(viid), dtype=np.float64)

    for seg in np.flatnonzero(seg_len >= 2):
        a, b = int(chg[seg]), int(chg[seg + 1])
        rows = ord_i[a:b]
        f_s = sf[a:b]
        u_s = su[a:b]
        L = b - a
        sc_n = nocp_v[rows]
        sc_nf = nocp_fz[rows]
        sc_ni = ni2_fz[rows]
        lm_s = logm_r[rows]
        ue_s = uunit[f_s]  # [L, 128]
        # Pairwise user cosine [L, L]
        if L <= 256:
            sim_u = ue_s @ ue_s.T
        else:
            # Mean user vector approximation for ultra-popular items
            u_sum = ue_s.sum(axis=0)
            sim_u = None
        for idx_k in range(L):
            r_idx = rows[idx_k]
            qu = u_s[idx_k]
            qf = f_s[idx_k]
            keep = (f_s != qf) & ((qu == 0) | (u_s != qu))
            nk = int(keep.sum())
            if nk == 0:
                continue
            loo_cnt[r_idx] = np.log1p(nk)
            loo_nocp[r_idx] = sc_n[keep].mean()
            loo_nocp_fz[r_idx] = sc_nf[keep].mean()
            loo_ni2_fz[r_idx] = sc_ni[keep].mean()
            loo_logm[r_idx] = lm_s[keep].mean()
            if sim_u is not None:
                su_k = sim_u[idx_k, keep]
                loo_u_cos[r_idx] = float(su_k.mean())
                loo_u_max[r_idx] = float(su_k.max())
                w = np.maximum(su_k, 0.0) ** 2 + 1e-4
                loo_nocp_ucos[r_idx] = float((w * sc_nf[keep]).sum() / w.sum())
            else:
                u_other = (u_sum - ue_s[idx_k]) / max(nk, 1)
                loo_u_cos[r_idx] = float(np.dot(ue_s[idx_k], u_other))
                loo_u_max[r_idx] = loo_u_cos[r_idx]
                loo_nocp_ucos[r_idx] = loo_nocp_fz[r_idx]

    rep("D_loo_other_nocp_raw", loo_nocp)
    rep("D_loo_other_nocp_fz", loo_nocp_fz)
    rep("D_loo_other_ni2_fz", loo_ni2_fz)
    rep("D_loo_other_nocp_diff(self-loo)", np.where(loo_cnt > 0, nocp_fz - loo_nocp_fz, 0.0))
    rep("D_loo_other_nocp_ucos_wt", loo_nocp_ucos)
    rep("D_loo_other_uemb_cos_mean", loo_u_cos)
    rep("D_loo_other_uemb_cos_max", loo_u_max)
    rep("D_loo_other_logM_mean", loo_logm)
    rep("D_loo_other_cnt", loo_cnt)

    # Also check: what about PAST-ONLY vs FUTURE-ONLY LOO co-retrieval on val?! (Separates real-time vs causal!)
    loo_ni2_past = np.zeros(len(viid), dtype=np.float64)
    loo_ni2_fut = np.zeros(len(viid), dtype=np.float64)
    loo_u_past = np.zeros(len(viid), dtype=np.float64)
    loo_u_fut = np.zeros(len(viid), dtype=np.float64)
    for seg in np.flatnonzero(seg_len >= 2):
        a, b = int(chg[seg]), int(chg[seg + 1])
        rows = ord_i[a:b]
        f_s = sf[a:b]; u_s = su[a:b]; t_s = vts[rows]; sc_ni = ni2_fz[rows]; ue_s = uunit[f_s]
        L = b - a
        if L > 256:
            continue
        sim_u = ue_s @ ue_s.T
        for idx_k in range(L):
            r_idx = rows[idx_k]; qu = u_s[idx_k]; qf = f_s[idx_k]; qt = t_s[idx_k]
            base_k = (f_s != qf) & ((qu == 0) | (u_s != qu))
            kp = base_k & (t_s <= qt)
            kf = base_k & (t_s > qt)
            if kp.any():
                loo_ni2_past[r_idx] = sc_ni[kp].mean()
                loo_u_past[r_idx] = sim_u[idx_k, kp].mean()
            if kf.any():
                loo_ni2_fut[r_idx] = sc_ni[kf].mean()
                loo_u_fut[r_idx] = sim_u[idx_k, kf].mean()
    rep("D_loo_ni2_PAST_only", loo_ni2_past)
    rep("D_loo_ni2_FUT_only", loo_ni2_fut)
    rep("D_loo_uemb_PAST_only", loo_u_past)
    rep("D_loo_uemb_FUT_only", loo_u_fut)

    # =========================================================================
    # PROBE A: EXACT GLOBAL `f2` REGION EQUIVALENCE GRAPH (VAL + HISTORY MATCH!)
    # =========================================================================
    print(f"\n=== PROBE A: GLOBAL `f2` REGION GRAPH & `f1`/`f2`/`f3` DECODING ({time.time()-t0:.1f}s) ===", flush=True)
    # Test transitivity & component structure of f2 equality on VAL first (fast, exact!)
    # Also scan train_292k f2 (27M rows!) to assign global region_id to as many history items as possible!
    parent = {}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Build f2 union-find over val feeds (quantize f2 to 1e-5, skip f2 <= 1e-5)
    # Wait: test on val + train_292k! First test val-only to check component count & size distribution
    # Better: use dense array indexed by compact item_id for speed!
    v_hiid = np.load(NN / "val/history__item_id.npy").astype(np.int32)
    v_het = np.load(NN / "val/history__event_type.npy").astype(np.int8)
    v_ho = np.r_[0, np.cumsum(vh, dtype=np.int64)]

    # Collect unique items in val candidates + val histories
    val_items = np.unique(np.concatenate([viid, v_hiid[v_hiid > 0]]))
    # Build f2 union-find on train_292k + val (27M + 1.4M rows -> map only items appearing in train_292k+val)
    # Fast C-like union-find using numpy int32 array over max_item_id? Check max item_id!
    max_id = max(int(viid.max()), int(v_hiid.max()))
    print(f"  val max item_id = {max_id:,}, unique val cand+hist items = {len(val_items):,}", flush=True)

    # Test how many val history items appear as candidates in train_292k (or full train)!
    tr292_iid = np.load(SCR70 / "transgraph_v1/train_292k_item_id.npy", mmap_mode="r")
    tr292_f2 = np.load(SCR70 / "transgraph_v1/train_292k_f2.npy", mmap_mode="r")
    tr292_m = np.load(SCR70 / "transgraph_v1/train_292k_m.npy").astype(np.int32)
    u_tr292 = np.unique(np.asarray(tr292_iid))
    vh_in_tr292 = np.isin(v_hiid, u_tr292).mean()
    vc_in_tr292 = np.isin(viid, u_tr292).mean()
    print(f"  Overlap w/ train_292k candidates: val_hist={100*vh_in_tr292:.2f}%, val_cand={100*vc_in_tr292:.2f}%", flush=True)

    # Also check overlap of val_hist with ALL 3.15M train candidates!
    tr_all_iid = np.load(NN / "train/item_id.npy", mmap_mode="r")
    vh_uniq = np.unique(v_hiid[v_hiid > 0])
    vh_seen_tr = np.zeros(len(vh_uniq), dtype=bool)
    for s in range(0, len(tr_all_iid), 25_000_000):
        chunk = np.asarray(tr_all_iid[s:s + 25_000_000])
        pos = np.searchsorted(vh_uniq, chunk)
        ok = (pos < len(vh_uniq))
        p_ok = pos[ok]
        hit = vh_uniq[p_ok] == chunk[ok]
        vh_seen_tr[p_ok[hit]] = True
    vh_pos = np.searchsorted(vh_uniq, np.maximum(v_hiid, 0))
    vh_in_all_tr = ((v_hiid > 0) & vh_seen_tr[np.minimum(vh_pos, len(vh_uniq) - 1)]).mean()
    print(f"  Overlap w/ ALL 3.15M train candidates: val_hist={100*vh_in_all_tr:.2f}% (unique hist items={100*vh_seen_tr.mean():.2f}%)", flush=True)

    # Check f2 equality transitivity & component count on VAL itself!
    # Map unique val candidate items to 0..U-1
    u_vc, inv_vc = np.unique(viid, return_inverse=True)
    par = np.arange(len(u_vc), dtype=np.int32)
    def dsu_find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    n_edges = 0
    for f in range(len(vm)):
        s, e = int(voff[f]), int(voff[f + 1])
        f2f = vf2[s:e]
        ids = inv_vc[s:e]
        nz = np.flatnonzero(f2f > 1e-5)
        if len(nz) < 2:
            continue
        q2 = np.round(f2f[nz] * 1e5).astype(np.int64)
        o2 = np.argsort(q2)
        q2s = q2[o2]; ids_s = ids[nz[o2]]
        for k in range(1, len(q2s)):
            if q2s[k] == q2s[k - 1]:
                ra, rb = dsu_find(int(ids_s[k - 1])), dsu_find(int(ids_s[k]))
                if ra != rb:
                    par[rb] = ra
                    n_edges += 1
    roots = np.array([dsu_find(i) for i in range(len(u_vc))], dtype=np.int32)
    ur, rc = np.unique(roots, return_counts=True)
    top_rc = np.sort(rc)[::-1][:15]
    print(f"  [VAL-only f2 DSU] unique cand items={len(u_vc):,}, merges={n_edges:,}, components={len(ur):,}, top-15 component sizes={top_rc.tolist()}", flush=True)
    # Check if two items in the SAME largest component EVER have DIFFERENT f2 in another feed!
    # Pick top component and check consistency across feeds
    comp_id = roots[inv_vc]
    n_same_comp_same_f2 = 0
    n_same_comp_diff_f2 = 0
    for f in range(min(len(vm), 3000)):
        s, e = int(voff[f]), int(voff[f + 1])
        f2f = vf2[s:e]; cf = comp_id[s:e]
        nz = np.flatnonzero(f2f > 1e-5)
        if len(nz) < 2:
            continue
        # group by comp_id
        o = np.argsort(cf[nz])
        cs = cf[nz[o]]; fs = f2f[nz[o]]
        for k in range(1, len(cs)):
            if cs[k] == cs[k - 1]:
                if abs(fs[k] - fs[k - 1]) < 1e-5:
                    n_same_comp_same_f2 += 1
                else:
                    n_same_comp_diff_f2 += 1
    print(f"  [VAL f2 transitivity check] same_comp & same_f2={n_same_comp_same_f2:,} vs same_comp & DIFF_f2={n_same_comp_diff_f2:,} (purity={100*n_same_comp_same_f2/max(n_same_comp_same_f2+n_same_comp_diff_f2,1):.2f}%)", flush=True)

    # =========================================================================
    # PROBE C: ITEM EMBEDDING DRIFT (`e_val - e_train`) RAO Z-SCORE ABOVE v060_FINAL!
    # =========================================================================
    print(f"\n=== PROBE C: ITEM EMBEDDING DRIFT (TRAIN->VAL) ABOVE v060_FINAL ({time.time()-t0:.1f}s) ===", flush=True)
    tr_eidx_mm = np.load(NN / "train/item_id__embedding_idx.npy", mmap_mode="r")
    vc_tr_e = np.full(len(u_vc), -1, dtype=np.int32)
    for s in range(0, len(tr_all_iid), 25_000_000):
        ci = np.asarray(tr_all_iid[s:s + 25_000_000])
        ce = np.asarray(tr_eidx_mm[s:s + 25_000_000])
        pos = np.searchsorted(u_vc, ci)
        ok = (pos < len(u_vc)) & (ce >= 0)
        p_ok = pos[ok]; ci_ok = ci[ok]; ce_ok = ce[ok]
        hit = u_vc[p_ok] == ci_ok
        vc_tr_e[p_ok[hit]] = ce_ok[hit]

    v_tr_e = vc_tr_e[inv_vc]
    has_tv = (veidx >= 0) & (v_tr_e >= 0)
    meta_v = json.load(open(COMP / "val/item_embeddings/data.meta"))
    meta_tr = json.load(open(COMP / "train/item_embeddings/data.meta"))
    val_emb = np.memmap(COMP / "val/item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta_v["shape"]))
    tr_emb = np.memmap(COMP / "train/item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta_tr["shape"]))

    # Gather unique (veidx, tr_eidx) pairs once for speed!
    u_ve = np.full(len(u_vc), -1, dtype=np.int32)
    ok_v = veidx >= 0
    u_ve[inv_vc[ok_v]] = veidx[ok_v]
    u_both = np.flatnonzero((u_ve >= 0) & (vc_tr_e >= 0))
    print(f"  Unique val cand items w/ both val & train emb: {len(u_both):,} / {len(u_vc):,}", flush=True)
    # Sort by vc_tr_e for sequential disk reads of train_emb!! (10x faster than random mmap!)
    ord_te = np.argsort(vc_tr_e[u_both])
    ub_s = u_both[ord_te]
    ev_u = val_emb[u_ve[ub_s]].astype(np.float32)
    et_u = tr_emb[vc_tr_e[ub_s]].astype(np.float32)
    ev_n = np.linalg.norm(ev_u, axis=1, keepdims=True)
    et_n = np.linalg.norm(et_u, axis=1, keepdims=True)
    ev_unit = ev_u / np.maximum(ev_n, 1e-6)
    et_unit = et_u / np.maximum(et_n, 1e-6)
    cos_u = (ev_unit * et_unit).sum(axis=1)
    dnorm_u = (ev_n[:, 0] - et_n[:, 0])
    # Store back per unique item
    u_cos = np.ones(len(u_vc), dtype=np.float32)
    u_dnorm = np.zeros(len(u_vc), dtype=np.float32)
    u_de = np.zeros((len(u_vc), 128), dtype=np.float32)
    u_cos[ub_s] = cos_u
    u_dnorm[ub_s] = dnorm_u
    u_de[ub_s] = (ev_unit - et_unit)

    row_cos_tv = np.where(has_tv, u_cos[inv_vc], 1.0)
    row_drifted = (has_tv & (row_cos_tv < 0.9999)).astype(np.float64)
    row_drift_mag = np.where(has_tv, np.sqrt(np.maximum(2.0 - 2.0 * row_cos_tv, 0.0)), 0.0)
    row_dnorm = np.where(has_tv, u_dnorm[inv_vc], 0.0)
    # dot(u, e_val - e_tr) and dot(hrec, e_val - e_tr)
    hrec_v = np.load(D49 / "emb_292k/val_hrec_emb.npy").astype(np.float32)
    hrec_n = np.linalg.norm(hrec_v, axis=1, keepdims=True)
    hrec_u = np.where(hrec_n > 1e-6, hrec_v / np.maximum(hrec_n, 1e-6), 0.0)
    dot_u_de = np.zeros(len(viid), dtype=np.float32)
    dot_h_de = np.zeros(len(viid), dtype=np.float32)
    idx_d = np.flatnonzero(has_tv & (row_cos_tv < 0.9999))
    dot_u_de[idx_d] = (uunit[vfidx[idx_d]] * u_de[inv_vc[idx_d]]).sum(axis=1)
    dot_h_de[idx_d] = (hrec_u[vfidx[idx_d]] * u_de[inv_vc[idx_d]]).sum(axis=1)

    rep("C_emb_drifted_flag", row_drifted)
    rep("C_emb_drift_L2_mag", row_drift_mag)
    rep("C_emb_dnorm(ev-et)", row_dnorm)
    rep("C_dot(user_emb, e_val - e_tr)", dot_u_de)
    rep("C_dot(hrec_emb, e_val - e_tr)", dot_h_de)
    del u_de, ev_u, et_u, ev_unit, et_unit

    # =========================================================================
    # PROBE E: UNTAPPED EXISTING PACKS ABOVE v060_FINAL!
    # =========================================================================
    print(f"\n=== PROBE E: UNTAPPED EXISTING FEATURE PACKS ABOVE v060_FINAL ({time.time()-t0:.1f}s) ===", flush=True)
    # 1. b2_stitched_hist
    b2_dir = SCR60 / "outputs/b2_stitched_hist"
    if b2_dir.exists():
        for p in sorted(b2_dir.glob("val_*.npy")):
            arr = np.load(p)
            print(f"  [b2_stitched_hist] {p.name}: shape={arr.shape}", flush=True)
            if arr.ndim == 2 and arr.shape[0] == len(viid):
                for c in range(min(arr.shape[1], 12)):
                    rep(f"E_b2_{p.stem}[{c}]", arr[:, c])
            elif arr.ndim == 1 and len(arr) == len(viid):
                rep(f"E_b2_{p.stem}", arr)
    # 2. hgran20_v1
    hg_p = SCR70 / "hgran20_v1/val_hgran20.npy"
    if hg_p.exists():
        hg = np.load(hg_p)
        print(f"  [hgran20_v1] shape={hg.shape}", flush=True)
        for c in range(hg.shape[1]):
            z_a, _ = rao_z(hg[:, c], r_fin, vm, all_v)
            z_c, _ = rao_z(hg[:, c], r_fin, vm, cln_f)
            z_l, _ = rao_z(hg[:, c], r_fin, vm, late_v)
            if max(abs(z_a), abs(z_c), abs(z_l)) >= 1.5:
                rep(f"E_hgran20[{c:02d}]", hg[:, c])
    # 3. crowd_f15_v1
    cr_p = SCR70 / "crowd_f15_v1/val_crowd8.npy"
    if cr_p.exists():
        cr = np.load(cr_p)
        for c in range(cr.shape[1]):
            z_a, _ = rao_z(cr[:, c], r_fin, vm, all_v)
            z_c, _ = rao_z(cr[:, c], r_fin, vm, cln_f)
            z_l, _ = rao_z(cr[:, c], r_fin, vm, late_v)
            if max(abs(z_a), abs(z_c), abs(z_l)) >= 1.5:
                rep(f"E_crowd8[{c}]", cr[:, c])
    # 4. g16_v3_clean - g16_old!
    g16_new = np.load(SCR70 / "g16_v3_clean/val_g16.npy")
    g16_old = np.load(D42 / "global16/val_g16.npy")
    for c in range(g16_new.shape[1]):
        diff = g16_new[:, c].astype(np.float64) - g16_old[:, c].astype(np.float64)
        z_a, _ = rao_z(diff, r_fin, vm, all_v)
        z_c, _ = rao_z(diff, r_fin, vm, cln_f)
        z_l, _ = rao_z(diff, r_fin, vm, late_v)
        if max(abs(z_a), abs(z_c), abs(z_l)) >= 1.5:
            rep(f"E_dg16v3[{c:02d}]", diff)

    # =========================================================================
    # PROBE B: SHORT-DT [0.1m, 20m) f5 DROP PHYSICS CONDITIONED ON PRIOR!
    # =========================================================================
    print(f"\n=== PROBE B: SHORT-DT [0.1m, 20m) f5 DROP PHYSICS ON 292K RANDOM TRAIN ({time.time()-t0:.1f}s) ===", flush=True)
    tg = SCR70 / "transgraph_v1"
    m292 = np.load(tg / "train_292k_m.npy").astype(np.int32)
    y292 = np.load(tg / "train_292k_y.npy").astype(np.int8)
    iid292 = np.load(tg / "train_292k_item_id.npy")
    f5_292 = np.load(tg / "train_292k_f5.npy").astype(np.float32)
    pr_292 = np.load(tg / "train_292k_sharp_prior.npy").astype(np.float32)
    ws_292 = np.load(tg / "train_292k_win_shard.npy").astype(np.int32)
    feeds_292k = np.load(ROOT / "runs/v042/causal_292k_graph_ev/feeds_292k.npy").astype(np.int64)
    ts_292f = np.load(NN / "train/timestamp.npy")[feeds_292k].astype(np.int64)
    prand_292 = np.load(ROOT / "artifacts/random_feeds/train_adv.npy")[feeds_292k]
    # Use high-purity random feeds (p_rand >= 0.85, ~110k feeds!) within same win_shard!
    ts_292 = np.repeat(ts_292f, m292)
    ws_r = np.repeat(ws_292, m292)
    pr_f_r = np.repeat(prand_292, m292)
    key = ws_r.astype(np.int64) * 100_000_000 + iid292.astype(np.int64)
    o = np.lexsort((ts_292, key))
    sk = key[o]; st = ts_292[o]; sf5 = f5_292[o]; sy = y292[o]; spr = pr_292[o]; spf = pr_f_r[o]
    same = (sk[1:] == sk[:-1]) & (spf[:-1] >= 0.85)
    dt = st[1:] - st[:-1]
    df5 = sf5[1:] - sf5[:-1]
    warm = (sf5[:-1] > 0.02) & (sf5[:-1] < 0.97)
    # Calibrate base probability from spr on high-purity random rows
    # Compare actual CTR vs mean(expit(spr)) for up / flat / dn in short dt bins!
    from scipy.special import expit
    # Fit quick 2-param calibration on random train
    sub_idx = np.flatnonzero(pr_f_r >= 0.85)[::20]
    from scipy.optimize import minimize
    X_c = np.column_stack([pr_292[sub_idx].astype(np.float64), np.ones(len(sub_idx))])
    y_c = y292[sub_idx].astype(np.float64)
    wc = minimize(lambda w: np.mean(np.logaddexp(0.0, X_c @ w) - y_c * (X_c @ w)), [1.0, -4.0], method="BFGS").x
    p0 = expit(wc[0] * spr[:-1] + wc[1])

    print("  [HIGH-PURITY RANDOM TRAIN WARM] Prior-adjusted CTR / E[p0] by (dt, df5 sign):", flush=True)
    for lo, hi in [(1, 300), (300, 600), (600, 960), (960, 1200), (1200, 1800), (1800, 3600), (3600, 7200)]:
        mk = same & warm & (dt >= lo) & (dt < hi)
        if mk.sum() < 500:
            continue
        m_up = mk & (df5 > 1e-6)
        m_fl = mk & (np.abs(df5) <= 1e-6)
        m_dn = mk & (df5 < -1e-6)
        def stat(m_):
            n = int(m_.sum())
            if n < 20: return "   n/a  "
            obs = sy[:-1][m_].mean()
            exp = p0[m_].mean()
            return f"{obs/max(exp,1e-6):.3f}x({int(sy[:-1][m_].sum()):3d}/{n:5d})"
        print(f"    dt=[{lo:4d},{hi:4d})s | UP: {stat(m_up):18s} | FLAT: {stat(m_fl):18s} | DN: {stat(m_dn):18s}", flush=True)

    # =========================================================================
    # PROBE F: PYTORCH CPU THROUGHPUT BENCHMARK (24 THREADS)
    # =========================================================================
    print(f"\n=== PROBE F: PYTORCH CPU THROUGHPUT BENCHMARK ({time.time()-t0:.1f}s) ===", flush=True)
    torch.set_num_threads(24)
    # Benchmark TransGraph-like EdgeBiasedSetBlock [B=32, M=128, D=192] forward+backward
    B, M, D = 32, 128, 192
    x = torch.randn(B, M, D, requires_grad=True)
    lin1 = torch.nn.Linear(D, 3 * D)
    lin2 = torch.nn.Linear(D, D)
    ff1 = torch.nn.Linear(D, 2 * D)
    ff2 = torch.nn.Linear(2 * D, D)
    t_b = time.time()
    for _ in range(20):
        q, k, v = lin1(x).chunk(3, dim=-1)
        q = q.view(B, M, 6, 32).transpose(1, 2)
        k = k.view(B, M, 6, 32).transpose(1, 2)
        v = v.view(B, M, 6, 32).transpose(1, 2)
        y = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        y = lin2(y.transpose(1, 2).reshape(B, M, D))
        z = ff2(torch.nn.functional.silu(ff1(y)))
        loss = z.sum()
        loss.backward()
    dt_b = time.time() - t_b
    print(f"  [CPU SetBlock B=32 M=128 D=192, 24 threads] 20 fwd+bwd steps in {dt_b:.2f}s -> {20*B/dt_b:.0f} feeds/sec (~{240000/(20*B/dt_b)/60:.1f} min/epoch for 240k feeds!)", flush=True)
    print(f"\nAll forensics complete in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
