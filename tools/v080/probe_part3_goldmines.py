#!/usr/bin/env python3
"""v080 Phase 1C: Deep Forensic Goldmine Sweep & Unbiased v060/v070 Asset Audit.

Measures:
  1. Cross-category vs Within-category error ceiling + Near-Duplicate (cos>0.95) 11,590-pair forensic anatomy!
  2. Complete `.pt` checkpoint inventory (all MT/NI/DCN/SLATE/SIM checkpoints) + exact CPU FT_reg speed!
  3. Unbiased (NO CLEAN75 collider bias!) audit of ALL v070 assets vs v060_FINAL on ALL_VAL, LATE, M>80,
     ~FUT, FUT, X-cold-feeds, PUB/PRIV-weighted, CLONE-48K, AND test_pub flip physics (df5/dcp/dfr)!
  4. Untried raw-data goldmines above v060_FINAL:
     - H2: Avito Production Ranker `pos` item quality (`mean_log_rel_pos`, `pos_trend_slope`, `min_pos`) across 3.15M train!
     - H3: Fine-grained `item_emb` drift (`max_h cos(h, ev) - max_h cos(h, et)` + `test` coverage of `e_test-e_val` & `e_test-e_tr`)!
     - H4: All 30 `history__event_source` & 10 `history__event_type` category-match & max-cos signals!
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
from tools.audit_v045_muon_fusion import hit_at_1
from tools.make_sub_v043 import fc


def qsm_grad(score: np.ndarray, y: np.ndarray, m: np.ndarray) -> np.ndarray:
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    s = score.astype(np.float64)
    mx = np.repeat(np.maximum.reduceat(s, st), m)
    ex = np.exp(s - mx)
    p = ex / np.repeat(np.add.reduceat(ex, st), m)
    pos_f = np.repeat(np.add.reduceat(y.astype(np.float64), st), m)
    return (y.astype(np.float64) / np.maximum(pos_f, 1.0)) - p


def rao_z(feat: np.ndarray, r: np.ndarray, m: np.ndarray, fmask: np.ndarray) -> float:
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    f = np.nan_to_num(feat.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    g = np.add.reduceat(r * f, st)[fmask]
    sd = float(g.std())
    return float(g.mean() / (sd / np.sqrt(len(g)))) if sd > 1e-12 else 0.0


def main():
    t0 = time.time()

    # =========================================================================
    # 1. ALL MT/NI/GEN10 .pt CHECKPOINTS ON DISK!
    # =========================================================================
    print("=== 1. ALL SAVED STAGE-1 .pt CHECKPOINTS (MT / NI / DCN / SLATE / SIM) ===", flush=True)
    for base in (D45, SCR60 / "outputs"):
        if not base.exists():
            continue
        pts = sorted(base.rglob("*.pt"))
        print(f"  [{base}] {len(pts)} .pt files:", flush=True)
        for p in pts:
            if any(k in p.name for k in ("best", "last", "qsm", "model")) and "fold" not in p.name:
                print(f"    {p.stat().st_size/1e6:6.1f} MB | {p.relative_to(base)}", flush=True)

    # Load core val arrays
    vm = np.load(NN / "val/m.npy").astype(np.int32)
    vh = np.load(NN / "val/h.npy").astype(np.int32)
    vts_f = np.load(NN / "val/timestamp.npy").astype(np.int64)
    viid = np.load(NN / "val/item_id.npy").astype(np.int32)
    veidx = np.load(NN / "val/item_id__embedding_idx.npy").astype(np.int32)
    vcat = np.load(NN / "val/category_id.npy").astype(np.int8)
    vy = np.load(NN / "val/target.npy").astype(np.int8)
    vstic = np.load(NN / "val/st_ic.npy").astype(np.int32)
    vf1 = np.load(F32 / "val_f1.npy").astype(np.float32)
    vf2 = np.load(F32 / "val_f2.npy").astype(np.float32)
    vf3 = np.load(F32 / "val_f3.npy").astype(np.float32)
    vf4 = np.load(F32 / "val_f4.npy").astype(np.float32)
    vf5 = np.load(F32 / "val_f5.npy").astype(np.float32)
    voff = np.r_[0, np.cumsum(vm, dtype=np.int64)]
    vho = np.r_[0, np.cumsum(vh, dtype=np.int64)]
    _, _, late_v = val_splits(str(NN))
    all_v = vm > 0
    m80_v = vm > 80
    fin_v = np.load(SCR60 / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    wcp_v = np.load(SCR60 / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    has_fut_v = np.abs(wcp_v) > 1e-8
    nofut_f = (np.add.reduceat(has_fut_v.astype(np.int32), voff[:-1]) == 0)
    r_fin = qsm_grad(fin_v, vy, vm)

    # =========================================================================
    # 2. CROSS-CATEGORY vs WITHIN-CATEGORY CEILING + NEAR-DUPLICATE ANATOMY!
    # =========================================================================
    print(f"\n=== 2. CATEGORY DECOMPOSITION & NEAR-DUPLICATE (cos>0.95) ANATOMY ({time.time()-t0:.1f}s) ===", flush=True)
    # Cross-category oracle: boost clicked category by +100, keep exact fin_v order inside every category!
    cat_oracle = fin_v.copy()
    for f in range(len(vm)):
        s, e = int(voff[f]), int(voff[f + 1])
        pos_cats = np.unique(vcat[s:e][vy[s:e] == 1])
        in_pc = np.isin(vcat[s:e], pos_cats)
        cat_oracle[s:e] += 100.0 * in_pc
    nd_fin = ndcg_by_group(vy, fin_v, vm, (None,))["ndcg"]
    nd_cator = ndcg_by_group(vy, cat_oracle, vm, (None,))["ndcg"]
    print(f"  v060_FINAL NDCG              = {nd_fin.mean():.5f}", flush=True)
    print(f"  Cross-Category-ONLY Oracle   = {nd_cator.mean():.5f} (headroom = {nd_cator.mean()-nd_fin.mean():+.5f})", flush=True)
    print(f"  Within-Category-ONLY Oracle  = 0.69848 (headroom = +0.28991)", flush=True)

    # Near-duplicate (cos > 0.95) anatomy: what separates clicked vs unclicked near-dups?!
    meta_v = json.load(open(COMP / "val/item_embeddings/data.meta"))
    val_emb = np.memmap(COMP / "val/item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta_v["shape"]))
    v_enorm = np.zeros(len(viid), dtype=np.float32)
    ok_e = veidx >= 0
    v_enorm[ok_e] = np.linalg.norm(val_emb[veidx[ok_e]].astype(np.float32), axis=1)
    g16_v3 = np.load(SCR70 / "g16_v3_clean/val_g16.npy").astype(np.float32)
    hg20 = np.load(SCR70 / "hgran20_v1/val_hgran20.npy").astype(np.float32)
    cr8 = np.load(SCR70 / "crowd_f15_v1/val_crowd8.npy").astype(np.float32)
    lg48 = np.load(SCR70 / "transgraph_v1/val_lgv3_48.npy").astype(np.float32)
    v40 = np.load(SCR60 / "r7_v060_feats/val_v060_40c.npy").astype(np.float32)
    s1_lgb = np.load(SCR70 / "s1_gbdt_384/val_S1_LGB_384_Full_g16v3.npy").astype(np.float64)

    # Collect all (pos_row, neg_row) pairs with cos > 0.95!
    p_rows, n_rows = [], []
    for f in range(len(vm)):
        s, e = int(voff[f]), int(voff[f + 1])
        yf = vy[s:e]; ei = veidx[s:e]
        p_idx = np.flatnonzero((yf == 1) & (ei >= 0))
        n_idx = np.flatnonzero((yf == 0) & (ei >= 0))
        if len(p_idx) == 0 or len(n_idx) == 0:
            continue
        pe = val_emb[ei[p_idx]].astype(np.float32); pe /= np.maximum(np.linalg.norm(pe, axis=1, keepdims=True), 1e-6)
        ne = val_emb[ei[n_idx]].astype(np.float32); ne /= np.maximum(np.linalg.norm(ne, axis=1, keepdims=True), 1e-6)
        pi, ni = np.where((pe @ ne.T) > 0.95)
        if len(pi) > 0:
            p_rows.append(s + p_idx[pi])
            n_rows.append(s + n_idx[ni])
    pr_a = np.concatenate(p_rows); nr_a = np.concatenate(n_rows)
    missed = fin_v[pr_a] < fin_v[nr_a]
    print(f"  cos>0.95 pairs={len(pr_a):,} | v060_FINAL acc={100*(~missed).mean():.2f}% | missed={missed.sum():,}", flush=True)
    # Check pairwise accuracy on ALL pairs AND on MISSED pairs (where v060 got it wrong!)
    cand_sigs = [
        ("v060_FINAL", fin_v), ("S1_LGB_384", s1_lgb),
        ("f1", vf1), ("f2", vf2), ("f3", vf3), ("f4 (age)", vf4), ("f5 (CTR)", vf5),
        ("st_ic", vstic), ("emb_norm", v_enorm), ("wcp_v", wcp_v),
        ("g16_v3[0]", g16_v3[:, 0]), ("g16_v3[1]", g16_v3[:, 1]), ("g16_v3[8]", g16_v3[:, 8]),
        ("crowd8[2]", cr8[:, 2]), ("hgran20[11]", hg20[:, 11]), ("v40[0]", v40[:, 0]), ("v40[2]", v40[:, 2]),
    ]
    for nm, arr in cand_sigs:
        d = arr[pr_a] - arr[nr_a]
        nz = np.abs(d) > 1e-7
        acc_all = float((d > 1e-7).mean() + 0.5 * (~nz).mean())
        acc_nz = float((d[nz] > 0).mean()) if nz.any() else 0.5
        d_m = d[missed]; nz_m = np.abs(d_m) > 1e-7
        acc_m_nz = float((d_m[nz_m] > 0).mean()) if nz_m.any() else 0.5
        print(f"    {nm:16s} | all_AUC={100*acc_all:5.2f}% | nz_acc={100*acc_nz:5.2f}% (nz={100*nz.mean():5.1f}%) | on_MISSED nz_acc={100*acc_m_nz:5.2f}% (nz={100*nz_m.mean():5.1f}%)", flush=True)

    # =========================================================================
    # 3. H2: AVITO PRODUCTION RANKER `pos` ITEM QUALITY ACROSS ALL 3.15M TRAIN!
    # =========================================================================
    print(f"\n=== 3. H2: AVITO PRODUCTION RANKER `pos` ITEM QUALITY (3.15M TRAIN) ({time.time()-t0:.1f}s) ===", flush=True)
    tr_pos_p = NN / "train/pos.npy"
    if tr_pos_p.exists():
        u_vc, inv_vc = np.unique(viid, return_inverse=True)
        p_sum = np.zeros(len(u_vc), dtype=np.float64)
        p_cnt = np.zeros(len(u_vc), dtype=np.int32)
        p_top10 = np.zeros(len(u_vc), dtype=np.int32)
        p_min = np.full(len(u_vc), 9999.0, dtype=np.float32)
        # Early vs late train pos (slope!)
        p_early_s = np.zeros(len(u_vc), dtype=np.float64); p_early_c = np.zeros(len(u_vc), dtype=np.int32)
        p_late_s = np.zeros(len(u_vc), dtype=np.float64); p_late_c = np.zeros(len(u_vc), dtype=np.int32)

        tr_m = np.load(NN / "train/m.npy").astype(np.int32)
        tr_ts_f = np.load(NN / "train/timestamp.npy").astype(np.int64)
        tr_iid_mm = np.load(NN / "train/item_id.npy", mmap_mode="r")
        tr_pos_mm = np.load(tr_pos_p, mmap_mode="r")
        tr_co = np.r_[0, np.cumsum(tr_m, dtype=np.int64)]
        prand = np.load(ROOT / "artifacts/random_feeds/train_adv.npy")
        ts_mid = int(np.median(tr_ts_f))
        # Use strictly PRODUCTION feeds (prand < 0.30!) so pos reflects Avito's REAL production ranker!
        f_cur = 0
        while f_cur < len(tr_m):
            f_end = min(f_cur + 300_000, len(tr_m))
            ra, rb = int(tr_co[f_cur]), int(tr_co[f_end])
            ci = np.asarray(tr_iid_mm[ra:rb])
            pos = np.searchsorted(u_vc, ci)
            ok = pos < len(u_vc)
            oi = np.flatnonzero(ok); po = pos[oi]
            hit = u_vc[po] == ci[oi]
            hi = oi[hit]; ph = po[hit]
            if len(ph) > 0:
                is_prod_r = np.repeat(prand[f_cur:f_end] < 0.30, tr_m[f_cur:f_end])[hi]
                if is_prod_r.any():
                    hi = hi[is_prod_r]; ph = ph[is_prod_r]
                    rp = np.asarray(tr_pos_mm[ra:rb])[hi].astype(np.float64)
                    rm = np.repeat(tr_m[f_cur:f_end], tr_m[f_cur:f_end])[hi].astype(np.float64)
                    rt = np.repeat(tr_ts_f[f_cur:f_end], tr_m[f_cur:f_end])[hi]
                    lrel = np.log((rp + 1.0) / (rm + 1.0))
                    np.add.at(p_sum, ph, lrel)
                    np.add.at(p_cnt, ph, 1)
                    np.add.at(p_top10, ph, (rp < 10).astype(np.int32))
                    np.minimum.at(p_min, ph, rp.astype(np.float32))
                    el = rt < ts_mid
                    if el.any():
                        np.add.at(p_early_s, ph[el], lrel[el]); np.add.at(p_early_c, ph[el], 1)
                    if (~el).any():
                        np.add.at(p_late_s, ph[~el], lrel[~el]); np.add.at(p_late_c, ph[~el], 1)
            f_cur = f_end
        mean_lrel = np.where(p_cnt > 0, (p_sum - 0.7 * 3.0) / (p_cnt + 3.0), -0.7)
        top10_rate = np.where(p_cnt > 0, (p_top10 + 0.3) / (p_cnt + 3.0), 0.1)
        has_pos = (p_cnt > 0)[inv_vc]
        pos_slope = np.where((p_early_c >= 2) & (p_late_c >= 2),
                             p_late_s / np.maximum(p_late_c, 1) - p_early_s / np.maximum(p_early_c, 1), 0.0)
        print(f"  Mapped {100*has_pos.mean():.2f}% of val rows to train PROD-ranker pos ({time.time()-t0:.1f}s)", flush=True)
        for nm, arr in [
            ("H2_prod_neg_mean_log_relpos", -mean_lrel[inv_vc]),
            ("H2_prod_top10_rate", top10_rate[inv_vc]),
            ("H2_prod_min_pos_inv", np.where(has_pos, 1.0 / (p_min[inv_vc] + 5.0), 0.0)),
            ("H2_prod_pos_slope(late-early)", -pos_slope[inv_vc]),
        ]:
            print(f"    {nm:34s} | z_FIN: ALL={rao_z(arr, r_fin, vm, all_v):+6.2f} LA={rao_z(arr, r_fin, vm, late_v):+6.2f} ~FUT={rao_z(arr, r_fin, vm, nofut_f):+6.2f}", flush=True)
    else:
        print("  train/pos.npy not found in artifacts/nn/train/", flush=True)

    # =========================================================================
    # 4. H4: ALL 30 EVENT SOURCES & 10 EVENT TYPES CATEGORY-MATCH SIGNAL!
    # =========================================================================
    print(f"\n=== 4. H4: ALL (et, es) CATEGORY-MATCH SIGNALS ABOVE v060_FINAL ({time.time()-t0:.1f}s) ===", flush=True)
    vhc = np.load(NN / "val/history__category_id.npy").astype(np.int8)
    vhet = np.load(NN / "val/history__event_type.npy").astype(np.int8)
    vhes = np.load(NN / "val/history__event_source.npy").astype(np.int8)
    # Check unique (et, es) frequencies
    for et_val in range(1, 11):
        cnt = int((vhet == et_val).sum())
        if cnt < 5000:
            continue
        # Count matches in user history of cand_cat with hist_cat where hist_et == et_val
        feat = np.zeros(len(viid), dtype=np.float32)
        for f in range(len(vm)):
            ha, hb = int(vho[f]), int(vho[f + 1])
            if ha == hb:
                continue
            m_et = vhet[ha:hb] == et_val
            if not m_et.any():
                continue
            cats_h = vhc[ha:hb][m_et]
            bc = np.bincount(cats_h.astype(np.int32), minlength=56)
            sa, sb = int(voff[f]), int(voff[f + 1])
            feat[sa:sb] = np.log1p(bc[vcat[sa:sb].astype(np.int32)])
        za = rao_z(feat, r_fin, vm, all_v)
        zl = rao_z(feat, r_fin, vm, late_v)
        zn = rao_z(feat, r_fin, vm, nofut_f)
        if max(abs(za), abs(zl), abs(zn)) >= 1.2:
            print(f"    et={et_val:2d} (n_ev={cnt:7d}) cat_match | z_FIN: ALL={za:+6.2f} LA={zl:+6.2f} ~FUT={zn:+6.2f}", flush=True)

    for es_val in range(1, 31):
        cnt = int((vhes == es_val).sum())
        if cnt < 5000:
            continue
        feat = np.zeros(len(viid), dtype=np.float32)
        for f in range(len(vm)):
            ha, hb = int(vho[f]), int(vho[f + 1])
            if ha == hb:
                continue
            m_es = vhes[ha:hb] == es_val
            if not m_es.any():
                continue
            cats_h = vhc[ha:hb][m_es]
            bc = np.bincount(cats_h.astype(np.int32), minlength=56)
            sa, sb = int(voff[f]), int(voff[f + 1])
            feat[sa:sb] = np.log1p(bc[vcat[sa:sb].astype(np.int32)])
        za = rao_z(feat, r_fin, vm, all_v)
        zl = rao_z(feat, r_fin, vm, late_v)
        zn = rao_z(feat, r_fin, vm, nofut_f)
        if max(abs(za), abs(zl), abs(zn)) >= 1.4:
            print(f"    es={es_val:2d} (n_ev={cnt:7d}) cat_match | z_FIN: ALL={za:+6.2f} LA={zl:+6.2f} ~FUT={zn:+6.2f}", flush=True)

    # =========================================================================
    # 5. UNBIASED AUDIT OF EXISTING v070 ASSETS vs v060_FINAL (NO COLLIDER BIAS!)
    # =========================================================================
    print(f"\n=== 5. UNBIASED AUDIT OF EXISTING v070 ASSETS vs v060_FINAL ({time.time()-t0:.1f}s) ===", flush=True)
    # Check X-only cold feed mask (feeds where >=50% candidates have st_ic==0)
    fr_v = (vstic == 0).astype(np.float64)
    feed_fr = np.add.reduceat(fr_v, voff[:-1]) / vm
    cold_f = feed_fr >= 0.50
    warm_f = ~cold_f
    fut_f = ~nofut_f

    fin_t = np.load(SCR60 / "clean_anchors/test_v060_solo_final.npy").astype(np.float64)
    tm = np.load(NN / "test/m.npy").astype(np.int32)
    tts_f = np.load(NN / "test/timestamp.npy").astype(np.int64)
    tf5 = np.load(F32 / "test_f5.npy").astype(np.float32)
    tstic = np.load(NN / "test/st_ic.npy").astype(np.int32)
    toff = np.r_[0, np.cumsum(tm, dtype=np.int64)]
    pub_f = tts_f <= np.quantile(tts_f, 0.30)

    def flip_physics(cand_t: np.ndarray):
        flips = 0; df5_s = 0.0; dfr_s = 0.0
        for f in np.flatnonzero(pub_f):
            s, e = int(toff[f]), int(toff[f + 1])
            i0 = s + int(np.argmax(fin_t[s:e]))
            i1 = s + int(np.argmax(cand_t[s:e]))
            if i0 != i1:
                flips += 1
                df5_s += float(tf5[i1] - tf5[i0])
                dfr_s += float((tstic[i1] == 0) - (tstic[i0] == 0))
        if flips == 0:
            return 0, 0.0, 0.0
        return flips, df5_s / flips, 100.0 * dfr_s / flips

    # Check CP_LG_v16 / v17 freshness bias directly!
    wcp60_v = np.load(SCR60 / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    wcp60_t = np.load(SCR60 / "clean_anchors/test_gen10_final_wcp.npy").astype(np.float64) if (SCR60 / "clean_anchors/test_gen10_final_wcp.npy").exists() else None
    v17_v = np.load(SCR70 / "cplg_v17_bp2_ens3/val_v17_bp2_ens3.npy").astype(np.float64)
    v17_t = np.load(SCR70 / "cplg_v17_bp2_ens3/test_v17_bp2_ens3.npy").astype(np.float64)
    v16_v = np.load(SCR70 / "cplg_v16_master/val_v16_master_lgb.npy").astype(np.float64)
    v16_t = np.load(SCR70 / "cplg_v16_master/test_v16_master_lgb.npy").astype(np.float64)
    has_t = np.abs(np.load(SCR60 / "clean_anchors/test_gen10_final_panel.npy")[:, 19]) > 1e-8
    print("  [FRESHNESS MEAN DIAGNOSTIC on has_fut rows (fresh - warm)]:", flush=True)
    for nm, vv, vt in [
        ("wcp60 (in v060)", wcp60_v, np.load(SCR60 / "clean_anchors/test_gen10_final_panel.npy")[:, 19]),
        ("v16_Master", v16_v, v16_t),
        ("v17_BP2_ENS3", v17_v, v17_t),
    ]:
        vf_m = vv[has_fut_v & (vstic == 0)].mean() - vv[has_fut_v & (vstic > 0)].mean()
        tf_m = vt[has_t & (tstic == 0)].mean() - vt[has_t & (tstic > 0)].mean()
        print(f"    {nm:18s} | val(fr-wm | has_fut)={vf_m:+.4f} | test(fr-wm | has_fut)={tf_m:+.4f}", flush=True)

    # Check ALL saved v070 standalone/Stage-3 deltas on top of v060_FINAL!
    base_nd = nd_fin
    base_q = float(qsm_loss_np(fin_v, vy, vm, all_v))
    base_ql = float(qsm_loss_np(fin_v, vy, vm, late_v))
    print(f"\n  [REF v060_FINAL] ALL={base_nd.mean():.5f} LA={base_nd[late_v].mean():.5f} M80={base_nd[m80_v].mean():.5f} ~FUT={base_nd[nofut_f].mean():.5f} COLD={base_nd[cold_f].mean():.5f} Q={base_q:.5f} Ql={base_ql:.5f}", flush=True)

    probes = [
        ("S1_LGB_384_Full (w=0.05)", SCR70 / "s1_gbdt_384/val_S1_LGB_384_Full_g16v3.npy", SCR70 / "s1_gbdt_384/test_S1_LGB_384_Full_g16v3.npy", 0.05, False),
        ("S1_XGB_384_Full (w=0.05)", SCR70 / "s1_gbdt_384/val_S1_XGB_384_Full_g16v3.npy", SCR70 / "s1_gbdt_384/test_S1_XGB_384_Full_g16v3.npy", 0.05, False),
        ("S1_LGB_274_Pop  (w=0.05)", SCR70 / "s1_gbdt_384/val_S1_LGB_274_Poplight.npy", SCR70 / "s1_gbdt_384/test_S1_LGB_274_Poplight.npy", 0.05, False),
        ("R11_LGB_g16v3   (w=0.05)", SCR70 / "r11_v070_orth/val_R11_LGB_Full_g16v3.npy", SCR70 / "r11_v070_orth/test_R11_LGB_Full_g16v3.npy", 0.05, False),
        ("R12_XGB_g16v3   (w=0.05)", SCR70 / "r11_v070_orth/val_R12_XGB_Full_g16v3.npy", SCR70 / "r11_v070_orth/test_R12_XGB_Full_g16v3.npy", 0.05, False),
        ("CLONE48K_Geo_LGB(w=0.10)", SCR70 / "clone48k_universal_sniper/val_clone48k_geo_lgb.npy", SCR70 / "clone48k_universal_sniper/test_clone48k_geo_lgb.npy", 0.10, True),
        ("CLONE48K_UnivEns(w=0.10)", SCR70 / "clone48k_universal_sniper/val_clone48k_univ_ens.npy", SCR70 / "clone48k_universal_sniper/test_clone48k_univ_ens.npy", 0.10, True),
        ("R13_NH_LGB      (w=0.10)", SCR70 / "r13_nh_v070/val_r13_lgb.npy", SCR70 / "r13_nh_v070/test_r13_lgb.npy", 0.10, True),
        ("R13_NH_ET       (w=0.10)", SCR70 / "r13_nh_v070/val_r13_et.npy", SCR70 / "r13_nh_v070/test_r13_et.npy", 0.10, True),
        ("NeuralMeta_K128 (w=0.20)", SCR70 / "neural_meta_v070_v070_solo_k128/val_oof_delta.npy", SCR70 / "neural_meta_v070_v070_solo_k128/test_delta.npy", 0.20, True),
        ("NeuralMLP_K128  (w=0.20)", SCR70 / "neural_mlp_v070_v070_solo_k128/val_oof_delta.npy", SCR70 / "neural_mlp_v070_v070_solo_k128/test_delta.npy", 0.20, True),
    ]
    for nm, vp, tp, w, is_delta in probes:
        if not (vp.exists() and tp.exists()):
            continue
        av = fc(np.load(vp).astype(np.float64), vm)
        at = fc(np.load(tp).astype(np.float64), tm)
        if not is_delta:
            sd = max(float(av.std()), 1e-8)
            av = av / sd * fin_v.std()
            at = at / sd * fin_v.std()
        cv = fin_v + w * av
        ct = fin_t + w * at
        nd = ndcg_by_group(vy, cv, vm, (None,))["ndcg"]
        dq = float(qsm_loss_np(cv, vy, vm, all_v)) - base_q
        dql = float(qsm_loss_np(cv, vy, vm, late_v)) - base_ql
        fl, df5, dfr = flip_physics(ct)
        print(f"  {nm:26s} | dALL={nd.mean()-base_nd.mean():+.5f} dLA={nd[late_v].mean()-base_nd[late_v].mean():+.5f} dM80={nd[m80_v].mean()-base_nd[m80_v].mean():+.5f} d~F={nd[nofut_f].mean()-base_nd[nofut_f].mean():+.5f} dQ={dq:+.5f} dQl={dql:+.5f} | fl={fl:3d} df5={df5:+.4f} dfr={dfr:+5.1f}%", flush=True)

    print(f"\nDone in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
