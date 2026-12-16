#!/usr/bin/env python3
"""Fast (<15s, 4 threads, <3GB RAM) diagnostic of:
1. Why v060_FINAL lost -0.00125 on warm and -0.00061 on has_fut vs v053d (and why blgq_nh/lv4_nh have -0.28/-0.39 corr!).
2. Exact Rao z-scores of brand-new unexploited signals ON TOP OF v060_FINAL (0.40857 val / 0.40357 LB):
   - S1: f4 exact posting-time autoload bursts + same-burst peer mean f5 & score
   - S2: f2 hidden region equality clusters (home region, region size, region s1 surplus)
   - S3: f1 hidden sub-category equality clusters (subcat size, subcat s1 surplus, subcat rank)
   - S4: Granular future other-user history (et=4 fav, es=4 sim, es=1 feed, et=2/3 contact, vs et=5/6/8/9 order/sold!)
   - S5: Near-duplicate cluster error anatomy (cos > 0.95 / 0.98) — what distinguishes clicked vs unclicked near-dups?!
   - S6: Calibration drift across (fresh/warm x has_fut) between v053d, v060m1, Gen10_S2, and v060_FINAL!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import json
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
COMP = ROOT / "data/competition"
F32 = Path("/data/avito_v042/f32")
SCRATCH = ROOT / "scratch/gpu_v060"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group


def rao_qsm_z(base: np.ndarray, feat: np.ndarray, y: np.ndarray, m: np.ndarray, feed_mask: np.ndarray | None = None) -> tuple[float, float]:
    """Exact within-feed QuerySoftMax score-test z-statistic for adding beta*feat to base."""
    off = np.r_[0, np.cumsum(m, dtype=np.int64)]
    num = 0.0
    den = 0.0
    # Vectorized over feeds
    s = base.astype(np.float64)
    f = np.nan_to_num(feat.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    st = off[:-1]
    mx = np.repeat(np.maximum.reduceat(s, st), m)
    ex = np.exp(s - mx)
    z_sum = np.repeat(np.add.reduceat(ex, st), m)
    p = ex / np.maximum(z_sum, 1e-12)
    pos_f = np.add.reduceat(y.astype(np.float64), st)
    if feed_mask is None:
        fm = pos_f > 0
    else:
        fm = feed_mask & (pos_f > 0)
    rm = np.repeat(fm, m)
    # Per-feed gradient g_f = sum_i (y_i/pos_f - p_i) * f_i
    w_pos = y.astype(np.float64) / np.maximum(np.repeat(pos_f, m), 1.0)
    ef = np.add.reduceat(p * f, st)
    ef2 = np.add.reduceat(p * f * f, st)
    vf = np.maximum(ef2 - ef * ef, 0.0)
    gf = np.add.reduceat((w_pos - p) * f, st)
    # Use only masked feeds
    g = gf[fm]
    v = vf[fm]
    # Empirical robust SE across feeds (accounts for multi-click & non-independence!)
    mean_g = g.mean()
    se_g = g.std() / np.sqrt(len(g))
    z_emp = float(mean_g / max(se_g, 1e-12))
    # Also optimal small step beta = sum(g) / sum(v)
    beta = float(g.sum() / max(v.sum(), 1e-12))
    return z_emp, beta


def main():
    t0 = time.time()
    vm = np.load(NN / "val/m.npy").astype(np.int32)
    vh = np.load(NN / "val/h.npy").astype(np.int32)
    vts_f = np.load(NN / "val/timestamp.npy").astype(np.int64)
    vuid_f = np.load(NN / "val/user_id.npy").astype(np.int32)
    viid = np.load(NN / "val/item_id.npy").astype(np.int32)
    veidx = np.load(NN / "val/item_id__embedding_idx.npy").astype(np.int32)
    vcat = np.load(NN / "val/category_id.npy").astype(np.int8)
    vy = np.load(NN / "val/target.npy").astype(np.int8)
    v_stic = np.load(NN / "val/st_ic.npy").astype(np.int32)
    vf1 = np.load(F32 / "val_f1.npy").astype(np.float32)
    vf2 = np.load(F32 / "val_f2.npy").astype(np.float32)
    vf3 = np.load(F32 / "val_f3.npy").astype(np.float32)
    vf4 = np.load(F32 / "val_f4.npy").astype(np.float32)
    vf5 = np.load(F32 / "val_f5.npy").astype(np.float32)
    voff = np.r_[0, np.cumsum(vm, dtype=np.int64)]
    vts = np.repeat(vts_f, vm)
    _, _, late_v = val_splits(str(NN))

    v53 = np.load(SCRATCH / "v053d_ref/val_v053d.npy").astype(np.float64)
    m1_v = np.load(SCRATCH / "clean_anchors/val_v060m1_final.npy").astype(np.float64)
    s2_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    fin_v = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    panel_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_panel.npy").astype(np.float64)
    wcp_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)

    # Test arrays for parity / shift check
    tm = np.load(NN / "test/m.npy").astype(np.int32)
    tts_f = np.load(NN / "test/timestamp.npy").astype(np.int64)
    t_stic = np.load(NN / "test/st_ic.npy").astype(np.int32)
    t53 = np.load(SCRATCH / "v053d_ref/test_v053d.npy").astype(np.float64)
    tfin = np.load(SCRATCH / "clean_anchors/test_v060_solo_final.npy").astype(np.float64)
    tpanel = np.load(SCRATCH / "clean_anchors/test_gen10_final_panel.npy").astype(np.float64)

    # Exact has_fut on val & test (from panel wcp0 != 0)
    has_v = np.abs(panel_v[:, 19]) > 1e-8
    has_t = np.abs(tpanel[:, 19]) > 1e-8
    fr_v = v_stic == 0
    fr_t = t_stic == 0
    pub_r = np.repeat(tts_f <= np.quantile(tts_f, 0.30), tm)

    # thLk25 mask
    thiid = np.unique(np.load(NN / "test/history__item_id.npy").astype(np.int32))
    pos_in_th = (vy == 1) & np.isin(viid, thiid)
    feed_thlk = np.add.reduceat(pos_in_th.astype(np.int32), voff[:-1]) > 0
    feed_clean = ~feed_thlk

    # =========================================================================
    # 1. DIAGNOSE FRESH/WARM & HAS_FUT CALIBRATION SHIFT + BLGQ/LV4 CORR!
    # =========================================================================
    print("=== 1. CALIBRATION MEAN SHIFT ACROSS (FRESH/WARM x HAS_FUT) ===")
    for nm, sc in [("v053d", v53), ("v060m1", m1_v), ("Gen10_S2", s2_v), ("v060_FIN", fin_v)]:
        st = voff[:-1]
        mx = np.repeat(np.maximum.reduceat(sc, st), vm)
        ex = np.exp(sc - mx)
        p = ex / np.repeat(np.add.reduceat(ex, st), vm)
        # Check mean(p) vs mean(y) on 4 cells! (normalized per-feed weight w_y = y / pos_f)
        pos_f = np.repeat(np.add.reduceat(vy.astype(np.float64), st), vm)
        wy = vy.astype(np.float64) / np.maximum(pos_f, 1.0)
        parts = []
        for lbl, mk in [("fr&~fut", fr_v & (~has_v)), ("wm&~fut", (~fr_v) & (~has_v)), ("fr&fut", fr_v & has_v), ("wm&fut", (~fr_v) & has_v)]:
            # ratio sum(p) / sum(wy) -> 1.000 means perfect calibration!
            rat = p[mk].sum() / max(wy[mk].sum(), 1e-9)
            parts.append(f"{lbl}:{rat:.4f}")
        # Also raw score mean on fresh vs warm
        dfw = sc[fr_v].mean() - sc[~fr_v].mean()
        dh = sc[has_v].mean() - sc[~has_v].mean()
        print(f"  {nm:10s} | sum(p)/sum(y_norm): {'  '.join(parts)} | mean(fr-wm)={dfw:+.4f} | mean(fut-nofut)={dh:+.4f}")

    # Check on TEST_PUB & TEST_PRIV!
    for sp, rm in [("TEST_PUB", pub_r), ("TEST_PRIV", ~pub_r)]:
        d53 = t53[rm & fr_t].mean() - t53[rm & (~fr_t)].mean()
        dfin = tfin[rm & fr_t].mean() - tfin[rm & (~fr_t)].mean()
        dh53 = t53[rm & has_t].mean() - t53[rm & (~has_t)].mean()
        dhfin = tfin[rm & has_t].mean() - tfin[rm & (~has_t)].mean()
        print(f"  [{sp:9s}] mean(fr-wm): v053d={d53:+.4f} -> v060_FIN={dfin:+.4f} ({dfin-d53:+.4f}) | mean(fut-nofut): v053d={dh53:+.4f} -> v060_FIN={dhfin:+.4f} ({dhfin-dh53:+.4f})")

    # Inspect WHY panel[23] blgq_nh and panel[24] lv4_nh had negative correlation with fin_v!
    print("\n  Diagnosing blgq_nh (panel[23]) and lv4_nh (panel[24]):")
    for idx, nm in [(23, "blgq_nh"), (24, "lv4_nh"), (19, "wcp0"), (20, "v13_bp2"), (25, "lupi_v3")]:
        c = panel_v[:, idx]
        z_all, b_all = rao_qsm_z(fin_v, c, vy, vm)
        z_cln, b_cln = rao_qsm_z(fin_v, c, vy, vm, feed_clean)
        z_s2, b_s2 = rao_qsm_z(s2_v, c, vy, vm)
        print(f"    {nm:10s} | corr(fin)={np.corrcoef(c,fin_v)[0,1]:+.4f} corr(s2)={np.corrcoef(c,s2_v)[0,1]:+.4f} | "
              f"on S2: z={z_s2:+.2f} (b={b_s2:+.3f}) | on FIN: z_all={z_all:+.2f} (b={b_all:+.3f}), z_cln={z_cln:+.2f}")

    # =========================================================================
    # 2. TEST BRAND-NEW UNEXPLOITED SIGNALS ON TOP OF v060_FINAL (AND Gen10_S2)!
    # =========================================================================
    print("\n=== 2. RAO QSM Z-SCORES OF NEW UNEXPLOITED SIGNALS ON TOP OF v060_FINAL & Gen10_S2 ===", flush=True)

    def report_feat(name: str, feat: np.ndarray, feed_msk: np.ndarray | None = None):
        z_s2, b_s2 = rao_qsm_z(s2_v, feat, vy, vm, feed_msk)
        z_fin, b_fin = rao_qsm_z(fin_v, feat, vy, vm, feed_msk)
        z_cln, _ = rao_qsm_z(fin_v, feat, vy, vm, feed_clean if feed_msk is None else (feed_msk & feed_clean))
        z_late, _ = rao_qsm_z(fin_v, feat, vy, vm, late_v if feed_msk is None else (feed_msk & late_v))
        # Quick NDCG check at optimal beta on fin_v
        nd0 = ndcg_by_group(vy, fin_v, vm, (None,))["ndcg"]
        nd1 = ndcg_by_group(vy, fin_v + b_fin * feat, vm, (None,))["ndcg"]
        d_nd = float((nd1 - nd0).mean())
        print(f"  {name:34s} | on_S2 z={z_s2:+6.2f} | on_FIN z={z_fin:+6.2f} (cln={z_cln:+6.2f}, late={z_late:+6.2f}) b={b_fin:+.4f} dNDCG={d_nd:+.5f}")

    # S1: f4 exact posting-time autoload bursts
    ord_v = np.lexsort((vts, viid))
    svi = viid[ord_v]; svt = vts[ord_v]; sv4 = vf4[ord_v]
    sm = (svi[1:] == svi[:-1]) & (svt[1:] > svt[:-1]) & (sv4[1:] > sv4[:-1] + 1e-7)
    df4 = sv4[1:][sm] - sv4[:-1][sm]
    ddt = (svt[1:][sm] - svt[:-1][sm]).astype(np.float64)
    mid_f4 = 0.5 * (sv4[1:][sm] + sv4[:-1][sm])
    edges = np.linspace(0.0, 1.0, 65)
    dt_per_df4 = np.zeros(64, dtype=np.float64)
    for b in range(64):
        bm = (mid_f4 >= edges[b]) & (mid_f4 < edges[b+1]) & (ddt < 86400)
        dt_per_df4[b] = np.median(ddt[bm] / df4[bm]) if bm.sum() > 20 else (dt_per_df4[b-1] if b > 0 else 0.0)
    age_knots = np.r_[0.0, np.cumsum(dt_per_df4 * (1.0 / 64.0))]
    v_age_s = np.interp(vf4, edges, age_knots)
    v_tpost = vts - v_age_s
    for win_s, wlbl in [(60.0, "1m"), (600.0, "10m"), (3600.0, "60m")]:
        v_bkt = np.round(v_tpost / win_s).astype(np.int64)
        keys = vcat.astype(np.int64) * 100_000_000 + (v_bkt - v_bkt.min())
        u_pairs = np.unique(np.column_stack([keys, viid]), axis=0)
        uk, ucnt = np.unique(u_pairs[:, 0], return_counts=True)
        pk = np.searchsorted(uk, keys)
        bcnt = np.log1p(ucnt[pk].astype(np.float64))
        report_feat(f"S1_tpost_burst_{wlbl}_logcnt", bcnt)
    # Posting hour of day (Moscow) & weekend posting
    tpost_hr = ((v_tpost + 3 * 3600) % 86400) / 3600.0
    report_feat("S1_tpost_is_night(0-6MSK)", ((tpost_hr >= 0) & (tpost_hr < 6)).astype(np.float64))
    report_feat("S1_tpost_sin_hr", np.sin(2 * np.pi * tpost_hr / 24.0))
    report_feat("S1_tpost_cos_hr", np.cos(2 * np.pi * tpost_hr / 24.0))

    # S2: f2 hidden region equality clusters within feed
    f2_is_home = np.zeros(len(vy), dtype=np.float64)
    f2_cl_logsz = np.zeros(len(vy), dtype=np.float64)
    f2_cl_s_surplus = np.zeros(len(vy), dtype=np.float64)
    f2_cl_f5_surplus = np.zeros(len(vy), dtype=np.float64)
    # S3: f1 hidden sub-category equality clusters within (feed, cat)
    f1_cl_logsz = np.zeros(len(vy), dtype=np.float64)
    f1_cl_s_surplus = np.zeros(len(vy), dtype=np.float64)
    f1_cl_is_top = np.zeros(len(vy), dtype=np.float64)

    for f in range(len(vm)):
        s, e = int(voff[f]), int(voff[f+1])
        f2f = vf2[s:e]; f1f = vf1[s:e]; cf = vcat[s:e]; sf = fin_v[s:e]; f5f = vf5[s:e]
        vals, inv, cnts = np.unique(f2f, return_inverse=True, return_counts=True)
        nz = vals > 1e-6
        if nz.any():
            mv = vals[nz][np.argmax(cnts[nz])]
            f2_is_home[s:e] = (np.abs(f2f - mv) < 1e-6).astype(np.float64)
        f2_cl_logsz[s:e] = np.log1p(cnts[inv])
        # LOO mean score in same f2 cluster
        csum = np.bincount(inv, weights=sf)
        f5sum = np.bincount(inv, weights=f5f)
        loo_s = np.where(cnts[inv] > 1, (csum[inv] - sf) / np.maximum(cnts[inv] - 1, 1), sf)
        loo_f5 = np.where(cnts[inv] > 1, (f5sum[inv] - f5f) / np.maximum(cnts[inv] - 1, 1), f5f)
        f2_cl_s_surplus[s:e] = sf - loo_s
        f2_cl_f5_surplus[s:e] = f5f - loo_f5

        # (cat, round(f1, 5)) clusters
        k1 = cf.astype(np.int64) * 1_000_000 + np.round(f1f * 100000).astype(np.int64)
        _, inv1, cnt1 = np.unique(k1, return_inverse=True, return_counts=True)
        f1_cl_logsz[s:e] = np.log1p(cnt1[inv1])
        csum1 = np.bincount(inv1, weights=sf)
        loo_s1 = np.where(cnt1[inv1] > 1, (csum1[inv1] - sf) / np.maximum(cnt1[inv1] - 1, 1), sf)
        f1_cl_s_surplus[s:e] = sf - loo_s1
        cmax1 = np.full(len(cnt1), -1e9)
        np.maximum.at(cmax1, inv1, sf)
        f1_cl_is_top[s:e] = ((sf >= cmax1[inv1] - 1e-9) & (cnt1[inv1] > 1)).astype(np.float64)

    report_feat("S2_f2_is_home_region", f2_is_home)
    report_feat("S2_f2_cluster_logsz", f2_cl_logsz)
    report_feat("S2_f2_cluster_s_surplus", f2_cl_s_surplus)
    report_feat("S2_f2_cluster_f5_surplus", f2_cl_f5_surplus)
    report_feat("S3_f1_subcat_logsz", f1_cl_logsz)
    report_feat("S3_f1_subcat_s_surplus", f1_cl_s_surplus)
    report_feat("S3_f1_subcat_is_top", f1_cl_is_top)

    # S4: Granular future other-user history on Val Day 22 (clean strictly different-user!)
    vhiid = np.load(NN / "val/history__item_id.npy").astype(np.int32)
    vhet = np.load(NN / "val/history__event_type.npy").astype(np.int8)
    vhes = np.load(NN / "val/history__event_source.npy").astype(np.int8)
    vh_fidx = np.repeat(np.arange(len(vh), dtype=np.int32), vh)
    vh_ts = vts_f[vh_fidx]
    d22_cut = 1790150000
    d22_f = vts_f < d22_cut
    same_u = set(np.intersect1d(vuid_f[d22_f], vuid_f[~d22_f]).tolist()) - {0}
    d22_clean_f = d22_f & (~np.isin(vuid_f, list(same_u)))
    h24 = vh_ts > d22_cut
    h24_i = vhiid[h24]; h24_et = vhet[h24]; h24_es = vhes[h24]
    print("\n  [Day 22 clean feeds only] Granular Day-24 future other-user history on top of v060_FINAL:")
    for desc, flt in [
        ("S4_fut_fav(et==4)", h24_et == 4),
        ("S4_fut_sim(et==1,es==4)", (h24_et == 1) & (h24_es == 4)),
        ("S4_fut_feed(et==1,es==1)", (h24_et == 1) & (h24_es == 1)),
        ("S4_fut_search(et==1,es==2)", (h24_et == 1) & (h24_es == 2)),
        ("S4_fut_contact(et==2|3)", (h24_et == 2) | (h24_et == 3)),
        ("S4_fut_order_sold(et==5,6,8,9)", np.isin(h24_et, [5, 6, 8, 9])),
    ]:
        u_it, u_cn = np.unique(h24_i[flt], return_counts=True)
        pos = np.searchsorted(u_it, viid)
        hit = (pos < len(u_it)) & (u_it[np.minimum(pos, len(u_it)-1)] == viid)
        feat = np.where(hit, np.log1p(u_cn[np.minimum(pos, len(u_it)-1)]), 0.0)
        report_feat(desc, feat, feed_msk=d22_clean_f)

    # S5: Near-duplicate (cos > 0.95 / 0.98) pairwise error rate of v060_FINAL!
    print("\n=== 3. NEAR-DUPLICATE PAIRWISE ACCURACY OF v060_FINAL (COS > 0.95 / 0.98) ===", flush=True)
    meta = json.load(open(COMP / "val/item_embeddings/data.meta"))
    val_emb = np.memmap(COMP / "val/item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta["shape"]))
    n_pair95 = n_win95 = n_pair98 = n_win98 = 0
    f5_win98 = f4_win98 = cp_win98 = 0
    nd_dup_oracle = np.zeros(len(vm))
    for f in range(len(vm)):
        s, e = int(voff[f]), int(voff[f+1])
        yf = vy[s:e]; sf = fin_v[s:e]; ei = veidx[s:e]
        p_idx = np.flatnonzero((yf == 1) & (ei >= 0))
        n_idx = np.flatnonzero((yf == 0) & (ei >= 0))
        if len(p_idx) == 0 or len(n_idx) == 0:
            continue
        pe = val_emb[ei[p_idx]].astype(np.float32)
        pe /= np.maximum(np.linalg.norm(pe, axis=1, keepdims=True), 1e-6)
        ne = val_emb[ei[n_idx]].astype(np.float32)
        ne /= np.maximum(np.linalg.norm(ne, axis=1, keepdims=True), 1e-6)
        sim = pe @ ne.T
        for thr, is98 in [(0.95, False), (0.98, True)]:
            pi, ni = np.where(sim > thr)
            if len(pi) == 0:
                continue
            sp = sf[p_idx[pi]]; sn = sf[n_idx[ni]]
            wins = int((sp > sn).sum())
            if is98:
                n_pair98 += len(pi); n_win98 += wins
                f5_win98 += int((vf5[s:e][p_idx[pi]] > vf5[s:e][n_idx[ni]]).sum())
                f4_win98 += int((vf4[s:e][p_idx[pi]] > vf4[s:e][n_idx[ni]]).sum())
                cp_win98 += int((wcp_v[s:e][p_idx[pi]] > wcp_v[s:e][n_idx[ni]]).sum())
            else:
                n_pair95 += len(pi); n_win95 += wins
    print(f"  cos > 0.95 pos-vs-neg pairs: {n_pair95:,} | v060_FINAL acc = {100*n_win95/max(n_pair95,1):.2f}%")
    print(f"  cos > 0.98 pos-vs-neg pairs: {n_pair98:,} | v060_FINAL acc = {100*n_win98/max(n_pair98,1):.2f}% "
          f"(f5>{100*f5_win98/max(n_pair98,1):.1f}%, f4>{100*f4_win98/max(n_pair98,1):.1f}%, cp>{100*cp_win98/max(n_pair98,1):.1f}%)")

    print(f"\nDone in {time.time()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
