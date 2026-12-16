#!/usr/bin/env python3
"""v080 BREAKTHROUGH PROBE #6: Personalized Transductive User-Graph Transfer (4 threads, ~35s, <4 GB RAM)!

Hypothesis (NEVER tested in v060 or v070!):
  Every transductive model (`cp5`, `wcp`, `v14`, `v17`, `lgv3`, `crowd8`) treats OTHER feeds / OTHER users
  that interacted with candidate `c` inside the same 3-day split as ANONYMOUS!
  Wait: we have EVERY user's `user_embedding (128-d)`, `history__item_id`, `history__category_id`, and `feed_category_mix`!
  When candidate `c` appears in OTHER users' histories (`hfut`) or OTHER feeds (`crowd` / `f5`-jump):
    1. `hfut_usim_max`, `hfut_usim_mean`: `cos(u_emb(cur), u_emb(other_who_clicked_c))`!
    2. `hfut_hsim_max`: `cos(hist_centroid(cur), hist_centroid(other_who_clicked_c))`!
    3. `hfut_shared_item_cnt`, `hfut_shared_cat_jac`: exact shared history items `|H_cur ∩ H_other|` & category Jaccard
       with other users in the same split who have `c` in their history (2-hop live in-split twin-user CF!!)!
    4. `hfut_fav_usim`, `hfut_feed_usim`: user similarity specifically to other users who FAVORITED (`et=4`) or
       FEED-CLICKED (`es=1`) item `c`!
    5. `cf_usim_mean`, `cf_usim_max`, `cf_hsim_mean`: user/history similarity to OTHER FEEDS showing `c`!
    6. `cf_df5_usim_w`, `cf_df5_hsim_w`: **USER-SIMILARITY-WEIGHTED `f5` JUMP** (`sum_{f' > f} max(cos(u,u'),0) * df5(f')`) —
       did a SIMILAR user click `c` after our feed?!
    7. `cf_shared_hist_max`: max `|H_cur ∩ H_other_feed|` across other feeds showing `c`!
    8. `cf_cat_overlap_mean`: mean category overlap between current feed and other feeds showing `c`!
    9. `cf_f5_pos_usim_max`: max `cos(u, u')` over other feeds where `c` had a POSITIVE `f5` jump (`df5 > 0.005`)!
   10. `cf_f5_neg_usim_max`: max `cos(u, u')` over other feeds where `c` had a NEGATIVE/FLAT `f5` (`df5 <= 0`)!

Audits ALL 18 signals directly ABOVE `v060_FINAL` (`0.40357 LB`) on `ALL`, `LATE`, `~FUT`, `COLD`, AND `has_fut`!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
COMP = ROOT / "data/competition"
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
SCR60 = ROOT / "scratch/gpu_v060"
OUT = ROOT / "scratch/v080/freshpack"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import val_splits


def extract_pers_trans18(sp: str) -> np.ndarray:
    t0 = time.time()
    sd = NN / sp
    m = np.load(sd / "m.npy").astype(np.int32)
    h = np.load(sd / "h.npy").astype(np.int32)
    n_f = len(m)
    co_m = np.r_[0, np.cumsum(m, dtype=np.int64)]
    co_h = np.r_[0, np.cumsum(h, dtype=np.int64)]
    N = int(co_m[-1])

    uid = np.load(sd / "user_id.npy").astype(np.int64)
    ts_f = np.load(sd / "timestamp.npy").astype(np.int64)
    c_iid = np.load(sd / "item_id.npy").astype(np.int32)
    c_cat = np.load(sd / "category_id.npy").astype(np.int32)
    f5 = np.load(F32 / f"{sp}_f5.npy").astype(np.float32)

    h_iid = np.load(sd / "history__item_id.npy").astype(np.int32)
    h_cat = np.load(sd / "history__category_id.npy").astype(np.int32)
    h_et = np.load(sd / "history__event_type.npy").astype(np.int8)
    h_es = np.load(sd / "history__event_source.npy").astype(np.int8)
    h_ei = np.load(sd / "history__item_id__embedding_idx.npy").astype(np.int64)

    # 1. Unit user embeddings [n_f, 128]
    u_raw = np.load(sd / "user_embedding.npy").astype(np.float32)
    u_nm = np.linalg.norm(u_raw, axis=1, keepdims=True)
    u_ok = (u_nm[:, 0] > 1e-3)
    u_emb = u_raw / np.maximum(u_nm, 1e-6)
    u_emb *= u_ok[:, None].astype(np.float32)

    # 2. Unit history centroid embeddings [n_f, 128] (recent 32 history items) + history sets + cat bitmasks!
    meta = json.loads((COMP / sp / "item_embeddings/data.meta").read_text())
    emb = np.memmap(COMP / sp / "item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta["shape"]))
    h_cent = np.zeros((n_f, 128), dtype=np.float32)
    h_sets = []
    h_cat_mask = np.zeros(n_f, dtype=np.uint64)
    f_cat_mask = np.zeros(n_f, dtype=np.uint64)
    for f in range(n_f):
        ms, me = int(co_m[f]), int(co_m[f + 1])
        cm = 0
        for c in np.unique(c_cat[ms:me]):
            if 0 <= c < 64:
                cm |= (1 << int(c))
        f_cat_mask[f] = cm

        hs, he = int(co_h[f]), int(co_h[f + 1])
        if he > hs:
            h_sets.append(set(h_iid[hs:he].tolist()))
            hm = 0
            for c in np.unique(h_cat[hs:he]):
                if 0 <= c < 64:
                    hm |= (1 << int(c))
            h_cat_mask[f] = hm
            k_end = min(hs + 32, he)
            eis = h_ei[hs:k_end]
            ok = eis >= 0
            if ok.any():
                ev = np.asarray(emb[eis[ok]], dtype=np.float32)
                ev /= np.maximum(np.linalg.norm(ev, axis=1, keepdims=True), 1e-6)
                mu = ev.mean(axis=0)
                mu /= max(float(np.linalg.norm(mu)), 1e-6)
                h_cent[f] = mu
        else:
            h_sets.append(set())

    # 3. Build inverted index: item_id -> list of (feed_idx, et, es) in OTHER users' histories (ONLY for cand items!)
    cand_set = set(np.unique(c_iid).tolist())
    hist_inv: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for f in range(n_f):
        hs, he = int(co_h[f]), int(co_h[f + 1])
        if he <= hs:
            continue
        # Deduplicate per user feed (keep highest-intent et)
        seen_local = {}
        for k in range(hs, he):
            it = int(h_iid[k])
            if it in cand_set:
                et_k = int(h_et[k]); es_k = int(h_es[k])
                if it not in seen_local:
                    seen_local[it] = (et_k, es_k)
                else:
                    # Prefer fav/contact (4,2,3) or es==1
                    pe, ps = seen_local[it]
                    if et_k in (2, 3, 4) and pe not in (2, 3, 4):
                        seen_local[it] = (et_k, es_k)
        for it, (et_k, es_k) in seen_local.items():
            hist_inv[it].append((f, et_k, es_k))

    # 4. Build inverted index: item_id -> list of (feed_idx, ts, f5) across feeds (ONLY items appearing in >=2 feeds!)
    ord_i = np.argsort(c_iid, kind="mergesort")
    iid_s = c_iid[ord_i]
    row_to_f = np.repeat(np.arange(n_f, dtype=np.int32), m)
    chg = np.flatnonzero(np.r_[True, iid_s[1:] != iid_s[:-1], True])
    feed_inv: dict[int, list[tuple[int, int, float]]] = {}
    for si in np.flatnonzero(np.diff(chg) >= 2):
        a, b = int(chg[si]), int(chg[si + 1])
        it = int(iid_s[a])
        rows = ord_i[a:b]
        fids_it = row_to_f[rows]
        # Sort by timestamp asc
        o_t = np.argsort(ts_f[fids_it])
        lst = [(int(fids_it[k]), int(ts_f[fids_it[k]]), float(f5[rows[k]])) for k in o_t]
        feed_inv[it] = lst

    print(f"  [pers_trans18:{sp}] built indices: hist_inv={len(hist_inv):,} feed_inv={len(feed_inv):,} ({time.time()-t0:.1f}s)", flush=True)

    # 5. Extract 18 personalized transductive features per candidate row!
    out = np.zeros((N, 18), dtype=np.float32)
    for f in range(n_f):
        ms, me = int(co_m[f]), int(co_m[f + 1])
        u0 = u_emb[f]
        hc0 = h_cent[f]
        hs0 = h_sets[f]
        hm0 = int(h_cat_mask[f])
        fm0 = int(f_cat_mask[f])
        uid0 = int(uid[f])
        ts0 = int(ts_f[f])

        for r_i in range(ms, me):
            it = int(c_iid[r_i])
            f5_0 = float(f5[r_i])

            # --- A. Personalized hfut (other users who have `it` in their history!) ---
            hlst = hist_inv.get(it)
            if hlst is not None:
                us_max = -2.0; us_sum = 0.0; us_cnt = 0
                hs_max = -2.0; hs_sum = 0.0
                sh_max = 0; cj_max = 0.0
                fav_us = -2.0; fed_us = -2.0; fut_us = -2.0
                for fo, eto, eso in hlst:
                    if fo == f or (uid0 > 0 and int(uid[fo]) == uid0):
                        continue
                    us = float(u0 @ u_emb[fo])
                    hs_v = float(hc0 @ h_cent[fo])
                    if us > us_max: us_max = us
                    us_sum += us; us_cnt += 1
                    if hs_v > hs_max: hs_max = hs_v
                    hs_sum += hs_v
                    if hs0 and h_sets[fo]:
                        sh = len(hs0.intersection(h_sets[fo]))
                        if sh > sh_max: sh_max = sh
                    hmo = int(h_cat_mask[fo])
                    un = (hm0 | hmo).bit_count()
                    if un > 0:
                        cj = (hm0 & hmo).bit_count() / float(un)
                        if cj > cj_max: cj_max = cj
                    if eto in (2, 3, 4) and us > fav_us: fav_us = us
                    if eso == 1 and us > fed_us: fed_us = us
                    if int(ts_f[fo]) > ts0 and us > fut_us: fut_us = us
                if us_cnt > 0:
                    out[r_i, 0] = us_max
                    out[r_i, 1] = us_sum / us_cnt
                    out[r_i, 2] = hs_max
                    out[r_i, 3] = hs_sum / us_cnt
                    out[r_i, 4] = np.log1p(sh_max)
                    out[r_i, 5] = cj_max
                    if fav_us > -1.5: out[r_i, 6] = fav_us
                    if fed_us > -1.5: out[r_i, 7] = fed_us
                    if fut_us > -1.5: out[r_i, 8] = fut_us

            # --- B. Personalized cross-feed (other feeds showing `it`!) ---
            flst = feed_inv.get(it)
            if flst is not None:
                # Cap at 64 peers if ultra-popular item to stay blazing fast
                step_l = max(1, len(flst) // 64)
                us_s = 0.0; us_mx = -2.0; hs_s = 0.0; cnt_o = 0
                sh_mx = 0; co_s = 0.0
                df5_uw = 0.0; uw_s = 0.0
                df5_hw = 0.0; hw_s = 0.0
                pos_us = -2.0; neg_us = -2.0
                for idx_l in range(0, len(flst), step_l):
                    fo, tso, f5o = flst[idx_l]
                    if fo == f or (uid0 > 0 and int(uid[fo]) == uid0):
                        continue
                    us = float(u0 @ u_emb[fo])
                    hs_v = float(hc0 @ h_cent[fo])
                    us_s += us; hs_s += hs_v; cnt_o += 1
                    if us > us_mx: us_mx = us
                    if hs0 and h_sets[fo]:
                        sh = len(hs0.intersection(h_sets[fo]))
                        if sh > sh_mx: sh_mx = sh
                    fmo = int(f_cat_mask[fo])
                    un = (fm0 | fmo).bit_count()
                    if un > 0:
                        co_s += (fm0 & fmo).bit_count() / float(un)
                    # Future f5 jump (dt >= 961s)!
                    if tso >= ts0 + 961:
                        df5 = f5o - f5_0
                        wu = max(us, 0.0) + 0.05
                        wh = max(hs_v, 0.0) + 0.05
                        df5_uw += wu * df5; uw_s += wu
                        df5_hw += wh * df5; hw_s += wh
                        if df5 > 0.005 and us > pos_us: pos_us = us
                        if df5 <= 0.001 and us > neg_us: neg_us = us
                if cnt_o > 0:
                    out[r_i, 9] = us_s / cnt_o
                    out[r_i, 10] = us_mx
                    out[r_i, 11] = hs_s / cnt_o
                    out[r_i, 12] = np.log1p(sh_mx)
                    out[r_i, 13] = co_s / cnt_o
                if uw_s > 0.0:
                    out[r_i, 14] = df5_uw / uw_s
                    out[r_i, 15] = df5_hw / hw_s
                if pos_us > -1.5: out[r_i, 16] = pos_us
                if neg_us > -1.5: out[r_i, 17] = neg_us

    print(f"  [pers_trans18:{sp}] extracted in {time.time()-t0:.1f}s (hfut_nz={100*(out[:,0]!=0).mean():.2f}% cf_nz={100*(out[:,9]!=0).mean():.2f}%)", flush=True)
    return out


def main():
    t0 = time.time()
    Xv = extract_pers_trans18("val")
    Xt = extract_pers_trans18("test")

    names = [
        "hfut_usim_max", "hfut_usim_mean", "hfut_hsim_max", "hfut_hsim_mean",
        "hfut_shared_hist", "hfut_cat_jac", "hfut_fav_usim", "hfut_feed_usim", "hfut_fut_usim",
        "cf_usim_mean", "cf_usim_max", "cf_hsim_mean", "cf_shared_hist", "cf_cat_overlap",
        "cf_df5_usim_w", "cf_df5_hsim_w", "cf_f5pos_usim", "cf_f5neg_usim",
    ]

    v60 = np.load(SCR60 / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    wcp = np.load(SCR60 / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    vy = np.load(NN / "val/target.npy").astype(np.float64)
    vm = np.load(NN / "val/m.npy").astype(np.int32)
    vstic = np.load(NN / "val/st_ic.npy")
    _, _, late = val_splits(str(NN))
    late_r = np.repeat(late, vm)
    nofut_r = np.abs(wcp) < 1e-8
    hasfut_r = ~nofut_r
    cold_r = (vstic == 0)
    co = np.r_[0, np.cumsum(vm)]; st = co[:-1]
    mx = np.repeat(np.maximum.reduceat(v60, st), vm)
    ex = np.exp(v60 - mx)
    p = ex / np.repeat(np.add.reduceat(ex, st), vm)
    K = np.repeat(np.add.reduceat(vy, st), vm)
    resid = vy - K * p
    var = K * p * (1.0 - p)

    print("\n=== v080 PROBE #6: PERSONALIZED TRANSDUCTIVE USER-GRAPH TRANSFER ABOVE v060_FINAL ===")
    print(f"  {'#':>2s} {'Feature':18s} | {'val_sd':>7s} {'tst_sd':>7s} {'par%':>5s} | {'z_ALL':>6s} {'z_LA':>6s} {'z_HF':>6s} {'z_~FUT':>6s} {'z_COLD':>6s}")
    print("  " + "-" * 90)
    for j, nm in enumerate(names):
        av = Xv[:, j].astype(np.float64)
        vsd, tsd = float(av.std()), float(Xt[:, j].std())
        par = 100.0 * tsd / max(vsd, 1e-9)
        mu = np.repeat(np.add.reduceat(av, st) / vm, vm)
        sd = np.repeat(np.sqrt(np.add.reduceat((av - mu) ** 2, st) / vm) + 1e-6, vm)
        fz = (av - mu) / sd
        def _z(mk):
            return float((fz[mk] * resid[mk]).sum() / np.sqrt(((fz[mk] ** 2) * var[mk]).sum() + 1e-9))
        za, zl, zhf, znf, zco = _z(slice(None)), _z(late_r), _z(hasfut_r), _z(nofut_r), _z(cold_r)
        flag = " <-- HIT!" if (abs(za) >= 2.0 or abs(zl) >= 2.0 or abs(zhf) >= 2.0 or abs(zco) >= 2.0) else ""
        print(f"  {j:2d} {nm:18s} | {vsd:7.4f} {tsd:7.4f} {par:5.1f} | {za:+6.2f} {zl:+6.2f} {zhf:+6.2f} {znf:+6.2f} {zco:+6.2f}{flag}", flush=True)

    np.save(OUT / "val_pers_trans18.npy", Xv)
    np.save(OUT / "test_pers_trans18.npy", Xt)
    print(f"\n[SAVED pers_trans18 to {OUT} in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
