#!/usr/bin/env python3
"""First-principles raw-data forensics on Avito ML Cup 2026 (val & test)."""
from __future__ import annotations

import glob
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
COMP = ROOT / "data/competition"


def load_split_meta(split: str):
    files = sorted(glob.glob(str(COMP / split / "impressions" / "*.parquet")))
    cols = [
        "feed_id", "timestamp", "user_id", "category_id",
        "f1", "f2", "f3", "f4", "f5",
        "item_id", "item_id__embedding_idx",
        "user_embedding",
        "history__item_id", "history__category_id",
        "history__event_type", "history__event_source",
        "history__item_id__embedding_idx",
    ]
    if split != "test":
        cols.append("target")
    tables = [pq.read_table(f, columns=cols) for f in files]
    import pyarrow as pa
    tbl = pa.concat_tables(tables)
    meta = json.load(open(COMP / split / "item_embeddings/data.meta"))
    emb = np.memmap(COMP / split / "item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta["shape"]))
    return tbl, emb


def within_feed_auc(scores: np.ndarray, y: np.ndarray, offsets: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, int]:
    aucs = []
    for f in range(len(offsets) - 1):
        s, e = int(offsets[f]), int(offsets[f + 1])
        yf = y[s:e]
        sf = scores[s:e]
        if mask is not None:
            mf = mask[s:e]
            yf = yf[mf]
            sf = sf[mf]
        pos = sf[yf == 1]
        neg = sf[yf == 0]
        if len(pos) == 0 or len(neg) == 0:
            continue
        # fast exact pairwise auc
        diff = pos[:, None] - neg[None, :]
        aucs.append(float((diff > 0).mean() + 0.5 * (diff == 0).mean()))
    return (float(np.mean(aucs)) if aucs else float("nan"), len(aucs))


def main():
    t0 = time.time()
    print("=== LOADING RAW VAL & TEST ===", flush=True)
    val_tbl, val_emb = load_split_meta("val")
    test_tbl, test_emb = load_split_meta("test")
    print(f"Loaded in {time.time()-t0:.1f}s: val={len(val_tbl)} feeds, test={len(test_tbl)} feeds", flush=True)

    # Unpack val arrays
    vfid = val_tbl["feed_id"].to_numpy()
    vts = val_tbl["timestamp"].to_numpy()
    vuid = val_tbl["user_id"].to_numpy()
    vuemb = np.stack(val_tbl["user_embedding"].to_numpy(zero_copy_only=False)).astype(np.float32)

    tfid = test_tbl["feed_id"].to_numpy()
    tts = test_tbl["timestamp"].to_numpy()
    tuid = test_tbl["user_id"].to_numpy()
    tuemb = np.stack(test_tbl["user_embedding"].to_numpy(zero_copy_only=False)).astype(np.float32)

    # Flatten candidate columns for val
    vm = np.array([len(x) for x in val_tbl["item_id"]], dtype=np.int32)
    voff = np.r_[0, np.cumsum(vm, dtype=np.int64)]
    viid = np.concatenate(val_tbl["item_id"].to_numpy(zero_copy_only=False)).astype(np.int32)
    veidx = np.concatenate(val_tbl["item_id__embedding_idx"].to_numpy(zero_copy_only=False)).astype(np.int32)
    vcat = np.concatenate(val_tbl["category_id"].to_numpy(zero_copy_only=False)).astype(np.int8)
    vy = np.concatenate(val_tbl["target"].to_numpy(zero_copy_only=False)).astype(np.int8)
    vf = [np.concatenate(val_tbl[f"f{k}"].to_numpy(zero_copy_only=False)).astype(np.float32) for k in range(1, 6)]
    vrow_ts = np.repeat(vts, vm)
    vrow_uid = np.repeat(vuid, vm)
    vrow_fid = np.repeat(vfid, vm)
    vrow_fidx = np.repeat(np.arange(len(vm), dtype=np.int32), vm)
    vpos_in_list = np.concatenate([np.arange(m, dtype=np.int32) for m in vm])

    # Flatten candidate columns for test
    tm = np.array([len(x) for x in test_tbl["item_id"]], dtype=np.int32)
    toff = np.r_[0, np.cumsum(tm, dtype=np.int64)]
    tiid = np.concatenate(test_tbl["item_id"].to_numpy(zero_copy_only=False)).astype(np.int32)
    teidx = np.concatenate(test_tbl["item_id__embedding_idx"].to_numpy(zero_copy_only=False)).astype(np.int32)
    tcat = np.concatenate(test_tbl["category_id"].to_numpy(zero_copy_only=False)).astype(np.int8)
    tf = [np.concatenate(test_tbl[f"f{k}"].to_numpy(zero_copy_only=False)).astype(np.float32) for k in range(1, 6)]
    trow_ts = np.repeat(tts, tm)
    trow_uid = np.repeat(tuid, tm)

    # History flatten
    vh_iid = np.concatenate(val_tbl["history__item_id"].to_numpy(zero_copy_only=False)).astype(np.int32)
    vh_eidx = np.concatenate(val_tbl["history__item_id__embedding_idx"].to_numpy(zero_copy_only=False)).astype(np.int32)
    th_iid = np.concatenate(test_tbl["history__item_id"].to_numpy(zero_copy_only=False)).astype(np.int32)
    th_eidx = np.concatenate(test_tbl["history__item_id__embedding_idx"].to_numpy(zero_copy_only=False)).astype(np.int32)

    print("\n--- 1. EMBEDDING TABLE & INDEX STRUCTURE ---")
    for name, ci, ce, hi, he, emb in [
        ("VAL", viid, veidx, vh_iid, vh_eidx, val_emb),
        ("TEST", tiid, teidx, th_iid, th_eidx, test_emb),
    ]:
        all_i = np.concatenate([ci, hi])
        all_e = np.concatenate([ce, he])
        valid = all_e >= 0
        ui = np.unique(all_i[valid])
        ue = np.unique(all_e[valid])
        # Check if same item_id EVER maps to >1 embedding_idx!
        order = np.argsort(all_i[valid], kind="mergesort")
        si = all_i[valid][order]
        se = all_e[valid][order]
        same_i = si[1:] == si[:-1]
        diff_e = se[1:] != se[:-1]
        n_multi_e = int((same_i & diff_e).sum())
        # Check reverse: same emb_idx -> >1 item_id?
        o2 = np.argsort(all_e[valid], kind="mergesort")
        se2 = all_e[valid][o2]
        si2 = all_i[valid][o2]
        n_multi_i = int(((se2[1:] == se2[:-1]) & (si2[1:] != si2[:-1])).sum())
        print(f"  {name}: memmap_rows={len(emb)}, unique_valid_items={len(ui)}, unique_eidx={len(ue)}, "
              f"same_item_diff_eidx_pairs={n_multi_e}, same_eidx_diff_item_pairs={n_multi_i}")

    print("\n--- 2. RAW ID / ORDER / NORM WITHIN-FEED AUC ON VAL ---")
    vnorm = np.zeros(len(viid), dtype=np.float32)
    vvalid = veidx >= 0
    vnorm[vvalid] = np.linalg.norm(val_emb[veidx[vvalid]].astype(np.float32), axis=1)
    for nm, arr in [
        ("item_id", viid.astype(np.float64)),
        ("item_id__embedding_idx (valid)", np.where(vvalid, veidx.astype(np.float64), np.nan)),
        ("item_emb_norm (valid)", vnorm.astype(np.float64)),
        ("pos_in_parquet_list", vpos_in_list.astype(np.float64)),
        ("f1", vf[0].astype(np.float64)),
        ("f2", vf[1].astype(np.float64)),
        ("f3", vf[2].astype(np.float64)),
        ("f4", vf[3].astype(np.float64)),
        ("f5", vf[4].astype(np.float64)),
    ]:
        msk = vvalid if "valid" in nm else None
        auc, nf = within_feed_auc(arr, vy, voff, msk)
        print(f"  {nm:32s}: within-feed AUC = {auc:.5f} (n_feeds={nf})")

    # Check correlation of embedding_idx with item_id, timestamp, f1..f5, target
    print(f"  corr(eidx, item_id) on val cands: {np.corrcoef(veidx[vvalid], viid[vvalid])[0,1]:.5f}")
    print(f"  corr(eidx, ts)      on val cands: {np.corrcoef(veidx[vvalid], vrow_ts[vvalid])[0,1]:.5f}")
    print(f"  corr(eidx, f4)      on val cands: {np.corrcoef(veidx[vvalid], vf[3][vvalid])[0,1]:.5f}")
    print(f"  corr(eidx, f5)      on val cands: {np.corrcoef(veidx[vvalid], vf[4][vvalid])[0,1]:.5f}")

    print("\n--- 3. DO f1, f2, f3, f4, f5 CHANGE OVER TIME FOR SAME ITEM_ID? (VAL & TEST) ---")
    for sp_name, iid, ts, fs, y in [("VAL", viid, vrow_ts, vf, vy), ("TEST", tiid, trow_ts, tf, None)]:
        # Sort by (item_id, timestamp)
        ord_it = np.lexsort((ts, iid))
        si = iid[ord_it]
        st = ts[ord_it]
        same = (si[1:] == si[:-1])
        dt = st[1:] - st[:-1]
        same_diff_t = same & (dt > 0)
        same_eq_t = same & (dt == 0)
        print(f"  [{sp_name}] consecutive same-item pairs: total={same.sum()}, dt>0={same_diff_t.sum()}, dt==0={same_eq_t.sum()}")
        for k in range(5):
            sk = fs[k][ord_it]
            dk = sk[1:] - sk[:-1]
            # check dt==0 vs dt>0
            chg_eq = (np.abs(dk[same_eq_t]) > 1e-6).mean() if same_eq_t.any() else 0.0
            chg_gt = (np.abs(dk[same_diff_t]) > 1e-6).mean() if same_diff_t.any() else 0.0
            up_gt = (dk[same_diff_t] > 1e-6).mean() if same_diff_t.any() else 0.0
            dn_gt = (dk[same_diff_t] < -1e-6).mean() if same_diff_t.any() else 0.0
            extra = ""
            if y is not None and same_diff_t.any():
                sy = y[ord_it[:-1]][same_diff_t]
                d_sub = dk[same_diff_t]
                p_chg_1 = (np.abs(d_sub[sy == 1]) > 1e-6).mean() if (sy == 1).any() else 0
                p_chg_0 = (np.abs(d_sub[sy == 0]) > 1e-6).mean() if (sy == 0).any() else 0
                p_up_1 = (d_sub[sy == 1] > 1e-6).mean() if (sy == 1).any() else 0
                p_up_0 = (d_sub[sy == 0] > 1e-6).mean() if (sy == 0).any() else 0
                p_dn_1 = (d_sub[sy == 1] < -1e-6).mean() if (sy == 1).any() else 0
                p_dn_0 = (d_sub[sy == 0] < -1e-6).mean() if (sy == 0).any() else 0
                # Also check dt in [16m, 6h]
                win = same_diff_t & (dt >= 960) & (dt <= 21600)
                syw = y[ord_it[:-1]][win]
                dw = dk[win]
                wu1 = (dw[syw == 1] > 1e-6).mean() if (syw == 1).any() else 0
                wu0 = (dw[syw == 0] > 1e-6).mean() if (syw == 0).any() else 0
                wd1 = (dw[syw == 1] < -1e-6).mean() if (syw == 1).any() else 0
                wd0 = (dw[syw == 0] < -1e-6).mean() if (syw == 0).any() else 0
                extra = (f" | y=1 vs y=0: chg={p_chg_1:.4f}/{p_chg_0:.4f} up={p_up_1:.4f}/{p_up_0:.4f} dn={p_dn_1:.4f}/{p_dn_0:.4f}"
                         f" [16m-6h up={wu1:.4f}/{wu0:.4f} dn={wd1:.4f}/{wd0:.4f} n1={(syw==1).sum()}]")
            print(f"    f{k+1}: chg(dt==0)={chg_eq:.4f}, chg(dt>0)={chg_gt:.4f} (up={up_gt:.4f}, dn={dn_gt:.4f}){extra}")

    print("\n--- 4. USER_EMBEDDING DYNAMICS ACROSS FEEDS OF SAME USER (VAL->VAL, VAL->TEST, TEST->TEST) ---")
    # Build user_id -> list of (ts, uemb, split, fidx)
    def analyze_user_emb_dynamics():
        # VAL->VAL
        u_map = {}
        for i in range(len(vuid)):
            u = int(vuid[i])
            if u == 0:
                continue
            u_map.setdefault(u, []).append((int(vts[i]), i))
        multi_u_val = {u: sorted(v) for u, v in u_map.items() if len(v) >= 2}
        n_feeds_with_next_val = sum(len(v) - 1 for v in multi_u_val.values())

        # TEST->TEST
        tu_map = {}
        for i in range(len(tuid)):
            u = int(tuid[i])
            if u == 0:
                continue
            tu_map.setdefault(u, []).append((int(tts[i]), i))
        multi_u_test = {u: sorted(v) for u, v in tu_map.items() if len(v) >= 2}
        n_feeds_with_next_test = sum(len(v) - 1 for v in multi_u_test.values())
        # Also public test feeds that have a later test feed
        pub_cut = np.quantile(tts, 0.30)
        n_pub_with_next_test = sum(
            sum(1 for ts1, _ in v[:-1] if ts1 <= pub_cut)
            for v in multi_u_test.values()
        )
        # VAL->TEST overlap
        val_in_test = sum(1 for u in u_map if u in tu_map)
        print(f"  VAL users with >=2 feeds: {len(multi_u_val)} (feeds w/ later val feed: {n_feeds_with_next_val} / {len(vuid)} = {100*n_feeds_with_next_val/len(vuid):.2f}%)")
        print(f"  TEST users with >=2 feeds: {len(multi_u_test)} (feeds w/ later test feed: {n_feeds_with_next_test} / {len(tuid)} = {100*n_feeds_with_next_test/len(tuid):.2f}%, pub w/ later: {n_pub_with_next_test})")
        print(f"  VAL users appearing later in TEST: {val_in_test} / {len(u_map)} ({100*val_in_test/len(u_map):.2f}%)")

        # Measure how often u_emb changes between consecutive feeds, and whether delta_u predicts target!
        for label, pairs in [
            ("VAL->VAL next", [(v[j][1], v[j+1][1], "val") for v in multi_u_val.values() for j in range(len(v)-1)]),
            ("VAL->TEST first", [(v[-1][1], sorted(tu_map[u])[0][1], "test") for u, v in u_map.items() if u in tu_map]),
        ]:
            n_changed = 0
            cos_uu = []
            aucs_cur = []
            aucs_nxt = []
            aucs_du = []
            aucs_du_nohit = []
            aucs_hist_new = []
            aucs_hist_new_nohit = []
            n_new_hist_feeds = 0
            vh_list = val_tbl["history__item_id"].to_numpy(zero_copy_only=False)
            vhe_list = val_tbl["history__item_id__embedding_idx"].to_numpy(zero_copy_only=False)
            th_list = test_tbl["history__item_id"].to_numpy(zero_copy_only=False)
            the_list = test_tbl["history__item_id__embedding_idx"].to_numpy(zero_copy_only=False)

            for f1, f2, tgt_sp in pairs:
                u1 = vuemb[f1]
                u2 = vuemb[f2] if tgt_sp == "val" else tuemb[f2]
                du = u2 - u1
                changed = np.abs(du).max() > 0
                if changed:
                    n_changed += 1
                n1, n2 = np.linalg.norm(u1), np.linalg.norm(u2)
                if n1 > 0 and n2 > 0:
                    cos_uu.append(float(np.dot(u1, u2) / (n1 * n2)))
                s, e = int(voff[f1]), int(voff[f1+1])
                yf = vy[s:e]
                if yf.sum() == 0 or yf.sum() == len(yf):
                    continue
                eidx = veidx[s:e]
                ok = eidx >= 0
                if not ok.any():
                    continue
                cemb = np.zeros((len(eidx), 128), dtype=np.float32)
                cemb[ok] = val_emb[eidx[ok]].astype(np.float32)
                cnorm = np.linalg.norm(cemb, axis=1)
                cunit = cemb / np.maximum(cnorm[:, None], 1e-6)

                # check hit items in f2 history
                h2_items = set(vh_list[f2].tolist() if tgt_sp == "val" else th_list[f2].tolist())
                h1_items = set(vh_list[f1].tolist())
                is_hit = np.array([int(x) in h2_items for x in viid[s:e]], dtype=bool)

                if n1 > 0 and n2 > 0 and changed:
                    u1n = u1 / n1
                    u2n = u2 / n2
                    dun = u2n - u1n
                    sc1 = cunit @ u1n
                    sc2 = cunit @ u2n
                    scd = cunit @ dun
                    def f_auc(sc, y, m):
                        p = sc[(y == 1) & m]; ng = sc[(y == 0) & m]
                        if len(p) == 0 or len(ng) == 0: return None
                        d = p[:, None] - ng[None, :]
                        return float((d > 0).mean() + 0.5 * (d == 0).mean())
                    a1 = f_auc(sc1, yf, ok)
                    a2 = f_auc(sc2, yf, ok)
                    ad = f_auc(scd, yf, ok)
                    ad_nh = f_auc(scd, yf, ok & (~is_hit))
                    if a1 is not None: aucs_cur.append(a1)
                    if a2 is not None: aucs_nxt.append(a2)
                    if ad is not None: aucs_du.append(ad)
                    if ad_nh is not None: aucs_du_nohit.append(ad_nh)

                # Also check NEW history items in f2 (NOT in h1) — semantic similarity to candidates in f1!
                h2_arr = vh_list[f2] if tgt_sp == "val" else th_list[f2]
                h2_e = vhe_list[f2] if tgt_sp == "val" else the_list[f2]
                emb_tbl2 = val_emb if tgt_sp == "val" else test_emb
                # Events at front of h2 that are NOT in h1
                new_eidx = [int(ei) for it, ei in zip(h2_arr, h2_e) if int(it) not in h1_items and int(ei) >= 0]
                if len(new_eidx) > 0:
                    n_new_hist_feeds += 1
                    ne = emb_tbl2[np.array(new_eidx[:32])].astype(np.float32)
                    ne = ne / np.maximum(np.linalg.norm(ne, axis=1, keepdims=True), 1e-6)
                    sim_max = (cunit @ ne.T).max(axis=1)
                    # exclude exact hit items for nohit AUC!
                    p = sim_max[(yf == 1) & ok]; ng = sim_max[(yf == 0) & ok]
                    if len(p) > 0 and len(ng) > 0:
                        d = p[:, None] - ng[None, :]
                        aucs_hist_new.append(float((d > 0).mean() + 0.5 * (d == 0).mean()))
                    p = sim_max[(yf == 1) & ok & (~is_hit)]; ng = sim_max[(yf == 0) & ok & (~is_hit)]
                    if len(p) > 0 and len(ng) > 0:
                        d = p[:, None] - ng[None, :]
                        aucs_hist_new_nohit.append(float((d > 0).mean() + 0.5 * (d == 0).mean()))

            print(f"  [{label}] pairs={len(pairs)}, u_emb changed={n_changed} ({100*n_changed/max(len(pairs),1):.1f}%), "
                  f"mean_cos(u1,u2)={np.mean(cos_uu):.4f}")
            print(f"    AUC cos(c,u1)={np.mean(aucs_cur):.5f} | cos(c,u2)={np.mean(aucs_nxt):.5f} | "
                  f"dot(c,u2-u1)={np.mean(aucs_du):.5f} (n={len(aucs_du)}) | NO-HIT dot(c,u2-u1)={np.mean(aucs_du_nohit):.5f} (n={len(aucs_du_nohit)})")
            print(f"    NEW future-history max_cos: AUC={np.mean(aucs_hist_new):.5f} (n={len(aucs_hist_new)}) | "
                  f"NO-HIT AUC={np.mean(aucs_hist_new_nohit):.5f} (n={len(aucs_hist_new_nohit)}, feeds_w_new_hist={n_new_hist_feeds})")

    analyze_user_emb_dynamics()

    print("\n--- 5. TIMESTAMP QUANTIZATION & FEED_ID / ITEM_ID / CATEGORY STATS ---")
    vts_u = np.unique(vts)
    tts_u = np.unique(tts)
    print(f"  val ts min={vts.min()} max={vts.max()} unique={len(vts_u)} min_diff={np.diff(vts_u).min()} gcd={np.gcd.reduce(np.diff(vts_u))}")
    print(f"  test ts min={tts.min()} max={tts.max()} unique={len(tts_u)} min_diff={np.diff(tts_u).min()} gcd={np.gcd.reduce(np.diff(tts_u))}")
    print(f"  val feed_id min={vfid.min()} max={vfid.max()} corr(fid, ts)={np.corrcoef(vfid, vts)[0,1]:.5f}")
    print(f"  test feed_id min={tfid.min()} max={tfid.max()} corr(fid, ts)={np.corrcoef(tfid, tts)[0,1]:.5f}")

    # Check if multiple feeds exist in test with EXACT same user_id=0 and IDENTICAL user_embedding (anonymous user linking!)
    anon_t = np.flatnonzero(tuid == 0)
    anon_v = np.flatnonzero(vuid == 0)
    print(f"  user_id==0 feeds: val={len(anon_v)} ({100*len(anon_v)/len(vuid):.2f}%), test={len(anon_t)} ({100*len(anon_t)/len(tuid):.2f}%)")
    if len(anon_t) > 0:
        nz_at = anon_t[np.linalg.norm(tuemb[anon_t], axis=1) > 0]
        # hash exact user_embedding bytes
        hashes = {}
        for idx in nz_at:
            k = tuemb[idx].tobytes()
            hashes[k] = hashes.get(k, 0) + 1
        dup_anon = sum(c for c in hashes.values() if c >= 2)
        print(f"  test user_id==0 w/ nonzero emb: {len(nz_at)}, exact-emb duplicates: {dup_anon} feeds across {sum(1 for c in hashes.values() if c>=2)} clusters")

    print(f"\nDone in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
