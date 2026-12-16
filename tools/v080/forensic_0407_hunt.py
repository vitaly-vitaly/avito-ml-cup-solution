#!/usr/bin/env python3
"""v080 FORENSIC BREAKTHROUGH HUNT: Where does +0.0035..+0.0050 Public LB (0.40357 -> 0.407+) live?!

Tests 8 high-leverage, first-principles hypotheses directly against `v060_FINAL` (`val_v060_solo_final.npy`,
0.4035723 Public LB) using exact feed-clustered Rao QSM z-scores across ALL / LATE / ~FUT / X-COLD / FRESH:

  H2. IN-SPLIT OTHER-USER HISTORY EVENTS (`val` & `test` `history__item_id.npy` with EXACT `timestamp`!):
      - Splits strictly into PAST (`ts_other <= ts_cand`) vs FUTURE (`ts_other > ts_cand` — LIVE CLICKS/FAVS/CONTACTS
        HAPPENING AFTER THE FEED INSIDE THE SAME SPLIT!!), by `event_type`, `event_source`, recency slot `pos`,
        and `~has_fut` / `st_ic==0` fresh items!
      - Checks BOTH `val` AND `test_pub` / `test_priv` coverage (test is 5x larger -> 5x richer live history graph!)
  H3. `val` -> `test` 2-DAY TEMPORAL GAP AUDIT (candidates, clicks, histories, same-user overlap!)
  H4. RAW ID & TIMESTAMP PHYSICS (`item_id` listing-age proxy, `timestamp` hour-of-day/gap!)
  H5. CHRONOLOGICAL CROSS-FEED & TRAIN->VAL CHANGES IN `f1, f2, f3, f4, f5` (price drops `df1`! `df3/df4`!)
  H6. OVERRIDE COMPLETENESS (`hits_v`, `neg_v`, exact CTR, same-user & anonymous history-tail stitching!)
  H7. `user_embedding` DRIFT (`uemb_cur - uemb_train`) & EXACT `item_id` EMBEDDING COLLISIONS!
  H8. EXACT `v060_FINAL` COMPONENT DECOMPOSITION & `val` vs `test_pub` vs `test_priv` SHIFT!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
SCR60 = ROOT / "scratch/gpu_v060"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_all_assets
from tools.make_sub_v043 import fc


def qsm_probs_and_grad(sc: np.ndarray, y: np.ndarray, m: np.ndarray):
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    st = co[:-1]
    mx = np.repeat(np.maximum.reduceat(sc, st), m)
    ex = np.exp(np.clip(sc - mx, -40.0, 0.0))
    p = ex / np.maximum(np.repeat(np.add.reduceat(ex, st), m), 1e-12)
    y64 = y.astype(np.float64)
    pc = np.add.reduceat(y64, st)
    has_p = pc > 0
    q = np.where(np.repeat(has_p, m), y64 / np.maximum(np.repeat(pc, m), 1.0), 0.0)
    r = np.where(np.repeat(has_p, m), q - p, 0.0)
    return p, r, has_p


def rao_probe(name: str, x: np.ndarray, p: np.ndarray, r: np.ndarray, m: np.ndarray,
              masks_f: dict[str, np.ndarray], row_mask: np.ndarray | None = None):
    x = np.nan_to_num(x.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if row_mask is not None:
        x = np.where(row_mask, x, 0.0)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    st = co[:-1]
    epx = np.add.reduceat(p * x, st)
    xc = x - np.repeat(epx, m)
    u_f = np.add.reduceat(r * xc, st)
    res = []
    for k, fm in masks_f.items():
        uf = u_f[fm]
        sd = float(uf.std())
        z = float(uf.mean() / max(sd / np.sqrt(len(uf)), 1e-12)) if sd > 1e-12 else 0.0
        res.append(f"{k}={z:+5.2f}σ")
    nz = 100.0 * float((np.abs(x) > 1e-9).mean())
    print(f"  {name:32s} (nz={nz:5.1f}%): " + " | ".join(res), flush=True)


def scan_split_history_fast(sp: str, cand_iid: np.ndarray, m_sp: np.ndarray,
                            feed_uid: np.ndarray, feed_ts: np.ndarray):
    ts0 = time.time()
    sd = NN / sp
    h_len = np.load(sd / "h.npy").astype(np.int32)
    h_iid = np.load(sd / "history__item_id.npy")
    h_et = np.load(sd / "history__event_type.npy")
    h_es = np.load(sd / "history__event_source.npy")
    n_h = len(h_iid)
    h_fidx = np.repeat(np.arange(len(h_len), dtype=np.int32), h_len)
    h_off = np.r_[0, np.cumsum(h_len[:-1], dtype=np.int64)]
    h_slot = (np.arange(n_h, dtype=np.int64) - np.repeat(h_off, h_len)).astype(np.int32)
    h_ts = feed_ts[h_fidx].astype(np.int64)
    h_uid = feed_uid[h_fidx]

    u_iid, inv = np.unique(cand_iid, return_inverse=True)
    n_u = len(u_iid)
    idx = np.searchsorted(u_iid, h_iid)
    ok = (idx < n_u) & (u_iid[np.minimum(idx, n_u - 1)] == h_iid)
    print(f"  [{sp}] total_hist={n_h:,} | matched_to_cands={ok.sum():,} ({100*ok.mean():.2f}%) | "
          f"et={dict(zip(*np.unique(h_et, return_counts=True)))} | es={dict(zip(*np.unique(h_es, return_counts=True)))} ({time.time()-ts0:.1f}s)", flush=True)

    idx_ok = idx[ok]
    et_ok = h_et[ok]
    es_ok = h_es[ok]
    sl_ok = h_slot[ok]
    ts_ok = h_ts[ok]
    uid_ok = h_uid[ok]
    fidx_ok = h_fidx[ok]

    # Exact leave-one-user-out key
    ukey = np.where(uid_ok > 0, uid_ok.astype(np.int64), -1 - fidx_ok.astype(np.int64))
    cand_uid = np.repeat(feed_uid, m_sp)
    cand_fidx = np.repeat(np.arange(len(m_sp), dtype=np.int64), m_sp)
    cand_ts = np.repeat(feed_ts.astype(np.int64), m_sp)
    cand_ukey = np.where(cand_uid > 0, cand_uid.astype(np.int64), -1 - cand_fidx)

    # Sort matched history events by (idx_ok, ts_ok) -> exact O(N log N) PAST vs FUTURE counts!!
    ord_ht = np.lexsort((ts_ok, idx_ok))
    s_idx = idx_ok[ord_ht]
    s_ts = ts_ok[ord_ht]
    s_et = et_ok[ord_ht]
    s_es = es_ok[ord_ht]
    s_sl = sl_ok[ord_ht]
    s_uk = ukey[ord_ht]

    # Item boundaries in sorted array
    i_cnt = np.bincount(s_idx, minlength=n_u)
    i_off = np.r_[0, np.cumsum(i_cnt, dtype=np.int64)]

    # Exact count of events with ts_other > cand_ts vs ts_other <= cand_ts!
    # Pack key = idx * 2^32 + (ts - ts_min + 1) for vectorized searchsorted!
    ts_min = min(int(s_ts.min()), int(cand_ts.min())) - 1
    hk_ts = (s_idx.astype(np.uint64) << np.uint64(32)) | (s_ts - ts_min).astype(np.uint64)
    ck_ts = (inv.astype(np.uint64) << np.uint64(32)) | (cand_ts - ts_min).astype(np.uint64)
    # pos_gt = first event for this item with ts > cand_ts
    pos_gt = np.searchsorted(hk_ts, ck_ts, side="right")
    i_start = i_off[inv]
    i_end = i_off[inv + 1]
    cnt_past = np.maximum(pos_gt - i_start, 0).astype(np.float32)
    cnt_fut = np.maximum(i_end - pos_gt, 0).astype(np.float32)

    # Subtract same-user events (same-user events could be in same feed or other feeds of same user!)
    h_pair = (idx_ok.astype(np.uint64) << np.uint64(32)) ^ (ukey.astype(np.uint64) & np.uint64(0xFFFFFFFF))
    c_pair = (inv.astype(np.uint64) << np.uint64(32)) ^ (cand_ukey.astype(np.uint64) & np.uint64(0xFFFFFFFF))
    up_h, up_c = np.unique(h_pair, return_counts=True)
    pc = np.searchsorted(up_h, c_pair)
    hit_same = (pc < len(up_h)) & (up_h[np.minimum(pc, len(up_h) - 1)] == c_pair)
    same_cnt = np.where(hit_same, up_c[np.minimum(pc, len(up_h) - 1)], 0).astype(np.float32)

    # Specifically check same-user FUTURE history (same user clicked item in THIS feed -> appears in their FUTURE feed's history!)
    # AND OTHER-USER FUTURE history (completely different user clicked/fav'd/contacted item AFTER this feed!)
    h_pair_t = (h_pair, ts_ok)
    # Build per-event prefix sums for fast FUTURE-by-et and FUTURE-rec16 queries!
    # For any boolean subset `sub` of sorted events: fut_sub = pref[i_end] - pref[pos_gt], past_sub = pref[pos_gt] - pref[i_start]
    def split_pf(mask_s: np.ndarray):
        pf = np.r_[0, np.cumsum(mask_s.astype(np.int32), dtype=np.int64)]
        return (pf[pos_gt] - pf[i_start]).astype(np.float32), (pf[i_end] - pf[pos_gt]).astype(np.float32)

    # Same-user future indicator: check if cand_pair exists with ts_ok > cand_ts
    ord_pu = np.lexsort((ts_ok, h_pair))
    pu_k = h_pair[ord_pu]
    pu_t = ts_ok[ord_pu]
    # Max ts for each (item, ukey)
    u_pu, first_pu = np.unique(pu_k, return_index=True)
    last_pu = np.r_[first_pu[1:] - 1, len(pu_k) - 1]
    max_ts_pu = pu_t[last_pu]
    p_pu = np.searchsorted(u_pu, c_pair)
    same_has_fut = (p_pu < len(u_pu)) & (u_pu[np.minimum(p_pu, len(u_pu) - 1)] == c_pair) & (max_ts_pu[np.minimum(p_pu, len(u_pu) - 1)] > cand_ts)

    # Subtract same_cnt cleanly for ALL & FUTURE (zeroing same-user contribution!)
    fut_r16_p, fut_r16_f = split_pf(s_sl < 16)
    fut_r64_p, fut_r64_f = split_pf(s_sl < 64)
    et_pf = {}
    for etv in np.unique(s_et):
        et_pf[int(etv)] = split_pf(s_et == etv)
    es_pf = {}
    for esv in np.unique(s_es):
        es_pf[int(esv)] = split_pf(s_es == esv)

    # Unique users per item (total, minus self)
    uniq_u = np.bincount((up_h >> np.uint64(32)).astype(np.int64), minlength=n_u).astype(np.float32)
    other_uniq_u = np.maximum(uniq_u[inv] - hit_same.astype(np.float32), 0.0)
    # Note: remove same_has_fut rows when checking OTHER-USER future so we NEVER confuse same-user hit with other-user signal!
    return dict(
        other_uniq_u=other_uniq_u,
        cnt_past=np.maximum(cnt_past - same_cnt, 0.0),
        cnt_fut=np.where(same_has_fut, np.maximum(cnt_fut - 1.0, 0.0), cnt_fut),
        fut_r16=np.where(same_has_fut, np.maximum(fut_r16_f - 1.0, 0.0), fut_r16_f),
        past_r16=np.maximum(fut_r16_p - same_cnt, 0.0),
        fut_r64=np.where(same_has_fut, np.maximum(fut_r64_f - 1.0, 0.0), fut_r64_f),
        same_has_fut=same_has_fut,
        same_cnt=same_cnt,
        et_pf=et_pf,
        es_pf=es_pf,
        u_iid=u_iid,
        inv=inv,
        h_iid_unique=np.unique(h_iid),
    )


def main():
    t0 = time.time()
    ctx = load_all_assets()
    A = ctx["A"]
    y_v, m_v, m_t = A["y_v"], A["m_v"], A["m_t"]
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    st_v = co_v[:-1]
    fit_v, tune_v, late_v = val_splits(str(NN))
    v60_v = fc(np.load(SCR60 / "clean_anchors/val_v060_solo_final.npy").astype(np.float64), m_v)
    s2_v = fc(np.load(SCR60 / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64), m_v)
    wcp_v = np.load(SCR60 / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)

    has_v = A["has_v"] > 0.5
    has_t = A["has_t"] > 0.5
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    fr_t = (np.load(NN / "test/st_ic.npy") == 0)
    pub_f = ctx["pub_f"]
    pub_r = np.repeat(pub_f, m_t)
    p_v, r_v, has_pos_f = qsm_probs_and_grad(v60_v, y_v, m_v)
    nd_v60 = ndcg_by_group(y_v, v60_v, m_v, (None,))["ndcg"]
    nd0 = float(nd_v60.mean())
    nd0_la = float(nd_v60[late_v].mean())
    q0 = float(qsm_loss_np(v60_v, y_v, m_v, m_v > 0))
    ql0 = float(qsm_loss_np(v60_v, y_v, m_v, late_v))

    nofut_f = np.add.reduceat(has_v.astype(np.int32), st_v) == 0
    xcold_f = (np.add.reduceat(fr_v.astype(np.float64), st_v) / m_v) >= 0.50
    masks_f = {"ALL": has_pos_f, "LA": has_pos_f & late_v, "~FUT": has_pos_f & nofut_f, "XCOLD": has_pos_f & xcold_f}

    print("=" * 95)
    print("H8. VAL vs TEST_PUB vs TEST_PRIV SHIFT & v060_FINAL DECOMPOSITION")
    print("=" * 95)
    h_v = np.load(NN / "val/h.npy"); h_t = np.load(NN / "test/h.npy")
    f5_v = np.load(F32 / "val_f5.npy"); f5_t = np.load(F32 / "test_f5.npy")
    ts_v = np.load(NN / "val/timestamp.npy"); ts_t = np.load(NN / "test/timestamp.npy")
    print(f"  TIMESTAMPS: val=[{ts_v.min()}, {ts_v.max()}] span={(ts_v.max()-ts_v.min())/86400:.2f}d | "
          f"test=[{ts_t.min()}, {ts_t.max()}] span={(ts_t.max()-ts_t.min())/86400:.2f}d | "
          f"gap(test_min - val_max)={(ts_t.min()-ts_v.max())/3600:.2f}h", flush=True)
    for nm, mf, mr, m_arr, hf, fr, has, f5 in [
        ("VAL_ALL", np.ones(len(m_v), bool), np.ones(len(y_v), bool), m_v, h_v, fr_v, has_v, f5_v),
        ("VAL_LA ", late_v, np.repeat(late_v, m_v), m_v, h_v, fr_v, has_v, f5_v),
        ("TST_PUB", pub_f, pub_r, m_t, h_t, fr_t, has_t, f5_t),
        ("TST_PRV", ~pub_f, ~pub_r, m_t, h_t, fr_t, has_t, f5_t),
    ]:
        print(f"  {nm}: feeds={mf.sum():6d} meanM={m_arr[mf].mean():5.1f} meanH={hf[mf].mean():5.1f} "
              f"H0={100*(hf[mf]==0).mean():4.1f}% fresh={100*fr[mr].mean():5.1f}% "
              f"has_fut={100*has[mr].mean():5.1f}% f5_mu={f5[mr].mean():.4f} f5==0={100*(f5[mr]==0).mean():4.1f}%", flush=True)

    neg_v = A["neg_v"] > 0.5; hits_v = A["hits_v"] > 0.5
    print(f"  [OVERRIDES ON VAL] hits_v={hits_v.sum()} (CTR={y_v[hits_v].mean():.4f}) | "
          f"neg_v={neg_v.sum()} (CTR={y_v[neg_v].mean():.5f} vs base {y_v.mean():.5f})", flush=True)
    nd_nocp = float(ndcg_by_group(y_v, s2_v - wcp_v, m_v, (None,))["ndcg"].mean())
    nd_s2 = float(ndcg_by_group(y_v, s2_v, m_v, (None,))["ndcg"].mean())
    nd_ov3 = float(ndcg_by_group(y_v, v60_v + 1e3 * hits_v - 3.0 * neg_v, m_v, (None,))["ndcg"].mean())
    nd_ov20 = float(ndcg_by_group(y_v, v60_v + 1e3 * hits_v - 20.0 * neg_v, m_v, (None,))["ndcg"].mean())
    print(f"  [VAL DECOMP] s2_nocp={nd_nocp:.5f} -> s2={nd_s2:.5f} -> v060_FINAL={nd0:.5f} (Q={q0:.5f}) "
          f"-> +ov(-3)={nd_ov3:.5f} (+{nd_ov3-nd0:.5f}) -> +ov(-20)={nd_ov20:.5f}", flush=True)

    # =========================================================================
    # H2. IN-SPLIT OTHER-USER HISTORY EVENTS (`val` & `test`!)
    # =========================================================================
    print("\n" + "=" * 95)
    print("H2. IN-SPLIT OTHER-USER HISTORY EVENTS (`val` & `test` — PAST vs FUTURE!)")
    print("=" * 95)
    val_iid = np.load(NN / "val/item_id.npy"); val_uid = np.load(NN / "val/user_id.npy")
    test_iid = np.load(NN / "test/item_id.npy"); test_uid = np.load(NN / "test/user_id.npy")

    hv = scan_split_history_fast("val", val_iid, m_v, val_uid, ts_v)
    ht = scan_split_history_fast("test", test_iid, m_t, test_uid, ts_t)

    print(f"  [SAME-USER FUTURE HIT AUDIT] val same_has_fut={hv['same_has_fut'].sum()} (vs A_hits_v={hits_v.sum()}, CTR={y_v[hv['same_has_fut']].mean():.4f}, "
          f"NEW_not_in_hits_v={(hv['same_has_fut'] & (~hits_v)).sum()} CTR={y_v[hv['same_has_fut'] & (~hits_v)].mean() if (hv['same_has_fut'] & (~hits_v)).any() else 0:.4f}) | "
          f"test same_has_fut={ht['same_has_fut'].sum()}", flush=True)

    print("\n  [H2 COVERAGE: OTHER-USER IN-SPLIT HISTORY ON VAL vs TEST_PUB vs TEST_PRIV]")
    for nm, ou, fp, ff, fr, hf in [
        ("VAL_ALL ", hv["other_uniq_u"], hv["cnt_past"], hv["cnt_fut"], fr_v, has_v),
        ("TEST_PUB", ht["other_uniq_u"][pub_r], ht["cnt_past"][pub_r], ht["cnt_fut"][pub_r], fr_t[pub_r], has_t[pub_r]),
        ("TEST_PRV", ht["other_uniq_u"][~pub_r], ht["cnt_past"][~pub_r], ht["cnt_fut"][~pub_r], fr_t[~pub_r], has_t[~pub_r]),
    ]:
        print(f"    {nm}: any_other={100*(ou>0).mean():5.2f}% | past>0={100*(fp>0).mean():5.2f}% | fut>0={100*(ff>0).mean():5.2f}% "
              f"(on FRESH: {100*(ff[fr]>0).mean():5.2f}%, on ~has_fut: {100*(ff[~hf]>0).mean():5.2f}%!)", flush=True)

    # Mask out same_has_fut rows when testing OTHER-USER signal so zero contamination from hits_v!
    not_hit = ~hits_v & ~hv["same_has_fut"]
    print("\n  [H2 RAO z-SCORES DIRECTLY ABOVE v060_FINAL (EXCLUDING SAME-USER HITS!)]")
    rao_probe("H2_log1p_other_uniq_u", np.log1p(hv["other_uniq_u"]), p_v, r_v, m_v, masks_f, row_mask=not_hit)
    rao_probe("H2_log1p_PAST_other", np.log1p(hv["cnt_past"]), p_v, r_v, m_v, masks_f, row_mask=not_hit)
    rao_probe("H2_log1p_FUT_other", np.log1p(hv["cnt_fut"]), p_v, r_v, m_v, masks_f, row_mask=not_hit)
    rao_probe("H2_log1p_FUT_other_rec16", np.log1p(hv["fut_r16"]), p_v, r_v, m_v, masks_f, row_mask=not_hit)
    rao_probe("H2_log1p_FUT_other_rec64", np.log1p(hv["fut_r64"]), p_v, r_v, m_v, masks_f, row_mask=not_hit)
    rao_probe("H2_log1p_PAST_other_rec16", np.log1p(hv["past_r16"]), p_v, r_v, m_v, masks_f, row_mask=not_hit)
    rao_probe("H2_FUT_other_ON_FRESH_ONLY", np.log1p(hv["cnt_fut"]), p_v, r_v, m_v, masks_f, row_mask=not_hit & fr_v)
    rao_probe("H2_FUT_other_ON_NOFUT_ONLY", np.log1p(hv["cnt_fut"]), p_v, r_v, m_v, masks_f, row_mask=not_hit & (~has_v))
    rao_probe("H2_PAST_other_ON_FRESH_ONLY", np.log1p(hv["cnt_past"]), p_v, r_v, m_v, masks_f, row_mask=not_hit & fr_v)
    for etv, (ep, ef) in sorted(hv["et_pf"].items()):
        rao_probe(f"H2_log1p_FUT_et{etv}", np.log1p(ef), p_v, r_v, m_v, masks_f, row_mask=not_hit)
        rao_probe(f"H2_log1p_PAST_et{etv}", np.log1p(ep), p_v, r_v, m_v, masks_f, row_mask=not_hit)
    for esv, (ep, ef) in sorted(hv["es_pf"].items()):
        rao_probe(f"H2_log1p_FUT_es{esv}", np.log1p(ef), p_v, r_v, m_v, masks_f, row_mask=not_hit)

    # Direct NDCG lift check on val!
    for nm, sig in [("FUT_other", np.log1p(hv["cnt_fut"])), ("FUT_rec16", np.log1p(hv["fut_r16"])), ("other_uniq_u", np.log1p(hv["other_uniq_u"]))]:
        s_clean = np.where(not_hit, sig, 0.0)
        best = None
        for al in (0.05, 0.10, 0.15, 0.25, 0.40):
            sc = v60_v + al * s_clean
            nd_h = ndcg_by_group(y_v, sc, m_v, (None,))["ndcg"]
            qh = float(qsm_loss_np(sc, y_v, m_v, m_v > 0))
            qlh = float(qsm_loss_np(sc, y_v, m_v, late_v))
            if best is None or qh < best[0]:
                best = (qh, al, float(nd_h.mean()) - nd0, float(nd_h[late_v].mean()) - nd0_la, float(nd_h[nofut_f].mean() - nd_v60[nofut_f].mean()), qh - q0, qlh - ql0)
        print(f"    [DIRECT +{best[1]:.2f}*{nm:12s} @ v060_FINAL] dALL={best[2]:+.5f} dLA={best[3]:+.5f} d~FUT={best[4]:+.5f} dQ={best[5]:+.5f} dQl={best[6]:+.5f}", flush=True)

    # =========================================================================
    # H3. VAL -> TEST 2-DAY TEMPORAL GAP AUDIT
    # =========================================================================
    print("\n" + "=" * 95)
    print("H3. VAL -> TEST 2-DAY GAP OVERLAP (CANDS, CLICKS, HISTORIES, SAME-USER!)")
    print("=" * 95)
    u_vc = np.unique(val_iid); u_vclk = np.unique(val_iid[y_v > 0]); u_vh = hv["h_iid_unique"]
    in_vc = np.isin(test_iid, u_vc); in_vclk = np.isin(test_iid, u_vclk); in_vh = np.isin(test_iid, u_vh)
    for nm, mr in [("TEST_ALL", np.ones(len(test_iid), bool)), ("TEST_PUB", pub_r), ("TEST_PRV", ~pub_r)]:
        print(f"  {nm}: in_val_cand={100*in_vc[mr].mean():5.2f}% (fr:{100*in_vc[mr&fr_t].mean():5.2f}%) | "
              f"in_val_clk={100*in_vclk[mr].mean():5.2f}% (fr:{100*in_vclk[mr&fr_t].mean():5.2f}%) | "
              f"in_val_hist={100*in_vh[mr].mean():5.2f}% (fr:{100*in_vh[mr&fr_t].mean():5.2f}%)", flush=True)
    # Same-user val->test candidate overlap
    val_u_nz = np.repeat(val_uid > 0, m_v); test_u_nz = np.repeat(test_uid > 0, m_t)
    val_ui = (np.repeat(val_uid, m_v).astype(np.uint64) << np.uint64(32)) ^ val_iid.astype(np.uint64)
    test_ui = (np.repeat(test_uid, m_t).astype(np.uint64) << np.uint64(32)) ^ test_iid.astype(np.uint64)
    ov_pos = test_u_nz & np.isin(test_ui, val_ui[(y_v > 0) & val_u_nz])
    ov_neg = test_u_nz & np.isin(test_ui, val_ui[(y_v == 0) & val_u_nz])
    # Also check: same-user val->test where test candidate was in user's VAL history or VAL candidate!
    print(f"  [SAME-USER VAL->TEST] clicked_in_val={ov_pos.sum():,} (pub:{(ov_pos&pub_r).sum():,}) | "
          f"skipped_in_val={ov_neg.sum():,} (pub:{(ov_neg&pub_r).sum():,})", flush=True)
    # Check val_early -> val_late CTR of same-user skipped_in_early!
    ev_r = np.repeat(fit_v | tune_v, m_v); lv_r = np.repeat(late_v, m_v)
    lv_skip = lv_r & val_u_nz & np.isin(val_ui, val_ui[(y_v == 0) & ev_r & val_u_nz])
    lv_clk = lv_r & val_u_nz & np.isin(val_ui, val_ui[(y_v > 0) & ev_r & val_u_nz])
    print(f"  [VAL_EARLY->LATE SAME-USER] skipped_in_early={lv_skip.sum()} CTR={y_v[lv_skip].mean() if lv_skip.any() else 0:.5f} "
          f"(in neg_v: {neg_v[lv_skip].sum()}) | clicked_in_early={lv_clk.sum()} CTR={y_v[lv_clk].mean() if lv_clk.any() else 0:.5f}", flush=True)

    # =========================================================================
    # H4. RAW ID & TIMESTAMP PHYSICS ABOVE v060_FINAL!
    # =========================================================================
    print("\n" + "=" * 95)
    print("H4. RAW ID & TIMESTAMP PHYSICS (`item_id`, `user_id`, `feed_id`) ABOVE v060_FINAL")
    print("=" * 95)
    iid_f = val_iid.astype(np.float64)
    fmax_iid = np.repeat(np.maximum.reduceat(iid_f, st_v), m_v)
    print(f"  item_id range: val=[{val_iid.min():,}, {val_iid.max():,}] | test=[{test_iid.min():,}, {test_iid.max():,}] | "
          f"corr(iid, fresh) val={np.corrcoef(iid_f, fr_v.astype(float))[0,1]:+.4f} test={np.corrcoef(test_iid.astype(float), fr_t.astype(float))[0,1]:+.4f}", flush=True)
    rao_probe("H4_raw_item_id", iid_f / 1e9, p_v, r_v, m_v, masks_f)
    rao_probe("H4_log_item_id", np.log1p(np.maximum(iid_f, 0.0)), p_v, r_v, m_v, masks_f)
    rao_probe("H4_log_gap_to_feed_max_iid", np.log1p(np.maximum(fmax_iid - iid_f, 0.0)), p_v, r_v, m_v, masks_f)
    rao_probe("H4_raw_item_id_FRESH_ONLY", iid_f / 1e9, p_v, r_v, m_v, masks_f, row_mask=fr_v)
    # Within-feed exact rank of item_id
    rk_iid = np.zeros(len(val_iid), np.float64)
    for f in range(len(m_v)):
        s, e = int(co_v[f]), int(co_v[f + 1])
        rk_iid[s:e] = np.argsort(np.argsort(iid_f[s:e])) / max(e - s - 1, 1)
    rao_probe("H4_feed_pctrank_item_id", rk_iid, p_v, r_v, m_v, masks_f)

    # =========================================================================
    # H5. CHRONOLOGICAL CROSS-FEED & TRAIN->VAL CHANGES IN f1, f2, f3, f4, f5!
    # =========================================================================
    print("\n" + "=" * 95)
    print("H5. CHRONOLOGICAL CROSS-FEED & TRAIN->VAL CHANGES IN f1, f2, f3, f4, f5!")
    print("=" * 95)
    cand_ts_v = np.repeat(ts_v.astype(np.int64), m_v)
    ord_it = np.lexsort((cand_ts_v, hv["inv"]))
    for fn in ("f1", "f2", "f3", "f4", "f5"):
        xv = np.load(F32 / f"val_{fn}.npy").astype(np.float64)
        s_inv = hv["inv"][ord_it]; s_x = xv[ord_it]; s_t = cand_ts_v[ord_it]
        # Next appearance (chronologically later feed for same item!) and Prev appearance!
        has_next = np.zeros(len(xv), bool)
        has_next[:-1] = (s_inv[:-1] == s_inv[1:]) & (s_t[1:] > s_t[:-1])
        df_next = np.zeros(len(xv), np.float64)
        df_next[ord_it[:-1]] = np.where(has_next[:-1], s_x[1:] - s_x[:-1], 0.0)

        has_prev = np.zeros(len(xv), bool)
        has_prev[1:] = (s_inv[1:] == s_inv[:-1]) & (s_t[1:] > s_t[:-1])
        df_prev = np.zeros(len(xv), np.float64)
        df_prev[ord_it[1:]] = np.where(has_prev[1:], s_x[1:] - s_x[:-1], 0.0)

        chg_n = np.abs(df_next) > 1e-6
        chg_p = np.abs(df_prev) > 1e-6
        print(f"  [within-val {fn}] chg_next={100*chg_n.mean():5.2f}% chg_prev={100*chg_p.mean():5.2f}%", flush=True)
        if chg_n.sum() > 100:
            rao_probe(f"H5_next_d{fn} (fut-cur)", df_next, p_v, r_v, m_v, masks_f)
            rao_probe(f"H5_next_d{fn}_abs", np.abs(df_next), p_v, r_v, m_v, masks_f)
        if chg_p.sum() > 100:
            rao_probe(f"H5_prev_d{fn} (cur-prev)", df_prev, p_v, r_v, m_v, masks_f)
            rao_probe(f"H5_prev_d{fn}_lt0 (drop)", (df_prev < -1e-6).astype(float), p_v, r_v, m_v, masks_f)

    # Train (last 60M rows) -> Val delta in f1, f3, f4, f5!
    print("\n  [H5B: TRAIN (last 60M) -> VAL CHANGES IN f1, f3, f4, f5!]", flush=True)
    tr_iid = np.load(NN / "train/item_id.npy", mmap_mode="r")
    n_tr = len(tr_iid); sl_tr = slice(max(0, n_tr - 60_000_000), n_tr)
    ti_tail = np.asarray(tr_iid[sl_tr])
    pos_t = np.searchsorted(u_vc, ti_tail)
    ok_t = (pos_t < len(u_vc)) & (u_vc[np.minimum(pos_t, len(u_vc) - 1)] == ti_tail)
    ok_idx = np.flatnonzero(ok_t); hit_u = pos_t[ok_idx]
    for fn in ("f1", "f3", "f4", "f5"):
        tr_f = np.load(F32 / f"train_{fn}.npy", mmap_mode="r")
        vals_t = np.asarray(tr_f[sl_tr][ok_idx], dtype=np.float64)
        last_tr = np.full(len(u_vc), np.nan, dtype=np.float64)
        last_tr[hit_u] = vals_t
        xv = np.load(F32 / f"val_{fn}.npy").astype(np.float64)
        v_tr = last_tr[hv["inv"]]
        has_m = np.isfinite(v_tr)
        diff = np.where(has_m, xv - v_tr, 0.0)
        chg = has_m & (np.abs(diff) > 1e-6)
        print(f"    [tr->val d{fn}] matched={100*has_m.mean():5.1f}% changed={100*chg.mean():5.2f}%", flush=True)
        if chg.sum() > 200:
            rao_probe(f"H5B_tr2val_d{fn}", diff, p_v, r_v, m_v, masks_f)
            rao_probe(f"H5B_tr2val_d{fn}_lt0", (diff < -1e-6).astype(float), p_v, r_v, m_v, masks_f)
            rao_probe(f"H5B_tr2val_d{fn}_gt0", (diff > 1e-6).astype(float), p_v, r_v, m_v, masks_f)

    # =========================================================================
    # H7. EXACT `item_id__embedding_idx` COLLISIONS & `user_embedding` NORM/DRIFT!
    # =========================================================================
    print("\n" + "=" * 95)
    print("H7. EXACT EMBEDDING COLLISIONS & USER EMBEDDING PHYSICS")
    print("=" * 95)
    ve = np.load(NN / "val/item_id__embedding_idx.npy")
    df_col = pl.DataFrame({"iid": val_iid, "eidx": ve}).filter(pl.col("eidx") >= 0)
    multi_e = df_col.group_by("eidx").agg(pl.col("iid").n_unique().alias("ni")).filter(pl.col("ni") > 1)
    print(f"  [val eidx shared by >1 item_id] {len(multi_e):,}", flush=True)
    # Check user_embedding L2 norm & zeros
    ue_v = np.load(NN / "val/user_embedding.npy")
    ue_t = np.load(NN / "test/user_embedding.npy")
    print(f"  [user_embedding] val={ue_v.shape} zero_u={100*(np.abs(ue_v).sum(1)==0).mean():.2f}% | "
          f"test={ue_t.shape} zero_u={100*(np.abs(ue_t).sum(1)==0).mean():.2f}%", flush=True)

    print(f"\n[FORENSIC HUNT COMPLETE in {time.time()-t0:.1f}s!]", flush=True)


if __name__ == "__main__":
    main()
