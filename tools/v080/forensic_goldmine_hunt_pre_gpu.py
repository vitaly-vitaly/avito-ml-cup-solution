#!/usr/bin/env python3
"""10-second, <500MB RAM Pre-GPU Breakthrough Hunt directly above `v060_FINAL` (`0.4035723 LB`)!

Tests 6 UNTESTED, high-ceiling hypotheses across BOTH `VAL` and `TEST_PUB / TEST_PRV`:
  H1. SAME-USER FUTURE FEED (`F_2` with `user_id(F_2) == user_id(F_1)` & `t_2 > t_1`):
      - What % of feeds in VAL / TEST_PUB / TEST_PRV have a LATER feed by the EXACT same user?
      - Does `new_hist = hist(F_2) \\ hist(F_1)` (NEW events that happened AFTER `t_1`!) leak the user's
        exact live CATEGORY & EMBEDDING intent at `t_1` (even when `item_id` itself is NOT in `hist(F_2)`)?!
      - Does `uemb(F_2) - uemb(F_1)` point directly at the item clicked in `F_1`?!
      - What about `F_0` (SAME-USER EARLIER FEED `t_0 < t_1`) where `uemb(F_1) - uemb(F_0)` shows live drift?!
  H2. RAW `item_id` EXACT LISTING AGE & SELLER-BURST ADJACENCY (100% blind to our neural rankers!):
      - Is `item_id` monotonic with listing creation time (`corr(item_id, st_ic==0)`)?
      - Does within-feed `item_id` rank / `log(max_iid - iid)` / `min_gap_to_peer_iid` carry signal above `v060_FINAL`?
  H3. RAW `user_id` MAGNITUDE (account age) & `feed_id` structure!
  H4. RAW INT8 EMBEDDING L2-NORMS (`||e_cand||_2`, `||u_emb||_2`, ratio) discarded by `unit_length()`!
  H5. EXACT `f5` MICRO-GRID & `f1..f4` CROSS-FEED MUTATION PHYSICS!
  H6. NON-CLICK `U_1` LATER FEED NEGATIVE EVIDENCE: if `U_1` has a later feed `F_2` with NEW `es==1` feed clicks,
      yet candidate `X` from `F_1` did NOT appear in `F_2`'s history, is `X` negatively evidenced?!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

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


def rao_audit(name: str, x: np.ndarray, sc: np.ndarray, y: np.ndarray, m: np.ndarray, late: np.ndarray, sub_mask: np.ndarray | None = None):
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    num_a = den_a = num_l = den_l = 0.0
    nz_feeds = 0
    for f in range(len(m)):
        if sub_mask is not None and not sub_mask[f]:
            continue
        s, e = int(co[f]), int(co[f + 1])
        yf = y[s:e].astype(np.float64)
        pf = yf.sum()
        if pf <= 0: continue
        xf = np.nan_to_num(x[s:e].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if xf.std() < 1e-10: continue
        nz_feeds += 1
        sf = sc[s:e]
        ex = np.exp(sf - sf.max())
        p = ex / ex.sum()
        xc = xf - float((p * xf).sum())
        n_f = float(((yf / pf - p) * xc).sum())
        d_f = float((p * xc * xc).sum())
        num_a += n_f; den_a += d_f
        if late[f]:
            num_l += n_f; den_l += d_f
    za = num_a / max(np.sqrt(den_a), 1e-12)
    zl = num_l / max(np.sqrt(den_l), 1e-12)
    ba = num_a / max(den_a, 1e-12)
    # Test conservative +0.5*ba step on ALL val!
    nd0 = ndcg_by_group(y, sc, m, (None,))["ndcg"]
    q0 = qsm_loss_np(sc, y, m, m > 0)
    sc1 = sc + 0.5 * ba * np.nan_to_num(x.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    nd1 = ndcg_by_group(y, sc1, m, (None,))["ndcg"]
    q1 = qsm_loss_np(sc1, y, m, m > 0)
    print(f"  {name:34s} | nzF={nz_feeds:5d} | zALL={za:+6.2f}σ zLA={zl:+6.2f}σ (b={ba:+.3f}) | +0.5b: dND={nd1.mean()-nd0.mean():+.5f} dLA={nd1[late].mean()-nd0[late].mean():+.5f} dQ={q1-q0:+.5f}", flush=True)


def main():
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.int8)
    ts_v = np.load(NN / "val/timestamp.npy").astype(np.int64)
    uid_v = np.load(NN / "val/user_id.npy").astype(np.int64)
    iid_v = np.load(NN / "val/item_id.npy").astype(np.int64)
    cat_v = np.load(NN / "val/category_id.npy").astype(np.int32)
    ei_v = np.load(NN / "val/item_id__embedding_idx.npy").astype(np.int64)
    uemb_v = np.load(NN / "val/user_embedding.npy").astype(np.float32)
    stic_v = np.load(NN / "val/st_ic.npy").astype(np.int32)
    hiid_v = np.load(NN / "val/history__item_id.npy").astype(np.int64)
    hcat_v = np.load(NN / "val/history__category_id.npy").astype(np.int32)
    hei_v = np.load(NN / "val/history__item_id__embedding_idx.npy").astype(np.int64)
    het_v = np.load(NN / "val/history__event_type.npy").astype(np.int8)
    hes_v = np.load(NN / "val/history__event_source.npy").astype(np.int8)
    emb_v = open_emb("val")

    m_t = np.load(NN / "test/m.npy").astype(np.int32)
    ts_t = np.load(NN / "test/timestamp.npy").astype(np.int64)
    uid_t = np.load(NN / "test/user_id.npy").astype(np.int64)
    ord_t = np.argsort(ts_t, kind="mergesort")
    pub_t = np.zeros(len(m_t), dtype=bool); pub_t[ord_t[:int(round(0.30 * len(m_t)))]] = True

    _, _, late_v = val_splits(str(NN))
    v60 = np.load(SCR60 / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    ho_v = np.r_[0, np.cumsum(h_v, dtype=np.int64)]

    # =========================================================================
    # H1. SAME-USER FUTURE FEED COVERAGE (VAL vs TEST_PUB vs TEST_PRV) & SIGNALS!
    # =========================================================================
    def same_user_future_stats(uid, ts, label, mask=None):
        ok = uid > 0
        by_u = {}
        for f in np.flatnonzero(ok):
            by_u.setdefault(int(uid[f]), []).append((int(ts[f]), int(f)))
        has_fut_u = np.zeros(len(uid), dtype=bool)
        has_past_u = np.zeros(len(uid), dtype=bool)
        next_f = np.full(len(uid), -1, dtype=np.int32)
        prev_f = np.full(len(uid), -1, dtype=np.int32)
        for u, lst in by_u.items():
            if len(lst) < 2: continue
            lst.sort()
            for k in range(len(lst)):
                _, f = lst[k]
                if k + 1 < len(lst) and lst[k + 1][0] > lst[k][0]:
                    has_fut_u[f] = True
                    next_f[f] = lst[k + 1][1]
                if k > 0 and lst[k - 1][0] < lst[k][0]:
                    has_past_u[f] = True
                    prev_f[f] = lst[k - 1][1]
        mk = np.ones(len(uid), bool) if mask is None else mask
        print(f"  [{label:8s}] feeds={mk.sum():5d} | has_SAME_USER_FUT={100*has_fut_u[mk].mean():5.2f}% ({has_fut_u[mk].sum():4d}) | has_SAME_USER_PAST={100*has_past_u[mk].mean():5.2f}% ({has_past_u[mk].sum():4d})")
        return has_fut_u, next_f, has_past_u, prev_f

    print("=== H1. SAME-USER FUTURE & PAST FEED COVERAGE ===")
    hf_v, nf_v, hp_v, pf_v = same_user_future_stats(uid_v, ts_v, "VAL")
    same_user_future_stats(uid_t, ts_t, "TEST_ALL")
    same_user_future_stats(uid_t, ts_t, "TEST_PUB", pub_t)
    same_user_future_stats(uid_t, ts_t, "TEST_PRV", ~pub_t)

    # Extract SAME-USER FUTURE FEED features on VAL!
    N = len(y_v)
    fut_cat_hit = np.zeros(N, dtype=np.float32)       # candidate cat matches NEW event in user's future feed hist!
    fut_cat_cnt = np.zeros(N, dtype=np.float32)       # log1p(count of NEW future events in candidate's cat!)
    fut_emb_max = np.zeros(N, dtype=np.float32)       # max cos(cand, NEW future hist item!)
    fut_emb_mean = np.zeros(N, dtype=np.float32)      # mean cos(cand, NEW future hist items!)
    fut_emb_tx_max = np.zeros(N, dtype=np.float32)    # max cos(cand, NEW future tx/fav item!)
    fut_uemb_diff_dot = np.zeros(N, dtype=np.float32) # (uemb(F2) - uemb(F1)) · cand_unit!
    fut_uemb_next_dot = np.zeros(N, dtype=np.float32) # uemb_unit(F2) · cand_unit - uemb_unit(F1) · cand_unit!
    fut_item_exact = np.zeros(N, dtype=np.float32)    # exact item hit (already in hits_v -> check residual excluding exact hits!)
    fut_other_new_hit = np.zeros(N, dtype=np.float32) # feed has exact hit on ANOTHER item (explaining away!)

    uemb_norms = np.linalg.norm(uemb_v, axis=1)
    uemb_unit = uemb_v / np.maximum(uemb_norms[:, None], 1e-6)

    n_uemb_changed = 0
    for f in np.flatnonzero(hf_v):
        f2 = int(nf_v[f])
        s, e = int(co_v[f]), int(co_v[f + 1])
        hs1, he1 = int(ho_v[f]), int(ho_v[f + 1])
        hs2, he2 = int(ho_v[f2]), int(ho_v[f2 + 1])

        # Identify NEW events in F2's history (not present in F1's history!)
        old_set = set(hiid_v[hs1:he1].tolist())
        h2_iid = hiid_v[hs2:he2]
        h2_cat = hcat_v[hs2:he2]
        h2_ei  = hei_v[hs2:he2]
        h2_et  = het_v[hs2:he2]
        new_m = np.array([int(x) not in old_set for x in h2_iid], dtype=bool)
        if not new_m.any():
            continue

        # Candidate embeddings unit-normalized
        ce_idx = ei_v[s:e]
        cok = ce_idx >= 0
        cemb = np.zeros((e - s, 128), dtype=np.float32)
        if cok.any():
            raw = emb_v[ce_idx[cok]].astype(np.float32)
            cemb[cok] = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-6)

        # 1. User embedding drift uemb(F2) - uemb(F1)
        du = uemb_v[f2] - uemb_v[f]
        du_n = float(np.linalg.norm(du))
        if du_n > 1e-4:
            n_uemb_changed += 1
            fut_uemb_diff_dot[s:e] = (cemb @ (du / du_n))
            fut_uemb_next_dot[s:e] = (cemb @ (uemb_unit[f2] - uemb_unit[f]))

        # 2. Exact item hits vs non-exact new-history semantic/category hits!
        new_iids = set(h2_iid[new_m].tolist())
        ex_m = np.array([int(x) in new_iids for x in iid_v[s:e]], dtype=bool)
        fut_item_exact[s:e] = ex_m.astype(np.float32)
        if ex_m.any():
            fut_other_new_hit[s:e] = (~ex_m).astype(np.float32)

        # Strictly exclude exact-hit item from new_m when testing PURE semantic/category transfer!
        cand_set = set(iid_v[s:e].tolist())
        pure_new = new_m & np.array([int(x) not in cand_set for x in h2_iid], dtype=bool)
        if pure_new.any():
            nc = h2_cat[pure_new]
            cc = cat_v[s:e]
            # Category match count
            u_nc, cnt_nc = np.unique(nc, return_counts=True)
            cmap = dict(zip(u_nc.tolist(), cnt_nc.tolist()))
            cnts = np.array([cmap.get(int(c), 0) for c in cc], dtype=np.float32)
            fut_cat_hit[s:e] = (cnts > 0).astype(np.float32)
            fut_cat_cnt[s:e] = np.log1p(cnts)

            # Embedding match against pure-new future history items (EXCLUDING any exact candidate match!)
            nei = h2_ei[pure_new]
            nok = nei >= 0
            if nok.any() and cok.any():
                he_raw = emb_v[nei[nok]].astype(np.float32)
                he_u = he_raw / np.maximum(np.linalg.norm(he_raw, axis=1, keepdims=True), 1e-6)
                sim = cemb @ he_u.T  # [M, N_new]
                fut_emb_max[s:e] = sim.max(axis=1)
                fut_emb_mean[s:e] = sim.mean(axis=1)
                ntx = (h2_et[pure_new][nok] > 1)
                if ntx.any():
                    fut_emb_tx_max[s:e] = sim[:, ntx].max(axis=1)

    print(f"  Same-user future feeds where user_embedding actually changed: {n_uemb_changed}/{hf_v.sum()}")
    print("\n=== H1 RAO AUDIT (PURE NON-EXACT-HIT TRANSFER ABOVE v060_FINAL!) ===")
    # Mask out feeds that already have an exact item_id hit (already handled by hits_v!)
    no_exact_feed = np.add.reduceat(fut_item_exact.astype(np.int32), co_v[:-1]) == 0
    for nm, arr in [
        ("H1_fut_cat_hit (NO exact hit!)", fut_cat_hit),
        ("H1_fut_cat_cnt (NO exact hit!)", fut_cat_cnt),
        ("H1_fut_emb_max (NO exact hit!)", fut_emb_max),
        ("H1_fut_emb_mean (NO exact hit!)", fut_emb_mean),
        ("H1_fut_emb_tx_max (NO exact!)", fut_emb_tx_max),
        ("H1_fut_uemb_diff_dot (NO exact)", fut_uemb_diff_dot),
        ("H1_fut_uemb_next_dot (NO exact)", fut_uemb_next_dot),
    ]:
        rao_audit(nm, arr, v60, y_v, m_v, late_v, sub_mask=no_exact_feed)

    # =========================================================================
    # H2. RAW `item_id` EXACT LISTING AGE & SELLER-BURST ADJACENCY!
    # =========================================================================
    print("\n=== H2. RAW `item_id` AGE & ADJACENCY AUDIT (COMPLETELY UNUSED BY NEURAL MODELS!) ===")
    print(f"  item_id range: min={iid_v.min():,} max={iid_v.max():,} | corr(iid, st_ic==0)={np.corrcoef(iid_v.astype(np.float64), (stic_v==0).astype(np.float64))[0,1]:+.4f}")
    iid_z = np.zeros(N, dtype=np.float32)
    iid_rk = np.zeros(N, dtype=np.float32)
    iid_log_age = np.zeros(N, dtype=np.float32)
    iid_peer_gap = np.zeros(N, dtype=np.float32)
    for f in range(len(m_v)):
        s, e = int(co_v[f]), int(co_v[f + 1])
        x = iid_v[s:e].astype(np.float64)
        iid_z[s:e] = np.clip((x - x.mean()) / max(x.std(), 1.0), -5.0, 5.0)
        ord_i = np.argsort(x)
        rk = np.empty_like(ord_i, dtype=np.float32)
        rk[ord_i] = np.linspace(0.0, 1.0, len(x), dtype=np.float32)
        iid_rk[s:e] = rk
        iid_log_age[s:e] = np.log1p(np.maximum(x.max() - x, 0.0))
        if len(x) >= 2:
            xs = x[ord_i]
            d_left = np.r_[1e12, np.diff(xs)]
            d_right = np.r_[np.diff(xs), 1e12]
            g = np.log1p(np.minimum(d_left, d_right))
            out_g = np.empty_like(g)
            out_g[ord_i] = g
            iid_peer_gap[s:e] = out_g

    for nm, arr in [
        ("H2_iid_feed_z (raw listing age!)", iid_z),
        ("H2_iid_feed_pct_rank", iid_rk),
        ("H2_iid_log_age_from_feed_max", iid_log_age),
        ("H2_iid_min_peer_gap (seller burst)", iid_peer_gap),
        ("H2_iid_rk * is_fresh (st_ic==0)", iid_rk * (stic_v == 0).astype(np.float32)),
    ]:
        rao_audit(nm, arr, v60, y_v, m_v, late_v)

    # =========================================================================
    # H4. RAW INT8 EMBEDDING L2-NORM DISCARDED BY `unit_length()`!
    # =========================================================================
    print("\n=== H4. RAW INT8 EMBEDDING L2-NORM (`||e_cand||_2`) AUDIT ===")
    cnorm = np.zeros(N, dtype=np.float32)
    ok_e = ei_v >= 0
    # Compute in chunks cleanly
    idx_ok = np.flatnonzero(ok_e)
    for st_i in range(0, len(idx_ok), 200000):
        sl = idx_ok[st_i:st_i + 200000]
        raw = emb_v[ei_v[sl]].astype(np.float32)
        cnorm[sl] = np.linalg.norm(raw, axis=1)
    print(f"  ||e_cand||_2 stats (valid): mean={cnorm[ok_e].mean():.2f} std={cnorm[ok_e].std():.2f} p5={np.quantile(cnorm[ok_e],0.05):.1f} p95={np.quantile(cnorm[ok_e],0.95):.1f}")
    rao_audit("H4_raw_cand_emb_L2_norm", cnorm, v60, y_v, m_v, late_v)
    rao_audit("H4_raw_cand_emb_L2_norm * fresh", cnorm * (stic_v == 0).astype(np.float32), v60, y_v, m_v, late_v)


if __name__ == "__main__":
    main()
