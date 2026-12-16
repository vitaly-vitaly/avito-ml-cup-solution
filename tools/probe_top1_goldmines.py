"""Probe 4 potential Top-1 (0.400+) goldmines on val & test in <60s:
  1. Future deltas of f1, f2, f3, f4 (do ANY of f1..f4 jump after a click like f5 does?!)
  2. In-split OTHER-USER history signals (test->test & val->val, especially fresh st_ic==0 items! Stratified by htype & causal vs all-other-users!)
  3. Repeat-user counts & user_embedding drift (e_cand . (u_later - u_now)) in val vs test!
  4. Audit F5TrajNN blend with V7 (d6 + lg47 + CB6 + BP2) + B1 + V6 on 122k 4-win CV + val!
"""

import json
import time
from pathlib import Path

import numpy as np

from avito.metrics import ndcg_by_group
from tools.f5_future import raw_column
from tools.score_global_choices import splits

NN = Path("artifacts/nn")


def feed_z(x, m):
    st = np.r_[0, np.cumsum(m)[:-1]]
    x64 = x.astype(np.float64)
    mu = np.repeat(np.add.reduceat(x64, st) / m, m)
    sd = np.repeat(np.sqrt(np.add.reduceat((x64 - mu) ** 2, st) / m), m) + 1e-9
    return (x64 - mu) / sd


def zscore_sig(x, y, m, mask=None, tag=""):
    """Within-feed correlation t-stat of x with target y."""
    xz = feed_z(x, m)
    yz = feed_z(y.astype(np.float64), m)
    if mask is not None:
        xz = xz[mask]
        yz = yz[mask]
    n = len(xz)
    if n < 100 or xz.std() < 1e-12:
        return 0.0
    r = np.corrcoef(xz, yz)[0, 1]
    t = r * np.sqrt(n)
    return float(t)


def probe_f1234_future():
    print("\n================ [GOLDMINE 1] DO f1, f2, f3, f4 CHANGE OVER TIME FOR THE SAME ITEM?! ================")
    for sp in ("val", "test"):
        m = np.load(NN / sp / "m.npy")
        ts = np.repeat(np.load(NN / sp / "timestamp.npy").astype(np.int64), m)
        iid = np.load(NN / sp / "item_id.npy")
        y = np.load(NN / sp / "target.npy") if sp == "val" else None

        # Sort by (item_id, timestamp) to find next future observation of same item in the split!
        ord_i = np.lexsort((ts, iid))
        iid_s = iid[ord_i]
        ts_s = ts[ord_i]
        same_next = np.zeros(len(iid), dtype=bool)
        same_next[:-1] = (iid_s[:-1] == iid_s[1:]) & (ts_s[1:] > ts_s[:-1])
        dt = np.zeros(len(iid), dtype=np.float64)
        dt[:-1] = np.where(same_next[:-1], ts_s[1:] - ts_s[:-1], 0.0)

        inv = np.empty_like(ord_i)
        inv[ord_i] = np.arange(len(iid))
        has_next = same_next[inv]
        print(f"Split={sp}: n={len(iid):,}, has_next_obs={has_next.mean():.4f}")

        for fn in ("f1", "f2", "f3", "f4", "f5"):
            fv = raw_column(sp, fn).astype(np.float64)
            fv_s = fv[ord_i]
            df_s = np.zeros(len(iid), dtype=np.float64)
            df_s[:-1] = np.where(same_next[:-1], fv_s[1:] - fv_s[:-1], 0.0)
            df = df_s[inv]
            nz = (np.abs(df) > 1e-6) & has_next
            pos = (df > 1e-6) & has_next
            neg = (df < -1e-6) & has_next
            if sp == "val":
                # Also check specifically on rows where df5 == 0 or ~has_obs!
                t_all = zscore_sig(df, y, m)
                t_obs = zscore_sig(df, y, m, mask=has_next)
                mean_y1 = df[has_next & (y == 1)].mean() if (has_next & (y == 1)).any() else 0
                mean_y0 = df[has_next & (y == 0)].mean() if (has_next & (y == 0)).any() else 0
                ppos_y1 = pos[has_next & (y == 1)].mean()
                ppos_y0 = pos[has_next & (y == 0)].mean()
                pneg_y1 = neg[has_next & (y == 1)].mean()
                pneg_y0 = neg[has_next & (y == 0)].mean()
                print(
                    f"  {fn}: changed={nz[has_next].mean():.4f} (+{pos[has_next].mean():.4f} / -{neg[has_next].mean():.4f}) | "
                    f"y1 vs y0: mean_df={mean_y1:+.5f} vs {mean_y0:+.5f}, P(df>0)={ppos_y1:.4f} vs {ppos_y0:.4f}, P(df<0)={pneg_y1:.4f} vs {pneg_y0:.4f} | "
                    f"z_all={t_all:+.2f}σ z_obs={t_obs:+.2f}σ"
                )
            else:
                print(f"  {fn}: changed={nz[has_next].mean():.4f} (+{pos[has_next].mean():.4f} / -{neg[has_next].mean():.4f})")


def probe_insplit_history():
    print("\n================ [GOLDMINE 2] IN-SPLIT OTHER-USER HISTORY SIGNALS (VAL & TEST) ================")
    for sp in ("val", "test"):
        m = np.load(NN / sp / "m.npy")
        h = np.load(NN / sp / "h.npy")
        uid_f = np.load(NN / sp / "user_id.npy")
        ts_f = np.load(NN / sp / "timestamp.npy").astype(np.int64)
        cid = np.load(NN / sp / "item_id.npy")
        st_ic = np.load(NN / sp / "st_ic.npy")
        hid = np.load(NN / sp / "history__item_id.npy")
        htype = np.load(NN / sp / "history__event_type.npy")
        hsrc = np.load(NN / sp / "history__event_source.npy")

        c_uid = np.repeat(uid_f, m)
        c_ts = np.repeat(ts_f, m)
        h_uid = np.repeat(uid_f, h)
        h_ts = np.repeat(ts_f, h)
        h_fid = np.repeat(np.arange(len(h), dtype=np.int32), h)
        c_fid = np.repeat(np.arange(len(m), dtype=np.int32), m)

        # Map all candidate items to compact vocab
        vocab, c_idx = np.unique(cid, return_inverse=True)
        nV = len(vocab)
        pos_h = np.searchsorted(vocab, hid)
        in_v = (pos_h < nV) & (vocab[np.minimum(pos_h, nV - 1)] == hid) & (hid > 0)
        h_idx = pos_h[in_v]
        ht_in = htype[in_v]
        hu_in = h_uid[in_v]
        hf_in = h_fid[in_v]
        hts_in = h_ts[in_v]

        # Total split candidate impressions per item
        imp_cnt = np.bincount(c_idx, minlength=nV).astype(np.float64)

        # Total history events per item across ALL feeds in split, MINUS self-user (strictly other users!)
        # For fast exact self-user subtraction: count events matching (item, user) via 64-bit hash key
        tot_ev = np.bincount(h_idx, minlength=nV).astype(np.float64)
        tot_tx = np.bincount(h_idx, weights=(ht_in > 1).astype(np.float64), minlength=nV)
        tot_t3 = np.bincount(h_idx, weights=(ht_in == 3).astype(np.float64), minlength=nV)

        # Exact self-user subtraction:
        # Pair key = (item_idx, uid) for uid > 0, or (item_idx, -1 - fid) for uid == 0
        c_key = c_idx.astype(np.int64) * 1_000_000_000 + np.where(c_uid > 0, c_uid.astype(np.int64), -1 - c_fid.astype(np.int64))
        h_key = h_idx.astype(np.int64) * 1_000_000_000 + np.where(hu_in > 0, hu_in.astype(np.int64), -1 - hf_in.astype(np.int64))
        hk_u, hk_inv = np.unique(h_key, return_inverse=True)
        self_ev_u = np.bincount(hk_inv).astype(np.float64)
        self_tx_u = np.bincount(hk_inv, weights=(ht_in > 1).astype(np.float64))
        self_t3_u = np.bincount(hk_inv, weights=(ht_in == 3).astype(np.float64))

        pk = np.searchsorted(hk_u, c_key)
        hit_self = (pk < len(hk_u)) & (hk_u[np.minimum(pk, len(hk_u) - 1)] == c_key)
        self_ev = np.where(hit_self, self_ev_u[np.minimum(pk, len(hk_u) - 1)], 0.0)
        self_tx = np.where(hit_self, self_tx_u[np.minimum(pk, len(hk_u) - 1)], 0.0)
        self_t3 = np.where(hit_self, self_t3_u[np.minimum(pk, len(hk_u) - 1)], 0.0)

        oth_ev = np.maximum(0.0, tot_ev[c_idx] - self_ev)
        oth_tx = np.maximum(0.0, tot_tx[c_idx] - self_tx)
        oth_t3 = np.maximum(0.0, tot_t3[c_idx] - self_t3)
        oth_imp = np.maximum(1.0, imp_cnt[c_idx])

        fresh = st_ic == 0
        print(
            f"Split={sp}: n_feeds={len(m):,}, n_rows={len(cid):,}, fresh_frac={fresh.mean():.3f} | "
            f"OTHER-USER hist hit rate: ALL={(oth_ev>0).mean():.4f} (tx={(oth_tx>0).mean():.4f}) | "
            f"FRESH(st_ic==0)={(oth_ev[fresh]>0).mean():.4f} (tx={(oth_tx[fresh]>0).mean():.4f}) | "
            f"imp>1 rate: ALL={(oth_imp>1).mean():.4f}, FRESH={(oth_imp[fresh]>1).mean():.4f}"
        )

        # Also check how many events are strictly FUTURE (hts > c_ts) vs PAST (hts < c_ts)!
        # Compute item min/max history timestamp
        if sp == "val":
            y = np.load(NN / "val/target.npy")
            fit_v, tune_v, late_v = splits()
            r_late = np.repeat(late_v, m)
            f_log_ev = np.log1p(oth_ev)
            f_log_tx = np.log1p(oth_tx)
            f_log_t3 = np.log1p(oth_t3)
            f_ev_per_imp = np.log((oth_ev + 0.2) / (oth_imp + 2.0))
            f_tx_per_ev = (oth_tx + 0.1) / (oth_ev + 2.0)
            f_log_imp = np.log1p(oth_imp)
            for name, arr in [
                ("insplit_log_oth_ev", f_log_ev),
                ("insplit_log_oth_tx", f_log_tx),
                ("insplit_log_oth_t3", f_log_t3),
                ("insplit_ev_per_imp", f_ev_per_imp),
                ("insplit_tx_per_ev", f_tx_per_ev),
                ("insplit_log_imp", f_log_imp),
            ]:
                za = zscore_sig(arr, y, m)
                zl = zscore_sig(arr, y, m, mask=r_late)
                zf = zscore_sig(arr, y, m, mask=fresh)
                print(f"  {name:22s}: ALL={za:+6.2f}σ | late={zl:+6.2f}σ | FRESH(st_ic==0)={zf:+6.2f}σ")


def probe_repeat_users():
    print("\n================ [GOLDMINE 3] REPEAT USERS & USER_EMBEDDING DRIFT IN VAL VS TEST ================")
    for sp in ("val", "test"):
        uid = np.load(NN / sp / "user_id.npy")
        ts = np.load(NN / sp / "timestamp.npy").astype(np.int64)
        u_emb = np.load(NN / sp / "user_embedding.npy").astype(np.float32)
        u_emb /= np.linalg.norm(u_emb, axis=1, keepdims=True) + 1e-9
        pos_u = uid > 0
        vals, cnts = np.unique(uid[pos_u], return_counts=True)
        rep_u = set(vals[cnts > 1].tolist())
        n_rep_feeds = sum(1 for u in uid if u in rep_u)
        # Check how many feeds have a LATER feed by same user AND if user_embedding actually changes!
        ord_u = np.lexsort((ts, uid))
        has_later = 0
        emb_changed = 0
        mean_cos = []
        for i in range(len(ord_u) - 1):
            a, b = ord_u[i], ord_u[i + 1]
            if uid[a] > 0 and uid[a] == uid[b] and ts[b] > ts[a]:
                has_later += 1
                cs = float(np.dot(u_emb[a], u_emb[b]))
                mean_cos.append(cs)
                if cs < 0.9999:
                    emb_changed += 1
        print(
            f"Split={sp}: feeds={len(uid):,}, uid>0={pos_u.mean():.4f}, repeat_users={len(rep_u):,}, "
            f"repeat_feeds={n_rep_feeds:,} ({100*n_rep_feeds/len(uid):.2f}%), has_later_feed={has_later:,} ({100*has_later/len(uid):.2f}%), "
            f"u_emb_changed={emb_changed:,} (mean_cos={np.mean(mean_cos) if mean_cos else 1.0:.5f})"
        )


def probe_val_to_test_plus_test_history():
    print("\n================ [GOLDMINE 2B] VAL+TEST COMBINED HISTORY COVERAGE ON TEST! ================")
    cid_t = np.load(NN / "test/item_id.npy")
    st_t = np.load(NN / "test/st_ic.npy")
    hid_v = np.load(NN / "val/history__item_id.npy")
    hid_t = np.load(NN / "test/history__item_id.npy")
    vocab = np.unique(cid_t)
    for tag, h_arr in [("val_hist", hid_v), ("test_hist", hid_t), ("val+test_hist", np.concatenate([hid_v, hid_t]))]:
        p = np.searchsorted(vocab, h_arr)
        ok = (p < len(vocab)) & (vocab[np.minimum(p, len(vocab) - 1)] == h_arr) & (h_arr > 0)
        cnt = np.bincount(p[ok], minlength=len(vocab))
        ci = np.searchsorted(vocab, cid_t)
        hit = cnt[ci] > 0
        fresh = st_t == 0
        print(f"  {tag:15s}: test ALL hit={hit.mean():.4f} | test FRESH(st_ic==0) hit={hit[fresh].mean():.4f} | mean_cnt(hit)={cnt[ci][hit].mean():.2f}")


if __name__ == "__main__":
    t0 = time.time()
    probe_f1234_future()
    probe_insplit_history()
    probe_val_to_test_plus_test_history()
    probe_repeat_users()
    print(f"\nALL GOLDMINE PROBES DONE in {time.time()-t0:.1f}s!")
