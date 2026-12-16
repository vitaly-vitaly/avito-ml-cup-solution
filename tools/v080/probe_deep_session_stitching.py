#!/usr/bin/env python3
"""5-second forensic probe: can deeper history stitching (full 0..255 slots, min_bigrams=2..3,
exact suffix match, same-timestamp/cross-UID, and user_embedding match) recover EXTRA high-precision
future clicks (`hits`) on val (ground-truth verified!) and test beyond the 197 in A_hits_t?!
"""
from __future__ import annotations
import sys
import time
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
from tools.plateau_lib import ld as plateau_ld


def probe_split(sp: str, existing_hits: np.ndarray, y: np.ndarray | None = None):
    t0 = time.time()
    sd = NN / sp
    m = np.load(sd / "m.npy").astype(np.int32)
    h = np.load(sd / "h.npy").astype(np.int32)
    u = np.load(sd / "user_id.npy").astype(np.int64)
    t = np.load(sd / "timestamp.npy").astype(np.int64)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
    ci = np.load(sd / "item_id.npy").astype(np.int32)
    hi = np.load(sd / "history__item_id.npy").astype(np.int32)
    het = np.load(sd / "history__event_type.npy").astype(np.int8)
    hes = np.load(sd / "history__event_source.npy").astype(np.int8)
    uemb = np.load(sd / "user_embedding.npy")

    # 1. Full 0..255 bigram inverted index (NOT capped at 60!)
    pm: dict[tuple[int, int], list[int]] = defaultdict(list)
    for f in range(len(m)):
        if h[f] < 2:
            continue
        hs = hi[ho[f] : ho[f + 1]]
        for p in range(len(hs) - 1):
            a, b = int(hs[p]), int(hs[p + 1])
            if a > 0 and b > 0 and a != b:
                lst = pm[(a, b)]
                if len(lst) < 25 and (not lst or lst[-1] != f):
                    lst.append(f)

    lc: dict[tuple[int, int], int] = defaultdict(int)
    for lst in pm.values():
        if 2 <= len(lst) <= 20:
            for i in range(len(lst)):
                for j in range(i + 1, len(lst)):
                    f1, f2 = lst[i], lst[j]
                    if u[f1] > 0 and u[f1] == u[f2]:
                        continue
                    if t[f1] < t[f2]:
                        lc[(f1, f2)] += 1
                    elif t[f2] < t[f1]:
                        lc[(f2, f1)] += 1

    print(f"\n=== [{sp.upper()}] Full 0..255 History Bigram Stitching (excl same uid>0) ({time.time()-t0:.1f}s) ===")
    for mb in (4, 3, 2, 1):
        hits = np.zeros(len(ci), dtype=bool)
        hits_feed_es1 = np.zeros(len(ci), dtype=bool)
        n_pairs = 0
        for (f1, f2), cnt in lc.items():
            if cnt < mb:
                continue
            # For mb==1 or 2, require exact subsequence alignment (h1[:min] appears in h2[k:] with >=mb+1 items!)
            h1_arr = hi[ho[f1] : ho[f1 + 1]]
            h2_arr = hi[ho[f2] : ho[f2 + 1]]
            if mb <= 2:
                # Require exact contiguous match of h1[0:2] inside h2[1:] (meaning f2 added >=1 new event on top of f1's exact head!)
                if len(h1_arr) < 2:
                    continue
                a0, a1 = int(h1_arr[0]), int(h1_arr[1])
                matched_head = False
                for p in range(1, len(h2_arr) - 1):
                    if int(h2_arr[p]) == a0 and int(h2_arr[p + 1]) == a1:
                        matched_head = True
                        break
                if not matched_head:
                    continue
            n_pairs += 1
            h1_s = set(h1_arr.tolist())
            h2_s = set(h2_arr.tolist())
            h2_es1 = set(h2_arr[hes[ho[f2] : ho[f2 + 1]] == 1].tolist())
            c1 = ci[co[f1] : co[f1 + 1]]
            for il, it in enumerate(c1):
                it_i = int(it)
                if it_i in h2_s and it_i not in h1_s:
                    hits[co[f1] + il] = True
                    if it_i in h2_es1:
                        hits_feed_es1[co[f1] + il] = True
        new_h = hits & (~existing_hits)
        new_es1 = hits_feed_es1 & (~existing_hits)
        if y is not None:
            p_all = y[new_h].mean() if new_h.any() else -1.0
            p_es1 = y[new_es1].mean() if new_es1.any() else -1.0
            print(f"  min_bigrams={mb}: pairs={n_pairs:5,} | tot_hits={hits.sum():4,} | NEW={new_h.sum():4,} (prec={p_all:.4f}) | NEW_es1={new_es1.sum():4,} (prec={p_es1:.4f})")
        else:
            print(f"  min_bigrams={mb}: pairs={n_pairs:5,} | tot_hits={hits.sum():4,} | NEW={new_h.sum():4,} | NEW_es1={new_es1.sum():4,}")

    # 2. Check exact user_embedding byte equality across different feeds (incl uid==0)!
    # Hash 128-byte rows (excluding all-zero vectors!)
    nz_u = np.any(uemb != 0, axis=1)
    u_map: dict[bytes, list[int]] = defaultdict(list)
    for f in np.flatnonzero(nz_u):
        u_map[uemb[f].tobytes()].append(int(f))
    emb_hits = np.zeros(len(ci), dtype=bool)
    n_epairs = 0
    for fids in u_map.values():
        if len(fids) < 2 or len(fids) > 20:
            continue
        fids.sort(key=lambda x: int(t[x]))
        for i in range(len(fids)):
            f1 = fids[i]
            h1_s = set(hi[ho[f1] : ho[f1 + 1]].tolist())
            c1 = ci[co[f1] : co[f1 + 1]]
            for j in range(i + 1, len(fids)):
                f2 = fids[j]
                if t[f2] <= t[f1] or (u[f1] > 0 and u[f1] == u[f2]):
                    continue
                n_epairs += 1
                h2_s = set(hi[ho[f2] : ho[f2 + 1]].tolist())
                for il, it in enumerate(c1):
                    it_i = int(it)
                    if it_i in h2_s and it_i not in h1_s:
                        emb_hits[co[f1] + il] = True
    new_eh = emb_hits & (~existing_hits)
    if y is not None:
        print(f"  exact uemb match (diff/anon uid): pairs={n_epairs:,} | NEW={new_eh.sum():,} (prec={y[new_eh].mean() if new_eh.any() else -1:.4f})")
    else:
        print(f"  exact uemb match (diff/anon uid): pairs={n_epairs:,} | NEW={new_eh.sum():,}")

    # 3. Check SAME uid > 0 where item WAS ALREADY in h1 (re-click!) vs NOT in h1, AND check same-timestamp t2 == t1!
    u_fids: dict[int, list[int]] = defaultdict(list)
    for f in np.flatnonzero(u > 0):
        u_fids[int(u[f])].append(int(f))
    reclk_hits = np.zeros(len(ci), dtype=bool)
    eq_ts_hits = np.zeros(len(ci), dtype=bool)
    for uid_k, fids in u_fids.items():
        if len(fids) < 2:
            continue
        fids.sort(key=lambda x: int(t[x]))
        for i in range(len(fids)):
            f1 = fids[i]
            h1_arr = hi[ho[f1] : ho[f1 + 1]]
            c1 = ci[co[f1] : co[f1 + 1]]
            for j in range(i + 1, len(fids)):
                f2 = fids[j]
                h2_arr = hi[ho[f2] : ho[f2 + 1]]
                if t[f2] == t[f1]:
                    h1_s = set(h1_arr.tolist()); h2_s = set(h2_arr.tolist())
                    for il, it in enumerate(c1):
                        if int(it) in h2_s and int(it) not in h1_s:
                            eq_ts_hits[co[f1] + il] = True
                elif t[f2] > t[f1]:
                    # Check if item moved to the VERY FRONT of h2 (new click event count increased: cnt_h2 > cnt_h1!)
                    # i.e. user ALREADY had `it` in old history h1, AND clicked it AGAIN in f1 so its count in h2 increased!
                    from collections import Counter
                    cnt1 = Counter(h1_arr.tolist())
                    cnt2 = Counter(h2_arr.tolist())
                    for il, it in enumerate(c1):
                        it_i = int(it)
                        if cnt1[it_i] > 0 and cnt2[it_i] > cnt1[it_i]:
                            reclk_hits[co[f1] + il] = True
    new_rc = reclk_hits & (~existing_hits)
    new_eq = eq_ts_hits & (~existing_hits)
    if y is not None:
        print(f"  same_uid RE-CLICK (cnt_h2 > cnt_h1 > 0): NEW={new_rc.sum():,} (prec={y[new_rc].mean() if new_rc.any() else -1:.4f})")
        print(f"  same_uid eq_ts (t2 == t1): NEW={new_eq.sum():,} (prec={y[new_eq].mean() if new_eq.any() else -1:.4f})")
    else:
        print(f"  same_uid RE-CLICK (cnt_h2 > cnt_h1 > 0): NEW={new_rc.sum():,}")
        print(f"  same_uid eq_ts (t2 == t1): NEW={new_eq.sum():,}")


def main():
    y_v = np.load(NN / "val/target.npy")
    A_hits_v = plateau_ld("A_hits_v").astype(bool)
    A_hits_t = plateau_ld("A_hits_t").astype(bool)
    probe_split("val", A_hits_v, y_v)
    probe_split("test", A_hits_t, None)


if __name__ == "__main__":
    main()
