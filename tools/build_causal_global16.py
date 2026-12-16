"""Build Strictly Causal 16-Dim Global Collaborative + Item-Baseline + Older-History Matrix (float16)
for ALL 246.7M train rows + val + test into /data/avito_v042/global16/!

Exact STAT_CUTOFFS causal stages (100% zero leakage, 100% parity with st_* and val/test!):
  - Stage 0 (Sep 5..10): all zeros (matches sdays=0)
  - Stage 1 (Sep 11..15, ~1.25M feeds): computed strictly from Sep 5..10
  - Stage 2 (Sep 16..19, ~760k feeds):  computed strictly from Sep 5..15
  - val & test:                         computed strictly from ALL train (Sep 5..19)

Uses 4-shard item_id streaming in C++ OpenMP -> peak RAM only ~14 GB, runs in ~3-4 minutes!
Output size: train_g16.npy (float16, 7.9 GB), val_g16.npy (44 MB), test_g16.npy (93 MB).
"""

import argparse
import ctypes
import json
import time
from pathlib import Path

import numpy as np

from avito.seqrank import STAT_CUTOFFS

NN = Path("artifacts/nn")
DATA = Path("data/competition")
F32 = Path("/data/avito_v042/f32")
OUT = Path("/data/avito_v042/global16")

G16_NAMES = [
    "g_ic_cos_hist", "g_ic_cos_imp", "g_ic_hist_m_imp_sh", "g_ic_within_cat_sh",
    "g_ic_cos_htx", "g_ic_co_hist", "g_ic_co_diff_sh", "g_ic_co_ce",
    "g_it_mf1", "g_it_f1_resid_sh", "g_it_f2_z", "g_it_f5_resid",
    "g_it_f5_mom_last", "g_it_rand_ctr30", "g_up_oldh_max1", "g_up_oldh_exc",
]


def load_emb(sp):
    meta = json.loads((DATA / sp / "item_embeddings/data.meta").read_text())
    return np.memmap(DATA / sp / "item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))


def build_user_oldh_csr(past_feeds, tgt_uids, uid_tr, ts_tr, ho_tr, hiid_tr, heidx_tr, max_per_user=600):
    """Collect most-recent-first unique older train history items for target users present in past_feeds."""
    tgt_u = np.unique(tgt_uids[tgt_uids > 0])
    if len(tgt_u) == 0:
        return 1, np.full(1, -1, np.int32), np.zeros(1, np.int64), np.zeros(0, np.int32), np.zeros(0, np.int32)
    max_u = int(tgt_u.max()) + 1
    u_map = np.full(max_u, -1, np.int32)
    u_map[tgt_u] = np.arange(len(tgt_u), dtype=np.int32)

    pf_u = uid_tr[past_feeds]
    ok = (pf_u > 0) & (pf_u < max_u)
    cand_f = past_feeds[ok]
    ul = u_map[pf_u[ok]]
    hit = ul >= 0
    cand_f, ul = cand_f[hit], ul[hit]
    # Most recent first!
    ord_d = np.argsort(-ts_tr[cand_f])
    cand_f, ul = cand_f[ord_d], ul[ord_d]

    nu = len(tgt_u)
    sets = [set() for _ in range(nu)]
    hi_list = [[] for _ in range(nu)]
    he_list = [[] for _ in range(nu)]
    for fi, u_loc in zip(cand_f, ul):
        s = sets[u_loc]
        if len(s) >= max_per_user:
            continue
        a, b = int(ho_tr[fi]), int(ho_tr[fi + 1])
        hi = np.asarray(hiid_tr[a:b])
        he = np.asarray(heidx_tr[a:b])
        for it, ei in zip(hi, he):
            it_i = int(it)
            if it_i > 0 and ei >= 0 and it_i not in s:
                s.add(it_i)
                hi_list[u_loc].append(it_i)
                he_list[u_loc].append(int(ei))
                if len(s) >= max_per_user:
                    break
    lens = np.array([len(x) for x in hi_list], dtype=np.int64)
    u_ptr = np.r_[0, np.cumsum(lens)]
    u_hiid = np.array([v for sub in hi_list for v in sub], dtype=np.int32)
    u_heidx = np.array([v for sub in he_list for v in sub], dtype=np.int32)
    return max_u, u_map, u_ptr, u_hiid, u_heidx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--n-shards", type=int, default=4)
    args = ap.parse_args()
    nth = args.threads
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "feature_names.json").write_text(json.dumps(G16_NAMES, indent=2))

    lib_h = ctypes.CDLL(str(Path("tools/global_signals_v2.so").resolve()))
    lib_h.build_feed_hdec32.argtypes = [
        ctypes.c_int64, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8), ctypes.c_int,
    ]
    lib = ctypes.CDLL(str(Path("tools/lib_causal_global16.so").resolve()))
    lib.accum_past_stage.argtypes = [
        ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
        ctypes.c_int64, ctypes.POINTER(ctypes.c_int32), ctypes.c_int64,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int64), ctypes.c_int,
    ]
    lib.score_stage_g14.argtypes = [
        ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int8), ctypes.c_int64, ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int,
    ]
    lib.score_stage_oldh.argtypes = [
        ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
        ctypes.c_int64, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float), ctypes.c_int,
    ]

    # Load train arrays (mmap!)
    m_tr = np.ascontiguousarray(np.load(NN / "train/m.npy"), dtype=np.int32)
    h_tr = np.ascontiguousarray(np.load(NN / "train/h.npy"), dtype=np.int32)
    co_tr = np.ascontiguousarray(np.r_[0, np.cumsum(m_tr, dtype=np.int64)], dtype=np.int64)
    ho_tr = np.ascontiguousarray(np.r_[0, np.cumsum(h_tr, dtype=np.int64)], dtype=np.int64)
    ts_tr = np.ascontiguousarray(np.load(NN / "train/timestamp.npy"), dtype=np.int64)
    uid_tr = np.ascontiguousarray(np.load(NN / "train/user_id.npy"), dtype=np.int32)
    is_rand_f = np.ascontiguousarray((np.load("artifacts/random_feeds/train_adv.npy") > 0.5).astype(np.uint8))
    ue_tr = np.load(NN / "train/user_embedding.npy", mmap_mode="r")
    iid_tr = np.load(NN / "train/item_id.npy", mmap_mode="r")
    cat_tr = np.load(NN / "train/category_id.npy", mmap_mode="r")
    eidx_tr = np.load(NN / "train/item_id__embedding_idx.npy", mmap_mode="r")
    y_tr = np.load(NN / "train/target.npy", mmap_mode="r")
    f1_tr = np.load(F32 / "train_f1.npy", mmap_mode="r")
    f2_tr = np.load(F32 / "train_f2.npy", mmap_mode="r")
    f5_tr = np.load(F32 / "train_f5.npy", mmap_mode="r")
    hiid_tr = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
    heidx_tr = np.load(NN / "train/history__item_id__embedding_idx.npy", mmap_mode="r")
    htype_tr = np.load(NN / "train/history__event_type.npy", mmap_mode="r")
    hcat_tr = np.load(NN / "train/history__category_id.npy", mmap_mode="r")
    emb_tr = load_emb("train")
    nf = len(m_tr)

    # Precompute hdec32 for train, val, test (only ~325 MB for train!)
    def make_hdec(h_a, ho_a, he_a, emb_a):
        out_h = np.empty((len(h_a), 128), dtype=np.int8)
        lib_h.build_feed_hdec32(
            len(h_a), h_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ho_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            he_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), emb_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            out_h.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), nth,
        )
        return out_h

    hdec_tr = make_hdec(h_tr, ho_tr, heidx_tr, emb_tr)
    print(f"Built train hdec32 in {time.time()-t0:.1f}s", flush=True)

    # Create output float16 memmap for train on /data (7.9 GB)
    n_tr_rows = int(co_tr[-1])
    train_g16_mm = np.lib.format.open_memmap(OUT / "train_g16.npy", mode="w+", dtype=np.float16, shape=(n_tr_rows, 16))
    train_g16_mm[:] = 0.0

    # Stage masks for train: Stage 1 (C0 <= ts < C1), Stage 2 (ts >= C1)
    c0, c1 = int(STAT_CUTOFFS[0]), int(STAT_CUTOFFS[1])
    f_s0 = np.ascontiguousarray(np.flatnonzero(ts_tr < c0), dtype=np.int64)
    f_s1 = np.ascontiguousarray(np.flatnonzero((ts_tr >= c0) & (ts_tr < c1)), dtype=np.int64)
    f_s01 = np.ascontiguousarray(np.flatnonzero(ts_tr < c1), dtype=np.int64)
    f_s2 = np.ascontiguousarray(np.flatnonzero(ts_tr >= c1), dtype=np.int64)
    f_all = np.ascontiguousarray(np.arange(nf, dtype=np.int64))
    print(f"Stages: S0={len(f_s0):,}, S1={len(f_s1):,}, S2={len(f_s2):,}", flush=True)

    def run_sharded_stage(tag, past_feeds, targets):
        """targets: list of dicts with keys name, feeds, co, ho, uid, ue, hdec, iid, cat, eidx, f1, f2, f5, hiid, heidx, emb, out_arr"""
        ts_st = time.time()
        # Unique target item_ids across all targets in this stage
        u_items = np.unique(np.concatenate([
            t["iid"] if t["full"] else np.concatenate([t["iid"][t["co"][f] : t["co"][f + 1]] for f in t["feeds"]])
            for t in targets
        ]))
        u_items = u_items[u_items > 0]
        max_i = int(u_items.max()) + 1
        print(f"\n=== [{tag}] past_feeds={len(past_feeds):,}, unique_tgt_items={len(u_items):,}, shards={args.n_shards} ===", flush=True)

        # Allocate float32 staging buffer per target (for train, process per-stage contiguous row span!)
        for t in targets:
            t["buf"] = np.zeros((t["n_rows"], 16), dtype=np.float32)

        # Shard u_items into args.n_shards chunks so 128-d accumulators stay <= ~12 GB RAM!
        shards = np.array_split(u_items, args.n_shards)
        for si, sh_items in enumerate(shards):
            nc = len(sh_items)
            c_map = np.full(max_i, -1, np.int32)
            c_map[sh_items] = np.arange(nc, dtype=np.int32)
            u_imp = np.zeros((nc, 128), np.float32)
            u_hist = np.zeros((nc, 128), np.float32)
            u_htx = np.zeros((nc, 128), np.float32)
            co_imp = np.zeros((nc, 128), np.float32)
            co_hist = np.zeros((nc, 128), np.float32)
            cat_uh = np.zeros((64, 128), np.float32)
            c_imp = np.zeros(nc, np.int32)
            c_hist = np.zeros(nc, np.int32)
            c_htx = np.zeros(nc, np.int32)
            c_co_i = np.zeros(nc, np.int32)
            c_co_h = np.zeros(nc, np.int32)
            scal = np.zeros((nc, 7), np.float64)
            last_f5 = np.zeros(nc, np.float32)
            last_ts = np.zeros(nc, np.int64)

            lib.accum_past_stage(
                len(past_feeds), past_feeds.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                co_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), ho_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                ts_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), is_rand_f.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ue_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), hdec_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                iid_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), y_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                f1_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), f2_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                f5_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                hiid_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), htype_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                hcat_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                max_i, c_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), nc,
                u_imp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), u_hist.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                u_htx.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), co_imp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                co_hist.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), cat_uh.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                c_imp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), c_hist.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                c_htx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), c_co_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                c_co_h.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                scal.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), last_f5.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                last_ts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), nth,
            )
            for t in targets:
                lib.score_stage_g14(
                    len(t["feeds_loc"]), t["feeds_loc"].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    t["co_loc"].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    t["ue_loc"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), t["hdec_loc"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    t["iid_loc"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), t["cat_loc"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    t["eidx_loc"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    t["f1_loc"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)), t["f2_loc"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    t["f5_loc"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)), t["emb"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    max_i, c_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    u_imp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), u_hist.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    u_htx.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), co_imp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    co_hist.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), cat_uh.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    c_imp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), c_hist.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    c_htx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), c_co_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    c_co_h.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    scal.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), last_f5.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    t["buf"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)), nth,
                )
            print(f"  [{tag}] shard {si+1}/{args.n_shards} (nc={nc:,}) done in {time.time()-ts_st:.1f}s", flush=True)
            del u_imp, u_hist, u_htx, co_imp, co_hist, c_map

        # Now compute cols 14..15 (older user history beyond 256!) for each target!
        for t in targets:
            t_oh = time.time()
            max_u, u_map, u_ptr, u_hiid, u_heidx = build_user_oldh_csr(
                past_feeds, t["uid_loc"], uid_tr, ts_tr, ho_tr, hiid_tr, heidx_tr, max_per_user=600
            )
            lib.score_stage_oldh(
                len(t["feeds_loc"]), t["feeds_loc"].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                t["co_loc"].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), t["ho_loc"].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                t["uid_loc"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), t["eidx_loc"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                t["hiid_loc"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), t["heidx_loc"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                t["emb"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), emb_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                max_u, u_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), u_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                u_hiid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), u_heidx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                t["buf"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)), nth,
            )
            print(f"  [{tag}] {t['name']} older-hist done in {time.time()-t_oh:.1f}s (nonzero col14={(t['buf'][:,14]!=0).mean():.4f}, col0={(t['buf'][:,0]!=0).mean():.4f})", flush=True)
            t["save"](t["buf"])
            del t["buf"]

    # Helper to wrap a contiguous slice of train feeds (since train is sorted by timestamp? Verify!)
    def make_train_slice_target(name, feeds):
        # Verify whether feeds are contiguous; if not, pack row indices cleanly!
        fa, fb = int(feeds[0]), int(feeds[-1]) + 1
        assert len(feeds) == (fb - fa) and np.all(feeds == np.arange(fa, fb)), "Expected contiguous train timestamp stages!"
        ra, rb = int(co_tr[fa]), int(co_tr[fb])
        ha, hb = int(ho_tr[fa]), int(ho_tr[fb])
        def save_fn(buf):
            train_g16_mm[ra:rb] = np.clip(buf, -10.0, 10.0).astype(np.float16)
        return dict(
            name=name, full=False, feeds=feeds, n_rows=rb - ra,
            feeds_loc=np.arange(fb - fa, dtype=np.int64),
            co_loc=np.ascontiguousarray(co_tr[fa : fb + 1] - ra, dtype=np.int64),
            ho_loc=np.ascontiguousarray(ho_tr[fa : fb + 1] - ha, dtype=np.int64),
            uid_loc=np.ascontiguousarray(uid_tr[fa:fb], dtype=np.int32),
            ue_loc=np.ascontiguousarray(ue_tr[fa:fb], dtype=np.int8),
            hdec_loc=np.ascontiguousarray(hdec_tr[fa:fb], dtype=np.int8),
            iid_loc=np.ascontiguousarray(iid_tr[ra:rb], dtype=np.int32),
            cat_loc=np.ascontiguousarray(cat_tr[ra:rb], dtype=np.int8),
            eidx_loc=np.ascontiguousarray(eidx_tr[ra:rb], dtype=np.int32),
            f1_loc=np.ascontiguousarray(f1_tr[ra:rb], dtype=np.float32),
            f2_loc=np.ascontiguousarray(f2_tr[ra:rb], dtype=np.float32),
            f5_loc=np.ascontiguousarray(f5_tr[ra:rb], dtype=np.float32),
            hiid_loc=np.ascontiguousarray(hiid_tr[ha:hb], dtype=np.int32),
            heidx_loc=np.ascontiguousarray(heidx_tr[ha:hb], dtype=np.int32),
            iid=iid_tr, co=co_tr, emb=emb_tr, save=save_fn,
        )

    def make_split_target(sp):
        m = np.ascontiguousarray(np.load(NN / sp / "m.npy"), dtype=np.int32)
        h = np.ascontiguousarray(np.load(NN / sp / "h.npy"), dtype=np.int32)
        co = np.ascontiguousarray(np.r_[0, np.cumsum(m, dtype=np.int64)], dtype=np.int64)
        ho = np.ascontiguousarray(np.r_[0, np.cumsum(h, dtype=np.int64)], dtype=np.int64)
        heidx = np.ascontiguousarray(np.load(NN / sp / "history__item_id__embedding_idx.npy"), dtype=np.int32)
        emb = load_emb(sp)
        hdec = make_hdec(h, ho, heidx, emb)
        iid = np.ascontiguousarray(np.load(NN / sp / "item_id.npy"), dtype=np.int32)
        def save_fn(buf):
            np.save(OUT / f"{sp}_g16.npy", np.clip(buf, -10.0, 10.0).astype(np.float16))
        return dict(
            name=sp, full=True, feeds=np.arange(len(m), dtype=np.int64), n_rows=int(co[-1]),
            feeds_loc=np.arange(len(m), dtype=np.int64), co_loc=co, ho_loc=ho,
            uid_loc=np.ascontiguousarray(np.load(NN / sp / "user_id.npy"), dtype=np.int32),
            ue_loc=np.ascontiguousarray(np.load(NN / sp / "user_embedding.npy"), dtype=np.int8),
            hdec_loc=hdec, iid_loc=iid,
            cat_loc=np.ascontiguousarray(np.load(NN / sp / "category_id.npy"), dtype=np.int8),
            eidx_loc=np.ascontiguousarray(np.load(NN / sp / "item_id__embedding_idx.npy"), dtype=np.int32),
            f1_loc=np.ascontiguousarray(np.load(F32 / f"{sp}_f1.npy"), dtype=np.float32),
            f2_loc=np.ascontiguousarray(np.load(F32 / f"{sp}_f2.npy"), dtype=np.float32),
            f5_loc=np.ascontiguousarray(np.load(F32 / f"{sp}_f5.npy"), dtype=np.float32),
            hiid_loc=np.ascontiguousarray(np.load(NN / sp / "history__item_id.npy"), dtype=np.int32),
            heidx_loc=heidx, iid=iid, co=co, emb=emb, save=save_fn,
        )

    # Check if train is sorted by timestamp; if not, handle arbitrary feed lists via compact gather!
    def make_train_any_target(name, feeds):
        if len(feeds) > 0 and len(feeds) == (int(feeds[-1]) - int(feeds[0]) + 1) and np.all(feeds == np.arange(feeds[0], feeds[-1] + 1)):
            return make_train_slice_target(name, feeds)
        # Non-contiguous fallback: gather compactly and scatter back on save!
        rows_c = np.concatenate([np.arange(co_tr[f], co_tr[f + 1], dtype=np.int64) for f in feeds])
        rows_h = np.concatenate([np.arange(ho_tr[f], ho_tr[f + 1], dtype=np.int64) for f in feeds])
        co_l = np.ascontiguousarray(np.r_[0, np.cumsum(m_tr[feeds], dtype=np.int64)], dtype=np.int64)
        ho_l = np.ascontiguousarray(np.r_[0, np.cumsum(h_tr[feeds], dtype=np.int64)], dtype=np.int64)
        def save_fn(buf):
            train_g16_mm[rows_c] = np.clip(buf, -10.0, 10.0).astype(np.float16)
        return dict(
            name=name, full=False, feeds=feeds, n_rows=len(rows_c),
            feeds_loc=np.arange(len(feeds), dtype=np.int64), co_loc=co_l, ho_loc=ho_l,
            uid_loc=np.ascontiguousarray(uid_tr[feeds], dtype=np.int32),
            ue_loc=np.ascontiguousarray(ue_tr[feeds], dtype=np.int8),
            hdec_loc=np.ascontiguousarray(hdec_tr[feeds], dtype=np.int8),
            iid_loc=np.ascontiguousarray(iid_tr[rows_c], dtype=np.int32),
            cat_loc=np.ascontiguousarray(cat_tr[rows_c], dtype=np.int8),
            eidx_loc=np.ascontiguousarray(eidx_tr[rows_c], dtype=np.int32),
            f1_loc=np.ascontiguousarray(f1_tr[rows_c], dtype=np.float32),
            f2_loc=np.ascontiguousarray(f2_tr[rows_c], dtype=np.float32),
            f5_loc=np.ascontiguousarray(f5_tr[rows_c], dtype=np.float32),
            hiid_loc=np.ascontiguousarray(hiid_tr[rows_h], dtype=np.int32),
            heidx_loc=np.ascontiguousarray(heidx_tr[rows_h], dtype=np.int32),
            iid=iid_tr, co=co_tr, emb=emb_tr, save=save_fn,
        )

    run_sharded_stage("STAGE1_S0->S1", f_s0, [make_train_any_target("train_S1", f_s1)])
    run_sharded_stage("STAGE2_S01->S2", f_s01, [make_train_any_target("train_S2", f_s2)])
    run_sharded_stage("STAGE3_ALL->VT", f_all, [make_split_target("val"), make_split_target("test")])
    train_g16_mm.flush()
    print(f"\nALL CAUSAL GLOBAL-16 MATRICES COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
