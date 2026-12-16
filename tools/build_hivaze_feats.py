"""Build all leak-free hivaze-inspired feature packs directly from artifacts/nn + f32 using OpenMP C++.

Outputs under --out-dir (default /workspace/avito/hivaze_feats):
  <split>/ctx21.npy      float16 [N_cand, 21] (10 ctx_nd_* + centrality + 6 ctx_hn_* + 4 ctx_hs_*)
  <split>/xp_imp_c50.npy float16 [N_cand]     (causal expanding-day log1p(min(train_imp, 50)))
  <split>/luo5.npy       float16 [N_cand, 5]  (it_hist_all_luo, it_hist_et1..4_luo)
  <split>/covis3.npy     float16 [N_cand, 3]  (seq_cv_invd20, seq_cv_pop, seq_cv_norm)
  val/luo11.npy, test/luo11.npy               float32 [N_cand, 11] (all + et1..10 for finetune extras)
  val/hmatch3.npy, test/hmatch3.npy           float32 [N_cand, 3]  (seq_max_all, seq_top3, seq_argmax_hpos)
  train/gap_share.npy                         float32 [N_feeds]    (position hole share)
  meta.json                                   feature names & build stats
"""

from __future__ import annotations

import argparse
import ctypes as C
import json
import subprocess
import time
from pathlib import Path

import numpy as np

CTX21_NAMES = [
    "ctx_nd_max", "ctx_nd_top5u", "ctx_nd_top5h", "ctx_nd_knn_u", "ctx_nd_knn_h", "ctx_nd_knn_f1",
    "ctx_nd_ucent", "ctx_nd_hcent", "ctx_nd_knn_u_dev", "ctx_nd_knn_h_dev", "centrality",
    "ctx_hn_top1w", "ctx_hn_rrw", "ctx_hn_bestrk", "ctx_hn_margin", "ctx_hn_soft05", "ctx_hn_e1_rrw",
    "ctx_hs_t10", "ctx_hs_k128", "ctx_hs_e1", "ctx_hs_mutual",
]
COVIS3_NAMES = ["seq_cv_invd20", "seq_cv_pop", "seq_cv_norm"]
LUO5_NAMES = ["it_hist_all_luo", "it_hist_et1_luo", "it_hist_et2_luo", "it_hist_et3_luo", "it_hist_et4_luo"]
MOSCOW_OFFSET = 10800


def compile_and_load_lib() -> C.CDLL:
    src = Path(__file__).parent / "hivaze_feats.cpp"
    so = Path(__file__).parent / "lib_hivaze_feats.so"
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        cmd = ["g++", "-O3", "-fopenmp", "-march=native", "-shared", "-fPIC", str(src), "-o", str(so)]
        print("Compiling:", " ".join(cmd), flush=True)
        subprocess.check_call(cmd)
    lib = C.CDLL(str(so))
    I64P = C.POINTER(C.c_int64)
    I32P = C.POINTER(C.c_int32)
    I16P = C.POINTER(C.c_int16)
    I8P = C.POINTER(C.c_int8)
    U8P = C.POINTER(C.c_uint8)
    F32P = C.POINTER(C.c_float)

    lib.build_feed_context_21.argtypes = [
        C.c_int64, I64P, I32P, I64P, I32P, I32P, I32P, I8P, I8P, I8P, F32P, F32P, C.c_int
    ]
    lib.build_history_matches_3.argtypes = [
        C.c_int64, I64P, I32P, I64P, I32P, I32P, I32P, I8P, F32P, C.c_int
    ]
    lib.query_covisitation.argtypes = [
        C.c_int64, I64P, I64P, I32P, I64P, I32P, I32P, I32P, I32P, I32P,
        I32P, I64P, I32P, I32P, I32P, U8P,
        C.c_int64, I32P, I64P, I64P, I32P, I16P, F32P, C.c_int,
    ]
    lib.compute_luo_counts.argtypes = [
        C.c_int64, I64P, I32P, I32P, I32P, I32P, C.c_int64, I32P,
        C.c_int64, I32P, I32P, I32P, I8P, C.c_int, F32P, C.c_int,
    ]
    lib.compute_gap_share.argtypes = [C.c_int64, I64P, I32P, I16P, F32P, C.c_int]
    return lib


def p_i64(a): return a.ctypes.data_as(C.POINTER(C.c_int64))
def p_i32(a): return a.ctypes.data_as(C.POINTER(C.c_int32))
def p_i16(a): return a.ctypes.data_as(C.POINTER(C.c_int16))
def p_i8(a): return a.ctypes.data_as(C.POINTER(C.c_int8))
def p_u8(a): return a.ctypes.data_as(C.POINTER(C.c_uint8))
def p_f32(a): return a.ctypes.data_as(C.POINTER(C.c_float))


def load_emb(data_dir: Path, split: str) -> np.ndarray:
    meta = json.loads((data_dir / split / "item_embeddings/data.meta").read_text())
    p = data_dir / split / "item_embeddings/data.memmap"
    # Sequential read into RAM (9.8GB for train) avoids slow random 4KB mmap page faults on cloud PD;
    # paired with chunked out_c (2.6GB), peak RAM stays ~19GB (fits 47GB TPU VM cleanly).
    return np.fromfile(p, dtype=np.int8).reshape(tuple(meta["shape"]))


def moscow_day(ts: np.ndarray) -> np.ndarray:
    return (ts.astype(np.int64) + MOSCOW_OFFSET) // 86400


def build_ctx_and_hmatch(lib, nn_dir: Path, data_dir: Path, f32_dir: Path | None, out_dir: Path, splits, threads: int):
    for sp in splits:
        t0 = time.time()
        sd = nn_dir / sp
        od = out_dir / sp
        od.mkdir(parents=True, exist_ok=True)
        out_p = od / "ctx21.npy"
        hm_p = od / "hmatch3.npy"
        if out_p.exists() and (sp == "train" or hm_p.exists()):
            print(f"[ctx21] {sp} already exists, skipping", flush=True)
            continue
        m = np.ascontiguousarray(np.load(sd / "m.npy"), dtype=np.int32)
        h = np.ascontiguousarray(np.load(sd / "h.npy"), dtype=np.int32)
        co = np.ascontiguousarray(np.r_[0, np.cumsum(m, dtype=np.int64)[:-1]], dtype=np.int64)
        ho = np.ascontiguousarray(np.r_[0, np.cumsum(h, dtype=np.int64)[:-1]], dtype=np.int64)
        n_cand_tot = int(m.sum())
        cand_emb = np.ascontiguousarray(np.load(sd / "item_id__embedding_idx.npy"), dtype=np.int32)
        hist_emb = np.ascontiguousarray(np.load(sd / "history__item_id__embedding_idx.npy"), dtype=np.int32)
        hist_et = np.ascontiguousarray(np.load(sd / "history__event_type.npy"), dtype=np.int8)
        user_emb = np.ascontiguousarray(np.load(sd / "user_embedding.npy"), dtype=np.int8)
        if f32_dir is not None and (f32_dir / f"{sp}_f1.npy").exists():
            f1 = np.ascontiguousarray(np.load(f32_dir / f"{sp}_f1.npy"), dtype=np.float32)
        else:
            f1 = np.ascontiguousarray(np.load(sd / "f1.npy"), dtype=np.float32)
        table = load_emb(data_dir, sp)

        if sp == "train":
            # Stream in 400k-feed chunks directly to fp16 memmap -> peak RAM drops 20.7GB -> 2.6GB (fits 47GB TPU VM cleanly!)
            out_mm = np.lib.format.open_memmap(out_p, mode="w+", dtype=np.float16, shape=(n_cand_tot, 21))
            chunk_f = 400_000
            nd0_sum, hn12_sum, hs20_sum, nan_cnt = 0.0, 0.0, 0.0, 0
            for f0 in range(0, len(m), chunk_f):
                f_end = min(len(m), f0 + chunk_f)
                c0 = int(co[f0])
                c1 = int(co[f_end]) if f_end < len(m) else n_cand_tot
                h0 = int(ho[f0])
                h1 = int(ho[f_end]) if f_end < len(m) else len(hist_emb)
                mc = np.ascontiguousarray(m[f0:f_end], dtype=np.int32)
                hc = np.ascontiguousarray(h[f0:f_end], dtype=np.int32)
                coc = np.ascontiguousarray(co[f0:f_end] - c0, dtype=np.int64)
                hoc = np.ascontiguousarray(ho[f0:f_end] - h0, dtype=np.int64)
                out_c = np.empty((c1 - c0, 21), dtype=np.float32)
                lib.build_feed_context_21(
                    len(mc), p_i64(coc), p_i32(mc), p_i64(hoc), p_i32(hc),
                    p_i32(np.ascontiguousarray(cand_emb[c0:c1])),
                    p_i32(np.ascontiguousarray(hist_emb[h0:h1])),
                    p_i8(np.ascontiguousarray(hist_et[h0:h1])),
                    p_i8(np.ascontiguousarray(user_emb[f0:f_end])),
                    p_i8(table),
                    p_f32(np.ascontiguousarray(f1[c0:c1])),
                    p_f32(out_c), threads,
                )
                out_mm[c0:c1] = out_c.astype(np.float16)
                nd0_sum += float(np.nansum(out_c[:, 0]))
                hn12_sum += float(np.nansum(out_c[:, 12]))
                hs20_sum += float(np.nansum(out_c[:, 20]))
                nan_cnt += int(np.isnan(out_c[:, 0]).sum())
                del out_c
                print(f"  [ctx21 train chunk {f_end:,}/{len(m):,}] {time.time()-t0:.1f}s", flush=True)
            out_mm.flush()
            del out_mm
            print(
                f"[ctx21] {sp}: {len(m):,} feeds, {n_cand_tot:,} rows in {time.time()-t0:.1f}s "
                f"| nd_max mean={nd0_sum/max(n_cand_tot-nan_cnt,1):.4f} hn_rrw={hn12_sum/max(n_cand_tot-nan_cnt,1):.4f} "
                f"hs_mut={hs20_sum/max(n_cand_tot-nan_cnt,1):.4f} nan={100*nan_cnt/n_cand_tot:.2f}%",
                flush=True,
            )
            del table
            continue

        out21 = np.empty((n_cand_tot, 21), dtype=np.float32)
        lib.build_feed_context_21(
            len(m), p_i64(co), p_i32(m), p_i64(ho), p_i32(h),
            p_i32(cand_emb), p_i32(hist_emb), p_i8(hist_et), p_i8(user_emb), p_i8(table), p_f32(f1),
            p_f32(out21), threads,
        )
        np.save(out_p, out21.astype(np.float16))
        if sp != "train":
            np.save(od / "ctx21_f32.npy", out21)
            hm3 = np.empty((n_cand_tot, 3), dtype=np.float32)
            lib.build_history_matches_3(
                len(m), p_i64(co), p_i32(m), p_i64(ho), p_i32(h),
                p_i32(cand_emb), p_i32(hist_emb), p_i8(table), p_f32(hm3), threads,
            )
            np.save(hm_p, hm3)
        nan_frac = float(np.isnan(out21[:, 0]).mean())
        print(
            f"[ctx21] {sp}: {len(m):,} feeds, {n_cand_tot:,} rows in {time.time()-t0:.1f}s "
            f"| nd_max mean={np.nanmean(out21[:,0]):.4f} hn_rrw={np.nanmean(out21[:,12]):.4f} "
            f"hs_mut={np.nanmean(out21[:,20]):.4f} nan={100*nan_frac:.2f}%",
            flush=True,
        )
        del table, out21


def build_xp_imp_c50(nn_dir: Path, out_dir: Path):
    if all((out_dir / sp / "xp_imp_c50.npy").exists() for sp in ("train", "val", "test")):
        print("[xp_imp_c50] all splits exist, skipping", flush=True)
        return
    t0 = time.time()
    m_tr = np.load(nn_dir / "train/m.npy")
    ts_tr = np.load(nn_dir / "train/timestamp.npy")
    day_tr = np.repeat(moscow_day(ts_tr), m_tr)
    item_tr = np.load(nn_dir / "train/item_id.npy").astype(np.int64)
    n_items = int(max(
        item_tr.max(),
        np.load(nn_dir / "val/item_id.npy").max(),
        np.load(nn_dir / "test/item_id.npy").max(),
    )) + 1

    running = np.zeros(n_items, dtype=np.int32)
    before = np.empty(len(item_tr), dtype=np.float32)
    order = np.argsort(day_tr, kind="stable")
    days = np.unique(day_tr)
    bounds = np.r_[np.searchsorted(day_tr[order], days), len(order)]
    for i in range(len(days)):
        rows = order[bounds[i]:bounds[i + 1]]
        its = item_tr[rows]
        before[rows] = running[its]
        np.add.at(running, its, 1)

    for sp in ("train", "val", "test"):
        (out_dir / sp).mkdir(parents=True, exist_ok=True)
        if sp == "train":
            arr = np.log1p(np.minimum(before, 50.0)).astype(np.float16)
        else:
            q = np.load(nn_dir / f"{sp}/item_id.npy").astype(np.int64)
            arr = np.log1p(np.minimum(running[q].astype(np.float32), 50.0)).astype(np.float16)
        np.save(out_dir / sp / "xp_imp_c50.npy", arr)
        print(f"[xp_imp_c50] {sp}: mean={float(arr.astype(np.float32).mean()):.4f} nonzero={100*(arr>0).mean():.2f}%", flush=True)
    print(f"[xp_imp_c50] done in {time.time()-t0:.1f}s", flush=True)


def build_luo(lib, nn_dir: Path, out_dir: Path, threads: int):
    if all((out_dir / sp / "luo5.npy").exists() for sp in ("train", "val", "test")) and (out_dir / "val/luo11.npy").exists():
        print("[luo] all splits exist, skipping", flush=True)
        return
    t0 = time.time()
    splits = ("train", "val", "test")
    # 1. Global item counts & multi-feed users
    max_item = 0
    max_user = 0
    for sp in splits:
        max_item = max(max_item, int(np.load(nn_dir / f"{sp}/item_id.npy", mmap_mode="r").max()),
                       int(np.load(nn_dir / f"{sp}/history__item_id.npy", mmap_mode="r").max()))
        max_user = max(max_user, int(np.load(nn_dir / f"{sp}/user_id.npy", mmap_mode="r").max()))
    n_items = max_item + 1
    user_fcount = np.zeros(max_user + 1, dtype=np.int32)
    global_cnt = np.zeros((11, n_items), dtype=np.int32)
    for sp in splits:
        u = np.load(nn_dir / f"{sp}/user_id.npy")
        np.add.at(user_fcount, u[u > 0], 1)
        hi = np.load(nn_dir / f"{sp}/history__item_id.npy")
        het = np.load(nn_dir / f"{sp}/history__event_type.npy")
        global_cnt[0] += np.bincount(hi, minlength=n_items).astype(np.int32)
        for et in range(1, 11):
            global_cnt[et] += np.bincount(hi[het == et], minlength=n_items).astype(np.int32)
    multi_mask = user_fcount >= 2
    print(f"[luo] global_cnt built ({n_items:,} items, {int(multi_mask.sum()):,} multi-feed users) in {time.time()-t0:.1f}s", flush=True)

    # 2. Collect history rows of multi-feed users across all 3 splits
    ru_l, ri_l, rt_l, re_l = [], [], [], []
    for sp in splits:
        sd = nn_dir / sp
        u = np.load(sd / "user_id.npy")
        ts = np.load(sd / "timestamp.npy")
        h = np.load(sd / "h.npy")
        f_keep = (u > 0) & multi_mask[np.maximum(u, 0)] & (h > 0)
        if not f_keep.any():
            continue
        r_keep = np.repeat(f_keep, h)
        ru_l.append(np.repeat(u[f_keep], h[f_keep]).astype(np.int32))
        rt_l.append(np.repeat(ts[f_keep], h[f_keep]).astype(np.int32))
        ri_l.append(np.load(sd / "history__item_id.npy")[r_keep].astype(np.int32))
        re_l.append(np.load(sd / "history__event_type.npy")[r_keep].astype(np.int8))
    rec_u = np.ascontiguousarray(np.concatenate(ru_l), dtype=np.int32)
    rec_i = np.ascontiguousarray(np.concatenate(ri_l), dtype=np.int32)
    rec_t = np.ascontiguousarray(np.concatenate(rt_l), dtype=np.int32)
    rec_e = np.ascontiguousarray(np.concatenate(re_l), dtype=np.int8)
    print(f"[luo] collected {len(rec_u):,} multi-user history events in {time.time()-t0:.1f}s", flush=True)

    global_cnt = np.ascontiguousarray(global_cnt, dtype=np.int32)
    for sp in splits:
        t1 = time.time()
        sd = nn_dir / sp
        od = out_dir / sp
        od.mkdir(parents=True, exist_ok=True)
        m = np.ascontiguousarray(np.load(sd / "m.npy"), dtype=np.int32)
        co = np.ascontiguousarray(np.r_[0, np.cumsum(m, dtype=np.int64)[:-1]], dtype=np.int64)
        u = np.ascontiguousarray(np.load(sd / "user_id.npy"), dtype=np.int32)
        ts = np.ascontiguousarray(np.load(sd / "timestamp.npy"), dtype=np.int32)
        ci = np.ascontiguousarray(np.load(sd / "item_id.npy"), dtype=np.int32)
        ncols = 5 if sp == "train" else 11
        out = np.empty((len(ci), ncols), dtype=np.float32)
        lib.compute_luo_counts(
            len(m), p_i64(co), p_i32(m), p_i32(u), p_i32(ts), p_i32(ci), n_items, p_i32(global_cnt),
            len(rec_u), p_i32(rec_u), p_i32(rec_i), p_i32(rec_t), p_i8(rec_e),
            ncols, p_f32(out), threads,
        )
        np.save(od / "luo5.npy", np.log1p(np.maximum(out[:, :5], 0.0)).astype(np.float16))
        if sp != "train":
            np.save(od / "luo11.npy", out)
        print(f"[luo] {sp}: {len(ci):,} rows in {time.time()-t1:.1f}s | all_luo mean={out[:,0].mean():.3f} >0={100*(out[:,0]>0).mean():.2f}%", flush=True)


def _select_latest_train_sources(u: np.ndarray, ts: np.ndarray, h: np.ndarray, before_day: int | None) -> np.ndarray:
    day = moscow_day(ts)
    ok = h > 0
    if before_day is not None:
        ok &= (day < before_day)
    anon = np.flatnonzero(ok & (u == 0))
    kn = np.flatnonzero(ok & (u > 0))
    if len(kn) == 0:
        return np.sort(anon).astype(np.int64)
    # Sort known by (user, ts, fidx) and keep last per user
    order = np.lexsort((kn, ts[kn], u[kn]))
    kn_s = kn[order]
    u_s = u[kn_s]
    is_last = np.r_[u_s[:-1] != u_s[1:], True]
    latest = kn_s[is_last]
    return np.sort(np.concatenate([latest, anon])).astype(np.int64)


def _build_seq_index(parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]]):
    # Each part: (sel, ho, h, hi, u, ts, only_before)
    items_l, lens_l, u_l, t_l, ob_l = [], [], [], [], []
    for sel, ho, h, hi, u, ts, ob in parts:
        if len(sel) == 0:
            continue
        hl = h[sel].astype(np.int32)
        keep = hl > 0
        sel = sel[keep]
        hl = hl[keep]
        if len(sel) == 0:
            continue
        starts = ho[sel]
        # Gather history items cleanly via flat index
        tot = int(hl.sum())
        cum = np.r_[0, np.cumsum(hl[:-1], dtype=np.int64)]
        idx = np.repeat(starts - cum, hl) + np.arange(tot, dtype=np.int64)
        items_l.append(hi[idx].astype(np.int32))
        lens_l.append(hl)
        u_l.append(u[sel].astype(np.int32))
        t_l.append(ts[sel].astype(np.int32))
        ob_l.append(np.full(len(sel), 1 if ob else 0, dtype=np.uint8))

    seq_items = np.ascontiguousarray(np.concatenate(items_l), dtype=np.int32)
    seq_lens = np.ascontiguousarray(np.concatenate(lens_l), dtype=np.int32)
    seq_starts = np.ascontiguousarray(np.r_[0, np.cumsum(seq_lens[:-1], dtype=np.int64)], dtype=np.int64)
    seq_users = np.ascontiguousarray(np.concatenate(u_l), dtype=np.int32)
    seq_times = np.ascontiguousarray(np.concatenate(t_l), dtype=np.int32)
    seq_ob = np.ascontiguousarray(np.concatenate(ob_l), dtype=np.uint8)

    seq_id = np.repeat(np.arange(len(seq_lens), dtype=np.int32), seq_lens)
    pos_id = (np.arange(len(seq_items), dtype=np.int64) - np.repeat(seq_starts, seq_lens)).astype(np.int16)
    order = np.argsort(seq_items, kind="stable")
    sorted_items = seq_items[order]
    item_ids, first_occ, count_occ = np.unique(sorted_items, return_index=True, return_counts=True)
    return (
        seq_items, seq_starts, seq_lens, seq_users, seq_times, seq_ob,
        np.ascontiguousarray(item_ids, dtype=np.int32),
        np.ascontiguousarray(first_occ, dtype=np.int64),
        np.ascontiguousarray(count_occ, dtype=np.int64),
        np.ascontiguousarray(seq_id[order], dtype=np.int32),
        np.ascontiguousarray(pos_id[order], dtype=np.int16),
    )


def build_covis(lib, nn_dir: Path, out_dir: Path, threads: int):
    if all((out_dir / sp / "covis3.npy").exists() for sp in ("train", "val", "test")):
        print("[covis3] all splits exist, skipping", flush=True)
        return
    t0 = time.time()
    # Load split arrays once
    data = {}
    for sp in ("train", "val", "test"):
        sd = nn_dir / sp
        m = np.ascontiguousarray(np.load(sd / "m.npy"), dtype=np.int32)
        h = np.ascontiguousarray(np.load(sd / "h.npy"), dtype=np.int32)
        co = np.ascontiguousarray(np.r_[0, np.cumsum(m, dtype=np.int64)[:-1]], dtype=np.int64)
        ho = np.ascontiguousarray(np.r_[0, np.cumsum(h, dtype=np.int64)[:-1]], dtype=np.int64)
        data[sp] = dict(
            m=m, h=h, co=co, ho=ho,
            u=np.ascontiguousarray(np.load(sd / "user_id.npy"), dtype=np.int32),
            ts=np.ascontiguousarray(np.load(sd / "timestamp.npy"), dtype=np.int32),
            ci=np.ascontiguousarray(np.load(sd / "item_id.npy"), dtype=np.int32),
            hi=np.ascontiguousarray(np.load(sd / "history__item_id.npy"), dtype=np.int32),
        )

    # 1. Val & Test (single index: all latest train + strictly-earlier val/test)
    if not ((out_dir / "val/covis3.npy").exists() and (out_dir / "test/covis3.npy").exists()):
        t1 = time.time()
        tr = data["train"]
        tr_src = _select_latest_train_sources(tr["u"], tr["ts"], tr["h"], before_day=None)
        parts = [
            (tr_src, tr["ho"], tr["h"], tr["hi"], tr["u"], tr["ts"], False),
            (np.arange(len(data["val"]["m"]), dtype=np.int64), data["val"]["ho"], data["val"]["h"], data["val"]["hi"], data["val"]["u"], data["val"]["ts"], True),
            (np.arange(len(data["test"]["m"]), dtype=np.int64), data["test"]["ho"], data["test"]["h"], data["test"]["hi"], data["test"]["u"], data["test"]["ts"], True),
        ]
        idx = _build_seq_index(parts)
        for sp in ("val", "test"):
            d = data[sp]
            sel = np.arange(len(d["m"]), dtype=np.int64)
            out = np.zeros((len(d["ci"]), 3), dtype=np.float32)
            lib.query_covisitation(
                len(sel), p_i64(sel), p_i64(d["co"]), p_i32(d["m"]), p_i64(d["ho"]), p_i32(d["h"]),
                p_i32(d["u"]), p_i32(d["ts"]), p_i32(d["ci"]), p_i32(d["hi"]),
                p_i32(idx[0]), p_i64(idx[1]), p_i32(idx[2]), p_i32(idx[3]), p_i32(idx[4]), p_u8(idx[5]),
                len(idx[6]), p_i32(idx[6]), p_i64(idx[7]), p_i64(idx[8]), p_i32(idx[9]), p_i16(idx[10]),
                p_f32(out), threads,
            )
            (out_dir / sp).mkdir(parents=True, exist_ok=True)
            np.save(out_dir / sp / "covis3_f32.npy", out)
            np.save(out_dir / sp / "covis3.npy", np.log1p(np.maximum(out, 0.0)).astype(np.float16))
            print(f"[covis3] {sp}: invd20>0={100*(out[:,0]>0).mean():.2f}% pop>0={100*(out[:,1]>0).mean():.2f}% in {time.time()-t1:.1f}s", flush=True)
        del idx

    # 2. Train (strictly causal expanding Moscow days)
    if not (out_dir / "train/covis3.npy").exists():
        tr = data["train"]
        day = moscow_day(tr["ts"])
        udays, cnts = np.unique(day, return_counts=True)
        full_days = udays[cnts > 1000]
        slot = np.searchsorted(full_days, day, side="right") - 1
        out_tr = np.zeros((len(tr["ci"]), 3), dtype=np.float32)
        for i, d_val in enumerate(full_days):
            sel = np.ascontiguousarray(np.flatnonzero(slot == i), dtype=np.int64)
            src = _select_latest_train_sources(tr["u"], tr["ts"], tr["h"], before_day=int(d_val))
            if len(src) == 0 or len(sel) == 0:
                continue
            td = time.time()
            idx = _build_seq_index([(src, tr["ho"], tr["h"], tr["hi"], tr["u"], tr["ts"], False)])
            lib.query_covisitation(
                len(sel), p_i64(sel), p_i64(tr["co"]), p_i32(tr["m"]), p_i64(tr["ho"]), p_i32(tr["h"]),
                p_i32(tr["u"]), p_i32(tr["ts"]), p_i32(tr["ci"]), p_i32(tr["hi"]),
                p_i32(idx[0]), p_i64(idx[1]), p_i32(idx[2]), p_i32(idx[3]), p_i32(idx[4]), p_u8(idx[5]),
                len(idx[6]), p_i32(idx[6]), p_i64(idx[7]), p_i64(idx[8]), p_i32(idx[9]), p_i16(idx[10]),
                p_f32(out_tr), threads,
            )
            print(f"[covis3] train day {int(d_val)} ({i+1}/{len(full_days)}): {len(sel):,} feeds vs {len(src):,} seqs in {time.time()-td:.1f}s", flush=True)
            del idx
        (out_dir / "train").mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "train/covis3.npy", np.log1p(np.maximum(out_tr, 0.0)).astype(np.float16))
        print(f"[covis3] train DONE in {time.time()-t0:.1f}s | invd20>0={100*(out_tr[:,0]>0).mean():.2f}%", flush=True)


def build_gap_share(lib, nn_dir: Path, out_dir: Path, threads: int):
    out_p = out_dir / "train/gap_share.npy"
    if out_p.exists():
        return
    m = np.ascontiguousarray(np.load(nn_dir / "train/m.npy"), dtype=np.int32)
    co = np.ascontiguousarray(np.r_[0, np.cumsum(m, dtype=np.int64)[:-1]], dtype=np.int64)
    pos = np.ascontiguousarray(np.load(nn_dir / "train/pos.npy"), dtype=np.int16)
    gs = np.empty(len(m), dtype=np.float32)
    lib.compute_gap_share(len(m), p_i64(co), p_i32(m), p_i16(pos), p_f32(gs), threads)
    (out_dir / "train").mkdir(parents=True, exist_ok=True)
    np.save(out_p, gs)
    print(f"[gap_share] train: mean={gs.mean():.4f} med={np.median(gs):.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nn-dir", type=Path, default=Path("artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/competition"))
    ap.add_argument("--f32-dir", type=Path, default=Path("/workspace/avito/f32"))
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/avito/hivaze_feats"))
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--only", default="all", help="comma list of: ctx,xp,luo,covis,gap or all")
    ap.add_argument("--splits", default="val,test,train", help="comma list of splits for ctx")
    a = ap.parse_args()

    t0 = time.time()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    f32 = a.f32_dir if a.f32_dir.exists() else None
    lib = compile_and_load_lib()
    tasks = set(a.only.split(",")) if a.only != "all" else {"ctx", "xp", "luo", "covis", "gap"}

    if "gap" in tasks:
        build_gap_share(lib, a.nn_dir, a.out_dir, a.threads)
    if "xp" in tasks:
        build_xp_imp_c50(a.nn_dir, a.out_dir)
    if "ctx" in tasks:
        build_ctx_and_hmatch(lib, a.nn_dir, a.data_dir, f32, a.out_dir, tuple(a.splits.split(",")), a.threads)
    if "luo" in tasks:
        build_luo(lib, a.nn_dir, a.out_dir, a.threads)
    if "covis" in tasks:
        build_covis(lib, a.nn_dir, a.out_dir, a.threads)

    (a.out_dir / "meta.json").write_text(json.dumps({
        "ctx21": CTX21_NAMES, "covis3": COVIS3_NAMES, "luo5": LUO5_NAMES,
    }, indent=2))
    print(f"ALL REQUESTED HIVAZE FEATURES BUILT in {(time.time()-t0)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
