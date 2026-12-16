"""Refresh Causal Global-16 (g16) for Test using Val (Sep 20-23) + Strict Chronological Val-Late Proof (fit+tune -> late)!

Eliminates the 4-day recency gap on test_g16.npy (where item coverage decayed 70.2% val_Q1 -> 56.4% test_pub):
  1. Accumulates ALL train feeds (Sep 5..19) into g16 C++ accumulators.
  2. Chronological proof: adds val fit+tune feeds (Sep 20..22, all randomized!) and scores val_late (Sep 23)
     -> writes val_g16_refreshed_late.npy (only late rows updated; fit+tune rows kept identical!)
     so we can measure exact zero-leakage val_late NDCG & QSM lift on MT5 & MT12!
  3. Test refresh: adds remaining val_late feeds (full Sep 20..23) and scores test (Sep 24..28)
     -> writes test_g16_refreshed.npy (plus cols 14..15 older-hist copied cleanly from existing test_g16.npy)!
"""

from __future__ import annotations

import argparse
import ctypes
import json
import time
from pathlib import Path

import numpy as np

from avito.megaranker_v2 import val_splits

NN = Path("artifacts/nn")
DATA = Path("data/competition")


def load_emb(sp: str) -> np.ndarray:
    meta = json.loads((DATA / sp / "item_embeddings/data.meta").read_text())
    return np.memmap(DATA / sp / "item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--f32-dir", type=Path, default=Path("/workspace/avito/f32"))
    ap.add_argument("--g16-dir", type=Path, default=Path("/workspace/avito/global16"))
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/avito/global16_refreshed"))
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--n-shards", type=int, default=4)
    a = ap.parse_args()

    t0 = time.time()
    nth = a.threads
    a.out_dir.mkdir(parents=True, exist_ok=True)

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

    def make_hdec(h_a, ho_a, he_a, emb_a):
        out_h = np.empty((len(h_a), 128), dtype=np.int8)
        lib_h.build_feed_hdec32(
            len(h_a), h_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ho_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            he_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), emb_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            out_h.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), nth,
        )
        return out_h

    def load_sp(sp: str, is_train: bool):
        sd = NN / sp
        m = np.ascontiguousarray(np.load(sd / "m.npy"), dtype=np.int32)
        h = np.ascontiguousarray(np.load(sd / "h.npy"), dtype=np.int32)
        co = np.ascontiguousarray(np.r_[0, np.cumsum(m, dtype=np.int64)], dtype=np.int64)
        ho = np.ascontiguousarray(np.r_[0, np.cumsum(h, dtype=np.int64)], dtype=np.int64)
        heidx = np.ascontiguousarray(np.load(sd / "history__item_id__embedding_idx.npy"), dtype=np.int32)
        emb = load_emb(sp)
        hdec = make_hdec(h, ho, heidx, emb)
        d = dict(
            m=m, h=h, co=co, ho=ho,
            ts=np.ascontiguousarray(np.load(sd / "timestamp.npy"), dtype=np.int64),
            ue=np.ascontiguousarray(np.load(sd / "user_embedding.npy"), dtype=np.int8),
            hdec=hdec,
            iid=np.ascontiguousarray(np.load(sd / "item_id.npy"), dtype=np.int32),
            cat=np.ascontiguousarray(np.load(sd / "category_id.npy"), dtype=np.int8),
            eidx=np.ascontiguousarray(np.load(sd / "item_id__embedding_idx.npy"), dtype=np.int32),
            f1=np.ascontiguousarray(np.load(a.f32_dir / f"{sp}_f1.npy"), dtype=np.float32),
            f2=np.ascontiguousarray(np.load(a.f32_dir / f"{sp}_f2.npy"), dtype=np.float32),
            f5=np.ascontiguousarray(np.load(a.f32_dir / f"{sp}_f5.npy"), dtype=np.float32),
            hiid=np.ascontiguousarray(np.load(sd / "history__item_id.npy"), dtype=np.int32),
            htype=np.ascontiguousarray(np.load(sd / "history__event_type.npy"), dtype=np.int8),
            hcat=np.ascontiguousarray(np.load(sd / "history__category_id.npy"), dtype=np.int8),
            emb=emb,
        )
        if sp != "test":
            d["y"] = np.ascontiguousarray(np.load(sd / "target.npy"), dtype=np.int8)
            d["is_rand"] = (
                np.ascontiguousarray((np.load("artifacts/random_feeds/train_adv.npy") > 0.5).astype(np.uint8))
                if is_train else np.ones(len(m), dtype=np.uint8)
            )
        return d

    tr = load_sp("train", True)
    va = load_sp("val", False)
    te = load_sp("test", False)
    fit_v, tune_v, late_v = val_splits(str(NN))
    f_tr = np.arange(len(tr["m"]), dtype=np.int64)
    f_vft = np.ascontiguousarray(np.flatnonzero(fit_v | tune_v), dtype=np.int64)
    f_vla = np.ascontiguousarray(np.flatnonzero(late_v), dtype=np.int64)
    f_te = np.arange(len(te["m"]), dtype=np.int64)

    u_items = np.unique(np.concatenate([va["iid"], te["iid"]]))
    u_items = u_items[u_items > 0]
    max_i = int(u_items.max()) + 1
    print(f"[g16_refresh] unique val+test items={len(u_items):,}, loaded in {time.time()-t0:.1f}s", flush=True)

    # Start from existing g16 so cols 14..15 (older hist) and non-late val rows are preserved identically!
    va_buf = np.load(a.g16_dir / "val_g16.npy").astype(np.float32)
    te_buf = np.load(a.g16_dir / "test_g16.npy").astype(np.float32)
    va_la_rows = np.repeat(late_v, va["m"])
    va_buf[va_la_rows, :14] = 0.0
    te_buf[:, :14] = 0.0

    def accum(src, feeds, c_map, nc, bufs):
        u_imp, u_hist, u_htx, co_imp, co_hist, cat_uh, c_imp, c_hist, c_htx, c_co_i, c_co_h, scal, last_f5, last_ts = bufs
        lib.accum_past_stage(
            len(feeds), feeds.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            src["co"].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), src["ho"].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            src["ts"].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), src["is_rand"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            src["ue"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), src["hdec"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            src["iid"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), src["y"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            src["f1"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)), src["f2"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            src["f5"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            src["hiid"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), src["htype"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            src["hcat"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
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

    def score(tgt, feeds, out_buf, c_map, bufs):
        u_imp, u_hist, u_htx, co_imp, co_hist, cat_uh, c_imp, c_hist, c_htx, c_co_i, c_co_h, scal, last_f5, _ = bufs
        lib.score_stage_g14(
            len(feeds), feeds.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            tgt["co"].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            tgt["ue"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), tgt["hdec"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            tgt["iid"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), tgt["cat"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            tgt["eidx"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            tgt["f1"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)), tgt["f2"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            tgt["f5"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)), tgt["emb"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            max_i, c_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            u_imp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), u_hist.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            u_htx.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), co_imp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            co_hist.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), cat_uh.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            c_imp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), c_hist.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            c_htx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), c_co_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            c_co_h.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            scal.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), last_f5.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), nth,
        )

    for si, sh_items in enumerate(np.array_split(u_items, a.n_shards)):
        t1 = time.time()
        nc = len(sh_items)
        c_map = np.full(max_i, -1, np.int32)
        c_map[sh_items] = np.arange(nc, dtype=np.int32)
        bufs = (
            np.zeros((nc, 128), np.float32), np.zeros((nc, 128), np.float32), np.zeros((nc, 128), np.float32),
            np.zeros((nc, 128), np.float32), np.zeros((nc, 128), np.float32), np.zeros((64, 128), np.float32),
            np.zeros(nc, np.int32), np.zeros(nc, np.int32), np.zeros(nc, np.int32),
            np.zeros(nc, np.int32), np.zeros(nc, np.int32),
            np.zeros((nc, 7), np.float64), np.zeros(nc, np.float32), np.zeros(nc, np.int64),
        )
        # 1. Accumulate train + val(fit+tune) -> score val(late) chronologically!
        accum(tr, f_tr, c_map, nc, bufs)
        accum(va, f_vft, c_map, nc, bufs)
        score(va, f_vla, va_buf, c_map, bufs)
        # 2. Add remaining val(late) -> score full test!
        accum(va, f_vla, c_map, nc, bufs)
        score(te, f_te, te_buf, c_map, bufs)
        print(f"  shard {si+1}/{a.n_shards} (nc={nc:,}) done in {time.time()-t1:.1f}s", flush=True)

    np.save(a.out_dir / "val_g16.npy", np.clip(va_buf, -10.0, 10.0).astype(np.float16))
    np.save(a.out_dir / "test_g16.npy", np.clip(te_buf, -10.0, 10.0).astype(np.float16))
    print(
        f"[g16_refresh] DONE in {time.time()-t0:.1f}s! "
        f"val_late col0>0: {(va_buf[va_la_rows,0]!=0).mean():.4f} | test col0>0: {(te_buf[:,0]!=0).mean():.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
