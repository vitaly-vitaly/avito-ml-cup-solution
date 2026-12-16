"""Retrieve train feeds from their displayed alternatives and transfer observed choices."""

import argparse
import ctypes
import json
import subprocess
from pathlib import Path

import numpy as np

from avito.data import embedding_table
from tools.session_factors import ar, norm

OUT = Path("runs/slate-neighbors-v1")
TOP = 64


def ptr(x):
    assert x.flags.c_contiguous
    return x.ctypes.data_as(ctypes.c_void_p)


def offsets(size):
    return np.r_[np.int32(0), size.cumsum(dtype=np.int32)]


def kernel():
    src = Path(__file__).with_suffix(".cpp")
    lib = OUT / "neighbors.so"
    if not lib.exists() or lib.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(
            ["g++", "-fopenmp", "-O3", "-std=c++17", "-shared", "-fPIC", str(src), "-o", str(lib)], check=True
        )
    return ctypes.CDLL(str(lib.resolve()))


def index():
    m, ids, pos, y = [ar("train", k) for k in ("m", "item_id", "pos", "target")]
    counts = np.load("artifacts/statistics/item_count.npy", mmap_mode="r")[-1]
    iptr = offsets(counts)
    if iptr[-1] != len(ids) or ids.max() >= len(counts):
        raise ValueError("Invalid posting counts")
    tclass = np.zeros(len(m), np.uint8)
    for name in ("R90", "R85b"):
        tclass[np.load(f"artifacts/random_feeds/nets/feeds_{name}.npy")] = 1
    buf = np.lib.format.open_memmap(OUT / "postings.npy", mode="w+", dtype=np.int32, shape=ids.shape)
    totals = np.zeros(64, np.float64)
    cursors = iptr[:-1].copy()
    kernel().index_slates(
        len(m), ptr(offsets(m)), ptr(ids), ptr(pos), ptr(y), ptr(tclass), ptr(cursors), ptr(buf), ptr(totals)
    )
    if not np.array_equal(cursors, iptr[1:]) or totals[:32].sum() != len(ids):
        raise ValueError("Index count mismatch")
    np.save(OUT / "ctr.npy", (totals[32:] + 1) / (totals[:32] + 2))
    np.save(OUT / "offsets.npy", iptr)
    print("train feeds", len(m), "rows", len(ids), flush=True)


def training_queries():
    ts, user, m = [ar("train", k) for k in ("timestamp", "user_id", "m")]
    day = ts.max() // 86400
    allowed = ts < (day - 5) * 86400
    q = np.concatenate([np.load(f"artifacts/random_feeds/nets/feeds_{k}.npy") for k in ("R90", "R85b")])
    excluded = np.unique(np.concatenate([ar(s, "user_id") for s in ("val", "test")]))
    keep = (ts[q] >= (day - 3) * 86400) & ((user[q] == 0) | ~np.isin(user[q], excluded))
    feeds = q[keep]
    if len(np.unique(feeds)) != len(feeds):
        raise ValueError("Overlapping training query sets")
    msize = m[feeds]
    within = np.arange(msize.sum()) - np.repeat(offsets(msize)[:-1], msize)
    rows = np.repeat(offsets(m)[feeds], msize) + within
    cache_rows = np.repeat(offsets(m[q])[:-1][keep], msize) + within
    np.save(OUT / "train_meta_rows.npy", cache_rows.astype(np.int32))
    np.save(OUT / "train_rows.npy", rows.astype(np.int32))
    np.save(OUT / "train_feeds.npy", feeds)
    return allowed.astype(np.uint8), feeds, rows


def neighbors(split, threads):
    m, user, ids = [ar(split, k) for k in ("m", "user_id", "item_id")]
    tm, tu = [ar("train", k) for k in ("m", "user_id")]
    iptr, buf, ctr = [np.load(OUT / f"{k}.npy", mmap_mode="r") for k in ("offsets", "postings", "ctr")]
    freq_ptr = None
    if split == "train":
        allowed, feeds, rows = training_queries()
        m, user, ids = m[feeds], user[feeds], ids[rows]
        count, click = np.zeros(32), np.zeros(32)
        prefix = np.empty(len(buf) + 1, np.int32)
        prefix[0] = 0
        for start in range(0, len(buf), 2000000):
            v = buf[start : start + 2000000]
            valid = allowed[v >> 6]
            prefix[start + 1 : start + 1 + len(v)] = valid.cumsum(dtype=np.int32) + prefix[start]
            v = v[valid != 0]
            tag = (v >> 1) & 31
            count += np.bincount(tag, minlength=32)
            click += np.bincount(tag, weights=v & 1, minlength=32)
        ctr = (click + 1) / (count + 2)
        freq_ptr = ptr(np.diff(prefix[iptr]))
        del prefix
    else:
        allowed = np.ones(len(tm), np.uint8)
    exact = np.zeros((len(ids), 19), np.float32)
    donors = np.full((len(m), TOP), -1, np.int32)
    strength = np.zeros(donors.shape, np.float32)
    kernel().neighbors(
        len(m),
        len(tm),
        ptr(offsets(m)),
        ptr(ids),
        ptr(user),
        ptr(tu),
        ptr(tm),
        ptr(iptr),
        len(iptr) - 1,
        ptr(buf),
        ptr(ctr),
        ptr(exact),
        ptr(donors),
        ptr(strength),
        TOP,
        threads,
        ptr(allowed),
        freq_ptr,
        int(allowed.sum()),
    )
    for key, v in [("exact", exact), ("donors", donors), ("affinity", strength)]:
        np.save(OUT / f"{split}_{key}.npy", v)
    report = dict(
        feeds=len(m),
        rows=len(ids),
        candidate_previously_seen=float(np.mean(exact[:, 0] > 0)),
        with_other_shared=float(np.mean(exact[:, 3] > 0)),
        with_four_other=float(np.mean(exact[:, 9] > 0)),
        donor_coverage=float(np.mean(donors[:, 0] >= 0)),
    )
    (OUT / f"{split}_coverage.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


def transfer(split):
    """Transfer the choices of matched donors even for cold candidate IDs."""
    ds = np.load(OUT / f"{split}_donors.npy")
    sw = np.load(OUT / f"{split}_affinity.npy")
    used = np.unique(ds[ds >= 0])
    tm, ty, ei, tc = [ar("train", k) for k in ("m", "target", "item_id__embedding_idx", "category_id")]
    co = offsets(tm).astype(np.int64)
    emb = embedding_table(Path("data/competition/train"))
    pos = np.zeros((len(used) + 1, 128), np.float32)
    neg = np.zeros_like(pos)
    cat = np.zeros((len(used) + 1, 64), np.float32)
    for a in range(0, len(used), 384):
        f = used[a : a + 384]
        s = offsets(tm[f])[:-1]
        group = np.repeat(np.arange(len(f)), tm[f])
        rr = np.repeat(co[f] - s, tm[f]) + np.arange(tm[f].sum())
        y = ty[rr].astype(np.float32)
        v = norm(emb[np.maximum(ei[rr], 0)].astype(np.float32)) * (ei[rr] >= 0)[:, None]
        sl = slice(a + 1, a + 1 + len(f))
        k = np.add.reduceat(y, s)
        pos[sl] = np.add.reduceat(v * y[:, None], s) / k[:, None]
        neg[sl] = np.add.reduceat(v, s) / tm[f, None]
        h = y / k[group] - 1 / tm[f][group]
        cat[sl] = np.bincount(group * 64 + tc[rr], weights=h, minlength=len(f) * 64).reshape(len(f), 64)
    donor = np.where(ds >= 0, np.searchsorted(used, ds) + 1, 0)
    m, ci, cc = [ar(split, k) for k in ("m", "item_id__embedding_idx", "category_id")]
    if split == "train":
        rows = np.load(OUT / "train_rows.npy")
        m, ci, cc = m[np.load(OUT / "train_feeds.npy")], ci[rows], cc[rows]
    qoff = offsets(m)
    qe = embedding_table(Path("data/competition") / split)
    output = np.zeros((len(ci), 12), np.float32)
    for a in range(0, len(m), 128):
        f = np.arange(a, min(a + 128, len(m)))
        c = slice(qoff[f[0]], qoff[f[-1] + 1])
        v = norm(qe[np.maximum(ci[c], 0)].astype(np.float32)) * (ci[c] >= 0)[:, None]
        g = np.repeat(np.arange(len(f)), m[f])
        for j, k in enumerate((4, 16, 64)):
            dd = donor[f, :k]
            w = (sw[f, :k] / np.maximum(1e-6, sw[f, :1])) ** 3
            w /= np.maximum(1e-6, w.sum(1, keepdims=True))
            p = np.einsum("ij,ijk->ik", w, pos[dd])
            n = np.einsum("ij,ijk->ik", w, neg[dd])
            cats = np.einsum("ij,ijk->ik", w, cat[dd])
            output[c, 4 * j] = np.einsum("ij,ij->i", norm(p)[g], v)
            output[c, 4 * j + 1] = np.einsum("ij,ij->i", (p - n)[g], v)
            output[c, 4 * j + 2] = cats[g, cc[c]]
            output[c, 4 * j + 3] = np.einsum("ij,ij->i", norm(n)[g], v)
    if not np.isfinite(output).all():
        raise ValueError("Nonfinite transfer score")
    np.save(OUT / f"{split}_transfer.npy", output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["index", "train", "val", "test"])
    p.add_argument("--threads", type=int, default=12)
    a = p.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if a.mode == "index":
        index()
    else:
        neighbors(a.mode, a.threads)
        transfer(a.mode)
