"""Item popularity in OTHER users' histories (one latest history per known user, all splits), per candidate.

The candidate's own user is subtracted, so clicks made after the feed cannot leak through a later history.
"""
import time
import numpy as np
import polars as pl

D = "data/competition/"
t0 = time.time()
frames = [
    pl.scan_parquet(D + f"{s}/impressions/*.parquet").select("user_id", "timestamp", "history__item_id", "history__event_type")
    .filter(pl.col("user_id") != 0).collect()
    for s in ("train", "val", "test")
]
h = pl.concat(frames).sort("timestamp").group_by("user_id", maintain_order=True).last()
del frames
lens = h["history__item_id"].list.len().to_numpy()
user = np.repeat(h["user_id"].to_numpy().astype(np.int64), lens)
item = h["history__item_id"].explode(empty_as_null=False).to_numpy().astype(np.int64)
typ = h["history__event_type"].explode(empty_as_null=False).to_numpy()
del h
print("events", len(item), "users", len(lens), time.time() - t0, flush=True)
SHIFT = 27
assert item.max() < (1 << SHIFT)
key = (user << SHIFT) | item
del user
pairs = np.unique(key)
pairs1 = np.unique(key[typ == 1])
pairsx = np.unique(key[typ > 1])
del key
n = int(item.max()) + 1
mask = (1 << SHIFT) - 1
tabs = [np.bincount(p & mask, minlength=n).astype(np.int32) for p in (pairs, pairs1, pairsx)]
print("pairs", len(pairs), len(pairs1), len(pairsx), time.time() - t0, flush=True)


def member(sorted_keys, q):
    i = np.searchsorted(sorted_keys, q)
    i[i == len(sorted_keys)] = 0
    return sorted_keys[i] == q


for split in ("val", "test", "train"):
    d = f"artifacts/nn/{split}/"
    m = np.load(d + "m.npy")
    it = np.load(d + "item_id.npy").astype(np.int64)
    us = np.repeat(np.load(d + "user_id.npy").astype(np.int64), m)
    ok = (it > 0) & (it < n)
    safe = np.where(ok, it, 0)
    q = (us << SHIFT) | safe
    for name, tab, p in (("pp_u", tabs[0], pairs), ("pp_t1", tabs[1], pairs1), ("pp_tx", tabs[2], pairsx)):
        own = np.zeros(len(it), bool)
        for a in range(0, len(it), 20_000_000):
            own[a : a + 20_000_000] = member(p, q[a : a + 20_000_000])
        own &= us > 0
        v = np.where(ok, tab[safe], 0) - own
        np.save(d + name + ".npy", np.log1p(np.maximum(v, 0)).astype(np.float16))
        print(split, name, "own share", own.mean(), "nonzero", (v > 0).mean(), time.time() - t0, flush=True)
