"""Causal item popularity: users (other than the feed's own) whose history snapshot taken BEFORE a cutoff holds the item.

nn_pop.py counts every user's latest history, so a train feed sees clicks made days after it while val/test feeds
only see the past. Here a train feed at time T uses snapshots older than T - gap (gap random: 70% in 2..5 days, 30% in 5..10 days, like the
distance from val/test to the bulk of the data); val/test feeds use every snapshot older than T. Counts are rescaled
to the full user base. Writes pq_u/pq_t1/pq_tx (per candidate, log1p) and pq_gap/pq_win (per feed, days).
"""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

R = "artifacts/nn/"
SPLITS = ("train", "val", "test")
t0 = time.time()
ld = lambda s, n: np.load(f"{R}{s}/{n}.npy")  # noqa: E731
ts = {s: ld(s, "timestamp").astype(np.int64) for s in SPLITS}
us = {s: ld(s, "user_id").astype(np.int64) for s in SPLITS}
start = min(t.min() for t in ts.values())
train_end = ts["train"].max()
all_users = np.unique(np.concatenate(list(us.values())))
uidx = {s: np.searchsorted(all_users, us[s]) for s in SPLITS}
HOUR = 3600
tb = {s: (ts[s] - start) // HOUR for s in SPLITS}
NB = int(max(t.max() for t in tb.values())) + 2
assert NB < 1024 and len(all_users) < (1 << 22)

# users known before each hour bucket (first snapshot), for rescaling
first = np.full(len(all_users), NB, np.int64)
for s in SPLITS:
    np.minimum.at(first, uidx[s], tb[s])
first[all_users == 0] = NB
users_before = np.cumsum(np.bincount(first, minlength=NB + 1))[:-1]  # users_before[c] = users with first < c ... shifted below
users_before = np.r_[0, users_before][: NB + 1]
n_ref = float((first < NB).sum())
print("users", n_ref, "buckets", NB, time.time() - t0, flush=True)

# events of all snapshots
keys, typs = [], []
for s in SPLITS:
    h = ld(s, "h").astype(np.int64)
    item = ld(s, "history__item_id").astype(np.int64)
    assert item.max() < (1 << 27) and len(item) == h.sum()
    ok = np.repeat(us[s] != 0, h) & (item > 0)
    k = (np.repeat(uidx[s], h) << 37) | (item << 10) | np.repeat(tb[s], h)
    keys.append(k[ok])
    typs.append(ld(s, "history__event_type")[ok])
    del item, k, ok
keys, typs = np.concatenate(keys), np.concatenate(typs)
print("events", len(keys), time.time() - t0, flush=True)

tables = {}
for name, sel in (("pq_u", None), ("pq_t1", typs == 1), ("pq_tx", typs > 1)):
    k = np.sort(keys if sel is None else keys[sel])
    pair = k >> 10
    keep = np.r_[True, pair[1:] != pair[:-1]]  # earliest snapshot of each (user, item)
    pair, tmin = pair[keep], (k[keep] & 1023)
    del k, keep
    item_t = np.sort(((pair & ((1 << 27) - 1)) << 10) | tmin)
    tables[name] = (pair, tmin.astype(np.int16), item_t)
    print(name, "pairs", len(pair), time.time() - t0, flush=True)
del keys, typs

rng = np.random.default_rng(0)
CH = 4_000_000
for s in ("val", "test", "train"):
    m = ld(s, "m").astype(np.int64)
    T = ts[s]
    x = (T - start) / 86400.0
    if s == "train":
        gap = np.minimum(np.where(rng.random(len(T)) < 0.7, rng.uniform(2.0, 5.0, len(T)), rng.uniform(5.0, 10.0, len(T))), np.maximum(x - 2.0, x / 2.0))
        cut = (T - start - gap * 86400.0) // HOUR
        win = x - gap
    else:
        cut = tb[s].astype(np.float64)
        gap = (T - train_end) / 86400.0
        win = np.full(len(T), (train_end - start) / 86400.0)
    cut = np.clip(cut, 0, NB).astype(np.int64)
    scale = n_ref / np.maximum(users_before[cut], 1.0)
    np.save(f"{R}{s}/pq_gap.npy", gap.astype(np.float32))
    np.save(f"{R}{s}/pq_win.npy", win.astype(np.float32))
    it = ld(s, "item_id").astype(np.int64)
    okc = (it > 0) & (it < (1 << 27))
    it = np.where(okc, it, 0)
    cu, cc, cs = np.repeat(uidx[s], m), np.repeat(cut, m), np.repeat(scale, m)
    known = np.repeat(us[s] != 0, m)
    for name, (pair, tmin, item_t) in tables.items():

        def work(a):
            b = min(a + CH, len(it))
            i, c = it[a:b], cc[a:b]
            cnt = np.searchsorted(item_t, (i << 10) | c) - np.searchsorted(item_t, i << 10)
            q = (cu[a:b] << 27) | i
            j = np.minimum(np.searchsorted(pair, q), len(pair) - 1)
            own = (pair[j] == q) & (tmin[j] < c) & known[a:b]
            v = np.where(okc[a:b], cnt - own, 0)
            return np.log1p(np.maximum(v, 0) * cs[a:b]).astype(np.float16), own.mean() * (b - a)

        with ThreadPoolExecutor(12) as ex:
            res = list(ex.map(work, range(0, len(it), CH)))
        out = np.concatenate([r[0] for r in res])
        np.save(f"{R}{s}/{name}.npy", out)
        print(s, name, "own share", sum(r[1] for r in res) / len(it), "nonzero", (out > 0).mean(), "mean", out.astype(np.float32).mean(), time.time() - t0, flush=True)
    print(s, "gap", gap.mean(), "win", win.mean(), flush=True)
