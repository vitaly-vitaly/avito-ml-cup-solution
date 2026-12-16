"""Embedding clusters (two-level k-means, 128 x 64) and their train statistics per candidate.

Writes cl.npy (cluster id, 8192 = no embedding) and sc_cc/sc_cp (cluster impressions/positives),
sc_ucc/sc_ucp (user x cluster impressions/positives) with the same staging as nn_stats.py:
train rows use counts strictly before their 5-day block, val/test use all of train.
"""
import json
import time

import numpy as np
import torch

torch.set_num_threads(28)
R, D = "artifacts/nn/", "data/competition/"
K1, K2 = 128, 64
t0 = time.time()
rng = np.random.default_rng(0)


def table(split):
    meta = json.load(open(f"{D}{split}/item_embeddings/data.meta"))
    return np.memmap(f"{D}{split}/item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))


def kmeans(x, k, iters=25):
    c = x[torch.randperm(len(x))[:k]].clone()
    for _ in range(iters):
        a = (x @ c.T).argmax(1)
        s = torch.zeros_like(c).index_add_(0, a, x)
        n = torch.bincount(a, minlength=k).float()[:, None]
        c = torch.where(n > 0, torch.nn.functional.normalize(s, dim=1), x[torch.randint(len(x), (k,))])
    return c


tr = table("train")
x = torch.nn.functional.normalize(torch.from_numpy(np.asarray(tr[np.sort(rng.choice(len(tr), 3_000_000, replace=False))])).float(), dim=1)
x = x[x.abs().sum(1) > 0]
torch.manual_seed(0)
c1 = kmeans(x, K1)
a1 = (x @ c1.T).argmax(1)
c2 = torch.stack([kmeans(x[a1 == k], K2) if (a1 == k).sum() > K2 * 4 else c1[k].repeat(K2, 1) for k in range(K1)])  # [K1,K2,128]
print("kmeans", time.time() - t0, "top sizes", torch.bincount(a1, minlength=K1).float().quantile(torch.tensor([0.0, 0.5, 1.0])).tolist(), flush=True)
torch.save({"c1": c1, "c2": c2}, R + "clusters.pt")

CH = 1_000_000
for split in ("val", "test", "train"):
    tab = table(split) if split != "train" else tr
    eidx = np.load(f"{R}{split}/item_id__embedding_idx.npy")
    out = np.full(len(eidx), K1 * K2, np.int16)
    for a in range(0, len(eidx), CH):
        e = eidx[a : a + CH]
        ok = e >= 0
        v = torch.from_numpy(np.asarray(tab[np.where(ok, e, 0)])).float()
        ok &= (v.abs().sum(1) > 0).numpy()
        v = torch.nn.functional.normalize(v, dim=1)
        top = (v @ c1.T).argmax(1)
        sub = torch.einsum("nd,nkd->nk", v, c2[top]).argmax(1)
        out[a : a + CH] = np.where(ok, (top * K2 + sub).numpy(), K1 * K2)
    np.save(f"{R}{split}/cl.npy", out)
    print(split, "assigned", time.time() - t0, "missing", (out == K1 * K2).mean(), flush=True)

meta = json.load(open("artifacts/statistics/metadata.json"))
NC = K1 * K2 + 1
ld = lambda s, n: np.load(f"{R}{s}/{n}.npy")  # noqa: E731
m = ld("train", "m").astype(np.int64)
stage_tr = np.repeat(np.searchsorted(meta["cutoffs"], ld("train", "timestamp"), side="right"), m)
cl_tr, y_tr = ld("train", "cl").astype(np.int64), ld("train", "target").astype(np.int64)
uk_tr = np.repeat(ld("train", "user_id").astype(np.int64), m) * NC + cl_tr
known_tr = np.repeat(ld("train", "user_id") != 0, m)
res = {s: {k: None for k in ("sc_cc", "sc_cp", "sc_ucc", "sc_ucp")} for s in ("train", "val", "test")}
res["train"] = {k: np.zeros(len(cl_tr), np.float16) for k in res["train"]}
for s in (1, 2, 3):
    prev = stage_tr < s
    cc = np.bincount(cl_tr[prev], minlength=NC)
    cp = np.bincount(cl_tr[prev], weights=y_tr[prev], minlength=NC)
    sel = prev & known_tr
    o = np.argsort(uk_tr[sel], kind="stable")
    ks, ys = uk_tr[sel][o], y_tr[sel][o]
    uq, st, cnt = np.unique(ks, return_index=True, return_counts=True)
    pos = np.add.reduceat(ys, st)
    del o, ks, ys

    def look(q):
        j = np.minimum(np.searchsorted(uq, q), len(uq) - 1)
        hit = uq[j] == q
        return np.where(hit, cnt[j], 0), np.where(hit, pos[j], 0)

    targets = [("train", np.flatnonzero(stage_tr == s))] if s < 3 else [("val", None), ("test", None)]
    for split, rows in targets:
        if split == "train":
            c, q = cl_tr[rows], uk_tr[rows]
            q = np.where(known_tr[rows], q, -1)
        else:
            mm = ld(split, "m").astype(np.int64)
            c = ld(split, "cl").astype(np.int64)
            u = np.repeat(ld(split, "user_id").astype(np.int64), mm)
            q = np.where(u != 0, u * NC + c, -1)
        uc, up = look(q)
        vals = {"sc_cc": cc[c], "sc_cp": cp[c], "sc_ucc": uc, "sc_ucp": up}
        for k, v in vals.items():
            v = np.log1p(v).astype(np.float16)
            if split == "train":
                res["train"][k][rows] = v
            else:
                res[split][k] = v
    print("stage", s, time.time() - t0, flush=True)
for split, d in res.items():
    for k, v in d.items():
        np.save(f"{R}{split}/{k}.npy", v)
    print(split, {k: (round(float(v.astype(np.float32).mean()), 3), round(float((v > 0).mean()), 3)) for k, v in d.items()}, flush=True)
