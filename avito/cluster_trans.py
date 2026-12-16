"""Behavioural transitions between item-embedding clusters (dense analogue of co-visitation)."""

import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from avito.seqrank import Split

OUT = Path("artifacts/clusters")
K = 2048


def normed(x):
    x = torch.from_numpy(np.ascontiguousarray(x)).float()
    return torch.nn.functional.normalize(x, dim=1)


def assign(emb, cent, chunk=200_000):
    out = np.zeros(len(emb), np.int16)
    for a in range(0, len(emb), chunk):
        out[a : a + chunk] = (normed(emb[a : a + chunk]) @ cent.T).argmax(1).numpy()
    return out


def main():
    torch.set_num_threads(int(sys.argv[1]))
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    splits = {n: Split("artifacts/nn", "data/competition", n, mmap=True) for n in ("train", "val", "test")}
    tr = splits["train"]
    if not (OUT / "centroids.npy").exists():
        rng = np.random.default_rng(0)
        # sample by history events so centroids follow behavioural density
        idx = np.asarray(tr.heidx)[rng.integers(0, len(tr.heidx), 1_500_000)]
        x = normed(tr.emb[np.sort(idx[idx >= 0])[:1_000_000]])
        cent = x[torch.randperm(len(x))[:K]].clone()
        for it in range(15):
            lab = torch.cat([(x[a : a + 100_000] @ cent.T).argmax(1) for a in range(0, len(x), 100_000)])
            new = torch.zeros_like(cent).index_add_(0, lab, x)
            cnt = torch.bincount(lab, minlength=K).float()[:, None]
            cent = torch.where(cnt > 0, torch.nn.functional.normalize(new, dim=1), cent)
            print("kmeans", it, int((cnt == 0).sum()), time.time() - started, flush=True)
        np.save(OUT / "centroids.npy", cent.numpy())
    cent = torch.from_numpy(np.load(OUT / "centroids.npy"))
    for name, s in splits.items():
        if not (OUT / f"assign_{name}.npy").exists():
            np.save(OUT / f"assign_{name}.npy", assign(s.emb, cent))
            print("assigned", name, time.time() - started, flush=True)
    # transitions over train+val+test histories (newest-first): older cluster -> newer cluster
    T1, T5, pop = np.zeros((K, K)), np.zeros((K, K)), np.zeros(K)
    imp, clk = np.zeros(K), np.zeros(K)
    for name, s in splits.items():
        a = np.load(OUT / f"assign_{name}.npy")
        he = np.asarray(s.heidx)
        hc = np.where(he >= 0, a[np.maximum(he, 0)], -1).astype(np.int32)
        row = np.repeat(np.arange(len(s), dtype=np.int32), s.h)
        pop += np.bincount(hc[hc >= 0], minlength=K)
        for k in range(1, 6):
            ok = (row[k:] == row[:-k]) & (hc[k:] >= 0) & (hc[:-k] >= 0)
            flat = np.bincount(hc[k:][ok].astype(np.int64) * K + hc[:-k][ok], minlength=K * K).reshape(K, K)
            T5 += flat / k
            if k == 1:
                T1 += flat
        if name == "train":
            ce = np.asarray(s.eidx)
            cc = a[np.maximum(ce, 0)]
            imp += np.bincount(cc[ce >= 0], minlength=K)
            clk += np.bincount(cc[ce >= 0], weights=np.asarray(s.target)[ce >= 0], minlength=K)
        print("transitions", name, time.time() - started, flush=True)
    total = pop.sum()
    pmi1 = np.log((T1 + 0.5) * T1.sum() / ((T1.sum(1, keepdims=True) + 1) * (T1.sum(0, keepdims=True) + 1)))
    pmi5 = np.log((T5 + 0.5) * T5.sum() / ((T5.sum(1, keepdims=True) + 1) * (T5.sum(0, keepdims=True) + 1)))
    cond1 = np.log((T1 + 0.01) / (T1.sum(1, keepdims=True) + 1))  # log P(next=b | cur=a)
    ctr = (clk + 20 * clk.sum() / imp.sum()) / (imp + 20)
    for name in ("val", "test"):
        s = splits[name]
        a = np.load(OUT / f"assign_{name}.npy")
        ce, he = np.asarray(s.eidx), np.asarray(s.heidx)
        out = np.zeros((int(s.co[-1]), 13), np.float32)
        for f in range(len(s)):
            ca, cb = s.co[f], s.co[f + 1]
            c = a[np.maximum(ce[ca:cb], 0)].astype(np.int64)
            h = he[s.ho[f] : s.ho[f + 1]]
            h = a[h[h >= 0]].astype(np.int64)
            o = out[ca:cb]
            o[:, 0] = np.log(pop[c] / total + 1e-9)
            o[:, 1] = ctr[c]
            o[:, 2] = np.log(imp[c] + 1)
            if len(h):
                w = 1.0 / (1.0 + np.arange(len(h)) / 8.0)
                P1, P5, C1 = pmi1[h][:, c], pmi5[h][:, c], cond1[h][:, c]  # [H, M]
                o[:, 3] = P1[0]
                o[:, 4] = C1[0]
                o[:, 5] = P1[:5].mean(0)
                o[:, 6] = (P5 * w[:, None]).sum(0) / w.sum()
                o[:, 7] = P5.max(0)
                o[:, 8] = P5[:16].max(0)
                o[:, 9] = (C1 * w[:, None]).sum(0) / w.sum()
                o[:, 10] = np.log((np.exp(C1) * w[:, None]).sum(0) / w.sum() + 1e-9)
                o[:, 11] = (h[:, None] == c[None]).mean(0)
                o[:, 12] = (h[:32, None] == c[None]).mean(0)
        names = ["cl_pop", "cl_ctr", "cl_imp", "cl_pmi_last", "cl_cond_last", "cl_pmi_last5", "cl_pmi_w", "cl_pmi_max", "cl_pmi_max16",
                 "cl_cond_w", "cl_mix_w", "cl_same", "cl_same32"]  # fmt: skip
        pl.DataFrame(out, schema=names).write_parquet(f"artifacts/covis/cl_{name}.parquet")
        print("features", name, time.time() - started, flush=True)


if __name__ == "__main__":
    main()
