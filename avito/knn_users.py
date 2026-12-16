"""Collaborative features: what did the nearest train users (by user embedding) click?"""

import sys
import time

import numpy as np
import polars as pl
import torch

from avito.seqrank import Split

K = 100


def norm(x):
    x = x.astype(np.float32)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


def main():
    torch.set_num_threads(int(sys.argv[1]))
    splits = sys.argv[2:]
    tr = Split("artifacts/nn", "data/competition", "train", mmap=True)
    tu = torch.from_numpy(norm(np.asarray(tr.user)))
    target = np.asarray(tr.target)
    pos_rows = np.flatnonzero(target == 1)
    pos_feed = np.searchsorted(tr.co, pos_rows, side="right") - 1
    pos_start = np.searchsorted(pos_feed, np.arange(len(tr) + 1))
    pos_eidx = np.asarray(tr.eidx)[pos_rows]
    pos_cat = np.asarray(tr.cat)[pos_rows]
    started = time.time()
    for name in splits:
        s = Split("artifacts/nn", "data/competition", name)
        qu = torch.from_numpy(norm(np.asarray(s.user)))
        nn_idx = np.zeros((len(s), K), np.int64)
        nn_sim = np.zeros((len(s), K), np.float32)
        for a in range(0, len(s), 512):
            sims = qu[a : a + 512] @ tu.T
            if name == "train":
                sims[torch.arange(sims.shape[0]), torch.arange(a, a + sims.shape[0])] = -2
            top = sims.topk(K, dim=1)
            nn_idx[a : a + 512], nn_sim[a : a + 512] = top.indices.numpy(), top.values.numpy()
        print(name, "neighbours", time.time() - started, "mean sim", nn_sim[:, 0].mean(), nn_sim[:, -1].mean(), flush=True)
        out = np.zeros((int(s.co[-1]), 14), np.float32)
        for f in range(len(s)):
            a, b = s.co[f], s.co[f + 1]
            idx = np.asarray(s.eidx[a:b])
            c = norm(s.emb[np.maximum(idx, 0)])
            ccat = np.asarray(s.cat[a:b])
            col = 0
            for k in (10, 30, 100):
                nb = nn_idx[f, :k]
                rows = np.concatenate([np.arange(pos_start[n], pos_start[n + 1]) for n in nb])
                w = np.concatenate([np.full(pos_start[n + 1] - pos_start[n], nn_sim[f, i]) for i, n in enumerate(nb)])
                pe = pos_eidx[rows]
                ok = pe >= 0
                p = norm(tr.emb[pe[ok]])
                sim = c @ p.T  # [M, P]
                srt = np.sort(sim, axis=1)[:, ::-1]
                out[a:b, col] = srt[:, 0]
                out[a:b, col + 1] = srt[:, : min(5, srt.shape[1])].mean(1)
                out[a:b, col + 2] = sim.mean(1)
                wk = np.exp((w[ok] - w.max()) * 20.0)
                out[a:b, col + 3] = (sim * wk).sum(1) / wk.sum()
                col += 4
            cats = pos_cat[rows]
            share = np.bincount(cats, weights=np.exp((w - w.max()) * 20.0), minlength=64)
            out[a:b, col] = share[ccat] / share.sum()
            out[a:b, col + 1] = np.bincount(cats, minlength=64)[ccat] / len(cats)
            if f % 5000 == 0:
                print(name, f, time.time() - started, flush=True)
        names = [f"knn{k}_{t}" for k in (10, 30, 100) for t in ("max", "top5", "mean", "wmean")] + ["knn_cat_w", "knn_cat"]
        pl.DataFrame(out, schema=names).write_parquet(f"artifacts/covis/knn_{name}.parquet")
        print(name, "done", time.time() - started, flush=True)


if __name__ == "__main__":
    main()
