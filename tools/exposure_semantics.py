"""Click-to-exposure log odds for semantic item/history pairs on the full train.

Separate uniform and position-aware exposure models share all training data.
Position odds are estimated on random-looking training feeds. The estimator
accounts for the dataset's last-position stopping effect; it is an empirical
normalization, not a claim to identify causal examination probabilities.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from tools.session_factors import ar

OUT = Path("runs/exposure-semantics-v1")
HIST = 2049
CAND = 8193
BINS = 8 * 10 * 8


def offsets(x):
    return np.r_[0, np.cumsum(x, dtype=np.int64)]


def exposure_cell(pos, m):
    end = np.maximum.reduceat(pos, offsets(m)[:-1]).astype(np.int32)
    distance = np.repeat(end, m) - pos
    size = np.repeat(np.searchsorted([10, 20, 40, 60, 100, 150, 220], m), m)
    relative = np.minimum(9, 10 * pos.astype(np.int32) // np.maximum(1, np.repeat(end + 1, m)))
    tail = np.searchsorted([0, 1, 2, 4, 8, 16, 32], distance)
    return (size * 10 + relative) * 8 + tail


def fit_propensity():
    f = np.load("artifacts/random_feeds/nets/feeds_R90.npy")
    m = ar("train", "m")
    off = offsets(m)
    sizes = m[f]
    rows = np.repeat(off[f], sizes) + np.arange(sizes.sum()) - np.repeat(offsets(sizes)[:-1], sizes)
    cells = exposure_cell(ar("train", "pos")[rows], sizes)
    count = np.bincount(cells, minlength=BINS)
    click = np.bincount(cells, weights=ar("train", "target")[rows], minlength=BINS)
    prior = click.sum() / count.sum()
    return np.clip((click + 50 * prior) / (count + 50), 0.002, 0.5).astype(np.float32)


def pack(rows, weights, cols, shape):
    # Repeated semantic IDs within a feed accumulate once into its sparse bag.
    mat = csr_matrix((weights, (rows, cols)), shape=shape, dtype=np.float32)
    mat.eliminate_zeros()
    return mat


def history_matrix(split, f, h, ho, assignment):
    hs = slice(ho[f[0]], ho[f[-1] + 1])
    sizes = h[f]
    he = ar(split, "history__item_id__embedding_idx")[hs]
    groups = np.repeat(np.arange(len(f), dtype=np.int32), sizes)
    location = np.arange(len(he)) - np.repeat(offsets(sizes)[:-1], sizes)
    cluster = np.where(he >= 0, assignment[np.maximum(0, he)], HIST - 1)
    weight = (np.exp2(-location / 48) * (0.7 + 0.3 * (ar(split, "history__event_source")[hs] == 1))).astype(
        np.float32
    )
    mat = pack(groups, weight, cluster, (len(f), HIST))
    # Compress repeated browsing of the same cluster; each user's contribution has unit mass.
    mat.data = np.sqrt(mat.data)
    mass = np.asarray(mat.sum(axis=1)).ravel()
    mat.data /= np.repeat(np.maximum(mass, 1e-8), np.diff(mat.indptr))
    return mat


def accumulate(mat, dst):
    mat = mat.tocoo()
    dst[mat.row, mat.col] += mat.data


def fit():
    m, h = ar("train", "m"), ar("train", "h")
    co, ho = offsets(m), offsets(h)
    assignment = np.load("artifacts/clusters/assign_train.npy", mmap_mode="r")
    labels, positions, clusters = (ar("train", k) for k in ("target", "pos", "cl"))
    propensity = fit_propensity()
    np.save(OUT / "propensity.npy", propensity)
    tables = {k: np.zeros((HIST, CAND), np.float32) for k in ("click", "uniform", "position")}
    prior = {k: np.zeros(CAND, np.float64) for k in tables}
    npos = 0
    dc = np.r_[0, np.cumsum(1 / np.log2(np.arange(2, 2 + int(m.max()))))]
    for a in range(0, len(m), 25000):
        f = np.arange(a, min(len(m), a + 25000))
        size = m[f]
        cs = slice(co[f[0]], co[f[-1] + 1])
        y = labels[cs]
        cl = clusters[cs]
        k = np.add.reduceat(y, offsets(size)[:-1])
        npos += int(k.sum())
        # Each positive has exactly the ideal-DCG weight used by the official metric.
        target = (y / np.repeat(dc[k], size)).astype(np.float32)
        total = (k / dc[k]).astype(np.float32)
        uni = np.repeat(total / size, size).astype(np.float32)
        p = propensity[exposure_cell(positions[cs], size)]
        weighted = p * np.repeat(total / np.add.reduceat(p, offsets(size)[:-1]), size)
        profile = history_matrix("train", f, h, ho, assignment).T.tocsr()
        rows = np.repeat(np.arange(len(f), dtype=np.int32), size)
        for name, w in [("click", target), ("uniform", uni), ("position", weighted)]:
            prior[name] += np.bincount(cl, weights=w, minlength=CAND)
            candidates = pack(rows, w, cl, (len(f), CAND))
            accumulate(profile @ candidates, tables[name])
        if a % 250000 == 0:
            print("feeds", a + len(f), "of", len(m), flush=True)
    np.savez(OUT / "tables.npz", **tables, **{"prior_" + k: v for k, v in prior.items()})
    (OUT / "fit.json").write_text(
        json.dumps(
            dict(
                feeds=len(m),
                rows=int(m.sum()),
                positives=npos,
                history_vocabulary=HIST,
                candidate_vocabulary=CAND,
                propensity_feeds=61343,
            )
        )
    )


def estimates(pos, exposure, prior_pos, prior_exposure):
    # Shrink a sparse pair first to its 128-way semantic parent, then to its item marginal.
    groups = np.arange(CAND) // 64
    pp = np.column_stack([pos[:, groups == j].sum(1) for j in range(groups[-1] + 1)])
    pe = np.column_stack([exposure[:, groups == j].sum(1) for j in range(groups[-1] + 1)])
    global_ratio = (prior_pos + 30) / (prior_exposure + 30)
    gp = np.bincount(groups, weights=prior_pos)
    ge = np.bincount(groups, weights=prior_exposure)
    coarse = (pp + 8 * ((gp + 30) / (ge + 30))) / (pe + 8)
    ratio = (pos + 4 * coarse[:, groups] * global_ratio / ((gp + 30) / (ge + 30))[groups]) / (exposure + 4)
    return np.log(np.maximum(ratio, 1e-6)).astype(np.float32), np.log(global_ratio).astype(np.float32)


def features(split):
    tables = np.load(OUT / "tables.npz")
    m, h = ar(split, "m"), ar(split, "h")
    co, ho = offsets(m), offsets(h)
    assignment = np.load(f"artifacts/clusters/assign_{split}.npy", mmap_mode="r")
    he = ar(split, "history__item_id__embedding_idx")
    cl = ar(split, "cl")
    cat = ar(split, "category_id")
    hc = ar(split, "history__category_id")
    out = np.zeros((co[-1], 14), np.float32)
    cols = []
    for j, name in enumerate(("uniform", "position")):
        rel, prior = estimates(tables["click"], tables[name], tables["prior_click"], tables["prior_" + name])
        cols.extend(name + "_" + s for s in ("prior", "last", "recent", "long", "max", "top3", "category"))
        for i in range(len(m)):
            cs = slice(co[i], co[i + 1])
            hs = slice(ho[i], ho[i + 1])
            c = cl[cs]
            p = prior[c]
            result = out[cs, 7 * j : 7 * (j + 1)]
            result[:, 0] = p
            inds = he[hs]
            hist = np.where(inds >= 0, assignment[np.maximum(0, inds)], HIST - 1)
            unique = np.sort(np.unique(hist, return_index=True)[1])
            cats = hc[hs][unique]
            if len(unique):
                v = rel[hist[unique, None], c[None, :]] - p
                result[:, 1] = v[0]
                for col, tau in [(2, 8), (3, 96)]:
                    w = np.exp2(-unique / tau).astype(np.float32)
                    result[:, col] = (w / w.sum()) @ v
                result[:, 4] = v.max(0)
                top = min(3, len(v))
                result[:, 5] = np.partition(v, -top, axis=0)[-top:].mean(0)
                same = cats[:, None] == cat[cs][None, :]
                result[:, 6] = (v * same).sum(0) / np.maximum(same.sum(0), 1)
    np.save(OUT / f"{split}_features.npy", out)
    (OUT / "columns.json").write_text(json.dumps(cols))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fit", "val", "test"])
    a = p.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if a.stage == "fit":
        fit()
    else:
        features(a.stage)
