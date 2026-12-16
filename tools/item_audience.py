"""Estimate an item's ordinary audience and appeal using only historical train logs.

Training accumulates impression statistics and one history per known user. A
content regression predicts the same targets for cold listings. Query features
compare the current personalized values with the item's historical audience.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from avito.data import embedding_table
from tools.exposure_semantics import exposure_cell, fit_propensity
from tools.session_factors import ar, last_feeds, norm

OUT = Path("runs/item-audience-v1")
LOGS = ("f1", "f2", "f3", "f5")
N = 18


def offset(size):
    return np.r_[0, size.cumsum(dtype=np.int64)]


def grouped(keys, fields, stats):
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    starts = np.r_[0, np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1]
    keys = sorted_keys[starts]
    for j, x in fields.items():
        stats[keys, j] += np.add.reduceat(x[order], starts)


def fit():
    item, ce, m, y, pos = (
        ar("train", k) for k in ("item_id", "item_id__embedding_idx", "m", "target", "pos")
    )
    cie = offset(m)
    rng = np.random.default_rng(903)
    # Keep extra training items to learn how each target generalizes from content.
    sample = item[rng.integers(0, len(item), 2200000)]
    ids = np.unique(np.concatenate([sample, ar("val", "item_id"), ar("test", "item_id")]))
    key = np.full(
        max(int(ids.max()), int(item.max()), int(ar("train", "history__item_id").max())) + 1, -1, np.int32
    )
    key[ids] = np.arange(len(ids))
    stats = np.zeros((len(ids), N), np.float32)
    emb = np.full(len(ids), -1, np.int32)
    raw = [ar("train", k) for k in LOGS]
    propensity = fit_propensity()
    seen = 0
    for a in range(0, len(m), 20000):
        b = min(len(m), a + 20000)
        sl = slice(cie[a], cie[b])
        mm = m[a:b]
        ii = key[item[sl]]
        ix = np.flatnonzero(ii >= 0)
        ii = ii[ix]
        if not len(ix):
            continue
        k = np.add.reduceat(y[sl], offset(mm)[:-1])
        p = propensity[exposure_cell(pos[sl], mm)]
        p = p * np.repeat(k / np.add.reduceat(p, offset(mm)[:-1]), mm)
        maxpos = np.maximum.reduceat(pos[sl], offset(mm)[:-1])
        rank = (pos[sl][ix] + 0.5) / (np.repeat(maxpos, mm)[ix] + 1.0)
        fields = {
            0: np.ones(len(ix), np.float32),
            1: y[sl][ix].astype(np.float32),
            2: p[ix],
            3: rank.astype(np.float32),
        }
        for j, raw_col in enumerate(raw):
            v = raw_col[sl][ix].astype(np.float32)
            fields[4 + j] = v
            fields[8 + j] = v * v
        grouped(ii, fields, stats)
        e = ce[sl][ix]
        ok = e >= 0
        emb[ii[ok]] = e[ok]
        seen += len(ix)
    print("matched training exposures", seen, flush=True)
    feeds = last_feeds()
    h = ar("train", "h")
    ho = offset(h)
    hist, typ, src = (ar("train", "history__" + k) for k in ("item_id", "event_type", "event_source"))
    for chunk in np.array_split(feeds, (len(feeds) + 11999) // 12000):
        lens = h[chunk]
        loc = np.arange(lens.sum()) - np.repeat(offset(lens)[:-1], lens)
        rr = np.repeat(ho[chunk], lens) + loc
        codes = key[hist[rr]]
        keep = codes >= 0
        if not keep.any():
            continue
        codes = codes[keep]
        rr = rr[keep]
        loc = loc[keep]
        f = np.repeat(np.arange(len(chunk)), lens)[keep]
        pair = (f.astype(np.int64) << 32) + codes
        order = np.argsort(pair, kind="stable")
        pairs = pair[order]
        st = np.r_[0, np.flatnonzero(pairs[1:] != pairs[:-1]) + 1]
        ii = codes[order[st]]
        n = np.diff(np.r_[st, len(rr)])
        first = loc[order[st]]
        last = loc[order[st + n - 1]]
        fields = {
            12: np.ones(len(ii), np.float32),
            13: np.maximum.reduceat((src[rr][order] == 1).astype(np.float32), st),
            14: np.maximum.reduceat((typ[rr][order] != 1).astype(np.float32), st),
            15: (n > 1).astype(np.float32),
            16: (last - first >= n + 2).astype(np.float32),
            17: (first < 16).astype(np.float32),
        }
        grouped(ii, fields, stats)
    # Shrunk targets are defined even for history-only or exposure-only items.
    n = stats[:, 0]
    hc = stats[:, 12]
    mean = stats.sum(0, dtype=np.float64)

    def rate(col, den, prior, prior_mean):
        return (stats[:, col] + prior * prior_mean) / (den + prior)

    fields = [np.log((stats[:, 1] + 2) / (stats[:, 2] + 2)), rate(3, n, 4, mean[3] / mean[0])]
    for j in range(4):
        mu = rate(4 + j, n, 4, mean[4 + j] / mean[0])
        var = rate(8 + j, n, 4, mean[8 + j] / mean[0]) - mu * mu
        fields.extend([mu, np.sqrt(np.maximum(var, 0.001))])
    fields.extend(rate(j, hc, 4, mean[j] / mean[12]) for j in range(13, 18))
    fields.append(np.log((hc + 5) / (n + 5)))
    targets = np.column_stack(fields).astype(np.float32)
    # Only historical train vectors are used in fitting the cold-start projection.
    table = embedding_table(Path("data/competition/train"))
    eligible = np.flatnonzero((emb >= 0) & (n >= 5))
    sel = rng.choice(eligible, min(450000, len(eligible)), replace=False)
    hidden = rng.standard_normal((128, 384), dtype=np.float32)
    x = design(table[emb[sel]], hidden)
    w = np.linalg.solve(x.T @ x + np.eye(x.shape[1], dtype=np.float32) * 12, x.T @ targets[sel])
    np.savez(OUT / "content.npz", hidden=hidden, weight=w)
    for name, val in [("ids", ids), ("counts", stats[:, [0, 12]]), ("targets", targets)]:
        np.save(OUT / f"{name}.npy", val)
    (OUT / "fit.json").write_text(
        json.dumps(
            dict(
                train_exposures=len(item),
                matched_exposures=seen,
                users_and_anonymous_feeds=len(feeds),
                output_items=len(ids),
                content_training_items=len(sel),
            )
        )
    )


def design(x, hidden):
    v = norm(x.astype(np.float32))
    return np.column_stack([v, np.maximum(v @ hidden, 0), np.ones(len(x), np.float32)])


def features(split):
    ids, counts, target = (np.load(OUT / f"{s}.npy", mmap_mode="r") for s in ("ids", "counts", "targets"))
    proj = np.load(OUT / "content.npz")
    item = ar(split, "item_id")
    idx = ar(split, "item_id__embedding_idx")
    tab = embedding_table(Path("data/competition") / split)
    raw = [ar(split, k) for k in LOGS]
    out = None
    for a in range(0, len(item), 30000):
        sl = slice(a, min(len(item), a + 30000))
        ii = np.searchsorted(ids, item[sl])
        e = idx[sl]
        if not np.array_equal(ids[ii], item[sl]):
            raise ValueError("missing ID")
        vec = tab[np.maximum(e, 0)]
        vec[e < 0] = 0
        prior = design(vec, proj["hidden"]) @ proj["weight"]
        n, h = counts[ii].T
        mixing = np.column_stack(
            [
                np.repeat((n / (n + 5))[:, None], 10, axis=1),
                np.repeat((h / (h + 5))[:, None], 5, axis=1),
                ((n + h) / (n + h + 10)),
            ]
        )
        mix = mixing * target[ii] + (1 - mixing) * prior
        col = [np.log1p(n), np.log1p(h), *prior.T, *mix.T]
        for j, d in enumerate(raw):
            col.append(np.clip((d[sl] - mix[:, 2 + 2 * j]) / np.maximum(0.05, mix[:, 3 + 2 * j]), -8, 8))
        x = np.column_stack(col)
        if out is None:
            out = np.lib.format.open_memmap(
                OUT / f"{split}_features.npy", mode="w+", dtype=np.float32, shape=(len(item), x.shape[1])
            )
        out[sl] = x
    print(split, "scores for", len(item), "items", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fit", "val", "test"])
    a = p.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if a.stage == "fit":
        fit()
    else:
        features(a.stage)
