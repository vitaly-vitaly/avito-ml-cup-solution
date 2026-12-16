"""Fit collaborative item factors from short, deduplicated train-history windows.

Run from the project root with `python -m tools.session_factors`.
Validation/test item IDs restrict the output vocabulary. Their events and labels
never contribute counts or co-occurrences to the fitted model.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg import eigh, qr

from avito.data import embedding_table

ROOT = Path("artifacts/nn")
DEFAULT = Path("runs/session-factors-v1")


def ar(split, key):
    return np.load(ROOT / split / f"{key}.npy", mmap_mode="r")


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def last_feeds():
    users, ts = ar("train", "user_id"), ar("train", "timestamp")
    order = np.lexsort((ts, users))
    keep = np.r_[users[order][:-1] != users[order][1:], True] | (users[order] == 0)
    return np.sort(order[keep])


def windows(feeds, width=48):
    history = ar("train", "history__item_id")
    h = ar("train", "h")
    offsets = np.r_[0, h.cumsum()]
    for chunk in np.array_split(feeds, max(1, (len(feeds) + 9999) // 10000)):
        size = h[chunk]
        local = np.arange(size.sum()) - np.repeat(np.cumsum(size) - size, size)
        items = history[np.repeat(offsets[chunk], size) + local]
        blocks = (size + width - 1) // width
        row = np.repeat(np.cumsum(blocks) - blocks, size) + local // width
        n = int(blocks.sum())
        packed = (row.astype(np.int64) << 32) | items.astype(np.int64)
        keys = np.unique(packed[items > 0])
        yield (keys >> 32).astype(np.int32), keys.astype(np.int32), n


def incid(rows, cols, n, size):
    keep = cols >= 0
    counts = np.bincount(rows[keep], minlength=n)
    return sparse.csr_matrix(
        (np.ones(keep.sum(), np.float32), cols[keep], np.r_[0, counts.cumsum()]), shape=(n, size)
    )


def fit(out, rank, n_anchor):
    history = ar("train", "history__item_id")
    target_ids = np.unique(
        np.concatenate([ar(s, k) for s in ("val", "test") for k in ("item_id", "history__item_id")])
    )
    domain = max(int(history.max()), int(target_ids.max())) + 1
    feeds = last_feeds()
    counts = np.zeros(domain, np.int32)
    n_windows = 0
    for _, item, n in windows(feeds):
        np.add.at(counts, item, 1)
        n_windows += n
    anchors = np.sort(np.argpartition(counts, -n_anchor)[-n_anchor:].astype(np.int32))
    code = np.full(domain, -1, np.int32)
    code[anchors] = np.arange(n_anchor)
    degree = counts[anchors].astype(np.float32)
    print("history windows", n_windows, "anchors", n_anchor, "min support", degree.min(), flush=True)
    parts = [incid(row, code[item], n, n_anchor) for row, item, n in windows(feeds)]
    graph = sparse.vstack(parts, format="csr")
    del parts
    lens = np.diff(graph.indptr)
    graph.data *= np.repeat(1 / np.sqrt(np.maximum(lens, 1)).astype(np.float32), lens)
    graph.data *= (1 / np.sqrt(degree + 15))[graph.indices]
    print("anchor matrix", graph.shape, graph.nnz, flush=True)
    # A @ Q and A.T @ Y in strips bound scratch memory independently of session count.
    strips = []
    for i in range(0, graph.shape[0], 350_000):
        strip = graph[i : i + 350_000]
        strips.append((strip, strip.T.tocsr()))
    del graph

    def gram(q, blocks):
        result = np.zeros_like(q)
        for g, gt in blocks:
            result += gt @ (g @ q)
        return result

    rng = np.random.default_rng(3041)
    q = rng.standard_normal((n_anchor, rank + 12), dtype=np.float32)
    for i in range(6):
        q = qr(gram(q, strips), mode="economic", check_finite=False)[0]
        print("subspace iteration", i + 1, flush=True)
    ev, rot = eigh(q.T @ gram(q, strips))
    basis = np.ascontiguousarray(q @ rot[:, -(rank + 1) : -1][:, ::-1])  # skip the popularity direction
    del strips, q
    landmark = norm(basis)
    target_code = np.full(domain, -1, np.int32)
    target_code[target_ids] = np.arange(len(target_ids))
    total = np.zeros((len(target_ids), rank), np.float32)
    evidence = np.zeros(len(target_ids), np.float32)
    for row, item, n in windows(feeds):
        g = incid(row, code[item], n, n_anchor)
        # Mean direction of landmarks in the window. Anchor items use their direct factors below.
        context = norm(g @ landmark)
        has_context = (np.diff(g.indptr) > 0).astype(np.float32)
        target = incid(row, target_code[item], n, len(target_ids))
        used = np.unique(target.indices)
        if not len(used):
            continue
        target.indices = np.searchsorted(used, target.indices).astype(np.int32)
        compact = sparse.csr_matrix((target.data, target.indices, target.indptr), shape=(n, len(used)))
        total[used] += compact.T @ context
        evidence[used] += compact.T @ has_context
    known = code[target_ids] >= 0
    total[known] = landmark[code[target_ids[known]]]
    evidence[known] = counts[target_ids[known]]
    np.save(out / "item_ids.npy", target_ids)
    np.save(out / "support.npy", evidence)
    np.save(out / "vectors.npy", norm(total).astype(np.float16))
    (out / "fit.json").write_text(
        json.dumps(
            dict(
                train_feeds=len(feeds),
                windows=n_windows,
                anchors=n_anchor,
                rank=rank,
                min_anchor_support=int(degree.min()),
                eigenvalues=ev[-(rank + 1) :].tolist(),
            )
        )
    )


def project_content(split, ids, support, factors, seed=42):
    # Fit ridge on a disjoint train-time source of supervision: the CF factors above.
    # Sample unique IDs, once each; using split-local embeddings needs no interaction labels.
    emb = embedding_table(Path("data/competition") / split)
    items = np.concatenate([ar(split, k) for k in ("item_id", "history__item_id")])
    idx = np.concatenate(
        [ar(split, k) for k in ("item_id__embedding_idx", "history__item_id__embedding_idx")]
    )
    ok = idx >= 0
    unique, first = np.unique(items[ok], return_index=True)
    cc = np.searchsorted(ids, unique)
    ix = idx[ok][first]
    train = np.flatnonzero(support[cc] >= 4)
    rng = np.random.default_rng(seed)
    sel = rng.choice(train, min(400000, len(train)), replace=False)
    x = norm(emb[ix[sel]].astype(np.float32))
    # Nonlinear random features give content-near items similar fallback profiles.
    hidden = rng.standard_normal((128, 256), dtype=np.float32)

    def design(v):
        return np.column_stack([v, np.maximum(v @ hidden, 0), np.ones(len(v), np.float32)])

    xx = design(x)
    ridge = xx.T @ xx + np.eye(xx.shape[1], dtype=np.float32) * 8
    weight = np.linalg.solve(ridge, xx.T @ factors[cc[sel]].astype(np.float32))
    result = np.zeros((len(ids), factors.shape[1]), np.float16)
    for rows in np.array_split(np.arange(len(cc)), max(1, len(cc) // 32000)):
        result[cc[rows]] = norm(design(norm(emb[ix[rows]].astype(np.float32))) @ weight).astype(np.float16)
    return result


def features(out, split):
    ids, sup, factors = (np.load(out / f"{k}.npy", mmap_mode="r") for k in ("item_ids", "support", "vectors"))
    pred = project_content(split, ids, sup, factors)
    m, h = ar(split, "m"), ar(split, "h")
    co, ho = np.r_[0, m.cumsum()], np.r_[0, h.cumsum()]
    cand = np.searchsorted(ids, ar(split, "item_id"))
    hist = np.searchsorted(ids, ar(split, "history__item_id"))
    categories, hc = ar(split, "category_id"), ar(split, "history__category_id")
    cols = []
    result = np.zeros((len(cand), 17), np.float32)
    for i in range(len(m)):
        cs, hs = slice(co[i], co[i + 1]), slice(ho[i], ho[i + 1])
        c = cand[cs]
        unique = np.sort(np.unique(hist[hs], return_index=True)[1])
        history = hist[hs][unique]
        w = (sup[c] / (sup[c] + 4))[:, None]
        hw = (sup[history] / (sup[history] + 4))[:, None]
        cols = ["log_support"]
        result[cs, 0] = np.log1p(sup[c])
        for j, (name, cv, hv) in enumerate(
            [
                ("cf", factors[c], factors[history]),
                ("content", pred[c], pred[history]),
                (
                    "hybrid",
                    norm(w * factors[c] + (1 - w) * pred[c]),
                    norm(hw * factors[history] + (1 - hw) * pred[history]),
                ),
            ]
        ):
            cv = cv.astype(np.float32)
            col = 1 + j * 5
            cols.extend(name + "_" + k for k in ("mean", "recent", "max", "top3", "category"))
            if len(history):
                sim = cv @ hv.astype(np.float32).T
                result[cs, col] = sim.mean(1)
                decay = np.exp2(-unique / 16).astype(np.float32)
                result[cs, col + 1] = sim @ (decay / decay.sum())
                result[cs, col + 2] = sim.max(1)
                top = min(3, len(history))
                result[cs, col + 3] = np.partition(sim, -top, axis=1)[:, -top:].mean(1)
                same = hc[hs][unique][None, :] == categories[cs][:, None]
                result[cs, col + 4] = (sim * same).sum(1) / np.maximum(same.sum(1), 1)
            if name == "hybrid":
                result[cs, 16] = cv @ ((cv.sum(0)) / max(1, len(c)))
    cols.append("hybrid_feed_density")
    np.save(out / f"{split}_features.npy", result)
    (out / "columns.json").write_text(json.dumps(cols))
    print(split, "rows", len(cand), "collaborative coverage", (sup[cand] > 0).mean(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "val", "test"])
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--rank", type=int, default=48)
    parser.add_argument("--anchors", type=int, default=80000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "fit":
        fit(args.out, args.rank, args.anchors)
    else:
        features(args.out, args.stage)
