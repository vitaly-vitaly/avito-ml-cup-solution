"""Infer hidden item attributes from repeated, personalized numerical observations.

Fit uses only train feature values. Current-slate values can condition the
representation at scoring time. Masked reconstruction excludes the scored
candidate and reports only held observations. No click labels enter the factors.
"""

import argparse
import ctypes
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from avito.data import embedding_table
from tools.session_factors import ar, norm

ROOT = Path("runs/latent-attributes-v1")
RANK = 4


def options(field):
    if field == "f1":
        return 1 / 56, 8.0
    return 1 / 64, 4.0


def usable(v, field):
    b, _ = options(field)
    return (v > b + 0.00035) & (v < 1 - b - 0.00035)


def compiled(root):
    src = Path(__file__).with_name("latent_als.cpp")
    lib = root / "latent_als.so"
    if not lib.exists() or lib.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(["g++", "-O3", "-fopenmp", "-shared", "-fPIC", str(src), "-o", str(lib)], check=True)
    return ctypes.CDLL(str(lib.resolve())).solve_rows


def solve(kernel, g, factor, bias_reg, factor_reg, threads):
    if g.indices.dtype != np.int32 or g.indptr.dtype != np.int32 or g.data.dtype != np.float32:
        raise ValueError("Unexpected sparse matrix format")
    result = np.empty((g.shape[0], RANK + 1), np.float32)

    def ptr(v):
        return ctypes.c_void_p(v.ctypes.data)

    kernel(
        g.shape[0],
        ptr(g.indptr),
        ptr(g.indices),
        ptr(g.data),
        ptr(factor),
        ptr(result),
        ctypes.c_float(bias_reg),
        ctypes.c_float(factor_reg),
        threads,
    )
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite factor")
    return result


def group_ids(field):
    m = ar("train", "m")
    co = np.r_[0, m.cumsum()]
    cat = ar("train", "category_id")
    groups = np.empty(co[-1], np.int32)
    total = 0
    for start in range(0, len(m), 20000):
        end = min(start + 20000, len(m))
        sl = slice(co[start], co[end])
        f = np.repeat(np.arange(end - start, dtype=np.int32), m[start:end])
        if field == "f1":
            _, f = np.unique(64 * f + cat[sl], return_inverse=True)
        groups[sl] = f + total
        total += int(f[-1]) + 1 if field == "f2" else int(f.max()) + 1
    return groups, total


def design(vec, hidden):
    x = norm(vec.astype(np.float32))
    return np.column_stack([np.ones(len(x), np.float32), x, np.maximum(x @ hidden, 0)])


def fit(field, dest, threads, epochs):
    rng = np.random.default_rng(974)
    kernel = compiled(dest)
    counts = np.load("artifacts/statistics/item_count.npy", mmap_mode="r")[-1]
    anchors = np.flatnonzero(counts >= 20).astype(np.int32)
    target_ids = np.unique(
        np.concatenate(
            [ar(s, k) for s in ("val", "test") for k in ("item_id", "history__item_id")]
            + [rng.choice(anchors, min(400000, len(anchors)), replace=False)]
        )
    )
    ids = ar("train", "item_id")
    values = ar("train", field)
    code = np.full(max(len(counts), int(target_ids[-1]) + 1), -1, np.int32)
    code[anchors] = np.arange(len(anchors))
    groups, n_group = group_ids(field)
    mask = usable(values, field) & (code[ids] >= 0)
    _, scale = options(field)
    matrix = csr_matrix(
        ((values[mask].astype(np.float32) - 0.5) * scale, (groups[mask], code[ids[mask]])),
        shape=(n_group, len(anchors)),
        dtype=np.float32,
    )
    del mask
    transpose = matrix.T.tocsr()
    print(field, "anchor observations", matrix.nnz, "groups", n_group, "items", len(anchors), flush=True)
    anchor_vec = rng.normal(0, 0.25, (len(anchors), RANK + 1)).astype(np.float32)
    anchor_vec[:, 0] = 0
    for epoch in range(epochs):
        started = time.monotonic()
        user = solve(kernel, matrix, anchor_vec, 0.02, 1.8, threads)
        anchor_vec = solve(kernel, transpose, user, 1.0, 2.0, threads)
        print(field, "epoch", epoch + 1, "seconds", round(time.monotonic() - started, 1), flush=True)
    user = solve(kernel, matrix, anchor_vec, 0.02, 1.8, threads)
    group_support = np.diff(matrix.indptr)
    anchor_support = np.diff(transpose.indptr)
    del matrix, transpose
    code[:] = -1
    code[target_ids] = np.arange(len(target_ids))
    # Repeated items with sparse support use the same train-only query factors.
    mask = usable(values, field) & (code[ids] >= 0) & (group_support[groups] >= 3)
    observed = csr_matrix(
        ((values[mask].astype(np.float32) - 0.5) * scale, (code[ids[mask]], groups[mask])),
        shape=(len(target_ids), n_group),
        dtype=np.float32,
    )
    factors = solve(kernel, observed, user, 1.0, 2.0, threads)
    support = np.diff(observed.indptr).copy()
    del observed, groups, mask, user
    overlap = code[anchors] >= 0
    factors[code[anchors[overlap]]] = anchor_vec[overlap]
    support[code[anchors[overlap]]] = anchor_support[overlap]
    # Map to train content embeddings without crossing split-specific tables.
    embidx = np.full(len(target_ids), -1, np.int32)
    ix = ar("train", "item_id__embedding_idx")
    for a in range(0, len(ids), 3000000):
        c = code[ids[a : a + 3000000]]
        e = ix[a : a + 3000000]
        good = (c >= 0) & (e >= 0)
        embidx[c[good]] = e[good]
    ok = np.flatnonzero((support >= 10) & (embidx >= 0))
    train = rng.choice(ok, min(450000, len(ok)), replace=False)
    hidden = rng.standard_normal((128, 320), dtype=np.float32)
    x = design(embedding_table(Path("data/competition/train"))[embidx[train]], hidden)
    reg = np.eye(x.shape[1], dtype=np.float32) * 10
    weight = np.linalg.solve(x.T @ x + reg, x.T @ factors[train])
    for name, v in [("ids", target_ids), ("support", support), ("factors", factors)]:
        np.save(dest / f"{name}.npy", v)
    np.savez(dest / "content.npz", hidden=hidden, weight=weight)
    (dest / "model.json").write_text(
        json.dumps(
            dict(
                field=field,
                rank=RANK,
                epochs=epochs,
                anchors=len(anchors),
                groups=n_group,
                source="train_only",
                training_content_items=len(train),
            )
        )
    )


def profiles(split, prefix, dest):
    ids, sup, vec = (np.load(dest / f"{k}.npy", mmap_mode="r") for k in ("ids", "support", "factors"))
    net = np.load(dest / "content.npz")
    e = ar(split, prefix + "item_id__embedding_idx")
    code = np.searchsorted(ids, ar(split, prefix + "item_id"))
    table = embedding_table(Path("data/competition") / split)
    out = np.empty((len(code), RANK + 1), np.float32)
    support = sup[code]
    for a in range(0, len(code), 32000):
        sl = slice(a, min(a + 32000, len(code)))
        ix = e[sl]
        raw = table[np.maximum(ix, 0)]
        raw[ix < 0] = 0
        fallback = design(raw, net["hidden"]) @ net["weight"]
        w = (support[sl] / (support[sl] + 4))[:, None]
        out[sl] = w * vec[code[sl]] + (1 - w) * fallback
    return out, support


def query_vector(items, values, known):
    v = items[known].copy()
    v[:, 0] = 1.0
    a = v.T @ v + np.diag([0.02] + [1.8] * RANK)
    b = v.T @ (values[known] - items[known, 0])
    return np.linalg.solve(a, b).astype(np.float32)


def features(field, split, dest):
    cand, sup = profiles(split, "", dest)
    history, _ = profiles(split, "history__", dest)
    m, h = ar(split, "m"), ar(split, "h")
    co, ho = np.r_[0, m.cumsum()], np.r_[0, h.cumsum()]
    raw = ar(split, field)
    cat, hcat = ar(split, "category_id"), ar(split, "history__category_id")
    ids, hids = ar(split, "item_id"), ar(split, "history__item_id")
    _, scale = options(field)
    result = np.zeros((len(cand), 18), np.float32)
    # sums of squared errors against an intercept and an intercept+item-bias control
    diag = np.zeros(5)
    for i in range(len(m)):
        cs = slice(co[i], co[i + 1])
        hs = slice(ho[i], ho[i + 1])
        ixh = np.sort(np.unique(hids[hs], return_index=True)[1])
        cv = cand[cs]
        hv = history[hs][ixh]
        ht = hcat[hs][ixh]
        cc = cat[cs]
        val = (raw[cs].astype(np.float32) - 0.5) * scale
        mask = usable(raw[cs], field)
        groups = np.unique(cc) if field == "f1" else [None]
        local = result[cs]
        for c in groups:
            sub = np.flatnonzero(cc == c) if c is not None else np.arange(len(cc))
            vv = cv[sub]
            v = val[sub]
            good = mask[sub]
            if good.sum() == 0:
                continue
            q = query_vector(vv, v, good)
            expected = q[0] + vv[:, 0] + vv[:, 1:] @ q[1:]
            # Half of each group is masked for measuring unseen-value reconstruction.
            # Hash global item ID so a duplicate observation cannot straddle the split.
            observed = good & (((ids[cs][sub].astype(np.uint64) * 2654435761) >> 16) & 1).astype(bool)
            held = good & ~observed
            if observed.sum() >= 3 and held.any():
                qu = query_vector(vv, v, observed)
                predicted = qu[0] + vv[held, 0] + vv[held, 1:] @ qu[1:]
                target = v[held]
                simple = v[observed].mean()
                bias = (v[observed] - vv[observed, 0]).mean() + vv[held, 0]
                diag += np.array(
                    [
                        len(target),
                        np.sum((target - simple) ** 2),
                        np.sum((target - bias) ** 2),
                        np.sum((target - predicted) ** 2),
                        np.sum(np.abs(target - predicted)),
                    ]
                )
            local[sub, 0] = np.log1p(sup[cs][sub])
            local[sub, 1] = vv[:, 0]
            local[sub, 2] = np.linalg.norm(vv[:, 1:], axis=1)
            local[sub, 3] = expected
            local[sub, 4] = v - expected
            local[sub, 5] = v - v[good].mean()
            local[sub, 6] = np.linalg.norm(q[1:])
            hh = np.flatnonzero(ht == c) if c is not None else np.arange(len(ht))
            if not len(hh):
                continue
            hist = hv[hh]
            hv_prop = q[0] + hist[:, 0] + hist[:, 1:] @ q[1:]
            w = np.exp2(-ixh[hh] / 24.0).astype(np.float32)
            w /= w.sum()
            gap = np.abs(v[:, None] - hv_prop)
            local[sub, 7] = gap.min(1)
            local[sub, 8] = gap @ w
            local[sub, 9] = np.abs(expected[:, None] - hv_prop) @ w
            local[sub, 10] = (gap < 0.08 * scale) @ w
            # Condition the candidate vector on its actual attribute in the current slate.
            attr = np.r_[1.0, q[1:]].astype(np.float32)
            updated = vv + ((v - expected) / (attr @ attr + 1 + np.log1p(sup[cs][sub])))[:, None] * attr
            dist = np.sqrt(np.maximum(((updated[:, None, :] - hist) ** 2).sum(2), 0))
            local[sub, 11] = dist.min(1)
            local[sub, 12] = dist @ w
            local[sub, 13] = np.abs(updated[:, 0, None] - hist[:, 0]).min(1)
            local[sub, 14] = np.abs(updated[:, 0, None] - hist[:, 0]) @ w
            local[sub, 15] = v - np.sum(hv_prop * w)
            local[sub, 16] = np.log1p(len(hh))
            local[sub, 17] = gap[:, 0]
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite features")
    np.save(dest / f"{split}_features.npy", result)
    report = dict(
        rows=int(diag[0]),
        rmse_query_only=np.sqrt(diag[1] / diag[0]) / scale,
        rmse_with_item_bias=np.sqrt(diag[2] / diag[0]) / scale,
        rmse_full=np.sqrt(diag[3] / diag[0]) / scale,
        mae_full=diag[4] / diag[0] / scale,
        candidate_coverage=float(np.mean(sup > 0)),
    )
    (dest / f"{split}_reconstruction.json").write_text(json.dumps(report, indent=2))
    print(field, split, report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fit", "val", "test"])
    p.add_argument("--field", choices=["f1", "f2"], required=True)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--epochs", type=int, default=8)
    a = p.parse_args()
    dest = ROOT / a.field
    dest.mkdir(parents=True, exist_ok=True)
    if a.stage == "fit":
        fit(a.field, dest, a.threads, a.epochs)
    else:
        features(a.field, a.stage, dest)
