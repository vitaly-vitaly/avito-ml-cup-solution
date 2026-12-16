"""Learn small metric-weighted updates to a frozen representation on chronological development folds."""

import json

import numpy as np
from scipy.special import expit, softmax

from tools.order_fingerprint import OUT
from tools.score_global_choices import OUT as SCORES
from tools.score_global_choices import ar, get_base, metric, paired, splits


def moments(hidden, b, y, m, use):
    size = hidden.shape[1]
    grad = np.zeros((2, size))
    gram = np.zeros((2, size, size))
    co = np.r_[0, m.cumsum()]
    discount = 1 / np.log2(2 + np.arange(m.max()))
    dc = np.r_[0, discount.cumsum()]
    feeds = np.flatnonzero(use)
    for a in range(0, len(feeds), 64):
        first, second = [], []
        for f in feeds[a : a + 64]:
            sl = slice(co[f], co[f + 1])
            h, logit, yy = hidden[sl], b[sl], y[sl]
            pos = np.flatnonzero(yy)
            neg = np.flatnonzero(yy == 0)
            if not len(pos) or not len(neg):
                continue
            ideal = dc[len(pos)]
            p = softmax(logit).astype(np.float32)
            centered = h - p @ h
            grad[0] += centered[pos].sum(0) / ideal
            first.append(centered * np.sqrt(p * len(pos) / ideal)[:, None])
            ranks = np.argsort(np.argsort(-logit, kind="stable"), kind="stable")
            weight = np.abs(discount[ranks[pos, None]] - discount[ranks[neg]]) / (ideal * len(neg))
            prob = expit(logit[neg] - logit[pos, None])
            d = (h[pos, None] - h[neg]).reshape(-1, size)
            grad[1] += (weight * prob).ravel() @ d
            second.append(d * np.sqrt(weight * prob * (1 - prob)).astype(np.float32).reshape(-1, 1))
        for j, parts in enumerate((first, second)):
            if parts:
                x = np.vstack(parts)
                gram[j] += x.T @ x
    return grad, gram


def run():
    dest = SCORES / "direct_L1_head"
    dest.mkdir(exist_ok=True)
    h = np.load(OUT / "val_L1_hidden.npy", mmap_mode="r")
    m, y = ar("val", "m"), ar("val", "target")
    _, hits = get_base("val")
    prior = np.load(SCORES / "sequence_ensemble/val_scores.npy")
    fit, tune, late = splits()
    fit &= ~np.logical_or.reduceat(hits, np.r_[0, m.cumsum()[:-1]])
    reference = metric(y, prior + 1e3 * hits, m)
    g, gram = moments(h, prior, y, m, fit)
    rows = np.repeat(tune, m)
    ht = h[rows]
    yt, mt, bt = y[rows], m[tune], (prior + 1e3 * hits)[rows]
    best = float(reference[tune].mean())
    chosen = None
    log = {}
    for j, name in enumerate(("list", "lambda")):
        diag = np.diag(gram[j])
        for ridge in (0.125, 0.5, 2.0):
            # The floor regularizes directions that are almost absent from the training folds.
            reg = ridge * np.maximum(diag, diag.mean() * 0.1)
            w = np.linalg.solve(gram[j] + np.diag(reg), g[j]).astype(np.float32)
            increment = ht @ w
            for scale in (0.125, 0.5, 1.0):
                n = float(metric(yt, bt + scale * increment, mt).mean())
                log[f"{name}/{ridge}/{scale}"] = n
                if n > best:
                    best, chosen = n, (name, ridge, scale, w * scale)
    w = np.zeros(h.shape[1], np.float32) if chosen is None else chosen[-1]
    pred = prior + h @ w
    val = metric(y, pred + 1e3 * hits, m)
    v026 = metric(y, get_base("val")[0] + 1e3 * hits, m)
    parts = {"all": m > 0, "tune": tune, "late": late}
    report = dict(
        base="sequence_ensemble",
        fit_feeds=int(fit.sum()),
        tune_scores=log,
        selected=None if chosen is None else chosen[:3],
        versus_previous={k: paired(val, reference, v) for k, v in parts.items()},
        versus_v026={k: paired(val, v026, v) for k, v in parts.items()},
    )
    np.save(dest / "weight.npy", w)
    np.save(dest / "val_scores.npy", pred)
    (dest / "report.json").write_text(json.dumps(report, indent=2))
    print(report["selected"], report["versus_previous"]["late"], flush=True)


if __name__ == "__main__":
    run()
