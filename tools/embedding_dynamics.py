"""Predict change in a user's embedding from their current history and candidate set.

The next user vector is available only as a train target. A second regression
on the clicked-item versus displayed-item contrast controls for direct click supervision.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from avito.data import embedding_table
from tools.session_factors import ar, norm

OUT = Path("runs/embedding-dynamics-v1")
DIM = 128


def endpoints(size):
    return np.r_[0, size.cumsum(dtype=np.int64)]


def masked_mean(v, valid):
    return (v * valid[:, :, None]).sum(1) / np.maximum(valid.sum(1, keepdims=True), 1).astype(np.float32)


class Inputs:
    def __init__(self, split):
        self.m, self.h = ar(split, "m"), ar(split, "h")
        self.co, self.ho = endpoints(self.m), endpoints(self.h)
        self.c, self.hi, self.user, self.src, self.typ = (
            ar(split, k)
            for k in (
                "item_id__embedding_idx",
                "history__item_id__embedding_idx",
                "user_embedding",
                "history__event_source",
                "history__event_type",
            )
        )
        self.table = embedding_table(Path("data/competition") / split)

    def vectors(self, idx):
        return norm(self.table[np.maximum(idx, 0)].astype(np.float32)) * (idx >= 0)[..., None]

    def batch(self, feeds):
        m, h = self.m[feeds], self.h[feeds]
        u = norm(self.user[feeds].astype(np.float32))
        start = endpoints(m)[:-1]
        groups = np.repeat(np.arange(len(feeds)), m)
        rr = np.repeat(self.co[feeds] - start, m) + np.arange(m.sum())
        c = self.vectors(self.c[rr])
        loc = np.r_[np.arange(24), np.arange(24, 96, 4), np.arange(96, 250, 12)]
        hr = np.minimum(
            self.ho[feeds, None] + np.minimum(loc, np.maximum(0, h[:, None] - 1)), len(self.hi) - 1
        )
        hv = self.vectors(self.hi[hr])
        present = (loc < h[:, None]) & (self.hi[hr] >= 0)
        view = masked_mean(hv, present & (self.typ[hr] == 1) & (self.src[hr] == 1))
        other = masked_mean(hv, present & ((self.typ[hr] != 1) | (self.src[hr] != 1)))
        recent = masked_mean(hv, present & (loc < 8))
        old = masked_mean(hv, present & (loc >= 24))
        mean = np.add.reduceat(c, start) / m[:, None].astype(np.float32)
        uc = np.einsum("ij,ij->i", u[groups], c)
        hc = np.einsum("ij,ij->i", norm(recent)[groups], c)

        def attentive(sim):
            w = np.exp(8 * (sim - np.repeat(np.maximum.reduceat(sim, start), m)))
            return np.add.reduceat(c * w[:, None], start) / np.add.reduceat(w, start)[:, None]

        fields = [u, recent, old, view, other, mean, attentive(uc), attentive(hc)]
        return np.column_stack(fields), c, rr, groups, start


def design(x, projection):
    z = x @ projection
    return np.column_stack([np.ones(len(x), np.float32), x, np.maximum(z, 0)])


def train():
    rng = np.random.default_rng(416)
    ds = Inputs("train")
    feeds = np.load("runs/aligned-actions-v1/feeds.npy")
    user, ts = ar("train", "user_id"), ar("train", "timestamp")
    order = np.lexsort((ts, user))
    nxt = np.full(len(order), -1, np.int32)
    nxt[order[:-1]] = order[1:]
    if (
        np.any(nxt[feeds] < 0)
        or np.any(user[nxt[feeds]] != user[feeds])
        or np.any(ts[nxt[feeds]] <= ts[feeds])
    ):
        raise ValueError("Unaligned next snapshot")
    y = ar("train", "target")
    # A deterministic user partition measures vector prediction on unseen train users.
    reserved = ((user[feeds].astype(np.uint64) * 2654435761) >> 15) % 19 == 0
    projection = rng.standard_normal((8 * DIM, 384), dtype=np.float32) / np.sqrt(np.float32(8))
    p = 1 + 8 * DIM + projection.shape[1]
    gram = np.zeros((p, p), np.float64)
    cross = np.zeros((p, 2 * DIM), np.float64)
    covariance = np.zeros((DIM, DIM), np.float64)
    hold_x, hold_y = [], []
    train_feeds = train_rows = 0
    for a in range(0, len(feeds), 512):
        f = feeds[a : a + 512]
        base, c, rr, g, start = ds.batch(f)
        x = design(base, projection)
        yy = y[rr].astype(np.float32)
        positive = np.add.reduceat(c * yy[:, None], start) / np.add.reduceat(yy, start)[:, None]
        item_mean = base[:, 5 * DIM : 6 * DIM]
        chosen = positive - item_mean
        future = norm(ds.user[nxt[f]].astype(np.float32)) - base[:, :DIM]
        target = np.column_stack([future, chosen])
        hold = reserved[a : a + len(f)]
        select = ~hold
        xx = x[select]
        gram += xx.T @ xx
        cross += xx.T @ target[select]
        # Within-slate covariance gives a metric for directions with different exposure.
        centered = (c - item_mean[g]) / np.sqrt(ds.m[f][g, None].astype(np.float32))
        centered = centered[select[g]]
        covariance += centered.T @ centered
        train_feeds += int(select.sum())
        train_rows += len(centered)
        hold_x.append(x[hold])
        hold_y.append(target[hold])
        if a % 102400 == 0:
            print("train snapshots", a, flush=True)
    reg = np.maximum(gram.diagonal() * 0.02, 1)
    reg[0] = 0.01
    w = np.linalg.solve(gram + np.diag(reg), cross).astype(np.float32)
    covariance /= train_feeds
    precision = np.linalg.inv(covariance + np.eye(DIM) * np.trace(covariance) / DIM * 0.25).astype(np.float32)
    precision /= np.trace(precision) / DIM
    xx, truth = np.concatenate(hold_x), np.concatenate(hold_y)
    pred = xx @ w
    diagnostic = {}
    for i, tag in enumerate(("displacement", "click_contrast")):
        target = truth[:, i * DIM : (i + 1) * DIM]
        prediction = pred[:, i * DIM : (i + 1) * DIM]
        prior = cross[0, i * DIM : (i + 1) * DIM] / train_feeds
        diagnostic[tag] = dict(
            r2_vs_train_mean=float(
                1 - np.square(prediction - target).sum() / np.square(prior - target).sum()
            ),
            cosine=float((norm(prediction) * norm(target)).sum(1).mean()),
        )
    np.savez(OUT / "model.npz", weight=w, projection=projection, precision=precision)
    stats = dict(
        training_feeds=train_feeds, training_rows=train_rows, probe_feeds=len(xx), diagnostics=diagnostic
    )
    (OUT / "fit.json").write_text(json.dumps(stats, indent=2))
    print(stats, flush=True)


def predict(split):
    ds = Inputs(split)
    model = np.load(OUT / "model.npz")
    result = np.empty((ds.co[-1], 6), np.float32)
    for a in range(0, len(ds.m), 384):
        fs = np.arange(a, min(a + 384, len(ds.m)))
        base, c, rr, g, _ = ds.batch(fs)
        z = design(base, model["projection"]) @ model["weight"]
        future, choice = np.split(z, 2, axis=1)
        for j, profile in enumerate([future, choice, base[:, :DIM] + future]):
            result[rr, 2 * j] = np.einsum("ij,ij->i", profile[g], c)
            result[rr, 2 * j + 1] = np.einsum("ij,ij->i", (profile @ model["precision"])[g], c)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite score")
    np.save(OUT / f"{split}_features.npy", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fit", "val", "test"])
    a = p.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if a.stage == "fit":
        train()
    else:
        predict(a.stage)
