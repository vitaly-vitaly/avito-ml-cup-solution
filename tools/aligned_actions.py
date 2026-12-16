"""Train a ranking head with action labels recovered from successive train histories."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tools.semantic_sequence import Inputs, Ranker, off
from tools.session_factors import ar

OUT = Path("runs/aligned-actions-v1")
SOURCE = Path("runs/semantic-sequence-v1")
ARMS = ("binary", "actions", "shuffle")
WIDTH = 17
MISSING = -1


def prepare():
    user, ts, sizes, h = [ar("train", k) for k in ("user_id", "timestamp", "m", "h")]
    items, history, typ, src, target = [
        ar("train", k)
        for k in ("item_id", "history__item_id", "history__event_type", "history__event_source", "target")
    ]
    co, ho = off(sizes), off(h)
    # Exclude the named evaluation users from this fine-tuning corpus.
    excluded = np.unique(np.concatenate([ar(s, "user_id") for s in ("val", "test")]))
    order = np.lexsort((ts, user))
    prev, nxt = order[:-1], order[1:]
    pairs = (user[prev] > 0) & (user[prev] == user[nxt]) & (ts[prev] < ts[nxt])
    pairs &= ~np.isin(user[prev], excluded)
    prev, nxt = prev[pairs], nxt[pairs]
    rng = np.random.default_rng(12344)
    rows = np.empty((len(prev), WIDTH), dtype=np.int32)
    codes = np.full(rows.shape, MISSING, np.int8)
    feeds = np.empty(len(prev), dtype=np.int32)
    count = 0
    for f, n in zip(prev, nxt):
        old = history[ho[f] : ho[f + 1]]
        new = history[ho[n] : ho[n + 1]]
        if len(old) < 12:
            continue
        matches = np.flatnonzero(new == old[0])
        k = next(
            (int(j) for j in matches if j + 12 <= len(new) and np.array_equal(new[j : j + 12], old[:12])), 0
        )
        if k == 0:
            continue
        yy = target[co[f] : co[f + 1]]
        positive, negative = np.flatnonzero(yy), np.flatnonzero(yy == 0)
        if not len(positive) or not len(negative):
            continue
        rr = (
            co[f]
            + np.r_[rng.choice(positive), rng.choice(negative, WIDTH - 1, replace=len(negative) < WIDTH - 1)]
        )
        ids, rev_ix = np.unique(new[:k][::-1], return_index=True)
        loc = np.searchsorted(ids, items[rr]).clip(max=len(ids) - 1)
        hit = ids[loc] == items[rr]
        t = typ[ho[n] + k - 1 - rev_ix[loc[hit]]]
        s = src[ho[n] + k - 1 - rev_ix[loc[hit]]]
        # The most frequent combinations each have their own head output.
        codes[count, hit] = np.select(
            [
                (t == 1) & (s == 1),
                (t == 3) & (s == 0),
                (t == 2) & (s == 0),
                (t == 4) & (s == 1),
                s == 0,
                s == 1,
            ],
            np.arange(6),
            default=6,
        )
        rows[count] = rr
        feeds[count] = f
        count += 1
    feeds, rows, codes = feeds[:count], rows[:count], codes[:count]
    # Order by storage block, then scramble the blocks during training.
    order = np.argsort(feeds)
    feeds, rows, codes = feeds[order], rows[order], codes[order]
    other = codes.copy()
    for sl in (slice(0, 1), slice(1, None)):
        sub = other[:, sl]
        valid = sub >= 0
        sub[valid] = rng.permutation(sub[valid])
    if not np.all(target[rows[:, 0]] == 1) or np.any(target[rows[:, 1:]]):
        raise ValueError("Incorrect primary training labels")
    for key, val in (("rows", rows), ("feeds", feeds), ("codes", codes), ("shuffled", other)):
        np.save(OUT / f"{key}.npy", val)
    stats = dict(
        eligible_pairs=len(prev),
        feeds=count,
        distinct_users=int(np.unique(user[feeds]).size),
        observed_positive=int(np.sum(codes[:, 0] >= 0)),
        observed_negative=int(np.sum(codes[:, 1:] >= 0)),
        counts=np.bincount(codes[codes >= 0], minlength=7).tolist(),
    )
    (OUT / "training.json").write_text(json.dumps(stats, indent=2))
    print(stats, flush=True)


class ActionRanker(Ranker):
    def __init__(self):
        super().__init__()
        self.action = nn.Linear(32, 7)

    def enable_heads(self):
        self.click = self.head[-1]
        self.head = self.head[:-1]

    def scores(self, inputs):
        hidden = self.score(*inputs)
        return self.click(hidden).squeeze(-1), self.action(hidden)


def initialize():
    model = ActionRanker()
    missing, extra = model.load_state_dict(torch.load(SOURCE / "uniform.pt", weights_only=True), strict=False)
    if set(missing) != {"action.weight", "action.bias"} or extra:
        raise ValueError("Unexpected input checkpoint")
    model.enable_heads()
    return model


def train(arm, batch):
    rng = np.random.default_rng(3904)
    torch.manual_seed(3904)
    model = initialize()
    feeds, rows = [np.load(OUT / f"{k}.npy", mmap_mode="r") for k in ("feeds", "rows")]
    codes = np.load(OUT / ("shuffled.npy" if arm == "shuffle" else "codes.npy"), mmap_mode="r")
    ds = Inputs("train")
    opt = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.015)
    chunks = np.array_split(np.arange(len(feeds)), (len(feeds) + 4095) // 4096)
    steps = 0
    start = time.monotonic()
    for part in rng.permutation(len(chunks)):
        for ix in np.array_split(rng.permutation(chunks[part]), (len(chunks[part]) + batch - 1) // batch):
            score, logits = model.scores(ds.batch(feeds[ix], rows[ix]))
            loss = -score.log_softmax(1)[:, 0].mean()
            if arm != "binary":
                label = torch.from_numpy(codes[ix].astype(np.int64))
                loss = loss + 0.3 * F.cross_entropy(
                    logits.flatten(0, 1), label.flatten(), ignore_index=MISSING
                )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3)
            opt.step()
            steps += 1
            if steps % 300 == 0:
                print(arm, steps, round(float(loss.detach()), 3), int(time.monotonic() - start), flush=True)
    torch.save(model.state_dict(), OUT / f"{arm}.pt")
    print(arm, "finished", steps, flush=True)


@torch.no_grad()
def predict(arm, split):
    model = ActionRanker()
    model.enable_heads()
    model.load_state_dict(torch.load(OUT / f"{arm}.pt", weights_only=True))
    model.eval()
    ds = Inputs(split)
    m = ar(split, "m")
    result = np.empty(ds.co[-1], np.float32)
    order = np.argsort(m)
    for i in range(0, len(m), 64):
        fs = order[i : i + 64]
        col = np.arange(m[fs].max())
        rr = ds.co[fs, None] + np.minimum(col, m[fs, None] - 1)
        ok = col < m[fs, None]
        scores, _ = model.scores(ds.batch(fs, rr))
        result[rr[ok]] = scores.numpy()[ok]
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite predictions")
    np.save(OUT / f"{split}_{arm}.npy", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "train", "predict"])
    p.add_argument("--arm", choices=ARMS, default="binary")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch", type=int, default=384)
    a = p.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    if a.stage == "prepare":
        prepare()
    elif a.stage == "train":
        train(a.arm, a.batch)
    else:
        predict(a.arm, a.split)
