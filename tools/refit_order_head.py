"""Fit a regularized listwise Newton update to the L1 head on matched logging cohorts."""

import argparse
import json
import time

import numpy as np
import torch

from avito.seqrank import SeqRanker, Split, make_batches
from tools.order_fingerprint import OUT

NAMES = ("discovered", "existing", "control")
CK = "runs/seq/pod_sync2/L1/best.pt"


def model_and_hidden():
    ck = torch.load(CK, map_location="cpu", weights_only=True)
    model = SeqRanker(**ck["cfg"]).eval()
    model.load_state_dict(ck["state"])
    saved = []

    def capture(module, args):
        saved.append(args[0])

    model.head[-1].register_forward_pre_hook(capture)
    return model, saved


def fisher(h, score, mask, y):
    p = score.masked_fill(mask, -torch.inf).softmax(1)
    h = h - (h * p[:, :, None]).sum(1, keepdim=True)
    k = y.sum(1)
    dc = (torch.arange(2, score.shape[1] + 2, dtype=torch.float32).log2().reciprocal()).cumsum(0)
    idcg = dc[(k.long() - 1).clamp_min(0)].clamp_min(1)
    error = (y - k[:, None] * p) / idcg[:, None]
    gradient = torch.einsum("bmd,bm->d", h, error)
    hw = (h * ((k / idcg)[:, None] * p).sqrt()[:, :, None]).flatten(0, 1)
    return gradient.numpy(), (hw.T @ hw).numpy()


@torch.inference_mode()
def fit(arm, limit):
    ds = Split("artifacts/nn", "data/competition", "train", mmap=True)
    matched = np.load(OUT / "matched.npy")
    rng = np.random.default_rng(129)
    ix = rng.permutation(len(matched))[:limit]
    feeds = np.sort(matched[ix, NAMES.index(arm)])
    batches = make_batches(ds.m, feeds, 4500, rng, shuffle=False, max_feeds=36)
    model, saved = model_and_hidden()
    gram = np.zeros((256, 256), np.float64)
    grad = np.zeros(256, np.float64)
    start = time.monotonic()
    for j, f in enumerate(batches):
        batch = ds.batch(f, 256)
        b, pad = model(batch)
        g, h = fisher(saved.pop(), b, pad, batch["y"])
        grad += g
        gram += h
        if j % 200 == 0:
            print(arm, j, len(batches), round(time.monotonic() - start), flush=True)
    # Regularization is strong in directions with little training support.
    reg = np.maximum(gram.diagonal() * 0.12, len(feeds) * 0.001)
    w = np.linalg.solve(gram + np.diag(reg), grad).astype(np.float32)
    if not np.isfinite(w).all():
        raise ValueError("Nonfinite head")
    np.save(OUT / f"{arm}_head.npy", w)
    (OUT / f"{arm}_head.json").write_text(
        json.dumps(
            dict(
                checkpoint=CK,
                feeds=len(feeds),
                rows=int(ds.m[feeds].sum()),
                training_seconds=round(time.monotonic() - start, 1),
                ridge_fraction=0.12,
            ),
            indent=2,
        )
    )


@torch.inference_mode()
def predict(split, cache_hidden=False):
    ds = Split("artifacts/nn", "data/competition", split, mmap=True)
    cache = OUT / f"{split}_L1_hidden.npy"
    heads = None if cache_hidden else np.column_stack([np.load(OUT / f"{arm}_head.npy") for arm in NAMES])
    if not cache_hidden and cache.exists():
        h = np.load(cache, mmap_mode="r")
        out = h @ heads
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite cached prediction")
        np.save(OUT / f"{split}_corrections.npy", out)
        return
    model, saved = model_and_hidden()
    if cache_hidden:
        staged = cache.with_suffix(".partial.npy")
        out = np.lib.format.open_memmap(staged, mode="w+", dtype=np.float32, shape=(int(ds.co[-1]), 256))
    else:
        heads = torch.from_numpy(heads)
        out = np.empty((ds.co[-1], 3), np.float32)
    original = np.empty(ds.co[-1], np.float32)
    rng = np.random.default_rng(129)
    batches = make_batches(ds.m, np.arange(len(ds)), 4500, rng, shuffle=False, max_feeds=36)
    for f in batches:
        batch = ds.batch(f, 256)
        score, pad = model(batch)
        hidden = saved.pop()
        correction = hidden if cache_hidden else hidden @ heads
        rows = (ds.co[f, None] + np.arange(pad.shape[1]))[~pad.numpy()]
        out[rows] = correction[~pad].numpy()
        original[rows] = score[~pad].numpy()
    if not np.isfinite(out).all() or not np.isfinite(original).all():
        raise ValueError("Nonfinite output")
    np.save(OUT / f"{split}_backbone.npy", original)
    if cache_hidden:
        out.flush()
        staged.replace(cache)
    else:
        np.save(OUT / f"{split}_corrections.npy", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fit", "cache-val", "val", "test"])
    p.add_argument("--arm", choices=NAMES, default="discovered")
    p.add_argument("--limit", type=int, default=18000)
    p.add_argument("--threads", type=int, default=7)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    if a.stage == "fit":
        fit(a.arm, a.limit)
    elif a.stage == "cache-val":
        predict("val", cache_hidden=True)
    else:
        predict(a.stage)
