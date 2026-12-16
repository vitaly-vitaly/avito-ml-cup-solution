"""Causal semantic-token pretraining followed by exposure-sampled listwise ranking.

Each train feed supplies one clicked item (sampled uniformly among its positives)
and alternatives from the same slate. Sampling in proportion to estimated
examination cancels that factor in a sampled choice model. A uniform sampler
serves as an equal-budget control. Position never enters the serving model.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from avito.data import embedding_table
from tools.exposure_semantics import exposure_cell, fit_propensity
from tools.session_factors import ar, last_feeds

OUT = Path("runs/semantic-sequence-v1")
L = 32
D = 48
OTHER = 2048
PAD = 2049
NNEG = 16


def off(v):
    return np.r_[0, v.cumsum(dtype=np.int64)]


def seed():
    torch.manual_seed(893)
    return np.random.default_rng(893)


def histories(split):
    """Keep the most recent event for adjacent repeats, in newest-first order."""
    size = ar(split, "h")
    ho = off(size)
    he, ids, typ, src = [
        ar(split, "history__" + k)
        for k in ("item_id__embedding_idx", "item_id", "event_type", "event_source")
    ]
    ass = np.load(f"artifacts/clusters/assign_{split}.npy", mmap_mode="r")
    out = np.lib.format.open_memmap(
        OUT / f"{split}_history.npy", mode="w+", dtype=np.int16, shape=(len(size), L, 2)
    )
    for a in range(0, len(size), 20000):
        b = min(a + 20000, len(size))
        hs = slice(ho[a], ho[b])
        f = np.repeat(np.arange(b - a), size[a:b])
        ii = ids[hs]
        if not len(ii):
            out[a:b, :, 0] = PAD
            continue
        keep = np.r_[True, (f[1:] != f[:-1]) | (ii[1:] != ii[:-1])]
        kk = np.flatnonzero(keep)
        count = np.bincount(f[kk], minlength=b - a)
        loc = np.arange(len(kk)) - np.repeat(off(count)[:-1], count)
        valid = loc < L
        kk = kk[valid]
        loc = loc[valid]
        idx = he[hs][kk]
        local = out[a:b]
        local[:, :, 0] = PAD
        local[:, :, 1] = 0
        local[f[kk], loc, 0] = np.where(idx >= 0, ass[np.maximum(0, idx)], OTHER)
        local[f[kk], loc, 1] = 1 + np.minimum(15, typ[hs][kk].astype(int)) * 32 + np.minimum(31, src[hs][kk])
    print(split, "history tokens ready", flush=True)


class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(PAD + 1, D, padding_idx=PAD)
        self.event = nn.Embedding(513, D, padding_idx=0)
        self.time = nn.Embedding(L, D)
        self.query = nn.Linear(D, 3 * D)
        self.out = nn.Linear(D, D)
        self.ln = nn.LayerNorm(D)
        self.ff = nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, D))
        self.final = nn.LayerNorm(D)
        self.decode = nn.Linear(D, OTHER + 1)
        self.candidate = nn.Linear(128, D)
        self.user = nn.Linear(128, D)
        self.cat = nn.Embedding(64, 12)
        self.head = nn.Sequential(
            nn.Linear(2 * D + 12 + 10 + 4, 80),
            nn.LayerNorm(80),
            nn.GELU(),
            nn.Linear(80, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.register_buffer("places", torch.arange(L), persistent=False)
        self.register_buffer("causal", torch.ones(L, L, dtype=torch.bool).tril(), persistent=False)

    def encode(self, hist):
        # Chronological order; pad queries receive a self edge so every softmax is defined.
        tokens = hist[:, :, 0].flip(1)
        actions = hist[:, :, 1].flip(1)
        valid = tokens != PAD
        x = self.token(tokens) + 0.4 * self.event(actions) + 0.4 * self.time(self.places)
        q, k, v = self.query(x).reshape(len(x), L, 3, 3, D // 3).permute(2, 0, 3, 1, 4)
        attn = self.causal & (valid[:, None, :] | torch.eye(L, dtype=torch.bool)[None, :, :])
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=attn[:, None, :, :])
        x = self.ln(x + self.out(att.transpose(1, 2).reshape(len(x), L, D)))
        x = self.final(x + self.ff(x)) * valid[:, :, None]
        return x, valid

    def score(self, history, user, ce, ct, category, num):
        h, v = self.encode(history)
        last = h[:, -1]
        denom = v.sum(1).clamp_min(1)
        avg = h.sum(1) / denom[:, None]
        item = self.candidate(F.normalize(ce.float(), dim=-1) * 8) + self.token(ct)
        u = self.user(F.normalize(user.float(), dim=-1) * 8)
        sim = item @ h.transpose(-1, -2) / (D**0.5)
        att = sim.masked_fill(~v[:, None, :], -1e4).softmax(-1) @ h
        ucos = F.cosine_similarity(ce.float(), user[:, None, :].float(), dim=-1)
        cross = torch.stack(
            (
                (item * last[:, None]).mean(-1),
                (item * avg[:, None]).mean(-1),
                (item * u[:, None]).mean(-1),
                ucos,
            ),
            -1,
        )
        return self.head(torch.cat((item, item * att, self.cat(category), num, cross), -1)).squeeze(-1)


def pretrain(steps, batch):
    rng = seed()
    model = Ranker()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.01)
    allh = np.load(OUT / "train_history.npy", mmap_mode="r")
    pool = last_feeds()
    pool = pool[ar("train", "h")[pool] >= 8]
    times = time.monotonic()
    n = 0
    for step in range(steps):
        fs = rng.choice(pool, batch, replace=False)
        hist = torch.from_numpy(allh[fs].astype(np.int64))
        h, valid = model.encode(hist)
        # Predict at four distinct causal prefix lengths per session; skip padding.
        pos = torch.from_numpy(rng.choice(L - 1, 4, replace=False))
        tgt = hist[:, :, 0].flip(1)[:, pos + 1]
        keep = valid[:, pos] & (tgt < OTHER)
        if not keep.any():
            continue
        logits = model.decode(h[:, pos][keep])
        loss = F.cross_entropy(logits, tgt[keep])
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3)
        opt.step()
        n += int(keep.sum())
        if (step + 1) % 400 == 0:
            print(
                "causal",
                step + 1,
                "loss",
                float(loss.detach()),
                "targets",
                n,
                "seconds",
                int(time.monotonic() - times),
                flush=True,
            )
    torch.save(model.state_dict(), OUT / "pretrain.pt")
    (OUT / "pretrain.json").write_text(
        json.dumps({"steps": steps, "batch": batch, "valid_targets": n, "source_feeds": len(pool)})
    )


def sampled_rows():
    rng = seed()
    m = ar("train", "m")
    co = off(m)
    y = ar("train", "target")
    pos = ar("train", "pos")
    prop = fit_propensity()
    shape = (len(m), NNEG + 1)
    un = np.lib.format.open_memmap(OUT / "uniform_rows.npy", mode="w+", dtype=np.int32, shape=shape)
    ex = np.lib.format.open_memmap(OUT / "position_rows.npy", mode="w+", dtype=np.int32, shape=shape)
    ww = np.empty(len(m), np.float32)
    dc = np.r_[0, np.cumsum(1 / np.log2(np.arange(2, int(m.max()) + 2)))]
    for a in range(0, len(m), 16000):
        b = min(len(m), a + 16000)
        cs = slice(co[a], co[b])
        mm = m[a:b]
        yy = y[cs]
        k = np.add.reduceat(yy, off(mm)[:-1])
        ww[a:b] = k / dc[k]
        chosen = np.flatnonzero(yy)[off(k)[:-1] + (rng.random(len(k)) * k).astype(int)]
        un[a:b, 0] = ex[a:b, 0] = co[a] + chosen
        rand = rng.random((b - a, NNEG))
        un[a:b, 1:] = co[a:b, None] + (rand * mm[:, None]).astype(int)
        p = prop[exposure_cell(pos[cs], mm)].astype(np.float64)
        cumulative = np.r_[0, np.cumsum(p)]
        start = cumulative[off(mm)[:-1]]
        end = cumulative[off(mm)[1:]]
        draw = start[:, None] + rand * (end - start)[:, None]
        ex[a:b, 1:] = co[a] + np.searchsorted(cumulative[1:], draw, side="right")
    np.save(OUT / "weight.npy", ww)
    print("training slates sampled", len(m), flush=True)


class Inputs:
    def __init__(self, split):
        self.split = split
        self.co = off(ar(split, "m"))
        self.hist = np.load(OUT / f"{split}_history.npy", mmap_mode="r")
        self.ass = np.load(f"artifacts/clusters/assign_{split}.npy", mmap_mode="r")
        self.emb = embedding_table(Path("data/competition") / split)
        self.idx = ar(split, "item_id__embedding_idx")
        self.cat = ar(split, "category_id")
        self.user = ar(split, "user_embedding")
        self.numeric = [
            ar(split, k) for k in ("f1", "f2", "f3", "f4", "f5", "st_ic", "st_ip", "pq_u", "pq_t1", "pq_tx")
        ]

    def batch(self, feeds, rows):
        idx = self.idx[rows]
        ce = self.emb[np.maximum(0, idx)]
        ce[idx < 0] = 0
        token = np.where(idx >= 0, self.ass[np.maximum(0, idx)], OTHER)
        x = np.stack([d[rows] for d in self.numeric], -1).astype(np.float32)
        x[:, :, 5:] = np.sign(x[:, :, 5:]) * np.log1p(np.abs(x[:, :, 5:]))
        return tuple(
            map(
                torch.from_numpy,
                (
                    self.hist[feeds].astype(np.int64),
                    self.user[feeds],
                    ce,
                    token.astype(np.int64),
                    self.cat[rows].astype(np.int64),
                    x,
                ),
            )
        )


def finetune(arm, batch, initial):
    rng = seed()
    ds = Inputs("train")
    model = Ranker()
    if initial:
        model.load_state_dict(torch.load(OUT / "pretrain.pt", map_location="cpu", weights_only=True))
    rows = np.load(OUT / f"{arm}_rows.npy", mmap_mode="r")
    weight = np.load(OUT / "weight.npy")
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.015)
    times = time.monotonic()
    f = np.arange(len(rows))
    random_feeds = np.unique(
        np.concatenate([np.load(f"artifacts/random_feeds/nets/feeds_{s}.npy") for s in ["R90", "R85b"]])
    )
    # Sequential storage blocks are shuffled; feeds within each block are independently permuted.
    # This permits a full train pass with the 10 GB item table on the CPU server.
    steps = 0
    for indices, lr in [(f, 0.0015), (random_feeds, 0.00045)]:
        opt.param_groups[0]["lr"] = lr
        blocks = np.array_split(indices, max(1, len(indices) // 8192))
        for bi in rng.permutation(len(blocks)):
            block = rng.permutation(blocks[bi])
            for start in range(0, len(block), batch):
                fs = block[start : start + batch]
                rr = rows[fs]
                s = model.score(*ds.batch(fs, rr))
                w = torch.from_numpy(weight[fs])
                loss = -(s.log_softmax(1)[:, 0] * w).sum() / w.sum()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 3)
                opt.step()
                steps += 1
                if steps % 400 == 0:
                    print(
                        arm,
                        steps,
                        "loss",
                        float(loss.detach()),
                        "seconds",
                        int(time.monotonic() - times),
                        flush=True,
                    )
    torch.save(model.state_dict(), OUT / f"{arm}.pt")
    (OUT / f"{arm}.json").write_text(
        json.dumps(
            dict(
                feeds=len(f),
                random_extra=len(random_feeds),
                batch=batch,
                steps=steps,
                negatives=NNEG,
                pretrained=initial,
                seconds=int(time.monotonic() - times),
            )
        )
    )


def full_slate_loss(score, target, valid, objective, temperature=0.25):
    """Per-feed DCG with a sigmoid rank, or listwise cross entropy on the same rows."""
    discount = torch.arange(2, score.shape[1] + 2, dtype=score.dtype).log2().reciprocal()
    idcg = torch.cat([score.new_zeros(1), discount.cumsum(0)])[target.sum(1).long()].clamp_min(1)
    if objective == "full_list":
        log_prob = score.masked_fill(~valid, -1e4).log_softmax(1)
        return -((log_prob * target).sum(1) / idcg).mean()
    feed, item = target.nonzero(as_tuple=True)
    positive = score[feed, item]
    comparison = torch.sigmoid((score[feed] - positive[:, None]) / temperature)
    # The self-comparison contributes 0.5. Ranks start at one.
    rank = 0.5 + (comparison * valid[feed]).sum(1)
    return -((rank + 1).log2().reciprocal() / idcg[feed]).sum() / len(score)


def full_slate_train(arm, feeds=None, destination=OUT):
    rng = seed()
    ds = Inputs("train")
    model = Ranker()
    model.load_state_dict(torch.load(OUT / "uniform.pt", map_location="cpu", weights_only=True))
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.00035, weight_decay=0.015)
    sizes, y = ar("train", "m"), ar("train", "target")
    if feeds is None:
        feeds = np.unique(
            np.concatenate([np.load(f"artifacts/random_feeds/nets/feeds_{s}.npy") for s in ("R90", "R85b")])
        )
    # Form whole-feed batches of similar length and randomize their order.
    random_order = rng.permutation(feeds)
    batches = []
    for chunk in np.array_split(random_order, 32):
        chunk = chunk[np.argsort(sizes[chunk], kind="stable")]
        batches.extend(np.array_split(chunk, (len(chunk) + 63) // 64))
    model_start = time.monotonic()
    for step, bi in enumerate(rng.permutation(len(batches))):
        fs = batches[bi]
        loc = np.arange(sizes[fs].max())
        good = loc < sizes[fs, None]
        rr = ds.co[fs, None] + np.minimum(loc, sizes[fs, None] - 1)
        target = torch.from_numpy((y[rr] * good).astype(np.float32))
        z = model.score(*ds.batch(fs, rr))
        loss = full_slate_loss(z, target, torch.from_numpy(good), arm)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2)
        opt.step()
        if (step + 1) % 400 == 0:
            print(
                arm,
                step + 1,
                "loss",
                float(loss.detach()),
                "seconds",
                int(time.monotonic() - model_start),
                flush=True,
            )
    torch.save(model.state_dict(), destination / f"{arm}.pt")
    (destination / f"{arm}.json").write_text(
        json.dumps(
            dict(
                source="uniform.pt",
                feeds=len(feeds),
                rows=int(sizes[feeds].sum()),
                steps=len(batches),
                lr=0.00035,
                temperature=0.25,
            )
        )
    )


def score_audience(split):
    """Marginalize the scorer over unrelated train users to estimate item-only appeal."""
    ds = Inputs(split)
    model = Ranker()
    model.load_state_dict(torch.load(OUT / "uniform.pt", map_location="cpu", weights_only=True))
    model.eval()
    train_hist = np.load(OUT / "train_history.npy", mmap_mode="r")
    train_user = ar("train", "user_embedding")
    donors = last_feeds()
    rng = np.random.default_rng(3129)
    m = ar(split, "m")
    sampled = donors[rng.integers(0, len(donors), (len(m), 4))]
    # item_audience emits counts(2), content predictions(16), mixed predictions(16), residuals(4).
    audience = np.load(f"runs/item-audience-v1/{split}_features.npy", mmap_mode="r")
    if audience.shape != (int(m.sum()), 38):
        raise ValueError("Unexpected item audience schema")
    output = np.zeros((ds.co[-1], 3), np.float32)
    order = np.argsort(m)
    with torch.no_grad():
        for a in range(0, len(order), 80):
            fs = order[a : a + 80]
            cols = np.arange(m[fs].max())
            valid = cols < m[fs, None]
            rr = ds.co[fs, None] + np.minimum(cols, m[fs, None] - 1)
            hist, user, ce, ct, cat, numeric = ds.batch(fs, rr)
            neutral = numeric.clone()
            neutral[:, :, :3] = torch.from_numpy(audience[rr][:, :, [20, 22, 24]])
            orig = model.score(hist, user, ce, ct, cat, numeric)
            partial = torch.zeros_like(orig)
            full = torch.zeros_like(orig)
            for j in range(sampled.shape[1]):
                f = sampled[fs, j]
                h = torch.from_numpy(train_hist[f].astype(np.int64))
                u = torch.from_numpy(train_user[f])
                partial += model.score(h, u, ce, ct, cat, numeric) / sampled.shape[1]
                full += model.score(h, u, ce, ct, cat, neutral) / sampled.shape[1]
            output[rr[valid]] = np.stack(
                [orig.numpy()[valid], partial.numpy()[valid], full.numpy()[valid]], axis=1
            )
    np.save(OUT / f"{split}_counterfactual.npy", output)


def predict(split, arm, destination=OUT):
    ds = Inputs(split)
    model = Ranker()
    model.load_state_dict(torch.load(destination / f"{arm}.pt", weights_only=True, map_location="cpu"))
    model.eval()
    m = ar(split, "m")
    order = np.argsort(m)
    out = np.zeros(ds.co[-1], np.float32)
    with torch.no_grad():
        for a in range(0, len(order), 64):
            fs = order[a : a + 64]
            at = np.arange(m[fs].max())
            rows = ds.co[fs, None] + np.minimum(at, m[fs, None] - 1)
            z = model.score(*ds.batch(fs, rows)).numpy()
            valid = at < m[fs, None]
            out[rows[valid]] = z[valid]
    if not np.isfinite(out).all():
        raise ValueError("nonfinite scores")
    np.save(destination / f"{split}_{arm}.npy", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=["prepare", "sample", "pretrain", "train", "full", "counterfactual", "predict"]
    )
    p.add_argument("--split", choices=["train", "val", "test"], default="train")
    p.add_argument("--arm", choices=["position", "uniform", "full_list", "smooth_ndcg"], default="position")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--steps", type=int, default=2000)
    a = p.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    if a.stage == "prepare":
        histories(a.split)
    elif a.stage == "sample":
        sampled_rows()
    elif a.stage == "pretrain":
        pretrain(a.steps, a.batch)
    elif a.stage == "train":
        if a.arm not in ("position", "uniform"):
            p.error("train requires position or uniform")
        finetune(a.arm, a.batch, True)
    elif a.stage == "counterfactual":
        if a.split == "train":
            p.error("counterfactual requires val or test")
        score_audience(a.split)
    elif a.stage == "full":
        if a.arm not in ("full_list", "smooth_ndcg"):
            p.error("full requires full_list or smooth_ndcg")
        full_slate_train(a.arm)
    else:
        predict(a.split, a.arm)
