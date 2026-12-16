"""Train a CPU listwise reranker on clicked listings and plausible alternatives.

The mining teacher sees only the first three train days. The choice model sees
later train feeds from different known users. Inference uses only the candidate,
current history and feed features. Column order follows the stored feed indices.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
from torch import nn

from avito.data import embedding_table
from tools.session_factors import ar, norm

OUT = Path("runs/shortlist-choice-v1")
NETS = Path("artifacts/random_feeds/nets")
SOURCES = ("R90", "R85b")


def feeds_for(split):
    if split != "train":
        return np.arange(len(ar(split, "m")))
    return np.unique(np.concatenate([np.load(NETS / f"feeds_{s}.npy") for s in SOURCES]))


def ranges(sizes):
    return np.r_[0, np.cumsum(sizes, dtype=np.int64)]


def features_worker(job):
    split, start, end = job
    selected = feeds_for(split)
    m, h = ar(split, "m"), ar(split, "h")
    co, ho, out_off = ranges(m), ranges(h), ranges(m[selected])
    tab = embedding_table(Path("data/competition") / split)
    ce, he = (ar(split, k + "item_id__embedding_idx") for k in ("", "history__"))
    cid, hcat, hist, typ, src, users = (
        ar(split, k)
        for k in (
            "category_id",
            "history__category_id",
            "history__item_id",
            "history__event_type",
            "history__event_source",
            "user_embedding",
        )
    )
    raw = [ar(split, k) for k in ["f1", "f2", "f3", "f4", "f5", "st_ic", "st_ip", "pq_u", "pq_t1", "pq_tx"]]
    xx = np.load(OUT / f"{split}_summary.npy", mmap_mode="r+")
    retrieved = np.load(OUT / f"{split}_neighbors.npy", mmap_mode="r+")
    for j in range(start, end):
        i = selected[j]
        cs, hs = slice(co[i], co[i + 1]), slice(ho[i], ho[i + 1])
        dest = slice(out_off[j], out_off[j + 1])
        x, near = xx[dest], retrieved[dest]
        idx = ce[cs]
        c = norm(tab[np.maximum(idx, 0)].astype(np.float32))
        c[idx < 0] = 0
        x[:, :10] = np.stack([v[cs] for v in raw], axis=1)
        x[:, 10] = cid[cs]
        x[:, 11] = c @ norm(users[i].astype(np.float32))
        x[:, 12] = c @ c.mean(0)
        x[:, 13] = np.log1p(m[i])
        x[:, 14] = np.log1p(h[i])
        uniq = np.sort(np.unique(hist[hs], return_index=True)[1])
        uniq = uniq[he[hs][uniq] >= 0]
        near[:] = -1
        if len(uniq):
            ids = he[hs][uniq]
            hv = norm(tab[ids].astype(np.float32))
            sim = c @ hv.T
            same = cid[cs, None] == hcat[hs][uniq]
            dec = np.exp2(-uniq / 16).astype(np.float32)
            x[:, 15] = sim.mean(1)
            x[:, 16] = sim @ (dec / dec.sum())
            x[:, 17] = same.mean(1)
            x[:, 18] = same @ (dec / dec.sum())
            pref = np.log1p(uniq).astype(np.float32)
            for k, obj in enumerate(
                [
                    sim,
                    sim - 0.07 * pref,
                    sim + 0.25 * same - 0.03 * pref,
                    sim + 0.14 * (src[hs][uniq] == 1) + 0.09 * (typ[hs][uniq] != 1) - 0.04 * pref,
                ]
            ):
                best = obj.argmax(1)
                near[:, k] = ids[best]
                x[:, 19 + k] = sim[np.arange(len(c)), best]
                x[:, 23 + k] = np.log1p(uniq[best])
            x[:, 27] = np.partition(sim, -min(4, len(uniq)), axis=1)[:, -min(4, len(uniq)) :].mean(1)
        # Missing histories use the zero initialization of the output file.
        for k in range(5):
            col = x[:, k]
            x[:, 28 + k] = (col - col.mean()) / max(float(col.std()), 1e-3)
    return end - start


def prepare(split, workers):
    selected = feeds_for(split)
    n = int(ar(split, "m")[selected].sum())
    np.lib.format.open_memmap(OUT / f"{split}_summary.npy", mode="w+", dtype=np.float32, shape=(n, 33))
    np.lib.format.open_memmap(OUT / f"{split}_neighbors.npy", mode="w+", dtype=np.int32, shape=(n, 4))
    jobs = [(split, i, min(i + 1500, len(selected))) for i in range(0, len(selected), 1500)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, _ in enumerate(pool.map(features_worker, jobs)):
            if k % 10 == 0:
                print(split, k + 1, "/", len(jobs), flush=True)
    print(split, n, "rows ready", flush=True)


def flat_rows(idx, sizes):
    off = ranges(sizes)
    lens = sizes[idx]
    return np.repeat(off[idx], lens) + np.arange(lens.sum()) - np.repeat(ranges(lens)[:-1], lens)


def dataset(split):
    f = feeds_for(split)
    m = ar(split, "m")
    rows = flat_rows(f, m) if split == "train" else slice(None)
    x = np.load(OUT / f"{split}_summary.npy", mmap_mode="r")
    neighbors = np.load(OUT / f"{split}_neighbors.npy", mmap_mode="r")
    ids = ar(split, "item_id__embedding_idx")[rows]
    item = ar(split, "item_id")[rows]
    if len(ids) != len(x) or len(x) != len(neighbors) or not np.isfinite(x).all():
        raise ValueError("Bad feature alignment or non-finite feature")
    tab = embedding_table(Path("data/competition") / split)
    return f, m[f], ids, item, x, neighbors, tab, rows


class Choice(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(128, 32, bias=False)
        self.key = nn.Linear(128, 32, bias=False)
        self.item = nn.Linear(128, 24)
        self.cat = nn.Embedding(64, 8)
        self.head = nn.Sequential(
            nn.Linear(33 + 24 + 8 + 4 * 32, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(96, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x, c, h, category):
        q = self.query(c)
        pairs = (q[:, None, :] * self.key(h)).flatten(1)
        return self.head(torch.cat((x, self.item(c), self.cat(category), pairs), dim=1)).flatten()


def tensors(ds, rows, mu, sd):
    _, _, ids, _, x, near, tab, _ = ds
    ci, hi = ids[rows], near[rows]

    def look(idx):
        emb = norm(tab[np.maximum(idx, 0)].astype(np.float32))
        emb[idx < 0] = 0
        return torch.from_numpy(emb * 8.0)

    raw = x[rows]
    scaled = np.clip((raw - mu) / sd, -6, 6)
    scaled[:, 10] = 0
    return torch.from_numpy(scaled), look(ci), look(hi), torch.from_numpy(raw[:, 10].astype(np.int64))


def train(arm):
    ds = dataset("train")
    feeds, m, _, item, x, _, _, rows = ds
    y = ar("train", "target")[rows]
    ts = ar("train", "timestamp")[feeds].astype(np.int64)
    uid = ar("train", "user_id")[feeds]
    early = ts < ts.min() + 3 * 86400
    prior_users = np.unique(uid[early & (uid != 0)])
    later = ~early & ~np.isin(uid, prior_users)
    rng = np.random.default_rng(193)
    train_rows = flat_rows(np.flatnonzero(early), m)
    # First-stage time split and user exclusion apply to both mining arms.
    if not (OUT / "teacher.txt").exists():
        teacher = lgb.train(
            dict(
                objective="binary",
                learning_rate=0.07,
                num_leaves=31,
                min_data_in_leaf=250,
                num_threads=8,
                verbosity=-1,
                seed=531,
            ),
            lgb.Dataset(x[train_rows], y[train_rows], categorical_feature=[10]),
            150,
        )
        teacher.save_model(str(OUT / "teacher.txt"))
    teacher = lgb.Booster(model_file=str(OUT / "teacher.txt"))
    mining = teacher.predict(x, raw_score=True, num_threads=8)
    off = ranges(m)
    nshort = 24
    keep = np.flatnonzero(later)
    picked = np.full((len(keep), nshort), -1, np.int32)
    importance_arm = arm in ("logq", "no_logq")
    logq = np.zeros(picked.shape, np.float32)
    feed_mass = np.ones(len(picked), np.float32)
    full_idcg = np.r_[0.0, np.cumsum(1 / np.log2(np.arange(2, int(m.max()) + 2)))]
    for j, f in enumerate(keep):
        rr = np.arange(off[f], off[f + 1])
        pos = rr[y[rr] > 0]
        if importance_arm:
            logits = mining[rr]
            prior = np.exp(logits - logits.max())
            probability = 0.75 * prior / prior.sum() + 0.25 / len(rr)
            alternatives = rng.choice(len(rr), nshort - 1, p=probability, replace=True)
            chosen = np.r_[rng.choice(pos) - rr[0], alternatives]
            picked[j] = rr[chosen]
            if arm == "logq":
                logq[j] = np.log(probability[chosen])
            feed_mass[j] = len(pos) / full_idcg[len(pos)]
            continue
        neg = rr[y[rr] == 0]
        if len(pos) >= nshort:
            pos = rng.choice(pos, nshort - 1, replace=False)
        slots = nshort - len(pos)
        if arm == "hard":
            # Leave random negatives in the list so outlying positives retain support.
            hard = np.lexsort((item[neg], -mining[neg]))[: min(len(neg), slots * 3 // 4)]
            hard = neg[hard]
            rest = np.setdiff1d(neg, hard)
            other = rng.choice(rest, min(len(rest), slots - len(hard)), replace=False)
            neg = np.r_[hard, other]
        else:
            neg = rng.choice(neg, min(len(neg), slots), replace=False)
        ls = np.r_[pos, neg]
        picked[j, : len(ls)] = ls
    fit_sample = rng.choice(np.flatnonzero(np.repeat(later, m)), 150000, replace=False)
    mu = x[fit_sample].mean(0)
    sd = np.maximum(x[fit_sample].std(0), 0.01)
    torch.manual_seed(124)
    model = Choice()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.015)
    # Materialize shortlisted rows in compact int8 once, avoiding random embedding I/O each epoch.
    cached = np.unique(picked[picked >= 0])
    cache_indices = np.searchsorted(cached, np.maximum(picked, 0))
    cidx, hidx = ds[2][cached], ds[5][cached]

    def store(v):
        em = ds[6][np.maximum(v, 0)]
        em[v < 0] = 0
        return em

    ce = store(cidx)
    he = np.empty((*hidx.shape, 128), np.int8)
    for chunk in np.array_split(np.arange(len(hidx)), 24):
        he[chunk] = store(hidx[chunk])
    xx = np.clip((x[cached] - mu) / sd, -6, 6)
    xx[:, 10] = 0
    cats = x[cached, 10].astype(np.int64)
    dc = np.r_[0, np.cumsum(1 / np.log2(np.arange(2, nshort + 2)))]
    for epoch in range(4):
        model.train()
        for sel in np.array_split(rng.permutation(len(picked)), (len(picked) + 127) // 128):
            cr = cache_indices[sel].ravel()
            valid = picked[sel] >= 0
            z = model(
                torch.from_numpy(xx[cr]),
                torch.from_numpy(norm(ce[cr].astype(np.float32)) * 8),
                torch.from_numpy(norm(he[cr].astype(np.float32)) * 8),
                torch.from_numpy(cats[cr]),
            ).view(len(sel), -1)
            if importance_arm:
                adjusted = z - torch.from_numpy(logq[sel])
                mass = torch.from_numpy(feed_mass[sel])
                loss = -(adjusted.log_softmax(1)[:, 0] * mass).sum() / mass.sum()
            else:
                target = y[np.maximum(picked[sel], 0)] * valid
                weight = torch.from_numpy((target / dc[target.sum(1)][:, None]).astype(np.float32))
                lz = z.masked_fill(torch.from_numpy(~valid), -1e4).log_softmax(1)
                loss = -(weight * lz).sum() / weight.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(arm, epoch + 1, float(loss.detach()), flush=True)
        if epoch == 1:
            opt.param_groups[0]["lr"] *= 0.45
    torch.save(model.state_dict(), OUT / f"{arm}.pt")
    np.savez(OUT / f"{arm}_scale.npz", mu=mu, sd=sd)
    (OUT / f"{arm}_train.json").write_text(
        json.dumps(
            dict(
                teacher_feeds=int(early.sum()),
                ranker_feeds=len(picked),
                shortlist=nshort,
                epochs=4,
                seed=124,
                first_time=int(ts[later].min()),
                last_time=int(ts[later].max()),
            )
        )
    )


def predict(split, arm):
    ds = dataset(split)
    model = Choice()
    model.load_state_dict(torch.load(OUT / f"{arm}.pt", map_location="cpu", weights_only=True))
    scale = np.load(OUT / f"{arm}_scale.npz")
    model.eval()
    pred = np.empty(len(ds[2]), np.float32)
    with torch.no_grad():
        for start in range(0, len(pred), 4096):
            rows = np.arange(start, min(start + 4096, len(pred)))
            pred[rows] = model(*tensors(ds, rows, scale["mu"], scale["sd"])).numpy()
    if not np.isfinite(pred).all():
        raise ValueError("Non-finite choice predictions")
    np.save(OUT / f"{split}_{arm}.npy", pred)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "train", "predict"])
    p.add_argument("--split", choices=["train", "val", "test"], default="val")
    p.add_argument("--arm", choices=["hard", "uniform", "logq", "no_logq"], default="hard")
    p.add_argument("--threads", type=int, default=5)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(a.threads)
    if a.stage == "prepare":
        prepare(a.split, a.threads)
    elif a.stage == "train":
        train(a.arm)
    else:
        predict(a.split, a.arm)
