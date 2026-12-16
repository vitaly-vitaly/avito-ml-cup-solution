"""Test-time augmentation over random candidate subsets: does averaging over feed compositions help?

usage: probe_subset_tta.py <ckpt> <out.npy> [--keep 0.7] [--k 4] [--device cpu] [--split val]
Each feed is scored in full and in k random subsets keeping a share of its candidates; a candidate's TTA score is the mean of
its per-feed z-scored logits over the full pass and the subsets that contain it. Saves [N, 2] = (full, tta) scores.
"""
import argparse

import numpy as np
import torch

import avito.seqrank as S

p = argparse.ArgumentParser()
p.add_argument("ckpt")
p.add_argument("out")
p.add_argument("--keep", type=float, default=0.7)
p.add_argument("--k", type=int, default=4)
p.add_argument("--device", default="cpu")
p.add_argument("--split", default="val")
p.add_argument("--threads", type=int, default=28)
a = p.parse_args()
torch.set_num_threads(a.threads)
ck = torch.load(a.ckpt, weights_only=True, map_location="cpu")
model = S.SeqRanker(**ck["cfg"])
model.load_state_dict(ck["state"])
dev = torch.device(a.device)
model.to(dev).eval()
split = S.Split("artifacts/nn", "data/competition", a.split)
rng = np.random.default_rng(0)


def z(x, valid):
    n = valid.sum(1, keepdim=True).clamp(min=1)
    mu = (x * valid).sum(1, keepdim=True) / n
    sd = (((x - mu) ** 2) * valid).sum(1, keepdim=True).div(n).sqrt() + 1e-6
    return (x - mu) / sd


CAND = ("ce", "cf", "ccat", "cmiss", "y", "cs", "cp", "cq", "cpos", "ct")


def subset(b, M):
    """Random subset of each feed's candidates, packed to the left; returns the new batch and the source index per slot."""
    m = b["m"].numpy()
    keep = [np.sort(rng.choice(int(n), max(2, int(round(a.keep * n))) if n > 2 else int(n), replace=False)) for n in m]
    M2 = max(len(x) for x in keep)
    idx = np.zeros((len(m), M2), np.int64)
    for r, x in enumerate(keep):
        idx[r, : len(x)] = x
    idx_t = torch.from_numpy(idx)
    nb = {}
    for key, v in b.items():
        if key in CAND:
            gi = idx_t.view(*idx_t.shape, *([1] * (v.dim() - 2))).expand(-1, -1, *v.shape[2:])
            nb[key] = torch.gather(v, 1, gi)
        else:
            nb[key] = v
    nb["m"] = torch.tensor([len(x) for x in keep], dtype=b["m"].dtype)
    return nb, idx, nb["m"].numpy()


full = np.zeros(int(split.co[-1]), np.float32)
tta = np.zeros(int(split.co[-1]), np.float32)
batches = S.make_batches(split.m, np.arange(len(split)), 8000, None, shuffle=False)
with torch.inference_mode():
    for i, b in enumerate(S.loader(split, batches, 256, 4)):
        feeds = b.pop("feeds").numpy()
        M = int(b["m"].max())
        valid = (torch.arange(M)[None] < b["m"][:, None]).float()
        lf = S.run_model(model, S.to_device(b, dev)).float().cpu()
        acc, cnt = z(lf, valid), torch.ones_like(lf)
        for _ in range(a.k):
            nb, idx, m2 = subset(b, M)
            ls = S.run_model(model, S.to_device(nb, dev)).float().cpu()
            v2 = (torch.arange(ls.shape[1])[None] < torch.from_numpy(m2)[:, None]).float()
            zs = z(ls, v2) * v2
            acc.scatter_add_(1, torch.from_numpy(idx), zs)
            cnt.scatter_add_(1, torch.from_numpy(idx), v2)
        t = acc / cnt
        for r, f in enumerate(feeds):
            sl = slice(split.co[f], split.co[f + 1])
            full[sl] = lf[r, : split.m[f]].numpy()
            tta[sl] = t[r, : split.m[f]].numpy()
        if i % 50 == 0:
            print(f"batch {i}/{len(batches)}", flush=True)
np.save(a.out, np.stack([full, tta], 1))
if split.target is not None:
    allf = np.arange(len(split))
    print(f"full {S.evaluate(split, full, allf):.5f}  tta keep {a.keep} k {a.k}: {S.evaluate(split, tta, allf):.5f}", flush=True)
