"""How much does a checkpoint lose on val when the train statistics are as stale as for test?

usage: probe_stale.py <ckpt> [device]
Val/test use item and user-category counts over all of train (to Sep 19); test feeds are 7-10 days later, val 3-5.
Variant "stale": val gets the counts up to the second cutoff (Sep 15) with sdays 10, i.e. a test-like lag.
"""
import sys

import numpy as np
import torch

import avito.seqrank as S

A = {n: np.load(f"artifacts/statistics/{n}.npy", mmap_mode="r") for n in ("item_count", "item_positive", "user_category_count", "user_category_positive")}
ck = torch.load(sys.argv[1], weights_only=True, map_location="cpu")
model = S.SeqRanker(**ck["cfg"])
model.load_state_dict(ck["state"])
dev = torch.device(sys.argv[2] if len(sys.argv) > 2 else "cpu")
torch.set_num_threads(28)
model.to(dev).eval()
split = S.Split("artifacts/nn", "data/competition", "val")
feeds = np.arange(len(split))
base = S.predict(model, split, feeds, 12000, 4, 256)
print(f"fresh (all train): {S.evaluate(split, base, feeds):.5f}", flush=True)

m = split.m
item = np.load("artifacts/nn/val/item_id.npy").astype(np.int64)
cat = np.load("artifacts/nn/val/category_id.npy").astype(np.int64)
user = np.repeat(np.load("artifacts/nn/val/user_id.npy").astype(np.int64), m)
s = 2  # cumulative counts before the second cutoff
ni, nu = A["item_count"].shape[1], A["user_category_count"].shape[1]
ok = (item > 0) & (item < ni)
safe = np.where(ok, item, 0)
st = [np.log1p(np.where(ok, A["item_count"][s][safe], 0)).astype(np.float16), np.log1p(np.where(ok, A["item_positive"][s][safe], 0)).astype(np.float16)]
uk = user * 54 + cat
ok = (user > 0) & (uk < nu)
safe = np.where(ok, uk, 0)
st += [np.log1p(np.where(ok, A["user_category_count"][s][safe], 0)).astype(np.float16), np.log1p(np.where(ok, A["user_category_positive"][s][safe], 0)).astype(np.float16)]
split.st = st
orig = S.Split.batch


def batch(self, f, max_hist=256):
    b = orig(self, f, max_hist)
    b["sdays"] = torch.full_like(b["sdays"], 10.0)
    return b


S.Split.batch = batch
stale = S.predict(model, split, feeds, 12000, 4, 256)
print(f"stale (train to Sep 15, sdays 10): {S.evaluate(split, stale, feeds):.5f}  corr {np.corrcoef(base, stale)[0, 1]:.4f}", flush=True)
