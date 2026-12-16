"""Inference-time ablations of a checkpoint on val: how much NDCG each input family carries.

usage: probe_ablate.py <ckpt> [variant ...]   variants: base nohist hist8 hist32 nouser nostats nopop nof cat_only
"""
import sys

import numpy as np
import torch

import avito.seqrank as S

ck = torch.load(sys.argv[1], weights_only=True, map_location="cpu")
model = S.SeqRanker(**ck["cfg"])
model.load_state_dict(ck["state"])
torch.set_num_threads(28)
model.eval()
split = S.Split("artifacts/nn", "data/competition", "val")
feeds = np.arange(len(split))
orig = S.Split.batch


def make(variant):
    def batch(self, f, max_hist=256):
        mh = {"hist8": 8, "hist32": 32, "nohist": 0}.get(variant, max_hist)
        b = orig(self, f, max(mh, 1))
        if variant == "nohist":
            b["h"] = torch.zeros_like(b["h"])
            for k in ("he", "hcat", "htype", "hsrc", "hmiss"):
                b[k] = b[k][:, :1] * 0
        if variant == "nouser":
            b["user"] = torch.ones_like(b["user"])  # constant direction for every user
        if variant == "nostats" and "cs" in b:
            b["cs"] = torch.zeros_like(b["cs"])
        if variant == "nopop":
            for k in ("cq", "cp"):
                if k in b:
                    b[k] = torch.zeros_like(b[k])
        if variant == "nof":
            b["cf"] = b["cf"].mean(1, keepdim=True).expand_as(b["cf"]).contiguous()  # feed-constant f1..f5
        return b

    return batch


for v in sys.argv[2:] or ["base", "nohist", "hist8", "hist32", "nouser", "nostats", "nopop", "nof"]:
    S.Split.batch = make(v)
    s = S.predict(model, split, feeds, 12000, 4, 256)
    print(f"{v:8s} {S.evaluate(split, s, feeds):.5f}", flush=True)
