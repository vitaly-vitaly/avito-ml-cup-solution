"""Sensitivity of a checkpoint to the statistics-window length feature (sdays) on val.

usage: probe_sdays.py <ckpt> [device] [split]
Val/test feeds get sdays = 14, a value never seen in training (0, 5, 10). Each variant overrides sdays; with
"rescale" the counts are scaled by sdays/14 so that the per-5-day rates the model sees stay unchanged.
"""
import sys

import numpy as np
import torch

import avito.seqrank as S

ck = torch.load(sys.argv[1], weights_only=True, map_location="cpu")
model = S.SeqRanker(**ck["cfg"])
model.load_state_dict(ck["state"])
dev = torch.device(sys.argv[2] if len(sys.argv) > 2 else "cuda")
model.to(dev)
split = S.Split("artifacts/nn", "data/competition", sys.argv[3] if len(sys.argv) > 3 else "val")
feeds = np.arange(len(split))
orig = S.Split.batch


def variant(sd, rescale):
    def batch(self, f, max_hist=256):
        b = orig(self, f, max_hist)
        if sd is not None and "sdays" in b:
            b["sdays"] = torch.full_like(b["sdays"], float(sd))
            if rescale:
                b["cs"] = torch.log1p(torch.expm1(b["cs"]) * (sd / 14.0))
        return b

    return batch


base = None
for sd, rescale in [(None, False), (10, True), (10, False), (12, True), (7, True), (5, True)]:
    S.Split.batch = variant(sd, rescale)
    s = S.predict(model, split, feeds, 12000, 4, 256)
    if base is None:
        base = s
    nd = S.evaluate(split, s, feeds) if split.target is not None else float("nan")
    print(f"sdays {sd or 14} rescale {rescale}: ndcg {nd:.5f}  corr with base {np.corrcoef(s, base)[0, 1]:.4f}", flush=True)
    np.save(f"/tmp/probe_sdays_{sd or 14}_{int(rescale)}.npy", s)
