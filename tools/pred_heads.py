"""Score a split with a checkpoint and keep the click logits plus the shown-position head outputs (CPU or GPU).

usage: pred_heads.py <ckpt> <split> <out.npy> [device]
Writes float32 [N, 1 + k]: click logit, then the k position-head outputs (rel, last3, first3[, pair]).
"""
import sys

import numpy as np
import torch

from avito.seqrank import SeqRanker, Split, loader, make_batches, run_model, to_device

ck = torch.load(sys.argv[1], weights_only=True, map_location="cpu")
model = SeqRanker(**ck["cfg"])
model.load_state_dict(ck["state"])
dev = torch.device(sys.argv[4] if len(sys.argv) > 4 else "cpu")
torch.set_num_threads(24)
model.to(dev).eval()
split = Split("artifacts/nn", "data/competition", sys.argv[2])
k = model.pos_head[-1].out_features if model.pos_head is not None else 0
out = np.zeros((int(split.co[-1]), 1 + k), np.float32)
batches = make_batches(split.m, np.arange(len(split)), 12000, None, shuffle=False)
with torch.inference_mode():
    for b in loader(split, batches, 256, 4):
        feeds = b.pop("feeds").numpy()
        logits = run_model(model, to_device(b, dev)).float().cpu().numpy()
        pos = model.pos_out.float().cpu().numpy() if k else None
        for r, f in enumerate(feeds):
            sl = slice(split.co[f], split.co[f + 1])
            out[sl, 0] = logits[r, : split.m[f]]
            if k:
                out[sl, 1:] = pos[r, : split.m[f]]
np.save(sys.argv[3], out)
print("saved", out.shape)
