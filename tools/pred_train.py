"""Teacher logits for every train candidate: pred_train.py <run dir> <checkpoint> <out.npy> [device]"""
import sys

import numpy as np
import torch

from avito.seqrank import SeqRanker, Split, predict

run, ck_name, out = sys.argv[1], sys.argv[2], sys.argv[3]
dev = sys.argv[4] if len(sys.argv) > 4 else "cpu"
ck = torch.load(f"{run}/{ck_name}", weights_only=True, map_location="cpu")
model = SeqRanker(**ck["cfg"])
model.load_state_dict(ck["state"])
model.to(dev).eval()
s = Split("artifacts/nn", "data/competition", "train")
sc = predict(model, s, np.arange(len(s)), 12000, 6, 256)
np.save(out, sc.astype(np.float16))
y = np.asarray(s.target[:5_000_000])
print("saved", out, "mean p", float(torch.sigmoid(torch.from_numpy(sc[:5_000_000])).mean()), "pos mean logit", float(sc[:5_000_000][y > 0].mean()), "neg", float(sc[:5_000_000][y == 0].mean()))
