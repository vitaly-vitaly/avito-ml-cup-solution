"""Cross-validated fine-tuning of a train-only checkpoint on shuffled val feeds (5 folds by feed hash).

usage: ft_val.py <ckpt> <out_dir> --lr 3e-5 --epochs 1 --train {all,head,top} [--listwise 0.02] [--device cpu]
Prints per-fold NDCG before/after and the OOF NDCG; saves OOF val scores (and fold-averaged test scores with --test).
"""
import argparse
import copy
import math
from pathlib import Path

import numpy as np
import torch

from avito.seqrank import (
    SeqRanker,
    Split,
    evaluate,
    feed_hash_fold,
    loader,
    loss_fn,
    make_batches,
    predict,
    run_model,
    to_device,
)

p = argparse.ArgumentParser()
p.add_argument("ckpt")
p.add_argument("out", type=Path)
p.add_argument("--lr", type=float, default=3e-5)
p.add_argument("--epochs", type=float, default=1.0)
p.add_argument("--train", default="all", choices=["all", "head", "top"])
p.add_argument("--listwise", type=float, default=0.02)
p.add_argument("--wd", type=float, default=0.0)
p.add_argument("--budget", type=int, default=6000)
p.add_argument("--device", default="cpu")
p.add_argument("--threads", type=int, default=24)
p.add_argument("--folds", type=int, default=5)
p.add_argument("--test", action="store_true")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--soft", action="store_true", help="train on y / IDCG(K), the NDCG-optimal pointwise target (K = positives in the feed)")
a = p.parse_args()
IDCG = torch.tensor(np.r_[1.0, np.cumsum(1 / np.log2(np.arange(2, 2002)))], dtype=torch.float32)
torch.set_num_threads(a.threads)
torch.manual_seed(a.seed)
dev = torch.device(a.device)
a.out.mkdir(parents=True, exist_ok=True)
ck = torch.load(a.ckpt, weights_only=True, map_location="cpu")
base = SeqRanker(**ck["cfg"])
base.load_state_dict(ck["state"])
val = Split("artifacts/nn", "data/competition", "val")
test = Split("artifacts/nn", "data/competition", "test") if a.test else None
fold = feed_hash_fold(val.feed_id, a.folds)
oof, oof0 = np.zeros(int(val.co[-1]), np.float32), np.zeros(int(val.co[-1]), np.float32)
tst = np.zeros(int(test.co[-1]), np.float32) if test else None
rng = np.random.default_rng(a.seed)
for k in range(a.folds):
    model = copy.deepcopy(base).to(dev)
    tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
    s0 = predict(model, val, te, 12000, 3, 256)
    if a.train == "head":
        params = list(model.head.parameters())
    elif a.train == "top":
        params = list(model.head.parameters()) + list(model.set_blocks[-1].parameters())
    else:
        params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    batches = make_batches(val.m, tr, a.budget, rng)
    total = max(1, int(len(batches) * a.epochs))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    step = 0
    model.train()
    while step < total:
        for b in loader(val, make_batches(val.m, tr, a.budget, rng), 256, 3):
            b.pop("feeds")
            b = to_device(b, dev)
            logits, cpad = run_model(model, b, with_pad=True)
            y = b["y"]
            if a.soft:
                y = y / IDCG.to(y.device)[y.sum(-1).long()][:, None]
            loss = loss_fn(logits, y, cpad, 1.0, a.listwise)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            if step >= total:
                break
    s1 = predict(model, val, te, 12000, 3, 256)
    for f in te:
        sl = slice(val.co[f], val.co[f + 1])
        oof[sl], oof0[sl] = s1[sl], s0[sl]
    print(f"fold {k}: steps {total} before {evaluate(val, s0, te):.5f} after {evaluate(val, s1, te):.5f}", flush=True)
    if test:
        tst += predict(model, test, np.arange(len(test)), 12000, 3, 256) / a.folds
allf = np.arange(len(val))
print(f"OOF before {evaluate(val, oof0, allf):.5f} after {evaluate(val, oof, allf):.5f}", flush=True)
np.save(a.out / "val_scores.npy", oof)
if test:
    np.save(a.out / "test_scores.npy", tst)
