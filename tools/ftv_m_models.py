"""5-fold USER-GROUPED fine-tuning of M4..M9 (--train top: last SetBlock + Head) on val with
NDCG-weighted listwise softmax + soft-NDCG BCE. Generates clean OOF val_scores and 5-fold averaged test_scores."""

import argparse
import copy
import math
import time
from pathlib import Path

import numpy as np
import torch

from avito.metrics import ndcg_by_group
from avito.seqrank import SeqRanker, Split, feed_hash_fold, loader, loss_fn, make_batches, predict, run_model


def user_grouped_folds(feed_ids, user_ids, n_folds=5, seed=42):
    keys = np.where(user_ids > 0, user_ids.astype(np.int64), -1 - feed_ids.astype(np.int64))
    return feed_hash_fold(keys.astype(np.uint64), n_folds, seed=seed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["M4", "M5", "M6", "M7", "M8", "M9"])
    p.add_argument("--lr", type=float, default=6e-5)
    p.add_argument("--epochs", type=float, default=1.5)
    p.add_argument("--listwise", type=float, default=0.05)
    p.add_argument("--train", default="top", choices=["top", "all"])
    p.add_argument("--threads", type=int, default=24)
    p.add_argument("--test", action="store_true")
    p.add_argument("--out", type=Path, default=Path("runs/ftv-M-v1"))
    a = p.parse_args()

    torch.set_num_threads(a.threads)
    val = Split("artifacts/nn", "data/competition", "val")
    test = Split("artifacts/nn", "data/competition", "test") if a.test else None
    uid = np.load("artifacts/nn/val/user_id.npy")
    folds = user_grouped_folds(val.feed_id, uid, n_folds=5, seed=42)
    IDCG = torch.tensor(np.r_[1.0, np.cumsum(1 / np.log2(np.arange(2, 2002)))], dtype=torch.float32)

    for idx_m, mname in enumerate(a.models):
        t0 = time.time()
        mdir = a.out / f"ftv_{mname}"
        if (mdir / "val_scores.npy").exists() and (not a.test or (mdir / "test_scores.npy").exists()):
            print(f"Skipping already completed {mname}", flush=True)
            continue
        mdir.mkdir(parents=True, exist_ok=True)
        ck = torch.load(f"runs/takeover/2026-11-17/remote4090/{mname}/best.pt", weights_only=True, map_location="cpu")
        base = SeqRanker(**ck["cfg"])
        base.load_state_dict(ck["state"])

        oof = np.zeros(int(val.co[-1]), dtype=np.float32)
        tst = np.zeros(int(test.co[-1]), dtype=np.float32) if test is not None else None
        rng = np.random.default_rng(100 + idx_m)
        torch.manual_seed(100 + idx_m)

        # Pre-check baseline score
        s_base = np.load(f"runs/takeover/2026-11-17/remote4090/{mname}/val_scores.npy")
        nd_base = ndcg_by_group(val.target, s_base, val.m, (None,))["ndcg"].mean()

        for k in range(5):
            tf = time.time()
            model = copy.deepcopy(base)
            tr, te = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
            if a.train == "top":
                for p_param in model.parameters():
                    p_param.requires_grad_(False)
                params = list(model.head.parameters()) + list(model.set_blocks[-1].parameters())
                for p_param in params:
                    p_param.requires_grad_(True)
            else:
                params = list(model.parameters())
            opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
            batches = make_batches(val.m, tr, 6000, rng)
            total = max(1, int(len(batches) * a.epochs))
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
            step = 0
            model.train()
            while step < total:
                for b in loader(val, make_batches(val.m, tr, 6000, rng), 256, 4):
                    b.pop("feeds")
                    logits, cpad = run_model(model, b, with_pad=True)
                    y = b["y"]
                    y_soft = y / IDCG[y.sum(-1).long()][:, None]
                    loss = loss_fn(logits, y_soft, cpad, 1.0, a.listwise)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    sched.step()
                    step += 1
                    if step >= total:
                        break
            s1 = predict(model, val, te, 12000, 4, 256)
            for f in te:
                sl = slice(val.co[f], val.co[f + 1])
                oof[sl] = s1[sl]
            te_rows = np.concatenate([np.arange(val.co[f], val.co[f + 1]) for f in te])
            nd_k0 = ndcg_by_group(val.target[te_rows], s_base[te_rows], val.m[te], (None,))["ndcg"].mean()
            nd_k1 = ndcg_by_group(val.target[te_rows], oof[te_rows], val.m[te], (None,))["ndcg"].mean()
            print(f"  {mname} fold {k} ({time.time()-tf:.0f}s, {total} steps): {nd_k0:.5f} -> {nd_k1:.5f} ({nd_k1-nd_k0:+.5f})", flush=True)
            if test is not None:
                tst += predict(model, test, np.arange(len(test)), 12000, 4, 256) / 5.0

        nd_oof = ndcg_by_group(val.target, oof, val.m, (None,))["ndcg"].mean()
        print(f"=== {mname} OOF ({time.time()-t0:.0f}s): {nd_base:.6f} -> {nd_oof:.6f} ({nd_oof-nd_base:+.6f}) ===", flush=True)
        np.save(mdir / "val_scores.npy", oof)
        if test is not None:
            np.save(mdir / "test_scores.npy", tst)


if __name__ == "__main__":
    main()
