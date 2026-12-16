"""Fast GPU scorer of ALL 533,841 randomized train feeds (adv >= 0.50) using converged L1..L6 + M4..M9 checkpoints!
Runs in ~4-5 minutes total on L40S, unlocking 4.4x MORE real labeled randomized clicks (~340,000 clicks!)
for Counter-Physics v8 (Pure Future Isolation + Pass-2 BP) and Neural F5TrajTransformer v2!
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from avito.seqrank import SeqRanker, Split, loader, make_batches, run_model

L_CKPTS = [f"runs/seq/pod_sync2/L{i}/best.pt" for i in range(1, 7)]
M_CKPTS = [f"runs/takeover/2026-11-17/remote4090/M{i}/best.pt" for i in range(4, 10)]


@torch.inference_mode()
def score_ckpts(tr_split, feeds, ckpts, dev, budget=20000, workers=4):
    co = tr_split.co
    m = tr_split.m[feeds]
    out_co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    n_rows = int(out_co[-1])
    # Map global feed_id -> local index [0..len(feeds)-1]
    f2loc = np.full(len(tr_split), -1, dtype=np.int32)
    f2loc[feeds] = np.arange(len(feeds), dtype=np.int32)

    batches = make_batches(tr_split.m, feeds, budget, None, shuffle=False)
    acc = np.zeros(n_rows, dtype=np.float64)
    for ck_p in ckpts:
        t0 = time.time()
        ck = torch.load(ck_p, weights_only=True, map_location="cpu")
        mdl = SeqRanker(**ck["cfg"]).to(dev).eval()
        mdl.load_state_dict(ck["state"])
        sc = np.empty(n_rows, dtype=np.float32)
        for b in loader(tr_split, batches, 256, workers):
            fb = b.pop("feeds").numpy()
            if dev.type == "cuda":
                b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
            logits = run_model(mdl, b).float().cpu().numpy()
            for r, f in enumerate(fb):
                li = f2loc[f]
                sc[out_co[li] : out_co[li + 1]] = logits[r, : m[li]]
        acc += sc / len(ckpts)
        print(f"  Scored {Path(ck_p).parent.name} on {len(feeds):,} feeds ({n_rows:,} rows) in {time.time()-t0:.1f}s", flush=True)
    return acc.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("runs/v042/random_533k_scores"))
    ap.add_argument("--min-adv", type=float, default=0.50)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--budget", type=int, default=24000)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    adv = np.load("artifacts/random_feeds/train_adv.npy")
    feeds = np.flatnonzero(adv >= a.min_adv).astype(np.int64)
    np.save(a.out / "feeds_533k.npy", feeds)
    print(f"Scoring ALL {len(feeds):,} randomized train feeds (adv>={a.min_adv}) on {dev}...", flush=True)

    tr = Split("artifacts/nn", "data/competition", "train", mmap=True)
    sL = score_ckpts(tr, feeds, L_CKPTS, dev, a.budget, a.workers)
    np.save(a.out / "L6_533k.npy", sL)
    sM = score_ckpts(tr, feeds, M_CKPTS, dev, a.budget, a.workers)
    np.save(a.out / "M6_533k.npy", sM)
    print(f"DONE scoring 533k random feeds (6L + 6M) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
