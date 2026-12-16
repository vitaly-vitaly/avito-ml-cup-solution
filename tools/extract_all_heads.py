"""Fast single-load batched extraction of averaged pos_head outputs (rel, last3, first3, pair)
across L1..L6 and M4..M9 for BOTH val and test. Saves compact [N, 4] float32 arrays (~30 MB total)."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from avito.seqrank import SeqRanker, Split, loader, make_batches, run_model
from tools.make_sub3 import zscore

L_CKPTS = [f"runs/seq/pod_sync2/L{i}/best.pt" for i in range(1, 4)]
M_CKPTS = [f"runs/takeover/2026-11-17/remote4090/M{i}/best.pt" for i in range(4, 7)]


@torch.inference_mode()
def extract_group(split_obj, ckpts, threads=24):
    torch.set_num_threads(threads)
    n = int(split_obj.co[-1])
    m = split_obj.m
    sum_raw = np.zeros((n, 4), dtype=np.float64)
    sum_z = np.zeros((n, 4), dtype=np.float64)
    batches = make_batches(m, np.arange(len(split_obj)), 12000, None, shuffle=False)

    for idx_m, ck_path in enumerate(ckpts):
        t0 = time.time()
        ck = torch.load(ck_path, weights_only=True, map_location="cpu")
        model = SeqRanker(**ck["cfg"]).eval()
        model.load_state_dict(ck["state"])
        out = np.zeros((n, 4), dtype=np.float32)
        for b in loader(split_obj, batches, 256, 4):
            feeds = b.pop("feeds").numpy()
            _ = run_model(model, b)
            pos = model.pos_out.float().numpy()
            for r, f in enumerate(feeds):
                sl = slice(split_obj.co[f], split_obj.co[f + 1])
                out[sl] = pos[r, : split_obj.m[f], :4]
        sum_raw += out / len(ckpts)
        for j in range(4):
            sum_z[:, j] += zscore(out[:, j], m) / len(ckpts)
        print(f"  [{split_obj.name}] {Path(ck_path).parent.name} done in {time.time()-t0:.1f}s", flush=True)
    return sum_raw.astype(np.float32), sum_z.astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--splits", nargs="+", default=["val", "test"])
    p.add_argument("--threads", type=int, default=24)
    p.add_argument("--out", type=Path, default=Path("runs/pos-heads-v1"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for sp in a.splits:
        split_obj = Split("artifacts/nn", "data/competition", sp)
        lr, lz = extract_group(split_obj, L_CKPTS, threads=a.threads)
        np.save(a.out / f"L_{sp}_raw.npy", lr)
        np.save(a.out / f"L_{sp}_z.npy", lz)
        mr, mz = extract_group(split_obj, M_CKPTS, threads=a.threads)
        np.save(a.out / f"M_{sp}_raw.npy", mr)
        np.save(a.out / f"M_{sp}_z.npy", mz)
        print(f"Saved {sp} L & M pos_heads to {a.out}", flush=True)


if __name__ == "__main__":
    main()
