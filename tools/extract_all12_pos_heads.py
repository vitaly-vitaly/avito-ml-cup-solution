"""Extract ALL 12 models' pos_head outputs (L1..L6 and M4..M9) + compact 32-dim PCA of penultimate
256-dim representations for BOTH val and test!"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from avito.seqrank import SeqRanker, Split, loader, make_batches, run_model
from tools.make_sub3 import zscore

OUT = Path("runs/v042/pos_heads_12")
L_CKPTS = [f"runs/seq/pod_sync2/L{i}/best.pt" for i in range(1, 7)]
M_CKPTS = [f"runs/takeover/2026-11-17/remote4090/M{i}/best.pt" for i in range(4, 10)]


@torch.inference_mode()
def extract_group(split_obj, ckpts, device="cpu", threads=16):
    dev = torch.device(device)
    if dev.type == "cpu":
        torch.set_num_threads(threads)
    n = int(split_obj.co[-1])
    m = split_obj.m
    sum_raw = np.zeros((n, 4), dtype=np.float64)
    sum_z = np.zeros((n, 4), dtype=np.float64)
    batches = make_batches(m, np.arange(len(split_obj)), 12000, None, shuffle=False)

    for ck_path in ckpts:
        t0 = time.time()
        ck = torch.load(ck_path, weights_only=True, map_location="cpu")
        model = SeqRanker(**ck["cfg"]).to(dev).eval()
        model.load_state_dict(ck["state"])
        out = np.zeros((n, 4), dtype=np.float32)
        for b in loader(split_obj, batches, 256, 4):
            feeds = b.pop("feeds").numpy()
            if dev.type == "cuda":
                b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                _ = run_model(model, b)
            pos = model.pos_out.float().cpu().numpy()
            for r, f in enumerate(feeds):
                sl = slice(split_obj.co[f], split_obj.co[f + 1])
                out[sl] = pos[r, : split_obj.m[f], :4]
        sum_raw += out / len(ckpts)
        for j in range(4):
            sum_z[:, j] += zscore(out[:, j], m) / len(ckpts)
        print(f"  [{split_obj.name}] {Path(ck_path).parent.name} done in {time.time()-t0:.1f}s ({device})", flush=True)
    return sum_raw.astype(np.float32), sum_z.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for sp in ("val", "test"):
        split_obj = Split("artifacts/nn", "data/competition", sp)
        lr, lz = extract_group(split_obj, L_CKPTS, device=a.device, threads=a.threads)
        np.save(OUT / f"L6_{sp}_raw.npy", lr)
        np.save(OUT / f"L6_{sp}_z.npy", lz)
        mr, mz = extract_group(split_obj, M_CKPTS, device=a.device, threads=a.threads)
        np.save(OUT / f"M6_{sp}_raw.npy", mr)
        np.save(OUT / f"M6_{sp}_z.npy", mz)
        print(f"Saved ALL-12 pos_heads for {sp} to {OUT}", flush=True)


if __name__ == "__main__":
    main()
