"""Fast GPU Train-Split Scorer for Clean Zero-Val-Label Gen-7 Ensemble Self-Distillation Teacher!

Scores all 246.7M train rows with frozen train-only NextItemCrossSetRanker checkpoints (e.g. NI1 + NI3),
feed-centers and std-normalizes each teacher identically, and blends cleanly with `clean_mt18_teacher_fp16.npy`:
  T_gen7 = 0.34 * z(MT18) + 0.33 * z(NI1) + 0.33 * z(NI3)
ZERO validation labels touched! Runs in ~6 min per checkpoint on RTX 6000 Ada 48GB.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from avito.muon_tabr_ranker import FastSplit, MuonTabRRanker, predict_split
from avito.nextitem_ranker import NextItemCrossSetRanker


def feed_center_norm(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    """In-place friendly feed-centered float32 score normalized to unit global std."""
    co = np.r_[0, np.cumsum(m.astype(np.int64))]
    xf = x.astype(np.float64, copy=False)
    mu = np.add.reduceat(xf, co[:-1]) / m.astype(np.float64)
    out = (xf - np.repeat(mu, m)).astype(np.float32)
    sd = float(np.std(out[::8])) + 1e-6
    out /= sd
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", type=Path, required=True, help="Train-only .pt checkpoints to score on train")
    ap.add_argument("--base-teacher", type=Path, default=Path("/workspace/avito/hivaze_feats/train/clean_mt18_teacher_fp16.npy"))
    ap.add_argument("--base-weight", type=float, default=0.34)
    ap.add_argument("--nn-dir", type=Path, default=Path("artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/competition"))
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/workspace/avito/hivaze_feats"))
    ap.add_argument("--f32-dir", type=Path, default=Path("/workspace/avito/f32"))
    ap.add_argument("--g16-dir", type=Path, default=Path("/workspace/avito/global16"))
    ap.add_argument("--phi-npz", type=Path, default=Path("runs/v042/f5_physics.npz"))
    ap.add_argument("--storage", choices=("gpu", "cpu"), default="gpu")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    phi_knots = np.load(args.phi_npz)["phi_knots"].astype(np.float32) if args.phi_npz.exists() else None
    f32 = args.f32_dir if args.f32_dir.exists() else None
    m_tr = np.load(args.nn_dir / "train/m.npy").astype(np.int64)
    n_cand = int(m_tr.sum())

    acc = np.zeros(n_cand, dtype=np.float32)
    w_tot = 0.0
    if args.base_teacher is not None and args.base_teacher.exists() and args.base_weight > 0.0:
        bt = np.asarray(np.load(args.base_teacher, mmap_mode="r"), dtype=np.float32)
        assert len(bt) == n_cand
        acc += float(args.base_weight) * feed_center_norm(bt, m_tr)
        w_tot += float(args.base_weight)
        del bt
        print(f"[teacher] Loaded base teacher {args.base_teacher} (w={args.base_weight:.2f}, {time.time()-t0:.1f}s)", flush=True)

    rem_w = (1.0 - w_tot) / float(len(args.ckpts))
    split_cache: dict[str, FastSplit] = {}
    for ck_p in args.ckpts:
        t1 = time.time()
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        view_name = ck["cfg"]["view_name"]
        if view_name not in split_cache:
            # Clear prior view to stay well inside 48GB VRAM
            split_cache.clear()
            torch.cuda.empty_cache()
            g16 = args.g16_dir if ("g16" in view_name and args.g16_dir.exists()) else None
            split_cache[view_name] = FastSplit("train", view_name, args.nn_dir, args.data_dir, args.hfeat_dir, f32, g16, dev, storage=args.storage)
        tr = split_cache[view_name]
        if ck.get("arch") == "nextitem_crossset":
            mod = NextItemCrossSetRanker(**ck["cfg"], phi_knots=phi_knots).to(dev)
        else:
            mod = MuonTabRRanker(**ck["cfg"], phi_knots=phi_knots).to(dev)
        mod.load_state_dict(ck["state"], strict=True)
        mod.eval()
        sc = predict_split(mod, tr, max_cand=32768)
        del mod
        torch.cuda.empty_cache()
        acc += float(rem_w) * feed_center_norm(sc, m_tr)
        w_tot += float(rem_w)
        del sc
        print(f"[teacher] Scored {ck_p} (view={view_name}, w={rem_w:.3f}) in {(time.time()-t1)/60:.1f}m", flush=True)

    acc /= max(w_tot, 1e-6)
    acc = feed_center_norm(acc, m_tr)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, acc.astype(np.float16))
    print(f"[teacher] SAVED {args.out} shape={acc.shape} fp16 std={float(np.std(acc[::8])):.4f} in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
