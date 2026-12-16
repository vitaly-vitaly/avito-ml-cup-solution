"""Score our Multi-Family Next-Gen + SeqRanker Super-Teacher on ALL 3,151,208 train feeds!

Produces a single float16 teacher file [246,745,836] (~493 MB) of feed-centered ensemble logits
for MuonTabR soft-target distillation (target = 0.5 * clicks + 0.5 * softmax(teacher)).

Models combined (diverse 4-architecture teacher — way more diverse than a single-family teacher!):
  - MR2_MegaV2 (MegaRankerV2, d=320, G16)
  - DIR1_DeepInt (DeepInteractRanker, d=320, 8-caps, noG16)
  - DIR2_DeepInt_G16 (DeepInteractRanker, d=352, 12-caps, G16)
  - HC1_HierCat_G16 (HierCatRanker, d=352, 12-caps, G16) [if present]
  - HC2_HierCat_noG16 (HierCatRanker, d=352, 12-caps, noG16) [if present]
  - L1, L2, L3, M4, M5, M6 (SeqRanker diverse 6-model subset)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from avito.deep_interact_ranker import DeepInteractRanker, run_dir
from avito.hiercat_ranker import HierCatRanker, run_hc
from avito.megaranker import MegaSplit, mega_loader, to_device
from avito.megaranker_v2 import MegaRankerV2, run_model
from avito.seqrank import SeqRanker, make_batches
from avito.seqrank import Split as SeqSplit
from avito.seqrank import loader as seq_loader
from avito.seqrank import run_model as run_seq


def center_per_feed(sc: np.ndarray, m: np.ndarray) -> np.ndarray:
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    mu = np.repeat(np.add.reduceat(sc.astype(np.float64), st) / m, m)
    return (sc - mu).astype(np.float32)


@torch.inference_mode()
def score_mega_family(model, run_fn, split: MegaSplit, budget: int, workers: int, dev: torch.device) -> np.ndarray:
    model.eval()
    feeds = np.arange(len(split), dtype=np.int64)
    batches = make_batches(split.m, feeds, budget, None, shuffle=False)
    out = np.zeros(int(split.co[-1]), dtype=np.float32)
    t0 = time.time()
    for bi, b in enumerate(mega_loader(split, batches, 256, workers)):
        fb = b.pop("feeds").numpy()
        lg = run_fn(model, to_device(b, dev)).float().cpu().numpy()
        for row, f in enumerate(fb):
            out[split.co[f] : split.co[f + 1]] = lg[row, : split.m[f]]
        if (bi + 1) % 20000 == 0 or (bi + 1) == len(batches):
            print(f"    batch {bi+1}/{len(batches)} ({(time.time()-t0)/60:.1f}m)", flush=True)
    return out


@torch.inference_mode()
def score_seq_family(model, split: SeqSplit, budget: int, workers: int, dev: torch.device) -> np.ndarray:
    model.eval()
    feeds = np.arange(len(split), dtype=np.int64)
    batches = make_batches(split.m, feeds, budget, None, shuffle=False)
    out = np.zeros(int(split.co[-1]), dtype=np.float32)
    t0 = time.time()
    for bi, b in enumerate(seq_loader(split, batches, 256, workers)):
        fb = b.pop("feeds").numpy()
        lg = run_seq(model, to_device(b, dev)).float().cpu().numpy()
        for row, f in enumerate(fb):
            out[split.co[f] : split.co[f + 1]] = lg[row, : split.m[f]]
        if (bi + 1) % 20000 == 0 or (bi + 1) == len(batches):
            print(f"    batch {bi+1}/{len(batches)} ({(time.time()-t0)/60:.1f}m)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/workspace/avito/hivaze_feats/train/super_teacher_fp16.npy"))
    ap.add_argument("--cache-dir", type=Path, default=Path("/workspace/avito/hivaze_feats/teacher_members"))
    ap.add_argument("--f32-dir", default="/workspace/avito/f32")
    ap.add_argument("--g16-dir", default="/workspace/avito/global16")
    ap.add_argument("--phi-npz", default="runs/v042/f5_physics.npz")
    ap.add_argument("--budget", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--members", default="all", help="comma list of members to score (e.g. MR2,DIR2,DIR1,L1,L2,L3,M4,M5,M6) or all")
    ap.add_argument("--combine-only", action="store_true")
    ap.add_argument("--mmap", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    dev = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    a.cache_dir.mkdir(parents=True, exist_ok=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)

    phi_knots = np.load(a.phi_npz)["phi_knots"].astype(np.float32) if Path(a.phi_npz).exists() else None
    m_tr = np.load("artifacts/nn/train/m.npy")
    n_cand = int(m_tr.sum())

    # Specs: (name, family, ckpt_path, weight)
    specs = [
        ("MR2",  "mega", Path("runs/v044/MR2_MegaV2/best.pt"),         0.25),
        ("MR3",  "mega", Path("runs/v044/MR3_MegaV2_d384/best.pt"),    0.18),
        ("DIR2", "dir",  Path("runs/v044/DIR2_DeepInt_G16/best.pt"),   0.25),
        ("DIR1", "dir",  Path("runs/v044/DIR1_DeepInt/best.pt"),       0.12),
        ("HC1",  "hc",   Path("runs/v044/HC1_HierCat_G16/best.pt"),    0.18),
        ("HC2",  "hc",   Path("runs/v044/HC2_HierCat_noG16/best.pt"),  0.04),
        ("L1",   "seq",  Path("runs/seq/pod_sync2/L1/best.pt"),        0.10),
        ("L2",   "seq",  Path("runs/seq/pod_sync2/L2/best.pt"),        0.04),
        ("L3",   "seq",  Path("runs/seq/pod_sync2/L3/best.pt"),        0.04),
        ("M4",   "seq",  Path("runs/takeover/2026-11-17/remote4090/M4/best.pt"), 0.10),
        ("M5",   "seq",  Path("runs/takeover/2026-11-17/remote4090/M5/best.pt"), 0.04),
        ("M6",   "seq",  Path("runs/takeover/2026-11-17/remote4090/M6/best.pt"), 0.04),
    ]
    want = None if a.members == "all" else set(a.members.split(","))
    active = [s for s in specs if s[2].exists() and (want is None or s[0] in want)]
    print(f"Active teacher members ({len(active)}): {[s[0] for s in active]}", flush=True)

    # Score Next-Gen models (sharing one MegaSplit)
    ng_specs = [] if a.combine_only else [s for s in active if s[1] in ("mega", "dir", "hc") and not (a.cache_dir / f"{s[0]}_fp16.npy").exists()]
    if ng_specs:
        tr_mega = MegaSplit("artifacts/nn", "data/competition", "train", a.f32_dir, a.g16_dir, mmap=a.mmap)
        for name, fam, ck_p, _ in ng_specs:
            t0 = time.time()
            print(f"[score] {name} ({fam}) from {ck_p}...", flush=True)
            ck = torch.load(ck_p, map_location="cpu", weights_only=False)
            if fam == "mega":
                mod, rfn = MegaRankerV2(**ck["cfg"], phi_knots=phi_knots).to(dev), run_model
            elif fam == "dir":
                mod, rfn = DeepInteractRanker(**ck["cfg"], phi_knots=phi_knots).to(dev), run_dir
            else:
                mod, rfn = HierCatRanker(**ck["cfg"], phi_knots=phi_knots).to(dev), run_hc
            mod.load_state_dict(ck["state"], strict=True)
            sc = center_per_feed(score_mega_family(mod, rfn, tr_mega, a.budget, a.workers, dev), m_tr)
            np.save(a.cache_dir / f"{name}_fp16.npy", sc.astype(np.float16))
            print(f"  saved {name} in {(time.time()-t0)/60:.1f}m (std={sc.std():.4f})", flush=True)
            del mod, sc
            torch.cuda.empty_cache()
        del tr_mega

    # Score SeqRanker models (sharing one SeqSplit)
    sq_specs = [] if a.combine_only else [s for s in active if s[1] == "seq" and not (a.cache_dir / f"{s[0]}_fp16.npy").exists()]
    if sq_specs:
        tr_seq = SeqSplit("artifacts/nn", "data/competition", "train", mmap=a.mmap)
        for name, _, ck_p, _ in sq_specs:
            t0 = time.time()
            print(f"[score] {name} (seq) from {ck_p}...", flush=True)
            ck = torch.load(ck_p, map_location="cpu", weights_only=False)
            mod = SeqRanker(**ck["cfg"]).to(dev)
            mod.load_state_dict(ck["state"], strict=True)
            sc = center_per_feed(score_seq_family(mod, tr_seq, a.budget * 2, a.workers, dev), m_tr)
            np.save(a.cache_dir / f"{name}_fp16.npy", sc.astype(np.float16))
            print(f"  saved {name} in {(time.time()-t0)/60:.1f}m (std={sc.std():.4f})", flush=True)
            del mod, sc
            torch.cuda.empty_cache()
        del tr_seq

    # Combine with std-normalized weights (P0.8 fix: match cross-family logit scale before blending!)
    w_sum = sum(s[3] for s in active)
    acc = np.zeros(n_cand, dtype=np.float32)
    sds = []
    for name, _, _, w in active:
        arr = np.load(a.cache_dir / f"{name}_fp16.npy").astype(np.float32)
        sd = float(arr[::100].std()) + 1e-6
        sds.append(sd)
        acc += (w / w_sum) * (arr / sd)
        del arr
    acc = center_per_feed(acc * float(np.mean(sds)), m_tr)
    np.save(a.out, acc.astype(np.float16))
    print(f"SAVED SUPER-TEACHER {a.out} | std={acc.std():.4f}, min={acc.min():.3f}, max={acc.max():.3f}", flush=True)


if __name__ == "__main__":
    main()
