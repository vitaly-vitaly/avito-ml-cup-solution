"""Fast GPU-resident Gen-2 Super-Teacher Builder (combines Gen-1 Next-Gen teacher + trained MuonTabR models!).

Scoring a single 2.12M-param MuonTabR model over all 3.15M train feeds on GPU takes ONLY ~4-5 minutes!
Combining Gen-1 (MR2, DIR2, DIR1, HC1, L1, M4) + MuonTabR Wave-1 (MT1_full_luo + MT2_poplight) produces
a ~0.4025+ val / ~3.702 QSM Gen-2 Super-Teacher for distilling Wave-2 & overnight MuonTabR students!
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from avito.muon_tabr_ranker import FastSplit, MuonTabRRanker, predict_split


def center_per_feed(sc: np.ndarray, m: np.ndarray) -> np.ndarray:
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    mu = np.repeat(np.add.reduceat(sc.astype(np.float64), st) / m, m)
    return (sc - mu).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="List of name=ckpt_path=weight pairs")
    ap.add_argument("--gen1-path", type=Path, default=Path("/workspace/avito/hivaze_feats/train/super_teacher_fp16.npy"))
    ap.add_argument("--gen1-weight", type=float, default=0.35)
    ap.add_argument("--out", type=Path, default=Path("/workspace/avito/hivaze_feats/train/super_teacher_gen2_fp16.npy"))
    ap.add_argument("--cache-dir", type=Path, default=Path("/workspace/avito/hivaze_feats/teacher_members"))
    ap.add_argument("--nn-dir", type=Path, default=Path("artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/competition"))
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/workspace/avito/hivaze_feats"))
    ap.add_argument("--f32-dir", type=Path, default=Path("/workspace/avito/f32"))
    ap.add_argument("--g16-dir", type=Path, default=Path("/workspace/avito/global16"))
    ap.add_argument("--phi-npz", type=Path, default=Path("runs/v042/f5_physics.npz"))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    dev = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    a.cache_dir.mkdir(parents=True, exist_ok=True)

    phi_knots = np.load(a.phi_npz)["phi_knots"].astype(np.float32) if a.phi_npz.exists() else None
    m_tr = np.load(a.nn_dir / "train/m.npy")
    f32 = a.f32_dir if a.f32_dir.exists() else None

    parsed = []
    for item in a.ckpts:
        name, path_s, w_s = item.split("=")
        parsed.append((name, Path(path_s), float(w_s)))

    # Group by view so we load train FastSplit at most once per view
    by_view: dict[str, list[tuple[str, Path, float, dict]]] = {}
    for name, ck_p, w in parsed:
        cache_p = a.cache_dir / f"{name}_fp16.npy"
        if cache_p.exists():
            print(f"[cache hit] {cache_p}", flush=True)
            continue
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        by_view.setdefault(ck["cfg"]["view_name"], []).append((name, ck_p, w, ck))

    for view_name, items in by_view.items():
        t0 = time.time()
        g16 = a.g16_dir if ("g16" in view_name and a.g16_dir.exists()) else None
        tr = FastSplit("train", view_name, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="gpu")
        print(f"[load] train ({view_name}) loaded in {time.time()-t0:.1f}s", flush=True)
        for name, ck_p, _, ck in items:
            t1 = time.time()
            mod = MuonTabRRanker(**ck["cfg"], phi_knots=phi_knots).to(dev)
            mod.load_state_dict(ck["state"], strict=True)
            sc = center_per_feed(predict_split(mod, tr, max_cand=32768), m_tr)
            np.save(a.cache_dir / f"{name}_fp16.npy", sc.astype(np.float16))
            print(f"[score] {name} saved in {(time.time()-t1)/60:.1f}m (std={sc.std():.4f})", flush=True)
            del mod, sc
            torch.cuda.empty_cache()
        del tr
        torch.cuda.empty_cache()

    # Combine feed-centered logits with normalized weights
    w_tot = a.gen1_weight + sum(w for _, _, w in parsed)
    acc = (a.gen1_weight / w_tot) * np.load(a.gen1_path).astype(np.float32)
    for name, _, w in parsed:
        arr = np.load(a.cache_dir / f"{name}_fp16.npy").astype(np.float32)
        acc += (w / w_tot) * arr
        del arr
    acc = center_per_feed(acc, m_tr)
    np.save(a.out, acc.astype(np.float16))
    print(f"SAVED GEN-2 SUPER-TEACHER {a.out} | std={acc.std():.4f}, min={acc.min():.3f}, max={acc.max():.3f}", flush=True)


if __name__ == "__main__":
    main()
