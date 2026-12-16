#!/usr/bin/env python3
"""v090 ROUND-B SUPER-GOD-TEACHER SCORER: Fast bf16 CUDA scorer over ALL 246.7M train rows!

Supports ALL v090 Omega architectures (`nextitem_v2_rope`, `mt_ni_omega`, `rankmixer_dcnv3`, `muon_tabr`)
with exact `OmegaFastSplit` / `ExactF32FastSplit`, producing a 493 MB `float16` train prediction file
ready to fuse into `v090_god_teacher_v2_fp16.npy` (~0.410+ teacher on 50k RAND holdout!).
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools/v060"))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import plan_bucket_batches, predict_split
from mmap_fast_split import _malloc_trim
from tools.v080.gpu.train_onetrans_v2_gpu import ExactF32FastSplit
from tools.v090.train_ftreg_gold6_bag import load_ranker_any
from tools.v090.train_mt_ni_omega_gpu import OmegaFastSplit


def fc(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    st = np.r_[0, np.cumsum(m, dtype=np.int64)][:-1]
    mu = np.add.reduceat(x, st) / np.maximum(m, 1)
    return x - np.repeat(mu, m)


@torch.no_grad()
def score_train(models: list[tuple[float, float, torch.nn.Module]], split, dev: torch.device,
                max_cand: int = 32768, max_feeds: int = 512) -> np.ndarray:
    out = np.zeros(split.n_cand, dtype=np.float16)
    all_feeds = np.arange(split.n_feeds, dtype=np.int64)
    batches = plan_bucket_batches(split.feed_sizes, all_feeds, max_cand, max_feeds, shuffle=False)
    t0 = time.time()
    for bi, bf in enumerate(batches):
        bf_arr = np.asarray(bf, dtype=np.int64)
        b = split.gather(bf_arr, with_positions=False)
        mask = b["cand_mask"]
        rows = b["cand_row"]
        m_f = mask.float()
        cnt = m_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        acc = torch.zeros_like(m_f)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            for wt, sd_ref, model in models:
                d = model.dense_features(b)
                sc = model(b, d).float()
                mu = (sc * m_f).sum(dim=1, keepdim=True) / cnt
                acc = acc + wt * ((sc - mu) / max(sd_ref, 1e-6))
        out[rows[mask].cpu().numpy()] = acc[mask].cpu().numpy().astype(np.float16)
        if (bi + 1) % 2000 == 0 or (bi + 1) == len(batches):
            el = time.time() - t0
            print(f"  [score_train {bi+1:5d}/{len(batches)}] {100*(bi+1)/len(batches):5.1f}% ({el/60:.1f}m)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=Path("/content/avito"))
    ap.add_argument("--ckpts", nargs="+", type=Path, required=True)
    ap.add_argument("--weights", nargs="+", type=float, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--behav-ckpt", type=Path, default=None)
    ap.add_argument("--max-cand", type=int, default=24576)
    ap.add_argument("--max-feeds", type=int, default=512)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    a.out.parent.mkdir(parents=True, exist_ok=True)

    wts = a.weights if a.weights is not None else [1.0 / len(a.ckpts)] * len(a.ckpts)
    wts = [w / sum(wts) for w in wts]
    assert len(wts) == len(a.ckpts)

    nn_dir = a.base / "artifacts/nn"
    data_dir = a.base / "data/competition"
    f32_dir = a.base / "data_ext/f32"
    g16_dir = a.base / "data_ext/global16"
    hfeat_dir = a.base / "data_ext/hfeat"
    phi_knots = np.load(a.base / "runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)

    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in a.ckpts]
    vw = cks[0]["cfg"]["view_name"]
    assert all(c["cfg"]["view_name"] == vw for c in cks), "All ckpts must share view_name"
    archs = [c.get("arch", "muon_tabr") for c in cks]
    need_omega = any(ar in ("mt_ni_omega", "rankmixer_dcnv3") for ar in archs)
    split_cls = OmegaFastSplit if need_omega else ExactF32FastSplit
    gd = g16_dir if "g16" in vw else None

    m_v = np.load(nn_dir / "val/m.npy").astype(np.int32)
    y_v = np.load(nn_dir / "val/target.npy").astype(np.int8)
    _, _, late_v = val_splits(str(nn_dir))

    vs = split_cls("val", vw, nn_dir, data_dir, hfeat_dir, f32_dir, gd, dev, storage="gpu")
    loaded = []
    val_blend = np.zeros(len(y_v), dtype=np.float64)
    for p, wt, ck in zip(a.ckpts, wts, cks):
        m = load_ranker_any(ck, 0, phi_knots, dev, behav_ckpt=a.behav_ckpt).eval()
        vp = fc(predict_split(m, vs).astype(np.float64), m_v)
        sd_v = float(vp.std())
        nd = ndcg_by_group(y_v, vp, m_v, (None,))["ndcg"]
        print(f"  [VAL {p.parent.name}/{p.name}] w={wt:.2f} ALL={nd.mean():.5f} LA={nd[late_v].mean():.5f} Q={qsm_loss_np(vp,y_v,m_v,m_v>0):.5f} std={sd_v:.4f}", flush=True)
        val_blend += wt * (vp / max(sd_v, 1e-6))
        loaded.append((wt, sd_v, m))
    del vs; torch.cuda.empty_cache(); gc.collect()

    nd_b = ndcg_by_group(y_v, val_blend, m_v, (None,))["ndcg"]
    print(f"  [VAL BLEND] ALL={nd_b.mean():.5f} LA={nd_b[late_v].mean():.5f} Q={qsm_loss_np(val_blend,y_v,m_v,m_v>0):.5f}", flush=True)

    tr = split_cls("train", vw, nn_dir, data_dir, hfeat_dir, f32_dir, gd, dev, storage="cpu")
    tr_out = score_train(loaded, tr, dev, max_cand=a.max_cand, max_feeds=a.max_feeds)
    np.save(a.out, tr_out)
    np.save(a.out.with_name(a.out.stem + "_val.npy"), val_blend.astype(np.float32))
    print(f"[SAVED] {a.out} shape={tr_out.shape} ({tr_out.nbytes/1e6:.1f} MB)", flush=True)
    del tr, loaded; _malloc_trim()


if __name__ == "__main__":
    main()
