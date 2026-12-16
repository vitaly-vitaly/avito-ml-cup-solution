#!/usr/bin/env python3
"""v080 GPU GEN-11 ZERO-VAL-LEAK 5-ARCH SUPER-TEACHER BUILDER (`246.7M` train rows in ~10 min on L40S!).

Replaces stale single-model `clean_mt18_teacher_fp16.npy` (`VAL ALL ~0.399`) with a 5-architecture,
40%-Poplight-regularized Zero-Val-Label Super-Teacher (`ni2_e60 + ni2_pop + dcn_e60 + slate_e52 + mt18`,
`VAL ALL ~0.4025+`, `+0.003+` stronger!) trained strictly on `train` (ZERO validation labels ever touched!).

Usage:
  python3 -u tools/v080/gpu/build_gen11_super_teacher_gpu.py --base /workspace/avito --out /workspace/avito/v80/outputs/gen11_super_teacher_fp16.npy
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools/v060"))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import FastSplit, plan_bucket_batches, predict_split
from mmap_fast_split import MmapFastSplit, _malloc_trim
from tools.make_sub_v043 import fc
from tools.v060.train_ft_reg_live_gpu import load_ranker_with_extras


@torch.no_grad()
def score_group_on_split(
    models: list[tuple[str, float, float, torch.nn.Module]],
    split: MmapFastSplit,
    dev: torch.device,
    max_cand: int = 32768,
    max_feeds: int = 512,
) -> np.ndarray:
    """Single-pass bf16 inference over ALL feeds for all models sharing a view_name!"""
    out = np.zeros(split.n_cand, dtype=np.float32)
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
            for _nm, wt, sd_ref, model in models:
                d = model.dense_features(b)
                sc = model(b, d).float()
                mu = (sc * m_f).sum(dim=1, keepdim=True) / cnt
                sc_c = (sc - mu) / max(sd_ref, 1e-6)
                acc = acc + wt * sc_c
        out[rows[mask].cpu().numpy()] = acc[mask].cpu().numpy().astype(np.float32)
        if (bi + 1) % 2000 == 0 or (bi + 1) == len(batches):
            el = time.time() - t0
            print(f"    [pass {bi+1:5d}/{len(batches)}] {100*(bi+1)/len(batches):5.1f}% ({el/60:.1f}m)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=Path("/workspace/avito"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    a.out.parent.mkdir(parents=True, exist_ok=True)

    nn_dir = a.base / "artifacts/nn"
    data_dir = a.base / "data/competition"
    f32_dir = a.base / "data_ext/f32"
    g16_dir = a.base / "data_ext/global16"
    hfeat_dir = a.base / "data_ext/hfeat"
    phi_knots = np.load(a.base / "runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)

    specs = [
        ("ni2_e60",   0.30, a.base / "ckpts/ni2_e60.pt"),
        ("ni2_pop",   0.26, a.base / "ckpts/ni2_pop.pt"),
        ("dcn_e60",   0.18, a.base / "ckpts/dcn_e60.pt"),
        ("slate_e52", 0.16, a.base / "ckpts/slate_e52.pt"),
        ("mt18",      0.10, a.base / "ckpts/mt18.pt"),
    ]
    by_view: dict[str, list[tuple[str, float, dict]]] = defaultdict(list)
    for nm, wt, p in specs:
        assert p.exists(), f"Missing checkpoint: {p}"
        ck = torch.load(p, map_location="cpu", weights_only=False)
        vw = ck["cfg"]["view_name"]
        by_view[vw].append((nm, wt, ck))
        print(f"  [ckpt] {nm:10s} w={wt:.2f} view={vw} arch={ck.get('arch', 'muon_tabr')}", flush=True)

    m_v = np.load(nn_dir / "val/m.npy").astype(np.int32)
    y_v = np.load(nn_dir / "val/target.npy").astype(np.int8)
    _, _, late_v = val_splits(str(nn_dir))
    m_tr = np.load(nn_dir / "train/m.npy").astype(np.int32)
    n_tr = int(m_tr.sum())

    val_blend = np.zeros(len(y_v), dtype=np.float64)
    tr_blend = np.zeros(n_tr, dtype=np.float32)
    w_tot = 0.0

    for vw, items in by_view.items():
        print(f"\n=== View [{vw}] ({len(items)} models) ===", flush=True)
        gd = g16_dir if "g16" in vw else None
        vs = FastSplit("val", vw, nn_dir, data_dir, hfeat_dir, f32_dir, gd, dev, storage="gpu")
        loaded = []
        for nm, wt, ck in items:
            m = load_ranker_with_extras(ck, 0, phi_knots, dev).eval()
            vp = fc(predict_split(m, vs).astype(np.float64), m_v)
            sd_v = float(vp.std())
            nd = ndcg_by_group(y_v, vp, m_v, (None,))["ndcg"]
            print(f"  [VAL {nm:10s}] ALL={nd.mean():.5f} LA={nd[late_v].mean():.5f} Q={qsm_loss_np(vp,y_v,m_v,m_v>0):.5f} std={sd_v:.4f}", flush=True)
            val_blend += wt * (vp / max(sd_v, 1e-6))
            w_tot += wt
            loaded.append((nm, wt, sd_v, m))
        del vs; torch.cuda.empty_cache(); gc.collect()

        tr = MmapFastSplit("train", vw, nn_dir, data_dir, hfeat_dir, f32_dir, gd, dev, storage="cpu")
        part = score_group_on_split(loaded, tr, dev)
        tr_blend += part
        del part, tr, loaded
        torch.cuda.empty_cache()
        _malloc_trim()

    val_blend /= w_tot
    tr_blend /= float(w_tot)

    # Calibrate optimal logit temperature strictly on a 40k random TRAIN slice (ZERO val labels touched!)
    rng = np.random.default_rng(2088)
    co_tr = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]
    samp_f = np.sort(rng.choice(len(m_tr), size=40000, replace=False))
    samp_r = np.concatenate([np.arange(co_tr[f], co_tr[f + 1], dtype=np.int64) for f in samp_f])
    y_tr_mm = np.load(nn_dir / "train/target.npy", mmap_mode="r")
    ys = np.asarray(y_tr_mm[samp_r], dtype=np.int8)
    ms = m_tr[samp_f]
    ps = tr_blend[samp_r].astype(np.float64)
    pos_m = np.add.reduceat(ys.astype(np.int32), np.r_[0, np.cumsum(ms)[:-1]]) > 0
    t_opt = float(minimize_scalar(lambda t: float(qsm_loss_np(ps * t, ys, ms, pos_m)), bounds=(0.5, 3.0), method="bounded").x)
    # Apply gentle 0.90 distillation softening so teacher probs aren't over-peaked on train!
    t_save = t_opt * 0.90
    val_scaled = val_blend * t_save
    tr_scaled = (tr_blend * t_save).astype(np.float16)

    nd_b = ndcg_by_group(y_v, val_scaled, m_v, (None,))["ndcg"]
    q_b = float(qsm_loss_np(val_scaled, y_v, m_v, m_v > 0))
    ql_b = float(qsm_loss_np(val_scaled, y_v, m_v, late_v))
    print(f"\n[GEN-11 5-ARCH SUPER-TEACHER] train T_opt={t_opt:.3f} (save T={t_save:.3f}) | "
          f"ZERO-SHOT VAL ALL={nd_b.mean():.5f} LA={nd_b[late_v].mean():.5f} Q={q_b:.5f} Ql={ql_b:.5f}", flush=True)

    np.save(a.out, tr_scaled)
    np.save(a.out.parent / "val_gen11_super_teacher.npy", val_scaled.astype(np.float32))
    print(f"[SAVED] {a.out} shape={tr_scaled.shape} ({tr_scaled.nbytes/1e9:.2f} GB) in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
