#!/usr/bin/env python3
"""v090 Track D.2: Candidate-Subset Test-Time Augmentation (TTA) Probe.

Evaluates a set-attention checkpoint (default: ni2_full_g4_e60) on official val:
  - Baseline: single full-feed pass (must match saved val_scores_qsm.npy = 0.40231)
  - TTA-A (exact plan spec): 4 random 70% candidate-subset passes, averaged per candidate
    (any rare candidate missed in all 4 passes falls back to full pass)
  - TTA-B: full pass + 4 random 70% passes averaged
  - TTA-C: balanced 4-fold 75% drop-one-quarter subsets (every candidate scored exactly 3x)
  - Both raw logit averaging and within-subset-centered averaging, plus M>100 long-feed slice!

Acceptance bar per plan: keep only if val ALL >= +0.0005 over single full pass.
Works on both CPU (multi-threaded) and CUDA.
"""
from __future__ import annotations

import os
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
SCR = ROOT / "scratch/gpu_v060/outputs"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import FastSplit, plan_bucket_batches
from tools.make_sub_v043 import fc
from tools.plateau_lib import paired
from tools.v060.train_ft_reg_live_gpu import load_ranker_with_extras


@torch.inference_mode()
def score_pass(model, split: FastSplit, feed_ids: np.ndarray, subset_mode: str, keep_prob: float,
               fold_k: int, n_folds: int, seed: int, max_cand: int, center_sub: bool) -> tuple[np.ndarray, np.ndarray]:
    """Run one inference pass over feed_ids; returns (scores[n_cand], covered_mask[n_cand])."""
    dev = split.compute_dev
    rng = np.random.default_rng(seed)
    batches = plan_bucket_batches(split.feed_sizes, feed_ids, max_cand, 256, shuffle=False)
    out = np.zeros(split.n_cand, dtype=np.float64)
    cov = np.zeros(split.n_cand, dtype=np.int32)
    t0 = time.time()

    for bi, bf in enumerate(batches):
        b = split.gather(bf)
        if subset_mode != "full":
            cm = b["cand_mask"].cpu().numpy()  # (B, M_max)
            B, Mmax = cm.shape
            sub = cm.copy()
            for i in range(B):
                idx = np.flatnonzero(cm[i])
                m = len(idx)
                if m <= 6:
                    continue
                if subset_mode == "rand":
                    k = max(5, int(round(m * keep_prob)))
                    drop = rng.choice(idx, size=m - k, replace=False)
                    sub[i, drop] = False
                elif subset_mode == "kfold":
                    perm = np.random.default_rng(seed + int(bf[i])).permutation(idx)
                    # drop fold_k-th slice
                    a = (fold_k * m) // n_folds
                    e = ((fold_k + 1) * m) // n_folds
                    if m - (e - a) >= 5:
                        sub[i, perm[a:e]] = False
            sub_t = torch.from_numpy(sub).to(dev)
            b["cand_mask"] = sub_t
            b["feed_size"] = sub_t.sum(dim=1)
        dense = model.dense_features(b)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            sc = model(b, dense).float()
        m_t = b["cand_mask"]
        if center_sub:
            # Subtract per-feed mean over kept subset
            cnt = m_t.sum(dim=1, keepdim=True).clamp_min(1)
            mu = (sc * m_t).sum(dim=1, keepdim=True) / cnt
            sc = sc - mu
        rows = b["cand_row"][m_t].cpu().numpy()
        vals = sc[m_t].cpu().numpy()
        out[rows] = vals
        cov[rows] = 1
        if (bi + 1) % 25 == 0 or (bi + 1) == len(batches):
            print(f"    [{subset_mode} s={seed} k={fold_k}] batch {bi+1}/{len(batches)} ({time.time()-t0:.1f}s)", flush=True)
    return out, cov


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=SCR / "ni2_full_g4_e60/best_qsm.pt")
    ap.add_argument("--n-passes", type=int, default=4)
    ap.add_argument("--keep-prob", type=float, default=0.70)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--max-cand", type=int, default=16384)
    ap.add_argument("--max-feeds", type=int, default=0, help="0 = all 14,423 val feeds; >0 = subset for fast pilot")
    a = ap.parse_args()

    if a.device == "cpu":
        torch.set_num_threads(a.threads)
    dev = torch.device(a.device)

    phi_knots = np.load(ROOT / "runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    vw = ck["cfg"]["view_name"]
    gd = Path("/data/avito_v042/global16") if "g16" in vw else None
    vs = FastSplit("val", vw, NN, ROOT / "data/competition", Path("/data/avito_v049_cpu/hfeat"),
                   Path("/data/avito_v042/f32"), gd, dev, storage=a.device)
    model = load_ranker_with_extras(ck, 0, phi_knots, dev).eval()

    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.float32)
    uid_v = np.load(NN / "val/user_id.npy")
    _, _, late_v = val_splits(str(NN))
    all_feeds = np.arange(len(m_v), dtype=np.int64)
    if a.max_feeds > 0:
        rng_f = np.random.default_rng(42)
        feed_ids = np.sort(rng_f.choice(all_feeds, size=a.max_feeds, replace=False))
    else:
        feed_ids = all_feeds
    f_mask = np.zeros(len(m_v), dtype=bool)
    f_mask[feed_ids] = True
    r_mask = np.repeat(f_mask, m_v)
    m_sub = m_v[f_mask]
    y_sub = y_v[r_mask]
    late_sub = late_v[f_mask]
    m100_sub = m_sub > 100
    cl_sub = uid_v[f_mask]

    print(f"=== TTA PROBE [{a.ckpt.parent.name}] feeds={len(feed_ids)} dev={dev} threads={a.threads} ===", flush=True)
    p_full, _ = score_pass(model, vs, feed_ids, "full", 1.0, 0, 1, 0, a.max_cand, center_sub=False)
    p_full_c = fc(p_full[r_mask], m_sub)
    nd_full = ndcg_by_group(y_sub, p_full_c, m_sub, (None,))["ndcg"]
    q_full = float(qsm_loss_np(p_full_c, y_sub, m_sub, np.ones(len(m_sub), dtype=bool)))
    print(f"  [FULL PASS ] ALL={nd_full.mean():.5f} LATE={nd_full[late_sub].mean():.5f} M>100={nd_full[m100_sub].mean():.5f} Q={q_full:.5f}", flush=True)

    # 4 random 70% passes (both raw and centered)
    sum_raw = np.zeros(vs.n_cand, dtype=np.float64)
    sum_cen = np.zeros(vs.n_cand, dtype=np.float64)
    cnt_r = np.zeros(vs.n_cand, dtype=np.int32)
    for k in range(a.n_passes):
        pr, cr = score_pass(model, vs, feed_ids, "rand", a.keep_prob, 0, 1, 2026 + k * 101, a.max_cand, center_sub=False)
        # Also compute subset-centered version from the same pass
        sum_raw += pr
        cnt_r += cr
        # Center per feed over covered rows in this pass
        co = np.r_[0, np.cumsum(m_v)]
        prc = np.zeros_like(pr)
        for fi in feed_ids:
            s0, e0 = int(co[fi]), int(co[fi + 1])
            cm = cr[s0:e0] > 0
            if cm.any():
                prc[s0:e0][cm] = pr[s0:e0][cm] - pr[s0:e0][cm].mean()
        sum_cen += prc

    avg_raw = np.where(cnt_r > 0, sum_raw / np.maximum(cnt_r, 1), p_full)
    avg_cen = np.where(cnt_r > 0, sum_cen / np.maximum(cnt_r, 1), fc(p_full, m_v))
    mix_raw = (p_full + sum_raw) / (1.0 + cnt_r)
    mix_cen = (fc(p_full, m_v) + sum_cen) / (1.0 + cnt_r)

    # Balanced 4-fold 75% passes (every candidate scored exactly 3x!)
    sum_kf = np.zeros(vs.n_cand, dtype=np.float64)
    cnt_kf = np.zeros(vs.n_cand, dtype=np.int32)
    for k in range(4):
        pk, ck_ = score_pass(model, vs, feed_ids, "kfold", 0.75, k, 4, 9000, a.max_cand, center_sub=False)
        sum_kf += pk
        cnt_kf += ck_
    avg_kf = sum_kf / np.maximum(cnt_kf, 1)
    mix_kf = (p_full + sum_kf) / (1.0 + cnt_kf)

    variants = [
        ("TTA_rand70_raw_4x",     avg_raw[r_mask]),
        ("TTA_rand70_cen_4x",     avg_cen[r_mask]),
        ("TTA_full+rand70_raw",   mix_raw[r_mask]),
        ("TTA_full+rand70_cen",   mix_cen[r_mask]),
        ("TTA_kfold75_4x",        avg_kf[r_mask]),
        ("TTA_full+kfold75_4x",   mix_kf[r_mask]),
    ]
    out = {"ckpt": str(a.ckpt), "n_feeds": len(feed_ids), "full": {"ALL": float(nd_full.mean()), "LATE": float(nd_full[late_sub].mean()), "M100": float(nd_full[m100_sub].mean()), "Q": q_full}, "variants": []}
    for nm, sc in variants:
        sc = fc(sc, m_sub)
        nd = ndcg_by_group(y_sub, sc, m_sub, (None,))["ndcg"]
        d_all = float(nd.mean() - nd_full.mean())
        _, se_all = paired(nd - nd_full, cl_sub)
        d_late = float(nd[late_sub].mean() - nd_full[late_sub].mean())
        d_m100 = float(nd[m100_sub].mean() - nd_full[m100_sub].mean())
        q = float(qsm_loss_np(sc, y_sub, m_sub, np.ones(len(m_sub), dtype=bool)))
        verdict = "KEEP" if d_all >= 0.0005 else "KILL"
        print(f"  [{nm:22s}] ALL={nd.mean():.5f} ({d_all:+.5f}±{se_all:.5f}) LATE={nd[late_sub].mean():.5f} ({d_late:+.5f}) M>100={nd[m100_sub].mean():.5f} ({d_m100:+.5f}) Q={q:.5f} ({q-q_full:+.5f}) | {verdict}", flush=True)
        out["variants"].append(dict(name=nm, ALL=float(nd.mean()), dALL=d_all, seALL=float(se_all), LATE=float(nd[late_sub].mean()), dLATE=d_late, M100=float(nd[m100_sub].mean()), dM100=d_m100, Q=q, dQ=q-q_full, verdict=verdict))

    out_p = ROOT / "runs/v090/probe_tta.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[TTA DONE in {time.time()-t0:.1f}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
