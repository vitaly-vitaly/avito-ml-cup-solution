"""Breakthrough #1 (PFD-Avito): Train-Side Privileged "God-Teacher" with Exact Additive Position Debiasing!

Warm-starts from our strongest MuonTabR checkpoint (e.g. MT12 or MT5) and trains for 3 epochs (~40m on RTX 6000 Ada)
on ALL 3,151,208 train feeds (246.7M candidates) using:
  logit_obs(i) = f_rel(x_i, z_priv_i) + (1 - p_rand) * g_bias(pos_i, M - 1 - pos_i, M)
where z_priv_i is the 12-col Train-Side Privileged pack (pfd_priv12_fp16.npy):
  - 14-day Leave-One-User-Out COEC (pos/M-debiased across all 246.7M rows, excluding same-user!)
  - 31x-Denser Train Future f5 Counter-Physics (respecting exact 16-min ingestion floor!)

At teacher-scoring time (ALL 246.7M train candidates):
  - Sets g_bias = 0 (exact randomized-order counterfactual!)
  - Uses RAND_DOM (fixing P0.8 domain_mix mismatch!) with tf32=False
  - Keeps z_priv ACTIVE so every student (MuonTabR-Edge, lag-proof poplight) learns denoised true item quality
    that transfers directly to cold Private Day 3-4 items!
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import (
    FastSplit,
    MuonTabRRanker,
    PADDING_LOGIT,
    RAND_DOM,
    equal_feed_listwise_loss,
    plan_bucket_batches,
    predict_split,
)


class PositionBiasHead(nn.Module):
    """Lightweight additive production-order & end-truncation bias absorber gated by (1 - p_rand)."""

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, pos: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # pos: [B, M] long, mask: [B, M] bool
        M_f = mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        p = pos.float()
        dist_end = (M_f - 1.0 - p).clamp_min(0.0)
        feats = torch.stack([
            torch.log1p(p),
            torch.log1p(dist_end),
            p / (M_f - 1.0).clamp_min(1.0),
            (dist_end < 0.5).float(),
            (p < 0.5).float(),
            torch.log(M_f).expand_as(p),
        ], dim=-1)
        return self.net(feats).squeeze(-1)


def center_per_feed_np(sc: np.ndarray, m: np.ndarray) -> np.ndarray:
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    mu = np.repeat(np.add.reduceat(sc.astype(np.float64), st) / m, m)
    return (sc - mu).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True, help="Strong pretrained MuonTabR checkpoint (e.g. MT12/last.pt)")
    ap.add_argument("--priv-path", type=Path, default=Path("/workspace/avito/hivaze_feats/train/pfd_priv12_fp16.npy"))
    ap.add_argument("--out-teacher", type=Path, default=Path("/workspace/avito/hivaze_feats/train/god_teacher_pfd_fp16.npy"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/v045/pfd_god_teacher"))
    ap.add_argument("--nn-dir", type=Path, default=Path("artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/competition"))
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/workspace/avito/hivaze_feats"))
    ap.add_argument("--f32-dir", type=Path, default=Path("/workspace/avito/f32"))
    ap.add_argument("--g16-dir", type=Path, default=Path("/workspace/avito/global16"))
    ap.add_argument("--phi-npz", type=Path, default=Path("runs/v042/f5_physics.npz"))
    ap.add_argument("--prand-path", type=Path, default=Path("artifacts/random_feeds/train_adv.npy"))
    ap.add_argument("--epochs", type=float, default=2.5)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--extras-mult", type=float, default=8.0)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--max-cand", type=int, default=32768)
    ap.add_argument("--max-feeds", type=int, default=512)
    ap.add_argument("--storage", choices=("gpu", "cpu"), default="cpu")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device(a.device)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    a.out_teacher.parent.mkdir(parents=True, exist_ok=True)

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"])
    view_name = cfg["view_name"]
    phi_knots = np.load(a.phi_npz)["phi_knots"].astype(np.float32) if a.phi_npz.exists() else None
    f32 = a.f32_dir if a.f32_dir.exists() else None
    g16 = a.g16_dir if ("g16" in view_name and a.g16_dir.exists()) else None

    val = FastSplit("val", view_name, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="gpu")
    tr = FastSplit("train", view_name, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage=a.storage)
    p_rand = np.nan_to_num(np.load(a.prand_path).astype(np.float32), nan=0.0)
    p_rand[tr.feed_sizes < 50] = 0.0
    tr.set_domain_mix(p_rand)
    p_rand_dev = torch.from_numpy(p_rand).to(dev)

    priv_np = np.load(a.priv_path)
    assert priv_np.shape[0] == tr.n_cand, f"priv len {priv_np.shape[0]} != {tr.n_cand}"
    n_priv = int(priv_np.shape[1])
    if priv_np.dtype != np.float16:
        priv_np = priv_np.astype(np.float16)
    # Keep priv on CPU (5.9 GB, zero-copy wrapper) to avoid GPU VRAM pressure
    tr.finetune_extras = torch.from_numpy(priv_np)
    val.finetune_extras = torch.zeros((val.n_cand, n_priv), dtype=torch.float32, device=val.sdev)
    print(f"[pfd-god] Loaded ckpt={a.ckpt} view={view_name} priv={priv_np.shape} ({time.time()-t0:.1f}s)", flush=True)

    cfg["n_finetune_extras"] = n_priv
    model = MuonTabRRanker(**cfg, phi_knots=phi_knots).to(dev)
    missing, unexpected = model.load_state_dict(ck["state"], strict=False)
    assert all(k.startswith("finetune_mlp.") for k in missing), f"Unexpected missing: {missing}"
    assert len(unexpected) == 0, f"Unexpected keys: {unexpected}"
    pos_head = PositionBiasHead(64).to(dev)

    named = list(model.named_parameters())
    opt = torch.optim.AdamW(
        [
            {"params": [p for n, p in named if not n.startswith("finetune_mlp.")], "lr_mult": 1.0},
            {"params": [p for n, p in named if n.startswith("finetune_mlp.")], "lr_mult": a.extras_mult},
            {"params": list(pos_head.parameters()), "lr_mult": a.extras_mult},
        ],
        lr=a.lr,
        weight_decay=a.wd,
        fused=(dev.type == "cuda"),
    )

    all_feeds = np.arange(tr.n_feeds, dtype=np.int64)
    n_ep_ceil = int(math.ceil(a.epochs))
    plans = [plan_bucket_batches(tr.feed_sizes, all_feeds, a.max_cand, a.max_feeds, shuffle=True, rng=rng) for _ in range(n_ep_ceil)]
    total_steps = int(round(len(plans[0]) * a.epochs))
    plan = [bf for ep in plans for bf in ep][:total_steps]
    warmup = min(400, total_steps // 15)
    print(f"[pfd-god] Training {total_steps:,} steps ({a.epochs:.1f} epochs)...", flush=True)

    _, _, late_v = val_splits(str(a.nn_dir))
    model.train()
    pos_head.train()
    loss_acc = 0.0
    for step, bf in enumerate(plan, 1):
        w_fac = min(1.0, step / max(1, warmup))
        c_fac = 0.5 * (1.0 + math.cos(math.pi * step / max(1, total_steps)))
        cur_lr = a.lr * w_fac * c_fac
        for g in opt.param_groups:
            g["lr"] = cur_lr * g["lr_mult"]

        b = tr.gather(bf, with_positions=True)
        if b["finetune_extras"].dtype != torch.float32:
            b["finetune_extras"] = b["finetune_extras"].float()
        dense = model.dense_features(b)
        pr_b = p_rand_dev[torch.as_tensor(bf, dtype=torch.long, device=dev)]  # [B]
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            f_rel = model(b, dense)
            g_pos = pos_head(b["position"], b["cand_mask"]) * b["cand_mask"].float()
            logits = f_rel + (1.0 - pr_b[:, None]) * g_pos
        loss = equal_feed_listwise_loss(logits, b["target"], b["cand_mask"], a.max_feeds)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(pos_head.parameters()), 1.0)
        opt.step()
        loss_acc += float(loss.detach())

        if step % 3000 == 0 or step == total_steps:
            model.eval()
            vsc = predict_split(model, val)
            nd = ndcg_by_group(val.targets, vsc, val.feed_sizes, (None,))["ndcg"]
            q = qsm_loss_np(vsc, val.targets, val.feed_sizes, val.feed_sizes > 0)
            print(
                f"  step {step:6d}/{total_steps} ({(time.time()-t0)/60:.1f}m) | loss={loss_acc/min(3000,step):.4f} "
                f"| val(z_priv=0)={nd.mean():.5f} late={nd[late_v].mean():.5f} QSM={q:.5f}",
                flush=True,
            )
            loss_acc = 0.0
            model.train()

    torch.save({"cfg": cfg, "state": model.state_dict(), "pos_head": pos_head.state_dict()}, a.out_dir / "god_teacher.pt")

    # Score ALL 3,151,208 train feeds with g_bias = 0, RAND_DOM (fixing P0.8!), tf32 = False, z_priv ACTIVE!
    print("[pfd-god] Scoring all 246.7M train rows with g_bias=0, RAND_DOM, z_priv ACTIVE...", flush=True)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model.eval()
    # Force pure randomized domain (RAND_DOM = 1) at counterfactual teacher scoring time!
    tr.set_domain_mix(np.ones(tr.n_feeds, dtype=np.float32))
    out_sc = np.empty(tr.n_cand, dtype=np.float32)
    eval_batches = plan_bucket_batches(tr.feed_sizes, all_feeds, a.max_cand, a.max_feeds, shuffle=False)
    with torch.inference_mode():
        for bi, bf in enumerate(eval_batches):
            b = tr.gather(bf)
            if b["finetune_extras"].dtype != torch.float32:
                b["finetune_extras"] = b["finetune_extras"].float()
            dense = model.dense_features(b)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                f_rel = model(b, dense)
            flat_sc = f_rel.float()[b["cand_mask"]].cpu().numpy()
            flat_r = b["cand_row"][b["cand_mask"]].cpu().numpy()
            out_sc[flat_r] = flat_sc
            if (bi + 1) % 3000 == 0 or (bi + 1) == len(eval_batches):
                print(f"  scored batch {bi+1}/{len(eval_batches)} ({(time.time()-t0)/60:.1f}m)", flush=True)

    # Check God-Teacher quality on random train feeds (p_rand > 0.5)!
    out_sc = center_per_feed_np(out_sc, tr.feed_sizes)
    rand_f = np.flatnonzero(p_rand > 0.5)[:15000]
    co = np.r_[0, np.cumsum(tr.feed_sizes, dtype=np.int64)]
    r_idx = np.concatenate([np.arange(co[f], co[f + 1]) for f in rand_f])
    y_tr_sub = tr.targets[r_idx].numpy() if hasattr(tr.targets, "numpy") else np.asarray(tr.targets[r_idx])
    nd_god = ndcg_by_group(y_tr_sub, out_sc[r_idx], tr.feed_sizes[rand_f], (None,))["ndcg"].mean()
    print(f"[pfd-god] GOD-TEACHER random-train 15k NDCG = {nd_god:.5f} | std={out_sc.std():.4f}", flush=True)

    np.save(a.out_teacher, out_sc.astype(np.float16))
    print(f"[pfd-god] SAVED {a.out_teacher} in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
