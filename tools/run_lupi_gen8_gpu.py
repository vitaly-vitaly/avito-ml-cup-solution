"""Zero-Val-Label Cross-Fitted Privileged Distillation (`LUPI-Gen8`) for Gen-7/Gen-8 NextItemCrossSetRanker!

Strict Zero-Leakage Protocol:
  1. Validation Proof Mode (`--split val`):
       - Takes a strictly ZERO-`y_v`-LABEL privileged teacher `T_priv_val` (train-only Stage-1 + wcp0 + live physics + hits - negs).
       - Splits `val` into 5 strict user-grouped folds (`make_seed42_user_folds`).
       - Fine-tunes pretrained `NextItemCrossSetRanker` on folds != k with PURE soft listwise KL to `softmax(T_priv_val / T)`
         plus L2-SP anchor toward pretrained weights (`l2sp_wd`), ZERO ground-truth labels `y_v` touched!
       - Scores held-out fold k -> evaluates out-of-fold lift against true `y_v` (overall, ~has_fut, QSM, QSM_late)!
  2. Test Cross-Fitted Mode (`--split test`, ONLY run after `--split val` proves clean OOF lift!):
       - Splits `test` (28,595 feeds) into 5 strict user-grouped folds.
       - Fine-tunes on 4/5 of `test` using `softmax(T_priv_test / T)` and scores the strictly unseen held-out 1/5 fold!
       - Saves `val_lupi_scores.npy` / `test_lupi_scores.npy` and pure deltas `val_dz.npy` / `test_dz.npy` for parity checking!
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import (
    PADDING_LOGIT,
    FastSplit,
    MuonTabRRanker,
    plan_bucket_batches,
    predict_split,
)
from avito.nextitem_ranker import NextItemCrossSetRanker
from tools.finetune_muon_tabr import make_seed42_user_folds


def soft_kl_listwise_loss(
    scores: torch.Tensor,
    teacher_logits: torch.Tensor,
    mask: torch.Tensor,
    feed_weights: torch.Tensor,
    temp: float = 1.0,
    max_feeds: int = 128,
) -> torch.Tensor:
    log_p = torch.log_softmax(scores.masked_fill(~mask, PADDING_LOGIT), dim=1)
    with torch.no_grad():
        t_prob = torch.softmax((teacher_logits / max(temp, 1e-3)).masked_fill(~mask, PADDING_LOGIT), dim=1) * mask
    per_feed = -(t_prob * log_p).sum(1)
    return (per_feed * feed_weights).sum() / float(max(1, max_feeds))


def train_lupi_fold(
    ck: dict,
    phi_knots: np.ndarray | None,
    sp: FastSplit,
    tr_feeds: np.ndarray,
    teacher_g: torch.Tensor,
    feed_w_g: torch.Tensor,
    seed: int,
    epochs: int,
    lr: float,
    wd: float,
    l2sp_wd: float,
    temp: float,
    warmup: int,
    ema_decay: float,
    max_cand: int,
    max_feeds: int,
    dev: torch.device,
) -> torch.nn.Module:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cfg = dict(ck["cfg"])
    if ck.get("arch") == "nextitem_crossset":
        model: torch.nn.Module = NextItemCrossSetRanker(**cfg, phi_knots=phi_knots).to(dev)
    else:
        model = MuonTabRRanker(**cfg, phi_knots=phi_knots).to(dev)
    model.load_state_dict(ck["state"], strict=True)
    model.use_validation_domain()
    model.train()

    named = list(model.named_parameters())
    init_params = (
        {n: p.detach().clone() for n, p in named if p.ndim >= 2}
        if l2sp_wd > 0.0
        else None
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, fused=(dev.type == "cuda"))
    steps_per_ep = len(plan_bucket_batches(sp.feed_sizes, tr_feeds, max_cand, max_feeds, shuffle=False))
    total_steps = steps_per_ep * epochs
    ema_from = int(0.3 * steps_per_ep)
    avg = None
    step = 0
    for _ in range(epochs):
        batches = plan_bucket_batches(sp.feed_sizes, tr_feeds, max_cand, max_feeds, shuffle=True, rng=rng)
        for bf in batches:
            w_fac = min(1.0, (step + 1) / max(1, warmup))
            c_fac = 0.5 * (1.0 + math.cos(math.pi * min(step, total_steps) / max(1, total_steps)))
            cur_lr = lr * w_fac * c_fac
            for g in opt.param_groups:
                g["lr"] = cur_lr
            b = sp.gather(bf)
            dense = model.dense_features(b)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                sc = model(b, dense)
            tl = teacher_g[b["cand_row"]]
            fw = feed_w_g[torch.as_tensor(bf, device=dev, dtype=torch.long)]
            loss = soft_kl_listwise_loss(sc, tl, b["cand_mask"], fw, temp=temp, max_feeds=max_feeds)
            if init_params is not None:
                l2sp = sum(((p - init_params[n]).float().pow(2).sum() for n, p in named if n in init_params))
                loss = loss + 0.5 * float(l2sp_wd) * l2sp
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step >= ema_from:
                if avg is None:
                    avg = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(ema_decay))
                avg.update_parameters(model)
            step += 1
    assert avg is not None
    return avg.module


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--split", choices=("val", "test"), required=True)
    ap.add_argument("--teacher-npy", type=Path, required=True, help="Zero-label privileged teacher logits [n_cand]")
    ap.add_argument("--feed-weight-npy", type=Path, default=None, help="Optional per-feed weight [n_feeds] (e.g. upweight privileged feeds)")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--nn-dir", type=Path, default=Path("artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/competition"))
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/workspace/avito/hivaze_feats"))
    ap.add_argument("--f32-dir", type=Path, default=Path("/workspace/avito/f32"))
    ap.add_argument("--g16-dir", type=Path, default=Path("/workspace/avito/global16"))
    ap.add_argument("--phi-npz", type=Path, default=Path("runs/v042/f5_physics.npz"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--l2sp-wd", type=float, default=2e-4)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--ema", type=float, default=0.985)
    ap.add_argument("--max-cand", type=int, default=8192)
    ap.add_argument("--max-feeds", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    a.output.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    view_name = ck["cfg"]["view_name"]
    phi_knots = np.load(a.phi_npz)["phi_knots"].astype(np.float32) if a.phi_npz.exists() else None
    f32 = a.f32_dir if a.f32_dir.exists() else None
    g16 = a.g16_dir if ("g16" in view_name and a.g16_dir.exists()) else None
    sp = FastSplit(a.split, view_name, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="gpu")

    t_np = np.clip(np.load(a.teacher_npy).astype(np.float32), -15.0, 15.0)
    assert len(t_np) == sp.n_cand, f"teacher len {len(t_np)} != {sp.n_cand}"
    teacher_g = torch.from_numpy(t_np).to(dev)
    if a.feed_weight_npy is not None and a.feed_weight_npy.exists():
        fw_np = np.load(a.feed_weight_npy).astype(np.float32)
        fw_np = fw_np / max(float(fw_np.mean()), 1e-6)
    else:
        fw_np = np.ones(len(sp.feed_sizes), dtype=np.float32)
    feed_w_g = torch.from_numpy(fw_np).to(dev)

    # Pretrained baseline score
    if ck.get("arch") == "nextitem_crossset":
        base_mod: torch.nn.Module = NextItemCrossSetRanker(**ck["cfg"], phi_knots=phi_knots).to(dev)
    else:
        base_mod = MuonTabRRanker(**ck["cfg"], phi_knots=phi_knots).to(dev)
    base_mod.load_state_dict(ck["state"], strict=True)
    base_sc = predict_split(base_mod, sp)
    del base_mod

    fids = np.load(a.nn_dir / f"{a.split}/feed_id.npy")
    folds = make_seed42_user_folds(sp.user_ids, fids, a.folds)
    oof = np.zeros(sp.n_cand, dtype=np.float32)
    for fi, (tr_f, va_f) in enumerate(folds):
        for s in range(a.seeds):
            mod = train_lupi_fold(
                ck, phi_knots, sp, tr_f, teacher_g, feed_w_g, 5000 + 100 * fi + s,
                a.epochs, a.lr, a.wd, a.l2sp_wd, a.temp, a.warmup, a.ema, a.max_cand, a.max_feeds, dev,
            )
            oof += predict_split(mod, sp, va_f) / float(a.seeds)
            del mod
        print(f"  [lupi-{a.split}] fold {fi} done ({(time.time()-t0)/60:.1f}m)", flush=True)

    dz = oof - base_sc
    np.save(a.output / f"{a.split}_lupi_scores.npy", oof)
    np.save(a.output / f"{a.split}_dz.npy", dz)
    print(
        f"[lupi-{a.split}] SAVED {a.output} | base_sd={base_sc.std():.4f} lupi_sd={oof.std():.4f} "
        f"dz_sd={dz.std():.4f} corr={float(np.corrcoef(base_sc, oof)[0,1]):.5f} in {(time.time()-t0)/60:.1f}m",
        flush=True,
    )
    if a.split == "val":
        _, _, late_v = val_splits(str(a.nn_dir))
        for tag, sc in [("base_tr", base_sc), ("lupi_oof", oof), ("mix_50_50", 0.5 * base_sc + 0.5 * oof)]:
            nd = ndcg_by_group(sp.targets, sc, sp.feed_sizes, (None,))["ndcg"]
            qa = qsm_loss_np(sc, sp.targets, sp.feed_sizes, sp.feed_sizes > 0)
            ql = qsm_loss_np(sc, sp.targets, sp.feed_sizes, late_v)
            print(f"  {tag:10s} | val={nd.mean():.6f} late={nd[late_v].mean():.5f} QSM={qa:.5f} Ql={ql:.5f}", flush=True)


if __name__ == "__main__":
    main()
