"""CPU-Trained Periodic-Embedding (PLR) + TabM-K8 BatchEnsemble Listwise Tabular Ranker (S5_TabM_PLR_QSM) on 292k Feeds!

A SECOND genuinely distinct CPU tabular neural architecture (orthogonal to DCNv2, GBDTs, and Transformers):
  1. Periodic Linear Embeddings (PLR, Gorishniy et al. NeurIPS 2022): learnable multi-frequency sin/cos
     embeddings on standardized X299 numeric columns -> captures sharp periodic/threshold cutoffs (f1..f5,
     phi5, g16, coec12, gk26) smoothly without polynomial cross blowup!
  2. Lightweight Feed-Level Mean/Std/Max Context Normalization (slate awareness at O(B*M*d) CPU speed!).
  3. TabM-K8 BatchEnsemble (ICLR 2025): 8 implicit rank-1 sub-models sharing weights with independent
     (1 + delta_r) / (1 + delta_s) adapters & separate output heads -> trained jointly with mean
     Equal-Feed Listwise Softmax CE (QSM) + EMA!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import equal_feed_listwise_loss, plan_bucket_batches
from tools.train_v5_dcn_292k_cpu import predict_all, standardize_inplace
from tools.train_v5_standalone_292k_cpu import BASE, GK, NN, assemble_matrix


class TabMLinear(nn.Module):
    """Rank-1 BatchEnsemble linear layer for K=8 parallel sub-models."""

    def __init__(self, in_f: int, out_f: int, k: int = 8):
        super().__init__()
        self.k = k
        self.fc = nn.Linear(in_f, out_f)
        self.dr = nn.Parameter(torch.empty(k, in_f).normal_(0.0, 0.20))
        self.ds = nn.Parameter(torch.empty(k, out_f).normal_(0.0, 0.20))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, M, K, in_f]
        h = self.fc(x * (1.0 + self.dr[None, None, :, :]))
        return h * (1.0 + self.ds[None, None, :, :])


class FeedContextTabMPLRRanker(nn.Module):
    def __init__(self, n_num: int, d: int = 192, k: int = 8, n_freq: int = 4, dropout: float = 0.12):
        super().__init__()
        self.k = k
        self.cat_emb = nn.Embedding(128, 24)
        # Compact PLR on all numeric features: linear(x) + low-rank periodic sin/cos basis!
        self.plr_freq = nn.Parameter(torch.randn(n_num, n_freq) * 0.30)
        self.plr_proj = nn.Linear(n_num * 2 * n_freq, d // 2)
        self.lin_proj = nn.Linear(n_num + 24, d)
        self.in_norm = nn.LayerNorm(d + d // 2)
        self.in_fc = nn.Sequential(nn.Linear(d + d // 2, d), nn.LayerNorm(d), nn.SiLU())

        # Slate-level mean + max + rank-gap pooling (O(B*M*d) on CPU!)
        self.slate_fc = nn.Sequential(nn.Linear(3 * d, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout))

        # TabM-K8 3-layer residual trunk
        self.norm1 = nn.LayerNorm(d)
        self.tm1 = TabMLinear(d, d, k=k)
        self.norm2 = nn.LayerNorm(d)
        self.tm2 = TabMLinear(d, d, k=k)
        self.norm3 = nn.LayerNorm(d)
        self.tm3 = TabMLinear(d, d, k=k)
        self.drop = nn.Dropout(dropout)

        self.out_norm = nn.LayerNorm(d)
        self.out_w = nn.Parameter(torch.empty(k, d).normal_(0.0, 1.0 / math.sqrt(d)))
        self.out_b = nn.Parameter(torch.zeros(k))

    def forward_members(self, x_num: torch.Tensor, cat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # Periodic Linear Embeddings
        ang = (2.0 * math.pi) * x_num.unsqueeze(-1) * self.plr_freq[None, None, :, :]
        plr = F.silu(self.plr_proj(torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).flatten(-2)))
        lin = self.lin_proj(torch.cat([x_num, self.cat_emb(cat.clamp(0, 127))], dim=-1))
        x0 = self.in_fc(self.in_norm(torch.cat([lin, plr], dim=-1)))

        # Slate context pooling
        w = mask.float().unsqueeze(-1)
        cnt = w.sum(dim=1, keepdim=True).clamp_min(1.0)
        f_mean = (x0 * w).sum(dim=1, keepdim=True) / cnt
        f_max = x0.masked_fill(~mask.unsqueeze(-1), -1e4).max(dim=1, keepdim=True).values
        x = x0 + self.slate_fc(torch.cat([x0, x0 - f_mean, x0 - f_max], dim=-1))

        # Expand to K=8 BatchEnsemble members
        h = x.unsqueeze(-2).expand(-1, -1, self.k, -1)
        h = h + self.drop(F.silu(self.tm1(self.norm1(h))))
        h = h + self.drop(F.silu(self.tm2(self.norm2(h))))
        h = h + self.drop(F.silu(self.tm3(self.norm3(h))))
        h = self.out_norm(h)
        return (h * self.out_w[None, None, :, :]).sum(dim=-1) + self.out_b[None, None, :]  # [B, M, K]

    def forward(self, x_num: torch.Tensor, cat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.forward_members(x_num, cat, mask).mean(dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.6e-3)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20271)
    ap.add_argument("--out", type=Path, default=BASE / "standalone_v5")
    ap.add_argument("--tag", default="S5_TabM_PLR_QSM")
    a = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)

    feeds_all = np.load(GK / "feeds_292k.npy").astype(np.int64)
    m_full = np.load(NN / "train/m.npy")
    co_full = np.r_[0, np.cumsum(m_full, dtype=np.int64)]
    rows_all = np.concatenate([np.arange(co_full[f], co_full[f + 1], dtype=np.int64) for f in feeds_all])

    X_v = np.load(BASE / "val_X299.npy").copy()
    X_t = np.load(BASE / "test_X299.npy").copy()
    X_tr, m_tr, _ = assemble_matrix("train_292k", feeds_all, rows_all)
    y_tr = np.load(BASE / "train_292k_y.npy").astype(np.float32)
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.float32)
    m_t = np.load(NN / "test/m.npy").astype(np.int32)
    _, _, late_v = val_splits()

    cat_idx = 169
    standardize_inplace(X_tr, X_v, X_t, cat_idx)
    num_mask = np.ones(X_tr.shape[1], dtype=bool)
    num_mask[cat_idx] = False
    n_num = int(num_mask.sum())

    model = FeedContextTabMPLRRanker(n_num=n_num, d=a.d, k=a.k, n_freq=4, dropout=0.16)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[{a.tag}] params={n_par:,} | n_num={n_num} | k={a.k} | feeds={len(m_tr):,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.04)
    co_tr = np.r_[0, np.cumsum(m_tr[:-1], dtype=np.int64)]
    all_f = np.arange(len(m_tr), dtype=np.int64)
    steps_per_ep = len(plan_bucket_batches(m_tr.astype(np.int64), all_f, 16384, 256, shuffle=False))
    total_steps = steps_per_ep * a.epochs
    warmup = 150
    step = 0
    ema_state = None
    ema_decay = 0.995

    for ep in range(a.epochs):
        t_ep = time.time()
        batches = plan_bucket_batches(m_tr.astype(np.int64), all_f, 16384, 256, shuffle=True, rng=rng)
        model.train()
        l_acc = 0.0
        for bf in batches:
            w_fac = min(1.0, (step + 1) / warmup)
            c_fac = 0.5 * (1.0 + math.cos(math.pi * min(step, total_steps) / total_steps))
            lr_now = a.lr * w_fac * c_fac
            for g in opt.param_groups:
                g["lr"] = lr_now

            sz = m_tr[bf]
            W = int(sz.max())
            B = len(bf)
            xn = np.zeros((B, W, n_num), dtype=np.float32)
            ct = np.zeros((B, W), dtype=np.int64)
            yt = np.zeros((B, W), dtype=np.float32)
            mk = np.zeros((B, W), dtype=bool)
            for ri, f in enumerate(bf):
                k_f = int(m_tr[f])
                o = int(co_tr[f])
                sl = X_tr[o : o + k_f]
                xn[ri, :k_f] = sl[:, num_mask]
                ct[ri, :k_f] = sl[:, cat_idx].astype(np.int64)
                yt[ri, :k_f] = y_tr[o : o + k_f]
                mk[ri, :k_f] = True

            # TabM exact training objective: mean QSM loss across all K=8 independent member heads!
            mem = model.forward_members(torch.from_numpy(xn), torch.from_numpy(ct), torch.from_numpy(mk))
            yt_t = torch.from_numpy(yt)
            mk_t = torch.from_numpy(mk)
            loss = sum(equal_feed_listwise_loss(mem[..., m_i], yt_t, mk_t, max_feeds=256) for m_i in range(a.k)) / float(a.k)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            l_acc += float(loss.detach())

            if ep >= 1:
                if ema_state is None:
                    ema_state = {k_: v.detach().clone() for k_, v in model.state_dict().items()}
                else:
                    for k_, v in model.state_dict().items():
                        ema_state[k_].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
            step += 1

        vp = predict_all(model, X_v, m_v, cat_idx, num_mask, base=None)
        nd = ndcg_by_group(y_v, vp, m_v, (None,))["ndcg"]
        qa = qsm_loss_np(vp, y_v, m_v, m_v > 0)
        ql = qsm_loss_np(vp, y_v, m_v, late_v)
        print(
            f"  ep {ep+1}/{a.epochs} ({(time.time()-t_ep)/60:.1f}m) loss={l_acc/len(batches):.4f} | "
            f"val={nd.mean():.6f} late={nd[late_v].mean():.5f} m<=30={nd[m_v<=30].mean():.5f} | QSM={qa:.5f} late={ql:.5f}",
            flush=True,
        )

    if ema_state is not None:
        model.load_state_dict(ema_state)
    vp = predict_all(model, X_v, m_v, cat_idx, num_mask, base=None)
    tp = predict_all(model, X_t, m_t, cat_idx, num_mask, base=None)
    nd = ndcg_by_group(y_v, vp, m_v, (None,))["ndcg"]
    qa = qsm_loss_np(vp, y_v, m_v, m_v > 0)
    ql = qsm_loss_np(vp, y_v, m_v, late_v)
    print(f"  [EMA FINAL {a.tag}] val={nd.mean():.6f} late={nd[late_v].mean():.5f} | QSM={qa:.5f} late={ql:.5f} | par={100*tp.std()/vp.std():.1f}%", flush=True)
    np.save(a.out / f"val_{a.tag}.npy", vp.astype(np.float32))
    np.save(a.out / f"test_{a.tag}.npy", tp.astype(np.float32))
    torch.save({"state": model.state_dict(), "args": vars(a)}, a.out / f"{a.tag}.pt")
    print(f"[{a.tag}] SAVED in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
