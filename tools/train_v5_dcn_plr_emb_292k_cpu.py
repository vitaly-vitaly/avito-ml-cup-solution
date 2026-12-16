"""CPU-Trained Semantic-Embedding + PLR + DCNv2 + Top-Weighted Slate-Context + SwiGLU Ranker (S5_DCNv2_PLR_Emb_QSM) on 292k Feeds!

A genuinely distinct SECOND 128-dim Embedding + Causal-Tabular CPU Neural Paradigm (orthogonal to TabM-K8, GBDTs, and Transformers):
  - Same verified zero-IO 128-dim Semantic & Bilinear Embedding channels (6 x 128 = 768 dims: cand, cand-feed_mean,
    cand*user, cand*hrec, cand*htx, cand*hlast3) + full X299 causal universe with Periodic Linear Embeddings (PLR).
  - Explicit 3-layer Low-Rank Deep Cross Network v2 (polynomial multiplicative feature crosses!)
    + 2-Head Top-Weighted Softmax Slate Context Pooling (O(B*M*d))
    + 2-layer SwiGLU ResNet trunk (NO K=8 expansion -> ~2x faster than TabM-K8 on CPU!).
  - Exact Equal-Feed Listwise Softmax CE (QSM) + AdamW (wd=0.04, dropout=0.16) + 4 epochs + EMA from ep 2!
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
from tools.train_v5_dcn_292k_cpu import DCNv2CrossLayer, SwiGLUBlock, standardize_inplace
from tools.train_v5_standalone_292k_cpu import BASE, GK, NN, assemble_matrix
from tools.train_v5_tabm_plr_emb_292k_cpu import load_emb_bundle, predict_all_emb


class EmbSlateDCNv2PLRRanker(nn.Module):
    def __init__(self, n_num: int, d: int = 256, n_cross: int = 3, n_freq: int = 4, dropout: float = 0.16):
        super().__init__()
        self.cat_emb = nn.Embedding(128, 24)
        self.plr_freq = nn.Parameter(torch.randn(n_num, n_freq) * 0.30)
        self.plr_proj = nn.Linear(n_num * 2 * n_freq, d // 2)
        self.lin_proj = nn.Linear(n_num + 24, d)

        self.emb_proj = nn.Sequential(
            nn.Linear(768, d // 2),
            nn.LayerNorm(d // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.in_norm = nn.LayerNorm(2 * d)
        self.in_fc = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d), nn.GELU())

        self.cross = nn.ModuleList([DCNv2CrossLayer(d, rank=48, dropout=dropout) for _ in range(n_cross)])

        self.att_gate = nn.Linear(d, 2)
        self.slate_gate = nn.Sequential(nn.Linear(5 * d, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout))

        self.res1 = SwiGLUBlock(d, mult=2, dropout=dropout)
        self.res2 = SwiGLUBlock(d, mult=2, dropout=dropout)
        self.out_norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)

    def forward(
        self,
        x_num: torch.Tensor,
        cat: torch.Tensor,
        cand_e: torch.Tensor,
        feed_e: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        w = mask.float().unsqueeze(-1)
        cnt = w.sum(dim=1, keepdim=True).clamp_min(1.0)

        e_mean = (cand_e * w).sum(dim=1, keepdim=True) / cnt
        e_feat = torch.cat(
            [
                cand_e,
                cand_e - e_mean,
                cand_e * feed_e[:, 0:1, :],
                cand_e * feed_e[:, 1:2, :],
                cand_e * feed_e[:, 2:3, :],
                cand_e * feed_e[:, 3:4, :],
            ],
            dim=-1,
        )
        e_hid = self.emb_proj(e_feat)

        ang = (2.0 * math.pi) * x_num.unsqueeze(-1) * self.plr_freq[None, None, :, :]
        plr = F.silu(self.plr_proj(torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).flatten(-2)))
        lin = self.lin_proj(torch.cat([x_num, self.cat_emb(cat.clamp(0, 127))], dim=-1))
        x0 = self.in_fc(self.in_norm(torch.cat([lin, plr, e_hid], dim=-1)))

        xc = x0
        for layer in self.cross:
            xc = layer(x0, xc)

        f_mean = (xc * w).sum(dim=1, keepdim=True) / cnt
        f_max = xc.masked_fill(~mask.unsqueeze(-1), -1e4).max(dim=1, keepdim=True).values
        att_logits = self.att_gate(xc).masked_fill(~mask.unsqueeze(-1), -1e9)
        att_w = torch.softmax(att_logits, dim=1)
        f_att1 = (xc * att_w[..., 0:1]).sum(dim=1, keepdim=True)
        f_att2 = (xc * att_w[..., 1:2]).sum(dim=1, keepdim=True)
        ctx = self.slate_gate(torch.cat([xc, xc - f_mean, xc - f_max, xc - f_att1, xc - f_att2], dim=-1))

        h = self.res2(self.res1(xc + ctx))
        return self.head(self.out_norm(h)).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--threads", type=int, default=28)
    ap.add_argument("--seed", type=int, default=20275)
    ap.add_argument("--out", type=Path, default=BASE / "standalone_v5")
    ap.add_argument("--tag", default="S5_DCNv2_PLR_Emb_QSM")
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

    ce_tr, fe_tr = load_emb_bundle("train_292k", in_ram=True)
    ce_v, fe_v = load_emb_bundle("val", in_ram=True)
    ce_t, fe_t = load_emb_bundle("test", in_ram=True)

    cat_idx = 169
    standardize_inplace(X_tr, X_v, X_t, cat_idx)
    num_mask = np.ones(X_tr.shape[1], dtype=bool)
    num_mask[cat_idx] = False
    n_num = int(num_mask.sum())

    model = EmbSlateDCNv2PLRRanker(n_num=n_num, d=a.d, n_cross=3, n_freq=4, dropout=0.16)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[{a.tag}] params={n_par:,} | n_num={n_num} | d={a.d} | feeds={len(m_tr):,}", flush=True)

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
            ce_i8 = np.zeros((B, W, 128), dtype=np.int8)
            fe = fe_tr[bf].astype(np.float32)
            yt = np.zeros((B, W), dtype=np.float32)
            mk = np.zeros((B, W), dtype=bool)
            for ri, f in enumerate(bf):
                k_f = int(m_tr[f])
                o = int(co_tr[f])
                sl = X_tr[o : o + k_f]
                xn[ri, :k_f] = sl[:, num_mask]
                ct[ri, :k_f] = sl[:, cat_idx].astype(np.int64)
                ce_i8[ri, :k_f] = ce_tr[o : o + k_f]
                yt[ri, :k_f] = y_tr[o : o + k_f]
                mk[ri, :k_f] = True

            ce_batch = F.normalize(torch.from_numpy(ce_i8).float(), p=2, dim=-1, eps=1e-3)
            sc = model(torch.from_numpy(xn), torch.from_numpy(ct), ce_batch, torch.from_numpy(fe), torch.from_numpy(mk))
            loss = equal_feed_listwise_loss(sc, torch.from_numpy(yt), torch.from_numpy(mk), max_feeds=256)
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

        vp = predict_all_emb(model, X_v, ce_v, fe_v, m_v, cat_idx, num_mask)
        nd = ndcg_by_group(y_v, vp, m_v, (None,))["ndcg"]
        qa = qsm_loss_np(vp, y_v, m_v, m_v > 0)
        ql = qsm_loss_np(vp, y_v, m_v, late_v)
        print(
            f"  ep {ep+1}/{a.epochs} ({(time.time()-t_ep)/60:.1f}m) loss={l_acc/len(batches):.4f} | "
            f"val={nd.mean():.6f} late={nd[late_v].mean():.5f} m<=30={nd[m_v<=30].mean():.5f} | QSM={qa:.5f} late={ql:.5f}",
            flush=True,
        )
        torch.save({"state": model.state_dict(), "ema": ema_state, "ep": ep + 1, "args": vars(a)}, a.out / f"{a.tag}.pt")

    if ema_state is not None:
        model.load_state_dict(ema_state)
    torch.save({"state": model.state_dict(), "args": vars(a)}, a.out / f"{a.tag}.pt")
    vp = predict_all_emb(model, X_v, ce_v, fe_v, m_v, cat_idx, num_mask)
    tp = predict_all_emb(model, X_t, ce_t, fe_t, m_t, cat_idx, num_mask)
    nd = ndcg_by_group(y_v, vp, m_v, (None,))["ndcg"]
    qa = qsm_loss_np(vp, y_v, m_v, m_v > 0)
    ql = qsm_loss_np(vp, y_v, m_v, late_v)
    print(f"  [EMA FINAL {a.tag}] val={nd.mean():.6f} late={nd[late_v].mean():.5f} | QSM={qa:.5f} late={ql:.5f} | par={100*tp.std()/vp.std():.1f}%", flush=True)
    np.save(a.out / f"val_{a.tag}.npy", vp.astype(np.float32))
    np.save(a.out / f"test_{a.tag}.npy", tp.astype(np.float32))
    print(f"[{a.tag}] SAVED in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
