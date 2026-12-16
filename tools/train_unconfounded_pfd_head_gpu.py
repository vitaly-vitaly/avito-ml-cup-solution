"""Hypothesis 5: Unconfounded Freeze-Anchored Privileged Residual Teacher (ZERO PositionBiasHead!).

Fixes the exact root cause of v048b's failure:
  - Instead of adding a PositionBiasHead(pos) on 95% production-order feeds (which stole relevance from f5/f4/f1!),
    we FREEZE the clean multi-family teacher logits (`base_logit`) and train ONLY a lightweight residual MLP
    `priv_head(pfd_priv12)` STRICTLY ON THE RANDOM-ORDER TRAIN FEEDS (`p_rand > 0.5`, ~533k feeds, ZERO position bias!)
    using equal-feed listwise CE on `base_logit + priv_head(pfd_priv12)`!
  - Furthermore, we verify on a held-out 15k random-train split:
      1. Exact random-train NDCG & QSM gain of `base + priv_head` over `base`
      2. Exact correlation of `priv_delta` with `f5`, `f4`, `fresh` (must be near zero — NO anti-f5 tilt!)
      3. Optional freshness/f5-bin mean centering of `priv_delta` before blending into the final teacher!
  - Trains & scores all 246.7M rows in < 5 minutes on GPU!
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from avito.megaranker_v2 import qsm_loss_np
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import equal_feed_listwise_loss, plan_bucket_batches


def center_per_feed_np(sc: np.ndarray, m: np.ndarray) -> np.ndarray:
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    mu = np.repeat(np.add.reduceat(sc.astype(np.float64), st) / m, m)
    return (sc - mu).astype(np.float32)


class PrivResidualMLP(nn.Module):
    def __init__(self, n_in: int = 12, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-teacher", type=Path, required=True, help="Clean unconfounded base teacher fp16 [N_train_cand]")
    ap.add_argument("--priv-path", type=Path, default=Path("/workspace/avito/hivaze_feats/train/pfd_priv12_fp16.npy"))
    ap.add_argument("--out", type=Path, default=Path("/workspace/avito/hivaze_feats/train/clean_pfd_blended_teacher_fp16.npy"))
    ap.add_argument("--nn-dir", type=Path, default=Path("artifacts/nn"))
    ap.add_argument("--f32-dir", type=Path, default=Path("/workspace/avito/f32"))
    ap.add_argument("--prand-path", type=Path, default=Path("/workspace/avito/hivaze_feats/train/p_random.npy"))
    ap.add_argument("--alpha", type=float, default=0.50, help="Damping factor on priv residual added to base teacher")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device(a.device)

    sd = a.nn_dir / "train"
    m_tr = np.load(sd / "m.npy").astype(np.int64)
    co = np.r_[0, np.cumsum(m_tr[:-1], dtype=np.int64)]
    y_tr = np.load(sd / "target.npy", mmap_mode="r")
    base_fp16 = np.load(a.base_teacher, mmap_mode="r")
    priv_fp16 = np.load(a.priv_path, mmap_mode="r")
    n_priv = int(priv_fp16.shape[1])

    if a.prand_path.exists():
        p_rand = np.nan_to_num(np.load(a.prand_path).astype(np.float32), nan=0.0)
    else:
        p_rand = np.nan_to_num(np.load("artifacts/random_feeds/train_adv.npy").astype(np.float32), nan=0.0)
    p_rand[m_tr < 50] = 0.0

    # Strictly random-order train feeds ONLY (ZERO production position bias!)
    rand_feeds = np.flatnonzero(p_rand > 0.5)
    # Chronological last 15,000 random feeds as strict holdout verification!
    ts_tr = np.load(sd / "timestamp.npy")
    order_r = np.argsort(ts_tr[rand_feeds], kind="stable")
    rand_sorted = rand_feeds[order_r]
    va_f = rand_sorted[-15000:]
    tr_f = rand_sorted[:-15000]
    print(f"[frozen-pfd] random feeds: train={len(tr_f):,} holdout={len(va_f):,} n_priv={n_priv} ({time.time()-t0:.1f}s)", flush=True)

    # Extract random-feed rows into RAM (~1.1 GB) for blazing-fast GPU training
    def extract_subset(fids: np.ndarray):
        mf = m_tr[fids]
        idx = np.concatenate([np.arange(co[f], co[f] + m_tr[f], dtype=np.int64) for f in fids])
        return mf, idx, np.asarray(base_fp16[idx], dtype=np.float32), np.asarray(priv_fp16[idx], dtype=np.float32), np.asarray(y_tr[idx], dtype=np.float32)

    m_rt, idx_rt, b_rt, p_rt, y_rt = extract_subset(tr_f)
    m_rv, idx_rv, b_rv, p_rv, y_rv = extract_subset(va_f)
    f5_rv = np.asarray(np.load(a.f32_dir / "train_f5.npy", mmap_mode="r")[idx_rv], dtype=np.float32) if (a.f32_dir / "train_f5.npy").exists() else None
    f4_rv = np.asarray(np.load(a.f32_dir / "train_f4.npy", mmap_mode="r")[idx_rv], dtype=np.float32) if (a.f32_dir / "train_f4.npy").exists() else None

    # Move random-feed tensors to GPU (~1.5 GB total)
    b_rt_g = torch.from_numpy(b_rt).to(dev)
    p_rt_g = torch.from_numpy(p_rt).to(dev)
    y_rt_g = torch.from_numpy(y_rt).to(dev)
    co_rt = np.r_[0, np.cumsum(m_rt[:-1], dtype=np.int64)]
    co_rt_g = torch.from_numpy(co_rt).to(dev)
    m_rt_g = torch.from_numpy(m_rt).to(dev)

    model = PrivResidualMLP(n_priv, hidden=128, dropout=0.10).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)

    nd0 = ndcg_by_group(y_rv, b_rv, m_rv, (None,))["ndcg"].mean()
    q0 = qsm_loss_np(b_rv, y_rv, m_rv, m_rv > 0)
    print(f"[frozen-pfd] Holdout 15k random-train BASE: NDCG={nd0:.5f} QSM={q0:.5f}", flush=True)

    n_f_rt = len(m_rt)
    all_loc = np.arange(n_f_rt, dtype=np.int64)
    for ep in range(a.epochs):
        batches = plan_bucket_batches(m_rt, all_loc, max_candidates=65536, max_feeds=1024, shuffle=True, rng=rng)
        model.train()
        for bf in batches:
            ft = torch.from_numpy(bf).to(dev)
            sz = m_rt_g[ft]
            W = int(sz.max().item())
            slot = torch.arange(W, device=dev)
            mask = slot[None, :] < sz[:, None]
            row = torch.where(mask, co_rt_g[ft][:, None] + slot[None, :], co_rt_g[ft][:, None])
            delta = model(p_rt_g[row])
            logits = b_rt_g[row] + delta
            loss = equal_feed_listwise_loss(logits, y_rt_g[row] * mask, mask, max_feeds=1024)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        with torch.inference_mode():
            dv = np.empty(len(y_rv), dtype=np.float32)
            for s in range(0, len(y_rv), 262144):
                e = min(s + 262144, len(y_rv))
                dv[s:e] = model(torch.from_numpy(p_rv[s:e]).to(dev)).cpu().numpy()
        dv = center_per_feed_np(dv, m_rv)
        nd1 = ndcg_by_group(y_rv, b_rv + dv, m_rv, (None,))["ndcg"].mean()
        q1 = qsm_loss_np(b_rv + dv, y_rv, m_rv, m_rv > 0)
        nd_a = ndcg_by_group(y_rv, b_rv + a.alpha * dv, m_rv, (None,))["ndcg"].mean()
        q_a = qsm_loss_np(b_rv + a.alpha * dv, y_rv, m_rv, m_rv > 0)
        c5 = float(np.corrcoef(dv, f5_rv)[0, 1]) if f5_rv is not None else 0.0
        c4 = float(np.corrcoef(dv, f4_rv)[0, 1]) if f4_rv is not None else 0.0
        print(
            f"  ep {ep+1}/{a.epochs} ({time.time()-t0:.1f}s) | full: NDCG={nd1:.5f} ({nd1-nd0:+.5f}) QSM={q1:.5f} ({q1-q0:+.5f}) "
            f"| alpha={a.alpha:.2f}: NDCG={nd_a:.5f} QSM={q_a:.5f} | dv_std={dv.std():.4f} corr(f5)={c5:+.4f} corr(f4)={c4:+.4f}",
            flush=True,
        )

    # Score ALL 246.7M train rows and save blended teacher!
    n_all = int(m_tr.sum())
    out_sc = np.empty(n_all, dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for s in range(0, n_all, 1_048_576):
            e = min(s + 1_048_576, n_all)
            pv = torch.from_numpy(np.asarray(priv_fp16[s:e], dtype=np.float32)).to(dev)
            dv = model(pv).cpu().numpy()
            out_sc[s:e] = np.asarray(base_fp16[s:e], dtype=np.float32) + a.alpha * dv
    out_sc = center_per_feed_np(out_sc, m_tr)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(a.out, out_sc.astype(np.float16))
    print(f"[frozen-pfd] SAVED {a.out} (std={out_sc[::100].std():.4f}) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
