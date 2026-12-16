#!/usr/bin/env python3
"""v090 5TH ORTHOGONAL STAGE-1 NEURAL FAMILY: `TabM-Slate-400-Omega` (ZERO val labels!).

Bridges World A (3.15M sequence neural models) & World B (292k rich graph+tabular trees):
  - Consumes the FULL 396-col rich tabular+graph matrix (`X170 + g16 + ctx21 + covis3 + gk26 + graph_svd64 +
    COEC12 + hdiv8 + traj_enc + wcat12` — massive graph features the 3.15M neural models CANNOT see!).
  - Combines:
      1. PLR Periodic Embeddings (Gorishniy et al.) on top continuous features
      2. 3-Layer Low-Rank DCNv3 Multiplicative Cross-Network
      3. 2-Layer Full-Slate Candidate Self-Attention (8 heads + Same-Category Bias!) — impossible for trees!
      4. TabM-K12 BatchEnsemble Output Head
  - Trained with Full Innovation #1:
      - Exact 2D `off_v090` deconfounding (`delta_end[M, dist] + p_rand_v2 * b_pos`)
      - Exact `1/IDCG(K) * w_M` + Privileged `v090_god_teacher_fp16` KD (`tw: 0.65 -> 0.30`)
      - Normalized Top-48 Within-Category `NDCG-Loss2++` (`ndcg_w=0.05`)
      - Clean NorMuon + AdamW (`wd=0.0` on TabM/PLR/norms) + WSD cooldown!
  - Trains on 240k `train_292k` feeds (validated on 30k disjoint `ws%6==0` feeds) in ~15 min on L4 GPU!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_opt import WSDSchedule
from avito.muon_tabr_ranker import PADDING_LOGIT, plan_bucket_batches
from tools.v090.v090_losses import (
    build_clean_normuon_adamw,
    compute_feed_weights,
    deconf_idcg_listwise_loss,
    fast_within_cat_ndcg_loss2pp_members,
    make_idcg_lut,
    mean_kd_loss,
)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


class LowRankCrossBlock(nn.Module):
    def __init__(self, d: int, rank: int = 64, dropout: float = 0.08):
        super().__init__()
        self.norm = RMSNorm(d)
        self.down = nn.Linear(d, rank, bias=False)
        self.up = nn.Linear(rank, d, bias=True)
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: Tensor, x0: Tensor) -> Tensor:
        return x + self.drop(x0 * self.up(F.silu(self.down(self.norm(x)))))


class SameCatSlateBlock(nn.Module):
    """Full-slate candidate self-attention with learnable same-category pairwise bias + SwiGLU FFN."""

    def __init__(self, d: int, heads: int = 8, dropout: float = 0.08):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.same_cat_bias = nn.Parameter(torch.zeros(heads))
        self.norm2 = RMSNorm(d)
        h_dim = int(d * 8 / 3)
        h_dim = ((h_dim + 31) // 32) * 32
        self.w12 = nn.Linear(d, 2 * h_dim, bias=False)
        self.w3 = nn.Linear(h_dim, d, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, mask: Tensor, cat: Tensor) -> Tensor:
        B, M, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).view(B, M, 3, self.heads, self.hd).unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)  # [B, H, M, hd]
        same_c = (cat[:, :, None] == cat[:, None, :]).to(q.dtype)  # [B, M, M]
        attn_bias = same_c[:, None, :, :] * self.same_cat_bias[None, :, None, None].to(q.dtype)
        attn_bias = attn_bias.masked_fill(~mask[:, None, None, :], -1e4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        y = y.transpose(1, 2).contiguous().view(B, M, D)
        x = x + self.drop(self.out(y))
        u, g = self.w12(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.drop(self.w3(F.silu(u) * g))
        return x


class TabMSlate400Ranker(nn.Module):
    def __init__(
        self, n_feat: int, n_plr: int = 32, d: int = 320, heads: int = 8,
        dcn_layers: int = 3, attn_layers: int = 2, tabm_k: int = 12, dropout: float = 0.08,
    ):
        super().__init__()
        self.n_feat = n_feat
        self.n_plr = min(n_plr, n_feat)
        self.tabm_k = tabm_k
        self.cfg = dict(n_feat=n_feat, n_plr=self.n_plr, d=d, heads=heads,
                        dcn_layers=dcn_layers, attn_layers=attn_layers, tabm_k=tabm_k, dropout=dropout)

        # PLR periodic embeddings on first n_plr dense cols (f1..f5 + top tabular cols)
        self.plr_freq = nn.Parameter(torch.randn(self.n_plr, 8) * 0.4)
        self.plr_proj = nn.Linear(self.n_plr * 16, d // 2)
        self.stem = nn.Sequential(nn.Linear(n_feat, d), RMSNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.plr_merge = nn.Linear(d + d // 2, d)
        self.cat_emb = nn.Embedding(64, d)

        self.dcn = nn.ModuleList([LowRankCrossBlock(d, rank=64, dropout=dropout) for _ in range(dcn_layers)])
        self.slate = nn.ModuleList([SameCatSlateBlock(d, heads=heads, dropout=dropout) for _ in range(attn_layers)])
        self.final_norm = RMSNorm(d)

        # TabM-K BatchEnsemble Head
        self.tabm_dr = nn.Parameter(torch.ones(tabm_k, d) + 0.05 * torch.randn(tabm_k, d))
        self.tabm_ds = nn.Parameter(torch.ones(tabm_k, d) + 0.05 * torch.randn(tabm_k, d))
        self.tabm_fc1 = nn.Linear(d, d)
        self.tabm_fc2 = nn.Linear(d, 1)
        self.tabm_bias = nn.Parameter(torch.zeros(tabm_k))

    def forward(self, x: Tensor, mask: Tensor, cat: Tensor, return_members: bool = False) -> Tensor:
        # x: [B, M, F]
        ang = 2.0 * math.pi * x[..., :self.n_plr].unsqueeze(-1) * self.plr_freq[None, None, :, :]
        plr_e = F.silu(self.plr_proj(torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).flatten(-2)))
        h = self.plr_merge(torch.cat([self.stem(x), plr_e], dim=-1)) + self.cat_emb(cat.clamp(0, 63))
        x0 = h
        for blk in self.dcn:
            h = blk(h, x0)
        for sblk in self.slate:
            h = sblk(h, mask, cat)
        h = self.final_norm(h)  # [B, M, D]

        # TabM-K BatchEnsemble: [B, M, K, D]
        hk = h.unsqueeze(2) * self.tabm_dr[None, None, :, :]
        hk = F.silu(self.tabm_fc1(hk)) * self.tabm_ds[None, None, :, :]
        sc = self.tabm_fc2(hk).squeeze(-1) + self.tabm_bias[None, None, :]  # [B, M, K]
        return sc if return_members else sc.mean(dim=-1)


def gather_padded(X: np.ndarray, cat: np.ndarray, m: np.ndarray, co: np.ndarray, fids: np.ndarray,
                  y: np.ndarray | None, off: np.ndarray | None, god: np.ndarray | None, dev: torch.device):
    ms = m[fids]
    B = len(fids)
    M = int(ms.max())
    F_dim = X.shape[1]
    bx = np.zeros((B, M, F_dim), dtype=np.float32)
    bc = np.zeros((B, M), dtype=np.int64)
    bm = np.zeros((B, M), dtype=np.bool_)
    by = np.zeros((B, M), dtype=np.float32) if y is not None else None
    bo = np.zeros((B, M), dtype=np.float32) if off is not None else None
    bg = np.zeros((B, M), dtype=np.float32) if god is not None else None
    for i, f in enumerate(fids):
        s, e = int(co[f]), int(co[f + 1])
        L = e - s
        bx[i, :L] = X[s:e]
        bc[i, :L] = cat[s:e]
        bm[i, :L] = True
        if by is not None: by[i, :L] = y[s:e]
        if bo is not None: bo[i, :L] = off[s:e]
        if bg is not None: bg[i, :L] = god[s:e]
    out = dict(
        x=torch.from_numpy(bx).to(dev, non_blocking=True),
        cat=torch.from_numpy(bc).to(dev, non_blocking=True),
        mask=torch.from_numpy(bm).to(dev, non_blocking=True),
    )
    if by is not None: out["y"] = torch.from_numpy(by).to(dev, non_blocking=True)
    if bo is not None: out["off"] = torch.from_numpy(bo).to(dev, non_blocking=True)
    if bg is not None: out["god"] = torch.from_numpy(bg).to(dev, non_blocking=True)
    return out


@torch.no_grad()
def predict_all(model: nn.Module, X: np.ndarray, cat: np.ndarray, m: np.ndarray, dev: torch.device,
                max_cand: int = 32768, max_feeds: int = 512) -> np.ndarray:
    model.eval()
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    out = np.zeros(int(co[-1]), dtype=np.float32)
    batches = plan_bucket_batches(m, np.arange(len(m), dtype=np.int64), max_cand, max_feeds, shuffle=False)
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    for bf in batches:
        bf_arr = np.asarray(bf, dtype=np.int64)
        b = gather_padded(X, cat, m, co, bf_arr, None, None, None, dev)
        with torch.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
            sc = model(b["x"], b["mask"], b["cat"], return_members=False).float().cpu().numpy()
        for i, f in enumerate(bf_arr):
            s, e = int(co[f]), int(co[f + 1])
            out[s:e] = sc[i, :e - s]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-npz-dir", type=Path, required=True, help="Dir containing X_{train,val,test}.npy, cat_*, m_*, y_*, off_train, god_train")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--view", choices=("full", "pop"), default="full")
    ap.add_argument("--pop-mask", type=Path, default=None)
    ap.add_argument("--d", type=int, default=320)
    ap.add_argument("--dcn-layers", type=int, default=3)
    ap.add_argument("--attn-layers", type=int, default=2)
    ap.add_argument("--tabm-k", type=int, default=12)
    ap.add_argument("--tw-start", type=float, default=0.65)
    ap.add_argument("--tw-end", type=float, default=0.30)
    ap.add_argument("--ndcg-w", type=float, default=0.05)
    ap.add_argument("--epochs", type=float, default=5.0)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--max-cand", type=int, default=24576)
    ap.add_argument("--max-feeds", type=int, default=512)
    ap.add_argument("--seed", type=int, default=9501)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    a.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    dd = a.data_npz_dir
    X_tr = np.load(dd / "X_train.npy", mmap_mode="r")
    X_va = np.load(dd / "X_val.npy").astype(np.float32)
    X_te = np.load(dd / "X_test.npy").astype(np.float32)
    if a.view == "pop" and a.pop_mask is not None and a.pop_mask.exists():
        pm = np.load(a.pop_mask).astype(bool)
        X_va = np.ascontiguousarray(X_va[:, pm])
        X_te = np.ascontiguousarray(X_te[:, pm])
        X_tr = np.ascontiguousarray(X_tr[:, pm])
    else:
        X_tr = np.asarray(X_tr)

    cat_tr = np.load(dd / "cat_train.npy").astype(np.int32)
    cat_va = np.load(dd / "cat_val.npy").astype(np.int32)
    cat_te = np.load(dd / "cat_test.npy").astype(np.int32)
    m_tr = np.load(dd / "m_train.npy").astype(np.int32)
    m_va = np.load(dd / "m_val.npy").astype(np.int32)
    m_te = np.load(dd / "m_test.npy").astype(np.int32)
    y_tr = np.load(dd / "y_train.npy").astype(np.float32)
    y_va = np.load(dd / "y_val.npy").astype(np.int8)
    off_tr = np.load(dd / "off_train.npy").astype(np.float32)
    god_tr = np.load(dd / "god_train.npy").astype(np.float32)
    co_tr = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]

    # Standardize using train sample (robust clip [-6, 6] after signed_log1p on heavy-tailed cols)
    n_f = X_va.shape[1]
    samp = X_tr[::max(1, len(X_tr) // 500_000)].astype(np.float32)
    mu = np.nanmean(samp, axis=0).astype(np.float32)
    sd = np.maximum(np.nanstd(samp, axis=0).astype(np.float32), 1e-3)
    X_va = np.clip((np.nan_to_num(X_va) - mu) / sd, -6.0, 6.0)
    X_te = np.clip((np.nan_to_num(X_te) - mu) / sd, -6.0, 6.0)
    # Standardize X_tr in-place chunkwise
    X_tr_f = np.empty(X_tr.shape, dtype=np.float16)
    for r0 in range(0, len(X_tr), 1_000_000):
        r1 = min(len(X_tr), r0 + 1_000_000)
        X_tr_f[r0:r1] = np.clip((np.nan_to_num(X_tr[r0:r1].astype(np.float32)) - mu) / sd, -6.0, 6.0).astype(np.float16)
    del X_tr

    model = TabMSlate400Ranker(n_feat=n_f, d=a.d, dcn_layers=a.dcn_layers, attn_layers=a.attn_layers, tabm_k=a.tabm_k).to(dev)
    opts = build_clean_normuon_adamw(model, learning_rate=a.lr, weight_decay=0.02)
    idcg_lut = make_idcg_lut(dev)

    all_feeds = np.arange(len(m_tr), dtype=np.int64)
    steps_per_ep = len(plan_bucket_batches(m_tr, all_feeds, a.max_cand, a.max_feeds, shuffle=False))
    total_steps = int(round(steps_per_ep * a.epochs))
    sched = WSDSchedule.from_fraction(total_steps, a.lr, warmup_steps=300, cooldown_fraction=0.30)
    print(f"[TabM-Slate-400 {a.view}] F={n_f} params={sum(p.numel() for p in model.parameters()):,} | steps/ep={steps_per_ep} total={total_steps}", flush=True)

    _, _, late_v = val_splits(str(ROOT / "artifacts/nn"))
    all_v = m_va > 0; long_v = m_va > 160
    rng = np.random.default_rng(a.seed)
    best_qsm = 999.0; best_nd = -1.0; log = []; step = 0

    def evaluate(tag: str):
        nonlocal best_qsm, best_nd
        vs = predict_all(model, X_va, cat_va, m_va, dev)
        nd = ndcg_by_group(y_va, vs, m_va, (None,))["ndcg"]
        qa = float(qsm_loss_np(vs, y_va, m_va, all_v))
        ql = float(qsm_loss_np(vs, y_va, m_va, late_v))
        rec = dict(tag=tag, step=step, ep=round(step / steps_per_ep, 2), val=round(float(nd.mean()), 6),
                   late=round(float(nd[late_v].mean()), 6), m_gt160=round(float(nd[long_v].mean()), 6),
                   qsm=round(qa, 5), qsm_late=round(ql, 5), mins=round((time.time() - t0) / 60.0, 1))
        log.append(rec)
        mark = ""
        if rec["val"] > best_nd:
            best_nd = rec["val"]; mark += " *ND"
            np.save(a.output / "val_scores_best.npy", vs)
            np.save(a.output / "test_scores_best.npy", predict_all(model, X_te, cat_te, m_te, dev))
        if qa < best_qsm:
            best_qsm = qa; mark += " *QSM"
            np.save(a.output / "val_scores_qsm.npy", vs)
            np.save(a.output / "test_scores_qsm.npy", predict_all(model, X_te, cat_te, m_te, dev))
            torch.save({"arch": "tabm_slate400", "cfg": model.cfg, "state": {k: v.cpu() for k, v in model.state_dict().items()}, "step": step, "log": log}, a.output / "best_qsm.pt")
        print(f"  [{tag:5s}] st={step:5d} ep={rec['ep']:.2f} | ALL={rec['val']:.5f} LA={rec['late']:.5f} M>160={rec['m_gt160']:.5f} | Q={qa:.5f} Ql={ql:.5f} ({rec['mins']:.1f}m){mark}", flush=True)
        (a.output / "log.json").write_text(json.dumps(log, indent=2))

    use_bf16 = (dev.type == "cuda" and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and not use_bf16))

    model.train()
    while step < total_steps:
        for bf in plan_bucket_batches(m_tr, all_feeds, a.max_cand, a.max_feeds, shuffle=True, rng=rng):
            if step >= total_steps:
                break
            bf_arr = np.asarray(bf, dtype=np.int64)
            b = gather_padded(X_tr_f, cat_tr, m_tr, co_tr, bf_arr, y_tr, off_tr, god_tr, dev)
            base_lr = sched.lr(step)
            for o in opts:
                for g in o.param_groups:
                    g["lr"] = base_lr * g.get("lr_mult", 1.0)
            tw_cur = a.tw_start if step < sched.cooldown_start else (a.tw_end + 0.5 * (a.tw_start - a.tw_end) * (1.0 + math.cos(math.pi * min(1.0, (step - sched.cooldown_start) / max(1, total_steps - sched.cooldown_start)))))

            with torch.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                sc = model(b["x"], b["mask"], b["cat"], return_members=True)
            sc = sc.float()
            mask, tgt, cat = b["mask"], b["y"], b["cat"]
            w_feed = compute_feed_weights(mask, tgt, m_pow=0.25)
            t_prob = torch.softmax((b["god"] / 1.02).masked_fill(~mask, PADDING_LOGIT), dim=1) * mask.float()
            sc_ck = sc + b["off"].unsqueeze(-1)
            loss_ck = deconf_idcg_listwise_loss(sc_ck, tgt, mask, w_feed, idcg_lut)
            loss_kd = mean_kd_loss(sc, t_prob, mask, w_feed)
            loss_nd = fast_within_cat_ndcg_loss2pp_members(sc_ck, tgt, mask, cat, w_feed, idcg_lut, same_cat_mult=2.0) if a.ndcg_w > 0.0 else sc.sum() * 0.0
            loss = (1.0 - tw_cur) * (loss_ck + a.ndcg_w * loss_nd) + tw_cur * loss_kd

            for o in opts: o.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            for o in opts: scaler.unscale_(o)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for o in opts: scaler.step(o)
            scaler.update()
            step += 1
            if step == 50 or step % 400 == 0:
                print(f"  [TabM-Slate hb] st={step:5d}/{total_steps} | L={float(loss.item()):.4f} ck={float(loss_ck.item()):.3f} kd={float(loss_kd.item()):.3f} nd={float(loss_nd.item()):.3f}", flush=True)
            if step % max(600, steps_per_ep) == 0:
                evaluate("eval"); model.train()

    evaluate("final")
    print(f"[TabM-Slate-400 DONE] best_ND={best_nd:.5f} best_QSM={best_qsm:.5f} in {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
