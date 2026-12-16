#!/usr/bin/env python3
"""v080 GEN-12 STAGE-3 BREAKTHROUGH: `Meta-v6 K=256` Pretrained on `train_292k` (292,754 Feeds = 20x val!) -> L2-SP Fine-Tuned on `val`!

Why this breaks the Stage-3 `val`-size overfitting ceiling:
  - `Meta-v5` (`d=160, 3L`) trained from scratch on only 11.5k `val` feeds per fold has high variance.
  - `Meta-v6` (`d=256, 4L, 8 heads, TabM-K8`, exact per-feed zero-mean centering) pretrains on **243,792 `train_292k` feeds**
    (21x more feeds than a val fold!) with exact `Scroll-MLE v2` (`alpha=0.85 * beta_mle[pos]`) and 100% IDENTICAL stationary
    on-GPU features (`32` slate-geometry/rank/dup/f1..f5 cols + `hgran20` + purged `hist_taste16` + `11-ch` Dual-Space
    Raw + BehavMetric-256 pairwise edges!), saving:
      1. `pretrained_meta_v6.pt` (reusable in 6 min on ANY future Gen-12 Stage-2 anchor via `--load-pretrained`!)
      2. `val_zeroshot.npy` & `test_zeroshot.npy` (100% ZERO-VAL-LABEL full-slate K=256 neural reranker!)
  - Phase 2 fine-tunes `pretrained_meta_v6.pt` on `val` with `L2-SP (||W - W_pre||^2)` (`--chrono-full-val`, 3 seeds,
    5-fold `folds42` OOF + strict chronological `FWD` + 100%-val `test_fullval.npy`) in ~6 min on L4 bf16!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from torch import Tensor
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import PADDING_LOGIT, plan_bucket_batches
from tools.v060.train_collab_item2vec_gpu import BehavioralContentEncoder


def fc_np(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    st = np.r_[0, np.cumsum(m, dtype=np.int64)][:-1]
    return x - np.repeat(np.add.reduceat(x, st) / np.maximum(m, 1), m)


def _safe_unit(x: Tensor, eps: float = 1e-6) -> Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def make_idcg_lut(dev: torch.device) -> Tensor:
    lut = torch.zeros(65, dtype=torch.float32, device=dev)
    acc = 0.0
    for k in range(1, 65):
        acc += 1.0 / math.log2(k + 1.0)
        lut[k] = 1.0 / acc
    return lut


class EdgeSetBlockV6(nn.Module):
    def __init__(self, d: int = 256, n_heads: int = 8, n_edges: int = 11, dropout: float = 0.12):
        super().__init__()
        self.nh = n_heads
        self.dh = d // n_heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.gate = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.edge_mlp = nn.Sequential(nn.Linear(n_edges, n_heads * 2), nn.GELU(), nn.Linear(n_heads * 2, n_heads))
        nn.init.zeros_(self.edge_mlp[2].weight); nn.init.zeros_(self.edge_mlp[2].bias)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d)
        h = ((int(d * 2.0 * 2 / 3) + 15) // 16) * 16
        self.w12 = nn.Linear(d, 2 * h)
        self.w3 = nn.Linear(h, d)

    def forward(self, x: Tensor, edges: Tensor, mask: Tensor) -> Tensor:
        B, M, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, M, self.nh, self.dh).transpose(1, 2)
        k = k.view(B, M, self.nh, self.dh).transpose(1, 2)
        v = v.view(B, M, self.nh, self.dh).transpose(1, 2)
        eb = self.edge_mlp(edges.to(x.dtype)).permute(0, 3, 1, 2).masked_fill(~mask[:, None, None, :], -1e4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=eb, dropout_p=self.drop.p if self.training else 0.0)
        y = y * torch.sigmoid(self.gate(h)).view(B, M, self.nh, self.dh).transpose(1, 2)
        x = x + self.drop(self.out(y.transpose(1, 2).reshape(B, M, D)))
        a, b = self.w12(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.drop(self.w3(self.drop(F.silu(a) * b)))
        return x


class MetaV6EdgeSetTx(nn.Module):
    """Pretrainable Full-Slate K=256 Dual-Space (Raw + BehavMetric-256) Edge-Biased Set-Transformer + TabM-K8."""

    def __init__(self, n_feat: int, d: int = 256, n_layers: int = 4, n_heads: int = 8, dropout: float = 0.12, max_delta: float = 2.0):
        super().__init__()
        self.max_delta = max_delta
        self.in_proj = nn.Sequential(nn.Linear(n_feat, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.cat_emb = nn.Embedding(56, d)
        self.in_norm = nn.LayerNorm(d)
        self.blocks = nn.ModuleList([EdgeSetBlockV6(d, n_heads=n_heads, n_edges=11, dropout=dropout) for _ in range(n_layers)])
        self.head_norm = nn.LayerNorm(d)
        self.k_tabm = 8
        self.tabm_dr = nn.Parameter(torch.empty(self.k_tabm, d).normal_(0.0, 0.2))
        self.tabm_fc1 = nn.Linear(d, d)
        self.tabm_ds = nn.Parameter(torch.empty(self.k_tabm, d).normal_(0.0, 0.2))
        self.tabm_out = nn.Parameter(torch.zeros(self.k_tabm, d))
        self.tabm_bias = nn.Parameter(torch.zeros(self.k_tabm))
        self.res_gate = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 1))
        nn.init.zeros_(self.res_gate[2].weight); nn.init.constant_(self.res_gate[2].bias, -0.5)

    def forward(self, x: Tensor, cat: Tensor, edges: Tensor, gctx: Tensor, mask: Tensor, return_members: bool = False) -> Tensor:
        h = self.in_norm(self.in_proj(x) + self.cat_emb(cat.clamp(0, 55)))
        for blk in self.blocks:
            h = blk(h, edges, mask)
        hn = self.head_norm(h)
        z = hn[:, :, None, :] * (1.0 + self.tabm_dr[None, None, :, :])
        z = F.gelu(self.tabm_fc1(z))
        z = z * (1.0 + self.tabm_ds[None, None, :, :])
        raw_k = (z * self.tabm_out[None, None, :, :]).sum(-1) + self.tabm_bias[None, None, :]
        gate = torch.sigmoid(self.res_gate(gctx))
        delta_k = self.max_delta * torch.tanh((gate * raw_k) / self.max_delta)
        m_f = mask.unsqueeze(-1).to(delta_k.dtype)
        delta_k = (delta_k - (delta_k * m_f).sum(dim=1, keepdim=True) / m_f.sum(dim=1, keepdim=True).clamp_min(1.0)) * m_f
        return delta_k if return_members else delta_k.mean(dim=-1)


class MetaV6Split:
    """Zero-copy mmap container for train_292k / val / test with 100% identical stationary columns."""

    def __init__(self, name: str, m: np.ndarray, base: np.ndarray,
                 f1: np.ndarray, f2: np.ndarray, f3: np.ndarray, f4: np.ndarray, f5: np.ndarray,
                 cat: np.ndarray, stic: np.ndarray, eidx: np.ndarray, emb: np.ndarray,
                 hgran20: np.ndarray, ht16: np.ndarray,
                 y: np.ndarray | None = None, pos: np.ndarray | None = None):
        self.name = name
        self.m = m.astype(np.int32)
        self.n_feeds = len(self.m)
        self.co = np.r_[0, np.cumsum(self.m, dtype=np.int64)]
        self.n_rows = int(self.co[-1])
        self.base = base
        self.f1, self.f2, self.f3, self.f4, self.f5 = f1, f2, f3, f4, f5
        self.cat = cat
        self.stic = stic
        self.eidx = eidx
        self.emb = emb
        self.hgran20 = hgran20
        self.ht16 = ht16
        self.y = y
        self.pos = pos
        self.ht_keep = np.array([c for c in range(16) if c not in (8, 9, 10, 11)], dtype=np.int64)  # purge drifted/OOT-leaked cols 8..11!
        print(f"  [MetaV6Split:{name:6s}] feeds={self.n_feeds:,} rows={self.n_rows:,} max_m={self.m.max()}", flush=True)

    def gather_batch(self, fids: np.ndarray, dev: torch.device, behav_enc, scroll_lut: np.ndarray | None = None, K: int = 256):
        fids = np.asarray(fids, dtype=np.int64)
        B = len(fids)
        ms = self.m[fids]
        ks = np.minimum(ms, K)
        W = int(((int(ks.max()) + 15) // 16) * 16)

        row_idx = np.zeros((B, W), dtype=np.int64)
        mask_np = np.zeros((B, W), dtype=np.bool_)
        base_np = np.zeros((B, W), dtype=np.float32)
        m_full_np = ms.astype(np.float32)
        for bi, f in enumerate(fids):
            a, b = int(self.co[f]), int(self.co[f + 1])
            bs_f = np.asarray(self.base[a:b], dtype=np.float32)
            mf = b - a
            if mf > K:
                sel = np.argpartition(-bs_f, K)[:K]
                sel = sel[np.argsort(-bs_f[sel])]
                k = K
            else:
                sel = np.argsort(-bs_f)
                k = mf
            row_idx[bi, :k] = a + sel
            mask_np[bi, :k] = True
            base_np[bi, :k] = bs_f[sel]

        flat_r = row_idx.reshape(-1)
        f1 = torch.from_numpy(np.asarray(self.f1[flat_r], dtype=np.float32).reshape(B, W)).to(dev, non_blocking=True)
        f2 = torch.from_numpy(np.asarray(self.f2[flat_r], dtype=np.float32).reshape(B, W)).to(dev, non_blocking=True)
        f3 = torch.from_numpy(np.asarray(self.f3[flat_r], dtype=np.float32).reshape(B, W)).to(dev, non_blocking=True)
        f4 = torch.from_numpy(np.asarray(self.f4[flat_r], dtype=np.float32).reshape(B, W)).to(dev, non_blocking=True)
        f5 = torch.from_numpy(np.asarray(self.f5[flat_r], dtype=np.float32).reshape(B, W)).to(dev, non_blocking=True)
        cat = torch.from_numpy(np.asarray(self.cat[flat_r], dtype=np.int64).reshape(B, W)).to(dev, non_blocking=True)
        fr = torch.from_numpy((np.asarray(self.stic[flat_r]) == 0).astype(np.float32).reshape(B, W)).to(dev, non_blocking=True)
        hg = torch.from_numpy(np.asarray(self.hgran20[flat_r], dtype=np.float32).reshape(B, W, 20)).to(dev, non_blocking=True)
        ht = torch.from_numpy(np.asarray(self.ht16[flat_r][:, self.ht_keep], dtype=np.float32).reshape(B, W, len(self.ht_keep))).to(dev, non_blocking=True)

        ei = np.asarray(self.eidx[flat_r], dtype=np.int64)
        ok_e = (ei >= 0).reshape(B, W)
        raw_e = torch.from_numpy(np.asarray(self.emb[np.maximum(ei, 0)], dtype=np.int8).reshape(B, W, 128)).to(dev, non_blocking=True).float()
        mask = torch.from_numpy(mask_np).to(dev, non_blocking=True)
        ok_t = torch.from_numpy(ok_e).to(dev, non_blocking=True) & mask
        eu = _safe_unit(raw_e) * ok_t.unsqueeze(-1).float()

        with torch.no_grad():
            if behav_enc is not None:
                bu = behav_enc.encode_pure(eu.reshape(-1, 128), cat.reshape(-1)).reshape(B, W, -1) * ok_t.unsqueeze(-1).float()
            else:
                bu = eu

        bs_t = torch.from_numpy(base_np).to(dev, non_blocking=True)
        m_f = mask.float()
        cnt = m_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        bs_mu = (bs_t * m_f).sum(dim=1, keepdim=True) / cnt
        bs_c = (bs_t - bs_mu) * m_f
        bs_sd = torch.sqrt(((bs_c ** 2) * m_f).sum(dim=1, keepdim=True) / cnt + 1e-4)
        bs_z = (bs_c / bs_sd).clamp(-5.0, 5.0) * m_f

        # Exact on-GPU slate-geometry + duplicate + category + f1..f5 features (32 cols)
        rk_i = torch.arange(W, device=dev, dtype=torch.float32)[None, :]
        rk_norm = (rk_i / cnt.clamp_min(2.0)).clamp(0.0, 1.0) * m_f
        log_rk = torch.log1p(rk_i) * m_f
        log_m = torch.log(torch.from_numpy(m_full_np).to(dev)[:, None].clamp_min(1.0)).expand(B, W) * m_f

        p_sm = F.softmax(bs_c.masked_fill(~mask, -1e4), dim=1) * m_f
        ent = -(p_sm * torch.log(p_sm.clamp_min(1e-7))).sum(dim=1, keepdim=True).expand(B, W) / math.log(K + 1.0)
        g_top1 = (bs_c[:, 0:1] - bs_c).clamp(-6.0, 6.0) * m_f
        g_top3 = (bs_c[:, min(2, W - 1):min(3, W)] - bs_c).clamp(-6.0, 6.0) * m_f
        g_prev = torch.zeros_like(bs_c)
        g_prev[:, 1:] = (bs_c[:, :-1] - bs_c[:, 1:]).clamp(-5.0, 5.0)
        g_next = torch.zeros_like(bs_c)
        g_next[:, :-1] = (bs_c[:, :-1] - bs_c[:, 1:]).clamp(-5.0, 5.0)

        cos_raw = torch.bmm(eu, eu.transpose(1, 2))
        cos_beh = torch.bmm(bu, bu.transpose(1, 2))
        eye = torch.eye(W, device=dev, dtype=torch.bool)[None, :, :]
        pair_ok = mask[:, :, None] & mask[:, None, :] & (~eye)
        cr_v = cos_raw.masked_fill(~pair_ok, -2.0)
        cb_v = cos_beh.masked_fill(~pair_ok, -2.0)
        dup85_m = (cos_raw > 0.85) & pair_ok
        dup92_m = (cos_raw > 0.92) & pair_ok
        dup85_cnt = torch.log1p(dup85_m.float().sum(-1))
        dup92_cnt = torch.log1p(dup92_m.float().sum(-1))
        # Best rival score among near-duplicates (cos > 0.85) -> direct duplicate cannibalization!
        riv_bs = bs_c[:, None, :].expand(B, W, W).masked_fill(~dup85_m, -1e4).max(dim=-1).values
        dup_gap = torch.where(dup85_m.any(-1), (bs_c - riv_bs).clamp(-5.0, 5.0), torch.zeros_like(bs_c))
        max_cr = cr_v.max(-1).values.clamp_min(0.0) * m_f
        max_cb = cb_v.max(-1).values.clamp_min(0.0) * m_f

        same_cat = (cat[:, :, None] == cat[:, None, :]) & mask[:, None, :]
        sc_w = same_cat.float()
        sc_cnt = sc_w.sum(-1).clamp_min(1.0)
        cat_share = (sc_cnt / cnt) * m_f
        cat_psum = torch.bmm(sc_w, p_sm.unsqueeze(-1)).squeeze(-1) * m_f
        cat_bs_mu = torch.bmm(sc_w, bs_c.unsqueeze(-1)).squeeze(-1) / sc_cnt
        cat_bs_gap = (bs_c - cat_bs_mu).clamp(-5.0, 5.0) * m_f

        def _wz(v: Tensor) -> Tensor:
            mu = (v * m_f).sum(1, keepdim=True) / cnt
            sd = torch.sqrt((((v - mu) ** 2) * m_f).sum(1, keepdim=True) / cnt + 1e-4)
            return ((v - mu) / sd).clamp(-5.0, 5.0) * m_f

        geo32 = torch.stack([
            bs_c.clamp(-6.0, 6.0), bs_z, rk_norm, log_rk, p_sm * 10.0, ent,
            g_top1, g_top3, g_prev * m_f, g_next * m_f,
            dup85_cnt, dup92_cnt, dup_gap, max_cr, max_cb,
            cat_share, cat_psum * 5.0, cat_bs_gap, log_m, fr,
            f1.clamp(-5.0, 5.0), _wz(f1), f2.clamp(-5.0, 5.0), _wz(f2),
            f3.clamp(-5.0, 5.0), _wz(f3), f4.clamp(-5.0, 5.0), _wz(f4),
            f5.clamp(-5.0, 5.0), _wz(f5), (f5 <= 1e-6).float() * m_f, (f2 <= 1e-6).float() * m_f,
        ], dim=-1)  # [B, W, 32]

        x_all = torch.cat([geo32, hg.clamp(-10.0, 10.0), ht.clamp(-10.0, 10.0)], dim=-1)
        x_all = torch.nan_to_num(x_all, nan=0.0, posinf=0.0, neginf=0.0) * m_f.unsqueeze(-1)

        # 11-ch Dual-Space Pairwise Edges
        same_f1 = ((f1[:, :, None] - f1[:, None, :]).abs() < 1e-5).float()
        same_f2 = (((f2[:, :, None] - f2[:, None, :]).abs() < 1e-5) & (f2[:, :, None] > 1e-5)).float()
        hi_rk = (rk_i[:, :, None] > rk_i[:, None, :]).float().expand(B, W, W)
        edges = torch.stack([
            cos_raw, cos_beh, same_cat.float(), same_f1, same_f2,
            (cos_raw > 0.85).float(), (cos_raw > 0.92).float(),
            (bs_c[:, :, None] - bs_c[:, None, :]).clamp(-4.0, 4.0),
            (f4[:, :, None] - f4[:, None, :]).clamp(-3.0, 3.0),
            (f5[:, :, None] - f5[:, None, :]).clamp(-1.0, 1.0),
            hi_rk,
        ], dim=-1)  # [B, W, W, 11]

        gctx = torch.stack([rk_norm, fr, log_m / 6.0], dim=-1)  # [B, W, 3]

        y_t = torch.from_numpy(np.asarray(self.y[flat_r], dtype=np.float32).reshape(B, W)).to(dev, non_blocking=True) if self.y is not None else None
        sb_t = None
        if scroll_lut is not None and self.pos is not None:
            p_arr = np.clip(np.asarray(self.pos[flat_r], dtype=np.int32), 0, len(scroll_lut) - 1)
            sb_t = torch.from_numpy(scroll_lut[p_arr].reshape(B, W)).to(dev, non_blocking=True)

        return dict(x=x_all, cat=cat, edges=edges, gctx=gctx, base=bs_c, mask=mask, y=y_t, sb=sb_t, row_idx=row_idx, mask_np=mask_np)


@torch.no_grad()
def predict_split_v6(model: nn.Module, sp: MetaV6Split, fids: np.ndarray, dev: torch.device, behav_enc,
                     max_cand: int = 16384, max_feeds: int = 128, K: int = 256) -> np.ndarray:
    model.eval()
    out = np.zeros(sp.n_rows, dtype=np.float32)
    batches = plan_bucket_batches(np.minimum(sp.m, K), fids, max_cand, max_feeds, shuffle=False)
    for bf in batches:
        b = sp.gather_batch(bf, dev, behav_enc, scroll_lut=None, K=K)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            delta = model(b["x"], b["cat"], b["edges"], b["gctx"], b["mask"], return_members=False).float()
        d_np = delta.cpu().numpy()
        m_np = b["mask_np"]
        out[b["row_idx"][m_np]] = d_np[m_np]
    return out


def compute_loss_v6(delta_k: Tensor, base: Tensor, mask: Tensor, y: Tensor, sb: Tensor | None,
                    idcg_lut: Tensor, lambda_w: float = 0.20, l2_delta: float = 2e-3) -> Tensor:
    sc_k = base.unsqueeze(-1) + delta_k
    if sb is not None:
        sc_k = sc_k + sb.unsqueeze(-1)
    sc_k = sc_k.masked_fill(~mask.unsqueeze(-1), PADDING_LOGIT)
    pos = y.sum(1)
    valid = (pos > 0.5).float()
    n_val = valid.sum().clamp_min(1.0)
    w_idcg = idcg_lut[pos.long().clamp(0, 64)].unsqueeze(1)
    lp_k = F.log_softmax(sc_k, dim=1)
    qsm_f = -(w_idcg.unsqueeze(-1) * y.unsqueeze(-1) * lp_k).sum(1).mean(-1)
    loss_q = (qsm_f * valid).sum() / n_val

    loss = loss_q
    if lambda_w > 0.0:
        # Exact pairwise LambdaLoss NDCG-Loss2++ (Wang et al. CIKM 2018) over all (pos, neg) pairs in slate!
        sc_m = sc_k.mean(-1)
        with torch.no_grad():
            ord_i = sc_m.detach().argsort(dim=1, descending=True)
            rks = torch.empty_like(ord_i)
            rks.scatter_(1, ord_i, torch.arange(sc_m.shape[1], device=sc_m.device)[None, :].expand_as(ord_i))
            disc = 1.0 / torch.log2(rks.float() + 2.0)
            pair_m = (y[:, :, None] > 0.5) & (y[:, None, :] < 0.5) & mask[:, None, :]
            dr = (rks[:, :, None] - rks[:, None, :]).abs().float().clamp_min(1.0)
            w_burges = (disc[:, :, None] - disc[:, None, :]).abs()
            w_ll2 = (1.0 / torch.log2(dr + 1.0) - 1.0 / torch.log2(dr + 2.0)).abs()
            w_ij = (w_burges + 2.0 * w_ll2) * w_idcg[:, :, None] * pair_m.float()
        diff = (sc_m[:, :, None] - sc_m[:, None, :]).clamp(-20.0, 20.0)
        loss_nd = ((w_ij * F.softplus(-diff)).sum(dim=(1, 2)) * valid).sum() / n_val
        loss = loss_q + lambda_w * loss_nd

    reg = l2_delta * ((delta_k.mean(-1) ** 2) * mask.float()).sum() / mask.float().sum().clamp_min(1.0)
    return loss + reg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=Path("/content/avito"))
    ap.add_argument("--base-val", type=Path, required=True)
    ap.add_argument("--base-test", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--load-pretrained", type=Path, default=None)
    ap.add_argument("--tr292k-prior", type=Path, default=None)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--K", type=int, default=256)
    ap.add_argument("--pretrain-epochs", type=int, default=3)
    ap.add_argument("--pretrain-lr", type=float, default=6e-4)
    ap.add_argument("--ft-epochs", type=int, default=3)
    ap.add_argument("--ft-lr", type=float, default=1.5e-4)
    ap.add_argument("--l2sp-wd", type=float, default=1.5)
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--chrono-full-val", action="store_true")
    ap.add_argument("--seed", type=int, default=6101)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    a.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    nn_dir = a.base / "artifacts/nn"
    data_dir = a.base / "data/competition"
    f32_dir = a.base / "data_ext/f32"
    v70 = a.base / "v70"
    v80 = a.base / "v80"
    tg_dir = v70 / "transgraph_v1"

    # Load BehavMetric-256 pure encoder on GPU
    behav_enc = None
    bp = v80 / "outputs/behav_metric_256/behav_pure_encoder.pt"
    if bp.exists():
        bck = torch.load(bp, map_location="cpu", weights_only=False)
        behav_enc = BehavioralContentEncoder(
            d_hid=int(bck.get("d_hid", 384)),
            d_out=int(bck.get("d_out", 256)),
            use_id=False,
        ).to(dev).eval()
        behav_enc.load_state_dict(bck.get("pure_state", bck.get("state", bck)), strict=False)
        for p in behav_enc.parameters():
            p.requires_grad_(False)
        print(f"[Meta-v6] Loaded BehavMetric-{bck.get('d_out', 256)} (d_hid={bck.get('d_hid', 384)}) pure encoder on GPU!", flush=True)

    # Load val & test splits
    def _open_emb(sp: str):
        ed = data_dir / sp / "item_embeddings"
        meta = json.loads((ed / "data.meta").read_text())
        return np.memmap(ed / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))

    mv = np.load(nn_dir / "val/m.npy").astype(np.int32)
    yv = np.load(nn_dir / "val/target.npy").astype(np.int8)
    mt = np.load(nn_dir / "test/m.npy").astype(np.int32)
    bv = fc_np(np.load(a.base_val).astype(np.float64), mv).astype(np.float32)
    bt = fc_np(np.load(a.base_test).astype(np.float64), mt).astype(np.float32)
    fit_v, tune_v, late_v = val_splits(str(nn_dir))
    all_v = mv > 0
    folds42 = np.load(v80 / "stage2_anchors/val_folds42.npy")

    val_sp = MetaV6Split(
        "val", mv, bv,
        np.load(f32_dir / "val_f1.npy"), np.load(f32_dir / "val_f2.npy"), np.load(f32_dir / "val_f3.npy"),
        np.load(f32_dir / "val_f4.npy"), np.load(f32_dir / "val_f5.npy"),
        np.load(nn_dir / "val/category_id.npy"), np.load(nn_dir / "val/st_ic.npy"),
        np.load(nn_dir / "val/item_id__embedding_idx.npy"), _open_emb("val"),
        np.load(v70 / "hgran20_v1/val_hgran20.npy"), np.load(v80 / "freshpack/val_hist_taste16.npy"),
        y=yv, pos=None,
    )
    test_sp = MetaV6Split(
        "test", mt, bt,
        np.load(f32_dir / "test_f1.npy"), np.load(f32_dir / "test_f2.npy"), np.load(f32_dir / "test_f3.npy"),
        np.load(f32_dir / "test_f4.npy"), np.load(f32_dir / "test_f5.npy"),
        np.load(nn_dir / "test/category_id.npy"), np.load(nn_dir / "test/st_ic.npy"),
        np.load(nn_dir / "test/item_id__embedding_idx.npy"), _open_emb("test"),
        np.load(v70 / "hgran20_v1/test_hgran20.npy"), np.load(v80 / "freshpack/test_hist_taste16.npy"),
        y=None, pos=None,
    )
    n_feat = 32 + 20 + 12
    idcg_lut = make_idcg_lut(dev)
    q0 = float(qsm_loss_np(bv, yv, mv, all_v))
    ql0 = float(qsm_loss_np(bv, yv, mv, late_v))
    nd0 = ndcg_by_group(yv, bv, mv, (None,))["ndcg"]
    print(f"[BASE ANCHOR] VAL ALL={nd0.mean():.5f} LA={nd0[late_v].mean():.5f} Q={q0:.5f} Ql={ql0:.5f}", flush=True)

    # =========================================================================
    # PHASE 1: PRETRAIN ON train_292k (243,792 FEEDS, ZERO VAL LABELS!)
    # =========================================================================
    pre_ckpt_path = a.load_pretrained if (a.load_pretrained is not None and a.load_pretrained.exists()) else (a.out_dir / "pretrained_meta_v6.pt")
    if a.load_pretrained is not None and a.load_pretrained.exists():
        print(f"[PHASE 1] Loading existing pretrained Meta-v6 weights from {pre_ckpt_path}", flush=True)
        pre_state = torch.load(pre_ckpt_path, map_location="cpu", weights_only=False)["state"]
    else:
        print(f"\n=== [PHASE 1] PRETRAINING Meta-v6 (d={a.d}, L={a.layers}, K={a.K}) ON 292,754 FEEDS (Scroll-MLE v2!) ===", flush=True)
        s_npz = np.load(v80 / "exact_scroll_mle_v2.npz")
        scroll_lut = (0.85 * s_npz["beta_mle"]).astype(np.float32)

        m_tr = np.load(tg_dir / "train_292k_m.npy").astype(np.int32)
        y_tr = np.load(tg_dir / "train_292k_y.npy").astype(np.int8)
        pos_tr = np.load(v80 / "train_292k_pos.npy")
        pr_path = a.tr292k_prior if (a.tr292k_prior is not None and a.tr292k_prior.exists()) else (tg_dir / "train_292k_l6m6_prior.npy")
        print(f"  [tr292k] loading prior from {pr_path}", flush=True)
        pr_raw = fc_np(np.load(pr_path).astype(np.float64), m_tr)
        ws = np.load(tg_dir / "train_292k_win_shard.npy")
        tr_f = np.flatnonzero((ws >= 0) & ((ws % 6) != 0))
        ho_f = np.flatnonzero((ws >= 0) & ((ws % 6) == 0))

        # Calibrate tr292k prior temperature strictly on tr_f with Scroll-MLE v2 (zero val labels!)
        co_tr = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]
        cal_f = tr_f[::10][:20000]
        cal_r = np.concatenate([np.arange(co_tr[f], co_tr[f + 1], dtype=np.int64) for f in cal_f])
        sb_c = scroll_lut[np.clip(pos_tr[cal_r], 0, len(scroll_lut) - 1)]
        yc = y_tr[cal_r]; mc = m_tr[cal_f]; pc = pr_raw[cal_r]
        pm_c = np.add.reduceat(yc.astype(np.int32), np.r_[0, np.cumsum(mc)[:-1]]) > 0
        t_opt = float(minimize_scalar(lambda t: float(qsm_loss_np(pc * t + sb_c, yc, mc, pm_c)), bounds=(0.5, 2.5), method="bounded").x)
        pr_cal = (pr_raw * t_opt).astype(np.float32)
        print(f"  [tr292k] calibrated prior T_opt={t_opt:.3f} | tr_feeds={len(tr_f):,} ho_feeds={len(ho_f):,}", flush=True)

        tr_sp = MetaV6Split(
            "tr292k", m_tr, pr_cal,
            np.load(tg_dir / "train_292k_f1.npy", mmap_mode="r"),
            np.load(tg_dir / "train_292k_f2.npy", mmap_mode="r"),
            np.load(tg_dir / "train_292k_f3.npy", mmap_mode="r"),
            np.load(tg_dir / "train_292k_f4.npy", mmap_mode="r"),
            np.load(tg_dir / "train_292k_f5.npy", mmap_mode="r"),
            np.load(tg_dir / "train_292k_cat.npy", mmap_mode="r"),
            np.load(tg_dir / "train_292k_stic.npy", mmap_mode="r"),
            np.load(tg_dir / "train_292k_eidx_compact.npy", mmap_mode="r"),
            np.load(tg_dir / "train_292k_emb_compact.npy", mmap_mode="r"),
            np.load(v80 / "freshpack/train_292k_hgran20.npy", mmap_mode="r"),
            np.load(v80 / "freshpack/train_292k_hist_taste16.npy", mmap_mode="r"),
            y=y_tr, pos=pos_tr,
        )

        torch.manual_seed(a.seed)
        rng = np.random.default_rng(a.seed)
        model = MetaV6EdgeSetTx(n_feat, d=a.d, n_layers=a.layers, n_heads=a.heads, dropout=0.12).to(dev)
        n_p = sum(p.numel() for p in model.parameters())
        print(f"  [Meta-v6] params={n_p:,} ({n_p/1e6:.2f}M)", flush=True)
        opt = torch.optim.AdamW(model.parameters(), lr=a.pretrain_lr, weight_decay=1e-2, fused=(dev.type == "cuda"))
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.995))

        b0 = plan_bucket_batches(np.minimum(tr_sp.m, a.K), tr_f, 16384, 128, True, rng)
        tot_st = len(b0) * a.pretrain_epochs
        warm = min(300, tot_st // 10)
        best_ho_q = 99.0
        best_state = None
        step = 0
        for ep in range(1, a.pretrain_epochs + 1):
            te0 = time.time()
            model.train()
            batches = plan_bucket_batches(np.minimum(tr_sp.m, a.K), tr_f, 16384, 128, True, rng)
            for bf in batches:
                step += 1
                lr_c = a.pretrain_lr * min(1.0, step / max(1, warm)) * 0.5 * (1.0 + math.cos(math.pi * min(step, tot_st) / tot_st))
                for pg in opt.param_groups:
                    pg["lr"] = lr_c
                b = tr_sp.gather_batch(bf, dev, behav_enc, scroll_lut=scroll_lut, K=a.K)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    dk = model(b["x"], b["cat"], b["edges"], b["gctx"], b["mask"], return_members=True).float()
                loss = compute_loss_v6(dk, b["base"], b["mask"], b["y"], b["sb"], idcg_lut, lambda_w=0.20)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                if step >= 200:
                    ema.update_parameters(model)

            # Eval strictly on CLONE-48K holdout (ZERO val labels for selection!) + diagnostic zero-shot VAL print!
            d_ho = predict_split_v6(ema.module, tr_sp, ho_f, dev, behav_enc, K=a.K)
            ho_rows = np.concatenate([np.arange(co_tr[f], co_tr[f + 1], dtype=np.int64) for f in ho_f])
            ho_s0 = pr_cal[ho_rows] + scroll_lut[np.clip(pos_tr[ho_rows], 0, len(scroll_lut) - 1)]
            ho_s1 = ho_s0 + d_ho[ho_rows]
            ho_m = m_tr[ho_f]; ho_y = y_tr[ho_rows]
            ho_pm = np.add.reduceat(ho_y.astype(np.int32), np.r_[0, np.cumsum(ho_m)[:-1]]) > 0
            q_ho0 = float(qsm_loss_np(ho_s0, ho_y, ho_m, ho_pm))
            q_ho1 = float(qsm_loss_np(ho_s1, ho_y, ho_m, ho_pm))

            d_val_zs = predict_split_v6(ema.module, val_sp, np.arange(val_sp.n_feeds), dev, behav_enc, K=a.K)
            q_zs = float(qsm_loss_np(bv + d_val_zs, yv, mv, all_v))
            ql_zs = float(qsm_loss_np(bv + d_val_zs, yv, mv, late_v))
            nd_zs = ndcg_by_group(yv, bv + d_val_zs, mv, (None,))["ndcg"]
            print(
                f"  [PRE ep={ep}/{a.pretrain_epochs} {time.time()-te0:.0f}s] CLONE48K dQ={q_ho1-q_ho0:+.5f} | "
                f"ZERO-SHOT VAL: ALL={nd_zs.mean():.5f}({nd_zs.mean()-nd0.mean():+.5f}) LA={nd_zs[late_v].mean():.5f} "
                f"dQ={q_zs-q0:+.5f} dQl={ql_zs-ql0:+.5f} sd={d_val_zs.std():.4f}",
                flush=True,
            )
            if q_ho1 < best_ho_q:
                best_ho_q = q_ho1
                best_state = {k: v.detach().cpu().clone() for k, v in ema.module.state_dict().items()}
                np.save(a.out_dir / "val_zeroshot.npy", d_val_zs.astype(np.float32))
                d_te_zs = predict_split_v6(ema.module, test_sp, np.arange(test_sp.n_feeds), dev, behav_enc, K=a.K)
                np.save(a.out_dir / "test_zeroshot.npy", d_te_zs.astype(np.float32))

        pre_state = best_state
        torch.save({"state": pre_state, "cfg": {"n_feat": n_feat, "d": a.d, "layers": a.layers, "heads": a.heads, "K": a.K}}, pre_ckpt_path)
        print(f"  [SAVED PRETRAINED] {pre_ckpt_path} (best CLONE48K Q={best_ho_q:.5f})", flush=True)
        del tr_sp, model, opt, ema; torch.cuda.empty_cache(); gc.collect()

    # =========================================================================
    # PHASE 2: L2-SP FINE-TUNING ON VAL (5-FOLD + STRICT FWD + CHRONO-FULL-VAL!)
    # =========================================================================
    print(f"\n=== [PHASE 2] L2-SP FINE-TUNING Meta-v6 ON VAL (ep={a.ft_epochs}, seeds={a.n_seeds}, lr={a.ft_lr}, l2sp={a.l2sp_wd}) ===", flush=True)

    def _run_ft(tr_f_ids: np.ndarray, va_f_ids: np.ndarray | None, seed_i: int) -> tuple[np.ndarray | None, np.ndarray]:
        torch.manual_seed(seed_i); rng_f = np.random.default_rng(seed_i)
        m_ft = MetaV6EdgeSetTx(n_feat, d=a.d, n_layers=a.layers, n_heads=a.heads, dropout=0.14).to(dev)
        m_ft.load_state_dict(pre_state)
        anchor = {n: p.detach().clone().float() for n, p in m_ft.named_parameters() if p.requires_grad}
        opt_f = torch.optim.AdamW(m_ft.parameters(), lr=a.ft_lr, weight_decay=0.0, fused=(dev.type == "cuda"))
        ema_f = AveragedModel(m_ft, multi_avg_fn=get_ema_multi_avg_fn(0.985))
        b_ep = plan_bucket_batches(np.minimum(val_sp.m, a.K), tr_f_ids, 16384, 128, True, rng_f)
        tot_s = max(1, len(b_ep) * a.ft_epochs)
        warm_s = min(20, tot_s // 5)
        st_i = 0
        m_ft.train()
        for _ in range(a.ft_epochs):
            for bf in plan_bucket_batches(np.minimum(val_sp.m, a.K), tr_f_ids, 16384, 128, True, rng_f):
                st_i += 1
                lr_s = a.ft_lr * min(1.0, st_i / max(1, warm_s)) * 0.5 * (1.0 + math.cos(math.pi * min(st_i, tot_s) / tot_s))
                for pg in opt_f.param_groups:
                    pg["lr"] = lr_s
                b = val_sp.gather_batch(bf, dev, behav_enc, scroll_lut=None, K=a.K)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    dk = m_ft(b["x"], b["cat"], b["edges"], b["gctx"], b["mask"], return_members=True).float()
                loss = compute_loss_v6(dk, b["base"], b["mask"], b["y"], None, idcg_lut, lambda_w=0.25)
                opt_f.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m_ft.parameters(), 1.0)
                opt_f.step()
                if a.l2sp_wd > 0.0:
                    al = lr_s * a.l2sp_wd
                    with torch.no_grad():
                        for n, p in m_ft.named_parameters():
                            if n in anchor and p.ndim > 1:
                                p.data.add_(anchor[n].to(p.dtype) - p.data, alpha=al)
                if st_i >= len(b_ep) // 2:
                    ema_f.update_parameters(m_ft)
        ev = ema_f.module
        vp = predict_split_v6(ev, val_sp, va_f_ids, dev, behav_enc, K=a.K) if va_f_ids is not None else None
        tp = predict_split_v6(ev, test_sp, np.arange(test_sp.n_feeds), dev, behav_enc, K=a.K)
        return vp, tp

    # Strict chronological FWD
    tr_fwd = np.flatnonzero(fit_v | tune_v); va_fwd = np.flatnonzero(late_v)
    fwd_d = np.zeros(val_sp.n_rows, dtype=np.float64)
    for si in range(a.n_seeds):
        fv, _ = _run_ft(tr_fwd, va_fwd, a.seed + 700 + si * 17)
        fwd_d += fv / a.n_seeds
    print(f"  [FWD {a.n_seeds}s] LATE={ndcg_by_group(yv, bv + fwd_d, mv, (None,))['ndcg'][late_v].mean():.5f} "
          f"Qlf={qsm_loss_np(bv + fwd_d, yv, mv, late_v):.5f} (dQlf={qsm_loss_np(bv + fwd_d, yv, mv, late_v)-ql0:+.5f})", flush=True)

    # 5-fold unified folds42 OOF + bagged test
    oof_d = np.zeros(val_sp.n_rows, dtype=np.float64)
    bag_t = np.zeros(test_sp.n_rows, dtype=np.float64)
    for k in range(5):
        tr_k = np.flatnonzero(folds42 != k); va_k = np.flatnonzero(folds42 == k)
        for si in range(a.n_seeds):
            vv, tt = _run_ft(tr_k, va_k, a.seed + 100 + k * 31 + si * 13)
            oof_d += vv / a.n_seeds
            bag_t += tt / float(5 * a.n_seeds)

    np.save(a.out_dir / "val_meta_v6_oof.npy", oof_d.astype(np.float32))
    np.save(a.out_dir / "val_meta_v6_fwd.npy", fwd_d.astype(np.float32))
    np.save(a.out_dir / "test_meta_v6_5f.npy", bag_t.astype(np.float32))

    if a.chrono_full_val:
        full_t = np.zeros(test_sp.n_rows, dtype=np.float64)
        for si in range(a.n_seeds):
            _, tt = _run_ft(np.arange(val_sp.n_feeds), None, a.seed + 900 + si * 23)
            full_t += tt / a.n_seeds
        np.save(a.out_dir / "test_meta_v6_fullval.npy", full_t.astype(np.float32))

    nd = ndcg_by_group(yv, bv + oof_d, mv, (None,))["ndcg"]
    ndf = ndcg_by_group(yv, bv + fwd_d, mv, (None,))["ndcg"]
    q_oof = float(qsm_loss_np(bv + oof_d, yv, mv, all_v))
    ql_oof = float(qsm_loss_np(bv + oof_d, yv, mv, late_v))
    qlf = float(qsm_loss_np(bv + fwd_d, yv, mv, late_v))
    print(
        f"[DONE Meta-v6 in {(time.time()-t0)/60:.1f}m!] "
        f"ALL={nd.mean():.5f}({nd.mean()-nd0.mean():+.5f}) LA={nd[late_v].mean():.5f} FWD={ndf[late_v].mean():.5f} | "
        f"Q={q_oof:.5f}({q_oof-q0:+.5f}) Ql={ql_oof:.5f}({ql_oof-ql0:+.5f}) Qlf={qlf:.5f}({qlf-ql0:+.5f}) | "
        f"par={100*bag_t.std()/max(oof_d.std(),1e-6):.1f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
