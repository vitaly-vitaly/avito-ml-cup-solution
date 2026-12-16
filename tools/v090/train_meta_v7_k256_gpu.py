#!/usr/bin/env python3
"""v090 INNOVATION #5: `Meta-v7 K=256` Deconfounded + Privileged God-Teacher Pretrained Full-Slate EdgeSetTx!

Upgrades over `Meta-v6`:
  1. EXACT 2D DECONFOUNDING (`delta_end[M, dist] + p_rand_v2 * b_pos[rk]`) on all 243,792 `train_292k` feeds
     (eliminates Meta-v6's broken `0.85 * beta_mle[pos]` on PROD feeds and the 4-6 logit truncation cliff!).
  2. PRIVILEGED LOO GOD-TEACHER DISTILLATION (`v090_god_teacher_fp16`, `tw: 0.40 -> 0.15` WSD cooldown) in Phase 1:
     Teaches the full-slate K=256 Set-Transformer which duplicate/category/f1..f5/history/BehavMetric interactions
     explain `God-Teacher - base` across 243k feeds (ZERO val labels)!
  3. MULTI-PRIOR AUGMENTATION in Phase 1 (random per-feed convex combo of `gen11_prior` & `mt24_purescroll`)
     so pretrained weights generalize zero-shot to ANY strong Stage-2 anchor.
  4. 14 NEW STATIONARY NODE FEATURES + 3 NEW PAIRWISE EDGES (78 node cols, 14-ch edges):
     - Within-(feed, category) z-scores & extrema gaps of `f1..f5` (attacks `+0.290` within-category headroom!)
     - `user_embedding · item_embedding` cosine + within-feed z-score
     - `H` context (`log1p(H)`, `H==0`, `H==256`) in both node features & 6-d `res_gate`
     - `cos_beh > 0.85`, `same_cat * (f1_i - f1_j)`, `same_cat * (f4_i - f4_j)` attention edges!
  5. EXACT `M^0.25` FEED WEIGHTING + `O(B*P*M)` `fast_within_cat_ndcg_loss2pp` (15x faster!) + CLEAN WEIGHT DECAY.
  6. OPTIONAL ZERO-INIT PANEL SIDE-PROJECTION (`--panel-val/--panel-test`) in Phase 2 to fuse multi-family
     disagreements (`NI2-Omega`, `MT-NI-Omega`, `S1_DeconfTrees`, `Poplight`, `v090_itemeb10`) right inside K=256!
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import PADDING_LOGIT, plan_bucket_batches
from tools.v060.train_collab_item2vec_gpu import BehavioralContentEncoder
from tools.v090.v090_losses import (
    compute_feed_weights,
    deconf_idcg_listwise_loss,
    fast_within_cat_ndcg_loss2pp_members,
    make_idcg_lut,
    mean_kd_loss,
)


def fc_np(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    st = np.r_[0, np.cumsum(m, dtype=np.int64)][:-1]
    return x - np.repeat(np.add.reduceat(x, st) / np.maximum(m, 1), m)


def _safe_unit(x: Tensor, eps: float = 1e-6) -> Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


class EdgeSetBlockV7(nn.Module):
    def __init__(self, d: int = 256, n_heads: int = 8, n_edges: int = 14, dropout: float = 0.12):
        super().__init__()
        self.nh = n_heads
        self.dh = d // n_heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.gate = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.edge_mlp = nn.Sequential(nn.Linear(n_edges, n_heads * 2), nn.GELU(), nn.Linear(n_heads * 2, n_heads))
        nn.init.zeros_(self.edge_mlp[2].weight)
        nn.init.zeros_(self.edge_mlp[2].bias)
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


class MetaV7EdgeSetTx(nn.Module):
    """Full-Slate K=256 Dual-Space (Raw + BehavMetric-256) EdgeSetTx + Within-Cat Physics + TabM-K8."""

    def __init__(
        self,
        n_feat: int,
        d: int = 256,
        n_layers: int = 4,
        n_heads: int = 8,
        n_edges: int = 14,
        n_gctx: int = 6,
        n_panel: int = 0,
        dropout: float = 0.12,
        max_delta: float = 2.2,
    ):
        super().__init__()
        self.max_delta = max_delta
        self.n_panel = int(n_panel)
        self.in_proj = nn.Sequential(
            nn.Linear(n_feat, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d)
        )
        self.cat_emb = nn.Embedding(56, d)
        if self.n_panel > 0:
            self.panel_proj = nn.Linear(self.n_panel, d, bias=False)
            self.panel_wide = nn.Linear(self.n_panel, 1, bias=False)
            nn.init.zeros_(self.panel_proj.weight)
            nn.init.zeros_(self.panel_wide.weight)
        else:
            self.panel_proj = None
            self.panel_wide = None
        self.in_norm = nn.LayerNorm(d)
        self.blocks = nn.ModuleList(
            [EdgeSetBlockV7(d, n_heads=n_heads, n_edges=n_edges, dropout=dropout) for _ in range(n_layers)]
        )
        self.head_norm = nn.LayerNorm(d)
        self.k_tabm = 8
        self.tabm_dr = nn.Parameter(torch.empty(self.k_tabm, d).normal_(0.0, 0.2))
        self.tabm_fc1 = nn.Linear(d, d)
        self.tabm_ds = nn.Parameter(torch.empty(self.k_tabm, d).normal_(0.0, 0.2))
        self.tabm_out = nn.Parameter(torch.zeros(self.k_tabm, d))
        self.tabm_bias = nn.Parameter(torch.zeros(self.k_tabm))
        self.res_gate = nn.Sequential(nn.Linear(n_gctx, 24), nn.GELU(), nn.Linear(24, 1))
        nn.init.zeros_(self.res_gate[2].weight)
        nn.init.constant_(self.res_gate[2].bias, -0.4)

    def forward(
        self,
        x: Tensor,
        cat: Tensor,
        edges: Tensor,
        gctx: Tensor,
        mask: Tensor,
        panel: Tensor | None = None,
        return_members: bool = False,
    ) -> Tensor:
        h = self.in_proj(x) + self.cat_emb(cat.clamp(0, 55))
        if self.panel_proj is not None and panel is not None:
            h = h + self.panel_proj(panel.to(h.dtype))
        h = self.in_norm(h)
        for blk in self.blocks:
            h = blk(h, edges, mask)
        hn = self.head_norm(h)
        z = hn[:, :, None, :] * (1.0 + self.tabm_dr[None, None, :, :])
        z = F.gelu(self.tabm_fc1(z))
        z = z * (1.0 + self.tabm_ds[None, None, :, :])
        raw_k = (z * self.tabm_out[None, None, :, :]).sum(-1) + self.tabm_bias[None, None, :]
        if self.panel_wide is not None and panel is not None:
            raw_k = raw_k + self.panel_wide(panel.to(raw_k.dtype))
        gate = torch.sigmoid(self.res_gate(gctx.to(raw_k.dtype)))
        delta_k = self.max_delta * torch.tanh((gate * raw_k) / self.max_delta)
        m_f = mask.unsqueeze(-1).to(delta_k.dtype)
        delta_k = (delta_k - (delta_k * m_f).sum(dim=1, keepdim=True) / m_f.sum(dim=1, keepdim=True).clamp_min(1.0)) * m_f
        return delta_k if return_members else delta_k.mean(dim=-1)


def build_clean_adamw(model: nn.Module, lr: float, wd: float = 0.015, panel_lr_mult: float = 4.0) -> torch.optim.Optimizer:
    decay_p, nodecay_p, panel_p = [], [], []
    no_wd_keys = ("tabm_dr", "tabm_ds", "tabm_bias", "cat_emb", "res_gate", "norm", "bias")
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith(("panel_proj.", "panel_wide.")):
            panel_p.append(p)
        elif p.ndim <= 1 or any(k in n for k in no_wd_keys):
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    groups = [
        {"params": decay_p, "lr": lr, "weight_decay": wd, "lr_mult": 1.0},
        {"params": nodecay_p, "lr": lr, "weight_decay": 0.0, "lr_mult": 1.0},
    ]
    if panel_p:
        groups.append({"params": panel_p, "lr": lr * panel_lr_mult, "weight_decay": 0.05, "lr_mult": panel_lr_mult})
    return torch.optim.AdamW(groups, fused=(next(model.parameters()).device.type == "cuda"))


class MetaV7Split:
    """Zero-copy mmap container for train_292k / val / test with 78 identical stationary cols + 14-ch edges."""

    def __init__(
        self,
        name: str,
        m: np.ndarray,
        h: np.ndarray,
        uemb: np.ndarray,
        base: np.ndarray,
        f1: np.ndarray,
        f2: np.ndarray,
        f3: np.ndarray,
        f4: np.ndarray,
        f5: np.ndarray,
        cat: np.ndarray,
        stic: np.ndarray,
        eidx: np.ndarray,
        emb: np.ndarray,
        hgran20: np.ndarray,
        ht16: np.ndarray,
        base_alt: np.ndarray | None = None,
        y: np.ndarray | None = None,
        off: np.ndarray | None = None,
        god: np.ndarray | None = None,
        panel: np.ndarray | None = None,
    ):
        self.name = name
        self.m = m.astype(np.int32)
        self.h = h.astype(np.float32)
        self.uemb = uemb
        self.n_feeds = len(self.m)
        self.co = np.r_[0, np.cumsum(self.m, dtype=np.int64)]
        self.n_rows = int(self.co[-1])
        self.base = base
        self.base_alt = base_alt
        self.f1, self.f2, self.f3, self.f4, self.f5 = f1, f2, f3, f4, f5
        self.cat = cat
        self.stic = stic
        self.eidx = eidx
        self.emb = emb
        self.hgran20 = hgran20
        self.ht16 = ht16
        self.y = y
        self.off = off
        self.god = god
        self.panel = panel
        self.ht_keep = np.array([c for c in range(16) if c not in (8, 9, 10, 11)], dtype=np.int64)
        print(
            f"  [MetaV7Split:{name:6s}] feeds={self.n_feeds:,} rows={self.n_rows:,} max_m={self.m.max()} "
            f"panel={0 if panel is None else panel.shape[1]}",
            flush=True,
        )

    def gather_batch(
        self,
        fids: np.ndarray,
        dev: torch.device,
        behav_enc,
        K: int = 256,
        mix_alt_rng: np.random.Generator | None = None,
    ) -> dict[str, Tensor | np.ndarray | None]:
        fids = np.asarray(fids, dtype=np.int64)
        B = len(fids)
        ms = self.m[fids]
        hs = self.h[fids]
        ks = np.minimum(ms, K)
        W = int(((int(ks.max()) + 15) // 16) * 16)

        row_idx = np.zeros((B, W), dtype=np.int64)
        mask_np = np.zeros((B, W), dtype=np.bool_)
        base_np = np.zeros((B, W), dtype=np.float32)
        m_full_np = ms.astype(np.float32)
        use_mix = (mix_alt_rng is not None) and (self.base_alt is not None)
        alphas = mix_alt_rng.uniform(0.35, 1.0, size=B).astype(np.float32) if use_mix else None

        for bi, f in enumerate(fids):
            a, b = int(self.co[f]), int(self.co[f + 1])
            bs_f = np.asarray(self.base[a:b], dtype=np.float32)
            if use_mix:
                al = float(alphas[bi])
                bs_f = al * bs_f + (1.0 - al) * np.asarray(self.base_alt[a:b], dtype=np.float32)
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
        ue_raw = torch.from_numpy(np.asarray(self.uemb[fids], dtype=np.int8)).to(dev, non_blocking=True).float()
        mask = torch.from_numpy(mask_np).to(dev, non_blocking=True)
        ok_t = torch.from_numpy(ok_e).to(dev, non_blocking=True) & mask
        eu = _safe_unit(raw_e) * ok_t.unsqueeze(-1).float()
        uu = _safe_unit(ue_raw)  # [B, 128]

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

        rk_i = torch.arange(W, device=dev, dtype=torch.float32)[None, :]
        rk_norm = (rk_i / cnt.clamp_min(2.0)).clamp(0.0, 1.0) * m_f
        log_rk = torch.log1p(rk_i) * m_f
        log_m = torch.log(torch.from_numpy(m_full_np).to(dev)[:, None].clamp_min(1.0)).expand(B, W) * m_f
        h_t = torch.from_numpy(hs).to(dev)[:, None].expand(B, W)
        log_h = (torch.log1p(h_t) / 5.55) * m_f
        h_is0 = (h_t <= 0.5).float() * m_f
        h_is256 = (h_t >= 255.5).float() * m_f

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

        def _wcat_z(v: Tensor) -> Tensor:
            mu = torch.bmm(sc_w, v.unsqueeze(-1)).squeeze(-1) / sc_cnt
            v2 = torch.bmm(sc_w, (v * v).unsqueeze(-1)).squeeze(-1) / sc_cnt
            sd = torch.sqrt((v2 - mu * mu).clamp_min(0.0) + 1e-4)
            return ((v - mu) / sd).clamp(-5.0, 5.0) * (sc_cnt > 1.5).float() * m_f

        def _wcat_max_gap(v: Tensor) -> Tensor:
            vm = v[:, None, :].expand(B, W, W).masked_fill(~same_cat, -1e4).max(-1).values
            return (v - vm).clamp(-5.0, 5.0) * (sc_cnt > 1.5).float() * m_f

        def _wcat_min_gap(v: Tensor) -> Tensor:
            vm = v[:, None, :].expand(B, W, W).masked_fill(~same_cat, 1e4).min(-1).values
            return (v - vm).clamp(-5.0, 5.0) * (sc_cnt > 1.5).float() * m_f

        ui_cos = (eu * uu[:, None, :]).sum(-1) * ok_t.float()

        geo32 = torch.stack([
            bs_c.clamp(-6.0, 6.0), bs_z, rk_norm, log_rk, p_sm * 10.0, ent,
            g_top1, g_top3, g_prev * m_f, g_next * m_f,
            dup85_cnt, dup92_cnt, dup_gap, max_cr, max_cb,
            cat_share, cat_psum * 5.0, cat_bs_gap, log_m, fr,
            f1.clamp(-5.0, 5.0), _wz(f1), f2.clamp(-5.0, 5.0), _wz(f2),
            f3.clamp(-5.0, 5.0), _wz(f3), f4.clamp(-5.0, 5.0), _wz(f4),
            f5.clamp(-5.0, 5.0), _wz(f5), (f5 <= 1e-6).float() * m_f, (f2 <= 1e-6).float() * m_f,
        ], dim=-1)  # [B, W, 32]

        wcat14 = torch.stack([
            _wcat_z(f1), _wcat_z(f2), _wcat_z(f3), _wcat_z(f4), _wcat_z(f5),
            _wcat_max_gap(f1), _wcat_max_gap(f4), _wcat_max_gap(f5),
            _wcat_min_gap(f1), _wcat_min_gap(f4),
            ui_cos, _wz(ui_cos),
            log_h, h_is256,
        ], dim=-1)  # [B, W, 14]

        x_all = torch.cat([geo32, wcat14, hg.clamp(-10.0, 10.0), ht.clamp(-10.0, 10.0)], dim=-1)  # [B, W, 78]
        x_all = torch.nan_to_num(x_all, nan=0.0, posinf=0.0, neginf=0.0) * m_f.unsqueeze(-1)

        same_f1 = ((f1[:, :, None] - f1[:, None, :]).abs() < 1e-5).float()
        same_f2 = (((f2[:, :, None] - f2[:, None, :]).abs() < 1e-5) & (f2[:, :, None] > 1e-5)).float()
        hi_rk = (rk_i[:, :, None] > rk_i[:, None, :]).float().expand(B, W, W)
        sc_f = same_cat.float()
        edges = torch.stack([
            cos_raw, cos_beh, sc_f, same_f1, same_f2,
            (cos_raw > 0.85).float(), (cos_raw > 0.92).float(),
            (bs_c[:, :, None] - bs_c[:, None, :]).clamp(-4.0, 4.0),
            (f4[:, :, None] - f4[:, None, :]).clamp(-3.0, 3.0),
            (f5[:, :, None] - f5[:, None, :]).clamp(-1.0, 1.0),
            hi_rk,
            (cos_beh > 0.85).float(),
            sc_f * (f1[:, :, None] - f1[:, None, :]).clamp(-3.0, 3.0),
            sc_f * (f4[:, :, None] - f4[:, None, :]).clamp(-3.0, 3.0),
        ], dim=-1)  # [B, W, W, 14]

        gctx = torch.stack([rk_norm, fr, log_m / 6.0, log_h, h_is0, h_is256], dim=-1)  # [B, W, 6]

        y_t = torch.from_numpy(np.asarray(self.y[flat_r], dtype=np.float32).reshape(B, W)).to(dev, non_blocking=True) if self.y is not None else None
        off_t = torch.from_numpy(np.asarray(self.off[flat_r], dtype=np.float32).reshape(B, W)).to(dev, non_blocking=True) if self.off is not None else None
        god_t = torch.from_numpy(np.asarray(self.god[flat_r], dtype=np.float32).reshape(B, W)).to(dev, non_blocking=True) if self.god is not None else None
        pan_t = torch.from_numpy(np.asarray(self.panel[flat_r], dtype=np.float32).reshape(B, W, -1)).to(dev, non_blocking=True) if self.panel is not None else None

        return dict(
            x=x_all, cat=cat, edges=edges, gctx=gctx, base=bs_c, mask=mask,
            y=y_t, off=off_t, god=god_t, panel=pan_t, row_idx=row_idx, mask_np=mask_np,
        )


@torch.no_grad()
def predict_split_v7(
    model: nn.Module,
    sp: MetaV7Split,
    fids: np.ndarray,
    dev: torch.device,
    behav_enc,
    max_cand: int = 16384,
    max_feeds: int = 128,
    K: int = 256,
) -> np.ndarray:
    model.eval()
    out = np.zeros(sp.n_rows, dtype=np.float32)
    batches = plan_bucket_batches(np.minimum(sp.m, K), fids, max_cand, max_feeds, shuffle=False)
    for bf in batches:
        b = sp.gather_batch(bf, dev, behav_enc, K=K, mix_alt_rng=None)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            delta = model(b["x"], b["cat"], b["edges"], b["gctx"], b["mask"], panel=b["panel"], return_members=False).float()
        d_np = delta.cpu().numpy()
        m_np = b["mask_np"]
        out[b["row_idx"][m_np]] = d_np[m_np]
    return out


def compute_loss_v7(
    delta_k: Tensor,
    base: Tensor,
    mask: Tensor,
    cat: Tensor,
    y: Tensor,
    off: Tensor | None,
    god: Tensor | None,
    idcg_lut: Tensor,
    tw: float = 0.0,
    teacher_temp: float = 1.02,
    lambda_w: float = 0.18,
    m_pow: float = 0.25,
    l2_delta: float = 2e-3,
) -> Tensor:
    K_m = delta_k.shape[-1]
    sc_raw = base.unsqueeze(-1) + delta_k
    sc_ck = sc_raw + off.unsqueeze(-1) if off is not None else sc_raw
    w_feed = compute_feed_weights(mask, y, m_pow=m_pow)

    loss_ck = sum(deconf_idcg_listwise_loss(sc_ck[..., k], y, mask, w_feed, idcg_lut) for k in range(K_m)) / float(K_m)
    if lambda_w > 0.0:
        loss_nd = fast_within_cat_ndcg_loss2pp_members(sc_ck, y, mask, cat, w_feed, idcg_lut, same_cat_mult=2.0)
        loss_hard = loss_ck + lambda_w * loss_nd
    else:
        loss_hard = loss_ck

    if god is not None and tw > 0.0:
        t_prob = torch.softmax((god / teacher_temp).masked_fill(~mask, PADDING_LOGIT), dim=1) * mask.float()
        loss_kd = sum(mean_kd_loss(sc_raw[..., k], t_prob, mask, w_feed) for k in range(K_m)) / float(K_m)
        loss = (1.0 - tw) * loss_hard + tw * loss_kd
    else:
        loss = loss_hard

    reg = l2_delta * ((delta_k.mean(-1) ** 2) * mask.float()).sum() / mask.float().sum().clamp_min(1.0)
    return loss + reg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=Path("/content/avito"))
    ap.add_argument("--base-val", type=Path, required=True)
    ap.add_argument("--base-test", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--v90-assets", type=Path, default=None)
    ap.add_argument("--load-pretrained", type=Path, default=None)
    ap.add_argument("--tr292k-prior", type=Path, default=None)
    ap.add_argument("--tr292k-prior-alt", type=Path, default=None)
    ap.add_argument("--panel-val", type=Path, default=None)
    ap.add_argument("--panel-test", type=Path, default=None)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--K", type=int, default=256)
    ap.add_argument("--pretrain-epochs", type=int, default=3)
    ap.add_argument("--pretrain-lr", type=float, default=6e-4)
    ap.add_argument("--tw-start", type=float, default=0.40)
    ap.add_argument("--tw-end", type=float, default=0.15)
    ap.add_argument("--ft-epochs", type=int, default=3)
    ap.add_argument("--ft-lr", type=float, default=1.5e-4)
    ap.add_argument("--l2sp-wd", type=float, default=1.5)
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--chrono-full-val", action="store_true")
    ap.add_argument("--seed", type=int, default=7101)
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
    v90a = a.v90_assets if a.v90_assets is not None else (a.base / "v90/meta_v7_assets")
    tg_dir = v70 / "transgraph_v1"

    behav_enc = None
    for bp in [v80 / "outputs/behav_metric_256/behav_pure_encoder.pt", a.base / "v90/ckpts/behav_pure_encoder.pt"]:
        if bp.exists():
            bck = torch.load(bp, map_location="cpu", weights_only=False)
            behav_enc = BehavioralContentEncoder(
                d_hid=int(bck.get("d_hid", 384)), d_out=int(bck.get("d_out", 256)), use_id=False
            ).to(dev).eval()
            behav_enc.load_state_dict(bck.get("pure_state", bck.get("state", bck)), strict=False)
            for p in behav_enc.parameters():
                p.requires_grad_(False)
            print(f"[Meta-v7] Loaded BehavMetric-{bck.get('d_out', 256)} pure encoder on GPU!", flush=True)
            break

    def _open_emb(sp: str):
        ed = data_dir / sp / "item_embeddings"
        meta = json.loads((ed / "data.meta").read_text())
        return np.memmap(ed / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))

    mv = np.load(nn_dir / "val/m.npy").astype(np.int32)
    hv = np.load(nn_dir / "val/h.npy").astype(np.int32)
    uev = np.load(nn_dir / "val/user_embedding.npy")
    yv = np.load(nn_dir / "val/target.npy").astype(np.int8)
    mt = np.load(nn_dir / "test/m.npy").astype(np.int32)
    ht = np.load(nn_dir / "test/h.npy").astype(np.int32)
    uet = np.load(nn_dir / "test/user_embedding.npy")
    bv = fc_np(np.load(a.base_val).astype(np.float64), mv).astype(np.float32)
    bt = fc_np(np.load(a.base_test).astype(np.float64), mt).astype(np.float32)
    fit_v, tune_v, late_v = val_splits(str(nn_dir))
    all_v = mv > 0
    long_v = mv > 160
    folds42 = np.load(v80 / "stage2_anchors/val_folds42.npy")

    pan_v = np.load(a.panel_val).astype(np.float32) if (a.panel_val is not None and a.panel_val.exists()) else None
    pan_t = np.load(a.panel_test).astype(np.float32) if (a.panel_test is not None and a.panel_test.exists()) else None
    n_panel = int(pan_v.shape[1]) if pan_v is not None else 0

    val_sp = MetaV7Split(
        "val", mv, hv, uev, bv,
        np.load(f32_dir / "val_f1.npy"), np.load(f32_dir / "val_f2.npy"), np.load(f32_dir / "val_f3.npy"),
        np.load(f32_dir / "val_f4.npy"), np.load(f32_dir / "val_f5.npy"),
        np.load(nn_dir / "val/category_id.npy"), np.load(nn_dir / "val/st_ic.npy"),
        np.load(nn_dir / "val/item_id__embedding_idx.npy"), _open_emb("val"),
        np.load(v70 / "hgran20_v1/val_hgran20.npy"), np.load(v80 / "freshpack/val_hist_taste16.npy"),
        y=yv, panel=pan_v,
    )
    test_sp = MetaV7Split(
        "test", mt, ht, uet, bt,
        np.load(f32_dir / "test_f1.npy"), np.load(f32_dir / "test_f2.npy"), np.load(f32_dir / "test_f3.npy"),
        np.load(f32_dir / "test_f4.npy"), np.load(f32_dir / "test_f5.npy"),
        np.load(nn_dir / "test/category_id.npy"), np.load(nn_dir / "test/st_ic.npy"),
        np.load(nn_dir / "test/item_id__embedding_idx.npy"), _open_emb("test"),
        np.load(v70 / "hgran20_v1/test_hgran20.npy"), np.load(v80 / "freshpack/test_hist_taste16.npy"),
        panel=pan_t,
    )
    n_feat = 78
    idcg_lut = make_idcg_lut(dev)
    q0 = float(qsm_loss_np(bv, yv, mv, all_v))
    ql0 = float(qsm_loss_np(bv, yv, mv, late_v))
    nd0 = ndcg_by_group(yv, bv, mv, (None,))["ndcg"]
    print(f"[BASE ANCHOR] VAL ALL={nd0.mean():.5f} LA={nd0[late_v].mean():.5f} M>160={nd0[long_v].mean():.5f} Q={q0:.5f} Ql={ql0:.5f}", flush=True)

    # =========================================================================
    # PHASE 1: PRETRAIN ON train_292k (243,792 FEEDS, EXACT 2D DECONF + GOD-KD!)
    # =========================================================================
    pre_ckpt_path = a.load_pretrained if (a.load_pretrained is not None and a.load_pretrained.exists()) else (a.out_dir / "pretrained_meta_v7.pt")
    if a.load_pretrained is not None and a.load_pretrained.exists():
        print(f"[PHASE 1] Loading existing pretrained Meta-v7 weights from {pre_ckpt_path}", flush=True)
        pre_state = torch.load(pre_ckpt_path, map_location="cpu", weights_only=False)["state"]
    else:
        print(f"\n=== [PHASE 1] PRETRAINING Meta-v7 (d={a.d}, L={a.layers}, K={a.K}) ON 243k FEEDS (2D Deconf + God-KD!) ===", flush=True)
        m_tr = np.load(tg_dir / "train_292k_m.npy").astype(np.int32)
        y_tr = np.load(tg_dir / "train_292k_y.npy").astype(np.int8)
        h_tr = np.load(v90a / "train_292k_h.npy").astype(np.int32)
        ue_tr = np.load(v90a / "train_292k_user_emb.npy")
        off_tr = np.load(v90a / "train_292k_off_v090.npy").astype(np.float32)
        god_tr = np.load(v90a / "train_292k_god_teacher_fp16.npy", mmap_mode="r")
        ws = np.load(tg_dir / "train_292k_win_shard.npy")
        tr_f = np.flatnonzero((ws >= 0) & ((ws % 6) != 0))
        ho_f = np.flatnonzero((ws >= 0) & ((ws % 6) == 0))

        # Load primary + optional alt non-privileged prior on train_292k and calibrate temperature on tr_f with exact off_tr!
        def _cal_prior(p_path: Path) -> np.ndarray:
            raw = fc_np(np.load(p_path).astype(np.float64), m_tr)
            co_tr = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]
            cal_f = tr_f[::10][:20000]
            cal_r = np.concatenate([np.arange(co_tr[f], co_tr[f + 1], dtype=np.int64) for f in cal_f])
            yc = y_tr[cal_r]; mc = m_tr[cal_f]; pc = raw[cal_r]; oc = off_tr[cal_r]
            pm_c = np.add.reduceat(yc.astype(np.int32), np.r_[0, np.cumsum(mc)[:-1]]) > 0
            t_opt = float(minimize_scalar(lambda t: float(qsm_loss_np(pc * t + oc, yc, mc, pm_c)), bounds=(0.5, 2.5), method="bounded").x)
            print(f"  [tr292k] calibrated {p_path.name}: T_opt={t_opt:.3f}", flush=True)
            return (raw * t_opt).astype(np.float32)

        pr_main = a.tr292k_prior if (a.tr292k_prior is not None and a.tr292k_prior.exists()) else (v80 / "train_292k_mt24_purescroll.npy")
        if not pr_main.exists():
            pr_main = tg_dir / "train_292k_l6m6_prior.npy"
        pr_cal = _cal_prior(pr_main)
        pr_alt = None
        if a.tr292k_prior_alt is not None and a.tr292k_prior_alt.exists():
            pr_alt = _cal_prior(a.tr292k_prior_alt)
        elif (v80 / "train_292k_gen11_prior.npy").exists() and pr_main.name != "train_292k_gen11_prior.npy":
            pr_alt = _cal_prior(v80 / "train_292k_gen11_prior.npy")

        tr_sp = MetaV7Split(
            "tr292k", m_tr, h_tr, ue_tr, pr_cal,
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
            base_alt=pr_alt, y=y_tr, off=off_tr, god=god_tr,
        )

        torch.manual_seed(a.seed)
        rng = np.random.default_rng(a.seed)
        model = MetaV7EdgeSetTx(n_feat, d=a.d, n_layers=a.layers, n_heads=a.heads, n_panel=0, dropout=0.12).to(dev)
        n_p = sum(p.numel() for p in model.parameters())
        print(f"  [Meta-v7] params={n_p:,} ({n_p/1e6:.2f}M) | tr_feeds={len(tr_f):,} ho_feeds={len(ho_f):,}", flush=True)
        opt = build_clean_adamw(model, lr=a.pretrain_lr, wd=0.015)
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.995))

        b0 = plan_bucket_batches(np.minimum(tr_sp.m, a.K), tr_f, 16384, 128, True, rng)
        tot_st = len(b0) * a.pretrain_epochs
        warm = min(300, tot_st // 10)
        cool_start = int(tot_st * 0.70)
        co_tr = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]
        ho_rows = np.concatenate([np.arange(co_tr[f], co_tr[f + 1], dtype=np.int64) for f in ho_f])
        ho_m = m_tr[ho_f]; ho_y = y_tr[ho_rows]
        ho_pm = np.add.reduceat(ho_y.astype(np.int32), np.r_[0, np.cumsum(ho_m)[:-1]]) > 0
        ho_s0 = pr_cal[ho_rows] + off_tr[ho_rows]
        q_ho0 = float(qsm_loss_np(ho_s0, ho_y, ho_m, ho_pm))

        best_ho_q = 99.0
        best_state = None
        step = 0
        for ep in range(1, a.pretrain_epochs + 1):
            te0 = time.time()
            model.train()
            batches = plan_bucket_batches(np.minimum(tr_sp.m, a.K), tr_f, 16384, 128, True, rng)
            for bf in batches:
                step += 1
                if step < warm:
                    lr_c = a.pretrain_lr * (step / max(1, warm))
                elif step < cool_start:
                    lr_c = a.pretrain_lr
                else:
                    frac = min(1.0, (step - cool_start) / max(1, tot_st - cool_start))
                    lr_c = a.pretrain_lr * 0.5 * (1.0 + math.cos(math.pi * frac))
                for pg in opt.param_groups:
                    pg["lr"] = lr_c * pg.get("lr_mult", 1.0)
                if step < cool_start:
                    tw_c = a.tw_start
                else:
                    frac = min(1.0, (step - cool_start) / max(1, tot_st - cool_start))
                    tw_c = a.tw_end + 0.5 * (a.tw_start - a.tw_end) * (1.0 + math.cos(math.pi * frac))

                b = tr_sp.gather_batch(bf, dev, behav_enc, K=a.K, mix_alt_rng=rng)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    dk = model(b["x"], b["cat"], b["edges"], b["gctx"], b["mask"], return_members=True).float()
                loss = compute_loss_v7(
                    dk, b["base"], b["mask"], b["cat"], b["y"], b["off"], b["god"],
                    idcg_lut, tw=tw_c, lambda_w=0.18, m_pow=0.25,
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                if step >= 200:
                    ema.update_parameters(model)

            d_ho = predict_split_v7(ema.module, tr_sp, ho_f, dev, behav_enc, K=a.K)
            q_ho1 = float(qsm_loss_np(ho_s0 + d_ho[ho_rows], ho_y, ho_m, ho_pm))

            # Diagnostic zero-shot VAL (never used for checkpoint selection!)
            val_sp_nopan = val_sp.panel
            val_sp.panel = None
            d_val_zs = predict_split_v7(ema.module, val_sp, np.arange(val_sp.n_feeds), dev, behav_enc, K=a.K)
            val_sp.panel = val_sp_nopan
            q_zs = float(qsm_loss_np(bv + d_val_zs, yv, mv, all_v))
            ql_zs = float(qsm_loss_np(bv + d_val_zs, yv, mv, late_v))
            nd_zs = ndcg_by_group(yv, bv + d_val_zs, mv, (None,))["ndcg"]
            print(
                f"  [PRE ep={ep}/{a.pretrain_epochs} {time.time()-te0:.0f}s] CLONE48K dQ={q_ho1-q_ho0:+.5f} | "
                f"ZERO-SHOT VAL: ALL={nd_zs.mean():.5f}({nd_zs.mean()-nd0.mean():+.5f}) LA={nd_zs[late_v].mean():.5f} "
                f"M>160={nd_zs[long_v].mean():.5f} dQ={q_zs-q0:+.5f} dQl={ql_zs-ql0:+.5f} sd={d_val_zs.std():.4f}",
                flush=True,
            )
            if q_ho1 < best_ho_q:
                best_ho_q = q_ho1
                best_state = {k: v.detach().cpu().clone() for k, v in ema.module.state_dict().items()}
                np.save(a.out_dir / "val_zeroshot.npy", d_val_zs.astype(np.float32))
                tp_nopan = test_sp.panel
                test_sp.panel = None
                d_te_zs = predict_split_v7(ema.module, test_sp, np.arange(test_sp.n_feeds), dev, behav_enc, K=a.K)
                test_sp.panel = tp_nopan
                np.save(a.out_dir / "test_zeroshot.npy", d_te_zs.astype(np.float32))

        pre_state = best_state
        torch.save({"state": pre_state, "cfg": {"n_feat": n_feat, "d": a.d, "layers": a.layers, "heads": a.heads, "K": a.K}}, pre_ckpt_path)
        print(f"  [SAVED PRETRAINED] {pre_ckpt_path} (best CLONE48K Q={best_ho_q:.5f})", flush=True)
        del tr_sp, model, opt, ema
        torch.cuda.empty_cache()
        gc.collect()

    # =========================================================================
    # PHASE 2: L2-SP FINE-TUNING ON VAL (5-FOLD + STRICT FWD + CHRONO-FULL-VAL!)
    # =========================================================================
    print(f"\n=== [PHASE 2] L2-SP FINE-TUNING Meta-v7 ON VAL (ep={a.ft_epochs}, seeds={a.n_seeds}, lr={a.ft_lr}, l2sp={a.l2sp_wd}, panel={n_panel}) ===", flush=True)

    def _run_ft(tr_f_ids: np.ndarray, va_f_ids: np.ndarray | None, seed_i: int) -> tuple[np.ndarray | None, np.ndarray]:
        torch.manual_seed(seed_i)
        rng_f = np.random.default_rng(seed_i)
        m_ft = MetaV7EdgeSetTx(n_feat, d=a.d, n_layers=a.layers, n_heads=a.heads, n_panel=n_panel, dropout=0.14).to(dev)
        m_ft.load_state_dict(pre_state, strict=False)
        anchor = {
            n: p.detach().clone().float()
            for n, p in m_ft.named_parameters()
            if p.requires_grad and not n.startswith(("panel_proj.", "panel_wide."))
        }
        opt_f = build_clean_adamw(m_ft, lr=a.ft_lr, wd=0.0, panel_lr_mult=5.0)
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
                    pg["lr"] = lr_s * pg.get("lr_mult", 1.0)
                b = val_sp.gather_batch(bf, dev, behav_enc, K=a.K)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    dk = m_ft(b["x"], b["cat"], b["edges"], b["gctx"], b["mask"], panel=b["panel"], return_members=True).float()
                loss = compute_loss_v7(dk, b["base"], b["mask"], b["cat"], b["y"], None, None, idcg_lut, tw=0.0, lambda_w=0.22, m_pow=0.20)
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
        vp = predict_split_v7(ev, val_sp, va_f_ids, dev, behav_enc, K=a.K) if va_f_ids is not None else None
        tp = predict_split_v7(ev, test_sp, np.arange(test_sp.n_feeds), dev, behav_enc, K=a.K)
        return vp, tp

    tr_fwd = np.flatnonzero(fit_v | tune_v); va_fwd = np.flatnonzero(late_v)
    fwd_d = np.zeros(val_sp.n_rows, dtype=np.float64)
    for si in range(a.n_seeds):
        fv, _ = _run_ft(tr_fwd, va_fwd, a.seed + 700 + si * 17)
        fwd_d += fv / a.n_seeds
    nd_fw = ndcg_by_group(yv, bv + fwd_d, mv, (None,))["ndcg"]
    qlf = float(qsm_loss_np(bv + fwd_d, yv, mv, late_v))
    print(f"  [FWD {a.n_seeds}s] LATE={nd_fw[late_v].mean():.5f} M>160_LA={nd_fw[late_v & long_v].mean():.5f} Qlf={qlf:.5f} (dQlf={qlf-ql0:+.5f})", flush=True)

    oof_d = np.zeros(val_sp.n_rows, dtype=np.float64)
    bag_t = np.zeros(test_sp.n_rows, dtype=np.float64)
    for k in range(5):
        tr_k = np.flatnonzero(folds42 != k); va_k = np.flatnonzero(folds42 == k)
        for si in range(a.n_seeds):
            vv, tt = _run_ft(tr_k, va_k, a.seed + 100 + k * 31 + si * 13)
            oof_d += vv / a.n_seeds
            bag_t += tt / float(5 * a.n_seeds)

    np.save(a.out_dir / "val_meta_v7_oof.npy", oof_d.astype(np.float32))
    np.save(a.out_dir / "val_meta_v7_fwd.npy", fwd_d.astype(np.float32))
    np.save(a.out_dir / "test_meta_v7_5f.npy", bag_t.astype(np.float32))

    if a.chrono_full_val:
        full_t = np.zeros(test_sp.n_rows, dtype=np.float64)
        for si in range(a.n_seeds):
            _, tt = _run_ft(np.arange(val_sp.n_feeds), None, a.seed + 900 + si * 23)
            full_t += tt / a.n_seeds
        np.save(a.out_dir / "test_meta_v7_fullval.npy", full_t.astype(np.float32))

    nd = ndcg_by_group(yv, bv + oof_d, mv, (None,))["ndcg"]
    q_oof = float(qsm_loss_np(bv + oof_d, yv, mv, all_v))
    ql_oof = float(qsm_loss_np(bv + oof_d, yv, mv, late_v))
    print(
        f"[DONE Meta-v7 in {(time.time()-t0)/60:.1f}m!] "
        f"ALL={nd.mean():.5f}({nd.mean()-nd0.mean():+.5f}) LA={nd[late_v].mean():.5f} FWD={nd_fw[late_v].mean():.5f} "
        f"M>160={nd[long_v].mean():.5f}({nd[long_v].mean()-nd0[long_v].mean():+.5f}) | "
        f"Q={q_oof:.5f}({q_oof-q0:+.5f}) Ql={ql_oof:.5f}({ql_oof-ql0:+.5f}) Qlf={qlf:.5f}({qlf-ql0:+.5f}) | "
        f"par={100*bag_t.std()/max(oof_d.std(),1e-6):.1f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
