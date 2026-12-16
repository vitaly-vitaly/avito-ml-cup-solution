#!/usr/bin/env python3
"""v080 GPU WAVE-1 ENGINE A: Exact-Null `TransGraph-Net v2.3` (bf16 CUDA + Round-2 Neural-BP Ready)!

Upgrades over v070 `train_transgraph_net_gpu.py` (fixing EVERY root cause uncovered by our CPU v2.2 pilot!):
  1. ZERO-PRESERVING ACTIVE-RMS STANDARDIZATION on `seq_f` (was 425x scale spread) & `lgv3_48` (was 1280x spread)!
  2. ZERO-PRESERVING PERIODIC FOURIER STEM (`sin(w*s), cos(w*s)-1`, exact 0.0 at s==0!) -> resolves fine `df5=1/62`!
  3. EXACT-NULL TWIN COUNTERFACTUAL BRANCHES (`dropout=0.0` on shared `EdgeBiasedSetBlock`s, dropout kept strictly
     inside `EventTimelineEncoder` on active rows!) -> eliminates unpaired-dropout noise on the 85% inactive rows!
  4. EXPLICIT `dt <= 600s` UPDATE-LAG INDICATOR appended to `lgv3` -> fixes `0/151` CTR over-prediction when `dt<=10m`!
  5. EXACT EQUAL-PER-FEED `/ max_feeds` QSM + `1/IDCG(P_f)` NDCG-MATCHED LOSS + ONE-SIDED FRESHNESS REGULARIZER
     `relu(mean_fr - mean_wm)^2` + EMA (0.99)!
  6. ROUND-2 ITERATIVE NEURAL-BP READY: pass `--prior-val / --prior-test / --prior-292k` to run Round-2 on top of
     `OneTrans-v2 + NextItem-v3` calibrated probabilities!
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
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import PADDING_LOGIT, plan_bucket_batches


def _safe_unit(x: Tensor, eps: float = 1e-6) -> Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


class ZeroPreservingPeriodicStem(nn.Module):
    """Maps scalar vector x -> [x, sin(w*x), cos(w*x)-1] -> Linear(bias=False) so f(0) == 0.0 EXACTLY!"""

    def __init__(self, d_in: int, d_out: int, n_freq: int = 4):
        super().__init__()
        self.freqs = nn.Parameter(torch.randn(d_in, n_freq) * 1.2)
        self.proj = nn.Linear(d_in * (1 + 2 * n_freq), d_out, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        ang = x.unsqueeze(-1) * self.freqs  # [..., D, F]
        feats = torch.cat([x, torch.sin(ang).flatten(-2), (torch.cos(ang) - 1.0).flatten(-2)], dim=-1)
        return self.proj(feats)


class EdgeBiasedSetBlockExact(nn.Module):
    """Exact-Null Edge-Biased Set-Attention Block (`dropout=0.0` so twin full/null branches share identical graph!)."""

    def __init__(self, d: int, n_heads: int, n_edges: int):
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
        self.norm2 = nn.LayerNorm(d)
        h = ((int(d * 2.0 * 2 / 3) + 15) // 16) * 16
        self.w12 = nn.Linear(d, 2 * h)
        self.w3 = nn.Linear(h, d)

    def forward(self, x: Tensor, mask: Tensor, edges: Tensor) -> Tensor:
        B, M, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, M, self.nh, self.dh).transpose(1, 2)
        k = k.view(B, M, self.nh, self.dh).transpose(1, 2)
        v = v.view(B, M, self.nh, self.dh).transpose(1, 2)
        eb = self.edge_mlp(edges.to(x.dtype)).permute(0, 3, 1, 2).masked_fill(~mask[:, None, None, :], -1e4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=eb, dropout_p=0.0)
        y = y * torch.sigmoid(self.gate(h)).view(B, M, self.nh, self.dh).transpose(1, 2)
        x = x + self.out(y.transpose(1, 2).reshape(B, M, D))
        a, b = self.w12(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.w3(F.silu(a) * b)
        return x


class EventTimelineEncoderV23(nn.Module):
    """3-Layer Pre-Norm Transformer over up to 20 chronological mixed (feed f5 + other-user history) events."""

    def __init__(self, d_seq: int = 128, n_heads: int = 4, n_layers: int = 3, dropout: float = 0.10):
        super().__init__()
        self.in_num = ZeroPreservingPeriodicStem(16, d_seq, n_freq=3)
        self.kind_emb = nn.Embedding(5, d_seq)
        self.et_emb = nn.Embedding(12, d_seq)
        self.es_emb = nn.Embedding(32, d_seq)
        self.cls_tok = nn.Parameter(torch.randn(1, 1, d_seq) * 0.02)
        self.in_norm = nn.LayerNorm(d_seq)
        layer = nn.TransformerEncoderLayer(
            d_model=d_seq, nhead=n_heads, dim_feedforward=d_seq * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out_norm = nn.LayerNorm(d_seq)
        self.pool_q = nn.Linear(d_seq, 2)

    def forward(self, seq_f: Tensor, seq_c: Tensor) -> Tensor:
        N = seq_f.shape[0]
        kind = seq_c[..., 0].long().clamp(0, 4)
        et = seq_c[..., 1].long().clamp(0, 11)
        es = seq_c[..., 2].long().clamp(0, 31)
        valid = kind > 0
        x = self.in_num(seq_f) + self.kind_emb(kind) + self.et_emb(et) + self.es_emb(es)
        seq = self.in_norm(torch.cat([self.cls_tok.expand(N, 1, -1), x], dim=1))
        key_pad = torch.cat([torch.zeros(N, 1, dtype=torch.bool, device=seq.device), ~valid], dim=1)
        h = self.out_norm(self.enc(seq, src_key_padding_mask=key_pad))
        w = self.pool_q(h[:, 1:]).masked_fill(~valid[..., None], -1e4)
        a = torch.softmax(w, dim=1)
        p = torch.einsum("nlk,nld->nkd", a, h[:, 1:])
        return torch.cat([h[:, 0], p[:, 0], p[:, 1]], dim=-1)


class TransGraphNetV23(nn.Module):
    """Exact-Null Counterfactual Sequence-to-Set Transductive Physics Transformer (v2.3 GPU)."""

    def __init__(self, n_ctx: int = 16, n_sum: int = 50, d_seq: int = 128, d_model: int = 256,
                 n_set_layers: int = 4, n_heads: int = 8, dropout: float = 0.10):
        super().__init__()
        self.d_seq = d_seq
        self.d_model = d_model
        self.event_enc = EventTimelineEncoderV23(d_seq=d_seq, n_heads=4, n_layers=3, dropout=dropout)
        self.seq_proj = nn.Linear(3 * d_seq, d_model, bias=False)
        self.sum_stem = ZeroPreservingPeriodicStem(n_sum, d_model, n_freq=4)
        self.sum_mlp = nn.Sequential(nn.GELU(), nn.Linear(d_model, d_model, bias=False))
        self.ctx_mlp = nn.Sequential(nn.Linear(n_ctx, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.cat_emb = nn.Embedding(56, d_model)
        self.in_norm = nn.LayerNorm(d_model)
        # Strictly dropout=0.0 on twin counterfactual set blocks!
        self.set_blocks = nn.ModuleList(
            EdgeBiasedSetBlockExact(d_model, n_heads=n_heads, n_edges=12)
            for _ in range(n_set_layers)
        )
        self.k_tabm = 8
        self.head_norm = nn.LayerNorm(d_model)
        self.tabm_dr = nn.Parameter(torch.empty(self.k_tabm, d_model).normal_(0.0, 0.2))
        self.tabm_fc1 = nn.Linear(d_model, d_model)
        self.tabm_ds = nn.Parameter(torch.empty(self.k_tabm, d_model).normal_(0.0, 0.2))
        self.tabm_out = nn.Parameter(torch.empty(self.k_tabm, d_model).normal_(0.0, 0.02))
        self.tabm_bias = nn.Parameter(torch.zeros(self.k_tabm))
        self.sum_wide = nn.Linear(n_sum, 1, bias=False)
        nn.init.zeros_(self.sum_wide.weight)
        # Separate ctx-free peer-propagation scalar gate for inactive rows (strictly bounded, zero L6+M6 temperature leak!)
        self.prop_gate = nn.Parameter(torch.tensor(-2.0))  # sigmoid(-2) ~ 0.12

    def _forward_branch(self, seq_h: Tensor, lgv3: Tensor, ctx: Tensor, cat: Tensor,
                        mask: Tensor, edges: Tensor) -> Tensor:
        x = self.in_norm(self.ctx_mlp(ctx) + self.cat_emb(cat.clamp(0, 55)) + self.seq_proj(seq_h) + self.sum_mlp(self.sum_stem(lgv3)))
        for blk in self.set_blocks:
            x = blk(x, mask, edges)
        hn = self.head_norm(x)
        z = hn[:, :, None, :] * (1.0 + self.tabm_dr[None, None, :, :])
        z = F.gelu(self.tabm_fc1(z))
        z = z * (1.0 + self.tabm_ds[None, None, :, :])
        logits_k = (z * self.tabm_out[None, None, :, :]).sum(-1) + self.tabm_bias[None, None, :]
        return logits_k + self.sum_wide(lgv3)

    def forward(self, seq_f: Tensor, seq_c: Tensor, lgv3: Tensor, ctx: Tensor, cat: Tensor,
                mask: Tensor, edges_full: Tensor, edges_null: Tensor, return_members: bool = False) -> Tensor:
        B, M = mask.shape
        active = (seq_c[..., 0].any(dim=-1) | (lgv3.abs().sum(dim=-1) > 1e-6)) & mask
        seq_h = torch.zeros((B, M, 3 * self.d_seq), device=ctx.device, dtype=ctx.dtype)
        if active.any():
            seq_h[active] = self.event_enc(seq_f[active].float(), seq_c[active]).to(ctx.dtype)
        out_full = self._forward_branch(seq_h, lgv3, ctx, cat, mask, edges_full)
        out_null = self._forward_branch(torch.zeros_like(seq_h), torch.zeros_like(lgv3), ctx, cat, mask, edges_null)
        raw_delta = out_full - out_null  # [B, M, K]
        # Eliminate softmax shift-invariance drift: anchor inactive rows around 0 & strongly gate ~active propagation!
        act_f = active.to(raw_delta.dtype).unsqueeze(-1)
        g_prop = torch.sigmoid(self.prop_gate).to(raw_delta.dtype)
        delta_k = act_f * raw_delta + (1.0 - act_f) * (g_prop * raw_delta)
        return delta_k if return_members else delta_k.mean(dim=-1)


def augment_lgv3_with_lag_flags(lgv3: np.ndarray, seq_npz: Path, n_cand: int) -> np.ndarray:
    """Append 2 verified forensic physics cols to lgv3_48 -> 50 cols (strictly 0 when inactive!):
      col 48: has_short_dt600_fut (next feed dt <= 600s where f5 has 10-min update lag -> 0/151 CTR!)
      col 49: log1p(min_fut_dt_sec / 600.0) when has_fut else 0.0
    """
    z = np.load(seq_npz)
    act_rows = z["active_rows"].astype(np.int64)
    sf = z["seq_f"]  # [Na, 20, 16]; col 0 is log1p(|dt|)*sign(dt) or dt_hours (check kind==2 future feed!)
    sc = z["seq_c"]  # [Na, 20, 3]; kind: 1=past_feed, 2=fut_feed, 3=past_hist, 4=fut_hist
    # Compute min positive dt among fut_feed events (kind == 2); seq_f[..., 0] is dt_hours in transgraph_v1!
    fut_m = sc[..., 0] == 2
    dt_h = np.where(fut_m, np.abs(sf[..., 0].astype(np.float32)), 1e6)
    min_dt_h = dt_h.min(axis=1)
    has_ff = fut_m.any(axis=1)
    short_flag = np.zeros(n_cand, dtype=np.float32)
    log_dt = np.zeros(n_cand, dtype=np.float32)
    short_flag[act_rows] = (has_ff & (min_dt_h <= (600.0 / 3600.0))).astype(np.float32)
    log_dt[act_rows] = np.where(has_ff, np.log1p(np.minimum(min_dt_h, 96.0) * 6.0), 0.0).astype(np.float32)
    return np.hstack([np.nan_to_num(lgv3.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), short_flag[:, None], log_dt[:, None]])


class TransGraphSplitV23:
    def __init__(self, name: str, m: np.ndarray, y: np.ndarray | None, prior: np.ndarray,
                 lgv3_50: np.ndarray, seq_npz: Path, f1: np.ndarray, f2: np.ndarray, f3: np.ndarray,
                 f4: np.ndarray, f5: np.ndarray, cat: np.ndarray, st_ic: np.ndarray,
                 eidx: np.ndarray, item_emb_i8: np.ndarray,
                 lg_rms: np.ndarray | None = None, sf_rms: np.ndarray | None = None,
                 scroll_off: np.ndarray | None = None):
        self.name = name
        self.m = m.astype(np.int64)
        self.co = np.r_[0, np.cumsum(self.m, dtype=np.int64)]
        self.n_feeds = len(self.m)
        self.n_cand = int(self.co[-1])
        self.y = torch.from_numpy(y.astype(np.float32)) if y is not None else None
        self.scroll_off = torch.from_numpy(scroll_off.astype(np.float32)) if scroll_off is not None else None
        self.prior = torch.from_numpy(prior.astype(np.float32))
        self.cat = torch.from_numpy(cat.astype(np.int64))
        self.eidx = torch.from_numpy(eidx.astype(np.int64))
        self.is_fr = torch.from_numpy((st_ic == 0).astype(np.float32))
        self.item_emb_i8 = item_emb_i8

        z = np.load(seq_npz)
        act_rows = z["active_rows"].astype(np.int64)
        sf_raw = np.nan_to_num(z["seq_f"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        sc_raw = z["seq_c"]

        # Zero-preserving Active-RMS standardization (computed strictly on train_292k, shared with val/test!)
        if lg_rms is None:
            nz = np.abs(lgv3_50) > 1e-8
            lg_rms = np.array([
                max(float(np.sqrt(np.mean(lgv3_50[nz[:, j], j] ** 2))), 1e-3) if nz[:, j].any() else 1.0
                for j in range(lgv3_50.shape[1])
            ], dtype=np.float32)
        if sf_rms is None:
            vm = sc_raw[..., 0] > 0
            sf_rms = np.array([
                max(float(np.sqrt(np.mean(sf_raw[vm, j] ** 2))), 1e-3) if vm.any() else 1.0
                for j in range(sf_raw.shape[-1])
            ], dtype=np.float32)
        self.lg_rms = lg_rms
        self.sf_rms = sf_rms

        lg_std = np.clip(lgv3_50 / lg_rms[None, :], -8.0, 8.0).astype(np.float32)
        self.lgv3 = torch.from_numpy(lg_std)
        self.has_ff = torch.from_numpy((lgv3_50[:, 44] > 0.5).astype(np.float32))
        self.has_fh = torch.from_numpy((lgv3_50[:, 45] > 0.5).astype(np.float32))

        sf_std = np.clip(sf_raw / sf_rms[None, None, :], -8.0, 8.0).astype(np.float16)
        self.row_to_act = np.zeros(self.n_cand, dtype=np.int32)
        self.row_to_act[act_rows] = np.arange(1, len(act_rows) + 1, dtype=np.int32)
        self.row_to_act_t = torch.from_numpy(self.row_to_act)
        self.seq_f = torch.zeros((len(act_rows) + 1, 20, 16), dtype=torch.float16)
        self.seq_f[1:] = torch.from_numpy(sf_std)
        self.seq_c = torch.zeros((len(act_rows) + 1, 20, 3), dtype=torch.int8)
        self.seq_c[1:] = torch.from_numpy(sc_raw)

        st = self.co[:-1]
        def _fz(arr):
            a64 = arr.astype(np.float64)
            mu_a = np.repeat(np.add.reduceat(a64, st) / self.m, self.m)
            sd_a = np.repeat(np.sqrt(np.add.reduceat((a64 - mu_a) ** 2, st) / self.m) + 1e-4, self.m)
            return np.clip((a64 - mu_a) / sd_a, -5.0, 5.0)

        pr64 = prior.astype(np.float64)
        mx = np.repeat(np.maximum.reduceat(pr64, st), self.m)
        ctx = np.column_stack([
            prior, _fz(pr64), np.clip(mx - pr64, 0.0, 12.0), np.log(np.repeat(self.m, self.m).astype(np.float64)),
            f1, f2, f3, f4, f5, (st_ic == 0).astype(np.float32), np.log1p(np.maximum(st_ic, 0).astype(np.float32)),
            ((f5 > 0.001) & (f5 < 0.017)).astype(np.float32), (f5 > 0.983).astype(np.float32),
            _fz(f5), _fz(f4), (f2 <= 1e-6).astype(np.float32),
        ]).astype(np.float32)
        self.ctx = torch.from_numpy(np.nan_to_num(ctx, nan=0.0, posinf=0.0, neginf=0.0))
        print(f"  [TGv2.3:{name:6s}] feeds={self.n_feeds:,} rows={self.n_cand:,} active={len(act_rows):,} ({100*len(act_rows)/self.n_cand:.1f}%)", flush=True)

    def gather(self, feed_ids: np.ndarray, dev: torch.device, behav_enc=None) -> dict[str, Tensor]:
        fids = np.asarray(feed_ids, dtype=np.int64)
        sz = self.m[fids]
        W = int(((int(sz.max()) + 15) // 16) * 16)
        B = len(fids)
        slot = np.arange(W, dtype=np.int64)[None, :]
        mask_np = slot < sz[:, None]
        row_np = np.where(mask_np, self.co[fids][:, None] + slot, self.co[fids][:, None])
        row_t = torch.from_numpy(row_np)
        mask = torch.from_numpy(mask_np).to(dev, non_blocking=True)

        act_idx = self.row_to_act_t[row_t]
        seq_f = self.seq_f[act_idx].to(dev, non_blocking=True)
        seq_c = self.seq_c[act_idx].to(dev, non_blocking=True)
        lgv3 = self.lgv3[row_t].to(dev, non_blocking=True)
        ctx = self.ctx[row_t].to(dev, non_blocking=True)
        cat = self.cat[row_t].to(dev, non_blocking=True)
        prior = self.prior[row_t].to(dev, non_blocking=True)
        is_fr = self.is_fr[row_t].to(dev, non_blocking=True)

        ei = self.eidx[row_t]
        ok = (ei >= 0) & torch.from_numpy(mask_np)
        raw_e = torch.from_numpy(np.asarray(self.item_emb_i8[ei.clamp_min(0).numpy()], dtype=np.int8)).to(dev, non_blocking=True).float()
        ok_g = ok.to(dev, non_blocking=True)
        raw_u = _safe_unit(raw_e) * ok_g[..., None].float()
        if behav_enc is not None:
            with torch.no_grad():
                bh_u = behav_enc.encode_pure(raw_u.reshape(-1, 128), cat.reshape(-1)).view(B, W, -1) * ok_g[..., None].float()
        else:
            bh_u = raw_u

        cos_r = torch.bmm(raw_u, raw_u.transpose(1, 2))
        cos_b = torch.bmm(bh_u, bh_u.transpose(1, 2))
        same_c = (cat[:, :, None] == cat[:, None, :]).float()
        f1, f2 = ctx[..., 4], ctx[..., 5]
        same_f2 = ((f2[:, :, None] - f2[:, None, :]).abs() < 1e-5).float() * (f2[:, :, None] > 1e-5).float()
        same_f1 = ((f1[:, :, None] - f1[:, None, :]).abs() < 1e-5).float() * same_c
        dup85 = (cos_r > 0.85).float(); dup92 = (cos_r > 0.92).float()
        pgap = (prior[:, :, None] - prior[:, None, :]).clamp(-5.0, 5.0) / 5.0
        hf = self.has_ff[row_t].to(dev, non_blocking=True)
        hh = self.has_fh[row_t].to(dev, non_blocking=True)
        z0 = torch.zeros_like(cos_r)
        edges_full = torch.stack([cos_r, cos_b, same_c, same_f2, same_f1, dup85, dup92, pgap,
                                  hf[:, :, None].expand(B, W, W), hf[:, None, :].expand(B, W, W),
                                  hh[:, :, None].expand(B, W, W), hh[:, None, :].expand(B, W, W)], dim=-1)
        edges_null = torch.stack([cos_r, cos_b, same_c, same_f2, same_f1, dup85, dup92, pgap, z0, z0, z0, z0], dim=-1)
        out = dict(mask=mask, row=row_t, prior=prior, seq_f=seq_f, seq_c=seq_c, lgv3=lgv3, ctx=ctx,
                   cat=cat, is_fr=is_fr, has_ff=hf, edges_full=edges_full, edges_null=edges_null)
        if self.y is not None:
            out["target"] = self.y[row_t].to(dev, non_blocking=True) * mask.float()
        if self.scroll_off is not None:
            out["scroll_off"] = self.scroll_off[row_t].to(dev, non_blocking=True) * mask.float()
        return out


@torch.no_grad()
def predict_tg(model: TransGraphNetV23, store: TransGraphSplitV23, feed_ids: np.ndarray,
               dev: torch.device, behav_enc=None, max_cand: int = 24576) -> np.ndarray:
    model.eval()
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    out = np.zeros(store.n_cand, dtype=np.float32)
    for bf in plan_bucket_batches(store.m.astype(np.int32), feed_ids, max_candidates=max_cand, max_feeds=256, shuffle=False):
        b = store.gather(bf, dev, behav_enc=behav_enc)
        with torch.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
            d = model(b["seq_f"], b["seq_c"], b["lgv3"], b["ctx"], b["cat"], b["mask"], b["edges_full"], b["edges_null"])
        m_np = b["mask"].cpu().numpy()
        out[b["row"].numpy()[m_np]] = d.float().cpu().numpy()[m_np]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tg-dir", type=Path, required=True)
    ap.add_argument("--tg-v2-dir", type=Path, default=None, help="Optional TransGraph-v2 dir (lgv4_64 + seq_active_v2.npz + 4d shards + clean_prior!)")
    ap.add_argument("--nn-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--f32-dir", type=Path, required=True)
    ap.add_argument("--behav-ckpt", type=Path, default=None)
    ap.add_argument("--prior-292k", type=Path, default=None)
    ap.add_argument("--prior-val", type=Path, default=None)
    ap.add_argument("--prior-test", type=Path, default=None)
    ap.add_argument("--scroll-npz", type=Path, default=None)
    ap.add_argument("--scroll-pos", type=Path, default=None)
    ap.add_argument("--scroll-alpha", type=float, default=0.85)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--d-seq", type=int, default=128)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--fr-reg", type=float, default=0.05)
    ap.add_argument("--seeds", type=str, default="801,802,803")
    ap.add_argument("--max-cand", type=int, default=24576)
    ap.add_argument("--max-feeds", type=int, default=192)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    behav_enc = None
    if a.behav_ckpt is not None and a.behav_ckpt.exists():
        from tools.v060.train_collab_item2vec_gpu import BehavioralContentEncoder
        ck = torch.load(a.behav_ckpt, map_location="cpu", weights_only=False)
        behav_enc = BehavioralContentEncoder(d_hid=int(ck["d_hid"]), d_out=int(ck["d_out"]), use_id=False).to(dev)
        behav_enc.load_state_dict(ck["pure_state"], strict=False)
        behav_enc.eval()
        for p in behav_enc.parameters(): p.requires_grad_(False)
        print("[TGv2.3] Loaded BehavMetric pure encoder on GPU!", flush=True)

    def load_emb_mm(sp: str):
        meta = json.loads((a.data_dir / sp / "item_embeddings/data.meta").read_text())
        return np.memmap(a.data_dir / sp / "item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))

    # Calibrate train_292k prior temperature strictly on tr_feeds so dQ/dT == 0 (eliminates +0.23*prior temperature leak!)
    m_tr = np.load(a.tg_dir / "train_292k_m.npy")
    y_tr = np.load(a.tg_dir / "train_292k_y.npy")
    use_v2 = (a.tg_v2_dir is not None)
    tg_src = a.tg_v2_dir if use_v2 else a.tg_dir
    ws_tr = np.load(tg_src / ("train_292k_win_shard_4d.npy" if use_v2 else "train_292k_win_shard.npy"))
    default_tr_pr = tg_src / ("train_292k_clean_prior.npy" if use_v2 else "train_292k_l6m6_prior.npy")
    tr_pr_raw = (np.load(a.prior_292k) if a.prior_292k else np.load(default_tr_pr)).astype(np.float64)
    tr_scroll = None
    if a.scroll_npz is not None and a.scroll_pos is not None:
        beta_mle = np.asarray(np.load(a.scroll_npz)["beta_mle"], dtype=np.float32)
        pos292 = np.clip(np.load(a.scroll_pos).astype(np.int32), 0, len(beta_mle) - 1)
        tr_scroll = (a.scroll_alpha * beta_mle[pos292]).astype(np.float32)
        print(f"[TGv2.4 SCROLL-MLE] alpha={a.scroll_alpha} pos0={a.scroll_alpha*beta_mle[0]:+.4f} mean={tr_scroll.mean():+.4f}", flush=True)

    co292 = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]
    cal_f = np.flatnonzero((ws_tr >= 0) & ((ws_tr % 6) != 0))[:25000]
    cal_r = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in cal_f])
    cal_m = m_tr[cal_f].astype(np.int32); cal_y = y_tr[cal_r]; cal_p = tr_pr_raw[cal_r]
    cal_sc = tr_scroll[cal_r].astype(np.float64) if tr_scroll is not None else 0.0
    best_T = min((0.85, 0.90, 0.95, 1.0, 1.05, 1.12, 1.18, 1.25, 1.32, 1.40), key=lambda T: float(qsm_loss_np(T * cal_p + cal_sc, cal_y, cal_m, cal_m > 0)))
    print(f"[TGv2.3] Calibrated tr292k prior temperature T_opt={best_T:.2f} (eliminates prior-scale leak!)", flush=True)
    tr_pr = (tr_pr_raw * best_T).astype(np.float32)
    del tr_pr_raw, cal_r, cal_p
    lg_sfx = "lgv4_64.npy" if use_v2 else "lgv3_48.npy"
    seq_sfx = "seq_active_v2.npz" if use_v2 else "seq_active.npz"
    tr_lg50 = augment_lgv3_with_lag_flags(np.load(tg_src / f"train_292k_{lg_sfx}"), tg_src / f"train_292k_{seq_sfx}", len(y_tr))
    if (a.tg_dir / "train_292k_eidx_compact.npy").exists():
        tr_eidx = np.load(a.tg_dir / "train_292k_eidx_compact.npy")
        tr_emb = np.load(a.tg_dir / "train_292k_emb_compact.npy", mmap_mode="r")
    else:
        tr_eidx = np.load(a.tg_dir / "train_292k_eidx.npy")
        tr_emb = load_emb_mm("train")
    tr_st = TransGraphSplitV23(
        "tr292k", m_tr, y_tr, tr_pr, tr_lg50, tg_src / f"train_292k_{seq_sfx}",
        np.load(a.tg_dir / "train_292k_f1.npy"), np.load(a.tg_dir / "train_292k_f2.npy"),
        np.load(a.tg_dir / "train_292k_f3.npy"), np.load(a.tg_dir / "train_292k_f4.npy"),
        np.load(a.tg_dir / "train_292k_f5.npy"), np.load(a.tg_dir / "train_292k_cat.npy"),
        np.load(a.tg_dir / "train_292k_stic.npy"), tr_eidx, tr_emb, scroll_off=tr_scroll,
    )

    def build_vt(sp: str, pr_override: Path | None):
        sd = a.nn_dir / sp
        m_sp = np.load(sd / "m.npy")
        n_c = int(m_sp.sum())
        lg50 = augment_lgv3_with_lag_flags(np.load(tg_src / f"{sp}_{lg_sfx}"), tg_src / f"{sp}_{seq_sfx}", n_c)
        pr_def = tg_src / f"{sp}_clean_prior.npy" if use_v2 else a.tg_dir / f"{sp}_sharp_prior.npy"
        pr = np.load(pr_override) if pr_override else np.load(pr_def)
        return TransGraphSplitV23(
            sp, m_sp, np.load(sd / "target.npy") if (sd / "target.npy").exists() else None,
            pr, lg50, tg_src / f"{sp}_{seq_sfx}",
            np.load(a.f32_dir / f"{sp}_f1.npy"), np.load(a.f32_dir / f"{sp}_f2.npy"),
            np.load(a.f32_dir / f"{sp}_f3.npy"), np.load(a.f32_dir / f"{sp}_f4.npy"),
            np.load(a.f32_dir / f"{sp}_f5.npy"), np.load(sd / "category_id.npy"),
            np.load(sd / "st_ic.npy"), np.load(sd / "item_id__embedding_idx.npy"),
            load_emb_mm(sp), lg_rms=tr_st.lg_rms, sf_rms=tr_st.sf_rms,
        )

    val_st = build_vt("val", a.prior_val)
    test_st = build_vt("test", a.prior_test)

    valid_ws = ws_tr >= 0
    ho_feeds = np.flatnonzero(valid_ws & ((ws_tr % 6) == 0))
    tr_feeds = np.flatnonzero(valid_ws & ((ws_tr % 6) != 0))
    all_val_f = np.arange(val_st.n_feeds, dtype=np.int64)
    all_test_f = np.arange(test_st.n_feeds, dtype=np.int64)
    _, _, late_v = val_splits(str(a.nn_dir))

    ho_m = tr_st.m[ho_feeds].astype(np.int32)
    ho_rows = np.concatenate([np.arange(tr_st.co[f], tr_st.co[f + 1], dtype=np.int64) for f in ho_feeds])
    ho_y = y_tr[ho_rows].astype(np.int8)
    ho_pr = tr_st.prior.numpy()[ho_rows].astype(np.float64)
    ho_sc = tr_scroll[ho_rows].astype(np.float64) if tr_scroll is not None else 0.0
    ho_nd0 = ndcg_by_group(ho_y, ho_pr + ho_sc, ho_m, (None,))["ndcg"].mean()
    ho_q0 = float(qsm_loss_np(ho_pr + ho_sc, ho_y, ho_m, ho_m > 0))
    val_pr = val_st.prior.numpy().astype(np.float64)
    val_y = val_st.y.numpy().astype(np.int8)
    val_m = val_st.m.astype(np.int32)
    v_nd0 = ndcg_by_group(val_y, val_pr, val_m, (None,))["ndcg"].mean()
    v_q0 = float(qsm_loss_np(val_pr, val_y, val_m, val_m > 0))
    print(f"[TGv2.3 READY] tr={len(tr_feeds):,} ho={len(ho_feeds):,} (ND0={ho_nd0:.5f} Q0={ho_q0:.5f}) | VAL(ND0={v_nd0:.5f} Q0={v_q0:.5f})", flush=True)

    # Exact 1/IDCG(P_f) lookup table for NDCG-matched weighting!
    idcg_inv = torch.zeros(65, dtype=torch.float32, device=dev)
    acc = 0.0
    for kp in range(1, 65):
        acc += 1.0 / math.log2(kp + 1.0)
        idcg_inv[kp] = 1.0 / acc

    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    val_ens = np.zeros(val_st.n_cand, dtype=np.float64)
    test_ens = np.zeros(test_st.n_cand, dtype=np.float64)
    ho_ens = np.zeros(len(ho_rows), dtype=np.float64)

    use_bf16 = (dev.type == "cuda" and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_amp = (dev.type == "cuda")

    for sd in seeds:
        ts_s = time.time()
        torch.manual_seed(sd); rng = np.random.default_rng(sd)
        scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))
        model = TransGraphNetV23(n_ctx=16, n_sum=int(tr_lg50.shape[1]), d_seq=a.d_seq, d_model=a.d_model, n_set_layers=a.n_layers, n_heads=a.n_heads).to(dev)
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.99))
        decay, no_decay = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad: continue
            if p.ndim < 2 or "tabm_" in n or "norm" in n or "emb" in n or "freqs" in n:
                no_decay.append(p)
            else:
                decay.append(p)
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0.0}], lr=a.lr, fused=(dev.type == "cuda"))
        batches_ep = plan_bucket_batches(tr_st.m.astype(np.int32), tr_feeds, max_candidates=a.max_cand, max_feeds=a.max_feeds, shuffle=True, rng=rng)
        tot_steps = len(batches_ep) * a.epochs
        warm = min(300, tot_steps // 10)
        step = 0; best_ho_q = 1e9; best_state = None
        print(f"\n=== Seed {sd} | params={sum(p.numel() for p in model.parameters()):,} steps/ep={len(batches_ep)} ===", flush=True)

        for ep in range(1, a.epochs + 1):
            model.train()
            plan = plan_bucket_batches(tr_st.m.astype(np.int32), tr_feeds, max_candidates=a.max_cand, max_feeds=a.max_feeds, shuffle=True, rng=rng)
            for bf in plan:
                step += 1
                wf = min(1.0, step / max(1, warm))
                cf = 0.5 * (1.0 + math.cos(math.pi * min(step, tot_steps) / tot_steps))
                for g in opt.param_groups: g["lr"] = a.lr * wf * cf
                b = tr_st.gather(bf, dev, behav_enc=behav_enc)
                with torch.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
                    dk = model(b["seq_f"], b["seq_c"], b["lgv3"], b["ctx"], b["cat"], b["mask"], b["edges_full"], b["edges_null"], return_members=True)
                p_scale = torch.empty((b["prior"].shape[0], 1, 1), device=dev).uniform_(0.90, 1.10)
                sb_t = b["scroll_off"][..., None] if "scroll_off" in b else 0.0
                logits_k = (b["prior"][..., None] * p_scale + sb_t + dk).float()
                mask = b["mask"]; tgt = b["target"]
                pos_cnt = tgt.sum(1).long().clamp(0, 64)
                w_idcg = idcg_inv[pos_cnt].unsqueeze(1)
                K = logits_k.shape[-1]
                loss_q = 0.0
                for k in range(K):
                    lp = F.log_softmax(logits_k[..., k].masked_fill(~mask, PADDING_LOGIT), dim=1)
                    loss_q = loss_q + (-(w_idcg * tgt * lp).sum() / float(a.max_feeds))
                loss = loss_q / float(K)
                # Anchor delta mean & penalize inactive propagation strongly (prevents -0.488 shift drift & ~active prior leak!)
                dm = dk.float().mean(-1)
                act_m = ((b["has_ff"] > 0.5) | (b["lgv3"].abs().sum(-1) > 1e-6)) & mask
                inact_m = (~act_m) & mask
                if inact_m.any():
                    loss = loss + 0.08 * (dm[inact_m] ** 2).mean()
                if act_m.any():
                    loss = loss + 1e-3 * (dm[act_m].mean() ** 2)
                # One-sided freshness guard on has_fut rows (prevents artificial fresh boost!)
                if a.fr_reg > 0.0:
                    m_fr = (b["has_ff"] > 0.5) & (b["is_fr"] > 0.5) & mask
                    m_wm = (b["has_ff"] > 0.5) & (b["is_fr"] < 0.5) & mask
                    if m_fr.any() and m_wm.any():
                        loss = loss + a.fr_reg * F.relu(dm[m_fr].mean() - dm[m_wm].mean()).pow(2)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                if step >= len(batches_ep) // 2:
                    ema.update_parameters(model)

            eval_m = ema.module if step >= len(batches_ep) // 2 else model
            d_ho = predict_tg(eval_m, tr_st, ho_feeds, dev, behav_enc=behav_enc, max_cand=a.max_cand)[ho_rows]
            ho_nd = ndcg_by_group(ho_y, ho_pr + ho_sc + d_ho, ho_m, (None,))["ndcg"].mean()
            ho_q = float(qsm_loss_np(ho_pr + ho_sc + d_ho, ho_y, ho_m, ho_m > 0))
            d_v = predict_tg(eval_m, val_st, all_val_f, dev, behav_enc=behav_enc, max_cand=a.max_cand)
            v_nd = ndcg_by_group(val_y, val_pr + d_v, val_m, (None,))["ndcg"].mean()
            v_q = float(qsm_loss_np(val_pr + d_v, val_y, val_m, val_m > 0))
            hf_v = val_st.has_ff.numpy() > 0.5; fr_v = val_st.is_fr.numpy() > 0.5
            fr_gap = float(d_v[hf_v & fr_v].mean() - d_v[hf_v & (~fr_v)].mean())
            print(f"  [sd={sd} ep={ep}/{a.epochs} {time.time()-ts_s:.0f}s] CLONE: ND={ho_nd:.5f} ({ho_nd-ho_nd0:+.5f}) Q={ho_q:.5f} ({ho_q-ho_q0:+.5f}) | "
                  f"VAL: ND={v_nd:.5f} ({v_nd-v_nd0:+.5f}) Q={v_q:.5f} ({v_q-v_q0:+.5f}) | fr_gap={fr_gap:+.4f}", flush=True)
            if ho_q < best_ho_q:
                best_ho_q = ho_q
                best_state = {k: v.detach().cpu().clone() for k, v in eval_m.state_dict().items()}

        model.load_state_dict(best_state)
        torch.save({"state": best_state, "seed": sd, "best_ho_q": best_ho_q, "lg_rms": tr_st.lg_rms, "sf_rms": tr_st.sf_rms}, a.out / f"tgv23_sd{sd}.pt")
        ho_ens += predict_tg(model, tr_st, ho_feeds, dev, behav_enc=behav_enc, max_cand=a.max_cand)[ho_rows] / len(seeds)
        val_ens += predict_tg(model, val_st, all_val_f, dev, behav_enc=behav_enc, max_cand=a.max_cand) / len(seeds)
        test_ens += predict_tg(model, test_st, all_test_f, dev, behav_enc=behav_enc, max_cand=a.max_cand) / len(seeds)

    np.save(a.out / "clone48k_tgv2.npy", ho_ens.astype(np.float32))
    np.save(a.out / "val_tgv2.npy", val_ens.astype(np.float32))
    np.save(a.out / "test_tgv2.npy", test_ens.astype(np.float32))
    print(f"\n[DONE TransGraph-Net v2.3 GPU ({len(seeds)} seeds) in {(time.time()-t0)/60:.1f}m! "
          f"CLONE dQ={qsm_loss_np(ho_pr+ho_ens,ho_y,ho_m,ho_m>0)-ho_q0:+.5f} VAL dQ={qsm_loss_np(val_pr+val_ens,val_y,val_m,val_m>0)-v_q0:+.5f} "
          f"par={100*test_ens.std()/max(val_ens.std(),1e-8):.1f}%]", flush=True)


if __name__ == "__main__":
    main()
