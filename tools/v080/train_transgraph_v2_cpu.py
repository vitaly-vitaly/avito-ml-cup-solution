#!/usr/bin/env python3
"""v080 ENGINE 1 (v2.1 — Active-RMS Standardized + Periodic Stem + Exact Equal-Feed Loss!):
CPU-Optimized `TransGraph-Net v2.1` — End-to-End Listwise Event-Sequence + Within-Feed Edge-Biased
Set-Propagation Transductive Transformer (100% Zero Val Labels!).

Critical v2.1 Breakthrough Fixes (diagnosed from v2.0 Epoch 1):
  1. ZERO-PRESERVING ACTIVE-RMS STANDARDIZATION on ALL 56 cols of `sum56` (`lgv3_48 + crowd8`) AND ALL 16 cols
     of `seq_f`! Raw `lgv3`/`seq_f` had 425x-1280x scale imbalance (`dt=31.2` vs `df5=0.0039`!), blinding neural nets
     to `df5=1/62`! Dividing by active-row RMS (after `signed_log1p` for heavy tails, ZERO mean shift!) brings
     every feature to unit scale while keeping `0.0 -> 0.0` identically (100.000% exact counterfactual null-invariance!).
  2. Learnable Periodic/Fourier Basis (`sin/cos`) on `sum56` so neural net resolves sharp `f5=0 -> 1/62` knots!
  3. Exact Equal-Weight-Per-Feed QSM loss (`sum_feeds / max_feeds=64.0`) + live `dQ_vs_prior` step logging!
  4. One-sided Freshness-Excess Regularizer (`relu(mean_fr - mean_wm)^2`) preventing `v070`'s `dfr=+16.8%` bug!
  5. Logs CLONE-48K + zero-shot VAL + blend with `wcp0` every epoch!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "12"
os.environ["OPENBLAS_NUM_THREADS"] = "12"
os.environ["MKL_NUM_THREADS"] = "12"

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
from torch import Tensor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
COMP = ROOT / "data/competition"
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
SCR60 = ROOT / "scratch/gpu_v060"
SCR70 = ROOT / "scratch/v070_assets"
TG = SCR70 / "transgraph_v1"
CROWD = SCR70 / "crowd_f15_v1"
OUT_BASE = ROOT / "scratch/v080"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import PADDING_LOGIT, plan_bucket_batches


def _safe_unit(x: Tensor, eps: float = 1e-6) -> Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


class FactoredEdgeSetBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, n_static_edges: int = 7, dropout: float = 0.10):
        super().__init__()
        self.nh = n_heads
        self.dh = d // n_heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.gate = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.static_edge_mlp = nn.Sequential(nn.Linear(n_static_edges, n_heads * 2), nn.GELU(), nn.Linear(n_heads * 2, n_heads))
        nn.init.zeros_(self.static_edge_mlp[2].weight)
        nn.init.zeros_(self.static_edge_mlp[2].bias)
        self.act_src = nn.Linear(3, n_heads, bias=False)
        self.act_dst = nn.Linear(3, n_heads, bias=False)
        nn.init.zeros_(self.act_src.weight)
        nn.init.zeros_(self.act_dst.weight)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d)
        h = ((int(d * 2.0 * 2 / 3) + 15) // 16) * 16
        self.w12 = nn.Linear(d, 2 * h)
        self.w3 = nn.Linear(h, d)

    def precompute_static_bias(self, static_edges: Tensor, mask: Tensor) -> Tensor:
        eb = self.static_edge_mlp(static_edges).permute(0, 3, 1, 2)
        return eb.masked_fill(~mask[:, None, None, :], -1e4)

    def forward(self, x: Tensor, static_bias: Tensor, act_flags: Tensor | None = None) -> Tensor:
        B, M, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, M, self.nh, self.dh).transpose(1, 2)
        k = k.view(B, M, self.nh, self.dh).transpose(1, 2)
        v = v.view(B, M, self.nh, self.dh).transpose(1, 2)
        bias = static_bias
        if act_flags is not None:
            bs = self.act_src(act_flags).permute(0, 2, 1)[:, :, :, None]
            bd = self.act_dst(act_flags).permute(0, 2, 1)[:, :, None, :]
            bias = bias + bs + bd
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=self.drop.p if self.training else 0.0)
        y = y * torch.sigmoid(self.gate(h)).view(B, M, self.nh, self.dh).transpose(1, 2)
        x = x + self.drop(self.out(y.transpose(1, 2).reshape(B, M, D)))
        a, b = self.w12(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.drop(self.w3(self.drop(F.silu(a) * b)))
        return x


class FastEventTimelineEncoder(nn.Module):
    def __init__(self, d_seq: int = 48, n_heads: int = 4, n_layers: int = 2, dropout: float = 0.10):
        super().__init__()
        self.in_num = nn.Sequential(nn.Linear(16, d_seq), nn.LayerNorm(d_seq), nn.GELU(), nn.Linear(d_seq, d_seq))
        self.kind_emb = nn.Embedding(5, d_seq)
        self.et_emb = nn.Embedding(12, d_seq)
        self.es_emb = nn.Embedding(32, d_seq)
        self.cls_tok = nn.Parameter(torch.randn(1, 1, d_seq) * 0.02)
        self.in_norm = nn.LayerNorm(d_seq)
        layer = nn.TransformerEncoderLayer(
            d_model=d_seq, nhead=n_heads, dim_feedforward=d_seq * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_seq)
        self.pool_q = nn.Linear(d_seq, 2)

    def forward(self, seq_f: Tensor, seq_c: Tensor) -> Tensor:
        N = seq_f.shape[0]
        kind = seq_c[..., 0].long().clamp(0, 4)
        et = seq_c[..., 1].long().clamp(0, 11)
        es = seq_c[..., 2].long().clamp(0, 31)
        valid = kind > 0
        x = self.in_num(seq_f) + self.kind_emb(kind) + self.et_emb(et) + self.es_emb(es)
        cls = self.cls_tok.expand(N, 1, -1)
        seq = self.in_norm(torch.cat([cls, x], dim=1))
        key_pad = torch.cat([torch.zeros(N, 1, dtype=torch.bool, device=seq.device), ~valid], dim=1)
        h = self.out_norm(self.enc(seq, src_key_padding_mask=key_pad))
        w = self.pool_q(h[:, 1:]).masked_fill(~valid[..., None], -1e4)
        a = torch.softmax(w, dim=1)
        p = torch.einsum("nlk,nld->nkd", a, h[:, 1:])
        return torch.cat([h[:, 0], p[:, 0], p[:, 1]], dim=-1)


class TransGraphNetV21(nn.Module):
    """Active-RMS Standardized + Periodic-Stem Counterfactual Sequence-to-Set Transductive Transformer."""

    def __init__(self, n_ctx: int = 16, n_sum: int = 56, d_seq: int = 48, d_model: int = 96,
                 n_set_layers: int = 2, n_heads: int = 4, dropout: float = 0.10):
        super().__init__()
        self.d_seq = d_seq
        self.d_model = d_model
        self.event_enc = FastEventTimelineEncoder(d_seq=d_seq, n_heads=4, n_layers=2, dropout=dropout)
        self.seq_proj = nn.Linear(3 * d_seq, d_model)
        # Periodic (Fourier) + Linear stem on Active-RMS standardized sum56 (zero-preserving: sin(0)=0, cos(0)-1=0!)
        self.per_freq = nn.Parameter(torch.randn(n_sum, 3) * 0.5)
        self.sum_mlp = nn.Sequential(
            nn.Linear(n_sum + n_sum * 6, d_model * 2), nn.LayerNorm(d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model)
        )
        self.ctx_mlp = nn.Sequential(nn.Linear(n_ctx, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.cat_emb = nn.Embedding(56, d_model)
        self.in_norm = nn.LayerNorm(d_model)
        # CRITICAL: dropout=0.0 on shared twin branches (x_full vs x_null)!
        # Unpaired dropout between x_full and x_null injects massive random noise on the 85% inactive rows,
        # forcing SGD to crush all weights toward zero! Keep dropout ONLY in event_enc (active rows only).
        self.set_blocks = nn.ModuleList(
            FactoredEdgeSetBlock(d_model, n_heads=n_heads, n_static_edges=7, dropout=0.0)
            for _ in range(n_set_layers)
        )
        self.k_tabm = 8
        self.head_norm = nn.LayerNorm(d_model)
        self.tabm_dr = nn.Parameter(torch.empty(self.k_tabm, d_model).normal_(0.0, 0.2))
        self.tabm_fc1 = nn.Linear(d_model, d_model)
        self.tabm_ds = nn.Parameter(torch.empty(self.k_tabm, d_model).normal_(0.0, 0.2))
        self.tabm_out = nn.Parameter(torch.empty(self.k_tabm, d_model).normal_(0.0, 0.03))
        self.tabm_bias = nn.Parameter(torch.zeros(self.k_tabm))
        self.sum_wide = nn.Linear(n_sum, 1, bias=False)
        nn.init.zeros_(self.sum_wide.weight)

    def _encode_sum(self, s: Tensor) -> Tensor:
        # Zero-preserving periodic features: sin(w*s) and cos(w*s)-1 are BOTH identically 0 when s==0!
        ang = s[..., None] * self.per_freq[None, None, :, :]
        per = torch.cat([torch.sin(ang), torch.cos(ang) - 1.0], dim=-1).flatten(-2)
        return self.sum_mlp(torch.cat([s, per], dim=-1))

    def _head(self, x: Tensor, sum_in: Tensor) -> Tensor:
        hn = self.head_norm(x)
        z = hn[:, :, None, :] * (1.0 + self.tabm_dr[None, None, :, :])
        z = F.gelu(self.tabm_fc1(z))
        z = z * (1.0 + self.tabm_ds[None, None, :, :])
        logits_k = (z * self.tabm_out[None, None, :, :]).sum(-1) + self.tabm_bias[None, None, :]
        return logits_k + self.sum_wide(sum_in)

    def forward(self, seq_f: Tensor, seq_c: Tensor, sum_in: Tensor, ctx: Tensor, cat: Tensor,
                mask: Tensor, static_edges: Tensor, act_flags: Tensor, return_members: bool = False) -> Tensor:
        B, M = mask.shape
        active = seq_c[..., 0].any(dim=-1) & mask
        seq_h = torch.zeros((B, M, 3 * self.d_seq), device=ctx.device, dtype=ctx.dtype)
        if active.any():
            seq_h[active] = self.event_enc(seq_f[active].float(), seq_c[active]).to(ctx.dtype)

        base_in = self.ctx_mlp(ctx) + self.cat_emb(cat.clamp(0, 55))
        z_seq = torch.zeros_like(seq_h)
        z_sum = torch.zeros_like(sum_in)
        x_full = self.in_norm(base_in + self.seq_proj(seq_h) + self._encode_sum(sum_in))
        x_null = self.in_norm(base_in + self.seq_proj(z_seq) + self._encode_sum(z_sum))

        for blk in self.set_blocks:
            sb = blk.precompute_static_bias(static_edges, mask)
            x_full = blk(x_full, sb, act_flags)
            x_null = blk(x_null, sb, None)

        delta_k = self._head(x_full, sum_in) - self._head(x_null, z_sum)
        if return_members:
            return delta_k
        return delta_k.mean(dim=-1)


def fit_zero_preserving_scales(s56_tr: np.ndarray, seq_f_tr: np.ndarray, seq_c_tr: np.ndarray, ctx_tr: np.ndarray) -> dict:
    """Compute exact zero-preserving active-RMS scales on train_292k (0.0 stays IDENTICALLY 0.0!)."""
    # sum56: strided sample for speed
    sub = s56_tr[::max(1, len(s56_tr) // 1_500_000)].astype(np.float64)
    s56_log = np.abs(sub).max(axis=0) > 4.0
    sub_t = np.where(s56_log[None, :], np.sign(sub) * np.log1p(np.abs(sub)), sub)
    s56_rms = np.ones(sub.shape[1], dtype=np.float32)
    for j in range(sub.shape[1]):
        nz = np.abs(sub_t[:, j]) > 1e-9
        if nz.sum() >= 50:
            s56_rms[j] = max(float(np.sqrt((sub_t[nz, j] ** 2).mean())), 1e-4)

    # seq_f: valid events only
    sub_sf = seq_f_tr[::max(1, len(seq_f_tr) // 400_000)].astype(np.float64)
    sub_sc = seq_c_tr[::max(1, len(seq_c_tr) // 400_000)]
    vld = sub_sc[..., 0] > 0
    sf_v = sub_sf[vld]
    sf_log = np.abs(sf_v).max(axis=0) > 4.0
    sf_vt = np.where(sf_log[None, :], np.sign(sf_v) * np.log1p(np.abs(sf_v)), sf_v)
    sf_rms = np.maximum(np.sqrt((sf_vt ** 2).mean(axis=0)), 1e-4).astype(np.float32)

    # ctx: standard mean/std
    sub_c = ctx_tr[::max(1, len(ctx_tr) // 1_000_000)].astype(np.float64)
    ctx_mu = sub_c.mean(axis=0).astype(np.float32)
    ctx_sd = np.maximum(sub_c.std(axis=0), 1e-4).astype(np.float32)
    print(f"  [Active-RMS] s56_rms min={s56_rms.min():.4f} max={s56_rms.max():.3f} | sf_rms min={sf_rms.min():.4f} max={sf_rms.max():.3f}", flush=True)
    return dict(s56_log=s56_log, s56_rms=s56_rms, sf_log=sf_log, sf_rms=sf_rms, ctx_mu=ctx_mu, ctx_sd=ctx_sd)


class TGStoreV21:
    def __init__(self, name: str, m: np.ndarray, y: np.ndarray | None, prior: np.ndarray,
                 lgv3: np.ndarray, crowd8: np.ndarray, seq_npz: Path,
                 f1: np.ndarray, f2: np.ndarray, f3: np.ndarray, f4: np.ndarray, f5: np.ndarray,
                 cat: np.ndarray, st_ic: np.ndarray, eidx: np.ndarray, item_emb_i8: np.ndarray,
                 scales: dict | None = None):
        self.name = name
        self.m = m.astype(np.int64)
        self.co = np.r_[0, np.cumsum(self.m, dtype=np.int64)]
        self.n_feeds = len(self.m)
        self.n_cand = int(self.co[-1])
        self.y = torch.from_numpy(y.astype(np.float32)) if y is not None else None
        self.prior = torch.from_numpy(prior.astype(np.float32))
        self.is_fr = torch.from_numpy((st_ic == 0))
        self.cat = torch.from_numpy(cat.astype(np.int64))
        self.eidx = torch.from_numpy(eidx.astype(np.int64))
        self.item_emb_i8 = item_emb_i8
        self.f1 = torch.from_numpy(f1.astype(np.float32))
        self.f2 = torch.from_numpy(f2.astype(np.float32))

        s56 = np.hstack([
            np.clip(np.nan_to_num(lgv3.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), -30.0, 30.0),
            np.clip(np.nan_to_num(crowd8.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0),
        ]).astype(np.float32)
        self.act_raw = np.column_stack([s56[:, 44] > 0.5, s56[:, 45] > 0.5, s56[:, 55] > 0.5]).astype(np.float32)

        st = self.co[:-1]
        def _fz(arr: np.ndarray) -> np.ndarray:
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
        ctx = np.nan_to_num(ctx, nan=0.0, posinf=0.0, neginf=0.0)

        z = np.load(seq_npz)
        act_rows = z["active_rows"].astype(np.int64)
        sf_raw = np.nan_to_num(z["seq_f"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        sc_raw = z["seq_c"]

        if scales is None:
            scales = fit_zero_preserving_scales(s56, sf_raw, sc_raw, ctx)
        self.scales = scales

        # Apply ZERO-PRESERVING Active-RMS standardization in chunks!
        s56_log, s56_rms = scales["s56_log"], scales["s56_rms"]
        for s in range(0, len(s56), 2_000_000):
            e = min(s + 2_000_000, len(s56))
            b = s56[s:e]
            for j in np.flatnonzero(s56_log):
                b[:, j] = np.sign(b[:, j]) * np.log1p(np.abs(b[:, j]))
            b /= s56_rms[None, :]
            np.clip(b, -8.0, 8.0, out=b)
        self.sum56 = torch.from_numpy(s56)
        self.act_flags_all = torch.from_numpy(self.act_raw)

        ctx = np.clip((ctx - scales["ctx_mu"][None, :]) / scales["ctx_sd"][None, :], -6.0, 6.0).astype(np.float32)
        self.ctx = torch.from_numpy(ctx)

        sf_log, sf_rms = scales["sf_log"], scales["sf_rms"]
        for j in np.flatnonzero(sf_log):
            sf_raw[..., j] = np.sign(sf_raw[..., j]) * np.log1p(np.abs(sf_raw[..., j]))
        sf_raw /= sf_rms[None, None, :]
        np.clip(sf_raw, -8.0, 8.0, out=sf_raw)
        # Ensure padded sequence events stay identically 0.0!
        sf_raw *= (sc_raw[..., 0:1] > 0).astype(np.float32)

        self.row_to_act = np.zeros(self.n_cand, dtype=np.int32)
        self.row_to_act[act_rows] = np.arange(1, len(act_rows) + 1, dtype=np.int32)
        self.row_to_act_t = torch.from_numpy(self.row_to_act)
        self.seq_f = torch.zeros((len(act_rows) + 1, 20, 16), dtype=torch.float16)
        self.seq_f[1:] = torch.from_numpy(sf_raw.astype(np.float16))
        self.seq_c = torch.zeros((len(act_rows) + 1, 20, 3), dtype=torch.int8)
        self.seq_c[1:] = torch.from_numpy(sc_raw)
        del sf_raw
        act_any = (self.row_to_act > 0) | (self.act_raw[:, 2] > 0.5)
        self.feed_has_act = np.add.reduceat(act_any.astype(np.int32), st) > 0
        print(f"  [TGv2.1:{name:6s}] feeds={self.n_feeds:,} (w/act={100*self.feed_has_act.mean():.1f}%) rows={self.n_cand:,} seq_act={len(act_rows):,}", flush=True)

    def gather(self, feed_ids: np.ndarray) -> dict[str, Tensor]:
        fids = np.asarray(feed_ids, dtype=np.int64)
        sz = self.m[fids]
        W = int(((int(sz.max()) + 15) // 16) * 16)
        slot = np.arange(W, dtype=np.int64)[None, :]
        mask_np = slot < sz[:, None]
        row_np = np.where(mask_np, self.co[fids][:, None] + slot, self.co[fids][:, None])
        row_t = torch.from_numpy(row_np)
        mask = torch.from_numpy(mask_np)

        act_idx = self.row_to_act_t[row_t]
        seq_f = self.seq_f[act_idx]
        seq_c = self.seq_c[act_idx]
        sum56 = self.sum56[row_t]
        ctx = self.ctx[row_t]
        cat = self.cat[row_t]
        prior = self.prior[row_t]
        act_flags = self.act_flags_all[row_t]
        is_fr = self.is_fr[row_t]

        ei = self.eidx[row_t]
        ok = (ei >= 0) & mask
        raw_e = torch.from_numpy(np.asarray(self.item_emb_i8[ei.clamp_min(0).numpy()], dtype=np.int8)).float()
        raw_u = _safe_unit(raw_e) * ok[..., None].float()

        cos_r = torch.bmm(raw_u, raw_u.transpose(1, 2))
        same_c = (cat[:, :, None] == cat[:, None, :]).float()
        f1 = self.f1[row_t]; f2 = self.f2[row_t]
        same_f2 = ((f2[:, :, None] - f2[:, None, :]).abs() < 1e-5).float() * (f2[:, :, None] > 1e-5).float()
        same_f1 = ((f1[:, :, None] - f1[:, None, :]).abs() < 1e-5).float() * same_c
        dup85 = (cos_r > 0.85).float()
        dup92 = (cos_r > 0.92).float()
        pgap = (prior[:, :, None] - prior[:, None, :]).clamp(-5.0, 5.0) / 5.0
        static_edges = torch.stack([cos_r, same_c, same_f2, same_f1, dup85, dup92, pgap], dim=-1)

        out = dict(mask=mask, row=row_t, prior=prior, seq_f=seq_f, seq_c=seq_c, sum56=sum56,
                   ctx=ctx, cat=cat, static_edges=static_edges, act_flags=act_flags, is_fr=is_fr)
        if self.y is not None:
            out["target"] = self.y[row_t] * mask.float()
        return out


@torch.no_grad()
def predict_tg(model: TransGraphNetV21, store: TGStoreV21, feed_ids: np.ndarray, max_cand: int = 8192) -> np.ndarray:
    model.eval()
    batches = plan_bucket_batches(store.m.astype(np.int32), feed_ids, max_candidates=max_cand, max_feeds=128, shuffle=False)
    out = np.zeros(store.n_cand, dtype=np.float32)
    for bf in batches:
        b = store.gather(bf)
        delta = model(b["seq_f"], b["seq_c"], b["sum56"], b["ctx"], b["cat"], b["mask"], b["static_edges"], b["act_flags"])
        m_np = b["mask"].numpy()
        out[b["row"].numpy()[m_np]] = delta.numpy()[m_np]
    return out


def open_emb(sp: str) -> np.ndarray:
    meta = json.loads((COMP / sp / "item_embeddings/data.meta").read_text())
    return np.memmap(COMP / sp / "item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta["shape"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="tgv21_std_s42")
    ap.add_argument("--d-seq", type=int, default=48)
    ap.add_argument("--d-model", type=int, default=96)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.8e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--max-tr-feeds", type=int, default=150000)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    out_dir = OUT_BASE / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== v080 TransGraph-Net v2.1 (Active-RMS Std + Periodic Stem) [{a.tag}] d_seq={a.d_seq} d_model={a.d_model} ep={a.epochs} th={a.threads} ===", flush=True)

    tr_emb_compact = np.load(TG / "train_292k_emb_compact.npy")
    tr_store = TGStoreV21(
        "tr292k",
        m=np.load(TG / "train_292k_m.npy"), y=np.load(TG / "train_292k_y.npy"),
        prior=np.load(TG / "train_292k_l6m6_prior.npy"),
        lgv3=np.load(TG / "train_292k_lgv3_48.npy"), crowd8=np.load(CROWD / "train_292k_crowd8.npy"),
        seq_npz=TG / "train_292k_seq_active.npz",
        f1=np.load(TG / "train_292k_f1.npy"), f2=np.load(TG / "train_292k_f2.npy"),
        f3=np.load(TG / "train_292k_f3.npy"), f4=np.load(TG / "train_292k_f4.npy"),
        f5=np.load(TG / "train_292k_f5.npy"), cat=np.load(TG / "train_292k_cat.npy"),
        st_ic=np.load(TG / "train_292k_stic.npy"), eidx=np.load(TG / "train_292k_eidx_compact.npy"),
        item_emb_i8=tr_emb_compact, scales=None,
    )
    scales = tr_store.scales
    ws = np.load(TG / "train_292k_win_shard.npy")
    pos_f = np.add.reduceat(tr_store.y.numpy().astype(np.int32), tr_store.co[:-1]) > 0
    tr_all_f = np.flatnonzero((ws >= 0) & ((ws % 6) != 0) & pos_f & tr_store.feed_has_act)
    ho_f = np.flatnonzero((ws >= 0) & ((ws % 6) == 0))
    ho_rows = np.concatenate([np.arange(tr_store.co[f], tr_store.co[f + 1], dtype=np.int64) for f in ho_f])
    ho_m = tr_store.m[ho_f].astype(np.int32)
    ho_y = tr_store.y.numpy()[ho_rows]
    ho_pr = tr_store.prior.numpy()[ho_rows].astype(np.float64)
    ho_q0 = float(qsm_loss_np(ho_pr, ho_y, ho_m, ho_m > 0))
    ho_nd0 = float(ndcg_by_group(ho_y, ho_pr, ho_m, (None,))["ndcg"].mean())
    print(f"  tr_active_pos={len(tr_all_f):,} | CLONE-48K={len(ho_f):,} base NDCG={ho_nd0:.5f} Q={ho_q0:.5f}", flush=True)

    val_store = TGStoreV21(
        "val", m=np.load(NN / "val/m.npy"), y=np.load(NN / "val/target.npy"),
        prior=np.load(TG / "val_sharp_prior.npy"),
        lgv3=np.load(TG / "val_lgv3_48.npy"), crowd8=np.load(CROWD / "val_crowd8.npy"),
        seq_npz=TG / "val_seq_active.npz",
        f1=np.load(F32 / "val_f1.npy"), f2=np.load(F32 / "val_f2.npy"),
        f3=np.load(F32 / "val_f3.npy"), f4=np.load(F32 / "val_f4.npy"),
        f5=np.load(F32 / "val_f5.npy"), cat=np.load(NN / "val/category_id.npy"),
        st_ic=np.load(NN / "val/st_ic.npy"), eidx=np.load(NN / "val/item_id__embedding_idx.npy"),
        item_emb_i8=open_emb("val"), scales=scales,
    )
    vm = val_store.m.astype(np.int32)
    vy = val_store.y.numpy()
    _, _, late_v = val_splits(str(NN))
    wcp60_v = np.load(SCR60 / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    has_v = np.abs(wcp60_v) > 1e-8
    nofut_f = (np.add.reduceat(has_v.astype(np.int32), val_store.co[:-1]) == 0)
    val_pr = val_store.prior.numpy().astype(np.float64)
    val_nd0 = float(ndcg_by_group(vy, val_pr, vm, (None,))["ndcg"].mean())
    val_q0 = float(qsm_loss_np(val_pr, vy, vm, vm > 0))
    val_nd_wcp = float(ndcg_by_group(vy, val_pr + wcp60_v, vm, (None,))["ndcg"].mean())
    val_q_wcp = float(qsm_loss_np(val_pr + wcp60_v, vy, vm, vm > 0))
    print(f"  VAL base(NO-CP): ND={val_nd0:.5f} Q={val_q0:.5f} | +wcp60 ref: ND={val_nd_wcp:.5f} ({val_nd_wcp-val_nd0:+.5f}) Q={val_q_wcp:.5f} ({val_q_wcp-val_q0:+.5f})", flush=True)

    model = TransGraphNetV21(n_ctx=16, n_sum=56, d_seq=a.d_seq, d_model=a.d_model, n_set_layers=a.n_layers, n_heads=a.n_heads, dropout=0.10)
    print(f"  Model params: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    decay_p, nodecay_p = [], []
    for n, p in model.named_parameters():
        if p.ndim <= 1 or "norm" in n or "emb" in n or "tabm_" in n or "bias" in n or "per_freq" in n:
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW([
        {"params": decay_p, "lr": a.lr, "weight_decay": 0.015},
        {"params": nodecay_p, "lr": a.lr, "weight_decay": 0.0},
    ])

    n_ep_feeds = min(a.max_tr_feeds, len(tr_all_f))
    sample_plan = plan_bucket_batches(tr_store.m.astype(np.int32), tr_all_f[:n_ep_feeds], 6144, 64, True, rng)
    tot_steps = len(sample_plan) * a.epochs
    warm_steps = max(50, int(0.06 * tot_steps))
    best_ho_q = 1e9; best_state = None; step = 0
    vstic = np.load(NN / "val/st_ic.npy")

    for ep in range(1, a.epochs + 1):
        ep_t0 = time.time()
        sel_f = rng.choice(tr_all_f, size=n_ep_feeds, replace=False) if len(tr_all_f) > n_ep_feeds else tr_all_f
        plan = plan_bucket_batches(tr_store.m.astype(np.int32), sel_f, 6144, 64, True, rng)
        model.train()
        dq_ema = 0.0
        for bi, bf in enumerate(plan):
            step += 1
            if step <= warm_steps:
                lr_cur = a.lr * (step / warm_steps)
            else:
                prog = min(1.0, (step - warm_steps) / max(1, tot_steps - warm_steps))
                lr_cur = a.lr * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr_cur

            b = tr_store.gather(bf)
            delta_k = model(b["seq_f"], b["seq_c"], b["sum56"], b["ctx"], b["cat"],
                            b["mask"], b["static_edges"], b["act_flags"], return_members=True)
            sc_k = b["prior"][..., None] + delta_k
            lp_k = F.log_softmax(sc_k.masked_fill(~b["mask"][..., None], PADDING_LOGIT), dim=1)
            y_m = b["target"][..., None]
            mass = y_m.sum(dim=1).clamp_min(1.0)
            ok_f = (b["target"].sum(dim=1) > 0).float()
            qsm_k = -(y_m * lp_k).sum(dim=1) / mass
            # Exact equal-weight-per-feed denominator (/ 64.0)!
            loss_qsm = (qsm_k.mean(dim=-1) * ok_f).sum() / 64.0

            # Track exact batch dQ vs prior (bucket-size invariant!)
            with torch.no_grad():
                lp0 = F.log_softmax(b["prior"].masked_fill(~b["mask"], PADDING_LOGIT), dim=1)
                q0_b = (-(b["target"] * lp0).sum(1) / b["target"].sum(1).clamp_min(1.0) * ok_f).sum() / ok_f.sum().clamp_min(1.0)
                q1_b = (qsm_k.mean(-1) * ok_f).sum() / ok_f.sum().clamp_min(1.0)
                dq_b = float((q1_b - q0_b).item())

            d_mean = delta_k.mean(dim=-1)
            is_fr = b["is_fr"] & b["mask"]
            is_act = (b["act_flags"][..., 0] > 0.5) & b["mask"]
            m_fa = is_fr & is_act; m_wa = (~is_fr) & is_act
            loss_fr = 0.04 * F.relu(d_mean[m_fa].mean() - d_mean[m_wa].mean()).pow(2) if (m_fa.any() and m_wa.any()) else 0.0
            loss_reg = 1e-4 * d_mean[b["mask"]].pow(2).mean()
            loss = loss_qsm + loss_fr + loss_reg

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()

            dq_ema = dq_b if (bi == 0 and ep == 1) else (0.97 * dq_ema + 0.03 * dq_b)
            if (bi + 1) % 300 == 0 or (bi + 1) == len(plan):
                fps = sum(len(plan[j]) for j in range(bi + 1)) / max(time.time() - ep_t0, 1e-3)
                print(f"  [ep {ep}/{a.epochs} step {bi+1:4d}/{len(plan)}] lr={lr_cur:.5f} dQ_vs_pr={dq_ema:+.5f} ({fps:.1f} f/s)", flush=True)

        ho_d = predict_tg(model, tr_store, ho_f)[ho_rows].astype(np.float64)
        ho_nd = float(ndcg_by_group(ho_y, ho_pr + ho_d, ho_m, (None,))["ndcg"].mean())
        ho_q = float(qsm_loss_np(ho_pr + ho_d, ho_y, ho_m, ho_m > 0))

        va_d = predict_tg(model, val_store, np.arange(len(vm))).astype(np.float64)
        va_nd = float(ndcg_by_group(vy, val_pr + va_d, vm, (None,))["ndcg"].mean())
        va_q = float(qsm_loss_np(val_pr + va_d, vy, vm, vm > 0))
        va_ql = float(qsm_loss_np(val_pr + va_d, vy, vm, late_v))
        # Blend check with wcp60!
        va_d_s = va_d * (wcp60_v[has_v].std() / max(va_d[has_v].std(), 1e-6))
        bl_nd = float(ndcg_by_group(vy, val_pr + 0.70 * wcp60_v + 0.30 * va_d_s, vm, (None,))["ndcg"].mean())
        bl_q = float(qsm_loss_np(val_pr + 0.70 * wcp60_v + 0.30 * va_d_s, vy, vm, vm > 0))
        va_d_nh = np.where(~has_v, va_d, 0.0)
        q_nh1 = float(qsm_loss_np(val_pr + va_d_nh, vy, vm, vm > 0))
        fr_gap = float(va_d[has_v & (vstic == 0)].mean() - va_d[has_v & (vstic > 0)].mean())

        print(f"  ==> [EP {ep}] CLONE-48K: ND={ho_nd:.5f} ({ho_nd-ho_nd0:+.5f}) Q={ho_q:.5f} ({ho_q-ho_q0:+.5f}) | "
              f"VAL: ND={va_nd:.5f} ({va_nd-val_nd0:+.5f}) Q={va_q:.5f} ({va_q-val_q0:+.5f}) Ql={va_ql:.5f} | "
              f"30%+wcp60: dND={bl_nd-val_nd_wcp:+.5f} dQ={bl_q-val_q_wcp:+.5f} | PROP_dQ={q_nh1-val_q0:+.5f} | sd_hf={va_d[has_v].std():.4f} sd_nh={va_d[~has_v].std():.4f} fr_gap={fr_gap:+.4f}", flush=True)

        if ho_q < best_ho_q:
            best_ho_q = ho_q
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({"state": best_state, "args": vars(a), "scales": scales, "ho_q": ho_q, "ho_nd": ho_nd, "va_q": va_q, "va_nd": va_nd}, out_dir / "best_clone48k.pt")
            np.save(out_dir / "clone48k_tgv2.npy", ho_d.astype(np.float32))
            np.save(out_dir / "val_tgv2.npy", va_d.astype(np.float32))

    assert best_state is not None
    model.load_state_dict(best_state)
    del tr_store, tr_emb_compact; gc.collect()
    test_store = TGStoreV21(
        "test", m=np.load(NN / "test/m.npy"), y=None, prior=np.load(TG / "test_sharp_prior.npy"),
        lgv3=np.load(TG / "test_lgv3_48.npy"), crowd8=np.load(CROWD / "test_crowd8.npy"),
        seq_npz=TG / "test_seq_active.npz",
        f1=np.load(F32 / "test_f1.npy"), f2=np.load(F32 / "test_f2.npy"),
        f3=np.load(F32 / "test_f3.npy"), f4=np.load(F32 / "test_f4.npy"),
        f5=np.load(F32 / "test_f5.npy"), cat=np.load(NN / "test/category_id.npy"),
        st_ic=np.load(NN / "test/st_ic.npy"), eidx=np.load(NN / "test/item_id__embedding_idx.npy"),
        item_emb_i8=open_emb("test"), scales=scales,
    )
    te_d = predict_tg(model, test_store, np.arange(test_store.n_feeds))
    np.save(out_dir / "test_tgv2.npy", te_d.astype(np.float32))
    va_d_best = np.load(out_dir / "val_tgv2.npy")
    has_t = np.abs(np.load(SCR60 / "clean_anchors/test_gen10_final_panel.npy")[:, 19]) > 1e-8
    tstic = np.load(NN / "test/st_ic.npy")
    t_fr_gap = float(te_d[has_t & (tstic == 0)].mean() - te_d[has_t & (tstic > 0)].mean())
    print(f"\n[DONE {a.tag}] best_CLONE_Q={best_ho_q:.5f} | parity_hf={100*te_d[has_t].std()/max(va_d_best[has_v].std(),1e-8):.1f}% "
          f"parity_nh={100*te_d[~has_t].std()/max(va_d_best[~has_v].std(),1e-8):.1f}% | test_fr_gap={t_fr_gap:+.4f} | total={(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
