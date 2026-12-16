#!/usr/bin/env python3
"""v080 STEP 6B: Full-Slate (`K=256`) Multi-Paradigm Stage-3 Reranker!

Directly fixes EVERY weakness diagnosed in `v060_FINAL` Stage-3 (`Top-64 Meta v3 + Tree Sniper v4`):
  - `K = 256` covers 99.5% of ALL candidates -> eliminates `v060`'s rank-64 cliff on `M>80` (-0.00016) & `M>150`!
  - Trains TWO complementary Full-Slate `K=256` Stage-3 paradigms strictly on unified `fold42` (`~hit_feed`, `-3.0*neg_v`):
      1. `Top256-EdgeSetTx` (CPU Neural Edge-Biased Set-Transformer with 10 pairwise edges including `cos_raw`,
         `same_cat`, `same_f2`, `same_f1`, `dup85`, `dup92`, `base_gap`, `f4_gap`, `f5_gap`, `higher_rank`
         + learned soft `H/warm/has_fut` residual gate -> prevents `1<=H<=15` & `pos_warm` overfit!)
      2. `TreeSniper_v6_K256` (Leaf-Wise LightGBM Exact-QSM + Depth-Wise XGBoost Exact-QSM + Oblivious CatBoost
         `QuerySoftMax`, ALL boosting cleanly from `init_score = base_s2 - 3.0*neg_v` and early-stopping STRICTLY
         on smooth fold `QSM`, NEVER discrete val NDCG!)
  - Evaluates EVERY model & blend strictly on unbiased witnesses (`ALL`, `PUB`, `PRV`, `LATE`, `FWD`, `M>80`, `H<=15`,
    `~FUT`, `X-COLD`, `pos_warm`, `QSM`, `Ql`, `Qlf`, `Hit@1`, `pD3`, `df5`, `dcp`, `|dfr|<=3%`)!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "12"
os.environ["OPENBLAS_NUM_THREADS"] = "12"

import argparse
import ctypes
import gc
import json
import math
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from catboost import CatBoostRanker, Pool
from torch import Tensor
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
COMP = ROOT / "data/competition"
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
SCRATCH = ROOT / "scratch/gpu_v060"
ASSETS = ROOT / "scratch/v070_assets"
OUT80 = ROOT / "scratch/v080"
FRESH = OUT80 / "freshpack"
S2_DIR = OUT80 / "stage2_anchors"
OUT = OUT80 / "stage3_k256"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import PADDING_LOGIT, plan_bucket_batches
from tools.make_sub_v043 import fc


def open_emb(sp: str, data_dir: Path = COMP) -> np.ndarray:
    meta = json.loads((data_dir / sp / "item_embeddings/data.meta").read_text())
    return np.memmap(data_dir / sp / "item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta["shape"]))


def load_qsm_cpp(m: np.ndarray, y: np.ndarray, threads: int = 12):
    lib = ctypes.CDLL(str(SCRATCH / "lib_v060_292k_ext.so"))
    c64, c32, cf, cd = ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double)
    lib.qsm_grad_hess_cpp.argtypes = [ctypes.c_int64, c32, c64, cd, cf, cd, cd, ctypes.c_int]
    lib.qsm_grad_hess_f32_cpp.argtypes = [ctypes.c_int64, c32, c64, cf, cf, cf, cf, ctypes.c_int]
    co = np.ascontiguousarray(np.r_[0, np.cumsum(m, dtype=np.int64)], dtype=np.int64)
    mc = np.ascontiguousarray(m.astype(np.int32))
    y32 = np.ascontiguousarray(y.astype(np.float32))
    g64 = np.empty(len(y32), dtype=np.float64); h64 = np.empty(len(y32), dtype=np.float64)
    g32 = np.empty(len(y32), dtype=np.float32); h32 = np.empty(len(y32), dtype=np.float32)
    nf = len(mc)

    def obj_lgb(preds, _ds):
        p64 = np.ascontiguousarray(preds, dtype=np.float64)
        lib.qsm_grad_hess_cpp(ctypes.c_int64(nf), mc.ctypes.data_as(c32), co.ctypes.data_as(c64),
                              p64.ctypes.data_as(cd), y32.ctypes.data_as(cf),
                              g64.ctypes.data_as(cd), h64.ctypes.data_as(cd), ctypes.c_int(threads))
        return g64, h64

    def obj_xgb(preds, _ds):
        p32 = np.ascontiguousarray(preds, dtype=np.float32)
        lib.qsm_grad_hess_f32_cpp(ctypes.c_int64(nf), mc.ctypes.data_as(c32), co.ctypes.data_as(c64),
                                  p32.ctypes.data_as(cf), y32.ctypes.data_as(cf),
                                  g32.ctypes.data_as(cf), h32.ctypes.data_as(cf), ctypes.c_int(threads))
        return g32, h32

    return obj_lgb, obj_xgb


def build_k256_slate_features(
    sp: str, base_s: np.ndarray, panel: np.ndarray, extra_fp: np.ndarray,
    m: np.ndarray, h: np.ndarray, K: int = 256,
    nn_dir: Path = NN, data_dir: Path = COMP, f32_dir: Path = F32,
) -> dict:
    """Build exact Full-Slate K=256 geometry + near-duplicate peer deltas + model disagreement + FreshPack!"""
    t0 = time.time()
    sd = nn_dir / sp
    cat = np.load(sd / "category_id.npy").astype(np.int32)
    ei = np.load(sd / "item_id__embedding_idx.npy").astype(np.int64)
    stic = np.load(sd / "st_ic.npy").astype(np.float32)
    f1 = np.load(f32_dir / f"{sp}_f1.npy").astype(np.float32)
    f2 = np.load(f32_dir / f"{sp}_f2.npy").astype(np.float32)
    f3 = np.load(f32_dir / f"{sp}_f3.npy").astype(np.float32)
    f4 = np.load(f32_dir / f"{sp}_f4.npy").astype(np.float32)
    f5 = np.load(f32_dir / f"{sp}_f5.npy").astype(np.float32)
    emb = open_emb(sp, data_dir)

    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    n_feeds = len(m)
    groups = np.minimum(m, K).astype(np.int32)
    tot = int(groups.sum())

    # Compact panel differences vs base_s (so trees & transformer see exact model disagreements!)
    p_cols = panel.shape[1]
    fp_cols = extra_fp.shape[1]
    N_GEO = 36
    # Tree features: 36 geo + panel_diff (up to 48) + extra_fp
    X = np.empty((tot, N_GEO + p_cols + fp_cols), dtype=np.float32)
    row_idx = np.empty(tot, dtype=np.int64)
    base_top = np.empty(tot, dtype=np.float32)
    cat_top = np.empty(tot, dtype=np.int32)
    ei_top = np.empty(tot, dtype=np.int64)
    f1_top = np.empty(tot, dtype=np.float32)
    f2_top = np.empty(tot, dtype=np.float32)
    f4_top = np.empty(tot, dtype=np.float32)
    f5_top = np.empty(tot, dtype=np.float32)
    gate_ctx = np.empty((tot, 5), dtype=np.float32)  # [logM, log1p(H), is_H0, is_H1_15, is_fresh]

    pos = 0
    for f in range(n_feeds):
        s, e = int(co[f]), int(co[f + 1])
        M = e - s
        kk = int(groups[f])
        bf = base_s[s:e]
        ord_f = np.argsort(-bf, kind="mergesort")
        sel = s + ord_f[:kk]
        bs = bf[ord_f[:kk]].astype(np.float32)

        row_idx[pos:pos + kk] = sel
        base_top[pos:pos + kk] = bs
        cat_top[pos:pos + kk] = cat[sel]
        ei_top[pos:pos + kk] = ei[sel]
        f1_top[pos:pos + kk] = f1[sel]
        f2_top[pos:pos + kk] = f2[sel]
        f4_top[pos:pos + kk] = f4[sel]
        f5_top[pos:pos + kk] = f5[sel]

        hf = float(h[f])
        logM = math.log(max(M, 1))
        logH = math.log1p(hf)
        is_h0 = 1.0 if hf == 0 else 0.0
        is_h15 = 1.0 if (1 <= hf <= 15) else 0.0
        is_fr = (stic[sel] == 0).astype(np.float32)
        gate_ctx[pos:pos + kk, 0] = logM
        gate_ctx[pos:pos + kk, 1] = logH
        gate_ctx[pos:pos + kk, 2] = is_h0
        gate_ctx[pos:pos + kk, 3] = is_h15
        gate_ctx[pos:pos + kk, 4] = is_fr

        # Softmax probs & entropy
        bs_s = bs - bs[0]
        ex = np.exp(np.clip(bs_s, -30.0, 0.0))
        psm = ex / max(float(ex.sum()), 1e-12)
        ent = float(-np.sum(psm * np.log(np.maximum(psm, 1e-12))))
        rk = np.arange(kk, dtype=np.float32)
        bs_mu, bs_sd = float(bs.mean()), float(bs.std()) + 1e-4

        # Embeddings & pairwise cosine inside Top-K!
        eif = ei[sel]
        has_e = eif >= 0
        em = np.asarray(emb[np.maximum(eif, 0)], dtype=np.float32)
        em /= np.maximum(np.linalg.norm(em, axis=1, keepdims=True), 1e-6)
        em *= has_e[:, None].astype(np.float32)
        cos_m = em @ em.T
        cats = cat[sel]
        same_c = cats[:, None] == cats[None, :]
        upper = np.triu(np.ones((kk, kk), dtype=bool), k=1).T  # j < i (higher ranked than i!)

        cos_hi = np.where(upper, cos_m, -2.0)
        max_hi_cos = np.where(rk > 0, np.maximum(cos_hi.max(axis=1), 0.0), 0.0)
        cnt_hi85 = (upper & (cos_m > 0.85)).sum(axis=1).astype(np.float32)
        cnt_hi92 = (upper & (cos_m > 0.92)).sum(axis=1).astype(np.float32)
        hi_bs_85 = np.where(upper & (cos_m > 0.85), bs[None, :], -1e6).max(axis=1)
        gap_hi_85 = np.where(cnt_hi85 > 0, bs - hi_bs_85, 0.0)
        hi_bs_92 = np.where(upper & (cos_m > 0.92), bs[None, :], -1e6).max(axis=1)
        gap_hi_92 = np.where(cnt_hi92 > 0, bs - hi_bs_92, 0.0)

        # Near-duplicate (cos > 0.85) peer deltas for f3, f4, f5! (Directly attacks 64.45% dup error rate!)
        dup_m = (cos_m > 0.85)
        np.fill_diagonal(dup_m, False)
        dup_cnt = dup_m.sum(axis=1).astype(np.float32)
        f3s, f4s, f5s = f3[sel], f4[sel], f5[sel]
        dup_df3 = np.where(dup_cnt > 0, f3s - (dup_m @ f3s) / np.maximum(dup_cnt, 1.0), 0.0)
        dup_df4 = np.where(dup_cnt > 0, f4s - (dup_m @ f4s) / np.maximum(dup_cnt, 1.0), 0.0)
        dup_df5 = np.where(dup_cnt > 0, f5s - (dup_m @ f5s) / np.maximum(dup_cnt, 1.0), 0.0)

        # Within-category rank, best gap, and category prob share
        rk_cat = (upper & same_c).sum(axis=1).astype(np.float32)
        cat_best = np.where(same_c, bs[None, :], -1e6).max(axis=1)
        gap_cat = bs - cat_best
        psum_cat = (same_c * psm[None, :]).sum(axis=1)

        # Same f2 / f1 higher-ranked counts
        f1s, f2s = f1[sel], f2[sel]
        sf2_hi = (upper & (np.abs(f2s[:, None] - f2s[None, :]) < 1e-5) & (f2s[:, None] > 1e-5)).sum(axis=1).astype(np.float32)
        sf1_hi = (upper & same_c & (np.abs(f1s[:, None] - f1s[None, :]) < 1e-5)).sum(axis=1).astype(np.float32)

        def _z(a):
            return np.clip((a - a.mean()) / (a.std() + 1e-4), -5.0, 5.0)

        # Panel disagreement summary (std across panel models per row!)
        pan_sel = panel[sel]
        pan_mu = pan_sel.mean(axis=1)
        pan_sd = pan_sel.std(axis=1)

        t12_gap = float(bs[0] - bs[1]) if kk > 1 else 0.0
        t15_gap = float(bs[0] - bs[min(4, kk - 1)])

        geo = np.column_stack([
            bs, (bs - bs_mu) / bs_sd, bs - bs[0], bs - (bs[1] if kk > 1 else bs[0]),
            bs - (bs[min(4, kk - 1)]), psm, np.log1p(rk), rk / max(kk, 1),
            np.full(kk, ent, dtype=np.float32), np.full(kk, t12_gap, dtype=np.float32),
            np.full(kk, t15_gap, dtype=np.float32), np.full(kk, logM, dtype=np.float32),
            np.full(kk, logH, dtype=np.float32), np.full(kk, is_h0, dtype=np.float32),
            np.full(kk, is_h15, dtype=np.float32), is_fr, np.log1p(np.maximum(stic[sel], 0.0)),
            max_hi_cos, np.log1p(cnt_hi85), np.log1p(cnt_hi92), gap_hi_85, gap_hi_92,
            np.log1p(dup_cnt), dup_df3, dup_df4, dup_df5,
            np.log1p(rk_cat), gap_cat, psum_cat, np.log1p(sf2_hi), np.log1p(sf1_hi),
            _z(f1s), _z(f4s), _z(f5s), pan_mu - bs, pan_sd,
        ]).astype(np.float32)

        X[pos:pos + kk, :N_GEO] = geo
        # Panel diffs relative to base_s (feed-centered inside Top-K)
        X[pos:pos + kk, N_GEO:N_GEO + p_cols] = np.clip(pan_sel - bs[:, None], -6.0, 6.0)
        X[pos:pos + kk, N_GEO + p_cols:] = np.clip(extra_fp[sel], -8.0, 8.0)
        pos += kk

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"  [build_K{K}:{sp:4s}] tot={tot:,} ({100*tot/int(m.sum()):.2f}% cov!) shape={X.shape} in {time.time()-t0:.1f}s", flush=True)
    return dict(X=X, groups=groups, row_idx=row_idx, base_top=base_top, cat_top=cat_top,
                ei_top=ei_top, f1_top=f1_top, f2_top=f2_top, f4_top=f4_top, f5_top=f5_top,
                gate_ctx=gate_ctx, emb=emb)


class EdgeSetBlockS3(nn.Module):
    def __init__(self, d: int, n_heads: int = 4, n_edges: int = 10, dropout: float = 0.15):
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
        eb = self.edge_mlp(edges).permute(0, 3, 1, 2).masked_fill(~mask[:, None, None, :], -1e4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=eb, dropout_p=self.drop.p if self.training else 0.0)
        y = y * torch.sigmoid(self.gate(h)).view(B, M, self.nh, self.dh).transpose(1, 2)
        x = x + self.drop(self.out(y.transpose(1, 2).reshape(B, M, D)))
        a, b = self.w12(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.drop(self.w3(self.drop(F.silu(a) * b)))
        return x


class Top256EdgeSetTx(nn.Module):
    """Full-Slate K=256 Edge-Biased Set-Transformer with Learned Soft H/Freshness Residual Gate!"""

    def __init__(self, n_feat: int, d: int = 128, n_layers: int = 2, dropout: float = 0.15):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(n_feat, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.cat_emb = nn.Embedding(56, d)
        self.in_norm = nn.LayerNorm(d)
        self.blocks = nn.ModuleList([EdgeSetBlockS3(d, n_heads=4, n_edges=10, dropout=dropout) for _ in range(n_layers)])
        self.head_norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        # Soft H/M/Freshness residual gate initialized near 0.35 -> prevents short-H & warm overfit!
        self.res_gate = nn.Sequential(nn.Linear(5, 16), nn.GELU(), nn.Linear(16, 1))
        nn.init.zeros_(self.res_gate[2].weight)
        nn.init.constant_(self.res_gate[2].bias, -0.6)

    def forward(self, x: Tensor, cat: Tensor, edges: Tensor, gctx: Tensor, mask: Tensor) -> Tensor:
        h = self.in_norm(self.in_proj(x) + self.cat_emb(cat.clamp(0, 55)))
        for blk in self.blocks:
            h = blk(h, edges, mask)
        raw = self.head(self.head_norm(h)).squeeze(-1)
        gate = torch.sigmoid(self.res_gate(gctx)).squeeze(-1)
        return gate * raw


def gather_s3_batch(store: dict, X_std: np.ndarray, co_k: np.ndarray, fids: np.ndarray,
                    y_top: np.ndarray | None = None, neg_top: np.ndarray | None = None) -> dict[str, Tensor]:
    sz = store["groups"][fids]
    W = int(((int(sz.max()) + 15) // 16) * 16)
    slot = np.arange(W, dtype=np.int64)[None, :]
    mask_np = slot < sz[:, None]
    r_np = np.where(mask_np, co_k[fids][:, None] + slot, co_k[fids][:, None])

    x_t = torch.from_numpy(X_std[r_np])
    cat_t = torch.from_numpy(store["cat_top"][r_np].astype(np.int64))
    gctx_t = torch.from_numpy(store["gate_ctx"][r_np])
    bs_t = torch.from_numpy(store["base_top"][r_np])
    mask_t = torch.from_numpy(mask_np)

    ei = store["ei_top"][r_np]
    ok = (ei >= 0) & mask_np
    ev = torch.from_numpy(np.asarray(store["emb"][np.maximum(ei, 0)], dtype=np.int8)).float()
    ev = ev * torch.rsqrt((ev * ev).sum(-1, keepdim=True) + 1e-6) * torch.from_numpy(ok[..., None].astype(np.float32))
    cos_r = torch.bmm(ev, ev.transpose(1, 2))
    same_c = (cat_t[:, :, None] == cat_t[:, None, :]).float()
    f1 = torch.from_numpy(store["f1_top"][r_np])
    f2 = torch.from_numpy(store["f2_top"][r_np])
    f4 = torch.from_numpy(store["f4_top"][r_np])
    f5 = torch.from_numpy(store["f5_top"][r_np])
    same_f2 = ((f2[:, :, None] - f2[:, None, :]).abs() < 1e-5).float() * (f2[:, :, None] > 1e-5).float()
    same_f1 = ((f1[:, :, None] - f1[:, None, :]).abs() < 1e-5).float() * same_c
    dup85 = (cos_r > 0.85).float()
    dup92 = (cos_r > 0.92).float()
    bgap = (bs_t[:, :, None] - bs_t[:, None, :]).clamp(-5.0, 5.0) / 5.0
    f4gap = (f4[:, :, None] - f4[:, None, :]).clamp(-1.0, 1.0)
    f5gap = (f5[:, :, None] - f5[:, None, :]).clamp(-1.0, 1.0)
    rk_idx = torch.arange(W, dtype=torch.float32)
    hi_rk = (rk_idx[None, None, :] < rk_idx[None, :, None]).float().expand(len(fids), W, W)
    edges = torch.stack([cos_r, same_c, same_f2, same_f1, dup85, dup92, bgap, f4gap, f5gap, hi_rk], dim=-1)

    out = dict(x=x_t, cat=cat_t, edges=edges, gctx=gctx_t, base=bs_t, mask=mask_t, r=torch.from_numpy(r_np))
    if y_top is not None:
        out["y"] = torch.from_numpy(y_top[r_np].astype(np.float32)) * mask_t.float()
    if neg_top is not None:
        out["neg"] = torch.from_numpy(neg_top[r_np].astype(np.float32)) * mask_t.float()
    return out


def train_edge_tx_fold(
    store_v: dict, Xv_std: np.ndarray, y_top: np.ndarray, neg_top: np.ndarray,
    store_t: dict, Xt_std: np.ndarray,
    tr_f: np.ndarray, va_f: np.ndarray, epochs: int = 8, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    co_kv = np.r_[0, np.cumsum(store_v["groups"], dtype=np.int64)]
    co_kt = np.r_[0, np.cumsum(store_t["groups"], dtype=np.int64)]

    model = Top256EdgeSetTx(Xv_std.shape[1], d=128, n_layers=2, dropout=0.18)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=0.03)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.985))
    sample_plan = plan_bucket_batches(store_v["groups"], tr_f, max_candidates=6144, max_feeds=64, shuffle=True, rng=rng)
    tot_steps = len(sample_plan) * epochs
    warm = max(20, tot_steps // 8)
    step = 0

    # Exact NDCG-matched 1/IDCG(P_f) lookup table for P_f = 0..64!
    idcg_inv_lut = torch.zeros(65, dtype=torch.float32)
    acc = 0.0
    for k_pos in range(1, 65):
        acc += 1.0 / math.log2(k_pos + 1.0)
        idcg_inv_lut[k_pos] = 1.0 / acc

    for ep in range(epochs):
        plan = plan_bucket_batches(store_v["groups"], tr_f, max_candidates=6144, max_feeds=64, shuffle=True, rng=rng)
        model.train()
        for bf in plan:
            step += 1
            lr_c = 1.2e-3 * (step / warm if step <= warm else 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, tot_steps - warm))))
            for pg in opt.param_groups: pg["lr"] = lr_c
            b = gather_s3_batch(store_v, Xv_std, co_kv, bf, y_top, neg_top)
            delta = model(b["x"], b["cat"], b["edges"], b["gctx"], b["mask"])
            sc = b["base"] - 3.0 * b["neg"] + delta
            lp = F.log_softmax(sc.masked_fill(~b["mask"], PADDING_LOGIT), dim=1)
            # Exact NDCG-matched 1/IDCG(P_f) equal-per-feed loss + small L2 on delta!
            pos_cnt = b["y"].sum(dim=1).long().clamp(0, 64)
            w_idcg = idcg_inv_lut[pos_cnt].unsqueeze(1)
            loss_sm = -(w_idcg * b["y"] * lp).sum() / 64.0
            loss_reg = 2e-3 * (delta[b["mask"]] ** 2).mean()
            loss = loss_sm + loss_reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            if step >= len(plan):
                ema.update_parameters(model)

    em = ema.module.eval()
    @torch.no_grad()
    def _pred(st_d, X_s, co_k, fids):
        out = np.zeros(int(co_k[-1]), dtype=np.float32)
        for bf in plan_bucket_batches(st_d["groups"], fids, max_candidates=8192, max_feeds=128, shuffle=False):
            b = gather_s3_batch(st_d, X_s, co_k, bf)
            d = em(b["x"], b["cat"], b["edges"], b["gctx"], b["mask"]).numpy()
            mk = b["mask"].numpy()
            out[b["r"].numpy()[mk]] = d[mk]
        return out

    return _pred(store_v, Xv_std, co_kv, va_f), _pred(store_t, Xt_std, co_kt, np.arange(len(store_t["groups"])))


def scatter_k_to_full(delta_top: np.ndarray, row_idx: np.ndarray, N_full: int, m: np.ndarray) -> np.ndarray:
    out = np.zeros(N_full, dtype=np.float64)
    out[row_idx] = delta_top.astype(np.float64)
    return out


def main():
    from tools.audit_and_build_v053 import load_all_assets
    from tools.v080.build_v080_stage2_anchors import compute_unbiased_witnesses
    OUT.mkdir(parents=True, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2-tag", default="v080_s2")
    ap.add_argument("--mode", default="solo", choices=["solo", "priv"])
    ap.add_argument("--K", type=int, default=256)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--skip-tx", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()

    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    h_t = np.load(NN / "test/h.npy").astype(np.int32)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    folds42 = np.load(S2_DIR / "val_folds42.npy")
    fit_v, tune_v, late_v = val_splits(str(NN))
    early_v = fit_v | tune_v
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    hit_feed = np.add.reduceat((A["hits_v"] > 0.5).astype(np.int32), co_v[:-1]) > 0

    anc_v = np.load(S2_DIR / f"val_{a.s2_tag}_{a.mode}.npy").astype(np.float64)
    anc_f = np.load(S2_DIR / f"val_{a.s2_tag}_{a.mode}_fwd.npy").astype(np.float64)
    anc_t = np.load(S2_DIR / f"test_{a.s2_tag}_{a.mode}.npy").astype(np.float64)
    nocp_v = np.load(S2_DIR / f"val_{a.s2_tag}_{a.mode}_nocp.npy").astype(np.float64)
    base_tag = a.s2_tag[:-4] if a.s2_tag.endswith("_hyb") else a.s2_tag
    cp_v = np.load(S2_DIR / f"val_{base_tag}_cp.npy").astype(np.float64)
    pan_v = np.load(S2_DIR / f"val_{base_tag}_panel.npy").astype(np.float32)
    pan_t = np.load(S2_DIR / f"test_{base_tag}_panel.npy").astype(np.float32)

    s2_ref_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    s3_ref_v = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    s3_ref_t = np.load(SCRATCH / "clean_anchors/test_v060_solo_final.npy").astype(np.float64)
    ref_wcp_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    ref_nocp_v = s2_ref_v - ref_wcp_v

    # Assemble clean v080 FreshPack extras for Stage-3!
    fp_specs = [
        (FRESH / "val_emb_drift14.npy", FRESH / "test_emb_drift14.npy", [1, 2, 3, 4, 5, 6, 7, 10, 12]),
        (FRESH / "val_freshpack_v2_20.npy", FRESH / "test_freshpack_v2_20.npy", [8, 9, 10, 11, 13, 19]),
        (FRESH / "val_edrift_v3_10.npy", FRESH / "test_edrift_v3_10.npy", [2, 3, 4, 5, 6, 7]),
        (FRESH / "val_bdrift10.npy", FRESH / "test_bdrift10.npy", [0, 2, 3, 5, 7]),
        (FRESH / "val_repost_sem20.npy", FRESH / "test_repost_sem20.npy", [5, 8, 11, 13, 16, 17, 19]),
        (FRESH / "val_hist_taste16.npy", FRESH / "test_hist_taste16.npy", [0, 1, 2, 3, 7, 9, 10, 13, 14, 15]),
        (FRESH / "val_tr2cur_f_drift6.npy", FRESH / "test_tr2cur_f_drift6.npy", [1, 2, 3]),
        (FRESH / "val_seen_train2.npy", FRESH / "test_seen_train2.npy", [0, 1]),
        (FRESH / "val_dup_micro4.npy", FRESH / "test_dup_micro4.npy", [0, 1, 2, 3]),
        (FRESH / "val_live_ctr_v7.npy", FRESH / "test_live_ctr_v7.npy", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
        (ASSETS / "hgran20_v1/val_hgran20.npy", ASSETS / "hgran20_v1/test_hgran20.npy", [0, 1, 3, 6, 8, 11, 15, 19]),
        (ASSETS / "crowd_f15_v1/val_crowd8.npy", ASSETS / "crowd_f15_v1/test_crowd8.npy", [0, 1, 2, 3, 4, 5, 6]),
    ]
    fp_v = np.hstack([np.load(vp)[:, c].astype(np.float32) for vp, _, c in fp_specs if vp.exists()])
    fp_t = np.hstack([np.load(tp)[:, c].astype(np.float32) for _, tp, c in fp_specs if tp.exists()])

    print(f"=== v080 Full-Slate K={a.K} Stage-3 [{a.s2_tag}_{a.mode}] panel={pan_v.shape[1]} fp={fp_v.shape[1]} ===", flush=True)
    st_v = build_k256_slate_features("val", anc_v, pan_v, fp_v, m_v, h_v, K=a.K)
    st_t = build_k256_slate_features("test", anc_t, pan_t, fp_t, m_t, h_t, K=a.K)
    y_top = y_v[st_v["row_idx"]].astype(np.float32)
    neg_top = A["neg_v"][st_v["row_idx"]].astype(np.float32)
    co_kv = np.r_[0, np.cumsum(st_v["groups"], dtype=np.int64)]
    init_v = (st_v["base_top"] - 3.0 * neg_top).astype(np.float64)

    # Standardize X for EdgeSetTx
    mu = st_v["X"].mean(axis=0, keepdims=True)
    sd = np.maximum(st_v["X"].std(axis=0, keepdims=True), 1e-4)
    Xv_std = np.clip((st_v["X"] - mu) / sd, -6.0, 6.0).astype(np.float32)
    Xt_std = np.clip((st_t["X"] - mu) / sd, -6.0, 6.0).astype(np.float32)

    # =========================================================================
    # 1. FULL-SLATE K=256 EDGE-BIASED SET-TRANSFORMER (`Top256-EdgeSetTx`, 5-fold + FWD!)
    # =========================================================================
    if a.skip_tx:
        print("\n=== [1/4] SKIPPING Top256-EdgeSetTx (--skip-tx fast tree benchmark!) ===", flush=True)
        tx_v = np.zeros(len(y_v), dtype=np.float64)
        tx_f = np.zeros(len(y_v), dtype=np.float64)
        tx_t = np.zeros(int(m_t.sum()), dtype=np.float64)
    else:
        print("\n=== [1/4] Top256-EdgeSetTx (Neural Pairwise Edge Attention + Soft H-Gate) ===", flush=True)
        tx_oof_k = np.zeros(len(y_top), dtype=np.float64)
        tx_tst_k = np.zeros(len(st_t["row_idx"]), dtype=np.float64)
        for k in range(5):
            ts = time.time()
            tr_f = np.flatnonzero((folds42 != k) & (~hit_feed))
            va_f = np.flatnonzero(folds42 == k)
            dk_v, dk_t = train_edge_tx_fold(st_v, Xv_std, y_top, neg_top, st_t, Xt_std, tr_f, va_f, epochs=8, seed=100 + k * 31)
            for f in va_f:
                tx_oof_k[co_kv[f]:co_kv[f + 1]] = dk_v[co_kv[f]:co_kv[f + 1]]
            tx_tst_k += dk_t / 5.0
            print(f"  [EdgeSetTx fold {k+1}/5] ({time.time()-ts:.1f}s)", flush=True)
        tx_fwd_k, _ = train_edge_tx_fold(st_v, Xv_std, y_top, neg_top, st_t, Xt_std, np.flatnonzero(early_v & (~hit_feed)), np.flatnonzero(late_v), epochs=8, seed=777)

        tx_v = scatter_k_to_full(tx_oof_k, st_v["row_idx"], len(y_v), m_v)
        tx_f = scatter_k_to_full(tx_fwd_k, st_v["row_idx"], len(y_v), m_v)
        tx_t = scatter_k_to_full(tx_tst_k, st_t["row_idx"], int(m_t.sum()), m_t)

    # =========================================================================
    # 2, 3, 4. FULL-SLATE K=256 3-TREE SNIPER v6 (LGB + XGB + CatBoost QuerySoftMax!)
    # Early stopping STRICTLY on smooth fold QSM!
    # =========================================================================
    lgb_oof_k = np.zeros(len(y_top), dtype=np.float64); lgb_tst_k = np.zeros(len(st_t["row_idx"]), dtype=np.float64)
    xgb_oof_k = np.zeros(len(y_top), dtype=np.float64); xgb_tst_k = np.zeros(len(st_t["row_idx"]), dtype=np.float64)
    cb_oof_k = np.zeros(len(y_top), dtype=np.float64); cb_tst_k = np.zeros(len(st_t["row_idx"]), dtype=np.float64)
    lgb_fwd_k = np.zeros(len(y_top), dtype=np.float64); xgb_fwd_k = np.zeros(len(y_top), dtype=np.float64); cb_fwd_k = np.zeros(len(y_top), dtype=np.float64)

    def run_tree_split(tr_f: np.ndarray, va_f: np.ndarray, seed: int, pred_test: bool = True):
        tr_r = np.concatenate([np.arange(co_kv[f], co_kv[f + 1], dtype=np.int64) for f in tr_f])
        va_r = np.concatenate([np.arange(co_kv[f], co_kv[f + 1], dtype=np.int64) for f in va_f])
        tr_g, va_g = st_v["groups"][tr_f], st_v["groups"][va_f]
        obj_l, obj_x = load_qsm_cpp(tr_g, y_top[tr_r], threads=a.threads)

        def ev_va_qsm(p, _d):
            return "qsm", float(qsm_loss_np(p.astype(np.float64), y_top[va_r], va_g, va_g > 0)), False

        # LGB Exact-QSM
        dtr = lgb.Dataset(st_v["X"][tr_r], label=y_top[tr_r], init_score=init_v[tr_r], free_raw_data=True)
        dva = lgb.Dataset(st_v["X"][va_r], label=y_top[va_r], init_score=init_v[va_r], reference=dtr, free_raw_data=True)
        bl = lgb.train(
            dict(objective=obj_l, boosting_type="gbdt", num_leaves=31, max_depth=6, min_data_in_leaf=300,
                 learning_rate=0.025, feature_fraction=0.50, bagging_fraction=0.75, bagging_freq=1,
                 lambda_l2=60.0, max_bin=127, num_threads=a.threads, seed=seed, verbose=-1),
            dtr, num_boost_round=600, valid_sets=[dva], feval=ev_va_qsm,
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        pl_v = bl.predict(st_v["X"][va_r], num_iteration=bl.best_iteration)
        pl_t = bl.predict(st_t["X"], num_iteration=bl.best_iteration) if pred_test else None

        # XGB Exact-QSM
        dtr_x = xgb.DMatrix(st_v["X"][tr_r], label=y_top[tr_r], base_margin=init_v[tr_r].astype(np.float32))
        dva_x = xgb.DMatrix(st_v["X"][va_r], label=y_top[va_r], base_margin=init_v[va_r].astype(np.float32))
        bx = xgb.train(
            dict(tree_method="hist", max_depth=5, min_child_weight=200.0, eta=0.025, subsample=0.75,
                 colsample_bytree=0.45, reg_lambda=65.0, max_bin=128, nthread=a.threads, seed=seed + 10, disable_default_eval_metric=1),
            dtr_x, num_boost_round=600, obj=obj_x,
            custom_metric=lambda p, _d: ("qsm", float(qsm_loss_np(p.astype(np.float64), y_top[va_r], va_g, va_g > 0))),
            evals=[(dva_x, "va")], early_stopping_rounds=40, verbose_eval=False,
        )
        bix = bx.best_iteration + 1
        dva_x0 = xgb.DMatrix(st_v["X"][va_r])
        px_v = bx.predict(dva_x0, iteration_range=(0, bix))
        px_t = bx.predict(xgb.DMatrix(st_t["X"]), iteration_range=(0, bix)) if pred_test else None

        # CatBoost Oblivious-Tree Native QuerySoftMax (exact per-feed normalized QSM, baseline = init_v!)
        gid_tr = np.repeat(np.arange(len(tr_g), dtype=np.int32), tr_g)
        gid_va = np.repeat(np.arange(len(va_g), dtype=np.int32), va_g)
        tr_pos = np.add.reduceat(y_top[tr_r].astype(np.float64), np.r_[0, np.cumsum(tr_g[:-1], dtype=np.int64)])
        va_pos = np.add.reduceat(y_top[va_r].astype(np.float64), np.r_[0, np.cumsum(va_g[:-1], dtype=np.int64)])
        tr_lbl = np.where(np.repeat(tr_pos > 0, tr_g), y_top[tr_r] / np.maximum(np.repeat(tr_pos, tr_g), 1.0).astype(np.float32), 0.0)
        va_lbl = np.where(np.repeat(va_pos > 0, va_g), y_top[va_r] / np.maximum(np.repeat(va_pos, va_g), 1.0).astype(np.float32), 0.0)
        p_tr = Pool(st_v["X"][tr_r], label=tr_lbl, group_id=gid_tr, weight=np.repeat((tr_pos > 0).astype(np.float32), tr_g), baseline=init_v[tr_r].astype(np.float32))
        p_va = Pool(st_v["X"][va_r], label=va_lbl, group_id=gid_va, weight=np.repeat((va_pos > 0).astype(np.float32), va_g), baseline=init_v[va_r].astype(np.float32))
        cb = CatBoostRanker(
            loss_function="QuerySoftMax", eval_metric="QuerySoftMax",
            iterations=700, learning_rate=0.03, depth=6, l2_leaf_reg=45.0,
            rsm=0.50, border_count=128, thread_count=a.threads, random_seed=seed + 20, verbose=False,
        )
        cb.fit(p_tr, eval_set=p_va, early_stopping_rounds=50, use_best_model=True)
        pc_v = cb.predict(st_v["X"][va_r])
        pc_t = cb.predict(st_t["X"]) if pred_test else None
        return va_r, (pl_v, pl_t, bl.best_iteration), (px_v, px_t, bix), (pc_v, pc_t, cb.get_best_iteration())

    print("\n=== [2-4/4] TreeSniper v6 K=256 (LGB + XGB + CatBoost Oblivious, Smooth QSM Stop!) ===", flush=True)
    for k in range(5):
        ts = time.time()
        tr_f = np.flatnonzero((folds42 != k) & (~hit_feed))
        va_f = np.flatnonzero(folds42 == k)
        va_r, (pl_v, pl_t, bil), (px_v, px_t, bix), (pc_v, pc_t, bic) = run_tree_split(tr_f, va_f, 300 + k * 29, True)
        lgb_oof_k[va_r] = pl_v; lgb_tst_k += pl_t / 5.0
        xgb_oof_k[va_r] = px_v; xgb_tst_k += px_t / 5.0
        cb_oof_k[va_r] = pc_v; cb_tst_k += pc_t / 5.0
        print(f"  [SniperV6 fold {k+1}/5] bi=(LGB:{bil}, XGB:{bix}, CB:{bic}) ({time.time()-ts:.1f}s)", flush=True)

    va_rf, (fl_v, _, _), (fx_v, _, _), (fc_v, _, _) = run_tree_split(np.flatnonzero(early_v & (~hit_feed)), np.flatnonzero(late_v), 888, False)
    lgb_fwd_k[va_rf] = fl_v; xgb_fwd_k[va_rf] = fx_v; cb_fwd_k[va_rf] = fc_v

    lgb_v = scatter_k_to_full(lgb_oof_k, st_v["row_idx"], len(y_v), m_v)
    lgb_f = scatter_k_to_full(lgb_fwd_k, st_v["row_idx"], len(y_v), m_v)
    lgb_t = scatter_k_to_full(lgb_tst_k, st_t["row_idx"], int(m_t.sum()), m_t)
    xgb_v = scatter_k_to_full(xgb_oof_k, st_v["row_idx"], len(y_v), m_v)
    xgb_f = scatter_k_to_full(xgb_fwd_k, st_v["row_idx"], len(y_v), m_v)
    xgb_t = scatter_k_to_full(xgb_tst_k, st_t["row_idx"], int(m_t.sum()), m_t)
    cb_v = scatter_k_to_full(cb_oof_k, st_v["row_idx"], len(y_v), m_v)
    cb_f = scatter_k_to_full(cb_fwd_k, st_v["row_idx"], len(y_v), m_v)
    cb_t = scatter_k_to_full(cb_tst_k, st_t["row_idx"], int(m_t.sum()), m_t)

    # Save every individual Stage-3 delta!
    out_prefix = f"{a.s2_tag}_{a.mode}_k{a.K}"
    for nm, dv, df, dt in [("tx", tx_v, tx_f, tx_t), ("lgb", lgb_v, lgb_f, lgb_t), ("xgb", xgb_v, xgb_f, xgb_t), ("cb", cb_v, cb_f, cb_t)]:
        np.save(OUT / f"val_{out_prefix}_{nm}.npy", dv.astype(np.float32))
        np.save(OUT / f"val_{out_prefix}_{nm}_fwd.npy", df.astype(np.float32))
        np.save(OUT / f"test_{out_prefix}_{nm}.npy", dt.astype(np.float32))

    # Evaluate EVERY family individually + clean 4-paradigm blend + forensic H-gated blend vs v060_FINAL!
    tree_v = 0.40 * lgb_v + 0.30 * xgb_v + 0.30 * cb_v
    tree_f = 0.40 * lgb_f + 0.30 * xgb_f + 0.30 * cb_f
    tree_t = 0.40 * lgb_t + 0.30 * xgb_t + 0.30 * cb_t

    # Fixed physics-grounded monotonic H-gate (eliminates diagnosed H<=15 Stage-3 noise explosion with 0 free params!)
    hg_v = np.repeat(1.0 / (1.0 + np.exp(-(np.log1p(h_v.astype(np.float64)) - 2.6) / 0.65)), m_v)
    hg_t = np.repeat(1.0 / (1.0 + np.exp(-(np.log1p(h_t.astype(np.float64)) - 2.6) / 0.65)), m_t)

    # Also auto-load GPU EdgeSetTx if present!
    gpu_tx_pv = OUT80 / f"gpu_outputs/stage3_k256_gpu/val_{out_prefix}_txgpu.npy"
    gpu_tx_pf = OUT80 / f"gpu_outputs/stage3_k256_gpu/val_{out_prefix}_txgpu_fwd.npy"
    gpu_tx_pt = OUT80 / f"gpu_outputs/stage3_k256_gpu/test_{out_prefix}_txgpu.npy"
    if gpu_tx_pv.exists() and gpu_tx_pt.exists():
        tx_v = 0.35 * tx_v + 0.65 * np.load(gpu_tx_pv).astype(np.float64)
        tx_f = 0.35 * tx_f + 0.65 * np.load(gpu_tx_pf).astype(np.float64)
        tx_t = 0.35 * tx_t + 0.65 * np.load(gpu_tx_pt).astype(np.float64)
        print("  [Stage3] Auto-blended GPU 3-seed Top256-EdgeSetTx (65%) + CPU EdgeSetTx (35%)!", flush=True)

    cands = [
        ("S2_Base",           0.0,  0.0,  False),
        ("S2+Trees(0.4)",     0.0,  0.4,  False),
        ("S2+Trees(0.5)",     0.0,  0.5,  False),
        ("S2+Trees(0.65)",    0.0,  0.65, False),
        ("S2+HG_Tr(0.4)",     0.0,  0.4,  True),
        ("S2+HG_Tr(0.5)",     0.0,  0.5,  True),
        ("S2+HG_Tr(0.65)",    0.0,  0.65, True),
    ] + ([] if a.skip_tx else [
        ("S2+EdgeTx(0.6)",    0.6,  0.0,  False),
        ("S2+Mix(0.4,0.4)",   0.4,  0.4,  False),
        ("S2+Mix(0.5,0.5)",   0.5,  0.5,  False),
        ("S2+Mix(0.6,0.4)",   0.6,  0.4,  False),
        ("S2+Mix(0.35,0.55)", 0.35, 0.55, False),
        ("S2+HG(0.4,0.4)",    0.4,  0.4,  True),
        ("S2+HG(0.5,0.5)",    0.5,  0.5,  True),
        ("S2+HG(0.6,0.4)",    0.6,  0.4,  True),
        ("S2+HG(0.35,0.55)",  0.35, 0.55, True),
    ])
    print(f"\n=== FULL-SLATE K={a.K} STAGE-3 AUDIT vs v060_FINAL (0.40357 LB!) ===", flush=True)
    best_key = None; best_q = 1e9; best_tuple = None
    for cname, wtx, wtr, use_hg in cands:
        dv = wtx * tx_v + wtr * tree_v
        df = wtx * tx_f + wtr * tree_f
        dt = wtx * tx_t + wtr * tree_t
        if use_hg:
            dv = dv * hg_v; df = df * hg_v; dt = dt * hg_t
        sv = fc(anc_v + dv, m_v)
        sf = fc(anc_f + df, m_v)
        st = fc(anc_t + dt, m_t)
        s_nocp = fc(nocp_v + dv, m_v)
        w = compute_unbiased_witnesses(
            sv, sf, s_nocp, cp_v, st, s3_ref_v, s3_ref_t, ref_nocp_v, ref_wcp_v,
            y_v, m_v, m_t, h_v, late_v, A["has_v"], fr_v, cl, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"],
        )
        print(f"  {cname:18s}: ALL={w['ALL']:.5f} ({w['dALL']:+.5f}±{w['seALL']:.5f}) PUB={w['dPUB']:+.5f} PRV={w['dPRV']:+.5f} "
              f"LA={w['dLATE']:+.5f} FWD={w['dFWD']:+.5f} M80={w['dM80']:+.5f} H15={w['dH15']:+.5f} posW={w['dPOSW']:+.5f} | "
              f"Q={w['Q']:.5f} Ql={w['Ql']:.5f} Qlf={w['Qlf']:.5f} | df5={w['df5']:+.4f} dcp={w['dcp']:+.4f} dfr={w['dfr']:+.2f}%", flush=True)
        # Select strictly by smooth (Q + Qlf) subject to |dfr| <= 3.0%!
        if abs(w["dfr"]) <= 3.0 and (w["Q"] + w["Qlf"]) < best_q:
            best_q = w["Q"] + w["Qlf"]
            best_key = cname
            best_tuple = (sv, sf, st, w)

    if best_tuple is not None:
        sv, sf, st, w = best_tuple
        np.save(OUT / f"val_{out_prefix}_best.npy", sv.astype(np.float32))
        np.save(OUT / f"val_{out_prefix}_best_fwd.npy", sf.astype(np.float32))
        np.save(OUT / f"test_{out_prefix}_best.npy", st.astype(np.float32))
        (OUT / f"{out_prefix}_best_summary.json").write_text(json.dumps({"best": best_key, "metrics": w}, indent=2))
        print(f"\n[SAVED BEST {out_prefix}: {best_key} | ALL={w['ALL']:.5f} ({w['dALL']:+.5f}) Q={w['Q']:.5f} Qlf={w['Qlf']:.5f} dfr={w['dfr']:+.2f}% in {(time.time()-t0)/60:.1f}m!]", flush=True)


if __name__ == "__main__":
    main()
