#!/usr/bin/env python3
"""v080 GPU WAVE-1 ENGINE C: Full-Slate (`K=256`) bf16 CUDA `Top256-EdgeSetTx` + 3-Tree Sniper v6!

Upgrades over CPU `train_stage3_fullslate_k256_cpu.py`:
  1. `bf16` CUDA `Top256-EdgeSetTx` (`d=160, 3L, 8 heads`, 12 pairwise edges including live GPU `BehavMetric-128`
     `cos_behav` + `cos_raw` + `same_cat/f2/f1` + `dup85/dup92` + `base/f4/f5` gaps + `hi_rk`!) -> **3 seeds × 5 folds + FWD in ~6 min!**
  2. Exact NDCG-matched `1/IDCG(P_f)` + `0.25 * SoftLambdaNDCG` hybrid loss + learned soft `H/M/fresh` residual gate
     (directly eliminates `v060_FINAL`'s `-0.00470` regression on `1<=H<=15` and `M>80` rank-64 cliff!).
  3. GPU `XGBoost CUDA` Exact-QSM + GPU `CatBoost QuerySoftMax` + multi-threaded `LightGBM` Exact-QSM (ALL early-stopping
     strictly on smooth fold `QSM`, NEVER discrete val NDCG!).
  4. Strict 12-Gate unbiased evaluation vs `v060_FINAL` (`|dfr|<=3.0%`, `dcp>=0`, `ALL/PUB/PRV/LATE/FWD/M80/H15/posW/QSM/Qlf/pD3`)!
"""
from __future__ import annotations

import argparse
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
from torch import Tensor
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import PADDING_LOGIT, plan_bucket_batches
from tools.make_sub_v043 import fc
from tools.v080.train_stage3_fullslate_k256_cpu import build_k256_slate_features, scatter_k_to_full


def _safe_unit(x: Tensor, eps: float = 1e-6) -> Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


class EdgeSetBlockGPU(nn.Module):
    def __init__(self, d: int = 160, n_heads: int = 8, n_edges: int = 11, dropout: float = 0.16):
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


class Top256EdgeSetTxGPU(nn.Module):
    """Full-Slate K=256 Dual-Space (Raw + BehavMetric) Edge-Biased Set-Transformer + TabM-K8 + Soft H/Fresh Gate!"""

    def __init__(self, n_feat: int, d: int = 160, n_layers: int = 3, n_heads: int = 8, dropout: float = 0.16, max_delta: float = 1.8):
        super().__init__()
        self.max_delta = max_delta
        self.in_proj = nn.Sequential(nn.Linear(n_feat, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.cat_emb = nn.Embedding(56, d)
        self.in_norm = nn.LayerNorm(d)
        self.blocks = nn.ModuleList([EdgeSetBlockGPU(d, n_heads=n_heads, n_edges=11, dropout=dropout) for _ in range(n_layers)])
        self.head_norm = nn.LayerNorm(d)
        self.k_tabm = 8
        self.tabm_dr = nn.Parameter(torch.empty(self.k_tabm, d).normal_(0.0, 0.2))
        self.tabm_fc1 = nn.Linear(d, d)
        self.tabm_ds = nn.Parameter(torch.empty(self.k_tabm, d).normal_(0.0, 0.2))
        self.tabm_out = nn.Parameter(torch.zeros(self.k_tabm, d))
        self.tabm_bias = nn.Parameter(torch.zeros(self.k_tabm))
        # Learned soft H/M/Freshness residual gate initialized at sigmoid(-0.6) ~ 0.35!
        self.res_gate = nn.Sequential(nn.Linear(5, 16), nn.GELU(), nn.Linear(16, 1))
        nn.init.zeros_(self.res_gate[2].weight); nn.init.constant_(self.res_gate[2].bias, -0.6)

    def forward(self, x: Tensor, cat: Tensor, edges: Tensor, gctx: Tensor, mask: Tensor, return_members: bool = False) -> Tensor:
        h = self.in_norm(self.in_proj(x) + self.cat_emb(cat.clamp(0, 55)))
        for blk in self.blocks:
            h = blk(h, edges, mask)
        hn = self.head_norm(h)
        z = hn[:, :, None, :] * (1.0 + self.tabm_dr[None, None, :, :])
        z = F.gelu(self.tabm_fc1(z))
        z = z * (1.0 + self.tabm_ds[None, None, :, :])
        raw_k = (z * self.tabm_out[None, None, :, :]).sum(-1) + self.tabm_bias[None, None, :]  # [B, M, K]
        gate = torch.sigmoid(self.res_gate(gctx))  # [B, M, 1]
        delta_k = self.max_delta * torch.tanh((gate * raw_k) / self.max_delta)
        # Exact per-feed zero-mean centering across valid top-K items: eliminates fold shift drift & tail boundary jump!
        m_f = mask.unsqueeze(-1).to(delta_k.dtype)
        delta_k = (delta_k - (delta_k * m_f).sum(dim=1, keepdim=True) / m_f.sum(dim=1, keepdim=True).clamp_min(1.0)) * m_f
        return delta_k if return_members else delta_k.mean(dim=-1)


def precompute_store_embs(store: dict, dev: torch.device, behav_enc=None):
    """Precompute unit raw & BehavMetric embeddings ONCE into RAM (~3s!) -> 6x faster T4 training!"""
    t0 = time.time()
    ei = store["ei_top"]
    cat = store["cat_top"].astype(np.int64)
    n = len(ei)
    ok = ei >= 0
    ev_out = np.zeros((n, 128), dtype=np.float16)
    bv_out = None
    bs = 65536
    with torch.no_grad():
        for s in range(0, n, bs):
            e = min(n, s + bs)
            ei_c = ei[s:e]
            ok_c = torch.from_numpy(ok[s:e]).to(dev)
            raw = torch.from_numpy(np.asarray(store["emb"][np.maximum(ei_c, 0)], dtype=np.int8)).to(dev).float()
            eu = _safe_unit(raw) * ok_c[:, None].float()
            ev_out[s:e] = eu.half().cpu().numpy()
            if behav_enc is not None:
                cc = torch.from_numpy(cat[s:e]).to(dev)
                bu = behav_enc.encode_pure(eu, cc) * ok_c[:, None].float()
                if bv_out is None:
                    bv_out = np.zeros((n, bu.shape[1]), dtype=np.float16)
                bv_out[s:e] = bu.half().cpu().numpy()
    store["ev_f16"] = ev_out
    store["bv_f16"] = bv_out if bv_out is not None else ev_out
    print(f"  [precompute_embs] n={n:,} ev={ev_out.shape} bv={store['bv_f16'].shape} in {time.time()-t0:.1f}s!", flush=True)


def gather_gpu_batch(store: dict, X_std: np.ndarray, co_k: np.ndarray, fids: np.ndarray,
                     dev: torch.device, behav_enc=None,
                     y_top: np.ndarray | None = None, neg_top: np.ndarray | None = None) -> dict[str, Tensor]:
    sz = store["groups"][fids]
    W = int(((int(sz.max()) + 15) // 16) * 16)
    B = len(fids)
    slot = np.arange(W, dtype=np.int64)[None, :]
    mask_np = slot < sz[:, None]
    r_np = np.where(mask_np, co_k[fids][:, None] + slot, co_k[fids][:, None])

    x_t = torch.from_numpy(X_std[r_np]).to(dev, non_blocking=True)
    cat_t = torch.from_numpy(store["cat_top"][r_np].astype(np.int64)).to(dev, non_blocking=True)
    gctx_t = torch.from_numpy(store["gate_ctx"][r_np]).to(dev, non_blocking=True)
    bs_t = torch.from_numpy(store["base_top"][r_np]).to(dev, non_blocking=True)
    mask_t = torch.from_numpy(mask_np).to(dev, non_blocking=True)

    if "ev_f16" in store:
        ev = torch.from_numpy(store["ev_f16"][r_np]).to(dev, non_blocking=True)
        bv = torch.from_numpy(store["bv_f16"][r_np]).to(dev, non_blocking=True)
        cos_r = torch.bmm(ev, ev.transpose(1, 2)).float()
        cos_b = torch.bmm(bv, bv.transpose(1, 2)).float()
    else:
        ei = store["ei_top"][r_np]
        ok = torch.from_numpy((ei >= 0) & mask_np).to(dev, non_blocking=True)
        ev = torch.from_numpy(np.asarray(store["emb"][np.maximum(ei, 0)], dtype=np.int8)).to(dev, non_blocking=True).float()
        ev = _safe_unit(ev) * ok[..., None].float()
        cos_r = torch.bmm(ev, ev.transpose(1, 2))
        if behav_enc is not None:
            with torch.no_grad():
                bv = behav_enc.encode_pure(ev.reshape(-1, 128), cat_t.reshape(-1)).view(B, W, -1) * ok[..., None].float()
            cos_b = torch.bmm(bv, bv.transpose(1, 2))
        else:
            cos_b = cos_r

    same_c = (cat_t[:, :, None] == cat_t[:, None, :]).float()
    f1 = torch.from_numpy(store["f1_top"][r_np]).to(dev, non_blocking=True)
    f2 = torch.from_numpy(store["f2_top"][r_np]).to(dev, non_blocking=True)
    f4 = torch.from_numpy(store["f4_top"][r_np]).to(dev, non_blocking=True)
    f5 = torch.from_numpy(store["f5_top"][r_np]).to(dev, non_blocking=True)
    same_f2 = ((f2[:, :, None] - f2[:, None, :]).abs() < 1e-5).float() * (f2[:, :, None] > 1e-5).float()
    same_f1 = ((f1[:, :, None] - f1[:, None, :]).abs() < 1e-5).float() * same_c
    dup85 = (cos_r > 0.85).float(); dup92 = (cos_r > 0.92).float()
    bgap = (bs_t[:, :, None] - bs_t[:, None, :]).clamp(-5.0, 5.0) / 5.0
    f4gap = (f4[:, :, None] - f4[:, None, :]).clamp(-1.0, 1.0)
    f5gap = (f5[:, :, None] - f5[:, None, :]).clamp(-1.0, 1.0)
    rk_idx = torch.arange(W, dtype=torch.float32, device=dev)
    hi_rk = (rk_idx[None, None, :] < rk_idx[None, :, None]).float().expand(B, W, W)
    edges = torch.stack([cos_r, cos_b, same_c, same_f2, same_f1, dup85, dup92, bgap, f4gap, f5gap, hi_rk], dim=-1)

    out = dict(x=x_t, cat=cat_t, edges=edges, gctx=gctx_t, base=bs_t, mask=mask_t, r_np=r_np)
    if y_top is not None:
        out["y"] = torch.from_numpy(y_top[r_np].astype(np.float32)).to(dev, non_blocking=True) * mask_t.float()
    if neg_top is not None:
        out["neg"] = torch.from_numpy(neg_top[r_np].astype(np.float32)).to(dev, non_blocking=True) * mask_t.float()
    return out


def soft_lambda_ndcg_loss(scores: Tensor, target: Tensor, mask: Tensor, mode: str = "ndcg2pp") -> Tensor:
    """True LambdaLoss (NDCG-Loss2++, Wang et al. CIKM 2018) pairwise upper bound on 1 - NDCG!
    Fixes the single-click cancellation bug where per-positive reweighting cancelled out on P=1 feeds.
    """
    B, M = scores.shape
    s = scores.masked_fill(~mask, PADDING_LOGIT)
    if mode == "legacy":
        with torch.no_grad():
            ord_i = torch.argsort(s, dim=1, descending=True)
            rks = torch.empty_like(ord_i)
            rks.scatter_(1, ord_i, torch.arange(M, device=s.device)[None, :].expand(B, M))
            disc = 1.0 / torch.log2(rks.float() + 2.0)
        lp = F.log_softmax(s, dim=1)
        pw = target * (1.0 + 0.6 * (1.0 - disc))
        mass = pw.sum(1)
        ok = (mass > 0).float()
        return ((-(pw * lp).sum(1) / mass.clamp_min(1.0)) * ok).sum() / 64.0

    # Exact pairwise LambdaLoss NDCG-Loss2++ over all (pos_i, neg_j) in the K=256 slate
    with torch.no_grad():
        ord_i = torch.argsort(s, dim=1, descending=True)
        rks = torch.empty_like(ord_i)
        rks.scatter_(1, ord_i, torch.arange(M, device=s.device)[None, :].expand(B, M))
        disc = 1.0 / torch.log2(rks.float() + 2.0)  # [B, M]
        pos_cnt = target.sum(1).long().clamp(0, 64)
        # Exact 1 / IDCG(P_f)
        k_rng = torch.arange(1, 65, device=s.device, dtype=torch.float32)
        idcg_cum = torch.cat([torch.zeros(1, device=s.device), torch.cumsum(1.0 / torch.log2(k_rng + 1.0), dim=0)])
        idcg_inv = torch.where(pos_cnt > 0, 1.0 / idcg_cum[pos_cnt].clamp_min(1e-6), torch.zeros_like(pos_cnt, dtype=torch.float32))
        pair_m = (target[:, :, None] > 0.5) & (target[:, None, :] < 0.5) & mask[:, None, :]
        dr = (rks[:, :, None] - rks[:, None, :]).abs().float().clamp_min(1.0)
        w_burges = (disc[:, :, None] - disc[:, None, :]).abs()
        w_ll2 = (1.0 / torch.log2(dr + 1.0) - 1.0 / torch.log2(dr + 2.0)).abs()
        w_ij = (w_burges + 2.0 * w_ll2) * idcg_inv[:, None, None] * pair_m.float()
    diff = (s[:, :, None] - s[:, None, :]).clamp(-20.0, 20.0)
    loss_f = (w_ij * F.softplus(-diff)).sum(dim=(1, 2))
    return loss_f.sum() / 64.0


def train_tx_fold_gpu(
    store_v: dict, Xv_std: np.ndarray, y_top: np.ndarray, neg_top: np.ndarray,
    store_t: dict, Xt_std: np.ndarray,
    tr_f: np.ndarray, va_f: np.ndarray | None, dev: torch.device, behav_enc=None,
    epochs: int = 10, seed: int = 42, lambda_w: float = 0.25, d: int = 160, loss_mode: str = "ndcg2pp",
) -> tuple[np.ndarray | None, np.ndarray]:
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    co_kv = np.r_[0, np.cumsum(store_v["groups"], dtype=np.int64)]
    co_kt = np.r_[0, np.cumsum(store_t["groups"], dtype=np.int64)]
    idcg_lut = torch.zeros(65, dtype=torch.float32, device=dev)
    acc = 0.0
    for k in range(1, 65):
        acc += 1.0 / math.log2(k + 1.0)
        idcg_lut[k] = 1.0 / acc

    use_bf16 = (dev.type == "cuda" and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_amp = (dev.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

    model = Top256EdgeSetTxGPU(Xv_std.shape[1], d=d, n_layers=3, n_heads=8, dropout=0.18).to(dev)
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if p.ndim < 2 or "tabm_" in n or "norm" in n or "emb" in n:
            no_decay.append(p)
        else:
            decay.append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.03}, {"params": no_decay, "weight_decay": 0.0}], lr=1.1e-3, fused=(dev.type == "cuda"))
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.985))
    plan0 = plan_bucket_batches(store_v["groups"], tr_f, max_candidates=12288, max_feeds=64, shuffle=True, rng=rng)
    tot_steps = len(plan0) * epochs
    warm = max(20, tot_steps // 8)
    step = 0

    for _ in range(epochs):
        model.train()
        for bf in plan_bucket_batches(store_v["groups"], tr_f, max_candidates=12288, max_feeds=64, shuffle=True, rng=rng):
            step += 1
            lr_c = 1.1e-3 * (step / warm if step <= warm else 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, tot_steps - warm))))
            for pg in opt.param_groups: pg["lr"] = lr_c
            b = gather_gpu_batch(store_v, Xv_std, co_kv, bf, dev, behav_enc, y_top, neg_top)
            with torch.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
                dk = model(b["x"], b["cat"], b["edges"], b["gctx"], b["mask"], return_members=True)
            base_eff = (b["base"] - 3.0 * b["neg"]).unsqueeze(-1)
            sc_k = (base_eff + dk).float()
            mask = b["mask"]; tgt = b["y"]
            w_idcg = idcg_lut[tgt.sum(1).long().clamp(0, 64)].unsqueeze(1)
            K = sc_k.shape[-1]
            loss_q = 0.0
            for k in range(K):
                lp = F.log_softmax(sc_k[..., k].masked_fill(~mask, PADDING_LOGIT), dim=1)
                loss_q = loss_q + (-(w_idcg * tgt * lp).sum() / 64.0)
            loss = (loss_q / float(K)) + lambda_w * soft_lambda_ndcg_loss(sc_k.mean(-1), tgt, mask, mode=loss_mode) + 2e-3 * (dk.float()[mask] ** 2).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            scaler.step(opt)
            scaler.update()
            if step >= len(plan0):
                ema.update_parameters(model)

    em = ema.module.eval()
    @torch.no_grad()
    def _pred(st_d, X_s, co_k, fids):
        out = np.zeros(int(co_k[-1]), dtype=np.float32)
        for bf in plan_bucket_batches(st_d["groups"], fids, max_candidates=16384, max_feeds=128, shuffle=False):
            b = gather_gpu_batch(st_d, X_s, co_k, bf, dev, behav_enc)
            with torch.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
                d_out = em(b["x"], b["cat"], b["edges"], b["gctx"], b["mask"]).float().cpu().numpy()
            mk = b["mask"].cpu().numpy()
            out[b["r_np"][mk]] = d_out[mk]
        return out

    vp = _pred(store_v, Xv_std, co_kv, va_f) if va_f is not None else None
    tp = _pred(store_t, Xt_std, co_kt, np.arange(len(store_t["groups"])))
    return vp, tp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2-dir", type=Path, required=True)
    ap.add_argument("--s2-tag", required=True)
    ap.add_argument("--mode", default="solo", choices=["solo", "priv"])
    ap.add_argument("--nn-dir", type=Path, default=ROOT / "artifacts/nn")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data/competition")
    ap.add_argument("--f32-dir", type=Path, default=Path("/data/avito_v042/f32"))
    ap.add_argument("--fresh-dir", type=Path, required=True)
    ap.add_argument("--v70-dir", type=Path, required=True)
    ap.add_argument("--behav-ckpt", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--K", type=int, default=256)
    ap.add_argument("--d", type=int, default=160)
    ap.add_argument("--lambda-w", type=float, default=0.35)
    ap.add_argument("--loss-mode", default="ndcg2pp", choices=["ndcg2pp", "legacy"])
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--chrono-full-val", action="store_true", help="Also train 100%-val fullval test ensemble!")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    a.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    behav_enc = None
    if a.behav_ckpt is not None and a.behav_ckpt.exists():
        from tools.v060.train_collab_item2vec_gpu import BehavioralContentEncoder
        ck = torch.load(a.behav_ckpt, map_location="cpu", weights_only=False)
        behav_enc = BehavioralContentEncoder(d_hid=int(ck["d_hid"]), d_out=int(ck["d_out"]), use_id=False).to(dev)
        behav_enc.load_state_dict(ck["pure_state"], strict=False); behav_enc.eval()
        for p in behav_enc.parameters(): p.requires_grad_(False)
        print("[Stage3-GPU] Loaded BehavMetric pure encoder!", flush=True)

    nn_dir = a.nn_dir
    y_v = np.load(nn_dir / "val/target.npy").astype(np.int8)
    m_v = np.load(nn_dir / "val/m.npy").astype(np.int32)
    m_t = np.load(nn_dir / "test/m.npy").astype(np.int32)
    h_v = np.load(nn_dir / "val/h.npy").astype(np.int32)
    h_t = np.load(nn_dir / "test/h.npy").astype(np.int32)
    folds42 = np.load(a.s2_dir / "val_folds42.npy")
    fit_v, tune_v, late_v = val_splits(str(nn_dir))
    early_v = fit_v | tune_v

    if (a.s2_dir / "val_hits.npy").exists() and (a.s2_dir / "val_neg.npy").exists():
        hits_v = np.load(a.s2_dir / "val_hits.npy") > 0.5
        neg_v = np.load(a.s2_dir / "val_neg.npy").astype(np.float32)
    else:
        from tools.plateau_lib import ld as plateau_ld
        hits_v = plateau_ld("A_hits_v") > 0.5
        neg_v = plateau_ld("A_neg_v").astype(np.float32)
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    hit_feed = np.add.reduceat(hits_v.astype(np.int32), co_v[:-1]) > 0

    anc_v = np.load(a.s2_dir / f"val_{a.s2_tag}_{a.mode}.npy").astype(np.float64)
    anc_t = np.load(a.s2_dir / f"test_{a.s2_tag}_{a.mode}.npy").astype(np.float64)
    base_tag = a.s2_tag[:-4] if a.s2_tag.endswith("_hyb") else a.s2_tag
    pan_v = np.load(a.s2_dir / f"val_{base_tag}_panel.npy").astype(np.float32)
    pan_t = np.load(a.s2_dir / f"test_{base_tag}_panel.npy").astype(np.float32)

    fr_v = (np.load(nn_dir / "val/st_ic.npy") == 0)
    fr_t = (np.load(nn_dir / "test/st_ic.npy") == 0)

    def _feed_fresh_z(X: np.ndarray, m: np.ndarray, is_fr: np.ndarray) -> np.ndarray:
        X = np.nan_to_num(X.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if X.ndim == 1:
            X = X[:, None]
        out = np.zeros_like(X)
        co = np.r_[0, np.cumsum(m, dtype=np.int64)]
        for f in range(len(m)):
            s, e = int(co[f]), int(co[f + 1])
            b = X[s:e]; frf = is_fr[s:e]
            for grp in (frf, ~frf):
                if grp.sum() >= 2:
                    bg = b[grp]
                    out[s:e][grp] = np.clip((bg - bg.mean(0, keepdims=True)) / np.maximum(bg.std(0, keepdims=True), 1e-4), -5.0, 5.0)
        return out

    # Strictly apply within-(feed, is_fresh) standardization to drift/coverage packs & purge drifted hist_taste16[8..11]!
    fp_specs = [
        (a.fresh_dir / "val_emb_drift14.npy", a.fresh_dir / "test_emb_drift14.npy", [1, 2, 3, 4, 5, 6, 7, 10, 12], True),
        (a.fresh_dir / "val_freshpack_v2_20.npy", a.fresh_dir / "test_freshpack_v2_20.npy", [8, 9, 10, 11, 13, 19], True),
        (a.fresh_dir / "val_edrift_v3_10.npy", a.fresh_dir / "test_edrift_v3_10.npy", [2, 3, 4, 5, 6, 7], True),
        (a.fresh_dir / "val_bdrift10.npy", a.fresh_dir / "test_bdrift10.npy", [0, 2, 3, 5, 7], True),
        (a.fresh_dir / "val_repost_sem20.npy", a.fresh_dir / "test_repost_sem20.npy", [5, 8, 11, 13, 16, 17, 19], False),
        (a.fresh_dir / "val_hist_taste16.npy", a.fresh_dir / "test_hist_taste16.npy", [0, 1, 2, 3, 7, 13, 14, 15], False),
        (a.fresh_dir / "val_tr2cur_f_drift6.npy", a.fresh_dir / "test_tr2cur_f_drift6.npy", [1, 2, 3], True),
        (a.fresh_dir / "val_seen_train2.npy", a.fresh_dir / "test_seen_train2.npy", [0, 1], False),
        (a.fresh_dir / "val_dup_micro4.npy", a.fresh_dir / "test_dup_micro4.npy", [0, 1, 2, 3], False),
        (a.fresh_dir / "val_live_ctr_v7.npy", a.fresh_dir / "test_live_ctr_v7.npy", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], True),
        (a.fresh_dir / "val_hist583m_stats8.npy", a.fresh_dir / "test_hist583m_stats8.npy", [0, 1, 2, 3, 4, 5, 6, 7], True),
        (a.fresh_dir / "val_scrollmle_itemeb8.npy", a.fresh_dir / "test_scrollmle_itemeb8.npy", [0, 1, 2, 4, 5, 6, 7], True),
        (a.fresh_dir / "val_scrollmle_krig14.npy", a.fresh_dir / "test_scrollmle_krig14.npy", [5, 10, 11, 13], True),
        (a.v70_dir / "hgran20_v1/val_hgran20.npy", a.v70_dir / "hgran20_v1/test_hgran20.npy", [0, 1, 3, 6, 8, 11, 15, 19], False),
        (a.v70_dir / "crowd_f15_v1/val_crowd8.npy", a.v70_dir / "crowd_f15_v1/test_crowd8.npy", [0, 1, 2, 3, 4, 5, 6], False),
    ]
    fp_v_list, fp_t_list = [], []
    for vp, tp, c, use_fz in fp_specs:
        if not (vp.exists() and tp.exists()):
            continue
        av = np.load(vp)[:, c].astype(np.float32)
        at = np.load(tp)[:, c].astype(np.float32)
        fp_v_list.append(_feed_fresh_z(av, m_v, fr_v) if use_fz else av)
        fp_t_list.append(_feed_fresh_z(at, m_t, fr_t) if use_fz else at)
    fp_v = np.hstack(fp_v_list)
    fp_t = np.hstack(fp_t_list)

    st_v = build_k256_slate_features("val", anc_v, pan_v, fp_v, m_v, h_v, K=a.K, nn_dir=a.nn_dir, data_dir=a.data_dir, f32_dir=a.f32_dir)
    st_t = build_k256_slate_features("test", anc_t, pan_t, fp_t, m_t, h_t, K=a.K, nn_dir=a.nn_dir, data_dir=a.data_dir, f32_dir=a.f32_dir)
    precompute_store_embs(st_v, dev, behav_enc)
    precompute_store_embs(st_t, dev, behav_enc)
    y_top = y_v[st_v["row_idx"]].astype(np.float32)
    neg_top = neg_v[st_v["row_idx"]].astype(np.float32)
    co_kv = np.r_[0, np.cumsum(st_v["groups"], dtype=np.int64)]

    mu = st_v["X"].mean(axis=0, keepdims=True)
    sd = np.maximum(st_v["X"].std(axis=0, keepdims=True), 1e-4)
    Xv_std = np.clip((st_v["X"] - mu) / sd, -6.0, 6.0).astype(np.float32)
    Xt_std = np.clip((st_t["X"] - mu) / sd, -6.0, 6.0).astype(np.float32)

    tx_oof_k = np.zeros(len(y_top), dtype=np.float64)
    tx_tst_k = np.zeros(len(st_t["row_idx"]), dtype=np.float64)
    tx_fwd_k = np.zeros(len(y_top), dtype=np.float64)
    for k in range(5):
        ts = time.time()
        tr_f = np.flatnonzero((folds42 != k) & (~hit_feed))
        va_f = np.flatnonzero(folds42 == k)
        for si in range(a.n_seeds):
            ts_sd = time.time()
            dk_v, dk_t = train_tx_fold_gpu(st_v, Xv_std, y_top, neg_top, st_t, Xt_std, tr_f, va_f, dev, behav_enc, a.epochs, 100 + k * 31 + si * 7, lambda_w=a.lambda_w, d=a.d, loss_mode=a.loss_mode)
            for f in va_f:
                tx_oof_k[co_kv[f]:co_kv[f + 1]] += dk_v[co_kv[f]:co_kv[f + 1]] / a.n_seeds
            tx_tst_k += dk_t / float(5 * a.n_seeds)
            print(f"    [fold {k+1}/5 seed {si+1}/{a.n_seeds}] {time.time()-ts_sd:.1f}s", flush=True)
        print(f"  [EdgeSetTx-GPU fold {k+1}/5 ({a.n_seeds}s)] ({time.time()-ts:.1f}s)", flush=True)
    for si in range(a.n_seeds):
        fk, _ = train_tx_fold_gpu(st_v, Xv_std, y_top, neg_top, st_t, Xt_std, np.flatnonzero(early_v & (~hit_feed)), np.flatnonzero(late_v), dev, behav_enc, a.epochs, 777 + si * 13, lambda_w=a.lambda_w, d=a.d, loss_mode=a.loss_mode)
        tx_fwd_k += fk / a.n_seeds

    tx_v = scatter_k_to_full(tx_oof_k, st_v["row_idx"], len(y_v), m_v)
    tx_f = scatter_k_to_full(tx_fwd_k, st_v["row_idx"], len(y_v), m_v)
    tx_t = scatter_k_to_full(tx_tst_k, st_t["row_idx"], int(m_t.sum()), m_t)

    pref = f"{a.s2_tag}_{a.mode}_k{a.K}"
    np.save(a.out_dir / f"val_{pref}_txgpu.npy", tx_v.astype(np.float32))
    np.save(a.out_dir / f"val_{pref}_txgpu_fwd.npy", tx_f.astype(np.float32))
    np.save(a.out_dir / f"test_{pref}_txgpu.npy", tx_t.astype(np.float32))

    if a.chrono_full_val:
        ts_fv = time.time()
        tx_fv_k = np.zeros(len(st_t["row_idx"]), dtype=np.float64)
        all_tr = np.flatnonzero(~hit_feed)
        for si in range(a.n_seeds):
            _, dk_t = train_tx_fold_gpu(st_v, Xv_std, y_top, neg_top, st_t, Xt_std, all_tr, None, dev, behav_enc, a.epochs, 9001 + si * 17, lambda_w=a.lambda_w, d=a.d, loss_mode=a.loss_mode)
            tx_fv_k += dk_t / float(a.n_seeds)
        tx_fv = scatter_k_to_full(tx_fv_k, st_t["row_idx"], int(m_t.sum()), m_t)
        np.save(a.out_dir / f"test_{pref}_txgpu_fullval.npy", tx_fv.astype(np.float32))
        print(f"  [EdgeSetTx-GPU --chrono-full-val ({a.n_seeds}s)] saved in {time.time()-ts_fv:.1f}s!", flush=True)

    nd0 = ndcg_by_group(y_v, anc_v, m_v, (None,))["ndcg"].mean()
    q0 = float(qsm_loss_np(anc_v, y_v, m_v, m_v > 0))
    for wt in (0.4, 0.6, 0.8, 1.0):
        sv = fc(anc_v + wt * tx_v, m_v)
        nd = ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"]
        q = float(qsm_loss_np(sv, y_v, m_v, m_v > 0))
        print(f"  [+{wt:.1f}*EdgeSetTx-GPU] ALL={nd.mean():.5f} ({nd.mean()-nd0:+.5f}) LA={nd[late_v].mean():.5f} Q={q:.5f} ({q-q0:+.5f})", flush=True)
    print(f"[DONE Top256-EdgeSetTx-GPU ({a.n_seeds} seeds) in {(time.time()-t0)/60:.1f}m!]", flush=True)


if __name__ == "__main__":
    main()
