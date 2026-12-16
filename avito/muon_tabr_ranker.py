"""MuonTabR Ranker: GPU-Resident High-Speed Hybrid Transformer Ranker!

Fuses EVERY verified Stage-1 breakthrough from hivaze (0.4029 val / 0.3953 LB with ZERO cp5)
with our exact float32 f1..f5 physics + Multi-Family Super-Teacher Distillation:
  1. TabR-style Top-16 HistoryRetrieval (MLP(k_i - k_j) + event_type/source/recency + learned sink, zero-init out)
  2. GatedAttention (elementwise sigmoid query gate) with separate K & V matrices for Muon orthogonalization
  3. 2x interleaved [GatedCrossAttn(c -> [u, h], cos_bias) -> GatedSetAttn(c)] over 1-layer encoded [u, h_0..255]
  4. Exact 63 on-the-fly dense cols (incl. is_user0, is_user0*log1p(H), 13 cat-affinity, 16 hist-sim, 10 feed-rel)
     + 5 exact f5_physics cols (phi(f5), boundary flags) + view precomputed cols (full_luo / poplight / full_g16)
     + optional exact quantile knot embeddings ([56, 64, 62, 64, 62])
  5. Pure Listwise Softmax CE with EQUAL WEIGHT PER FEED (sum_feeds / max_feeds)
     + Ensemble Soft-Target Distillation: target = (1 - w_t) * clicks/n_clicks + w_t * softmax(teacher)
     + Listwise Production-Order Aux Head: softmax(-pos / 10) weighted by (1 - p_random), annealed 0.5 -> 0.1
  6. Exact Muon (Newton-Schulz + match_rms_adamw) + AdamW + WSD (1 - sqrt cooldown) + 2% Random-Order Cooldown
  7. Optional GPU Pseudo-Feeds on plateau steps (--pseudo-ratio, --pseudo-w) from user histories!
  8. Zero-spike GPU-resident SplitGPU (~31 GB VRAM for full train, ~55 min per 10-epoch d=192 run on RTX 6000 Ada!)
     with clean CPU-RAM fallback (--storage cpu) if sharing VRAM.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from avito.megaranker import KNOT_MULT
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_opt import WSDSchedule, build_muon_adamw, set_lr

N_CATEGORIES = 54
N_EVENT_TYPES = 10
N_EVENT_SOURCES = 31
MAX_HISTORY = 256
EMBEDDING_DIM = 128
SIZE_STEP = 16
HISTORY_STEP = 64
PADDING_LOGIT = -1e4
PROD_DOM, RAND_DOM, VAL_DOM = 0, 1, 2

# View definitions:
#   full_luo: covis3 (3) + luo5 (5) + ctx20 (20) = 28 inputs; rank_and_z on invd20 (0) and all_luo (3) -> +4 = 32 dense
#   poplight: ctx20 (20) + xp_imp_c50 (1) = 21 inputs; no extra rank_and_z -> 21 dense
#   full_g16: covis3 (3) + xp_imp_c50 (1) + ctx20 (20) + g16 (16) = 40 inputs; rank_and_z on invd20 (0) -> +2 = 42 dense
VIEW_SPECS = {
    "full_luo": dict(n_inputs=28, ranked_idx=(0, 3), drop_raw_idx=()),
    "poplight": dict(n_inputs=21, ranked_idx=(), drop_raw_idx=()),
    "pure_content": dict(n_inputs=20, ranked_idx=(), drop_raw_idx=()),
    "full_g16": dict(n_inputs=40, ranked_idx=(0,), drop_raw_idx=()),
    "full_luo_g16": dict(n_inputs=45, ranked_idx=(0, 3), drop_raw_idx=()),
    "full_luo_pre2": dict(n_inputs=34, ranked_idx=(0, 3, 30, 31), drop_raw_idx=()),
    "poplight_pre2": dict(n_inputs=27, ranked_idx=(23, 24), drop_raw_idx=()),
    "full_g16_pre2": dict(n_inputs=46, ranked_idx=(0, 26, 27), drop_raw_idx=()),
    "full_luo_g16_pre2": dict(n_inputs=51, ranked_idx=(0, 3, 31, 32), drop_raw_idx=()),
    "full_luo_pre2_v2": dict(n_inputs=34, ranked_idx=(0, 3, 30, 31, 32), drop_raw_idx=(30, 31, 32)),
}
CTX20_SLICE = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]  # excludes col 10 (centrality)


def unit_length(v: Tensor) -> Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def full_precision(t: Tensor):
    return torch.autocast(t.device.type, enabled=False)


# -----------------------------------------------------------------------------
# Model Blocks (exact hivaze GatedAttention + HistoryRetrieval + FP32 Head)
# -----------------------------------------------------------------------------
class GatedAttention(nn.Module):
    """Multi-head attention with separate K/V matrices (for Muon) + query sigmoid gate + optional cosine or pairwise edge prior."""

    def __init__(self, d: int, n_heads: int, dropout: float, similarity_bias: bool = False, edge_channels: int = 0):
        super().__init__()
        self.n_heads = n_heads
        self.dropout = dropout
        self.query = nn.Linear(d, d)
        self.key = nn.Linear(d, d)
        self.value = nn.Linear(d, d)
        self.output = nn.Linear(d, d)
        self.gate = nn.Linear(d, d)
        if similarity_bias:
            self.similarity_scale = nn.Parameter(torch.linspace(0.0, 8.0, n_heads))
        if edge_channels > 0:
            self.edge_proj = nn.Linear(edge_channels, n_heads, bias=False)
            nn.init.zeros_(self.edge_proj.weight)

    def forward(
        self,
        x: Tensor,
        context: Tensor,
        context_mask: Tensor,
        bias: Tensor | None = None,
        edge_feat: Tensor | None = None,
    ) -> Tensor:
        B, N, D = x.shape
        K = context.shape[1]
        h = self.n_heads
        q = self.query(x).view(B, N, h, D // h).transpose(1, 2)
        k = self.key(context).view(B, K, h, D // h).transpose(1, 2)
        v = self.value(context).view(B, K, h, D // h).transpose(1, 2)
        if edge_feat is not None and hasattr(self, "edge_proj"):
            attn_mask = self.edge_proj(edge_feat).permute(0, 3, 1, 2)
            attn_mask = attn_mask.masked_fill(~context_mask[:, None, None, :], float("-inf")).to(q.dtype)
        elif bias is not None and hasattr(self, "similarity_scale"):
            attn_mask = bias[:, None] * self.similarity_scale[None, :, None, None]
            attn_mask = attn_mask.masked_fill(~context_mask[:, None, None, :], float("-inf")).to(q.dtype)
        else:
            attn_mask = context_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0)
        out = out * torch.sigmoid(self.gate(x)).view(B, N, h, D // h).transpose(1, 2)
        return self.output(out.transpose(1, 2).reshape(B, N, D))


class SwiGLUFFN(nn.Module):
    def __init__(self, d: int, ffn_mult: int = 2, dropout: float = 0.1):
        super().__init__()
        h = max(64, ((int(d * ffn_mult * 2 / 3) + 31) // 32) * 32)
        self.w12 = nn.Linear(d, 2 * h)
        self.w3 = nn.Linear(h, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class GatedTransformerBlock(nn.Module):
    def __init__(
        self,
        d: int,
        n_heads: int,
        dropout: float,
        ffn_mult: int = 2,
        similarity_bias: bool = False,
        edge_channels: int = 0,
        use_swiglu: bool = False,
        init_edge_ch0_sim: bool = False,
    ):
        super().__init__()
        self.norm_query = nn.LayerNorm(d)
        self.norm_context = nn.LayerNorm(d)
        self.attention = GatedAttention(d, n_heads, dropout, similarity_bias=similarity_bias, edge_channels=edge_channels)
        if init_edge_ch0_sim and edge_channels > 0 and hasattr(self.attention, "edge_proj"):
            with torch.no_grad():
                self.attention.edge_proj.weight[:, 0].copy_(torch.linspace(0.0, 8.0, n_heads))
        self.norm_ffn = nn.LayerNorm(d)
        if use_swiglu:
            self.ffn: nn.Module = SwiGLUFFN(d, ffn_mult=ffn_mult, dropout=dropout)
        else:
            self.ffn = nn.Sequential(
                nn.Linear(d, ffn_mult * d),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(ffn_mult * d, d),
            )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: Tensor,
        context_mask: Tensor,
        context: Tensor | None = None,
        bias: Tensor | None = None,
        edge_feat: Tensor | None = None,
    ) -> Tensor:
        q = self.norm_query(x)
        kv = q if context is None else self.norm_context(context)
        x = x + self.dropout(self.attention(q, kv, context_mask, bias, edge_feat))
        return x + self.dropout(self.ffn(self.norm_ffn(x)))


class HistoryRetrieval(nn.Module):
    """TabR-style Top-K history neighbor retrieval with key-difference MLP + learned sink + zero-init output."""

    KEY_DIM = 64
    N_RECENCY_BUCKETS = 9

    def __init__(self, d: int, n_slots: int = 16, dropout: float = 0.1):
        super().__init__()
        self.n_slots = n_slots
        self.key = nn.Linear(EMBEDDING_DIM, self.KEY_DIM, bias=False)
        self.similarity_scale = nn.Parameter(torch.tensor(4.0))
        self.type_bias = nn.Embedding(N_EVENT_TYPES + 1, 1)
        nn.init.zeros_(self.type_bias.weight)
        self.sink = nn.Parameter(torch.zeros(1))
        self.event_type = nn.Embedding(N_EVENT_TYPES + 1, d)
        self.event_source = nn.Embedding(N_EVENT_SOURCES, d)
        self.recency = nn.Embedding(self.N_RECENCY_BUCKETS, d)
        self.difference_in = nn.Linear(self.KEY_DIM, 128)
        self.difference_out = nn.Linear(128, d, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.value_norm = nn.LayerNorm(d)
        self.output = nn.Linear(d, d)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(
        self,
        candidate: Tensor,
        history: Tensor,
        history_has_emb: Tensor,
        event_type: Tensor,
        event_source: Tensor,
        cosine: Tensor,
        cand_no_emb: Tensor,
    ) -> Tensor:
        B, M, _ = candidate.shape
        K = history.shape[1]
        n_slots = min(self.n_slots, K)
        top, slot = cosine.float().masked_fill(~history_has_emb[:, None, :], -2.0).topk(n_slots, -1)
        valid = (top > -1.5) & ~cand_no_emb[..., None]

        ck = self.key(candidate)
        hk = self.key(history)
        flat = (slot + (torch.arange(B, device=candidate.device) * K)[:, None, None]).reshape(-1)
        nk = hk.reshape(B * K, -1)[flat].view(B, M, n_slots, -1)
        diff = ck[:, :, None, :] - nk
        nt = event_type.reshape(-1)[flat].view(B, M, n_slots)
        ns = event_source.reshape(-1)[flat].view(B, M, n_slots)
        bucket = torch.floor(torch.log2(1.0 + slot.float())).long().clamp_max(self.N_RECENCY_BUCKETS - 1)

        with full_precision(candidate):
            logit = -(diff.float() ** 2).sum(-1) + self.similarity_scale * top + self.type_bias(nt).squeeze(-1)
            logit = logit.masked_fill(~valid, float("-inf"))
            logit = torch.cat([self.sink.expand(B, M, 1), logit], -1)
            weight = torch.softmax(logit, -1)

        val = (
            self.event_type(nt)
            + self.event_source(ns)
            + self.recency(bucket)
            + self.difference_out(self.dropout(F.relu(self.difference_in(diff))))
        )
        val = self.value_norm(val)
        summary = (weight[..., 1:, None].to(val.dtype) * val).sum(2)
        return self.output(summary)


# -----------------------------------------------------------------------------
# On-the-Fly Dense Block (exact 63 hivaze cols + 5 f5_physics cols + view cols)
# -----------------------------------------------------------------------------
def _zscore(x: Tensor, w: Tensor, cnt: Tensor) -> Tensor:
    mu = (x * w).sum(1, keepdim=True) / cnt
    var = (((x - mu) * w) ** 2).sum(1, keepdim=True) / cnt
    return (x - mu) / (var.sqrt() + 1e-4)


def _pct_rank(x: Tensor, mask: Tensor, cnt: Tensor) -> Tensor:
    mine = x[:, :, None]
    other = x[:, None, :]
    real = mask[:, None, :]
    below = ((other < mine) & real).sum(-1).float()
    equal = ((other == mine) & real).sum(-1).float() - 1.0
    return (below + 0.5 * equal) / (cnt - 1.0).clamp_min(1.0)


@torch.no_grad()
def _history_centroids(batch: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Compute L2-normalized per-feed [h_rec85, h_rec95, h_tx90, h_last3] history centroids [B, D]."""
    hu = batch["hist_unit"].float()
    h_has = batch["hist_has_emb"].float()
    K = hu.shape[1]
    dev = hu.device
    idx = torch.arange(K, device=dev, dtype=torch.float32)
    w85 = (0.85 ** idx)[None, :] * h_has
    w95 = (0.95 ** idx)[None, :] * h_has
    tx_m = h_has * (batch["hist_et"] > 1).float()
    wtx = (0.90 ** idx)[None, :] * tx_m
    k3 = min(3, K)
    wl3_base = torch.tensor([1.0, 0.7, 0.5], device=dev, dtype=torch.float32)[:k3]
    wl3 = wl3_base[None, :] * h_has[:, :k3]
    h85 = unit_length(torch.einsum("bk,bkd->bd", w85, hu))
    h95 = unit_length(torch.einsum("bk,bkd->bd", w95, hu))
    htx = unit_length(torch.einsum("bk,bkd->bd", wtx, hu))
    hl3 = unit_length(torch.einsum("bk,bkd->bd", wl3, hu[:, :k3]))
    return h85, h95, htx, hl3


@torch.no_grad()
def compute_dense_block(
    batch: dict[str, Tensor],
    view_name: str,
    phi_knots: Tensor,
    st_drop_p: float = 0.0,
    training: bool = False,
    rich_feats: bool = False,
) -> Tensor:
    mask = batch["cand_mask"]
    w = mask.float()
    cnt = w.sum(1, keepdim=True).clamp_min(1.0)
    cols: list[Tensor] = []

    # 15: f1..f5 raw, z, pct
    num = batch["cand_num"]
    for k in range(5):
        x = num[..., k]
        cols += [x, _zscore(x, w, cnt), _pct_rank(x, mask, cnt)]

    # 5: exact f5_physics (phi5, f5==0, f5==1/62, f5==61/62, f2==0)
    f2, f5 = num[..., 1], num[..., 4]
    xf = (f5 * 62.0).clamp(0.0, 61.999)
    ki = xf.long()
    frac = xf - ki.float()
    phi5 = phi_knots[ki] + frac * (phi_knots[ki + 1] - phi_knots[ki])
    phi5 = torch.where(f5 > 0.0, phi5, torch.full_like(phi5, -1.0))
    cols += [
        phi5,
        (f5 == 0.0).float(),
        ((f5 - 1.0 / 62.0).abs() < 1e-5).float(),
        ((f5 - 61.0 / 62.0).abs() < 1e-5).float(),
        (f2 == 0.0).float(),
    ]

    # 2: embedding status
    no_emb = batch["cand_no_emb"].float()
    norm = batch["cand_emb"].norm(dim=-1)
    cols += [no_emb, torch.log1p(norm) * (1.0 - no_emb)]

    # 2: user cosine & scaled dot
    cos_u = torch.einsum("bmd,bd->bm", batch["cand_unit"], batch["user_unit"])
    dot_u = torch.einsum("bmd,bd->bm", batch["cand_emb"], batch["user_emb"]) / 1e4
    cols += [cos_u, dot_u]

    # 16: history cosine summaries (6) + per-event-type max (10)
    h_has = batch["hist_has_emb"]
    cos_h = torch.einsum("bmd,bkd->bmk", batch["cand_unit"], batch["hist_unit"])
    absent = torch.tensor(-1.5, device=cos_h.device)
    masked = torch.where(h_has[:, None, :], cos_h, absent)
    K = cos_h.shape[-1]
    n_val = h_has.float().sum(-1, keepdim=True)
    best = masked.max(-1).values
    best8 = masked[:, :, : min(8, K)].max(-1).values
    best32 = masked[:, :, : min(32, K)].max(-1).values
    mean_h = (cos_h * h_has[:, None, :]).sum(-1) / n_val.clamp_min(1.0)
    smax = torch.logsumexp(torch.where(h_has[:, None, :], 5.0 * cos_h, torch.tensor(-1e4, device=cos_h.device)), -1) / 5.0
    smax = torch.where(n_val > 0, smax - torch.log(n_val.clamp_min(1.0)) / 5.0, absent)
    top3 = masked.topk(min(3, K), dim=-1).values.mean(-1)
    cols += [best, best8, best32, mean_h, smax, top3]
    het = batch["hist_et"]
    for et in range(1, N_EVENT_TYPES + 1):
        ok_et = h_has & (het == et)
        cols.append(torch.where(ok_et[:, None, :], cos_h, absent).max(-1).values)

    # 13: category affinity with history
    same_cat = (batch["cand_cat"][:, :, None] == batch["hist_cat"][:, None, :]) & batch["hist_mask"][:, None, :]
    cat_cnt = same_cat.float().sum(-1)
    hlen = batch["hist_len"].float()[:, None]
    log_cc = torch.log1p(cat_cnt)
    cols += [log_cc, cat_cnt / hlen.clamp_min(1.0)]
    for et in range(1, N_EVENT_TYPES + 1):
        cols.append(torch.log1p((same_cat & (het == et)[:, None, :]).float().sum(-1)))
    slots = torch.arange(K, device=cos_h.device)
    newest = torch.where(same_cat, slots, K).min(-1).values.float()
    cols.append(torch.where(newest < K, 1.0 / (1.0 + newest), torch.zeros_like(newest)))

    # 3: feed context
    ccat = batch["cand_cat"]
    feed_share = ((ccat[:, :, None] == ccat[:, None, :]) & mask[:, None, :]).float().sum(-1) / cnt
    log_h = torch.log1p(hlen).expand_as(feed_share)
    cols += [feed_share, torch.log(cnt).expand_as(feed_share), log_h]

    # 10: feed-relative z & pct of top 5 signals
    for x in (cos_u, best, smax, top3, log_cc):
        cols += [_zscore(x, w, cnt), _pct_rank(x, mask, cnt)]

    # 2: anonymous user_id==0 flags
    anon = batch["is_anon"].float()[:, None].expand_as(feed_share)
    cols += [anon, anon * log_h]

    if rich_feats:
        # +32 causal zero-leakage GPU slate, category-relative, history-centroid, & diversity features!
        B_r, M_r = mask.shape
        dev_r = mask.device
        cu = batch["cand_unit"].float()
        c_ok = mask & (~batch["cand_no_emb"])
        eye_m = torch.eye(M_r, dtype=torch.bool, device=dev_r)[None, :, :]
        pair_ok = c_ok[:, :, None] & c_ok[:, None, :] & (~eye_m)
        cos_cc = torch.einsum("bmd,bnd->bmn", cu, cu)
        cos_cc_v = cos_cc.masked_fill(~pair_ok, -2.0)
        # 6: candidate-to-candidate embedding density (cc_max1, cc_max2, cc_mean, cc_cnt07, cc_sc_max, cc_dc_max)
        k2 = min(2, M_r)
        top2_cc = cos_cc_v.topk(k2, dim=-1).values
        cc_max1 = torch.where(top2_cc[..., 0] > -1.5, top2_cc[..., 0], torch.zeros_like(top2_cc[..., 0]))
        cc_max2 = (
            torch.where(top2_cc[..., 1] > -1.5, top2_cc[..., 1], torch.zeros_like(top2_cc[..., 1]))
            if k2 == 2
            else torch.zeros_like(cc_max1)
        )
        p_cnt = pair_ok.float().sum(-1).clamp_min(1.0)
        cc_mean = (cos_cc * pair_ok.float()).sum(-1) / p_cnt
        cc_cnt07 = torch.log1p(((cos_cc > 0.70) & pair_ok).float().sum(-1))
        sc_cc = (ccat[:, :, None] == ccat[:, None, :]) & pair_ok
        dc_cc = (ccat[:, :, None] != ccat[:, None, :]) & pair_ok
        sc_m = cos_cc.masked_fill(~sc_cc, -2.0).max(-1).values
        dc_m = cos_cc.masked_fill(~dc_cc, -2.0).max(-1).values
        cc_sc_max = torch.where(sc_m > -1.5, sc_m, torch.zeros_like(sc_m))
        cc_dc_max = torch.where(dc_m > -1.5, dc_m, torch.zeros_like(dc_m))
        cols += [cc_max1, cc_max2, cc_mean, cc_cnt07, cc_sc_max, cc_dc_max]

        # 10: within-category relative competition (mean-dev & gap-to-max for f1, f4, f5, cos_u, best)
        same_cat_f = (ccat[:, :, None] == ccat[:, None, :]) & mask[:, None, :]
        scf_w = same_cat_f.float()
        scf_cnt = scf_w.sum(-1).clamp_min(1.0)
        for sig in (num[..., 0], num[..., 3], num[..., 4], cos_u, best):
            c_mu = (scf_w * sig[:, None, :]).sum(-1) / scf_cnt
            c_mx = sig[:, None, :].expand(B_r, M_r, M_r).masked_fill(~same_cat_f, -1e4).max(-1).values
            c_mx = torch.where(mask, c_mx, sig)
            cols += [sig - c_mu, sig - c_mx]

        # 8: multi-scale history centroid & immediate-session cosines
        h85, h95, htx, hl3 = _history_centroids(batch)
        cos_h85 = torch.einsum("bmd,bd->bm", cu, h85)
        cos_h95 = torch.einsum("bmd,bd->bm", cu, h95)
        cos_htx = torch.einsum("bmd,bd->bm", cu, htx)
        cos_hl3 = torch.einsum("bmd,bd->bm", cu, hl3)
        c_h0 = masked[:, :, 0] if K > 0 else torch.full_like(cos_h85, -1.5)
        c_h1 = masked[:, :, 1] if K > 1 else torch.full_like(cos_h85, -1.5)
        c_h2 = masked[:, :, 2] if K > 2 else torch.full_like(cos_h85, -1.5)
        cols += [cos_h85, cos_h95, cos_htx, cos_hl3, c_h0, c_h1, c_h2, _zscore(cos_h85, w, cnt)]

        # 4: history category diversity & top1/top2 dominance
        h_oh = F.one_hot(batch["hist_cat"].clamp(0, N_CATEGORIES - 1), N_CATEGORIES).float() * batch["hist_mask"].float()[..., None]
        hc_hist = h_oh.sum(1)  # [B, C]
        hc_tot = hc_hist.sum(1, keepdim=True).clamp_min(1.0)
        hc_p = hc_hist / hc_tot
        h_ent = -(hc_p * torch.log(hc_p.clamp_min(1e-6))).sum(1, keepdim=True) / math.log(N_CATEGORIES)
        h_nuniq = torch.log1p((hc_hist > 0).float().sum(1, keepdim=True))
        top2_cat = hc_hist.topk(2, dim=-1)
        top1_id = top2_cat.indices[:, 0:1]
        top2_id = top2_cat.indices[:, 1:2]
        is_t1 = ((ccat == top1_id) & (top2_cat.values[:, 0:1] > 0)).float()
        is_t2 = ((ccat == top2_id) & (top2_cat.values[:, 1:2] > 0)).float()
        cols += [h_ent.expand_as(feed_share), h_nuniq.expand_as(feed_share), is_t1, is_t2]

        # 4: quality x relevance interactions, semantic centrality, & f2 group share
        e_fmean = unit_length((cu * c_ok.float()[..., None]).sum(1, keepdim=True))
        cos_fmean = (cu * e_fmean).sum(-1) * c_ok.float()
        f2_sh = (((f2[:, :, None] - f2[:, None, :]).abs() < 1e-5) & mask[:, None, :]).float().sum(-1) / cnt
        cols += [cos_u * f5, best * f5, cos_fmean, f2_sh]

    block = torch.stack(cols, -1)  # 68 (+32 if rich_feats) base cols

    # Precomputed inputs of view
    inp = batch["inputs"]
    if training and st_drop_p > 0.0:
        if view_name == "full_g16":
            # Full ad-stat cold-start dropout (fixes partial g16-only bug!):
            # 70% of drops simulate Level-1 Fully New (mask covis3 + xp_imp_c50 + g16 together, keeping ctx20 intact!),
            # 30% of drops simulate Level-2/3 partial cold-start (mask g16 only).
            u_drop = torch.rand(inp.shape[0], inp.shape[1], 1, device=inp.device)
            drop_g16 = u_drop < st_drop_p
            drop_all_id = u_drop < (0.70 * st_drop_p)
            keep_id = (~drop_all_id).float()
            keep_g16 = (~drop_g16).float()
            inp = torch.cat([inp[..., :4] * keep_id, inp[..., 4:-16], inp[..., -16:] * keep_g16], dim=-1)
        elif "g16" in view_name:
            keep = (torch.rand(inp.shape[0], inp.shape[1], 1, device=inp.device) >= st_drop_p).float()
            inp = torch.cat([inp[..., :-16], inp[..., -16:] * keep], dim=-1)
        elif view_name == "poplight":
            # Staleness dropout on train-only xp_imp_c50 (last col) so poplight stays 100% lag-proof on Private!
            keep = (torch.rand(inp.shape[0], inp.shape[1], 1, device=inp.device) >= st_drop_p).float()
            inp = torch.cat([inp[..., :-1], inp[..., -1:] * keep], dim=-1)
    spec = VIEW_SPECS[view_name]
    drop_set = set(spec["drop_raw_idx"])
    if drop_set:
        keep_idx = [j for j in range(spec["n_inputs"]) if j not in drop_set]
        extra_parts = [inp[..., keep_idx]]
    else:
        extra_parts = [inp]
    rel = []
    for j in spec["ranked_idx"]:
        rel += [_pct_rank(inp[..., j], mask, cnt), _zscore(inp[..., j], w, cnt)]
    if rel:
        extra_parts.append(torch.stack(rel, -1))
    block = torch.cat([block] + extra_parts, -1)
    return torch.nan_to_num(block, nan=0.0, posinf=0.0, neginf=0.0)


def view_n_dense(view_name: str, rich_feats: bool = False) -> int:
    spec = VIEW_SPECS[view_name]
    return (100 if rich_feats else 68) + spec["n_inputs"] - len(spec["drop_raw_idx"]) + 2 * len(spec["ranked_idx"])


# -----------------------------------------------------------------------------
# Main MuonTabR Ranker
# -----------------------------------------------------------------------------
class MuonTabRRanker(nn.Module):
    def __init__(
        self,
        view_name: str = "full_luo",
        d_model: int = 192,
        n_heads: int = 4,
        n_history_layers: int = 1,
        n_blocks: int = 2,
        ffn_mult: int = 2,
        dropout: float = 0.1,
        retrieval_slots: int = 16,
        use_knots: bool = False,
        use_plr: bool = False,
        tabm_k: int = 1,
        edge_bias: bool = False,
        rich_feats: bool = False,
        cross_edge: bool = False,
        use_swiglu: bool = False,
        st_drop: float = 0.25,
        n_finetune_extras: int = 0,
        phi_knots: np.ndarray | None = None,
    ):
        super().__init__()
        n_dense = view_n_dense(view_name, rich_feats=bool(rich_feats))
        self.cfg = dict(
            view_name=view_name,
            d_model=d_model,
            n_heads=n_heads,
            n_history_layers=n_history_layers,
            n_blocks=n_blocks,
            ffn_mult=ffn_mult,
            dropout=dropout,
            retrieval_slots=retrieval_slots,
            use_knots=use_knots,
            use_plr=use_plr,
            tabm_k=tabm_k,
            edge_bias=edge_bias,
            rich_feats=bool(rich_feats),
            cross_edge=bool(cross_edge),
            use_swiglu=bool(use_swiglu),
            st_drop=st_drop,
            n_finetune_extras=n_finetune_extras,
        )
        self.view_name = view_name
        self.use_knots = use_knots
        self.use_plr = use_plr
        self.tabm_k = int(tabm_k)
        self.edge_bias = bool(edge_bias)
        self.rich_feats = bool(rich_feats)
        self.cross_edge = bool(cross_edge)
        self.use_swiglu = bool(use_swiglu)
        self.st_drop = st_drop
        self.inference_domain = RAND_DOM

        if phi_knots is None:
            phi_knots = np.linspace(0.0, 1.0, 63, dtype=np.float32)
        self.register_buffer("phi_knots", torch.tensor(phi_knots, dtype=torch.float32))
        self.register_buffer("knot_mult", torch.tensor(KNOT_MULT, dtype=torch.float32))
        self.register_buffer("dense_mean", torch.zeros(n_dense))
        self.register_buffer("dense_std", torch.ones(n_dense))

        d = d_model
        self.category = nn.Embedding(N_CATEGORIES, d)
        self.candidate_content = nn.Linear((5 if self.rich_feats else 2) * EMBEDDING_DIM, d)
        self.candidate_missing_vec = nn.Parameter(torch.zeros(d))
        self.dense_mlp = nn.Sequential(nn.Linear(n_dense, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.candidate_norm = nn.LayerNorm(d)

        if use_knots:
            self.fbins = nn.ModuleList([nn.Embedding(68, d // 4) for _ in range(5)])
            self.fbin_proj = nn.Linear(5 * (d // 4), d)
            nn.init.zeros_(self.fbin_proj.weight)
            nn.init.zeros_(self.fbin_proj.bias)

        if use_plr:
            # Periodic Linear Embeddings (Gorishniy et al.): learnable sinusoidal multi-frequency basis on ALL dense cols!
            self.plr_k = 8
            self.plr_freq = nn.Parameter(torch.randn(n_dense, self.plr_k) * 0.25)
            self.plr_proj = nn.Sequential(nn.Linear(n_dense * 2 * self.plr_k, d), nn.SiLU(), nn.Linear(d, d))
            nn.init.zeros_(self.plr_proj[2].weight)
            nn.init.zeros_(self.plr_proj[2].bias)

        self.retrieval = HistoryRetrieval(d, retrieval_slots, dropout)
        self.domain = nn.Embedding(3, d)
        nn.init.normal_(self.domain.weight, std=0.02)

        self.user_content = nn.Linear(EMBEDDING_DIM, d)
        self.history_content = nn.Linear(EMBEDDING_DIM, d)
        self.history_missing_vec = nn.Parameter(torch.zeros(d))
        self.event_type = nn.Embedding(N_EVENT_TYPES + 1, d)
        self.event_source = nn.Embedding(N_EVENT_SOURCES, d)
        self.recency = nn.Embedding(MAX_HISTORY, d)
        self.history_norm = nn.LayerNorm(d)

        self.history_encoder = nn.ModuleList(
            GatedTransformerBlock(d, n_heads, dropout, ffn_mult, use_swiglu=self.use_swiglu)
            for _ in range(n_history_layers)
        )
        self.cross_blocks = nn.ModuleList(
            GatedTransformerBlock(
                d,
                n_heads,
                dropout,
                ffn_mult,
                similarity_bias=not self.cross_edge,
                edge_channels=6 if self.cross_edge else 0,
                use_swiglu=self.use_swiglu,
                init_edge_ch0_sim=self.cross_edge,
            )
            for _ in range(n_blocks)
        )
        self.set_blocks = nn.ModuleList(
            GatedTransformerBlock(
                d,
                n_heads,
                dropout,
                ffn_mult,
                edge_channels=8 if self.edge_bias else 0,
                use_swiglu=self.use_swiglu,
            )
            for _ in range(n_blocks)
        )

        if self.tabm_k > 1:
            # TabM_mini (ICLR 2025 BatchEnsemble head): 1.0 + delta parameterization so AdamW WD decays toward identity 1.0!
            self.head = None
            self.head_norm = nn.LayerNorm(d)
            self.tabm_dr = nn.Parameter(torch.empty(self.tabm_k, d).normal_(0.0, 0.25))
            self.tabm_fc1 = nn.Linear(d, d)
            self.tabm_ds = nn.Parameter(torch.empty(self.tabm_k, d).normal_(0.0, 0.25))
            self.tabm_out = nn.Parameter(torch.empty(self.tabm_k, d).normal_(0.0, 1.0 / math.sqrt(d)))
            self.tabm_bias = nn.Parameter(torch.zeros(self.tabm_k))
        else:
            self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.position_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.wide = nn.Linear(n_dense, 1)

        self.finetune_mlp = None
        if n_finetune_extras > 0:
            self.finetune_mlp = nn.Sequential(
                nn.Linear(n_finetune_extras, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
            )
            nn.init.zeros_(self.finetune_mlp[2].weight)
            nn.init.zeros_(self.finetune_mlp[2].bias)

    def set_dense_scaling(self, mean: Tensor, std: Tensor) -> None:
        self.dense_mean.copy_(mean)
        self.dense_std.copy_(std.clamp_min(1e-3))

    def use_validation_domain(self) -> None:
        with torch.no_grad():
            self.domain.weight[VAL_DOM] = self.domain.weight[RAND_DOM]
        self.inference_domain = VAL_DOM

    def dense_features(self, batch: dict[str, Tensor]) -> Tensor:
        return compute_dense_block(
            batch,
            self.view_name,
            self.phi_knots,
            st_drop_p=self.st_drop,
            training=self.training,
            rich_feats=self.rich_feats,
        )

    def _domain_vec(self, batch: dict[str, Tensor]) -> Tensor:
        mix = batch.get("domain_mix")
        if mix is None:
            B = batch["cand_mask"].shape[0]
            mix = F.one_hot(torch.full((B,), self.inference_domain, device=batch["cand_mask"].device), 3).float()
        return (mix.float() @ self.domain.weight)[:, None, :]

    def _context(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        hist = batch["hist_unit"]
        B, K = hist.shape[:2]
        user = self.user_content(batch["user_unit"])[:, None, :]
        tok = (
            self.history_content(hist)
            + self.event_type(batch["hist_et"])
            + self.event_source(batch["hist_es"])
            + self.category(batch["hist_cat"])
            + self.recency(torch.arange(K, device=hist.device))[None]
            + (~batch["hist_has_emb"])[..., None].float() * self.history_missing_vec
        )
        tok = self.history_norm(tok)
        ctx = torch.cat([user, tok], dim=1)
        cmask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=hist.device), batch["hist_mask"]], dim=1)
        for blk in self.history_encoder:
            ctx = blk(ctx, cmask)
        return ctx, cmask

    def forward(
        self,
        batch: dict[str, Tensor],
        dense: Tensor | None = None,
        with_position_scores: bool = False,
        skip_set: bool = False,
        return_members: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        if dense is None:
            dense = self.dense_features(batch)
        dense = ((dense - self.dense_mean) / self.dense_std).clamp(-6.0, 6.0)
        cand, user = batch["cand_unit"], batch["user_unit"]

        if self.rich_feats:
            with torch.no_grad():
                c_ok_w = (batch["cand_mask"] & (~batch["cand_no_emb"])).float()[..., None]
                c_cnt = c_ok_w.sum(dim=1, keepdim=True).clamp_min(1.0)
                e_fmean = (cand.float() * c_ok_w).sum(dim=1, keepdim=True) / c_cnt
                h85, _, htx, _ = _history_centroids(batch)
                cand_in = torch.cat(
                    [
                        cand,
                        (cand.float() - e_fmean).to(cand.dtype),
                        cand * user[:, None, :],
                        cand * h85[:, None, :].to(cand.dtype),
                        cand * htx[:, None, :].to(cand.dtype),
                    ],
                    dim=-1,
                )
            tok = self.candidate_content(cand_in)
        else:
            tok = self.candidate_content(torch.cat([cand, cand * user[:, None, :]], dim=-1))
        tok = (
            tok
            + self.category(batch["cand_cat"])
            + self.dense_mlp(dense)
            + batch["cand_no_emb"][..., None].float() * self.candidate_missing_vec
        )
        if self.use_knots:
            bins = (batch["cand_num"] * self.knot_mult).round().long().clamp(0, 67)
            tok = tok + self.fbin_proj(torch.cat([self.fbins[k](bins[..., k]) for k in range(5)], dim=-1))
        if self.use_plr:
            ang = (2.0 * math.pi) * dense.unsqueeze(-1) * self.plr_freq[None, None, :, :]
            plr = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).flatten(-2)
            tok = tok + self.plr_proj(plr)
        tok = self.candidate_norm(tok)
        dom = self._domain_vec(batch)
        tok = tok + dom
        if self.finetune_mlp is not None:
            tok = tok + self.finetune_mlp(batch["finetune_extras"])

        ctx, cmask = self._context(batch)
        cos_h = torch.einsum("bmd,bkd->bmk", cand, batch["hist_unit"]) * batch["hist_has_emb"][:, None, :]
        tok = tok + self.retrieval(
            cand, batch["hist_unit"], batch["hist_has_emb"], batch["hist_et"], batch["hist_es"], cos_h, batch["cand_no_emb"]
        )
        prior = torch.cat([torch.einsum("bmd,bd->bm", cand, user)[..., None], cos_h], dim=-1)
        cross_edge_feat = None
        if self.cross_edge:
            with torch.no_grad():
                B_c, M_c, K_c = cos_h.shape
                hm_f = batch["hist_mask"].float()
                sc_ch = ((batch["cand_cat"][:, :, None] == batch["hist_cat"][:, None, :]) & batch["hist_mask"][:, None, :]).float()
                tx_ch = ((batch["hist_et"] > 1).float() * hm_f)[:, None, :].expand(B_c, M_c, K_c)
                ck_ch = ((batch["hist_et"] == 1).float() * hm_f)[:, None, :].expand(B_c, M_c, K_c)
                rec_v = (1.0 / (1.0 + torch.arange(K_c, device=cand.device, dtype=torch.float32) / 4.0))[None, None, :]
                rec_ch = (rec_v * hm_f[:, None, :]).expand(B_c, M_c, K_c)
                z_u = torch.zeros((B_c, M_c, 1), device=cand.device, dtype=torch.float32)
                o_u = torch.ones((B_c, M_c, 1), device=cand.device, dtype=torch.float32)
                cross_edge_feat = torch.stack(
                    [
                        prior.float(),
                        torch.cat([z_u, sc_ch], dim=-1),
                        torch.cat([z_u, tx_ch], dim=-1),
                        torch.cat([z_u, ck_ch], dim=-1),
                        torch.cat([z_u, rec_ch], dim=-1),
                        torch.cat([o_u, torch.zeros((B_c, M_c, K_c), device=cand.device, dtype=torch.float32)], dim=-1),
                    ],
                    dim=-1,
                )
        edge_feat = None
        if self.edge_bias and not skip_set:
            with torch.no_grad():
                num_f = batch["cand_num"].float()
                f1, f2, f3, f4, f5 = num_f[..., 0], num_f[..., 1], num_f[..., 2], num_f[..., 3], num_f[..., 4]
                cos_cc = torch.einsum("bmd,bnd->bmn", cand.float(), cand.float())
                same_cat = (batch["cand_cat"][:, :, None] == batch["cand_cat"][:, None, :]).float()
                same_f2 = ((f2[:, :, None] - f2[:, None, :]).abs() < 1e-5).float()
                same_f1 = ((f1[:, :, None] - f1[:, None, :]).abs() < 1e-5).float()
                same_f3 = ((f3[:, :, None] - f3[:, None, :]).abs() < 1e-5).float()
                df1 = (f1[:, :, None] - f1[:, None, :]).clamp(-3.0, 3.0)
                df4 = (f4[:, :, None] - f4[:, None, :]).clamp(-3.0, 3.0)
                df5 = (f5[:, :, None] - f5[:, None, :]).clamp(-1.0, 1.0)
                edge_feat = torch.stack([cos_cc, same_cat, same_f2, same_f1, same_f3, df1, df4, df5], dim=-1)
        for cross, set_blk in zip(self.cross_blocks, self.set_blocks):
            if cross_edge_feat is not None:
                tok = cross(tok, cmask, ctx, edge_feat=cross_edge_feat)
            else:
                tok = cross(tok, cmask, ctx, prior)
            if not skip_set:
                tok = set_blk(tok, batch["cand_mask"], edge_feat=edge_feat)
        tok = tok + dom

        with full_precision(tok):
            wide = self.wide(dense.float()).squeeze(-1)
            if self.tabm_k > 1:
                hn = self.head_norm(tok.float())
                z = F.gelu(self.tabm_fc1(hn.unsqueeze(-2) * (1.0 + self.tabm_dr))) * (1.0 + self.tabm_ds)
                members = (z * self.tabm_out).sum(-1) + self.tabm_bias + wide.unsqueeze(-1)
                score = members if return_members else members.mean(dim=-1)
            else:
                score = self.head(tok.float()).squeeze(-1) + wide
        if with_position_scores:
            with full_precision(tok):
                pos_score = self.position_head(tok.float()).squeeze(-1)
            return score.float(), pos_score.float()
        return score.float()


# -----------------------------------------------------------------------------
# Exact Listwise Losses (Equal Weight per Feed + Distillation + Prod Pos Aux)
# -----------------------------------------------------------------------------
def distillation_target(clicks: Tensor, teacher_scores: Tensor, mask: Tensor, teacher_weight: float) -> Tensor:
    t_prob = torch.softmax(teacher_scores.masked_fill(~mask, PADDING_LOGIT), dim=1) * mask
    n_clicks = clicks.sum(1, keepdim=True)
    return (1.0 - teacher_weight) * clicks / n_clicks.clamp_min(1.0) + teacher_weight * t_prob * (n_clicks > 0)


def equal_feed_listwise_loss(scores: Tensor, target: Tensor, mask: Tensor, max_feeds: int) -> Tensor:
    log_p = torch.log_softmax(scores.masked_fill(~mask, PADDING_LOGIT), dim=1)
    mass = target.sum(1)
    has_t = (mass > 0).float()
    per_feed = -(target * log_p).sum(1) / mass.clamp_min(1.0)
    return (per_feed * has_t).sum() / float(max_feeds)


def prod_order_aux_loss(
    pos_scores: Tensor,
    positions: Tensor,
    mask: Tensor,
    feed_weight: Tensor,
    temperature: float,
    weight: float,
    max_feeds: int = 512,
) -> Tensor:
    if weight <= 0.0:
        return torch.zeros((), device=pos_scores.device)
    target = torch.softmax((-positions.float() / temperature).masked_fill(~mask, PADDING_LOGIT), dim=1) * mask
    log_p = torch.log_softmax(pos_scores.masked_fill(~mask, PADDING_LOGIT), dim=1)
    per_feed = -(target * log_p).sum(1)
    # Divide by max_feeds (not feed_weight.sum()) so random exploration batches (feed_weight ~ 0) stay ~0!
    return weight * (per_feed * feed_weight).sum() / float(max(1, max_feeds))


# -----------------------------------------------------------------------------
# Fast GPU-Resident (Zero-Spike) or CPU-RAM Split Container
# -----------------------------------------------------------------------------
def plan_bucket_batches(
    feed_sizes: np.ndarray,
    feed_ids: np.ndarray,
    max_candidates: int = 32768,
    max_feeds: int = 512,
    shuffle: bool = False,
    rng: np.random.Generator | None = None,
) -> list[np.ndarray]:
    feed_ids = np.asarray(feed_ids, dtype=np.int64)
    padded = ((feed_sizes[feed_ids] + SIZE_STEP - 1) // SIZE_STEP) * SIZE_STEP
    batches = []
    for sz in np.unique(padded):
        bkt = feed_ids[padded == sz]
        if shuffle:
            bkt = rng.permutation(bkt)
        per_b = int(max(1, min(max_feeds, max_candidates // int(sz))))
        batches += [bkt[i : i + per_b] for i in range(0, len(bkt), per_b)]
    if shuffle:
        batches = [batches[k] for k in rng.permutation(len(batches))]
    return batches


def _build_view_inputs_fp16(
    split: str, view_name: str, hfeat_dir: Path, g16_dir: Path | None, storage_dev: torch.device, n_cand: int
) -> Tensor:
    """Zero-spike preallocated float16 [N_cand, n_inputs] directly on storage_dev."""
    spec = VIEW_SPECS[view_name]
    out = torch.empty((n_cand, spec["n_inputs"]), dtype=torch.float16, device=storage_dev)
    sd = hfeat_dir / split
    col = 0

    def put(arr_np: np.ndarray, clip_val: float | None = None):
        nonlocal col
        if arr_np.ndim == 1:
            arr_np = arr_np[:, None]
        # Process column by column in float32->float16 to avoid peak RAM/VRAM spikes
        for j in range(arr_np.shape[1]):
            v = np.asarray(arr_np[:, j], dtype=np.float32)
            if clip_val is not None:
                v = np.clip(v, -clip_val, clip_val)
            v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
            out[:, col].copy_(torch.from_numpy(v.astype(np.float16)), non_blocking=False)
            col += 1

    if view_name == "full_luo":
        put(np.load(sd / "covis3.npy", mmap_mode="r"))
        put(np.load(sd / "luo5.npy", mmap_mode="r"))
        ctx = np.load(sd / "ctx21.npy", mmap_mode="r")
        put(ctx[:, CTX20_SLICE], clip_val=10.0)
    elif view_name == "poplight":
        ctx = np.load(sd / "ctx21.npy", mmap_mode="r")
        put(ctx[:, CTX20_SLICE], clip_val=10.0)
        put(np.load(sd / "xp_imp_c50.npy", mmap_mode="r"), clip_val=10.0)
    elif view_name == "pure_content":
        # 100% ZERO train item-ID statistics (zero covis3, zero xp_imp_c50, zero g16, zero luo5!)
        ctx = np.load(sd / "ctx21.npy", mmap_mode="r")
        put(ctx[:, CTX20_SLICE], clip_val=10.0)
    elif view_name == "full_g16":
        put(np.load(sd / "covis3.npy", mmap_mode="r"))
        put(np.load(sd / "xp_imp_c50.npy", mmap_mode="r"), clip_val=10.0)
        ctx = np.load(sd / "ctx21.npy", mmap_mode="r")
        put(ctx[:, CTX20_SLICE], clip_val=10.0)
        assert g16_dir is not None, "full_g16 requires --g16-dir"
        put(np.load(g16_dir / f"{split}_g16.npy", mmap_mode="r"), clip_val=10.0)
    elif view_name == "full_luo_g16":
        put(np.load(sd / "covis3.npy", mmap_mode="r"))
        put(np.load(sd / "luo5.npy", mmap_mode="r"))
        put(np.load(sd / "xp_imp_c50.npy", mmap_mode="r"), clip_val=10.0)
        ctx = np.load(sd / "ctx21.npy", mmap_mode="r")
        put(ctx[:, CTX20_SLICE], clip_val=10.0)
        assert g16_dir is not None, "full_luo_g16 requires --g16-dir"
        put(np.load(g16_dir / f"{split}_g16.npy", mmap_mode="r"), clip_val=10.0)
    elif view_name in ("full_luo_pre2", "full_luo_pre2_v2"):
        put(np.load(sd / "covis3.npy", mmap_mode="r"))
        put(np.load(sd / "luo5.npy", mmap_mode="r"))
        ctx = np.load(sd / "ctx21.npy", mmap_mode="r")
        put(ctx[:, CTX20_SLICE], clip_val=10.0)
        p2 = np.load(hfeat_dir / f"traj_enc/{split}_pre2_6.npy", mmap_mode="r")
        if view_name == "full_luo_pre2_v2":
            put(p2[:, :2], clip_val=5.0)
            put(p2[:, 2:], clip_val=10.0)
        else:
            put(p2, clip_val=10.0)
    elif view_name == "poplight_pre2":
        ctx = np.load(sd / "ctx21.npy", mmap_mode="r")
        put(ctx[:, CTX20_SLICE], clip_val=10.0)
        put(np.load(sd / "xp_imp_c50.npy", mmap_mode="r"), clip_val=10.0)
        put(np.load(hfeat_dir / f"traj_enc/{split}_pre2_6.npy", mmap_mode="r"), clip_val=10.0)
    elif view_name == "full_g16_pre2":
        put(np.load(sd / "covis3.npy", mmap_mode="r"))
        put(np.load(sd / "xp_imp_c50.npy", mmap_mode="r"), clip_val=10.0)
        ctx = np.load(sd / "ctx21.npy", mmap_mode="r")
        put(ctx[:, CTX20_SLICE], clip_val=10.0)
        put(np.load(hfeat_dir / f"traj_enc/{split}_pre2_6.npy", mmap_mode="r"), clip_val=10.0)
        assert g16_dir is not None, "full_g16_pre2 requires --g16-dir"
        put(np.load(g16_dir / f"{split}_g16.npy", mmap_mode="r"), clip_val=10.0)
    elif view_name == "full_luo_g16_pre2":
        put(np.load(sd / "covis3.npy", mmap_mode="r"))
        put(np.load(sd / "luo5.npy", mmap_mode="r"))
        put(np.load(sd / "xp_imp_c50.npy", mmap_mode="r"), clip_val=10.0)
        ctx = np.load(sd / "ctx21.npy", mmap_mode="r")
        put(ctx[:, CTX20_SLICE], clip_val=10.0)
        put(np.load(hfeat_dir / f"traj_enc/{split}_pre2_6.npy", mmap_mode="r"), clip_val=10.0)
        assert g16_dir is not None, "full_luo_g16_pre2 requires --g16-dir"
        put(np.load(g16_dir / f"{split}_g16.npy", mmap_mode="r"), clip_val=10.0)
    else:
        raise ValueError(f"Unknown view: {view_name}")

    assert col == spec["n_inputs"], f"Expected {spec['n_inputs']} cols, filled {col}"
    return out


class FastSplit:
    """Split tensors stored on GPU (for maximum ~55m/10ep speed) or CPU RAM (for low-VRAM sharing)."""

    def __init__(
        self,
        split: str,
        view_name: str,
        nn_dir: Path,
        data_dir: Path,
        hfeat_dir: Path,
        f32_dir: Path | None,
        g16_dir: Path | None,
        compute_dev: torch.device,
        storage: str = "gpu",
    ):
        self.name = split
        self.view_name = view_name
        self.compute_dev = compute_dev
        sdev = compute_dev if (storage == "gpu" and compute_dev.type == "cuda") else torch.device("cpu")
        self.sdev = sdev

        sd = nn_dir / split
        self.feed_sizes = np.load(sd / "m.npy").astype(np.int64)
        self.hist_lengths = np.load(sd / "h.npy").astype(np.int64)
        self.cand_offsets = np.r_[0, np.cumsum(self.feed_sizes[:-1], dtype=np.int64)]
        hist_offsets = np.r_[0, np.cumsum(self.hist_lengths[:-1], dtype=np.int64)]
        self.user_ids = np.load(sd / "user_id.npy").astype(np.int64)
        self.targets = np.load(sd / "target.npy").astype(np.float32) if (sd / "target.npy").exists() else None
        self.n_feeds = len(self.feed_sizes)
        self.n_cand = int(self.feed_sizes.sum())
        self.n_hist = int(self.hist_lengths.sum())

        def put(arr: np.ndarray, dtype=None) -> Tensor:
            t = torch.from_numpy(np.ascontiguousarray(arr))
            if dtype is not None:
                t = t.to(dtype)
            return t.to(sdev)

        self.feed_size = put(self.feed_sizes, torch.int64)
        self.hist_len = put(self.hist_lengths, torch.int64)
        self.cand_off = put(self.cand_offsets, torch.int64)
        self.hist_off = put(hist_offsets, torch.int64)
        self.user_emb = put(np.load(sd / "user_embedding.npy"))  # int8
        self.is_anon = put(self.user_ids == 0, torch.bool)
        self.cand_eidx = put(np.load(sd / "item_id__embedding_idx.npy"))  # int32
        self.cand_cat = put(np.load(sd / "category_id.npy"))  # int8

        # f1..f5: preserve exact float32 precision unless ultra-wide view (>=50 inputs) needs VRAM savings!
        f_dtype = torch.float16 if (split == "train" and sdev.type == "cuda" and VIEW_SPECS[view_name]["n_inputs"] >= 50) else torch.float32
        cand_num = torch.empty((self.n_cand, 5), dtype=f_dtype, device=sdev)
        for k, col in enumerate(("f1", "f2", "f3", "f4", "f5")):
            if f32_dir is not None and (f32_dir / f"{split}_{col}.npy").exists():
                arr = np.load(f32_dir / f"{split}_{col}.npy", mmap_mode="r")
            else:
                arr = np.load(sd / f"{col}.npy", mmap_mode="r")
            cand_num[:, k].copy_(torch.from_numpy(np.asarray(arr, dtype=np.float32)).to(f_dtype))
        self.cand_num = cand_num

        self.cand_target = put(np.load(sd / "target.npy")) if (sd / "target.npy").exists() else None  # int8
        self.cand_pos = put(np.load(sd / "pos.npy")) if (sd / "pos.npy").exists() else None  # int16
        self.hist_eidx = put(np.load(sd / "history__item_id__embedding_idx.npy"))  # int32
        self.hist_cat = put(np.load(sd / "history__category_id.npy"))  # int8
        self.hist_et = put(np.load(sd / "history__event_type.npy"))  # int8
        self.hist_es = put(np.load(sd / "history__event_source.npy"))  # int8

        meta = json.loads((data_dir / split / "item_embeddings/data.meta").read_text())
        mm = np.memmap(data_dir / split / "item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))
        self.item_table = put(np.array(mm, copy=True))  # int8
        del mm

        # Hybrid VRAM guard: for wide views (>=40 fp16 inputs, e.g. full_g16 / full_luo_g16 = 20-22GB), keep inputs in CPU RAM!
        inp_dev = (
            torch.device("cpu")
            if (split == "train" and sdev.type == "cuda" and VIEW_SPECS[view_name]["n_inputs"] >= 40)
            else sdev
        )
        self.inputs = _build_view_inputs_fp16(split, view_name, hfeat_dir, g16_dir, inp_dev, self.n_cand)
        self.domain_mix: Tensor | None = None
        self.finetune_extras: Tensor | None = None

    def set_domain_mix(self, p_random: np.ndarray) -> None:
        p = torch.from_numpy(np.asarray(p_random, dtype=np.float32)).to(self.sdev)
        self.domain_mix = torch.stack([1.0 - p, p, torch.zeros_like(p)], dim=1)

    @torch.no_grad()
    def gather(self, feed_ids: np.ndarray, with_positions: bool = False) -> dict[str, Tensor]:
        sdev, cdev = self.sdev, self.compute_dev
        feed_ids = np.asarray(feed_ids, dtype=np.int64)
        feed = torch.from_numpy(feed_ids).to(sdev, non_blocking=True)

        size = self.feed_size[feed]
        width = int(((int(self.feed_sizes[feed_ids].max()) + SIZE_STEP - 1) // SIZE_STEP) * SIZE_STEP)
        slot = torch.arange(width, device=sdev)
        cmask = slot[None, :] < size[:, None]
        first_row = self.cand_off[feed][:, None]
        row = torch.where(cmask, first_row + slot[None, :], first_row)

        eidx = self.cand_eidx[row]
        no_emb = eidx < 0
        cemb = self.item_table[eidx.clamp_min(0).long()].float()
        cemb[no_emb] = 0.0

        hlen = self.hist_len[feed].clamp_max(MAX_HISTORY)
        depth = int(np.minimum(self.hist_lengths[feed_ids], MAX_HISTORY).max())
        depth = min(max(((depth + HISTORY_STEP - 1) // HISTORY_STEP) * HISTORY_STEP, HISTORY_STEP), MAX_HISTORY)
        hslot = torch.arange(depth, device=sdev)
        hmask = hslot[None, :] < hlen[:, None]
        fev = self.hist_off[feed][:, None]
        ev = torch.where(hmask, fev + hslot[None, :], fev).clamp_max(self.n_hist - 1)

        heidx = self.hist_eidx[ev]
        hmiss = (heidx < 0) | ~hmask
        hemb = self.item_table[heidx.clamp_min(0).long()].float()
        hemb[hmiss] = 0.0

        uemb = self.user_emb[feed].float()

        b = dict(
            feed_idx=feed,
            feed_size=size,
            hist_len=hlen,
            is_anon=self.is_anon[feed],
            cand_mask=cmask,
            cand_row=row,
            cand_emb=cemb,
            cand_unit=unit_length(cemb),
            cand_no_emb=no_emb,
            cand_cat=self.cand_cat[row].long(),
            cand_num=self.cand_num[row].float(),
            hist_mask=hmask,
            hist_unit=unit_length(hemb),
            hist_has_emb=~hmiss,
            hist_cat=self.hist_cat[ev].long(),
            hist_et=self.hist_et[ev].long().clamp(0, N_EVENT_TYPES),
            hist_es=self.hist_es[ev].long().clamp(0, N_EVENT_SOURCES - 1),
            user_emb=uemb,
            user_unit=unit_length(uemb),
            inputs=(
                self.inputs[row.cpu()].to(cdev, non_blocking=True).float()
                if self.inputs.device != row.device
                else self.inputs[row].float()
            ),
        )
        if self.cand_target is not None:
            b["target"] = self.cand_target[row].float() * cmask
        if self.domain_mix is not None:
            b["domain_mix"] = self.domain_mix[feed]
        if self.finetune_extras is not None:
            b["finetune_extras"] = self.finetune_extras[row].float()
        if with_positions and self.cand_pos is not None:
            b["position"] = self.cand_pos[row].long()

        if sdev != cdev:
            b = {k: v.to(cdev, non_blocking=True) for k, v in b.items()}
        return b


@torch.no_grad()
def compute_dense_stats(split: FastSplit, model: MuonTabRRanker, feeds: np.ndarray, n_batches: int = 40, seed: int = 0):
    rng = np.random.default_rng(seed)
    plan = plan_bucket_batches(split.feed_sizes, feeds, 32768, 512, shuffle=True, rng=rng)[:n_batches]
    tot = tot2 = n_rows = 0
    was_train = model.training
    model.eval()
    for bf in plan:
        b = split.gather(bf)
        rows = model.dense_features(b)[b["cand_mask"]].double()
        tot = tot + rows.sum(0)
        tot2 = tot2 + (rows ** 2).sum(0)
        n_rows += rows.shape[0]
    model.train(was_train)
    mean = tot / n_rows
    std = (tot2 / n_rows - mean ** 2).clamp_min(0).sqrt()
    return mean.float(), std.float()


@torch.inference_mode()
def predict_split(model: MuonTabRRanker, split: FastSplit, feed_ids: np.ndarray | None = None, max_cand: int = 32768) -> np.ndarray:
    was_train = model.training
    model.eval()
    if feed_ids is None:
        feed_ids = np.arange(split.n_feeds, dtype=np.int64)
    batches = plan_bucket_batches(split.feed_sizes, feed_ids, max_cand, 512, shuffle=False)
    out = torch.zeros(split.n_cand, dtype=torch.float32, device=split.compute_dev)
    use_bf16 = split.compute_dev.type == "cuda" and torch.cuda.get_device_capability(split.compute_dev)[0] >= 8
    amp_dt = torch.bfloat16 if use_bf16 else torch.float16
    for bf in batches:
        b = split.gather(bf)
        dense = model.dense_features(b)
        with torch.autocast(split.compute_dev.type, dtype=amp_dt, enabled=split.compute_dev.type == "cuda"):
            sc = model(b, dense)
        m = b["cand_mask"]
        out[b["cand_row"][m]] = sc[m].float()
    model.train(was_train)
    return out.cpu().numpy()


# -----------------------------------------------------------------------------
# GPU Pseudo-Feed Builder (matches hivaze Pick 2: FDX16P20:ps)
# -----------------------------------------------------------------------------
@torch.no_grad()
def build_pseudo_batch(
    batch: dict[str, Tensor],
    ratio: float,
    tmax: int = 63,
    gap_min: int = 16,
    gap_max: int = 64,
) -> dict[str, Tensor] | None:
    """Build pseudo-feeds on GPU from the batch's own histories (target = recent type-1/src-1 event)."""
    B, K = batch["hist_mask"].shape
    if K < gap_min + 2:
        return None
    dev = batch["cand_mask"].device
    # Valid target event: type==1, source==1, has embedding, index <= tmax, and leaves >= 1 older event
    lim = min(tmax + 1, K - gap_min)
    if lim <= 0:
        return None
    elig = (
        batch["hist_has_emb"][:, :lim]
        & (batch["hist_et"][:, :lim] == 1)
        & (batch["hist_es"][:, :lim] == 1)
    )
    has_any = elig.any(dim=1)
    # Also require enough history after gap
    cand_feeds = torch.nonzero(has_any, as_tuple=False).squeeze(-1)
    if len(cand_feeds) == 0:
        return None
    n_take = min(len(cand_feeds), max(1, int(math.ceil(ratio * B))))
    perm = cand_feeds[torch.randperm(len(cand_feeds), device=dev)[:n_take]]

    # Pick random eligible target index t per selected feed
    ep = elig[perm].float()
    t_idx = torch.multinomial(ep, 1).squeeze(-1)  # [P]
    gaps = torch.randint(gap_min, gap_max + 1, (n_take,), device=dev)
    h_start = t_idx + gaps
    h_avail = (batch["hist_len"][perm] - h_start).clamp_min(0)
    ok = h_avail >= 4
    if not ok.any():
        return None
    perm, t_idx, h_start, h_avail = perm[ok], t_idx[ok], h_start[ok], h_avail[ok]
    P = len(perm)

    # New history: slice from h_start onwards
    new_K = int(h_avail.max().item())
    new_K = min(MAX_HISTORY, max(HISTORY_STEP, ((new_K + HISTORY_STEP - 1) // HISTORY_STEP) * HISTORY_STEP))
    ar_k = torch.arange(new_K, device=dev)[None, :]
    new_hmask = ar_k < h_avail[:, None]
    src_k = (h_start[:, None] + ar_k).clamp_max(K - 1)
    p_ar = perm[:, None]

    # Candidates: slot 0 = positive from history[perm, t_idx], slots 1..M = non-clicked real candidates (excluding exact-match to pos!)
    M = batch["cand_mask"].shape[1]
    pos_unit = batch["hist_unit"][perm, t_idx]  # [P, 128]
    pos_cat = batch["hist_cat"][perm, t_idx]    # [P]
    # Filter out pseudo-positives already appearing in kept older history (cos > 0.999) to prevent trivial retrieval leak!
    old_hunit = batch["hist_unit"][p_ar, src_k] * new_hmask[..., None]
    old_hhas = batch["hist_has_emb"][p_ar, src_k] & new_hmask
    old_max_cos = (torch.einsum("pd,pkd->pk", pos_unit, old_hunit).masked_fill(~old_hhas, -2.0)).max(dim=1).values
    is_new = old_max_cos < 0.995
    if not is_new.any():
        return None
    perm, t_idx, h_start, h_avail = perm[is_new], t_idx[is_new], h_start[is_new], h_avail[is_new]
    new_hmask, src_k, p_ar = new_hmask[is_new], src_k[is_new], perm[:, None]
    pos_unit, pos_cat = pos_unit[is_new], pos_cat[is_new]
    P = len(perm)

    # Exclude clicked cands AND any candidate identical to pos_unit (cos > 0.995) from negatives!
    c_cos_pos = torch.einsum("pd,pmd->pm", pos_unit, batch["cand_unit"][perm])
    not_pos_cand = batch["cand_no_emb"][perm] | (c_cos_pos < 0.995)
    neg_mask = batch["cand_mask"][perm] & (batch["target"][perm] < 0.5) & not_pos_cand
    new_cmask = torch.cat([torch.ones(P, 1, dtype=torch.bool, device=dev), neg_mask], dim=1)
    new_target = torch.zeros(P, M + 1, dtype=torch.float32, device=dev)
    new_target[:, 0] = 1.0

    new_cunit = torch.cat([pos_unit[:, None, :], batch["cand_unit"][perm]], dim=1)
    new_cemb = torch.cat([pos_unit[:, None, :] * 128.0, batch["cand_emb"][perm]], dim=1)
    new_cno = torch.cat([torch.zeros(P, 1, dtype=torch.bool, device=dev), batch["cand_no_emb"][perm]], dim=1)
    new_ccat = torch.cat([pos_cat[:, None], batch["cand_cat"][perm]], dim=1)

    # Zero out f1..f5, precomputed inputs, and user_emb (context-free pseudo-feed), use domain row 2!
    n_inp = batch["inputs"].shape[-1]
    dom2 = torch.zeros(P, 3, dtype=torch.float32, device=dev)
    dom2[:, VAL_DOM] = 1.0
    return dict(
        feed_idx=batch["feed_idx"][perm],
        feed_size=new_cmask.sum(1),
        hist_len=h_avail,
        is_anon=batch["is_anon"][perm],
        cand_mask=new_cmask,
        cand_row=torch.zeros(P, M + 1, dtype=torch.long, device=dev),
        cand_emb=new_cemb,
        cand_unit=new_cunit,
        cand_no_emb=new_cno,
        cand_cat=new_ccat,
        cand_num=torch.zeros(P, M + 1, 5, dtype=torch.float32, device=dev),
        hist_mask=new_hmask,
        hist_unit=batch["hist_unit"][p_ar, src_k] * new_hmask[..., None],
        hist_has_emb=batch["hist_has_emb"][p_ar, src_k] & new_hmask,
        hist_cat=batch["hist_cat"][p_ar, src_k] * new_hmask,
        hist_et=batch["hist_et"][p_ar, src_k] * new_hmask,
        hist_es=batch["hist_es"][p_ar, src_k] * new_hmask,
        user_emb=torch.zeros(P, EMBEDDING_DIM, dtype=torch.float32, device=dev),
        user_unit=torch.zeros(P, EMBEDDING_DIM, dtype=torch.float32, device=dev),
        inputs=torch.zeros(P, M + 1, n_inp, dtype=torch.float32, device=dev),
        target=new_target,
        domain_mix=dom2,
    )


# -----------------------------------------------------------------------------
# Exploration Cooldown Stream
# -----------------------------------------------------------------------------
class ExplorationStream:
    def __init__(self, feed_sizes: np.ndarray, pool: np.ndarray, prob: float, seed: int, max_cand: int, max_feeds: int):
        self.feed_sizes = feed_sizes
        self.pool = np.asarray(pool, dtype=np.int64)
        self.prob = prob
        self.max_cand = max_cand
        self.max_feeds = max_feeds
        self.rng = np.random.default_rng(seed)
        self.plan = self._make() if len(self.pool) > 0 else []
        self.pos = 0
        self.used = 0

    def _make(self):
        return plan_bucket_batches(self.feed_sizes, self.pool, self.max_cand, self.max_feeds, shuffle=True, rng=self.rng)

    def should_replace(self) -> bool:
        return len(self.pool) > 0 and self.prob > 0.0 and (self.rng.random() < self.prob)

    def next_batch(self) -> np.ndarray:
        if self.pos >= len(self.plan):
            self.plan, self.pos = self._make(), 0
        bf = self.plan[self.pos]
        self.pos += 1
        self.used += 1
        return bf


# -----------------------------------------------------------------------------
# CLI Trainer
# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--view", choices=tuple(VIEW_SPECS.keys()), default="full_luo")
    ap.add_argument("--nn-dir", type=Path, default=Path("artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/competition"))
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/workspace/avito/hivaze_feats"))
    ap.add_argument("--f32-dir", type=Path, default=Path("/workspace/avito/f32"))
    ap.add_argument("--g16-dir", type=Path, default=Path("/workspace/avito/global16"))
    ap.add_argument("--phi-npz", type=Path, default=Path("runs/v042/f5_physics.npz"))
    ap.add_argument("--prand-path", type=Path, default=Path("/workspace/avito/hivaze_feats/train/p_random.npy"))
    ap.add_argument("--teacher-path", type=Path, default=None, help="Optional float16/float32 teacher logits [N_train_cand]")
    ap.add_argument("--teacher-weight", type=float, default=0.5)
    ap.add_argument("--teacher-temp", type=float, default=1.0)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--hist-layers", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--retr-slots", type=int, default=16)
    ap.add_argument("--use-knots", type=int, default=0)
    ap.add_argument("--use-plr", type=int, default=0, help="Enable Periodic Linear Embeddings (PLR) on dense inputs")
    ap.add_argument("--tabm-k", type=int, default=1, help="TabM_mini (ICLR 2025) BatchEnsemble head count (1=standard, 8=TabM_mini)")
    ap.add_argument("--edge-bias", type=int, default=0, help="Breakthrough #4 MuonTabR-Edge: 8-ch zero-init pairwise relational bias in set_blocks")
    ap.add_argument("--rich-feats", type=int, default=0, help="Gen-6: +32 zero-leakage GPU slate/cat-rel/history-centroid/diversity features + 5x128 semantic bilinear")
    ap.add_argument("--cross-edge", type=int, default=0, help="Gen-6: 6-ch pairwise (cand, hist) relational bias in cross_blocks")
    ap.add_argument("--swiglu", type=int, default=0, help="Gen-6: SwiGLU FFN in all GatedTransformerBlocks")
    ap.add_argument("--normuon", type=int, default=0, help="Enable NorMuon neuron-wise row-RMS normalized Muon optimizer")
    ap.add_argument("--swa-frac", type=float, default=0.15, help="Optional final fraction of steps to average into SWA checkpoint (0 to disable)")
    ap.add_argument("--st-drop", type=float, default=0.25)
    ap.add_argument("--epochs", type=float, default=10.0)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--cooldown-frac", type=float, default=0.20)
    ap.add_argument("--explore-prob", type=float, default=0.02)
    ap.add_argument("--pos-weight", type=float, default=0.5)
    ap.add_argument("--pos-weight-end", type=float, default=0.1)
    ap.add_argument("--pos-temp", type=float, default=10.0)
    ap.add_argument("--scroll-table", type=Path, default=None, help="Optional exact_scroll_mle_v2.npz for Split-Branch Frozen-Scroll MLE!")
    ap.add_argument("--scroll-key", type=str, default="beta_mle")
    ap.add_argument("--scroll-alpha", type=float, default=0.85)
    ap.add_argument("--scroll-mode", choices=("all", "prod_only"), default="all")
    ap.add_argument("--pseudo-ratio", type=float, default=0.0)
    ap.add_argument("--pseudo-w", type=float, default=0.3)
    ap.add_argument("--rdrop-w", type=float, default=0.0, help="Optional symmetric KL R-Drop weight in WSD cooldown")
    ap.add_argument("--hist-aux-w", type=float, default=0.0, help="Optional masked-history self-supervised loss weight on plateau")
    ap.add_argument("--max-candidates", type=int, default=32768)
    ap.add_argument("--max-feeds", type=int, default=512)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--storage", choices=("gpu", "cpu"), default="gpu")
    ap.add_argument("--use-mmap-split", action="store_true", help="Use low-RAM zero-disk-IO MmapFastSplit for train (~39GB RSS)")
    ap.add_argument("--seed", type=int, default=951)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--predict-test", action="store_true")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    a.output.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    phi_knots = np.load(a.phi_npz)["phi_knots"].astype(np.float32) if a.phi_npz.exists() else None
    f32 = a.f32_dir if a.f32_dir.exists() else None
    g16 = a.g16_dir if ("g16" in a.view and a.g16_dir.exists()) else None

    t0 = time.time()
    val = FastSplit("val", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="gpu")
    if a.use_mmap_split:
        import sys as _sys
        _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/v060"))
        from mmap_fast_split import MmapFastSplit
        tr = MmapFastSplit("train", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage=a.storage)
    else:
        tr = FastSplit("train", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage=a.storage)
    print(f"[load] val+train ({a.view}, storage={a.storage}, mmap={a.use_mmap_split}) loaded in {time.time()-t0:.1f}s", flush=True)
    if dev.type == "cuda":
        print(f"[vram] allocated={torch.cuda.memory_allocated()/1e9:.2f} GB reserved={torch.cuda.memory_reserved()/1e9:.2f} GB", flush=True)

    # Load exploration probability p_random (0 for M < 50)
    if a.prand_path.exists():
        p_rand = np.nan_to_num(np.load(a.prand_path).astype(np.float32), nan=0.0)
    else:
        p_rand = np.nan_to_num(np.load("artifacts/random_feeds/train_adv.npy").astype(np.float32), nan=0.0)
    p_rand[tr.feed_sizes < 50] = 0.0
    tr.set_domain_mix(p_rand)
    p_rand_dev = torch.from_numpy(p_rand).to(dev)

    # Optional exact Frozen-Scroll Examination MLE table (strictly applied to HARD click branch, 0 on KD & val/test!)
    scroll_tbl = None
    if a.scroll_table is not None and a.scroll_table.exists() and a.scroll_alpha > 0.0:
        arr_s = np.load(a.scroll_table)
        s_vec = arr_s[a.scroll_key].astype(np.float32) if hasattr(arr_s, "files") else arr_s.astype(np.float32)
        scroll_tbl = torch.from_numpy((a.scroll_alpha * s_vec).astype(np.float32)).to(dev)
        print(f"[scroll-mle] loaded {a.scroll_table}[{a.scroll_key}] alpha={a.scroll_alpha:.2f} mode={a.scroll_mode} pos0={float(scroll_tbl[0]):+.3f}", flush=True)

    # Teacher logits (stored fp16 on storage device -> only 0.49 GB!)
    teacher = None
    if a.teacher_path is not None and a.teacher_weight > 0.0:
        t_arr = np.load(a.teacher_path, mmap_mode="r")
        assert len(t_arr) == tr.n_cand, f"Teacher len {len(t_arr)} != {tr.n_cand}"
        t_sdev = dev if (a.storage == "gpu" and dev.type == "cuda") else torch.device("cpu")
        teacher = torch.from_numpy(np.asarray(t_arr, dtype=np.float16)).to(t_sdev)
        print(f"[teacher] loaded {a.teacher_path} (w={a.teacher_weight}, T={a.teacher_temp})", flush=True)

    model = MuonTabRRanker(
        view_name=a.view,
        d_model=a.d,
        n_heads=a.heads,
        n_history_layers=a.hist_layers,
        n_blocks=a.blocks,
        dropout=a.dropout,
        retrieval_slots=a.retr_slots,
        use_knots=bool(a.use_knots),
        use_plr=bool(a.use_plr),
        tabm_k=a.tabm_k,
        edge_bias=bool(a.edge_bias),
        rich_feats=bool(a.rich_feats),
        cross_edge=bool(a.cross_edge),
        use_swiglu=bool(a.swiglu),
        st_drop=a.st_drop,
        phi_knots=phi_knots,
    ).to(dev)
    all_feeds = np.arange(tr.n_feeds, dtype=np.int64)
    mean, std = compute_dense_stats(tr, model, all_feeds, n_batches=40, seed=0)
    model.set_dense_scaling(mean, std)

    optimizers = build_muon_adamw(model, learning_rate=a.lr, weight_decay=a.wd, normuon=bool(a.normuon))
    hist_aux_head = None
    if a.hist_aux_w > 0.0:
        hist_aux_head = nn.Sequential(nn.LayerNorm(a.d), nn.Linear(a.d, EMBEDDING_DIM + N_CATEGORIES)).to(dev)
        optimizers[0].add_param_group({"params": list(hist_aux_head.parameters()), "weight_decay": a.wd})
    pseudo_head = None
    if a.pseudo_ratio > 0.0:
        # Context-free PseudoHead (hivaze Pick-2): absorbs past-click marginal so main trunk learns pure relevance!
        pseudo_head = nn.Linear(EMBEDDING_DIM + N_CATEGORIES, 1).to(dev)
        nn.init.zeros_(pseudo_head.weight)
        nn.init.zeros_(pseudo_head.bias)
        optimizers[0].add_param_group({"params": list(pseudo_head.parameters()), "weight_decay": a.wd})
    n_params = sum(p.numel() for p in model.parameters())
    n_muon = sum(p.numel() for p in optimizers[1].param_groups[0]["params"])
    print(f"[model] MuonTabRRanker params={n_params:,} ({n_params/1e6:.2f}M) | Muon={n_muon/1e6:.2f}M", flush=True)

    # Build epoch plans
    n_ep_ceil = int(math.ceil(a.epochs))
    epoch_plans = [plan_bucket_batches(tr.feed_sizes, all_feeds, a.max_candidates, a.max_feeds, shuffle=True, rng=rng) for _ in range(n_ep_ceil)]
    total_steps = int(round(len(epoch_plans[0]) * a.epochs))
    plan = [bf for ep in epoch_plans for bf in ep][:total_steps]
    sched = WSDSchedule.from_fraction(total_steps, a.lr, a.warmup, a.cooldown_frac)

    pool_feeds = all_feeds[p_rand > 0.5]
    explorer = ExplorationStream(tr.feed_sizes, pool_feeds, a.explore_prob, a.seed + 1, a.max_candidates, a.max_feeds)
    print(f"[plan] steps/ep={len(epoch_plans[0])}, total={total_steps}, cooldown_start={sched.cooldown_start}, explore_pool={len(pool_feeds):,}", flush=True)

    fit_v, tune_v, late_v = val_splits(str(a.nn_dir))
    ll_v = late_v & (val.feed_sizes > 150)
    short_v = val.feed_sizes <= 30

    best_nd = -1.0
    best_qsm = 99.0
    swa_start = int(round((1.0 - a.swa_frac) * total_steps)) if a.swa_frac > 0.0 else total_steps + 1
    swa_state: dict[str, Tensor] | None = None
    swa_cnt = 0
    log = []
    t_train = time.time()
    loss_acc, loss_cnt = 0.0, 0
    model.train()

    for step, batch_feeds in enumerate(plan):
        cur_lr = sched.lr(step)
        set_lr(optimizers, cur_lr)
        if sched.in_cooldown(step) and explorer.should_replace():
            batch_feeds = explorer.next_batch()

        b = tr.gather(batch_feeds, with_positions=True)
        dense = model.dense_features(b)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            scores_raw, pos_scores = model(b, dense, with_position_scores=True, return_members=(a.tabm_k > 1))

        mask = b["cand_mask"]
        tgt = b["target"]
        if scroll_tbl is not None:
            scroll_off = scroll_tbl[b["position"].long().clamp(0, len(scroll_tbl) - 1)]
            if a.scroll_mode == "prod_only":
                scroll_off = scroll_off * (1.0 - p_rand_dev[b["feed_idx"]])[:, None]
            has_pos_f = (tgt.sum(1, keepdim=True) > 0).float()
            y_norm = (tgt / tgt.sum(1, keepdim=True).clamp_min(1.0)) * has_pos_f
            sc_hard = scores_raw + (scroll_off.unsqueeze(-1) if a.tabm_k > 1 else scroll_off)
            if a.tabm_k > 1:
                loss_hard = sum(equal_feed_listwise_loss(sc_hard[..., k], y_norm, mask, a.max_feeds) for k in range(a.tabm_k)) / float(a.tabm_k)
                scores = scores_raw.mean(dim=-1)
            else:
                scores = scores_raw
                loss_hard = equal_feed_listwise_loss(sc_hard, y_norm, mask, a.max_feeds)
            if teacher is not None:
                t_idx = b["cand_row"].to(teacher.device)
                t_sc = teacher[t_idx].to(dev, dtype=torch.float32) / a.teacher_temp
                t_prob = torch.softmax(t_sc.masked_fill(~mask, PADDING_LOGIT), dim=1) * mask * has_pos_f
                if a.tabm_k > 1:
                    loss_kd = sum(equal_feed_listwise_loss(scores_raw[..., k], t_prob, mask, a.max_feeds) for k in range(a.tabm_k)) / float(a.tabm_k)
                else:
                    loss_kd = equal_feed_listwise_loss(scores_raw, t_prob, mask, a.max_feeds)
                loss = (1.0 - a.teacher_weight) * loss_hard + a.teacher_weight * loss_kd
            else:
                loss = loss_hard
        else:
            if teacher is not None:
                t_idx = b["cand_row"].to(teacher.device)
                t_sc = teacher[t_idx].to(dev, dtype=torch.float32) / a.teacher_temp
                tgt = distillation_target(tgt, t_sc, mask, a.teacher_weight)
            if a.tabm_k > 1:
                loss = sum(equal_feed_listwise_loss(scores_raw[..., k], tgt, mask, a.max_feeds) for k in range(a.tabm_k)) / float(a.tabm_k)
                scores = scores_raw.mean(dim=-1)
            else:
                scores = scores_raw
                loss = equal_feed_listwise_loss(scores, tgt, mask, a.max_feeds)
        pw = sched.pos_weight(step, a.pos_weight, a.pos_weight_end)
        fw = 1.0 - p_rand_dev[b["feed_idx"]]
        loss = loss + prod_order_aux_loss(pos_scores, b["position"], mask, fw, a.pos_temp, pw, a.max_feeds)

        # Optional R-Drop symmetric KL in cooldown (per-member when TabM_mini enabled to prevent ensemble collapse!)
        if a.rdrop_w > 0.0 and sched.in_cooldown(step):
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                scores2_raw = model(b, dense, return_members=(a.tabm_k > 1))
            if a.tabm_k > 1:
                kl_sum = torch.zeros((), device=dev)
                for k in range(a.tabm_k):
                    lp1 = torch.log_softmax(scores_raw[..., k].float().masked_fill(~mask, PADDING_LOGIT), dim=1)
                    lp2 = torch.log_softmax(scores2_raw[..., k].float().masked_fill(~mask, PADDING_LOGIT), dim=1)
                    p1, p2 = lp1.exp(), lp2.exp()
                    kl_sum = kl_sum + (0.5 * ((p1 * (lp1 - lp2) + p2 * (lp2 - lp1)) * mask.float()).sum(1)).sum() / float(a.max_feeds)
                loss = loss + a.rdrop_w * (kl_sum / float(a.tabm_k))
            else:
                lp1 = torch.log_softmax(scores.float().masked_fill(~mask, PADDING_LOGIT), dim=1)
                lp2 = torch.log_softmax(scores2_raw.float().masked_fill(~mask, PADDING_LOGIT), dim=1)
                p1, p2 = lp1.exp(), lp2.exp()
                kl = 0.5 * ((p1 * (lp1 - lp2) + p2 * (lp2 - lp1)) * mask.float()).sum(1)
                loss = loss + a.rdrop_w * (kl.sum() / float(a.max_feeds))

        # Optional Masked-History Event Modeling (463.6M history events, plateau steps only, 0 inference cost!)
        if hist_aux_head is not None and not sched.in_cooldown(step):
            m_h = b["hist_has_emb"] & (torch.rand(b["hist_has_emb"].shape, device=dev) < 0.15)
            if m_h.sum() >= 32:
                mb = dict(b)
                mb["hist_unit"] = b["hist_unit"].masked_fill(m_h[..., None], 0.0)
                mb["hist_cat"] = b["hist_cat"].masked_fill(m_h, 0)
                mb["hist_has_emb"] = b["hist_has_emb"] & (~m_h)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    ctx_m, _ = model._context(mb)
                    pred_h = hist_aux_head(ctx_m[:, 1:][m_h])
                p_emb = F.normalize(pred_h[:, :EMBEDDING_DIM].float(), dim=-1)
                p_cat = pred_h[:, EMBEDDING_DIM:].float()
                t_emb = b["hist_unit"][m_h].float()
                t_cat = b["hist_cat"][m_h]
                if len(p_emb) > 512:
                    sub = torch.randperm(len(p_emb), device=dev)[:512]
                    p_emb, t_emb, p_cat, t_cat = p_emb[sub], t_emb[sub], p_cat[sub], t_cat[sub]
                l_nce = F.cross_entropy((p_emb @ t_emb.T) * 10.0, torch.arange(len(p_emb), device=dev))
                l_cat = F.cross_entropy(p_cat, t_cat)
                loss = loss + a.hist_aux_w * (0.5 * l_nce + 0.5 * l_cat)

        # Optional GPU pseudo-feeds on plateau steps (hivaze Pick 2: skip_set=True + PseudoHead + per-member TabM loss!)
        if a.pseudo_ratio > 0.0 and not sched.in_cooldown(step):
            pb = build_pseudo_batch(b, a.pseudo_ratio)
            if pb is not None:
                pdense = model.dense_features(pb)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    pscores_raw = model(pb, pdense, skip_set=True, return_members=(a.tabm_k > 1))
                p_bias = pseudo_head(
                    torch.cat([pb["cand_unit"].float(), F.one_hot(pb["cand_cat"].clamp(0, N_CATEGORIES - 1), N_CATEGORIES).float()], dim=-1)
                ).squeeze(-1)
                if a.tabm_k > 1:
                    pl = sum(
                        equal_feed_listwise_loss(pscores_raw[..., k] + p_bias, pb["target"], pb["cand_mask"], a.max_feeds)
                        for k in range(a.tabm_k)
                    ) / float(a.tabm_k)
                    loss = loss + a.pseudo_w * pl
                else:
                    loss = loss + a.pseudo_w * equal_feed_listwise_loss(pscores_raw + p_bias, pb["target"], pb["cand_mask"], a.max_feeds)

        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for opt in optimizers:
            opt.step()

        if step >= swa_start and (step + 1) % 25 == 0:
            if swa_state is None:
                swa_state = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
            else:
                for k, v in model.state_dict().items():
                    swa_state[k].add_(v.detach().float().cpu())
            swa_cnt += 1

        if step % 50 == 0:
            loss_acc += float(loss.detach())
            loss_cnt += 1

        if (step + 1) % 1000 == 0:
            elapsed = time.time() - t_train
            print(
                f"  step {step+1}/{total_steps} loss={loss_acc/max(1,loss_cnt):.4f} lr={cur_lr:.2e} "
                f"pw={pw:.2f} expl={explorer.used} {elapsed/(step+1):.4f}s/st ({elapsed/60:.1f}m)",
                flush=True,
            )
            loss_acc, loss_cnt = 0.0, 0

        if (step + 1) % a.eval_every == 0 or (step + 1) == total_steps:
            vsc = predict_split(model, val)
            nd = ndcg_by_group(val.targets, vsc, val.feed_sizes, (None,))["ndcg"]
            qa = qsm_loss_np(vsc, val.targets, val.feed_sizes, val.feed_sizes > 0)
            ql = qsm_loss_np(vsc, val.targets, val.feed_sizes, late_v)
            rec = dict(
                step=step + 1,
                minutes=round((time.time() - t_train) / 60.0, 2),
                all=float(nd.mean()),
                fit=float(nd[fit_v].mean()),
                tune=float(nd[tune_v].mean()),
                late=float(nd[late_v].mean()),
                llong=float(nd[ll_v].mean()),
                short30=float(nd[short_v].mean()),
                qsm_all=qa,
                qsm_late=ql,
            )
            log.append(rec)
            print(
                f"  [EVAL step {step+1}/{total_steps} | {rec['minutes']:.1f}m] "
                f"NDCG all={rec['all']:.6f} fit={rec['fit']:.5f} tune={rec['tune']:.5f} late={rec['late']:.5f} "
                f"ll={rec['llong']:.5f} m<=30={rec['short30']:.5f} | QSM all={qa:.5f} late={ql:.5f}",
                flush=True,
            )
            if rec["all"] > best_nd:
                best_nd = rec["all"]
                torch.save({"cfg": model.cfg, "state": {k: v.cpu() for k, v in model.state_dict().items()}, "step": step + 1, "ndcg": best_nd, "qsm_all": qa}, a.output / "best.pt")
                np.save(a.output / "val_scores_best.npy", vsc)
            if qa < best_qsm:
                best_qsm = qa
                torch.save({"cfg": model.cfg, "state": {k: v.cpu() for k, v in model.state_dict().items()}, "step": step + 1, "ndcg": rec["all"], "qsm_all": qa}, a.output / "best_qsm.pt")
                np.save(a.output / "val_scores_qsm.npy", vsc)
            (a.output / "log.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}, "log": log}, indent=2))
            model.train()

    # Always save LAST checkpoint (hivaze all-data rule: last step after cooldown is the unbiased checkpoint!)
    vsc_last = predict_split(model, val)
    np.save(a.output / "val_scores.npy", vsc_last)
    torch.save({"cfg": model.cfg, "state": {k: v.cpu() for k, v in model.state_dict().items()}, "step": total_steps, "log": log}, a.output / "last.pt")

    if swa_state is not None and swa_cnt > 0:
        for k in swa_state:
            swa_state[k].div_(float(swa_cnt))
        model.load_state_dict({k: v.to(dev) for k, v in swa_state.items()})
        vsc_swa = predict_split(model, val)
        nd_s = ndcg_by_group(val.targets, vsc_swa, val.feed_sizes, (None,))["ndcg"]
        qa_s = qsm_loss_np(vsc_swa, val.targets, val.feed_sizes, val.feed_sizes > 0)
        print(f"  [SWA ({swa_cnt} snaps)] NDCG all={nd_s.mean():.6f} late={nd_s[late_v].mean():.5f} | QSM all={qa_s:.5f}", flush=True)
        np.save(a.output / "val_scores_swa.npy", vsc_swa)
        torch.save({"cfg": model.cfg, "state": swa_state, "step": total_steps, "swa_cnt": swa_cnt}, a.output / "swa.pt")

    if a.predict_test:
        del tr, teacher
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        te = FastSplit("test", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="gpu")
        # Reload last.pt first so test_scores.npy always matches last.pt!
        ck_last = torch.load(a.output / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck_last["state"])
        np.save(a.output / "test_scores.npy", predict_split(model, te))
        # Also score best_qsm, best, and swa if present
        for tag, fn in (("best", "best.pt"), ("qsm", "best_qsm.pt"), ("swa", "swa.pt")):
            p = a.output / fn
            if p.exists():
                ck = torch.load(p, map_location=dev, weights_only=False)
                model.load_state_dict(ck["state"])
                np.save(a.output / f"test_scores_{tag}.npy", predict_split(model, te))
        print(f"[done] Saved last + best + qsm + swa val & test scores in {(time.time()-t_train)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
