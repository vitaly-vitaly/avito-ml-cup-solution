#!/usr/bin/env python3
"""v090 WAVE-1B BREAKTHROUGH ARCHITECTURE: `HierCat-ColdShield-Omega-v1`!

Unifies ALL verified insights from our audit of `LIVE 0.40386` + the 3 PDFs into ONE permutation-invariant flagship:
  1. CATEGORY-AWARE HISTORY ANCHOR (PDF-3 Priority #3):
       - Computes exact per-candidate `h_cat_rec85` & `h_cat_mean` (recency-weighted & mean embedding of user's
         history events IN THE CANDIDATE'S OWN CATEGORY!), plus `max_same_cat_hist_cos` & `beh_same_cat_rec85_cos`.
       - Injects `cand * h_cat_rec85` directly into `candidate_content` (fixes multi-interest users where global
         `h85` points at the dominant category!).
  2. TWO-LEVEL SOFT HIERARCHICAL DECODER (PDF-3 §5B & Priority #4 — 100% permutation-invariant!):
       - `HierCatCrossSelfBlock`: within-category attention pooling -> Category-to-History Cross-Attention
         (with category-match & event-type edge bias!) -> `1/cat_cnt`-weighted Category-to-Category Self-Attention
         (rare `<5%` categories get equal base attention weight!) -> gated broadcast `cat_ctx` to candidates.
       - Alternating **strictly `same_cat`-masked Within-Category Candidate Self-Attention** (blocks 1 & 2: ZERO
         cross-category attention noise on `>10 cat` feeds = 62.8% of lost NDCG!) and **Global Slate Attention**
         (blocks 0 & 3: inter-category comparison!).
  3. EXACT CHAIN-RULE FACTORIZED LOG-PROBABILITY HEAD + 3-TASK LOSS (PDF-3 §3, §5A):
       - `log_p_cat`: `1/cat_cnt`-weighted log-softmax over unique categories in feed -> supervised by exact
         multi-label `cat_qsm_loss` (`P(category c clicked | u, feed)`).
       - `log_p_wcat`: strictly `same_cat`-masked log-softmax over candidates in `cat_i` -> supervised by pure
         `within_cat_qsm_loss` (100% pure within-category ranking gradient attacking `+0.290` oracle!).
       - Final score: `g_cat * log_p_cat + g_wcat * log_p_wcat + tabm_joint_k + wide_s + cold_score`.
  4. 4-LEVEL COLD-START SHIELD (`ColdShield`, PDF-2 §3.1, §3.2, §3.4, §3.6):
       - Supports `full_g16` (with FIXED full `st_drop=0.40` masking `covis3+xp_imp_c50+g16` together!),
         `poplight`, AND brand-new `pure_content` (0% train item-ID stats!).
       - Explicit post-dropout missingness indicators (`is_l1_cold, has_covis, has_xp, has_g16, has_emb`)
         + zero-init `cold_head` with `is_l1 * [cos_u, best_h, same_cat_h, b_h85, phi5, sim1]` interactions!
       - Optional mild cold-click loss upweighting (`--cold-click-boost 0.30`) eliminating gradient starvation!
  5. BUILT-IN SLICED DIAGNOSTICS ON EVERY EVAL:
       Logs `ALL, LATE, M<50, M>160, >10cats, Top1Cat%, WCatTop1%, RareCat, L1_Top3_ratio, Q, Ql`!
"""
from __future__ import annotations

import argparse
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools/v060"))

from avito.megaranker import KNOT_MULT
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_opt import WSDSchedule
from avito.muon_tabr_ranker import (
    EMBEDDING_DIM,
    N_CATEGORIES,
    PADDING_LOGIT,
    RAND_DOM,
    VAL_DOM,
    ExplorationStream,
    GatedTransformerBlock,
    _history_centroids,
    _pct_rank,
    compute_dense_stats,
    full_precision,
    plan_bucket_batches,
    predict_split,
)
from avito.nextitem_ranker import LowRankCross, _safe_zscore
from pretrain_584m_rope import RoPECausalHistoryFoundation, _safe_unit, is_new_chronological
from tools.v060.mmap_fast_split import _evict_file
from tools.v060.train_collab_item2vec_gpu import BehavioralContentEncoder
from tools.v090.train_mt_ni_omega_gpu import (
    N_FUNNEL_DIM,
    N_INTENT_V2,
    DedupFunnelHistoryRetrieval,
    OmegaFastSplit,
    PeriodicEmbedding,
    _gather_seq,
    _left_chrono_perm,
    compute_history_dedup_and_funnel,
    compute_omega_dense_block,
    omega_view_n_dense,
)
from tools.v090.v090_losses import (
    build_clean_normuon_adamw,
    compute_deconf_offset,
    compute_feed_weights,
    deconf_idcg_listwise_loss,
    fast_within_cat_ndcg_loss2pp_members,
    make_idcg_lut,
    mean_kd_loss,
    mean_prod_order_aux_loss,
)

N_HIER_EXTRA_DENSE = 7  # 5 same-cat history anchor cols + cat_is_rare_in_hist + n_uniq_cats_in_feed


@torch.no_grad()
def compute_same_cat_hist_anchors(batch: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute exact per-candidate same-category history embedding centroids & similarities!
    Returns:
      h_cat_rec85 [B, M, 128] unit (or 0 if none)
      cos_cat_rec85 [B, M]
      cos_cat_mean  [B, M]
      max_cat_cos   [B, M]
      has_cat_hist  [B, M] float
    """
    cu = batch["cand_unit"].float()
    hu = batch["hist_unit"].float()
    B, M, D = cu.shape
    K = hu.shape[1]
    dev = cu.device
    c_ok = batch["cand_mask"] & (~batch["cand_no_emb"])
    if K == 0:
        z = torch.zeros((B, M), device=dev, dtype=torch.float32)
        return torch.zeros((B, M, D), device=dev, dtype=torch.float32), z, z, z, z

    same_ch = (batch["cand_cat"][:, :, None] == batch["hist_cat"][:, None, :]) & batch["hist_has_emb"][:, None, :]
    same_f = same_ch.float()  # [B, M, K]
    has_ch = (same_f.sum(dim=-1) > 0.5) & c_ok

    # Recency-weighted (0.85^k) and unweighted mean centroids of history items in cand's category!
    w85 = (0.85 ** torch.arange(K, device=dev, dtype=torch.float32))[None, None, :] * same_f
    cent_rec85 = _safe_unit(torch.bmm(w85, hu)) * has_ch.float()[..., None]
    cent_mean = _safe_unit(torch.bmm(same_f, hu)) * has_ch.float()[..., None]

    cos_rec85 = (cu * cent_rec85).sum(dim=-1) * has_ch.float()
    cos_mean = (cu * cent_mean).sum(dim=-1) * has_ch.float()
    cos_h = torch.einsum("bmd,bkd->bmk", cu, hu)
    cos_same = cos_h.masked_fill(~same_ch, -1.5)
    max_same = cos_same.max(dim=-1).values
    max_same = torch.where(has_ch & (max_same > -1.2), max_same, torch.zeros_like(max_same))
    return cent_rec85, cos_rec85, cos_mean, max_same, has_ch.float()


@torch.no_grad()
def compute_hiercat_dense_block(
    batch: dict[str, Tensor],
    view_name: str,
    phi_knots: Tensor,
    st_drop_p: float = 0.0,
    training: bool = False,
) -> Tensor:
    """Omega dense block + 7 Category-Aware History Anchor & Rare-Category features!"""
    base = compute_omega_dense_block(batch, view_name, phi_knots, st_drop_p=st_drop_p, training=training)
    mask = batch["cand_mask"]
    B, M = mask.shape
    dev = mask.device
    w = mask.float()
    cnt = w.sum(1, keepdim=True).clamp_min(1.0)

    h_cat_rec85, cos_c85, cos_cm, max_cm, has_ch = compute_same_cat_hist_anchors(batch)
    batch["_hcat_cache"] = (h_cat_rec85, cos_c85, has_ch)

    # cat_is_rare_in_hist (<5% of history) + log1p(n_unique_cats_in_feed)
    ccat = batch["cand_cat"]
    hcat = batch["hist_cat"]
    hmask = batch["hist_mask"]
    hlen = batch["hist_len"].float()[:, None].clamp_min(1.0)
    if hcat.shape[1] > 0:
        same_ch_all = (ccat[:, :, None] == hcat[:, None, :]) & hmask[:, None, :]
        cat_sh_hist = same_ch_all.float().sum(-1) / hlen
    else:
        cat_sh_hist = torch.zeros((B, M), device=dev, dtype=torch.float32)
    cat_rare = ((batch["hist_len"][:, None] > 0) & (cat_sh_hist < 0.05)).float()

    # Exact number of unique categories present in the feed (critical indicator for >10-cat feeds!)
    c_oh = F.one_hot(ccat.clamp(0, N_CATEGORIES - 1), N_CATEGORIES).float() * w[..., None]
    n_uniq_cats = (c_oh.sum(1) > 0.5).float().sum(1, keepdim=True).expand(B, M)

    # Feed-relative z-score of cos_c85
    cos_c85_z = _safe_zscore(cos_c85, w, cnt).clamp(-5.0, 5.0)
    extra = torch.stack([
        cos_c85, cos_cm, max_cm, has_ch, cos_c85_z, cat_rare, torch.log1p(n_uniq_cats),
    ], dim=-1)
    out = torch.cat([base, extra], dim=-1)
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def hiercat_view_n_dense(view_name: str) -> int:
    return omega_view_n_dense(view_name) + N_HIER_EXTRA_DENSE


class HierCatCrossSelfBlock(nn.Module):
    """Two-level Soft Category-Aware Block (100% permutation-invariant!):
      1. Learned attention pooling of candidates within each (feed, category) -> cat_rep [B, M, D].
      2. Category-to-History Cross-Attention (`cat_rep -> [user, hist]`) with category-match/tx/rec bias.
      3. `1/cat_cnt`-weighted Category-to-Category Self-Attention across categories in feed -> `cat_ctx [B, M, D]`.
      4. Zero-init gated injection of `cat_ctx` back into candidate tokens!
    """

    def __init__(self, d: int, n_heads: int = 8, dropout: float = 0.10):
        super().__init__()
        self.nh = n_heads
        self.dh = d // n_heads
        self.pool_norm = nn.LayerNorm(d)
        self.pool_w = nn.Linear(d, 1, bias=False)

        # Category -> History Cross-Attention (4-ch edge: same_cat, tx, ck, rec)
        self.ch_block = GatedTransformerBlock(d, n_heads, dropout, ffn_mult=2, edge_channels=4, use_swiglu=True)

        # Category -> Category Self-Attention (1/cat_cnt key weighted!)
        self.cat_norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.cat_gate = nn.Linear(d, d)
        self.cat_out = nn.Linear(d, d)
        self.cat_norm2 = nn.LayerNorm(d)
        h = ((int(d * 1.5 * 2 / 3) + 15) // 16) * 16
        self.w12 = nn.Linear(d, 2 * h)
        self.w3 = nn.Linear(h, d)

        self.drop = nn.Dropout(dropout)
        self.inject = nn.Linear(2 * d, d)
        nn.init.zeros_(self.inject.weight)
        nn.init.zeros_(self.inject.bias)

    def forward(
        self,
        tok: Tensor,
        mask: Tensor,
        same_cat_m: Tensor,
        ctx: Tensor,
        cmask: Tensor,
        cat_hist_edge: Tensor,
    ) -> tuple[Tensor, Tensor]:
        B, M, D = tok.shape
        # 1. Within-category attention pooling (strictly same representation for all members of category c!)
        pw = self.pool_w(self.pool_norm(tok)).squeeze(-1)  # [B, M]
        att = pw[:, None, :].masked_fill(~same_cat_m, -1e4)
        w = torch.softmax(att.float(), dim=-1) * same_cat_m.float()
        w = (w / w.sum(-1, keepdim=True).clamp_min(1e-6)).to(tok.dtype)
        cat_rep = torch.bmm(w, tok)  # [B, M, D]

        # 2. Category-to-History Cross-Attention
        cat_rep = self.ch_block(cat_rep, cmask, context=ctx, edge_feat=cat_hist_edge)

        # 3. 1/cat_cnt-weighted Category-to-Category Self-Attention (equal weight per distinct category!)
        cat_cnt = same_cat_m.float().sum(-1).clamp_min(1.0)  # [B, M]
        log_inv = torch.log(1.0 / cat_cnt)  # [B, M]
        h = self.cat_norm1(cat_rep)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, M, self.nh, self.dh).transpose(1, 2)
        k = k.view(B, M, self.nh, self.dh).transpose(1, 2)
        v = v.view(B, M, self.nh, self.dh).transpose(1, 2)
        bias = log_inv[:, None, None, :].expand(B, self.nh, M, M)
        bias = bias.masked_fill(~mask[:, None, None, :], -1e4).to(q.dtype)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=self.drop.p if self.training else 0.0)
        y = y * torch.sigmoid(self.cat_gate(h)).view(B, M, self.nh, self.dh).transpose(1, 2)
        cat_ctx = cat_rep + self.drop(self.cat_out(y.transpose(1, 2).reshape(B, M, D)))
        a, b = self.w12(self.cat_norm2(cat_ctx)).chunk(2, dim=-1)
        cat_ctx = cat_ctx + self.drop(self.w3(self.drop(F.silu(a) * b)))

        # Re-average cat_ctx strictly within each category to guarantee bit-level consistency across members
        sc_f = same_cat_m.float()
        cat_ctx = torch.bmm((sc_f / cat_cnt[..., None]).to(cat_ctx.dtype), cat_ctx)

        # 4. Zero-init gated injection back into candidate tokens
        tok = tok + self.drop(self.inject(torch.cat([tok, cat_ctx], dim=-1)))
        return tok, cat_ctx


def exact_cat_log_probs(cat_logits: Tensor, mask: Tensor, same_cat_m: Tensor) -> Tensor:
    """Exact log P(cat_i | u, feed) over UNIQUE categories present in the feed using 1/cat_cnt weighting!"""
    with full_precision(cat_logits):
        cl = cat_logits.float()
        sc_f = same_cat_m.float()
        cat_cnt = sc_f.sum(-1).clamp_min(1.0)
        # Ensure exact category-constant logit
        cl_c = torch.bmm(sc_f, cl.unsqueeze(-1)).squeeze(-1) / cat_cnt
        log_inv = torch.log(1.0 / cat_cnt)
        # In softmax(cl_c + log(1/cat_cnt)), every distinct category contributes exp(cl_c) ONCE!
        log_p_member = F.log_softmax((cl_c + log_inv).masked_fill(~mask, PADDING_LOGIT), dim=-1)
        log_p_cat = (log_p_member - log_inv) * mask.float()
        return log_p_cat


def exact_wcat_log_probs(wcat_logits: Tensor, mask: Tensor, same_cat_m: Tensor) -> Tensor:
    """Exact log P(i | cat_i, u, feed) strictly within each candidate's own category!"""
    with full_precision(wcat_logits):
        wl = wcat_logits.float()
        # For each candidate i, logsumexp over j in same category as i:
        B, M = wl.shape
        pair = wl[:, None, :].expand(B, M, M).masked_fill(~same_cat_m, PADDING_LOGIT)
        lse = torch.logsumexp(pair, dim=-1)
        return (wl - lse) * mask.float()


def multi_label_cat_qsm_loss(log_p_cat: Tensor, tgt: Tensor, mask: Tensor, same_cat_m: Tensor, w_feed: Tensor) -> Tensor:
    """Exact Multi-Label Category QuerySoftMax loss (PDF-3 §5A): soft uniform target over clicked categories!"""
    with full_precision(log_p_cat):
        yf = tgt.float() * mask.float()
        sc_f = same_cat_m.float()
        cat_pos = ((torch.bmm(sc_f, yf.unsqueeze(-1)).squeeze(-1)) > 0.5).float() * mask.float()
        inv_cnt = (1.0 / sc_f.sum(-1).clamp_min(1.0)) * mask.float()
        w_pos = cat_pos * inv_cnt  # sums to (# clicked distinct categories) per feed!
        n_pos_cat = w_pos.sum(-1, keepdim=True)
        has_pos = (n_pos_cat.squeeze(-1) > 0.5) & (w_feed > 0.0)
        if not has_pos.any():
            return log_p_cat.sum() * 0.0
        loss_f = -((w_pos / n_pos_cat.clamp_min(1e-6)) * log_p_cat.float()).sum(-1)
        wf = w_feed.float() * has_pos.float()
        return (loss_f * wf).sum() / wf.sum().clamp_min(1.0)


def pure_within_cat_qsm_loss(
    wcat_logits: Tensor,
    deconf_off: Tensor,
    tgt: Tensor,
    mask: Tensor,
    same_cat_m: Tensor,
    w_feed: Tensor,
) -> Tensor:
    """100% pure Within-Category QuerySoftMax loss:
    Only supervises candidates inside categories that received >=1 click AND have >=2 candidates!
    Zero cross-category gradient distraction -> directly attacks our +0.290 within-category oracle!
    """
    with full_precision(wcat_logits):
        wl = wcat_logits.float() + deconf_off.float()
        yf = tgt.float() * mask.float()
        sc_f = same_cat_m.float()
        cat_cnt = sc_f.sum(-1)
        # Number of clicks inside each candidate's own category
        cat_clicks = torch.bmm(sc_f, yf.unsqueeze(-1)).squeeze(-1)
        # Valid positive rows: y_i == 1 AND cat_cnt >= 2!
        pos_valid = (yf > 0.5) & (cat_cnt >= 1.5) & mask
        if not pos_valid.any():
            return wcat_logits.sum() * 0.0
        log_p = exact_wcat_log_probs(wl, mask, same_cat_m)
        # Weight per positive = 1 / (cat_clicks_in_cat * n_valid_cats_in_feed) -> equal per feed!
        inv_cnt = 1.0 / cat_cnt.clamp_min(1.0)
        cat_has_valid = ((cat_clicks > 0.5) & (cat_cnt >= 1.5) & mask).float()
        n_valid_cats = (cat_has_valid * inv_cnt).sum(-1, keepdim=True).clamp_min(1.0)
        row_w = (pos_valid.float() / cat_clicks.clamp_min(1.0)) / n_valid_cats
        loss_f = -(row_w * log_p).sum(-1)
        has_f = (pos_valid.any(dim=-1)) & (w_feed > 0.0)
        wf = w_feed.float() * has_f.float()
        return (loss_f * wf).sum() / wf.sum().clamp_min(1.0)


class HierCatColdShieldOmega(nn.Module):
    """v090 Flagship combining Soft Hierarchical Category Decoder + Exact Factorized Logits + ColdShield!"""

    def __init__(
        self,
        view_name: str = "full_g16",
        d_model: int = 320,
        n_heads: int = 8,
        d_hist: int = 512,
        n_history_layers: int = 6,
        n_bidir_hist: int = 2,
        n_cross: int = 3,
        n_blocks: int = 4,
        ffn_mult: int = 2,
        dropout: float = 0.10,
        retrieval_slots: int = 16,
        use_knots: bool = True,
        plr_k: int = 8,
        tabm_k: int = 8,
        st_drop: float = 0.40,
        d_behav: int = 256,
        n_finetune_extras: int = 0,
        phi_knots: np.ndarray | None = None,
        grad_ckpt: bool = False,
    ):
        super().__init__()
        n_dense = hiercat_view_n_dense(view_name)
        self.cfg = dict(
            view_name=view_name, d_model=d_model, n_heads=n_heads,
            d_hist=d_hist, n_history_layers=n_history_layers, n_bidir_hist=n_bidir_hist,
            n_cross=n_cross, n_blocks=n_blocks, ffn_mult=ffn_mult, dropout=dropout,
            retrieval_slots=retrieval_slots, use_knots=bool(use_knots), plr_k=int(plr_k),
            tabm_k=int(tabm_k), st_drop=st_drop, d_behav=int(d_behav), n_finetune_extras=n_finetune_extras,
        )
        self.view_name = view_name
        self.use_knots = bool(use_knots)
        self.tabm_k = int(tabm_k)
        self.st_drop = st_drop
        self.d_behav = int(d_behav)
        self.grad_ckpt = bool(grad_ckpt)
        self.inference_domain = RAND_DOM

        if phi_knots is None:
            phi_knots = np.linspace(0.0, 1.0, 63, dtype=np.float32)
        self.register_buffer("phi_knots", torch.tensor(phi_knots, dtype=torch.float32))
        self.register_buffer("knot_mult", torch.tensor(KNOT_MULT, dtype=torch.float32))
        self.register_buffer("dense_mean", torch.zeros(n_dense))
        self.register_buffer("dense_std", torch.ones(n_dense))

        d = d_model
        # 1. Pretrained 584M RoPE Foundation + Bidirectional Post-RoPE Contextualizer + Funnel
        self.foundation = RoPECausalHistoryFoundation(
            d_model=d_hist, n_heads=8, n_layers=n_history_layers, dropout=min(dropout, 0.08)
        )
        self.hist_to_rank = nn.Linear(d_hist, d) if d_hist != d else nn.Identity()
        self.hist_funnel_emb = nn.Linear(N_FUNNEL_DIM, d)
        nn.init.zeros_(self.hist_funnel_emb.weight); nn.init.zeros_(self.hist_funnel_emb.bias)
        self.bidir_hist = nn.ModuleList([
            GatedTransformerBlock(d, n_heads, dropout, ffn_mult=2, use_swiglu=True)
            for _ in range(n_bidir_hist)
        ])

        # 2. Causal Foundation Intent (14) + BehavMetric-256 Dual-Space Intent (5 incl. beh_cat_rec85!) = 19 cols
        n_int = N_INTENT_V2 + 5
        self.intent_proj = nn.Sequential(nn.Linear(n_int, d), nn.GELU(), nn.Linear(d, d))
        nn.init.zeros_(self.intent_proj[2].weight); nn.init.zeros_(self.intent_proj[2].bias)
        self.intent_wide = nn.Linear(n_int, 1)
        nn.init.zeros_(self.intent_wide.weight); nn.init.zeros_(self.intent_wide.bias)

        # 3. Candidate Token (6x128 incl. cand * h_cat_rec85!) + PLR + Quantile Knots + ColdShield!
        self.category = nn.Embedding(N_CATEGORIES, d)
        self.candidate_content = nn.Linear(6 * EMBEDDING_DIM, d)
        self.candidate_missing_vec = nn.Parameter(torch.zeros(d))
        self.dense_mlp = nn.Sequential(nn.Linear(n_dense, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.plr = PeriodicEmbedding(5, k_freq=plr_k, d_out=d) if plr_k > 0 else None
        if self.use_knots:
            self.fbins = nn.ModuleList([nn.Embedding(68, d // 4) for _ in range(5)])
            self.fbin_proj = nn.Linear(5 * (d // 4), d)
            nn.init.zeros_(self.fbin_proj.weight); nn.init.zeros_(self.fbin_proj.bias)

        # ColdShield: 5 missingness flags + 6 explicit (is_l1 * content) interactions = 11 cols -> zero-init token & score!
        self.cold_tok = nn.Sequential(nn.Linear(11, d // 2), nn.GELU(), nn.Linear(d // 2, d))
        nn.init.zeros_(self.cold_tok[2].weight); nn.init.zeros_(self.cold_tok[2].bias)
        self.cold_score = nn.Sequential(nn.Linear(11, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.cold_score[2].weight); nn.init.zeros_(self.cold_score[2].bias)

        self.candidate_norm = nn.LayerNorm(d)
        self.domain = nn.Embedding(3, d)
        nn.init.normal_(self.domain.weight, std=0.02)

        # 4. Deduplicated Dual-Space TabR Retrieval + Low-Rank CrossNet
        self.retrieval = DedupFunnelHistoryRetrieval(d, retrieval_slots, dropout)
        self.cross_net = nn.ModuleList(LowRankCross(d, rank=max(32, d // 4), dropout=dropout) for _ in range(n_cross))

        # 5. Soft Hierarchical Decoder:
        #    4x Cross-Attn (7-ch) interleaved with [Global, WithinCat-Masked, WithinCat-Masked, Global] Set-Attn (13-ch)
        #    + 2x HierCatCrossSelfBlock (after block 0 and after block 3)!
        self.cross_blocks = nn.ModuleList(
            GatedTransformerBlock(d, n_heads, dropout, ffn_mult, edge_channels=7, use_swiglu=True, init_edge_ch0_sim=True)
            for _ in range(n_blocks)
        )
        self.set_blocks = nn.ModuleList(
            GatedTransformerBlock(d, n_heads, dropout, ffn_mult, edge_channels=13, use_swiglu=True)
            for _ in range(n_blocks)
        )
        self.hier_mid = HierCatCrossSelfBlock(d, n_heads=n_heads, dropout=dropout)
        self.hier_final = HierCatCrossSelfBlock(d, n_heads=n_heads, dropout=dropout)

        # 6. Exact Chain-Rule Factorized Heads + Collapse-Free TabM-K Joint Head!
        self.cat_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.wcat_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.cat_gate_w = nn.Parameter(torch.tensor(0.45))
        self.wcat_gate_w = nn.Parameter(torch.tensor(0.45))

        self.head_norm = nn.LayerNorm(d)
        self.tabm_dr = nn.Parameter(torch.empty(self.tabm_k, d).normal_(0.0, 0.25))
        self.tabm_fc1 = nn.Linear(d, d)
        self.tabm_ds = nn.Parameter(torch.empty(self.tabm_k, d).normal_(0.0, 0.25))
        self.tabm_out = nn.Parameter(torch.empty(self.tabm_k, d).normal_(0.0, 1.0 / math.sqrt(d)))
        self.tabm_bias = nn.Parameter(torch.zeros(self.tabm_k))
        self.position_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.wide = nn.Linear(n_dense, 1)

        self.finetune_mlp = None
        if n_finetune_extras > 0:
            self.finetune_mlp = nn.Sequential(nn.Linear(n_finetune_extras, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
            nn.init.zeros_(self.finetune_mlp[2].weight); nn.init.zeros_(self.finetune_mlp[2].bias)

        self._behav_enc: nn.Module | None = None

    def attach_behav_encoder(self, ckpt_path: Path | None, dev: torch.device) -> None:
        if ckpt_path is None or not ckpt_path.exists():
            return
        bck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        d_out = int(bck.get("d_out", self.d_behav))
        d_hid = int(bck.get("d_hid", 512))
        enc = BehavioralContentEncoder(d_hid=d_hid, d_out=d_out, use_id=False).to(dev)
        enc.load_state_dict(bck.get("pure_state", bck.get("state", bck)), strict=False)
        enc.eval()
        for p in enc.parameters():
            p.requires_grad_(False)
        object.__setattr__(self, "_behav_enc", enc)
        print(f"[HierCat-Omega] Attached frozen zero-lag BehavMetric-{d_out} from {ckpt_path.name}!", flush=True)

    def set_dense_scaling(self, mean: Tensor, std: Tensor) -> None:
        self.dense_mean.copy_(mean)
        self.dense_std.copy_(std.clamp_min(1e-3))

    def use_validation_domain(self) -> None:
        with torch.no_grad():
            self.domain.weight[VAL_DOM] = self.domain.weight[RAND_DOM]
        self.inference_domain = VAL_DOM

    def dense_features(self, batch: dict[str, Tensor]) -> Tensor:
        return compute_hiercat_dense_block(batch, self.view_name, self.phi_knots, st_drop_p=self.st_drop, training=self.training)

    def _encode_foundation(self, batch: dict[str, Tensor], funnel_feat: Tensor):
        hist_u = batch["hist_unit"]
        B, K = hist_u.shape[:2]
        hl = batch["hist_mask"].long().sum(dim=1)
        if K == 0:
            h_zero = torch.zeros((B, 1, EMBEDDING_DIM), device=hist_u.device, dtype=hist_u.dtype)
            f_false = torch.zeros((B, 1), device=hist_u.device, dtype=torch.bool)
            z_zero = torch.zeros((B, 1), device=hist_u.device, dtype=torch.long)
            z_ch = self.foundation.encode(batch["user_unit"], h_zero, f_false, z_zero, z_zero, z_zero, f_false)
            ctx = self.hist_to_rank(z_ch[:, :1])
            cmask = torch.ones((B, 1), dtype=torch.bool, device=hist_u.device)
            vmask = torch.cat([cmask, f_false], dim=1)
            return ctx, cmask, z_ch, vmask, hl, None, f_false

        perm, valid_ch = _left_chrono_perm(hl, K)
        hu_ch = _gather_seq(hist_u, perm)
        hh_ch = _gather_seq(batch["hist_has_emb"], perm) & valid_ch
        hc_ch = _gather_seq(batch["hist_cat"], perm)
        het_ch = _gather_seq(batch["hist_et"], perm)
        hes_ch = _gather_seq(batch["hist_es"], perm)
        if self.training and self.grad_ckpt:
            z_ch = torch.utils.checkpoint.checkpoint(
                self.foundation.encode,
                batch["user_unit"], hu_ch, hh_ch, hc_ch, het_ch, hes_ch, valid_ch,
                use_reentrant=False,
            )
        else:
            z_ch = self.foundation.encode(batch["user_unit"], hu_ch, hh_ch, hc_ch, het_ch, hes_ch, valid_ch)
        z_hist_orig = _gather_seq(z_ch[:, 1:], perm)
        ctx = self.hist_to_rank(torch.cat([z_ch[:, :1], z_hist_orig], dim=1))
        f_pad = torch.cat([torch.zeros((B, 1, N_FUNNEL_DIM), device=hist_u.device, dtype=ctx.dtype), funnel_feat.to(ctx.dtype)], dim=1)
        ctx = ctx + self.hist_funnel_emb(f_pad)
        cmask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=hist_u.device), batch["hist_mask"]], dim=1)
        for blk in self.bidir_hist:
            if self.training and self.grad_ckpt:
                ctx = torch.utils.checkpoint.checkpoint(blk, ctx, cmask, use_reentrant=False)
            else:
                ctx = blk(ctx, cmask)
        vmask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=hist_u.device), valid_ch], dim=1)
        return ctx, cmask, z_ch, vmask, hl, perm, valid_ch

    def compute_next_item_aux(self, z_ch: Tensor, batch: dict[str, Tensor], perm: Tensor | None, valid_ch: Tensor, max_queries: int = 2048, bank_size: int = 4096) -> Tensor:
        if perm is None:
            return z_ch.sum() * 0.0
        dev = z_ch.device
        iid_ch = _gather_seq(batch["hist_iid"], perm)
        hh_ch = _gather_seq(batch["hist_has_emb"], perm) & valid_ch
        hu_ch = _gather_seq(batch["hist_unit"], perm)
        hc_ch = _gather_seq(batch["hist_cat"], perm)
        het_ch = _gather_seq(batch["hist_et"], perm)
        hes_ch = _gather_seq(batch["hist_es"], perm)
        is_new = is_new_chronological(iid_ch, valid_ch) & hh_ch
        idx = torch.nonzero(is_new, as_tuple=False)
        if idx.shape[0] < 16:
            return z_ch.sum() * 0.0
        if idx.shape[0] > max_queries:
            idx = idx[torch.randperm(idx.shape[0], device=dev)[:max_queries]]
        bi, pi = idx[:, 0], idx[:, 1]
        z_sel = z_ch[bi, pi].float()
        val_idx = torch.nonzero(valid_ch & hh_ch & (iid_ch > 0), as_tuple=False)
        if val_idx.shape[0] < 32:
            return z_ch.sum() * 0.0
        bp = torch.randperm(val_idx.shape[0], device=dev)[:min(bank_size, val_idx.shape[0])]
        bank_emb = self.foundation.adapt_item(hu_ch[val_idx[bp, 0], val_idx[bp, 1]].float())
        bank_iid = iid_ch[val_idx[bp, 0], val_idx[bp, 1]]
        with full_precision(z_sel):
            pos_emb = self.foundation.adapt_item(hu_ch[bi, pi].float())
            pos_iid = iid_ch[bi, pi]
            tau = self.foundation.log_tau.float().exp().clamp(1.0, 30.0)
            q1 = _safe_unit(self.foundation.next1_proj(z_sel))
            pl1 = (q1 * pos_emb).sum(-1, keepdim=True) * tau
            nl1 = ((q1 @ bank_emb.T) * tau).masked_fill(pos_iid[:, None] == bank_iid[None, :], -1e4)
            l_emb = F.cross_entropy(torch.cat([pl1, nl1], dim=1), torch.zeros(pl1.shape[0], dtype=torch.long, device=dev))
            l_cat = F.cross_entropy(self.foundation.next_cat_head(z_sel), hc_ch[bi, pi].clamp(0, N_CATEGORIES - 1))
            l_tx = F.binary_cross_entropy_with_logits(self.foundation.next_tx_head(z_sel).squeeze(-1), (het_ch[bi, pi] > 1).float())
            m_fd = hes_ch[bi, pi] == 1
            if m_fd.sum() >= 16:
                qfd = _safe_unit(self.foundation.next_feed_proj(z_sel[m_fd]))
                plf = (qfd * pos_emb[m_fd]).sum(-1, keepdim=True) * tau
                nlf = ((qfd @ bank_emb.T) * tau).masked_fill(pos_iid[m_fd, None] == bank_iid[None, :], -1e4)
                l_fd = F.cross_entropy(torch.cat([plf, nlf], dim=1), torch.zeros(plf.shape[0], dtype=torch.long, device=dev))
            else:
                l_fd = l_emb * 0.0
            return l_emb + 0.35 * l_fd + 0.30 * l_cat + 0.15 * l_tx

    def forward(
        self,
        batch: dict[str, Tensor],
        dense: Tensor | None = None,
        with_position_scores: bool = False,
        return_members: bool = False,
        with_next_aux: bool = False,
        return_aux_heads: bool = False,
    ):
        if dense is None:
            dense = self.dense_features(batch)
        # Extract un-normalized key cols BEFORE standardizing for ColdShield missingness detection!
        # In compute_dense_block: cols 15=phi5, 22=cos_u, 24=best_h; in full_g16 inputs start at col 100!
        with torch.no_grad():
            phi5_raw = dense[..., 15].float()
            cos_u_raw = dense[..., 22].float()
            best_h_raw = dense[..., 24].float()
            if self.view_name == "full_g16":
                # inputs are at cols [100..140): covis3=[100:103], xp=[103], ctx20=[104:124], g16=[124:140]
                has_covis = (dense[..., 100:103].abs().sum(-1) > 1e-5).float()
                has_xp = (dense[..., 103].abs() > 1e-5).float()
                has_g16 = (dense[..., 124:140].abs().sum(-1) > 1e-5).float()
                is_l1 = ((has_covis + has_xp + has_g16) < 0.5).float()
            elif self.view_name == "poplight":
                has_covis = torch.zeros_like(phi5_raw)
                has_xp = (dense[..., 120].abs() > 1e-5).float()
                has_g16 = torch.zeros_like(phi5_raw)
                is_l1 = 1.0 - has_xp
            else:  # pure_content
                has_covis = torch.zeros_like(phi5_raw)
                has_xp = torch.zeros_like(phi5_raw)
                has_g16 = torch.zeros_like(phi5_raw)
                is_l1 = torch.ones_like(phi5_raw)
            has_emb = (~batch["cand_no_emb"]).float()

        dense = ((dense - self.dense_mean) / self.dense_std).clamp(-6.0, 6.0)
        cand, user = batch["cand_unit"], batch["user_unit"]
        mask = batch["cand_mask"]
        B, M = mask.shape
        w = mask.float()
        cnt = w.sum(1, keepdim=True).clamp_min(1.0)
        K = batch["hist_mask"].shape[1]

        # 0. GPU History Deduplication & Same-Cat History Anchor (reuse caches from dense_features!)
        dedup_c = batch.pop("_dedup_cache", None)
        if dedup_c is not None:
            is_mr, funnel_feat = dedup_c
        else:
            is_mr, funnel_feat = compute_history_dedup_and_funnel(batch["hist_iid"], batch["hist_et"], batch["hist_mask"])
        hist_dedup_has = batch["hist_has_emb"] & is_mr

        hcat_c = batch.pop("_hcat_cache", None)
        if hcat_c is not None:
            h_cat_rec85, cos_c85_raw, _ = hcat_c
        else:
            h_cat_rec85, cos_c85_raw, _, _, _ = compute_same_cat_hist_anchors(batch)

        # 1. Pretrained 584M RoPE Foundation + Bidirectional Post-RoPE Contextualizer
        ctx, cmask, z_ch, vmask, hl, perm, valid_ch = self._encode_foundation(batch, funnel_feat)
        next_loss = self.compute_next_item_aux(z_ch, batch, perm, valid_ch) if (with_next_aux and self.training) else None

        z_last = z_ch[torch.arange(B, device=cand.device), hl]
        mi_w = self.foundation.mi_attn(z_ch).masked_fill(~vmask[..., None], PADDING_LOGIT)
        mi_a = torch.softmax(mi_w.float(), dim=1).to(z_ch.dtype)
        mi_st = torch.einsum("blk,bld->bkd", mi_a, z_ch)

        # 2. Frozen Zero-Lag BehavMetric-256 Dual Space (+ same-cat BehavMetric-256 history anchor!)
        cos_behav_h = None
        cos_behav_cc = None
        b_h85_s = b_best = b_top3 = b_fcent = b_cat85 = torch.zeros((B, M), device=cand.device, dtype=torch.float32)
        if self._behav_enc is not None:
            _b_dt = torch.bfloat16 if (cand.device.type == "cuda" and torch.cuda.get_device_capability(cand.device)[0] >= 8) else torch.float16
            with torch.no_grad(), torch.autocast(cand.device.type, dtype=_b_dt, enabled=(cand.device.type == "cuda")):
                c_ok_f = (~batch["cand_no_emb"]).float()
                b_cand = _safe_unit(
                    self._behav_enc.encode_pure(cand.reshape(-1, EMBEDDING_DIM), batch["cand_cat"].reshape(-1)).float().view(B, M, -1)
                ) * c_ok_f[..., None]
                if K > 0:
                    b_hist = _safe_unit(
                        self._behav_enc.encode_pure(batch["hist_unit"].reshape(-1, EMBEDDING_DIM), batch["hist_cat"].reshape(-1)).float().view(B, K, -1)
                    ) * batch["hist_has_emb"].float()[..., None]
                    cos_behav_h = torch.einsum("bmd,bkd->bmk", b_cand, b_hist)
                    hw = (0.85 ** torch.arange(K, device=cand.device, dtype=torch.float32))[None, :] * batch["hist_has_emb"].float()
                    bh85 = _safe_unit((b_hist * hw[..., None]).sum(dim=1))
                    # Same-category BehavMetric-256 recency centroid cosine!
                    same_ch = ((batch["cand_cat"][:, :, None] == batch["hist_cat"][:, None, :]) & batch["hist_has_emb"][:, None, :]).float()
                    w_ch = same_ch * (0.85 ** torch.arange(K, device=cand.device, dtype=torch.float32))[None, None, :]
                    bh_cat = _safe_unit(torch.bmm(w_ch, b_hist))
                    b_cat85 = (b_cand * bh_cat).sum(-1) * ((same_ch.sum(-1) > 0.5).float() * c_ok_f)
                else:
                    bh85 = torch.zeros((B, b_cand.shape[-1]), device=cand.device, dtype=torch.float32)
                cos_behav_cc = torch.einsum("bmd,bnd->bmn", b_cand, b_cand)
                b_h85_s = torch.einsum("bmd,bd->bm", b_cand, bh85) * c_ok_f
                if K > 0:
                    cb_d = cos_behav_h.masked_fill(~(hist_dedup_has[:, None, :] & (~batch["cand_no_emb"])[:, :, None]), -1.5)
                    b_best = cb_d.max(dim=-1).values
                    b_best = torch.where(b_best > -1.2, b_best, torch.zeros_like(b_best))
                    k3 = min(3, K)
                    bt3 = cb_d.topk(k3, dim=-1).values
                    bt3m = (bt3 > -1.2).float()
                    b_top3 = torch.where(bt3m.sum(-1) > 0, (bt3.clamp_min(-1.0) * bt3m).sum(-1) / bt3m.sum(-1).clamp_min(1.0), torch.zeros_like(b_best))
                bf_mean = _safe_unit((b_cand * (mask & (~batch["cand_no_emb"])).float()[..., None]).sum(dim=1, keepdim=True))
                b_fcent = (b_cand * bf_mean).sum(-1) * c_ok_f

        with full_precision(z_last):
            c_ok_f = (~batch["cand_no_emb"]).float()
            c_ad = self.foundation.adapt_item(cand.float()) * c_ok_f[..., None]
            q1 = _safe_unit(self.foundation.next1_proj(z_last.float()))
            q_far = _safe_unit(self.foundation.next_far_proj(z_last.float()))
            q_fd = _safe_unit(self.foundation.next_feed_proj(z_last.float()))
            q_mi = _safe_unit(self.foundation.next1_proj(mi_st.float()))
            q_all = torch.cat([q1[:, None, :], q_far[:, None, :], q_fd[:, None, :], q_mi], dim=1)
            sims = torch.einsum("bmd,bqd->bmq", c_ad, q_all)
            sim1 = sims[..., 0]
            sim_raw1 = torch.einsum("bmd,bd->bm", cand.float(), q1) * c_ok_f
            sim_mi_max = sims[..., 3:7].max(dim=-1).values
            logp_cat_h = F.log_softmax(self.foundation.next_cat_head(z_last.float()), dim=-1)
            c_lp = logp_cat_h.gather(1, batch["cand_cat"].clamp(0, N_CATEGORIES - 1))
            p_tx = torch.sigmoid(self.foundation.next_tx_head(z_last.float())).expand(B, M)
            intent_feats = torch.stack([
                sim1, sims[..., 1], sims[..., 2], sims[..., 3], sims[..., 4], sims[..., 5], sims[..., 6],
                sim_mi_max, sim_raw1, _safe_zscore(sim1, w, cnt).clamp(-5.0, 5.0), _pct_rank(sim1.detach(), mask, cnt),
                (c_lp + 4.0).clamp(-6.0, 4.0) / 4.0, _safe_zscore(c_lp, w, cnt).clamp(-5.0, 5.0), p_tx,
                b_h85_s, b_best, b_top3, b_fcent, b_cat85,
            ], dim=-1)  # [B, M, 19]

        # ColdShield feature vector (11 cols: 5 missingness flags + 6 explicit is_l1 * content interactions!)
        cold_feats = torch.stack([
            is_l1, has_covis, has_xp, has_g16, has_emb,
            is_l1 * cos_u_raw, is_l1 * best_h_raw.clamp(-1.0, 1.0), is_l1 * cos_c85_raw,
            is_l1 * b_h85_s, is_l1 * phi5_raw.clamp(-2.0, 2.0), is_l1 * sim1.detach(),
        ], dim=-1)  # [B, M, 11]

        # 3. Candidate Token (with cand * h_cat_rec85!) + PLR + Knots + ColdShield + Domain
        with torch.no_grad():
            c_ok_w = (mask & (~batch["cand_no_emb"])).float()[..., None]
            e_fmean = (cand.float() * c_ok_w).sum(dim=1, keepdim=True) / c_ok_w.sum(dim=1, keepdim=True).clamp_min(1.0)
            h85, _, htx, _ = _history_centroids(batch)
            cand_in = torch.cat([
                cand, (cand.float() - e_fmean).to(cand.dtype), cand * user[:, None, :],
                cand * h85[:, None, :].to(cand.dtype), cand * htx[:, None, :].to(cand.dtype),
                cand * h_cat_rec85.to(cand.dtype),
            ], dim=-1)

        tok = (
            self.candidate_content(cand_in)
            + self.category(batch["cand_cat"])
            + self.dense_mlp(dense)
            + self.intent_proj(intent_feats.to(dense.dtype))
            + self.cold_tok(cold_feats.to(dense.dtype))
            + batch["cand_no_emb"][..., None].float() * self.candidate_missing_vec
        )
        if self.plr is not None:
            tok = tok + self.plr(batch["cand_num"].to(tok.dtype))
        if self.use_knots:
            bins = (batch["cand_num"] * self.knot_mult).round().long().clamp(0, 67)
            tok = tok + self.fbin_proj(torch.cat([self.fbins[k](bins[..., k]) for k in range(5)], dim=-1))
        tok = self.candidate_norm(tok)
        mix = batch.get("domain_mix")
        if mix is None:
            mix = F.one_hot(torch.full((B,), self.inference_domain, device=cand.device), 3).float()
        tok = tok + (mix.float() @ self.domain.weight)[:, None, :].to(tok.dtype)
        if self.finetune_mlp is not None:
            tok = tok + self.finetune_mlp(batch["finetune_extras"].to(tok.dtype))

        # 4. Deduplicated Dual-Space TabR Retrieval + Low-Rank CrossNet
        cos_h = torch.einsum("bmd,bkd->bmk", cand, batch["hist_unit"]) * batch["hist_has_emb"][:, None, :]
        tok = tok + self.retrieval(
            cand, batch["hist_unit"], hist_dedup_has, batch["hist_et"], batch["hist_es"],
            funnel_feat, cos_h, cos_behav_h, batch["cand_no_emb"],
        )
        x0 = tok
        for cr in self.cross_net:
            tok = cr(x0, tok)

        # 5. Build Cross-Attn (7-ch), Cat-Hist (4-ch), and CC (13-ch) Edges + Same-Cat Mask!
        cos_u = torch.einsum("bmd,bd->bm", cand, user)
        prior = torch.cat([cos_u[..., None], cos_h], dim=-1)
        with torch.no_grad():
            hm_f = batch["hist_mask"].float()
            sc_ch = ((batch["cand_cat"][:, :, None] == batch["hist_cat"][:, None, :]) & batch["hist_mask"][:, None, :]).float()
            tx_ch = ((batch["hist_et"] > 1).float() * hm_f)[:, None, :].expand(B, M, K)
            ck_ch = ((batch["hist_et"] == 1).float() * hm_f)[:, None, :].expand(B, M, K)
            rec_ch = ((1.0 / (1.0 + torch.arange(K, device=cand.device, dtype=torch.float32) / 4.0))[None, None, :] * hm_f[:, None, :]).expand(B, M, K)
            beh_ch = cos_behav_h.float() if cos_behav_h is not None else torch.zeros((B, M, K), device=cand.device, dtype=torch.float32)
            z_u = torch.zeros((B, M, 1), device=cand.device, dtype=torch.float32)
            o_u = torch.ones((B, M, 1), device=cand.device, dtype=torch.float32)
            cross_edge = torch.stack([
                prior.float(), torch.cat([z_u, sc_ch], -1), torch.cat([z_u, tx_ch], -1),
                torch.cat([z_u, ck_ch], -1), torch.cat([z_u, rec_ch], -1),
                torch.cat([o_u, torch.zeros((B, M, K), device=cand.device, dtype=torch.float32)], -1),
                torch.cat([z_u, beh_ch], -1),
            ], dim=-1)
            cat_hist_edge = torch.stack([
                torch.cat([z_u, sc_ch], -1), torch.cat([z_u, tx_ch], -1),
                torch.cat([z_u, ck_ch], -1), torch.cat([z_u, rec_ch], -1),
            ], dim=-1)

            c_ok_pair = (mask & (~batch["cand_no_emb"]))
            p_ok = c_ok_pair[:, :, None] & c_ok_pair[:, None, :]
            cos_cc = torch.einsum("bmd,bnd->bmn", cand.float(), cand.float()) * p_ok.float()
            same_cat_bool = (batch["cand_cat"][:, :, None] == batch["cand_cat"][:, None, :]) & mask[:, :, None] & mask[:, None, :]
            # Ensure self-attention never has all-False row even on padded slots
            eye_m = torch.eye(M, dtype=torch.bool, device=cand.device)[None, :, :]
            same_cat_attn = same_cat_bool | eye_m
            same_cat = same_cat_bool.float()
            num_f = batch["cand_num"].float()
            df1 = num_f[:, :, 0:1] - num_f[:, None, :, 0]
            df2 = ((num_f[:, :, 1:2] - num_f[:, None, :, 1]).abs() < 1e-5).float()
            df3 = num_f[:, :, 2:3] - num_f[:, None, :, 2]
            df4 = num_f[:, :, 3:4] - num_f[:, None, :, 3]
            df5 = num_f[:, :, 4:5] - num_f[:, None, :, 4]
            d_cosu = cos_u.float()[:, :, None] - cos_u.float()[:, None, :]
            nd_flag = ((cos_cc > 0.80) & p_ok).float()
            inv_dn = torch.rsqrt((2.0 * (1.0 - cos_cc)).clamp_min(1e-4)) * nd_flag
            c_h85 = torch.einsum("bmd,bd->bm", cand.float(), h85)
            udiff_h85 = ((c_h85[:, :, None] - c_h85[:, None, :]) * inv_dn).clamp(-3.0, 3.0)
            udiff_u = (d_cosu * inv_dn).clamp(-3.0, 3.0)
            if cos_behav_cc is not None:
                bcc = cos_behav_cc.float() * p_ok.float()
                inv_bdn = torch.rsqrt((2.0 * (1.0 - bcc)).clamp_min(1e-4)) * nd_flag
                bdiff_h = ((b_h85_s[:, :, None] - b_h85_s[:, None, :]) * inv_bdn).clamp(-3.0, 3.0)
            else:
                bcc = torch.zeros_like(cos_cc)
                bdiff_h = torch.zeros_like(cos_cc)
            cc_edge = torch.stack([
                cos_cc, same_cat, df1, df2, df3, df4, df5, d_cosu, nd_flag,
                bcc, udiff_h85, udiff_u, bdiff_h,
            ], dim=-1)

        # Two-Level Soft Hierarchical Decoder:
        #   blk 0: Cross + Global Set -> HierCatCrossSelf (mid)
        #   blk 1: Cross + STRICTLY WITHIN-CATEGORY Set (zero cross-cat noise!)
        #   blk 2: Cross + STRICTLY WITHIN-CATEGORY Set (deep within-cat comparison!)
        #   blk 3: Cross + Global Set -> HierCatCrossSelf (final)
        n_b = len(self.cross_blocks)
        for bi, (cb, sb) in enumerate(zip(self.cross_blocks, self.set_blocks)):
            tok = cb(tok, cmask, context=ctx, edge_feat=cross_edge)
            if 0 < bi < n_b - 1:
                # Strictly within-category candidate attention! (mask via edge_feat + attn_mask)
                # GatedAttention applies `~context_mask`, so we pass `same_cat_attn` by adding -1e4 bias on diff-cat!
                # Actually GatedTransformerBlock takes context_mask [B, M]; mask diff-cat cleanly via dedicated SDPA!
                tok = self._within_cat_set_block(sb, tok, same_cat_attn, cc_edge)
            else:
                tok = sb(tok, mask, edge_feat=cc_edge)
            if bi == 0:
                tok, _ = self.hier_mid(tok, mask, same_cat_bool, ctx, cmask, cat_hist_edge)
        tok, cat_ctx = self.hier_final(tok, mask, same_cat_bool, ctx, cmask, cat_hist_edge)

        # 6. Exact Chain-Rule Factorized Heads + Collapse-Free TabM-K Joint Head + ColdShield!
        with full_precision(tok):
            cat_raw = self.cat_head(cat_ctx.float()).squeeze(-1)
            log_p_cat = exact_cat_log_probs(cat_raw, mask, same_cat_bool)
            wcat_raw = self.wcat_head(tok.float()).squeeze(-1)
            log_p_wcat = exact_wcat_log_probs(wcat_raw, mask, same_cat_bool)

            wide_s = (
                self.wide(dense.float()).squeeze(-1)
                + self.intent_wide(intent_feats.float()).squeeze(-1)
                + self.cold_score(cold_feats.float()).squeeze(-1)
            )
            hn = self.head_norm(tok.float())
            z = hn[:, :, None, :] * (1.0 + self.tabm_dr[None, None, :, :])
            z = F.gelu(self.tabm_fc1(z))
            z = z * (1.0 + self.tabm_ds[None, None, :, :])
            joint_k = (z * self.tabm_out[None, None, :, :]).sum(-1) + self.tabm_bias[None, None, :] + wide_s.unsqueeze(-1)
            hier_comb = (self.cat_gate_w * log_p_cat + self.wcat_gate_w * log_p_wcat).unsqueeze(-1)
            sc_k = joint_k + hier_comb
            sc = sc_k if return_members else sc_k.mean(dim=-1)

        if with_position_scores:
            psc = self.position_head(tok).squeeze(-1)
            if return_aux_heads:
                return sc, psc, next_loss, log_p_cat, wcat_raw, same_cat_bool, is_l1
            if with_next_aux:
                return sc, psc, next_loss
            return sc, psc
        return sc

    def _within_cat_set_block(self, blk: GatedTransformerBlock, x: Tensor, same_cat_attn: Tensor, edge_feat: Tensor) -> Tensor:
        """Run GatedTransformerBlock strictly masked to same-category neighbors `[B, M, M]`!"""
        B, M, D = x.shape
        att = blk.attention
        h = att.n_heads
        q_in = blk.norm_query(x)
        q = att.query(q_in).view(B, M, h, D // h).transpose(1, 2)
        k = att.key(q_in).view(B, M, h, D // h).transpose(1, 2)
        v = att.value(q_in).view(B, M, h, D // h).transpose(1, 2)
        attn_mask = att.edge_proj(edge_feat.to(q_in.dtype)).permute(0, 3, 1, 2)
        attn_mask = attn_mask.masked_fill(~same_cat_attn[:, None, :, :], float("-inf")).to(q.dtype)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=att.dropout if self.training else 0.0)
        out = out * torch.sigmoid(att.gate(q_in)).view(B, M, h, D // h).transpose(1, 2)
        x = x + blk.dropout(att.output(out.transpose(1, 2).reshape(B, M, D)))
        return x + blk.dropout(blk.ffn(blk.norm_ffn(x)))


def compute_sliced_val_metrics(vs: np.ndarray, val: OmegaFastSplit, nn_dir: Path, late_v: np.ndarray) -> dict:
    """Compute our 8 mandatory PDF-2 & PDF-3 sliced diagnostics on val!"""
    m = val.feed_sizes.astype(np.int32)
    y = val.targets.astype(np.float64)
    cat = np.load(nn_dir / "val/category_id.npy").astype(np.int32)
    stic = np.load(nn_dir / "val/st_ic.npy").astype(np.int32)
    h = np.load(nn_dir / "val/h.npy").astype(np.int32)
    hcat = np.load(nn_dir / "val/history__category_id.npy").astype(np.int32)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
    nd = ndcg_by_group(y, vs, m, (None,))["ndcg"]

    hi_cat = np.zeros(len(m), dtype=bool)
    rare_cat = np.zeros(len(m), dtype=bool)
    top1_cat_ok = 0
    wcat_top1_ok = 0
    top3_new_y = []
    top3_old_y = []

    for i in range(len(m)):
        a, b = int(co[i]), int(co[i + 1])
        ha, hb = int(ho[i]), int(ho[i + 1])
        yi = y[a:b]; si = vs[a:b]; ci = cat[a:b]; fr = (stic[a:b] == 0)
        uc = np.unique(ci)
        hi_cat[i] = len(uc) > 10
        ord_i = np.argsort(-si, kind="mergesort")
        pos_cats = set(ci[yi > 0.5].tolist())
        if ci[ord_i[0]] in pos_cats:
            top1_cat_ok += 1
        for pc in pos_cats:
            ic = np.flatnonzero(ci == pc)
            if yi[ic[int(np.argmax(si[ic]))]] > 0.5:
                wcat_top1_ok += 1
                break
        if hb > ha and pos_cats:
            hc = hcat[ha:hb]
            max_sh = max((hc == pc).mean() for pc in pos_cats)
            rare_cat[i] = max_sh < 0.05
        t3 = ord_i[:3]
        for idx in t3:
            if fr[idx]:
                top3_new_y.append(yi[idx])
            else:
                top3_old_y.append(yi[idx])

    ctr_n = float(np.mean(top3_new_y)) if top3_new_y else 0.0
    ctr_o = float(np.mean(top3_old_y)) if top3_old_y else 1e-6
    return dict(
        nd_gt10cat=round(float(nd[hi_cat].mean()), 6),
        top1_cat_pct=round(100.0 * top1_cat_ok / len(m), 2),
        wcat_top1_pct=round(100.0 * wcat_top1_ok / len(m), 2),
        nd_rare_cat=round(float(nd[rare_cat].mean()), 6) if rare_cat.any() else 0.0,
        top3_new_ratio=round(ctr_n / max(ctr_o, 1e-6), 4),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--view", choices=("full_g16", "poplight", "pure_content"), default="full_g16")
    ap.add_argument("--foundation-ckpt", type=Path, required=True)
    ap.add_argument("--init-ckpt", type=Path, default=None)
    ap.add_argument("--behav-ckpt", type=Path, default=None)
    ap.add_argument("--deconf-npz", type=Path, required=True)
    ap.add_argument("--p-rand", type=Path, required=True)
    ap.add_argument("--hindsight-rows", type=Path, default=None)
    ap.add_argument("--hs-weight", type=float, default=0.20)
    ap.add_argument("--nn-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--hfeat-dir", type=Path, required=True)
    ap.add_argument("--f32-dir", type=Path, required=True)
    ap.add_argument("--g16-dir", type=Path, required=True)
    ap.add_argument("--phi-npz", type=Path, required=True)
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--tw-start", type=float, default=0.60)
    ap.add_argument("--tw-end", type=float, default=0.60)
    ap.add_argument("--teacher-temp", type=float, default=1.02)
    ap.add_argument("--cat-w", type=float, default=0.10)
    ap.add_argument("--wcat-w", type=float, default=0.15)
    ap.add_argument("--ndcg-w", type=float, default=0.02)
    ap.add_argument("--cold-click-boost", type=float, default=0.30)
    ap.add_argument("--m-pow", type=float, default=0.10)
    ap.add_argument("--end-alpha", type=float, default=0.20)
    ap.add_argument("--pos-alpha", type=float, default=0.50)
    ap.add_argument("--next-w", type=float, default=0.08)
    ap.add_argument("--pos-w-start", type=float, default=0.35)
    ap.add_argument("--pos-w-end", type=float, default=0.08)
    ap.add_argument("--d", type=int, default=320)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--bidir-hist", type=int, default=2)
    ap.add_argument("--tabm-k", type=int, default=8)
    ap.add_argument("--st-drop", type=float, default=0.40)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1.4e-3)
    ap.add_argument("--found-lr-mult", type=float, default=0.25)
    ap.add_argument("--warmup-steps", type=int, default=450)
    ap.add_argument("--cooldown-frac", type=float, default=0.30)
    ap.add_argument("--max-cand", type=int, default=14336)
    ap.add_argument("--max-feeds", type=int, default=320)
    ap.add_argument("--rand-cd-rate", type=float, default=0.03)
    ap.add_argument("--eval-every", type=int, default=3500)
    ap.add_argument("--seed", type=int, default=9501)
    ap.add_argument("--grad-ckpt", action="store_true", default=False)
    ap.add_argument("--lazy-test", action="store_true", default=False, help="Defer loading test split until end of training (saves ~2GB RAM on 12GB T4!)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    a.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    fck = torch.load(a.foundation_ckpt, map_location="cpu", weights_only=False)
    fcfg = fck.get("cfg", {})
    d_hist = int(fcfg.get("d_model", 512))
    n_hL = int(fcfg.get("n_layers", 6))

    phi_knots = np.load(a.phi_npz)["phi_knots"].astype(np.float32) if a.phi_npz.exists() else None
    f32 = a.f32_dir if a.f32_dir.exists() else None
    g16 = a.g16_dir if ("g16" in a.view and a.g16_dir.exists()) else None

    deconf = np.load(a.deconf_npz)
    delta_end_g = torch.from_numpy(deconf["delta_end"].astype(np.float32)).to(dev)
    b_pos_g = torch.from_numpy(deconf["b_pos"].astype(np.float32)).to(dev)
    idcg_lut = make_idcg_lut(dev)

    tr = OmegaFastSplit("train", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="cpu")
    val = OmegaFastSplit("val", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="cpu")
    test = None if a.lazy_test else OmegaFastSplit("test", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="cpu")

    p_rand = np.nan_to_num(np.load(a.p_rand).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    tr.set_domain_mix(p_rand)
    rand_feeds = np.flatnonzero(p_rand > 0.5)
    expl = ExplorationStream(tr.feed_sizes, rand_feeds, a.rand_cd_rate, a.seed + 77, a.max_cand, a.max_feeds)

    hs_mask_cpu = None
    if a.hindsight_rows is not None and a.hindsight_rows.exists() and a.hs_weight > 0.0:
        hs_rows = np.load(a.hindsight_rows)
        hs_mask_cpu = torch.zeros(tr.n_cand, dtype=torch.bool)
        hs_mask_cpu[torch.from_numpy(hs_rows.astype(np.int64))] = True

    teacher = torch.from_numpy(np.asarray(np.load(a.teacher, mmap_mode="r"), dtype=np.float16)).to(tr.sdev)
    _evict_file(a.teacher)

    model = HierCatColdShieldOmega(
        view_name=a.view, d_model=a.d, n_heads=a.heads, d_hist=d_hist, n_history_layers=n_hL,
        n_bidir_hist=a.bidir_hist, n_blocks=a.blocks, tabm_k=a.tabm_k, st_drop=a.st_drop,
        phi_knots=phi_knots, grad_ckpt=a.grad_ckpt,
    ).to(dev)
    model.foundation.load_state_dict(fck["state"], strict=True)
    model.attach_behav_encoder(a.behav_ckpt, dev)

    all_feeds = np.arange(tr.n_feeds, dtype=np.int64)
    mu, sd = compute_dense_stats(tr, model, all_feeds, n_batches=50, seed=a.seed)
    model.set_dense_scaling(mu, sd)
    if a.init_ckpt is not None and a.init_ckpt.exists():
        ick = torch.load(a.init_ckpt, map_location="cpu", weights_only=False)
        raw_sd = ick.get("state", ick)
        cur_sd = model.state_dict()
        filt_sd = {k: v for k, v in raw_sd.items() if k in cur_sd and cur_sd[k].shape == v.shape and k not in ("dense_mean", "dense_std")}
        miss, unexp = model.load_state_dict(filt_sd, strict=False)
        print(f"[INIT-CKPT] Shape-safe loaded {len(filt_sd)}/{len(cur_sd)} tensors from {a.init_ckpt.name} (miss={len(miss)}, skipped={len(raw_sd)-len(filt_sd)})", flush=True)
    print(f"[HierCat-ColdShield-Omega] view={a.view} st_drop={a.st_drop} params={sum(p.numel() for p in model.parameters() if p.requires_grad):,} dense_dim={len(mu)}", flush=True)

    opts = build_clean_normuon_adamw(model, learning_rate=a.lr, weight_decay=0.02, found_lr_mult=a.found_lr_mult)
    steps_per_ep = len(plan_bucket_batches(tr.feed_sizes, all_feeds, a.max_cand, a.max_feeds, shuffle=False))
    total_steps = int(round(steps_per_ep * a.epochs))
    sched = WSDSchedule.from_fraction(total_steps, a.lr, a.warmup_steps, a.cooldown_frac)
    print(f"[SCHED] steps/ep={steps_per_ep:,} total={total_steps:,} cooldown_from={sched.cooldown_start:,} tw={a.tw_start}->{a.tw_end}", flush=True)

    _, _, late_v = val_splits(str(a.nn_dir))
    all_v = val.feed_sizes > 0; long_v = val.feed_sizes > 160; short_v = val.feed_sizes < 50
    rng = np.random.default_rng(a.seed)
    log = []
    best_ndcg = -1.0; best_qsm = 999.0
    step = 0; loss_acc = 0.0; n_acc = 0

    def evaluate(tag: str):
        nonlocal best_ndcg, best_qsm
        vs = predict_split(model, val)
        nd = ndcg_by_group(val.targets, vs, val.feed_sizes, (None,))["ndcg"]
        qa = float(qsm_loss_np(vs, val.targets, val.feed_sizes, all_v))
        ql = float(qsm_loss_np(vs, val.targets, val.feed_sizes, late_v))
        sl = compute_sliced_val_metrics(vs, val, a.nn_dir, late_v)
        rec = dict(
            tag=tag, step=step, ep=round(step / steps_per_ep, 2), lr=round(sched.lr(step), 6),
            loss=round(loss_acc / max(1, n_acc), 5),
            val=round(float(nd.mean()), 6), late=round(float(nd[late_v].mean()), 6),
            m_lt50=round(float(nd[short_v].mean()), 6), m_gt160=round(float(nd[long_v].mean()), 6),
            qsm=round(qa, 5), qsm_late=round(ql, 5), **sl,
            mins=round((time.time() - t0) / 60.0, 1),
        )
        log.append(rec)
        mark = ""
        if rec["val"] > best_ndcg:
            best_ndcg = rec["val"]; mark += " *ND"
            np.save(a.output / "val_scores_best.npy", vs)
            if test is not None:
                np.save(a.output / "test_scores_best.npy", predict_split(model, test))
            else:
                torch.save({"arch": "hiercat_omega", "cfg": model.cfg, "state": {k: v.cpu() for k, v in model.state_dict().items()}, "step": step}, a.output / "best_nd.pt")
        if qa < best_qsm:
            best_qsm = qa; mark += " *QSM"
            np.save(a.output / "val_scores_qsm.npy", vs)
            if test is not None:
                np.save(a.output / "test_scores_qsm.npy", predict_split(model, test))
            torch.save({"arch": "hiercat_omega", "cfg": model.cfg, "state": {k: v.cpu() for k, v in model.state_dict().items()}, "step": step, "log": log}, a.output / "best_qsm.pt")
        print(
            f"  [{tag:5s}] st={step:5d} ep={rec['ep']:.2f} | ALL={rec['val']:.5f} LA={rec['late']:.5f} M>160={rec['m_gt160']:.5f} "
            f"| >10c={sl['nd_gt10cat']:.5f} Cat@1={sl['top1_cat_pct']:.1f}% WCat@1={sl['wcat_top1_pct']:.1f}% L1r={sl['top3_new_ratio']:.3f} "
            f"| Q={qa:.5f} Ql={ql:.5f} ({rec['mins']:.1f}m){mark}",
            flush=True,
        )
        (a.output / "log.json").write_text(json.dumps(log, indent=2))

    def batch_stream():
        s_local = 0
        while s_local < total_steps:
            batches = plan_bucket_batches(tr.feed_sizes, all_feeds, a.max_cand, a.max_feeds, shuffle=True, rng=rng)
            for bf in batches:
                if s_local >= total_steps:
                    break
                if sched.in_cooldown(s_local) and expl.should_replace():
                    bf = expl.next_batch()
                bf_arr = np.asarray(bf, dtype=np.int64)
                b = tr.gather(bf_arr, with_positions=True)
                t_sc = teacher[b["cand_row"].to(teacher.device)].to(dev, non_blocking=True).float()
                hs_m = hs_mask_cpu[b["cand_row"].cpu()].to(dev, non_blocking=True) if hs_mask_cpu is not None else None
                yield b, t_sc, hs_m
                s_local += 1

    q: queue.Queue = queue.Queue(maxsize=3)
    stop_ev = threading.Event()
    err_box: list[BaseException] = []

    def producer():
        try:
            for item in batch_stream():
                if stop_ev.is_set():
                    break
                q.put(item)
        except BaseException as e:
            err_box.append(e)
        finally:
            q.put(None)

    th = threading.Thread(target=producer, daemon=True)
    th.start()
    use_bf16 = (dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_amp = (dev.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))
    model.train()

    while True:
        item = q.get()
        if item is None:
            break
        b, t_sc, hs_m = item
        base_lr = sched.lr(step)
        for o in opts:
            for g in o.param_groups:
                g["lr"] = base_lr * g.get("lr_mult", 1.0)

        if step < sched.cooldown_start:
            tw_cur = a.tw_start
        else:
            frac = min(1.0, (step - sched.cooldown_start) / max(1, total_steps - sched.cooldown_start))
            tw_cur = a.tw_end + 0.5 * (a.tw_start - a.tw_end) * (1.0 + math.cos(math.pi * frac))

        dense = model.dense_features(b)
        with torch.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
            sc, psc, l_next, log_p_cat, wcat_raw, same_cat_bool, is_l1 = model(
                b, dense, with_position_scores=True, return_members=True,
                with_next_aux=(a.next_w > 0.0), return_aux_heads=True,
            )

        mask = b["cand_mask"]; tgt = b["target"]; cat = b["cand_cat"]
        w_feed = compute_feed_weights(mask, tgt, m_pow=a.m_pow)
        # Optional mild cold-click upweighting on feeds where clicked ad is L1 cold! (PDF-2 §3.6)
        if a.cold_click_boost > 0.0:
            has_cold_click = ((tgt > 0.5) & (is_l1 > 0.5) & mask).any(dim=1).float()
            w_feed_ck = w_feed * (1.0 + a.cold_click_boost * has_cold_click)
        else:
            w_feed_ck = w_feed

        deconf_off = compute_deconf_offset(b["position"], mask, b["domain_mix"][:, 1], delta_end_g, b_pos_g, a.end_alpha, a.pos_alpha)
        t_prob = torch.softmax((t_sc / a.teacher_temp).masked_fill(~mask, PADDING_LOGIT), dim=1) * mask.float()

        sc_ck = sc + deconf_off.unsqueeze(-1)
        # Exact equal-feed QSM (use_idcg=False proven superior in Dec-7 v090 diagnosis!)
        loss_ck = deconf_idcg_listwise_loss(sc_ck, tgt, mask, w_feed_ck, idcg_lut, hs_m, a.hs_weight, use_idcg=False)
        loss_kd = mean_kd_loss(sc, t_prob, mask, w_feed)
        loss_cat = multi_label_cat_qsm_loss(log_p_cat, tgt, mask, same_cat_bool, w_feed_ck) if a.cat_w > 0.0 else sc.sum() * 0.0
        loss_wcat = pure_within_cat_qsm_loss(wcat_raw, deconf_off, tgt, mask, same_cat_bool, w_feed_ck) if a.wcat_w > 0.0 else sc.sum() * 0.0
        loss_nd = (
            fast_within_cat_ndcg_loss2pp_members(sc_ck, tgt, mask, cat, w_feed, idcg_lut, same_cat_mult=2.0)
            if a.ndcg_w > 0.0 else sc.sum() * 0.0
        )

        loss = (
            (1.0 - tw_cur) * (loss_ck + a.ndcg_w * loss_nd)
            + tw_cur * loss_kd
            + a.cat_w * loss_cat
            + a.wcat_w * loss_wcat
        )
        pw = sched.pos_weight(step, a.pos_w_start, a.pos_w_end)
        loss = loss + mean_prod_order_aux_loss(psc, b["position"], mask, b["domain_mix"][:, 0], w_feed, temp=10.0, weight=pw)
        if l_next is not None:
            loss = loss + a.next_w * l_next

        for o in opts:
            o.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        for o in opts:
            scaler.unscale_(o)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            scaler.step(o)
        scaler.update()

        loss_acc += float(loss.item()); n_acc += 1; step += 1
        if step == 20 or step % 500 == 0:
            el = time.time() - t0; rate = step / max(el, 1e-3)
            print(
                f"  [HierCat hb] st={step:5d}/{total_steps} ({100*step/total_steps:4.1f}%) | "
                f"L={float(loss.item()):.4f} cat={float(loss_cat.item()):.3f} wc={float(loss_wcat.item()):.3f} "
                f"gC={float(model.cat_gate_w.item()):.2f} gW={float(model.wcat_gate_w.item()):.2f} | {rate:.2f} st/s eta={(total_steps-step)/max(rate,1e-6)/60:.1f}m",
                flush=True,
            )
        if step % a.eval_every == 0:
            evaluate("eval")
            loss_acc = 0.0; n_acc = 0
            model.train()

    stop_ev.set(); th.join(timeout=5.0)
    if err_box:
        raise err_box[0]

    evaluate("final")
    np.save(a.output / "val_scores.npy", predict_split(model, val))
    torch.save({"arch": "hiercat_omega", "cfg": model.cfg, "state": {k: v.cpu() for k, v in model.state_dict().items()}, "step": step, "log": log}, a.output / "last.pt")
    if test is None:
        # Free train split (~6GB) before loading test split so 12GB T4 never OOMs!
        del tr, teacher, hs_mask_cpu, opts
        import gc; gc.collect()
        test = OmegaFastSplit("test", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="cpu")
        np.save(a.output / "test_scores.npy", predict_split(model, test))
        for tag_ck, fn_out in [("best_qsm.pt", "test_scores_qsm.npy"), ("best_nd.pt", "test_scores_best.npy")]:
            cp = a.output / tag_ck
            if cp.exists():
                ck_b = torch.load(cp, map_location="cpu", weights_only=False)
                model.load_state_dict(ck_b["state"], strict=True)
                model.eval()
                np.save(a.output / fn_out, predict_split(model, test))
    else:
        np.save(a.output / "test_scores.npy", predict_split(model, test))
    (a.output / "log.json").write_text(json.dumps(log, indent=2))
    print(f"[HierCat-ColdShield-Omega DONE] {a.output} in {(time.time()-t0)/60:.1f}m | best_ND={best_ndcg:.5f} best_QSM={best_qsm:.5f}", flush=True)


if __name__ == "__main__":
    main()
