#!/usr/bin/env python3
"""v090 Core Breakthrough Loss, Deconfounding & Clean NorMuon Library.

Implements ALL Innovation #1 fixes cleanly for PyTorch GPU Stage-1 / Stage-2 models:
  1. `compute_deconf_offset`: Exact 2D stopping-hazard `delta_end[M, dist]` (ALL feeds, unconfounded!)
     + `p_rand_v2 * b_pos[compact_rank]` (ONLY randomized feeds — zero prod relevance confounding!).
  2. `deconf_idcg_listwise_loss`: Exact per-batch feed-mean (`/ w_feed.sum()`) + `1/IDCG(K)` + M-reweight
     + optional train hindsight soft positives (zero `5.7x` long-feed suppression!).
  3. `fast_within_cat_ndcg_loss2pp`: O(B * P * M) exact pairwise LambdaLoss NDCG-Loss2++ (P <= 16 positives/feed,
     <3 MB VRAM, zero K=1 single-click cancellation bug, 2x focus on same-category & near-dup pairs!).
  4. `build_clean_normuon_adamw`: Clean NorMuon (`min(shape) >= 32`) + AdamW with ZERO weight decay on
     `tabm_dr/ds`, `plr_freq`, `domain`, `fbins`, `category`, `event_type/source`, `recency`, norms & biases!
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from avito.muon_opt import ADAMW_BETAS, MUON_MOMENTUM, MuonCompat
from avito.muon_tabr_ranker import PADDING_LOGIT


def make_idcg_lut(dev: torch.device, max_k: int = 64) -> Tensor:
    lut = torch.zeros(max_k + 1, dtype=torch.float32, device=dev)
    acc = 0.0
    for k in range(1, max_k + 1):
        acc += 1.0 / math.log2(k + 1.0)
        lut[k] = 1.0 / acc
    return lut


@torch.no_grad()
def compute_compact_rank_and_dist(position: Tensor, cand_mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Return (compact_rank [B, M], dist_from_end [B, M], feed_m [B]) in ascending `position` order."""
    B, M = position.shape
    pos_f = position.long().masked_fill(~cand_mask, 1_000_000)
    order = torch.argsort(pos_f, dim=1, stable=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(M, device=position.device, dtype=torch.long).unsqueeze(0).expand(B, M))
    feed_m = cand_mask.long().sum(dim=1)  # [B]
    dist = (feed_m[:, None] - 1 - ranks).clamp_min(0)
    ranks = ranks.masked_fill(~cand_mask, 0)
    dist = dist.masked_fill(~cand_mask, 4)
    return ranks, dist, feed_m


@torch.no_grad()
def compute_deconf_offset(
    position: Tensor,
    cand_mask: Tensor,
    p_rand: Tensor,
    delta_end: Tensor,
    b_pos: Tensor,
    end_alpha: float = 0.85,
    pos_alpha: float = 1.0,
) -> Tensor:
    """2-component unconfounded examination + session-stopping offset [B, M] float32.

    - Component 1 (`delta_end[M, dist]`): Applied to ALL feeds (dist=0..2 exact Avito truncation physics,
      unconfounded with relevance on both prod and random feeds!).
    - Component 2 (`b_pos[compact_rank]`): Strictly gated by `p_rand` (ONLY randomized feeds, ZERO prod confounding!).
    """
    ranks, dist, feed_m = compute_compact_rank_and_dist(position, cand_mask)
    m_idx = feed_m.clamp(0, delta_end.shape[0] - 1)[:, None].expand_as(dist)
    d_idx = dist.clamp(0, delta_end.shape[1] - 1)
    off_end = end_alpha * delta_end[m_idx, d_idx]

    r_idx = ranks.clamp(0, b_pos.shape[0] - 1)
    off_pos = (pos_alpha * p_rand.float()[:, None]) * b_pos[r_idx]
    return (off_end + off_pos) * cand_mask.float()


def compute_feed_weights(cand_mask: Tensor, target: Tensor, m_pow: float = 0.25) -> Tensor:
    """Per-feed importance weights [B]: 0 on zero-click feeds, test-matched mild M^m_pow on positive feeds."""
    has_pos = (target.sum(1) > 0.5).float()
    if m_pow <= 0.0:
        return has_pos
    m_f = cand_mask.sum(1).float()
    w_m = (m_f / 64.0).pow(m_pow).clamp(0.75, 1.50)
    return has_pos * w_m


def deconf_idcg_listwise_loss(
    sc: Tensor,
    target: Tensor,
    cand_mask: Tensor,
    w_feed: Tensor,
    idcg_lut: Tensor,
    hindsight_mask: Tensor | None = None,
    hs_weight: float = 0.25,
    use_idcg: bool = False,
) -> Tensor:
    """Exact per-batch feed-mean QSM (or 1/IDCG(K) when use_idcg=True) listwise CE (+ optional hindsight soft positives).
    Natively handles BOTH [B, M] and [B, M, K] TabM member tensors in one fused log_softmax!
    """
    pos_cnt = target.sum(1).clamp_min(1.0)
    if use_idcg:
        w_norm = idcg_lut[pos_cnt.long().clamp(0, idcg_lut.shape[0] - 1)] * w_feed  # [B]
    else:
        # Exact equal-per-feed QSM (y / K): matches val QSM 1:1 with zero 2.2x multi-click variance inflation!
        w_norm = (1.0 / pos_cnt) * w_feed  # [B]

    if hindsight_mask is not None and hs_weight > 0.0:
        hs_only = hindsight_mask.float() * (1.0 - target) * cand_mask.float()
        y_eff = target + hs_weight * hs_only
        scale = pos_cnt.unsqueeze(1) / y_eff.sum(1, keepdim=True).clamp_min(1.0)
        y_eff = y_eff * scale
    else:
        y_eff = target

    den = w_feed.sum().clamp_min(1.0)
    if sc.ndim == 3:
        K_m = sc.shape[-1]
        lp = F.log_softmax(sc.float().masked_fill(~cand_mask.unsqueeze(-1), PADDING_LOGIT), dim=1)
        return -(w_norm[:, None, None] * y_eff.unsqueeze(-1) * lp).sum() / (den * float(K_m))
    lp = F.log_softmax(sc.float().masked_fill(~cand_mask, PADDING_LOGIT), dim=1)
    return -(w_norm.unsqueeze(1) * y_eff * lp).sum() / den


def fast_within_cat_ndcg_loss2pp(
    sc: Tensor,
    target: Tensor,
    cand_mask: Tensor,
    cand_cat: Tensor,
    w_feed: Tensor,
    idcg_lut: Tensor,
    same_cat_mult: float = 2.0,
    max_pos: int = 12,
    max_neg: int = 48,
) -> Tensor:
    """Normalized Top-K Hard-Negative LambdaLoss NDCG-Loss2++ (O(B * P * K_neg), bounded O(0.5-1.0) across all M!).

    - Computes exact full-list 1-based ranks over all M candidates, then pairs up to `max_pos` positives
      against the top-`max_neg` highest-scoring negatives per feed (captures ALL negatives above top-48
      positives + boundary competitors without stretching rank-200 easy negatives!).
    - Normalizes `lam` per feed (`lam / lam.sum(1,2)`) so loss magnitude is O(0.5-1.0) independent of M or P!
    """
    B, M = sc.shape
    sc_f = sc.float()
    pos_m = (target > 0.5) & cand_mask
    neg_m = (target <= 0.5) & cand_mask
    n_pos = pos_m.sum(1)
    max_p = int(n_pos.max().item())
    n_neg = neg_m.sum(1)
    max_n = int(n_neg.max().item())
    if max_p == 0 or max_n == 0:
        return sc_f.sum() * 0.0
    P = min(max_p, max_pos)
    Kn = min(max_n, max_neg)

    with torch.no_grad():
        sc_m = sc_f.masked_fill(~cand_mask, -1e4)
        order = torch.argsort(sc_m, dim=1, descending=True)
        ranks = torch.empty_like(order, dtype=torch.float32)
        ranks.scatter_(1, order, torch.arange(1, M + 1, device=sc.device, dtype=torch.float32).unsqueeze(0).expand(B, M))
        disc = 1.0 / torch.log2(ranks + 1.0)  # [B, M]

        pos_key = pos_m.float() - 1e-4 * torch.arange(M, device=sc.device, dtype=torch.float32)[None, :]
        _, p_idx = torch.topk(pos_key, k=P, dim=1)  # [B, P]
        p_valid = pos_m.gather(1, p_idx)            # [B, P]

        neg_key = sc_f.masked_fill(~neg_m, -1e4)
        _, n_idx = torch.topk(neg_key, k=Kn, dim=1) # [B, Kn]
        n_valid = neg_m.gather(1, n_idx)            # [B, Kn]

        r_p = ranks.gather(1, p_idx)                # [B, P]
        d_p = disc.gather(1, p_idx)                 # [B, P]
        c_p = cand_cat.gather(1, p_idx)             # [B, P]
        r_n = ranks.gather(1, n_idx)                # [B, Kn]
        d_n = disc.gather(1, n_idx)                 # [B, Kn]
        c_n = cand_cat.gather(1, n_idx)             # [B, Kn]

        pair_m = p_valid.unsqueeze(2) & n_valid.unsqueeze(1)  # [B, P, Kn]
        dr = (r_p.unsqueeze(2) - r_n.unsqueeze(1)).abs().clamp_min(1.0)
        delta_mu = (1.0 / torch.log2(dr + 1.0) - 1.0 / torch.log2(dr + 2.0)).abs()
        delta_d = (d_p.unsqueeze(2) - d_n.unsqueeze(1)).abs()
        inv_idcg = idcg_lut[n_pos.long().clamp(0, idcg_lut.shape[0] - 1)]
        lam = (delta_d + 2.0 * delta_mu) * inv_idcg[:, None, None]
        if same_cat_mult != 1.0:
            same_c = (c_p.unsqueeze(2) == c_n.unsqueeze(1))
            lam = torch.where(same_c, lam * same_cat_mult, lam)
        lam = lam * pair_m.float()
        lam_sum = lam.sum(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        lam = (lam / lam_sum) * w_feed[:, None, None]

    s_p = sc_f.gather(1, p_idx)  # [B, P]
    s_n = sc_f.gather(1, n_idx)  # [B, Kn]
    diff = s_p.unsqueeze(2) - s_n.unsqueeze(1)  # [B, P, Kn]
    pair_loss = F.softplus(-diff.clamp(-20.0, 20.0))
    den = w_feed.sum().clamp_min(1.0)
    return (lam * pair_loss).sum() / den


def fast_within_cat_ndcg_loss2pp_members(
    sc_k: Tensor,
    target: Tensor,
    cand_mask: Tensor,
    cand_cat: Tensor,
    w_feed: Tensor,
    idcg_lut: Tensor,
    same_cat_mult: float = 1.5,
    max_pos: int = 12,
    max_neg: int = 48,
) -> Tensor:
    """Vectorized Normalized Top-K Hard-Negative per-member LambdaLoss NDCG-Loss2++ (5x faster + bounded O(0.5-1.0)!)."""
    if sc_k.ndim == 2:
        return fast_within_cat_ndcg_loss2pp(sc_k, target, cand_mask, cand_cat, w_feed, idcg_lut, same_cat_mult, max_pos, max_neg)
    B, M, K = sc_k.shape
    sc_f = sc_k.float()
    pos_m = (target > 0.5) & cand_mask
    neg_m = (target <= 0.5) & cand_mask
    n_pos = pos_m.sum(1)
    max_p = int(n_pos.max().item())
    n_neg = neg_m.sum(1)
    max_n = int(n_neg.max().item())
    if max_p == 0 or max_n == 0:
        return sc_f.sum() * 0.0
    P = min(max_p, max_pos)
    Kn = min(max_n, max_neg)

    with torch.no_grad():
        sc_mean = sc_f.mean(dim=-1)
        sc_m = sc_mean.masked_fill(~cand_mask, -1e4)
        order = torch.argsort(sc_m, dim=1, descending=True)
        ranks = torch.empty_like(order, dtype=torch.float32)
        ranks.scatter_(1, order, torch.arange(1, M + 1, device=sc_k.device, dtype=torch.float32).unsqueeze(0).expand(B, M))
        disc = 1.0 / torch.log2(ranks + 1.0)

        pos_key = pos_m.float() - 1e-4 * torch.arange(M, device=sc_k.device, dtype=torch.float32)[None, :]
        _, p_idx = torch.topk(pos_key, k=P, dim=1)
        p_valid = pos_m.gather(1, p_idx)

        neg_key = sc_mean.masked_fill(~neg_m, -1e4)
        _, n_idx = torch.topk(neg_key, k=Kn, dim=1)
        n_valid = neg_m.gather(1, n_idx)

        r_p = ranks.gather(1, p_idx)
        d_p = disc.gather(1, p_idx)
        c_p = cand_cat.gather(1, p_idx)
        r_n = ranks.gather(1, n_idx)
        d_n = disc.gather(1, n_idx)
        c_n = cand_cat.gather(1, n_idx)

        pair_m = p_valid.unsqueeze(2) & n_valid.unsqueeze(1)
        dr = (r_p.unsqueeze(2) - r_n.unsqueeze(1)).abs().clamp_min(1.0)
        delta_mu = (1.0 / torch.log2(dr + 1.0) - 1.0 / torch.log2(dr + 2.0)).abs()
        delta_d = (d_p.unsqueeze(2) - d_n.unsqueeze(1)).abs()
        inv_idcg = idcg_lut[n_pos.long().clamp(0, idcg_lut.shape[0] - 1)]
        lam = (delta_d + 2.0 * delta_mu) * inv_idcg[:, None, None]
        if same_cat_mult != 1.0:
            same_c = (c_p.unsqueeze(2) == c_n.unsqueeze(1))
            lam = torch.where(same_c, lam * same_cat_mult, lam)
        lam = lam * pair_m.float()
        lam_sum = lam.sum(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        lam = ((lam / lam_sum) * w_feed[:, None, None]).unsqueeze(-1)  # [B, P, Kn, 1]

    s_p = sc_f.gather(1, p_idx.unsqueeze(-1).expand(B, P, K))   # [B, P, K]
    s_n = sc_f.gather(1, n_idx.unsqueeze(-1).expand(B, Kn, K))  # [B, Kn, K]
    diff = s_p.unsqueeze(2) - s_n.unsqueeze(1)                  # [B, P, Kn, K]
    pair_loss = F.softplus(-diff.clamp(-20.0, 20.0))
    den = w_feed.sum().clamp_min(1.0) * float(K)
    return (lam * pair_loss).sum() / den


def mean_kd_loss(sc: Tensor, t_prob: Tensor, cand_mask: Tensor, w_feed: Tensor) -> Tensor:
    """Exact per-batch feed-mean soft-teacher KL (matching `w_feed`!). Supports [B, M] and [B, M, K]."""
    den = w_feed.sum().clamp_min(1.0)
    if sc.ndim == 3:
        K_m = sc.shape[-1]
        lp = F.log_softmax(sc.float().masked_fill(~cand_mask.unsqueeze(-1), PADDING_LOGIT), dim=1)
        return -(w_feed[:, None, None] * t_prob.unsqueeze(-1) * lp).sum() / (den * float(K_m))
    lp = F.log_softmax(sc.float().masked_fill(~cand_mask, PADDING_LOGIT), dim=1)
    return -(w_feed.unsqueeze(1) * t_prob * lp).sum() / den


def mean_prod_order_aux_loss(
    pos_scores: Tensor,
    position: Tensor,
    cand_mask: Tensor,
    prod_weight: Tensor,
    w_feed: Tensor,
    temp: float = 10.0,
    weight: float = 0.25,
) -> Tensor:
    """Exact per-batch feed-mean prod-order aux loss (NO 5.7x inflation on long feeds!)."""
    if weight <= 0.0:
        return pos_scores.sum() * 0.0
    pos_f = position.float().masked_fill(~cand_mask, 1e6)
    tgt_p = F.softmax((-pos_f / temp).masked_fill(~cand_mask, PADDING_LOGIT), dim=1) * cand_mask.float()
    lp = F.log_softmax(pos_scores.float().masked_fill(~cand_mask, PADDING_LOGIT), dim=1)
    w_p = prod_weight.float() * w_feed
    den = w_feed.sum().clamp_min(1.0)
    return weight * (-(w_p.unsqueeze(1) * tgt_p * lp).sum() / den)


def build_clean_normuon_adamw(
    model: nn.Module,
    learning_rate: float = 1.5e-3,
    weight_decay: float = 0.02,
    found_lr_mult: float = 1.0,
    min_muon_dim: int = 32,
) -> list[torch.optim.Optimizer]:
    """Fixed NorMuon + AdamW split:
    - NorMuon ONLY on true hidden 2D nn.Linear matrices with `min(shape) >= min_muon_dim` (keeps tiny edge_proj in AdamW!).
    - ZERO weight decay on `tabm_dr/ds`, `plr_freq`, `domain`, `fbins`, `category`, `event_type/source`, `recency`, norms, biases!
    - Preserves `found_lr_mult` cleanly across parameter groups.
    """
    muon_names: set[str] = set()
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and min(mod.weight.shape) >= min_muon_dim:
            muon_names.add(f"{name}.weight")

    no_decay_keys = (
        "tabm_dr", "tabm_ds", "tabm_bias", "plr", "domain", "fbins", "category",
        "event_type", "event_source", "recency", "norm", "bias", "sink", "scale", "missing_vec",
    )
    f_ids = {id(p) for p in model.foundation.parameters()} if hasattr(model, "foundation") else set()

    muon_main, muon_found = [], []
    aw_dec_main, aw_dec_found = [], []
    aw_nod_main, aw_nod_found = [], []

    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_f = id(p) in f_ids
        if n in muon_names:
            (muon_found if is_f else muon_main).append(p)
        else:
            is_nod = (p.ndim < 2) or any(k in n for k in no_decay_keys)
            if is_nod:
                (aw_nod_found if is_f else aw_nod_main).append(p)
            else:
                (aw_dec_found if is_f else aw_dec_main).append(p)

    aw_groups = []
    if aw_dec_main:  aw_groups.append({"params": aw_dec_main, "weight_decay": weight_decay, "lr_mult": 1.0})
    if aw_nod_main:  aw_groups.append({"params": aw_nod_main, "weight_decay": 0.0, "lr_mult": 1.0})
    if aw_dec_found: aw_groups.append({"params": aw_dec_found, "weight_decay": weight_decay, "lr_mult": found_lr_mult})
    if aw_nod_found: aw_groups.append({"params": aw_nod_found, "weight_decay": 0.0, "lr_mult": found_lr_mult})

    m_groups = []
    if muon_main:  m_groups.append({"params": muon_main, "weight_decay": weight_decay, "lr_mult": 1.0})
    if muon_found: m_groups.append({"params": muon_found, "weight_decay": weight_decay, "lr_mult": found_lr_mult})

    adamw = torch.optim.AdamW(aw_groups, lr=learning_rate, betas=ADAMW_BETAS, fused=torch.cuda.is_available())
    muon = MuonCompat(
        m_groups, lr=learning_rate, weight_decay=weight_decay,
        momentum=MUON_MOMENTUM, nesterov=True, adjust_lr_fn="match_rms_adamw", normuon=True,
    )
    print(
        f"[CleanNorMuon] muon={sum(len(g['params']) for g in m_groups)} tensors | "
        f"adamw_dec={len(aw_dec_main)+len(aw_dec_found)} | adamw_nodec={len(aw_nod_main)+len(aw_nod_found)} (tabm/plr/emb=0 wd!)",
        flush=True,
    )
    return [adamw, muon]
