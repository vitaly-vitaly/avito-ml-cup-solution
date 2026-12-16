#!/usr/bin/env python3
"""v090 BREAKTHROUGH-S (Ideas #3 + #2 Combined!): `RawHist-ShortMid-150K-Dual`!

Fixes BOTH measured bottlenecks in ONE clean ~18-min L4 GPU run (0% KD, 0% Val Labels!):
  1. IDEA #3 (Short & Mid Feed Neural Expert):
     - Trained on `rawhist_shortmid_150k_pack` (150,000 pure-random feeds `p_rand>=0.685`, 97.9% >=0.70)
       in EXACT TEST LENGTH PROPORTIONS (`M<50: 39.0%, M50-99: 21.7%, M100-159: 14.7%, M160+: 24.6%`)
       -> 3.64x more M<100 feeds than RawHist-128K!
     - EXACT EQUAL PER-FEED LOSS WEIGHTING across dynamic batch sizes (`bs=32` for M<50, `16` for M50-159, `8` for M>=160)
       via `loss * (B_cur / 16.0)` + purity weight `p_rand^1.5`!
     - EXACT 2D EXPOSURE DECONFOUNDING (`off_2d`) inside within-cat QSM AND category-level QSM!
  2. IDEA #2 (Deep-History `[5..255]` Episode-Return Neural `CatPrior` Head):
     - Computes explicit multi-window episode-return features (`[0..4]` vs `[5..20]` vs `[21..64]` vs `[65..255]`,
       return transition counts, deep-window strong event counts, recent-5 fragmentation) on GPU directly from raw 256 history.
     - Outputs TWO strictly orthogonal heads:
       (a) `delta_wcat`: strictly `wcat_zero_sum` within `(feed, cat)` (`0` on singletons) -> `val_zeroshot.npy` / `test_zeroshot.npy`
       (b) `delta_cat` : strictly CONSTANT inside `(feed, cat)` + `feed_zero_sum`, trained with exact deconfounded
           `cat_off = logsumexp_{i in (f,c)}(off_2d_i)` and 1.5x focus on deep-history return-to-topic feeds -> `val_catprior.npy` / `test_catprior.npy`!
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools/v060"))

from train_collab_item2vec_gpu import BehavioralContentEncoder
from tools.v090.train_rawhist_whitecat_128k_gpu import (
    RawHistWhiteCatNet,
    SplitPack,
    _per_feed_ndcg,
    _qsm_loss_np,
    _safe_l2,
    _wcat_top1_acc,
)


def deconf_within_cat_qsm_and_hn_loss(
    scores: torch.Tensor,
    off_2d: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    same_cat: torch.Tensor,
    feed_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 2D-deconfounded within-(feed, cat) QSM + hard-neg pairwise softplus with per-feed weights."""
    valid_ij = same_cat & mask.unsqueeze(1) & mask.unsqueeze(2)  # [B, M, M]
    cnt = valid_ij.float().sum(dim=-1)  # [B, M]
    sf = scores.float()
    se = sf + off_2d.float()  # exact exposure offset inside softmax!
    se_j = se.unsqueeze(1).expand(-1, sf.size(1), -1)
    lse = torch.logsumexp(se_j.masked_fill(~valid_ij, -1e4), dim=-1)
    neg_lp = lse - se

    pos_in_cat = (valid_ij.float() * y.unsqueeze(1)).sum(dim=-1)
    active = (y > 0.5) & mask & (cnt >= 2.0) & (pos_in_cat < cnt - 0.5)
    if not active.any():
        z = scores.new_zeros(())
        return z, z

    # Equal weight per active feed (times feed_w[b]) rather than over-weighting multi-click feeds!
    # For each active row i in feed b, normalize across active rows in feed b so each active feed sums to feed_w[b]!
    w_row = torch.where(active, 1.0 / pos_in_cat.clamp_min(1.0), torch.zeros_like(neg_lp))
    feed_active_mass = w_row.sum(dim=-1, keepdim=True)  # [B, 1]
    has_act_f = feed_active_mass.squeeze(-1) > 1e-6
    w_norm = torch.where(
        has_act_f.unsqueeze(-1),
        w_row / feed_active_mass.clamp_min(1e-6) * feed_w.float().unsqueeze(-1),
        torch.zeros_like(w_row),
    )
    denom = feed_w.float()[has_act_f].sum().clamp_min(1e-6)
    l_wc = (neg_lp * w_norm).sum() / denom

    # Hard-negative pairwise softplus on deconfounded scores sf (without off_2d distortion in pairwise margin!)
    neg_mask = valid_ij & (y.unsqueeze(1) < 0.5) & active.unsqueeze(2)
    if not neg_mask.any():
        return l_wc, scores.new_zeros(())
    s_j = sf.unsqueeze(1).expand(-1, sf.size(1), -1)
    hn_logits = (s_j.detach() / 0.5).masked_fill(~neg_mask, -1e4)
    hn_w = F.softmax(hn_logits, dim=-1) * neg_mask.float()
    pair_loss = F.softplus(s_j - sf.unsqueeze(2))
    per_pos_hn = (hn_w * pair_loss).sum(dim=-1)
    l_hn = (per_pos_hn * w_norm).sum() / denom
    return l_wc, l_hn


def deconf_category_qsm_loss(
    cat_scores: torch.Tensor,   # [B, M], strictly constant inside each (feed, cat)!
    off_2d: torch.Tensor,       # [B, M]
    y: torch.Tensor,            # [B, M]
    mask: torch.Tensor,         # [B, M] bool
    same_cat: torch.Tensor,     # [B, M, M] bool
    feed_w: torch.Tensor,       # [B]
    is_return_feed: torch.Tensor,  # [B] bool (clicked cat absent from rec5, present in [5..255])
    return_boost: float = 1.5,
) -> torch.Tensor:
    """Exact 2D-deconfounded Category-Level QSM Loss!
    Mathematically exact:
      If item i in category c has odds exp(s_c + off_i), then category c has total odds:
        sum_{i in c} exp(s_c + off_i) = exp(s_c + logsumexp_{i in c}(off_i))!
      And summing over all unique categories c in feed f equals summing exp(s_c + off_i) over ALL items i in feed f!
    Proof:
      sum_c exp(s_c + cat_off_c) = sum_c sum_{i in c} exp(s_c + off_i) = sum_{i in feed} exp(cat_scores[i] + off_2d[i])!
    So `log Z_feed = logsumexp_{i in feed}(cat_scores[i] + off_2d[i])`, and for any clicked category c,
      `log P(cat = c | feed) = (s_c + logsumexp_{i in c}(off_i)) - log Z_feed`!
    Zero loops over categories, 100% vectorized, 100% mathematically exact!
    """
    valid_ij = same_cat & mask.unsqueeze(1) & mask.unsqueeze(2)
    sf = cat_scores.float()
    off = off_2d.float()

    # log Z_feed over ALL valid items in feed
    z_feed = torch.logsumexp((sf + off).masked_fill(~mask, -1e4), dim=-1)  # [B]

    # For each item i, compute cat_off[i] = logsumexp_{j in cat(i)}(off[j])
    off_j = off.unsqueeze(1).expand(-1, off.size(1), -1)
    cat_off = torch.logsumexp(off_j.masked_fill(~valid_ij, -1e4), dim=-1)  # [B, M]

    # Category target y_cat[i] = 1 iff any item in cat(i) is clicked
    cat_y_sum = (valid_ij.float() * y.unsqueeze(1)).sum(dim=-1)  # [B, M]
    cat_cnt = valid_ij.float().sum(dim=-1).clamp_min(1.0)  # [B, M]
    is_pos_cat = (cat_y_sum > 0.5) & mask  # [B, M]

    # Count distinct categories in feed = sum(mask / cat_cnt), distinct positive categories = sum(is_pos_cat / cat_cnt)
    n_cats = (mask.float() / cat_cnt).sum(dim=-1)  # [B]
    n_pos_cats = (is_pos_cat.float() / cat_cnt).sum(dim=-1)  # [B]
    valid_feed = (n_cats >= 1.5) & (n_pos_cats >= 0.5) & (n_pos_cats < n_cats - 0.5)
    if not valid_feed.any():
        return cat_scores.new_zeros(())

    # Deduplicated per-category weight: (1 / cat_cnt) / n_pos_cats -> sums to 1.0 over each feed's clicked categories!
    w_cat = torch.where(
        is_pos_cat & valid_feed.unsqueeze(-1),
        (1.0 / cat_cnt) / n_pos_cats.clamp_min(1.0).unsqueeze(-1),
        torch.zeros_like(sf),
    )
    neg_lp_cat = z_feed.unsqueeze(-1) - (sf + cat_off)  # [B, M]
    per_feed_loss = (neg_lp_cat * w_cat).sum(dim=-1)  # [B]

    fw = feed_w.float() * torch.where(is_return_feed, torch.full_like(feed_w.float(), return_boost), torch.ones_like(feed_w.float()))
    fw = torch.where(valid_feed, fw, torch.zeros_like(fw))
    return (per_feed_loss * fw).sum() / fw.sum().clamp_min(1e-6)


class RawHistShortMidDualNet(RawHistWhiteCatNet):
    """Dual-Head 256-History Neural Expert:
       Head 1 (`delta_wcat`): strictly `wcat_zero_sum` within-category reranker (Idea #3 test-matched!).
       Head 2 (`delta_cat`):  strictly constant-per-category Episode-Return `CatPrior` (Idea #2!).
    """

    def __init__(
        self,
        mu_c: np.ndarray,
        mu_b: np.ndarray,
        behav_enc: BehavioralContentEncoder,
        d_model: int = 160,
        n_hist_heads: int = 8,
        n_cand_layers: int = 3,
        drop: float = 0.18,
        max_delta: float = 3.0,
        tabm_k: int = 8,
    ):
        super().__init__(
            mu_c=mu_c, mu_b=mu_b, behav_enc=behav_enc,
            d_model=d_model, n_hist_heads=n_hist_heads,
            n_cand_layers=n_cand_layers, drop=drop,
            max_delta=max_delta, tabm_k=tabm_k,
        )
        # Episode-Return Category Head (takes category-pooled [x_mean, x_max, ep14, exp18_mean, exp18_max])
        d_ep = 14
        d_cat_in = d_model * 2 + 18 * 2 + d_ep
        d_c = d_model
        self.cat_proj = nn.Sequential(
            nn.LayerNorm(d_cat_in),
            nn.Linear(d_cat_in, d_c),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_c, d_c),
        )
        # Cross-category contextual comparison (each category vs feed-mean & feed-max of unique categories!)
        self.cat_ctx_mlp = nn.Sequential(
            nn.LayerNorm(d_c * 3),
            nn.Linear(d_c * 3, d_c * 2),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_c * 2, d_c),
            nn.SiLU(),
        )
        self.cat_out = nn.Linear(d_c, 1)
        nn.init.zeros_(self.cat_out.weight)
        nn.init.zeros_(self.cat_out.bias)

    def _compute_episode_feats(
        self,
        same_cat_mh: torch.Tensor,  # [B, M, H] bool
        h_cat_c: torch.Tensor,      # [B, H] long
        h_et: torch.Tensor,         # [B, H] long
        h_mask: torch.Tensor,       # [B, H] bool
        c_mask: torch.Tensor,       # [B, M] bool
        cat_cnt: torch.Tensor,      # [B, M, 1] float
        h_len: torch.Tensor,        # [B] float
    ) -> torch.Tensor:
        """Compute 14 explicit Deep-History Return-to-Topic Episode features [B, M, 14] directly on GPU!"""
        B, M, H = same_cat_mh.shape
        dev = same_cat_mh.device
        pos_h = torch.arange(H, device=dev, dtype=torch.float32).view(1, 1, H)
        sc_f = same_cat_mh.float()

        w_r5 = (pos_h < 5.0).float()
        w_6_20 = ((pos_h >= 5.0) & (pos_h < 20.0)).float()
        w_21_64 = ((pos_h >= 20.0) & (pos_h < 64.0)).float()
        w_65_255 = (pos_h >= 64.0).float()
        w_deep = (pos_h >= 5.0).float()

        cnt_r5 = (sc_f * w_r5).sum(dim=-1)
        cnt_6_20 = (sc_f * w_6_20).sum(dim=-1)
        cnt_21_64 = (sc_f * w_21_64).sum(dim=-1)
        cnt_65_255 = (sc_f * w_65_255).sum(dim=-1)
        cnt_deep = cnt_6_20 + cnt_21_64 + cnt_65_255

        in_r5 = (cnt_r5 > 0.5).float()
        has_deep = (cnt_deep > 0.5).float()
        is_ret_cand = (1.0 - in_r5) * has_deep  # Exact Idea #2 indicator!

        # Strong/non-view event counts in rec5 vs deep (event_type > 0 captures contacts/favs/etc.)
        strong_h = (h_et > 0).float().unsqueeze(1)  # [B, 1, H]
        str_r5 = (sc_f * w_r5 * strong_h).sum(dim=-1)
        str_deep = (sc_f * w_deep * strong_h).sum(dim=-1)

        # Recent-5 saturation: how many strong events ALREADY happened in last-5 events across ANY category!
        r5_mask_h = h_mask & (torch.arange(H, device=dev).unsqueeze(0) < 5)
        r5_strong_any = (r5_mask_h.float() * (h_et > 0).float()).sum(dim=-1, keepdim=True).expand(B, M)
        # Recent-5 category entropy proxy: fraction of last-5 events in the SINGLE most recent category h_cat[0]
        h0_cat = h_cat_c[:, 0:1]
        r5_same_h0 = (r5_mask_h & (h_cat_c == h0_cat)).float().sum(dim=-1, keepdim=True) / r5_mask_h.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        r5_same_h0 = r5_same_h0.expand(B, M)

        # Number of distinct past episodes (transitions into category c along history!)
        if H > 1:
            prev_sc = F.pad(same_cat_mh[:, :, :-1], (1, 0), value=False)
            n_episodes = (same_cat_mh & (~prev_sc)).float().sum(dim=-1)
        else:
            n_episodes = sc_f.sum(dim=-1)

        deep_den = (h_len - 5.0).clamp_min(1.0).unsqueeze(1).expand(B, M)
        m_f = c_mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        cat_feed_share = cat_cnt.squeeze(-1) / m_f

        ep = torch.stack([
            in_r5,
            has_deep,
            is_ret_cand,
            torch.log1p(cnt_r5),
            torch.log1p(cnt_6_20),
            torch.log1p(cnt_21_64),
            torch.log1p(cnt_65_255),
            cnt_deep / deep_den,
            torch.log1p(str_r5),
            torch.log1p(str_deep),
            torch.log1p(r5_strong_any),
            r5_same_h0,
            torch.log1p(n_episodes),
            cat_feed_share,
        ], dim=-1)  # [B, M, 14]
        return ep * c_mask.float().unsqueeze(-1)

    def forward_dual(
        self,
        c_emb: torch.Tensor, c_has: torch.Tensor, c_cat: torch.Tensor, c_f123: torch.Tensor, c_mask: torch.Tensor,
        h_emb: torch.Tensor, h_has: torch.Tensor, h_cat: torch.Tensor, h_et: torch.Tensor, h_es: torch.Tensor,
        h_mask: torch.Tensor, u_emb: torch.Tensor, h_len: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, M, _ = c_emb.shape
        H = h_emb.shape[1]
        dev = c_emb.device
        dtype = c_emb.dtype

        c_cat_c = c_cat.clamp(0, self.n_cats_buf - 1)
        h_cat_c = h_cat.clamp(0, self.n_cats_buf - 1)
        c_has_f = c_has.to(dtype).unsqueeze(-1)
        h_has_f = h_has.to(dtype).unsqueeze(-1)

        # 1. Dual-space BehavMetric-256 + Global Train-Centroid Whitening
        vb_c = self._encode_behav(c_emb, c_cat_c, c_has)
        vb_h = self._encode_behav(h_emb, h_cat_c, h_has)

        mu_cc = self.mu_c[c_cat_c].to(dtype); mu_hc = self.mu_c[h_cat_c].to(dtype)
        mu_cb = self.mu_b[c_cat_c].to(dtype); mu_hb = self.mu_b[h_cat_c].to(dtype)
        wc_c = _safe_l2(c_emb - mu_cc).to(dtype) * c_has_f
        wc_h = _safe_l2(h_emb - mu_hc).to(dtype) * h_has_f
        wb_c = _safe_l2(vb_c - mu_cb).to(dtype) * c_has_f
        wb_h = _safe_l2(vb_h - mu_hb).to(dtype) * h_has_f

        same_cat = (c_cat_c.unsqueeze(2) == c_cat_c.unsqueeze(1)) & c_mask.unsqueeze(1) & c_mask.unsqueeze(2)
        sc_f = same_cat.float()
        cat_cnt = sc_f.sum(dim=-1, keepdim=True).clamp_min(1.0)

        cat_mu_c = (torch.bmm(sc_f, c_emb.float()) / cat_cnt).to(dtype)
        wc_fc = _safe_l2(c_emb - cat_mu_c).to(dtype) * c_has_f
        sim_cat_proto = (c_emb.float() * _safe_l2(cat_mu_c)).sum(dim=-1) * c_has.float()

        u_f = u_emb.float().unsqueeze(1)
        sim_u_raw = (c_emb.float() * u_f).sum(dim=-1) * c_has.float()
        u_white = _safe_l2(u_f - mu_cc.float())
        sim_u_white = (wc_c.float() * u_white).sum(dim=-1) * c_has.float()

        f32 = c_f123.float()
        f_mu = torch.bmm(sc_f, f32) / cat_cnt
        f_var = (torch.bmm(sc_f, f32 * f32) / cat_cnt - f_mu * f_mu).clamp_min(1e-4)
        f_diff = (f32 - f_mu).clamp(-4.0, 4.0)
        f_z = (f_diff / f_var.sqrt()).clamp(-4.0, 4.0)

        same_cat_mh = (c_cat_c.unsqueeze(2) == h_cat_c.unsqueeze(1)) & h_mask.unsqueeze(1) & c_mask.unsqueeze(2)
        rank_in_cat_mh = (same_cat_mh.long().cumsum(dim=-1) - 1).clamp(0, 255)
        pos_h = torch.arange(H, device=dev, dtype=torch.float32)
        log_pos_h = torch.log1p(pos_h)
        log_rcat_mh = torch.log1p(rank_in_cat_mh.float())

        m_g_rec = h_mask & h_has & (pos_h.unsqueeze(0) < 4)
        m_g_old = h_mask & h_has & (pos_h.unsqueeze(0) >= 4) & (pos_h.unsqueeze(0) < 20)
        g_rec = _safe_l2((wc_h.float() * m_g_rec.float().unsqueeze(-1)).sum(dim=1))
        g_old = _safe_l2((wc_h.float() * m_g_old.float().unsqueeze(-1)).sum(dim=1))
        has_g_both = (m_g_rec.any(dim=1) & m_g_old.any(dim=1)).float()
        stab_glob = (has_g_both * (g_rec * g_old).sum(dim=-1) + (1.0 - has_g_both) * 0.5).unsqueeze(1)

        m_c_rec = same_cat_mh & h_has.unsqueeze(1) & (rank_in_cat_mh < 2)
        m_c_old = same_cat_mh & h_has.unsqueeze(1) & (rank_in_cat_mh >= 2) & (rank_in_cat_mh < 10)
        p_c_rec = _safe_l2(torch.bmm(m_c_rec.float(), wc_h.float()))
        p_c_old = _safe_l2(torch.bmm(m_c_old.float(), wc_h.float()))
        has_c_both = (m_c_rec.any(dim=-1) & m_c_old.any(dim=-1)).float()
        stab_cat = has_c_both * (p_c_rec * p_c_old).sum(dim=-1) + (1.0 - has_c_both) * stab_glob

        cat_hcnt = same_cat_mh.float().sum(dim=-1)
        log_cat_hcnt = torch.log1p(cat_hcnt)
        pos_masked = torch.where(same_cat_mh, pos_h.view(1, 1, H).expand(B, M, H), torch.full((B, M, H), 256.0, device=dev))
        min_pos_c = pos_masked.min(dim=-1).values
        log_min_pos_c = torch.log1p(min_pos_c)
        log_h = torch.log1p(h_len).unsqueeze(1).expand(B, M)
        log_cat_cnt = torch.log1p(cat_cnt.squeeze(-1))
        state_vec = torch.stack([stab_glob.expand(B, M), stab_cat, log_cat_hcnt, log_min_pos_c, log_h, log_cat_cnt], dim=-1)

        Sc_mh = torch.bmm(wc_c, wc_h.transpose(1, 2))
        Sb_mh = torch.bmm(wb_c, wb_h.transpose(1, 2))
        Sf_mh = torch.bmm(wc_fc, wc_h.transpose(1, 2))
        Sr_mh = torch.bmm(c_emb, h_emb.transpose(1, 2))

        valid_mh = h_mask.unsqueeze(1) & h_has.unsqueeze(1) & c_mask.unsqueeze(2) & c_has.unsqueeze(2)
        valid_sc_mh = valid_mh & same_cat_mh

        def _mmax(S, m):
            has = m.any(dim=-1)
            mx = S.float().masked_fill(~m, -1e4).max(dim=-1).values
            return torch.where(has, mx, torch.zeros_like(mx))

        def _mmean(S, m):
            mf = m.float()
            return (S.float() * mf).sum(dim=-1) / mf.sum(dim=-1).clamp_min(1.0)

        rec32 = valid_mh & (pos_h.view(1, 1, H) < 32)
        old32 = valid_mh & (pos_h.view(1, 1, H) >= 32)
        sc_rec2 = valid_sc_mh & (rank_in_cat_mh < 2)
        sc_old = valid_sc_mh & (rank_in_cat_mh >= 2)

        k3 = min(3, H)
        sc_top3 = Sc_mh.float().masked_fill(~valid_mh, -1e4).topk(k3, dim=-1).values
        sc_top3 = torch.where(sc_top3 > -100.0, sc_top3, torch.zeros_like(sc_top3)).mean(dim=-1)
        sb_top3 = Sb_mh.float().masked_fill(~valid_mh, -1e4).topk(k3, dim=-1).values
        sb_top3 = torch.where(sb_top3 > -100.0, sb_top3, torch.zeros_like(sb_top3)).mean(dim=-1)

        sc_rec32 = _mmax(Sc_mh, rec32); sc_old32 = _mmax(Sc_mh, old32)
        sb_rec32 = _mmax(Sb_mh, rec32); sb_old32 = _mmax(Sb_mh, old32)
        explicit_18 = torch.stack([
            _mmax(Sc_mh, valid_mh), _mmax(Sb_mh, valid_mh), sc_top3, sb_top3,
            sc_rec32, sc_old32, sc_rec32 - sc_old32,
            sb_rec32, sb_old32, sb_rec32 - sb_old32,
            _mmax(Sc_mh, valid_sc_mh), _mmax(Sb_mh, valid_sc_mh), _mmax(Sf_mh, valid_sc_mh), _mmean(Sf_mh, valid_sc_mh),
            _mmean(Sc_mh, sc_rec2), _mmean(Sc_mh, sc_old), _mmean(Sb_mh, sc_rec2), _mmean(Sb_mh, sc_old),
        ], dim=-1)

        pos_feats = torch.stack([log_pos_h / 5.5, (pos_h < 5).float(), (pos_h < 32).float(), (pos_h >= 64).float()], dim=-1).unsqueeze(0).expand(B, H, 4)
        h_et_c = h_et.clamp(0, 15); h_es_c = h_es.clamp(0, 15)
        h_tok = self.hist_in(torch.cat([wc_h.float(), wb_h.float(), self.et_emb(h_et_c).float(), self.es_emb(h_es_c).float(), pos_feats], dim=-1).to(dtype))
        hk, hv = self.hist_kv(h_tok).chunk(2, dim=-1)
        hk = hk.view(B, H, self.n_hist_heads, self.d_hhead).permute(0, 2, 1, 3)
        hv = hv.view(B, H, self.n_hist_heads, self.d_hhead).permute(0, 2, 1, 3)

        cand_base_in = torch.cat([
            wc_c.float(), wb_c.float(), wc_fc.float(),
            f32, f_diff, f_z,
            sim_u_raw.unsqueeze(-1), sim_u_white.unsqueeze(-1), sim_cat_proto.unsqueeze(-1),
            c_has.float().unsqueeze(-1), (cat_hcnt > 0.5).float().unsqueeze(-1),
            (min_pos_c < 5.0).float().unsqueeze(-1), (min_pos_c < 32.0).float().unsqueeze(-1),
            (cat_cnt.squeeze(-1) > 1.5).float().unsqueeze(-1),
        ], dim=-1)
        c_tok = self.cand_q_in(cand_base_in.to(dtype))
        cq = self.cand_q(c_tok).view(B, M, self.n_hist_heads, self.d_hhead).permute(0, 2, 1, 3)

        gammas = F.softplus(self.sd_gate(state_vec.to(dtype)))
        g_glob, g_cat = gammas.chunk(2, dim=-1)
        g_glob = g_glob.permute(0, 2, 1).unsqueeze(-1)
        g_cat = g_cat.permute(0, 2, 1).unsqueeze(-1)

        sw = self.sim_head_w.float()
        attn_logits = (
            torch.matmul(cq.float(), hk.float().transpose(-2, -1)) / math.sqrt(self.d_hhead)
            + sw[:, 0].view(1, -1, 1, 1) * Sc_mh.float().unsqueeze(1)
            + sw[:, 1].view(1, -1, 1, 1) * Sb_mh.float().unsqueeze(1)
            + sw[:, 2].view(1, -1, 1, 1) * Sf_mh.float().unsqueeze(1)
            + sw[:, 3].view(1, -1, 1, 1) * Sr_mh.float().unsqueeze(1)
            + sw[:, 4].view(1, -1, 1, 1) * same_cat_mh.float().unsqueeze(1)
            + self.et_attn_bias(h_et_c).float().permute(0, 2, 1).unsqueeze(2)
            + self.es_attn_bias(h_es_c).float().permute(0, 2, 1).unsqueeze(2)
            - g_glob.float() * log_pos_h.float().view(1, 1, 1, H)
            - g_cat.float() * log_rcat_mh.float().unsqueeze(1)
        ).clamp(-30.0, 30.0)

        half = self.n_hist_heads // 2
        m_full = h_mask.unsqueeze(1).expand(B, M, H).unsqueeze(1).expand(B, self.n_hist_heads - half, M, H)
        m_sc = same_cat_mh.unsqueeze(1).expand(B, half, M, H)
        head_mask = torch.cat([m_sc, m_full], dim=1)
        has_any_h = head_mask.any(dim=-1, keepdim=True)
        safe_mask = head_mask.clone()
        safe_mask[:, :, :, 0] = safe_mask[:, :, :, 0] | (~has_any_h.squeeze(-1))
        attn_logits = attn_logits.masked_fill(~safe_mask, -1e4)
        attn_w = self.hist_drop(F.softmax(attn_logits, dim=-1).to(dtype)) * has_any_h.to(dtype)
        hist_ctx = self.hist_out_proj(torch.matmul(attn_w, hv).permute(0, 2, 1, 3).contiguous().view(B, M, self.d_model)) * c_mask.to(dtype).unsqueeze(-1)

        x = self.fuse_cand(torch.cat([c_tok, hist_ctx, explicit_18.to(dtype), state_vec.to(dtype)], dim=-1)) * c_mask.to(dtype).unsqueeze(-1)

        # Pairwise within-cat candidate transformer
        S_wc = torch.bmm(wc_c, wc_c.transpose(1, 2))
        S_wb = torch.bmm(wb_c, wb_c.transpose(1, 2))
        S_vc = torch.bmm(c_emb, c_emb.transpose(1, 2))
        df1 = (f32[:, :, 0:1] - f32[:, :, 0:1].transpose(1, 2)).clamp(-3.0, 3.0)
        df2 = (f32[:, :, 1:2] - f32[:, :, 1:2].transpose(1, 2)).clamp(-3.0, 3.0)
        df3 = (f32[:, :, 2:3] - f32[:, :, 2:3].transpose(1, 2)).clamp(-3.0, 3.0)
        du = (sim_u_raw.unsqueeze(2) - sim_u_raw.unsqueeze(1)).clamp(-2.0, 2.0)
        eye = torch.eye(M, device=dev, dtype=dtype).unsqueeze(0).expand(B, M, M)
        edge = torch.stack([S_wc, S_wb, S_vc, df1.to(dtype), df2.to(dtype), df3.to(dtype), du.to(dtype), eye], dim=-1)

        for blk in self.cand_blocks:
            x = blk(x, edge, c_mask, same_cat)

        # Head 1: Strictly Within-Category Zero-Sum TabM(K=8)
        xh = self.head_norm(x)
        h_k = F.silu(self.tabm_fc(xh.unsqueeze(2) * (1.0 + self.tabm_dr))) * (1.0 + self.tabm_ds)
        raw_d = (h_k * self.tabm_w).sum(dim=-1)
        delta_wcat = self._project_wcat_zero_sum(raw_d, c_mask, same_cat)

        # Head 2: Strictly Constant-Per-Category Episode-Return CatPrior!
        ep_14 = self._compute_episode_feats(same_cat_mh, h_cat_c, h_et, h_mask, c_mask, cat_cnt, h_len)
        xf = xh.float()
        x_cat_mean = torch.bmm(sc_f, xf) / cat_cnt  # [B, M, D]
        # Exact category-wise max pooling via masked bmm/broadcasting (safe for small M<=250!)
        # Approximate smooth-max with logsumexp(2*x)/2? Even better: weighted mean by exp(L2-norm) or direct masked max!
        # Direct exact max over same_cat via [B, M, M] weight? For M<=250, [B, M, M, D] would be huge; use Top-attention pool!
        # Softmax-attention pooling over same_cat using candidate norm (O(B*M*M) scalars + bmm -> zero extra memory!):
        e_norm = xf.norm(dim=-1)  # [B, M]
        pool_logits = e_norm.unsqueeze(1).expand(-1, M, -1).masked_fill(~same_cat, -1e4)
        pool_w = F.softmax(pool_logits, dim=-1) * sc_f
        x_cat_att = torch.bmm(pool_w, xf)  # [B, M, D], strictly constant per category!
        exp_mean = torch.bmm(sc_f, explicit_18.float()) / cat_cnt
        exp_att = torch.bmm(pool_w, explicit_18.float())
        ep_cat = torch.bmm(sc_f, ep_14.float()) / cat_cnt  # already constant per category, re-average guarantees bit-exactness!

        z_c = self.cat_proj(torch.cat([x_cat_mean, x_cat_att, exp_mean, exp_att, ep_cat], dim=-1).to(dtype))  # [B, M, D]
        # Equal-per-unique-category feed pooling (weight each row by 1/cat_cnt so big categories don't dominate feed context!)
        uniq_w = (c_mask.float() / cat_cnt.squeeze(-1)).unsqueeze(-1)  # [B, M, 1]
        n_uniq = uniq_w.sum(dim=1, keepdim=True).clamp_min(1.0)
        z_f_mu = (z_c.float() * uniq_w).sum(dim=1, keepdim=True) / n_uniq
        z_f_mx = z_c.float().masked_fill(~c_mask.unsqueeze(-1), -1e4).max(dim=1, keepdim=True).values
        z_f_mx = torch.where(z_f_mx > -1e3, z_f_mx, torch.zeros_like(z_f_mx))
        z_ctx = self.cat_ctx_mlp(torch.cat([z_c.float(), z_c.float() - z_f_mu, z_c.float() - z_f_mx], dim=-1).to(dtype))
        raw_cat = self.cat_out(z_ctx).squeeze(-1).float()  # [B, M]

        # Project strictly constant inside (feed, cat) + tanh bounded + feed_zero_sum!
        cat_c = (torch.bmm(sc_f, raw_cat.unsqueeze(-1)).squeeze(-1) / cat_cnt.squeeze(-1)) * c_mask.float()
        cat_c = self.max_delta * torch.tanh(cat_c / self.max_delta)
        f_mu = (cat_c * c_mask.float()).sum(dim=-1, keepdim=True) / c_mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        delta_cat = ((cat_c - f_mu) * c_mask.float()).to(dtype)
        return delta_wcat, delta_cat


class ShortMidPack(SplitPack):
    """Extends SplitPack to also serve `off_2d` and `p_rand` on train split!"""

    def __init__(self, mode: str, root: Path, pack_dir: Path | None = None, base_path: Path | None = None):
        if mode == "train":
            assert pack_dir is not None
            self.mode = mode
            meta = json.loads((pack_dir / "pack_meta.json").read_text())
            self.m = np.load(pack_dir / "m.npy").astype(np.int32)
            self.h = np.load(pack_dir / "h.npy").astype(np.int32)
            self.p_rand = np.load(pack_dir / "p_rand.npy").astype(np.float32)
            self.u_emb = np.load(pack_dir / "user_embedding.npy")
            self.cat = np.load(pack_dir / "category_id.npy").astype(np.int16)
            self.y = np.load(pack_dir / "target.npy").astype(np.int8)
            self.off_2d = np.load(pack_dir / "off_2d.npy").astype(np.float32)
            self.base = np.zeros(len(self.y), dtype=np.float32)
            self.f123 = np.load(pack_dir / "f123.npy")
            self.c_eidx = np.load(pack_dir / "c_eidx.npy").astype(np.int32)
            self.h_eidx = np.load(pack_dir / "h_eidx.npy").astype(np.int32)
            self.h_cat = np.load(pack_dir / "h_cat.npy").astype(np.int16)
            self.h_et = np.load(pack_dir / "h_et.npy").astype(np.int8)
            self.h_es = np.load(pack_dir / "h_es.npy").astype(np.int8)
            self.emb = np.memmap(pack_dir / "item_emb.int8", mode="r", dtype=np.int8, shape=tuple(meta["emb_shape"]))
            self.co = np.r_[0, np.cumsum(self.m, dtype=np.int64)]
            self.ho = np.r_[0, np.cumsum(self.h, dtype=np.int64)]
            self.n_feeds = len(self.m)
            self.n_rows = int(self.co[-1])
        else:
            super().__init__(mode, root, pack_dir=pack_dir, base_path=base_path)
            self.p_rand = np.ones(self.n_feeds, dtype=np.float32)
            self.off_2d = np.zeros(self.n_rows, dtype=np.float32)

    def collate_feeds(self, fids: np.ndarray, device: torch.device) -> dict[str, torch.Tensor]:
        b = super().collate_feeds(fids, device)
        B = len(fids)
        M_max = b["c_mask"].shape[1]
        off = np.zeros((B, M_max), dtype=np.float32)
        for bi, fi in enumerate(fids):
            s, e = int(self.co[fi]), int(self.co[fi + 1])
            off[bi, :e - s] = self.off_2d[s:e]
        b["off_2d"] = torch.from_numpy(off).to(device, non_blocking=True)
        b["feed_w"] = torch.from_numpy((self.p_rand[fids] ** 1.5).astype(np.float32)).to(device, non_blocking=True)
        return b


@torch.no_grad()
def predict_split_dual(model: RawHistShortMidDualNet, sp: ShortMidPack, device: torch.device, batch_feeds: int = 24, use_amp: bool = True) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    order = np.argsort(sp.m, kind="mergesort")
    out_wc = np.zeros(sp.n_rows, dtype=np.float32)
    out_cp = np.zeros(sp.n_rows, dtype=np.float32)
    i = 0
    while i < len(order):
        m_hi = int(sp.m[order[min(i + batch_feeds - 1, len(order) - 1)]])
        bs = min(batch_feeds, 12) if m_hi > 220 else (min(batch_feeds, 32) if m_hi < 60 else batch_feeds)
        fids = order[i:i + bs]
        i += len(fids)
        b = sp.collate_feeds(fids, device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(use_amp and device.type == "cuda")):
            dw, dc = model.forward_dual(
                b["c_emb"], b["c_has"], b["c_cat"], b["c_f123"], b["c_mask"],
                b["h_emb"], b["h_has"], b["h_cat"], b["h_et"], b["h_es"], b["h_mask"],
                b["u_emb"], b["h_len"],
            )
            dw_np = dw.mean(dim=-1).float().cpu().numpy()
            dc_np = dc.float().cpu().numpy()
        for bi, fi in enumerate(fids):
            s, e = int(sp.co[fi]), int(sp.co[fi + 1])
            out_wc[s:e] = dw_np[bi, :e - s]
            out_cp[s:e] = dc_np[bi, :e - s]
    return out_wc, out_cp


def eval_dual_zero_shot(dv_wc: np.ndarray, dv_cp: np.ndarray, val_sp: ShortMidPack) -> dict[str, float]:
    m = val_sp.m
    y = val_sp.y.astype(np.float64)
    base = val_sp.base.astype(np.float64)
    cat = val_sp.cat.astype(np.int32)
    ts = np.load(ROOT / "artifacts/nn/val/timestamp.npy")
    late = ts >= np.median(ts)
    m_lt50 = m < 50; m_50_99 = (m >= 50) & (m < 100); m_160 = m >= 160
    nd0 = _per_feed_ndcg(base, y, m)
    q0 = _qsm_loss_np(base, y, m, np.ones(len(m), dtype=bool))
    ql0 = _qsm_loss_np(base, y, m, late)

    # 1. Within-cat head check (LIVE-orth inside wcat)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    lv_wc = np.zeros_like(base)
    for fi in range(len(m)):
        s, e = int(co[fi]), int(co[fi + 1])
        cf = cat[s:e]
        ord_c = np.argsort(cf, kind="mergesort"); cs = cf[ord_c]
        sp_i = np.flatnonzero(cs[1:] != cs[:-1]) + 1
        for a, b in zip(np.r_[0, sp_i], np.r_[sp_i, e - s]):
            if b - a >= 2:
                loc = s + ord_c[a:b]
                lv_wc[loc] = base[loc] - base[loc].mean()
    dz = dv_wc.astype(np.float64)
    nz = np.abs(dz) > 1e-8
    dz = dz / max(float(dz[nz].std()) if nz.any() else 1.0, 1e-8)
    bl = float(np.dot(dz[nz], lv_wc[nz]) / max(np.dot(lv_wc[nz], lv_wc[nz]), 1e-8)) if nz.any() else 0.0
    dzo = np.where(nz, dz - bl * lv_wc, 0.0)
    dzo /= max(float(dzo[nz].std()) if nz.any() else 1.0, 1e-8)
    sc_wc = base + 0.03 * dzo
    nd_wc = _per_feed_ndcg(sc_wc, y, m)

    # 2. CatPrior head check: LIVE-orth pairwise win rate on cross-cat LIVE misses (reference >55% test!)
    cp = dv_cp.astype(np.float64)
    cp /= max(float(cp.std()), 1e-8)
    lv_f = np.zeros_like(base)
    fi_arr = np.repeat(np.arange(len(m), dtype=np.int64), m)
    lv_f = base - (np.add.reduceat(base, co[:-1]) / np.maximum(m, 1))[fi_arr]
    cp_o = cp - float(np.dot(cp, lv_f) / max(np.dot(lv_f, lv_f), 1e-8)) * lv_f
    cp_o /= max(float(cp_o.std()), 1e-8)
    wins = 0; tot_p = 0; wins_l = 0; tot_pl = 0
    for fi in range(len(m)):
        s, e = int(co[fi]), int(co[fi + 1])
        top1 = s + int(np.argmax(base[s:e]))
        c1 = cat[top1]
        pos = s + np.flatnonzero(y[s:e] > 0.5)
        for pi in pos:
            if cat[pi] != c1:
                tot_p += 1
                if cp_o[pi] > cp_o[top1]:
                    wins += 1
                if late[fi]:
                    tot_pl += 1
                    if cp_o[pi] > cp_o[top1]:
                        wins_l += 1
    sc_cp = base + 0.015 * cp_o
    nd_cp = _per_feed_ndcg(sc_cp, y, m)
    return dict(
        wc_acc=_wcat_top1_acc(dv_wc, y, m, cat),
        wc_dALL=float(nd_wc.mean() - nd0.mean()),
        wc_dLA=float(nd_wc[late].mean() - nd0[late].mean()),
        wc_dM50=float(nd_wc[m_lt50].mean() - nd0[m_lt50].mean()),
        wc_dM50_99=float(nd_wc[m_50_99].mean() - nd0[m_50_99].mean()),
        wc_dM160=float(nd_wc[m_160].mean() - nd0[m_160].mean()),
        wc_dQ=_qsm_loss_np(sc_wc, y, m, np.ones(len(m), dtype=bool)) - q0,
        wc_dQl=_qsm_loss_np(sc_wc, y, m, late) - ql0,
        cp_win_all=100.0 * wins / max(tot_p, 1),
        cp_win_late=100.0 * wins_l / max(tot_pl, 1),
        cp_dALL=float(nd_cp.mean() - nd0.mean()),
        cp_dM50=float(nd_cp[m_lt50].mean() - nd0[m_lt50].mean()),
        cp_dLA=float(nd_cp[late].mean() - nd0[late].mean()),
        cp_dQ=_qsm_loss_np(sc_cp, y, m, np.ones(len(m), dtype=bool)) - q0,
    )


def run_unit_test():
    print("[UNIT TEST] Running RawHistShortMidDualNet CPU unit test...", flush=True)
    torch.manual_seed(42)
    B, M, H = 3, 24, 32
    mu_c = np.random.randn(60, 128).astype(np.float32) * 0.1
    mu_b = np.random.randn(60, 256).astype(np.float32) * 0.1
    behav = BehavioralContentEncoder(d_hid=512, d_out=256, use_id=False)
    net = RawHistShortMidDualNet(mu_c, mu_b, behav, d_model=64, n_hist_heads=4, n_cand_layers=2, drop=0.0)
    with torch.no_grad():
        net.tabm_w.normal_(0.0, 0.05)
        net.cat_out.weight.normal_(0.0, 0.05)

    c_emb = F.normalize(torch.randn(B, M, 128), dim=-1)
    c_has = torch.ones(B, M, dtype=torch.bool); c_has[0, -1] = False
    c_cat = torch.randint(0, 4, (B, M)); c_cat[0, 0] = 55
    c_f123 = torch.randn(B, M, 3)
    c_mask = torch.ones(B, M, dtype=torch.bool); c_mask[2, 18:] = False
    h_emb = F.normalize(torch.randn(B, H, 128), dim=-1)
    h_has = torch.ones(B, H, dtype=torch.bool)
    h_cat = torch.randint(0, 4, (B, H))
    h_et = torch.randint(0, 4, (B, H))
    h_es = torch.randint(0, 4, (B, H))
    h_mask = torch.ones(B, H, dtype=torch.bool); h_mask[1, :] = False
    u_emb = F.normalize(torch.randn(B, 128), dim=-1)
    h_len = torch.tensor([32.0, 0.0, 32.0])
    c_y = torch.zeros(B, M); c_y[0, 2] = 1.0; c_y[1, 3] = 1.0; c_y[2, 4] = 1.0
    off_2d = torch.randn(B, M) * 0.4
    feed_w = torch.tensor([1.0, 0.8, 0.9])

    dw, dc = net.forward_dual(c_emb, c_has, c_cat, c_f123, c_mask, h_emb, h_has, h_cat, h_et, h_es, h_mask, u_emb, h_len)
    assert torch.isfinite(dw).all() and torch.isfinite(dc).all(), "NaN/Inf!"
    d = dw.mean(dim=-1)
    assert abs(float(d[0, 0])) < 1e-6, f"Singleton wcat must be 0, got {d[0, 0]}"
    # Verify dc is STRICTLY CONSTANT inside each (feed, cat) and feed-zero-sum!
    for b in range(B):
        mb = c_mask[b]
        assert abs(float(dc[b, mb].sum())) < 1e-4, f"dc feed_zero_sum violated: {dc[b, mb].sum()}"
        for c in torch.unique(c_cat[b, mb]):
            vals = dc[b, mb & (c_cat[b] == c)]
            assert float(vals.max() - vals.min()) < 1e-5, f"dc not constant inside cat {c}: {vals}"

    same_cat = (c_cat.unsqueeze(2) == c_cat.unsqueeze(1)) & c_mask.unsqueeze(1) & c_mask.unsqueeze(2)
    l_wc, l_hn = deconf_within_cat_qsm_and_hn_loss(d, off_2d, c_y, c_mask, same_cat, feed_w)
    is_ret = torch.tensor([True, False, True])
    l_cp = deconf_category_qsm_loss(dc, off_2d, c_y, c_mask, same_cat, feed_w, is_ret)
    loss = l_wc + 0.25 * l_hn + 0.35 * l_cp
    loss.backward()
    n_grad = sum(1 for p in net.parameters() if p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all())
    n_req = sum(1 for p in net.parameters() if p.requires_grad)
    assert n_grad == n_req, f"Missing/NaN grads: {n_grad}/{n_req}"
    print(f"[UNIT TEST PASS] dw={tuple(dw.shape)} dc={tuple(dc.shape)} l_wc={float(l_wc):.4f} l_hn={float(l_hn):.4f} l_cp={float(l_cp):.4f} grads={n_grad}/{n_req} OK!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit-test", action="store_true")
    ap.add_argument("--pack-dir", type=Path, default=ROOT / "runs/v090/rawhist_shortmid_150k_pack")
    ap.add_argument("--behav-encoder", type=Path, default=ROOT / "v90/ckpts/behav_pure_encoder.pt")
    ap.add_argument("--val-live", type=Path, default=ROOT / "v90/meta_v5_pack/val_live.npy")
    ap.add_argument("--output", type=Path, default=ROOT / "v90/outputs/rawhist_shortmid_150k/rh_sm_150k_d160_s2026")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--ref-bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=6.5e-4)
    ap.add_argument("--wd", type=float, default=2.2e-2)
    ap.add_argument("--drop", type=float, default=0.18)
    ap.add_argument("--d-model", type=int, default=160)
    ap.add_argument("--n-cand-layers", type=int, default=3)
    ap.add_argument("--hn-w", type=float, default=0.25)
    ap.add_argument("--cat-w", type=float, default=0.40)
    ap.add_argument("--return-boost", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--eval-every-steps", type=int, default=2500)
    a = ap.parse_args()

    if a.unit_test:
        run_unit_test()
        return

    t0 = time.time()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[RawHist-ShortMid-150K-Dual] device={device} seed={a.seed} ep={a.epochs} d={a.d_model} L={a.n_cand_layers} cat_w={a.cat_w} ret_boost={a.return_boost}", flush=True)

    mu_c = np.load(a.pack_dir / "mu_train_c.npy")
    mu_b = np.load(a.pack_dir / "mu_train_b.npy")
    ck = torch.load(a.behav_encoder, map_location="cpu", weights_only=False)
    behav_enc = BehavioralContentEncoder(d_hid=int(ck["d_hid"]), d_out=int(ck["d_out"]), use_id=False)
    behav_enc.load_state_dict(ck["pure_state"], strict=False)
    behav_enc.eval()

    tr_sp = ShortMidPack("train", ROOT, pack_dir=a.pack_dir)
    va_sp = ShortMidPack("val", ROOT, base_path=a.val_live)
    te_sp = ShortMidPack("test", ROOT)
    print(f"[Data] train={tr_sp.n_feeds:,} feeds ({tr_sp.n_rows:,} rows) | val={va_sp.n_feeds:,} | test={te_sp.n_feeds:,} ({time.time()-t0:.1f}s)", flush=True)

    model = RawHistShortMidDualNet(
        mu_c, mu_b, behav_enc, d_model=a.d_model, n_hist_heads=8,
        n_cand_layers=a.n_cand_layers, drop=a.drop, max_delta=3.0, tabm_k=8,
    ).to(device)
    print(f"[Model] trainable params={sum(p.numel() for p in model.parameters() if p.requires_grad):,}", flush=True)

    # Precompute dynamic batch count per epoch (bs=32 for M<50, bs=16 for 50..159, bs=8 for M>=160)
    m_ord = np.argsort(tr_sp.m, kind="mergesort")
    bucket_sz = 512

    def _make_batches(rng_local):
        bs_list = []
        for s0 in range(0, tr_sp.n_feeds, bucket_sz):
            sub = m_ord[s0:s0 + bucket_sz].copy()
            rng_local.shuffle(sub)
            m_hi = int(tr_sp.m[sub].max())
            bs_cur = 32 if m_hi < 55 else (16 if m_hi < 175 else 8)
            for b0 in range(0, len(sub), bs_cur):
                bs_list.append(sub[b0:b0 + bs_cur])
        rng_local.shuffle(bs_list)
        return bs_list

    rng = np.random.default_rng(a.seed)
    steps_per_ep = len(_make_batches(np.random.default_rng(a.seed)))
    total_steps = steps_per_ep * a.epochs
    warmup_steps = min(600, total_steps // 10)
    print(f"[Schedule] steps_per_ep={steps_per_ep:,} total_steps={total_steps:,} (equal per-feed gradient weighting!)", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: (float(st + 1) / max(1, warmup_steps)) if st < warmup_steps else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (st - warmup_steps) / max(1, total_steps - warmup_steps))))),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    a.output.mkdir(parents=True, exist_ok=True)
    best_score = 1e9
    best_state = None
    best_wc = best_cp = None
    gstep = 0
    cpu_dev = torch.device("cpu")

    def _to_dev(b_cpu):
        return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in b_cpu.items()}

    pool = ThreadPoolExecutor(max_workers=2)
    try:
        for ep in range(1, a.epochs + 1):
            model.train()
            batches = _make_batches(rng)
            run_wc = run_hn = run_cp = 0.0; n_log = 0
            q_futs = [pool.submit(tr_sp.collate_feeds, batches[i], cpu_dev) for i in range(min(4, len(batches)))]
            next_idx = len(q_futs)

            for bi_idx in range(len(batches)):
                b = _to_dev(q_futs.pop(0).result())
                if next_idx < len(batches):
                    q_futs.append(pool.submit(tr_sp.collate_feeds, batches[next_idx], cpu_dev))
                    next_idx += 1
                gstep += 1
                opt.zero_grad(set_to_none=True)
                B_cur = b["c_mask"].size(0)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    dw, dc = model.forward_dual(
                        b["c_emb"], b["c_has"], b["c_cat"], b["c_f123"], b["c_mask"],
                        b["h_emb"], b["h_has"], b["h_cat"], b["h_et"], b["h_es"], b["h_mask"],
                        b["u_emb"], b["h_len"],
                    )
                    same_cat = (b["c_cat"].unsqueeze(2) == b["c_cat"].unsqueeze(1)) & b["c_mask"].unsqueeze(1) & b["c_mask"].unsqueeze(2)
                    # Identify exact return-to-topic feeds on GPU (all clicks absent from recent-5, >=1 clicked cat in [5..255])
                    H_cur = b["h_mask"].size(1)
                    pos_h = torch.arange(H_cur, device=device).view(1, 1, H_cur)
                    sc_mh = (b["c_cat"].unsqueeze(2) == b["h_cat"].unsqueeze(1)) & b["h_mask"].unsqueeze(1) & b["c_mask"].unsqueeze(2)
                    in_r5 = (sc_mh & (pos_h < 5)).any(dim=-1)
                    in_deep = (sc_mh & (pos_h >= 5)).any(dim=-1)
                    pos_m = (b["c_y"] > 0.5) & b["c_mask"]
                    any_click_r5 = (pos_m & in_r5).any(dim=-1)
                    any_click_deep = (pos_m & in_deep).any(dim=-1)
                    is_ret_f = (~any_click_r5) & any_click_deep

                    # TabM multi-head within-cat loss (mean over K=8 heads!) + CatPrior head loss
                    l_wc = 0.0; l_hn = 0.0
                    K_t = dw.size(-1)
                    for ki in range(K_t):
                        lw_k, lh_k = deconf_within_cat_qsm_and_hn_loss(dw[:, :, ki], b["off_2d"], b["c_y"], b["c_mask"], same_cat, b["feed_w"])
                        l_wc = l_wc + lw_k / K_t
                        l_hn = l_hn + lh_k / K_t
                    l_cp = deconf_category_qsm_loss(dc, b["off_2d"], b["c_y"], b["c_mask"], same_cat, b["feed_w"], is_ret_f, return_boost=a.return_boost)
                    # EXACT EQUAL PER-FEED WEIGHTING regardless of batch size (bs=32 vs 16 vs 8)!
                    bs_scale = float(B_cur) / float(a.ref_bs)
                    loss = bs_scale * (l_wc + a.hn_w * l_hn + a.cat_w * l_cp)

                if torch.isfinite(loss):
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()
                sched.step()

                run_wc += float(l_wc.detach()); run_hn += float(l_hn.detach()); run_cp += float(l_cp.detach()); n_log += 1
                if gstep % 400 == 0:
                    print(
                        f"  [ep={ep} step={gstep:5d}/{total_steps}] lr={sched.get_last_lr()[0]:.2e} "
                        f"lwc={run_wc/n_log:.4f} lhn={run_hn/n_log:.4f} lcp={run_cp/n_log:.4f} ({time.time()-t0:.0f}s)",
                        flush=True,
                    )
                    run_wc = run_hn = run_cp = 0.0; n_log = 0

                if (gstep % a.eval_every_steps == 0) or (bi_idx == len(batches) - 1):
                    vwc, vcp = predict_split_dual(model, va_sp, device)
                    ev = eval_dual_zero_shot(vwc, vcp, va_sp)
                    # Select best ckpt by peak within-cat Top-1 accuracy + cross-cat win rate (not fixed-0.03 M<50 QSM artifact!)
                    score = -(ev["wc_acc"] + 0.10 * ev["cp_win_all"])
                    print(
                        f"  >> [VAL ep={ep} step={gstep}] WC: acc={ev['wc_acc']:.2f}% ALL={ev['wc_dALL']:+.5f} LA={ev['wc_dLA']:+.5f} "
                        f"M<50={ev['wc_dM50']:+.5f} M50-99={ev['wc_dM50_99']:+.5f} M160={ev['wc_dM160']:+.5f} dQ={ev['wc_dQ']:+.5f} dQl={ev['wc_dQl']:+.5f} | "
                        f"CP: winALL={ev['cp_win_all']:.2f}% winLA={ev['cp_win_late']:.2f}% ALL={ev['cp_dALL']:+.5f} M<50={ev['cp_dM50']:+.5f} dQ={ev['cp_dQ']:+.5f}",
                        flush=True,
                    )
                    if score < best_score:
                        best_score = score
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        best_wc = vwc.copy(); best_cp = vcp.copy()
                        np.save(a.output / "val_zeroshot.npy", best_wc)
                        np.save(a.output / "val_catprior.npy", best_cp)
                    model.train()
    finally:
        pool.shutdown(wait=False)

    # Save LAST checkpoint predictions
    vwc_l, vcp_l = predict_split_dual(model, va_sp, device)
    twc_l, tcp_l = predict_split_dual(model, te_sp, device)
    np.save(a.output / "val_zeroshot_last.npy", vwc_l)
    np.save(a.output / "test_zeroshot_last.npy", twc_l)
    np.save(a.output / "val_catprior_last.npy", vcp_l)
    np.save(a.output / "test_catprior_last.npy", tcp_l)

    # Load BEST checkpoint and predict test
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        twc_b, tcp_b = predict_split_dual(model, te_sp, device)
        np.save(a.output / "val_zeroshot.npy", best_wc)
        np.save(a.output / "test_zeroshot.npy", twc_b)
        np.save(a.output / "val_catprior.npy", best_cp)
        np.save(a.output / "test_catprior.npy", tcp_b)
        torch.save({"state_dict": best_state, "args": vars(a)}, a.output / "best_ckpt.pt")
    print(f"[DONE RawHist-ShortMid-150K-Dual in {(time.time()-t0)/60:.1f}m] -> {a.output}", flush=True)


if __name__ == "__main__":
    main()
