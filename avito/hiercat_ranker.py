"""HierCatRanker (Architecture C): Hierarchical Category-Aware & Semantic-Density Neural Ranker!

Directly targets the #1 error mode uncovered by our category-vs-item audit on val (48.4% wrong-category @1 errors
in MR2_MegaV2 / DIR1_DeepInt vs 47.7% in VS_stack):
  1. Winning DIR2 Backbone: Periodic Fourier Continuous Embeddings (NeurIPS 2022) + Multi-Scale Causal Conv1D (k=3,7,15)
     + Bidirectional GRU + K=12 ComiRec Multi-Interest Capsules + 2x Action-Recency RichCrossAttention + SwiGLU + RMSNorm
     + Nonlinear Edge-MLP Pairwise Slate Attention + Item-Level Staleness-Dropout (st_drop=0.25) + Optional Causal g16 (g_drop=0.25)!
  2. NEW 14 On-The-Fly History Category-Affinity & Recency Features (directly inside the neural network over all 3.15M feeds!):
       h_cat_frac_all, h_cat_frac_8, h_cat_frac_32, h_cat_decay90, h_cat_decay97,
       h_cat_recency (1/(1+min_pos_same_cat)), h_cat_is_last1, h_cat_is_last3,
       h_cat_tx_frac, h_cat_clk_frac, h_cat_s2_frac, h_cat_cos_mean, h_cat_cos_dec90, h_cat_uniq_frac
  3. NEW 12 On-The-Fly Within-(Feed, Category) Relative Rank & Competition Features:
       feed_cat_frac, log1p(cat_cnt), f2_cat_diff, f3_cat_diff, f4_cat_diff,
       exact within-category percentiles (f1_cat_pct, f3_cat_pct, f5_cat_pct, ucos_cat_pct),
       st_ctr_cat_diff, pq_r1_cat_diff, max_same_cat_cc
  4. NEW Explicit Hierarchical Category-Context Pool Block (HierCatPoolBlock) between slate layers 2 & 3:
       pools candidate hidden states within each (feed, category) via learned attention -> runs feed-level
       Category Self-Attention across categories -> broadcasts enriched category context back to candidates!
  5. NEW Hierarchical Dual-Head + Category-Level QuerySoftMax Auxiliary Loss (cat_aux=0.08):
       explicitly supervises P(category c contains click | user, slate) alongside item BCE + listwise + pos_aux!
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from avito.deep_interact_ranker import (
    EdgeMLPBlock,
    MultiInterestCapsules,
    MultiScaleConvBiGRU,
    PeriodicEncoder,
    RMSNorm,
    SwiGLU,
)
from avito.megaranker import MegaSplit, mega_loader, to_device
from avito.megaranker_v2 import RichCrossAttention, qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.seqrank import N_CAT, N_SRC, N_TYPE, loss_fn, make_batches, pos_loss, pos_pair_loss


class HierCatPoolBlock(nn.Module):
    """Attention-pools candidates within each (feed, category), runs category-level self-attention,
    and broadcasts category context back to each candidate!"""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.heads, self.dk = heads, d // heads
        self.pool_norm = RMSNorm(d)
        self.pool_w = nn.Linear(d, 1, bias=False)
        self.cat_norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.cat_norm2 = RMSNorm(d)
        self.ff = SwiGLU(d, mult=1.5, dropout=dropout)
        self.gate = nn.Sequential(RMSNorm(2 * d), nn.Linear(2 * d, d), nn.Sigmoid())
        self.drop = nn.Dropout(dropout)

    def forward(self, c, cpad, csame_incl):
        """c: [B, M, d], cpad: [B, M], csame_incl: [B, M, M] (1 iff valid & same category, incl self)."""
        B, M, d = c.shape
        # 1. Within-category attention pooling for every candidate's category group
        pw = self.pool_w(self.pool_norm(c)).squeeze(-1)  # [B, M]
        # Broadcast pw along keys j: mask out candidates not in same category
        att_in = pw[:, None, :].masked_fill(csame_incl < 0.5, -1e4)
        w = att_in.softmax(-1) * csame_incl
        w = w / w.sum(-1, keepdim=True).clamp(min=1e-6)
        cat_rep = w @ c  # [B, M, d] — identical for all candidates sharing a category in feed b!

        # 2. Category-level interaction across the slate (normalized by 1/cat_cnt so big categories don't dominate!)
        inv_cnt = 1.0 / csame_incl.sum(-1).clamp(min=1.0)  # [B, M]
        log_inv = torch.log(inv_cnt.clamp(min=1e-4))       # [B, M]
        q, k, v = self.qkv(self.cat_norm1(cat_rep)).view(B, M, 3, self.heads, self.dk).permute(2, 0, 3, 1, 4)
        # Weight keys by 1/cat_cnt so each distinct category in the feed has equal base weight!
        bias = log_inv[:, None, None, :].expand(B, self.heads, M, M)
        bias = bias.masked_fill(cpad[:, None, None, :], -1e4).to(q.dtype)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        cat_ctx = cat_rep + self.drop(self.o(y.transpose(1, 2).reshape(B, M, d)))
        cat_ctx = cat_ctx + self.drop(self.ff(self.cat_norm2(cat_ctx)))

        # 3. Gated injection back into candidate representations!
        g = self.gate(torch.cat([c, cat_ctx], dim=-1))
        return c + self.drop(g * cat_ctx), cat_ctx


def cat_qsm_loss(cat_logits, y, cpad, csame_incl):
    """Exact Category-Level QuerySoftMax Loss:
    For each feed with >=1 click, supervises P(category c contains a click) using exact
    1/cat_cnt key weighting so every distinct category in the feed contributes once!"""
    with torch.autocast(device_type=cat_logits.device.type, enabled=False):
        cl = cat_logits.float()
        yf = y.float() * (~cpad).float()
        # Did this candidate's category receive any click in this feed?
        cat_pos = ((csame_incl.float() @ yf.unsqueeze(-1)).squeeze(-1) > 0.5).float() * (~cpad).float()
        inv_cnt = (1.0 / csame_incl.float().sum(-1).clamp(min=1.0)) * (~cpad).float()
        # Weighted log-softmax where each category sums to 1 (each member gets 1/cat_cnt weight!)
        log_w = torch.log(inv_cnt.clamp(min=1e-8))
        scores = (cl + log_w).masked_fill(cpad, -1e9)
        log_p_member = F.log_softmax(scores, dim=-1)
        # Weight positive target per candidate by (cat_pos * inv_cnt) / n_pos_cats_in_feed!
        w_pos = cat_pos * inv_cnt
        n_pos_cat = w_pos.sum(-1, keepdim=True)
        has_pos = (n_pos_cat.squeeze(-1) > 0.5)
        if not has_pos.any():
            return cl.sum() * 0.0
        # Note: log_p_member = log P(cat) - log(cat_cnt), and adding log(cat_cnt) recovers exact log P(cat)!
        log_p_cat = log_p_member - log_w
        loss_f = -((w_pos / n_pos_cat.clamp(min=1e-6)) * log_p_cat).sum(-1)
        return loss_f[has_pos].mean()


class HierCatRanker(nn.Module):
    def __init__(
        self,
        d=352,
        heads=8,
        set_layers=4,
        n_caps=12,
        dropout=0.14,
        max_hist=256,
        st_drop=0.25,
        use_g16=True,
        g_drop=0.25,
        pos_aux=True,
        pos_pair=True,
        phi_knots=None,
    ):
        super().__init__()
        self.cfg = dict(
            d=d, heads=heads, set_layers=set_layers, n_caps=n_caps, dropout=dropout,
            max_hist=max_hist, st_drop=st_drop, use_g16=use_g16, g_drop=g_drop,
            pos_aux=pos_aux, pos_pair=pos_pair,
        )
        self.st_drop = st_drop
        self.use_g16 = use_g16
        self.g_drop = g_drop
        if phi_knots is None:
            phi_knots = np.linspace(0.0, 1.0, 63, dtype=np.float32)
        self.register_buffer("phi_knots", torch.tensor(phi_knots, dtype=torch.float32))
        self.register_buffer("dec90", torch.tensor(0.90 ** np.arange(max_hist), dtype=torch.float32))
        self.register_buffer("dec97", torch.tensor(0.97 ** np.arange(max_hist), dtype=torch.float32))
        self.register_buffer("hpos_idx", torch.arange(max_hist, dtype=torch.float32))
        self.register_buffer("hpos_log", torch.log1p(torch.arange(max_hist, dtype=torch.float32)) / 5.5)

        self.item = nn.Linear(128, d)
        self.ccat = nn.Embedding(N_CAT, d)
        self.hcat = nn.Embedding(N_CAT, d)
        self.htype = nn.Embedding(N_TYPE, d)
        self.hsrc = nn.Embedding(N_SRC, d)
        self.hact = nn.Embedding(N_TYPE * N_SRC, d)
        self.hpos = nn.Embedding(max_hist, d)
        self.hmiss = nn.Parameter(torch.zeros(d))

        # Periodic Fourier embeddings for 16 core continuous signals (+ category affinity & within-cat ranks!)
        self.periodic = PeriodicEncoder(16, d, n_freq=12, sigma=2.5)
        self.hadamard = nn.Sequential(nn.Linear(128 * 5, d), RMSNorm(d), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.u_tok = nn.Linear(128 * 3, d)

        # Base 88 + 16 History-Category Affinity & Recency + 12 Within-Category Competition + optional 33 g16!
        n_scalar = 88 + 16 + 12 + (33 if use_g16 else 0)
        self.scalar_net = nn.Sequential(nn.Linear(n_scalar, d), RMSNorm(d), nn.SiLU(), SwiGLU(d, mult=1.5, dropout=dropout))
        self.in_norm = RMSNorm(d)

        self.hist_enc = MultiScaleConvBiGRU(d, dropout=dropout)
        self.capsules = MultiInterestCapsules(d, k=n_caps, dropout=dropout)
        self.cross1 = RichCrossAttention(d, heads, dropout)
        self.cross2 = RichCrossAttention(d, heads, dropout)
        self.mix = nn.Sequential(RMSNorm(d), SwiGLU(d, mult=2.0, dropout=dropout))

        # Split slate layers with Explicit Hierarchical Category-Pool Block in the middle!
        mid = set_layers // 2
        self.set_pre = nn.ModuleList([EdgeMLPBlock(d, heads, dropout, n_edge=9, edge_h=24) for _ in range(mid)])
        self.hier_cat = HierCatPoolBlock(d, heads, dropout)
        self.set_post = nn.ModuleList([EdgeMLPBlock(d, heads, dropout, n_edge=9, edge_h=24) for _ in range(set_layers - mid)])

        self.head = nn.Sequential(RMSNorm(d), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1))
        self.cat_head = nn.Sequential(RMSNorm(d), nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.cat_blend = nn.Parameter(torch.tensor(0.25))
        self.pos_head = nn.Sequential(RMSNorm(d), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 3 + int(pos_pair))) if pos_aux else None
        self.pos_out = None
        self.cat_out = None
        self.last_csame_incl = None
        self.drop = nn.Dropout(dropout)

    def _to_phi(self, f5):
        xf = (f5 * 62.0).clamp(0.0, 61.999)
        k = xf.long()
        frac = xf - k.float()
        v = self.phi_knots[k] + frac * (self.phi_knots[k + 1] - self.phi_knots[k])
        return torch.where(f5 > 0.0, v, torch.full_like(v, -1.0))

    def forward(self, b):
        ce = F.normalize(b["ce"].float(), dim=-1)
        he = F.normalize(b["he"].float(), dim=-1)
        u = F.normalize(b["user"].float(), dim=-1)
        B, M, _ = ce.shape
        H = he.shape[1]
        dev = ce.device
        cpad = torch.arange(M, device=dev)[None] >= b["m"][:, None]
        cvalid = (~cpad).float()
        hpad = torch.arange(H, device=dev)[None] >= b["h"][:, None]
        hvalid = (~hpad).float()
        no_hist = (b["h"] == 0)[:, None]
        hpad_attn = hpad & ~no_hist
        h_ok = hvalid * (1.0 - b["hmiss"])

        htype = b["htype"].clamp(0, N_TYPE - 1)
        hsrc = b["hsrc"].clamp(0, N_SRC - 1)
        is_tx = (htype > 1).float()
        is_clk = (htype == 1).float()
        is_s2 = (hsrc == 2).float()

        d90 = self.dec90[:H][None, :]
        d97 = self.dec97[:H][None, :]
        w90 = (d90 * h_ok)[..., None]
        w97 = (d97 * h_ok)[..., None]
        wtx = (d97 * h_ok * is_tx)[..., None]
        h90 = F.normalize((he * w90).sum(1), dim=-1)
        h97 = F.normalize((he * w97).sum(1), dim=-1)
        htx = F.normalize((he * wtx).sum(1), dim=-1)

        sim = ce @ he.transpose(1, 2)
        same = ((b["ccat"][:, :, None] == b["hcat"][:, None, :]) & (b["ccat"][:, :, None] > 0)).float() * hvalid[:, None]
        simm = sim - (1.0 - hvalid)[:, None] * 2.0 - b["hmiss"][:, None] * 2.0

        cf = b["cf"].float()
        f1, f2, f3, f4, f5 = cf.unbind(-1)
        phi5 = self._to_phi(f5)
        f_phys = torch.stack([
            phi5,
            (f5 == 0.0).float(),
            ((f5 - 1.0 / 62.0).abs() < 1e-5).float(),
            ((f5 - 61.0 / 62.0).abs() < 1e-5).float(),
            (f2 == 0.0).float(),
        ], dim=-1)

        ucos = ce @ u[:, :, None]
        ce_norm = b["ce"].float().norm(dim=-1, keepdim=True) / 400.0
        cos_h90 = ce @ h90[:, :, None]
        cos_h97 = ce @ h97[:, :, None]
        cos_htx = ce @ htx[:, :, None]
        feats = [cf, f_phys, b["cmiss"][..., None], ucos, ce_norm, cos_h90, cos_h97, cos_htx]

        hcount = b["h"].clamp(min=1).float()[:, None, None]
        hmax1 = simm.amax(-1, keepdim=True).clamp(min=-1)
        feats += [
            hmax1,
            simm[:, :, : min(8, H)].amax(-1, keepdim=True).clamp(min=-1),
            simm[:, :, : min(32, H)].amax(-1, keepdim=True).clamp(min=-1),
        ]
        type_hot = F.one_hot(htype, N_TYPE).float() * hvalid[..., None]
        per_type = (simm[:, :, None, :] - (1.0 - type_hot.transpose(1, 2))[:, None] * 2.0).amax(-1).clamp(min=-1)
        k_top = min(5, H)
        top5 = F.pad(simm.topk(k_top, dim=-1).values.clamp(min=-1), (0, 5 - k_top), value=-1.0)
        same_sim = (simm - (1.0 - same) * 2.0).amax(-1, keepdim=True).clamp(min=-1)
        same_cnt = same.sum(-1, keepdim=True)
        s2_sim = (simm - (1.0 - is_s2 * hvalid)[:, None] * 2.0).amax(-1, keepdim=True).clamp(min=-1)
        tx_sim = (simm - (1.0 - is_tx * hvalid)[:, None] * 2.0).amax(-1, keepdim=True).clamp(min=-1)

        att_logits = (simm * 8.0).masked_fill(hpad_attn[:, None, :], -1e4)
        att_p = att_logits.softmax(-1) * h_ok[:, None, :]
        att_p = att_p / att_p.sum(-1, keepdim=True).clamp(min=1e-6)
        att_lse = torch.logsumexp(att_logits, dim=-1, keepdim=True).clamp(min=-10.0) / 8.0
        att_logpos = (att_p * self.hpos_log[:H][None, None, :]).sum(-1, keepdim=True)
        att_tx = (att_p * is_tx[:, None, :]).sum(-1, keepdim=True)
        att_s2 = (att_p * is_s2[:, None, :]).sum(-1, keepdim=True)

        feats += [
            per_type, top5, same_sim, torch.log1p(same_cnt) / 5.0, same_cnt / hcount,
            (sim * hvalid[:, None]).sum(-1, keepdim=True) / hcount,
            att_lse, att_logpos, att_tx, att_s2, s2_sim, tx_sim,
        ]

        # === NEW 14 EXPLICIT HISTORY CATEGORY-AFFINITY & RECENCY FEATURES ===
        h8 = min(8, H)
        h32 = min(32, H)
        h_cat_frac_8 = same[:, :, :h8].sum(-1, keepdim=True) / b["h"].clamp(min=1, max=h8).float()[:, None, None]
        h_cat_frac_32 = same[:, :, :h32].sum(-1, keepdim=True) / b["h"].clamp(min=1, max=h32).float()[:, None, None]
        d90_sum = (d90 * hvalid).sum(-1, keepdim=True).clamp(min=1e-6)[:, :, None]
        d97_sum = (d97 * hvalid).sum(-1, keepdim=True).clamp(min=1e-6)[:, :, None]
        h_cat_dec90 = (same * d90[:, None, :]).sum(-1, keepdim=True) / d90_sum
        h_cat_dec97 = (same * d97[:, None, :]).sum(-1, keepdim=True) / d97_sum
        # Exact recency of most-recent same-category history event: 1 / (1 + min_pos)
        pos_same = self.hpos_idx[:H][None, None, :] + (1.0 - same) * 512.0
        min_pos = pos_same.amin(-1, keepdim=True)
        h_cat_recency = torch.where(same_cnt > 0.5, 1.0 / (1.0 + min_pos), torch.zeros_like(min_pos))
        h_cat_is_last1 = same[:, :, :1] if H >= 1 else torch.zeros(B, M, 1, device=dev)
        h_cat_is_last3 = (same[:, :, : min(3, H)].sum(-1, keepdim=True) > 0.5).float()
        h_cat_tx_frac = (same * is_tx[:, None, :]).sum(-1, keepdim=True) / hcount
        h_cat_clk_frac = (same * is_clk[:, None, :]).sum(-1, keepdim=True) / hcount
        h_cat_s2_frac = (same * is_s2[:, None, :]).sum(-1, keepdim=True) / hcount
        h_cat_tx_ratio = (same * is_tx[:, None, :]).sum(-1, keepdim=True) / (same_cnt + 2.0)
        same_ok = same * (1.0 - b["hmiss"][:, None, :])
        h_cat_cos_mean = (sim * same_ok).sum(-1, keepdim=True) / same_ok.sum(-1, keepdim=True).clamp(min=1.0)
        h_cat_cos_dec90 = (sim * same_ok * d90[:, None, :]).sum(-1, keepdim=True) / (same_ok * d90[:, None, :]).sum(-1, keepdim=True).clamp(min=1e-6)
        h_cat_has = (same_cnt > 0.5).float()
        h_cos_last = simm[:, :, :1].clamp(min=-1.0) if H >= 1 else torch.full((B, M, 1), -1.0, device=dev)
        nearest_pos = simm.argmax(dim=-1, keepdim=True).float()
        nearest_h_rec = torch.where(hmax1 > -0.99, 1.0 / (1.0 + nearest_pos), torch.zeros_like(nearest_pos))
        feats += [
            h_cat_frac_8, h_cat_frac_32, h_cat_dec90, h_cat_dec97, h_cat_recency,
            h_cat_is_last1, h_cat_is_last3, h_cat_tx_frac, h_cat_clk_frac, h_cat_s2_frac,
            h_cat_tx_ratio, h_cat_cos_mean, h_cat_cos_dec90, h_cat_has,
            h_cos_last, nearest_h_rec,
        ]

        ones = torch.ones(B, M, 1, device=dev)
        hr_rad = b["hour"] * (2.0 * math.pi / 24.0)
        feats += [
            ones * (b["m"].float().log()[:, None, None] / 5.0),
            ones * (torch.log1p(b["h"].float())[:, None, None] / 5.0),
            ones * hr_rad.sin()[:, None, None],
            ones * hr_rad.cos()[:, None, None],
        ]

        days = b["sdays"].clamp(min=1.0)[:, None, None] / 5.0
        cs = b["cs"]
        if self.training and self.st_drop > 0.0:
            keep_item = (torch.rand(B, M, 1, device=dev) >= self.st_drop).float()
            cs = cs * keep_item
        else:
            keep_item = torch.ones(B, M, 1, device=dev)
        cnt_s = torch.expm1(cs)
        ic, ip, uc, up = cnt_s.unbind(-1)
        st_rates = torch.log1p(cnt_s / days) / 5.0
        st_ctr5 = (ip + 0.1) / (ic + 5.0)
        feats += [
            st_rates,
            st_ctr5[..., None] * 10.0,
            ((ip + 1.0) / (ic + 50.0))[..., None] * 10.0,
            ((up + 0.1) / (uc + 5.0))[..., None] * 10.0,
            ((up + 1.0) / (uc + 50.0))[..., None] * 10.0,
            (ic > 0).float()[..., None],
            (uc > 0).float()[..., None],
            ones * (b["sdays"][:, None, None] / 14.0),
        ]

        qwin = b["qwin"][:, None, None]
        cq_raw = torch.expm1(b["cq"])
        pu, p1, px = cq_raw.unbind(-1)
        cq_rate = torch.log1p(cq_raw / qwin) / 5.0
        pq_r1 = p1 / (pu + 5.0)
        below_pu = ((pu[:, None, :] < pu[:, :, None]).float() * cvalid[:, None]).sum(-1) / (b["m"].float() - 1).clamp(min=1)[:, None]
        feats += [
            cq_rate,
            pq_r1[..., None],
            (px / (pu + 5.0))[..., None],
            (pu > 0).float()[..., None],
            (pu / (pu.sum(-1, keepdim=True) + 1.0))[..., None] * 10.0,
            below_pu[..., None],
            b["qgw"][:, None, :].expand(-1, M, -1),
        ]

        eye = torch.eye(M, device=dev)[None]
        vm = cvalid[:, :, None] * cvalid[:, None, :] * (1.0 - eye)
        others = (b["m"].float() - 1).clamp(min=1)[:, None, None]
        cc = (ce @ ce.transpose(1, 2)) * vm
        csame = ((b["ccat"][:, :, None] == b["ccat"][:, None, :]) & (b["ccat"][:, :, None] > 0)).float() * vm
        sf2 = (((f2[:, :, None] - f2[:, None, :]).abs() < 1e-6) & (f2[:, :, None] > 0)).float() * vm
        sf1 = ((f1[:, :, None] - f1[:, None, :]).abs() < 1e-6).float() * vm
        sf3 = (((f3[:, :, None] - f3[:, None, :]).abs() < 1e-6) & (f3[:, :, None] > 0)).float() * vm

        ccm = cc - (1.0 - cvalid[:, None] * (1.0 - eye)) * 2.0 - b["cmiss"][:, None] * 2.0
        k3 = min(3, M)
        top3_cc = F.pad(ccm.topk(k3, dim=-1).values.clamp(min=-1), (0, 3 - k3), value=-1.0)
        cnt_cc = (ccm[..., None] > ccm.new_tensor([0.5, 0.7, 0.9])).float().sum(-2)
        feats += [
            top3_cc, torch.log1p(cnt_cc) / 5.0, cnt_cc[..., :1] / others, cc.sum(-1, keepdim=True) / others,
            csame.sum(-1, keepdim=True) / others, sf2.sum(-1, keepdim=True) / others, sf1.sum(-1, keepdim=True) / others,
        ]

        csame_incl = csame + eye * cvalid[:, :, None]
        self.last_csame_incl = csame_incl
        cat_cnt = csame_incl.sum(-1, keepdim=True).clamp(min=1.0)
        cat_mf1 = (csame_incl * f1[:, None, :]).sum(-1, keepdim=True) / cat_cnt
        cat_mf5 = (csame_incl * f5[:, None, :]).sum(-1, keepdim=True) / cat_cnt
        cat_mucos = (csame_incl * ucos[:, None, :, 0]).sum(-1, keepdim=True) / cat_cnt
        h1_2d = hmax1.squeeze(-1)
        cat_xh1 = (h1_2d[:, None, :] - (1.0 - csame_incl) * 2.0).amax(-1, keepdim=True).clamp(min=-1.0)
        feed_xh1 = (h1_2d - (1.0 - cvalid) * 2.0).amax(-1, keepdim=True)[:, :, None]
        feats += [cat_mf1, cat_mf5, cat_xh1, cat_mucos, cat_xh1 - feed_xh1, f1[..., None] - cat_mf1, f5[..., None] - cat_mf5]

        # === NEW 12 WITHIN-(FEED, CATEGORY) RELATIVE RANK & COMPETITION FEATURES ===
        cat_denom = (cat_cnt - 1.0).clamp(min=1.0)
        feed_cat_frac = cat_cnt / b["m"].float().clamp(min=1.0)[:, None, None]
        cat_mf2 = (csame_incl * f2[:, None, :]).sum(-1, keepdim=True) / cat_cnt
        cat_mf3 = (csame_incl * f3[:, None, :]).sum(-1, keepdim=True) / cat_cnt
        cat_mf4 = (csame_incl * f4[:, None, :]).sum(-1, keepdim=True) / cat_cnt
        cat_mctr = (csame_incl * st_ctr5[:, None, :]).sum(-1, keepdim=True) / cat_cnt
        cat_mpq1 = (csame_incl * pq_r1[:, None, :]).sum(-1, keepdim=True) / cat_cnt
        # Exact within-category percentiles (f3_cat_pct is #7 most important feature in VS_stack!!)
        f1_cat_pct = ((f1[:, None, :] < f1[:, :, None]).float() * csame).sum(-1, keepdim=True) / cat_denom
        f3_cat_pct = ((f3[:, None, :] < f3[:, :, None]).float() * csame).sum(-1, keepdim=True) / cat_denom
        f5_cat_pct = ((f5[:, None, :] < f5[:, :, None]).float() * csame).sum(-1, keepdim=True) / cat_denom
        ucos_cat_pct = ((ucos[:, None, :, 0] < ucos[:, :, 0][:, :, None]).float() * csame).sum(-1, keepdim=True) / cat_denom
        max_same_cat_cc = (ccm - (1.0 - csame) * 2.0).amax(-1, keepdim=True).clamp(min=-1.0)
        feats += [
            feed_cat_frac, torch.log1p(cat_cnt) / 5.0,
            f2[..., None] - cat_mf2, f3[..., None] - cat_mf3, f4[..., None] - cat_mf4,
            f1_cat_pct, f3_cat_pct, f5_cat_pct, ucos_cat_pct,
            (st_ctr5[..., None] - cat_mctr) * 10.0, pq_r1[..., None] - cat_mpq1, max_same_cat_cc,
        ]

        if self.use_g16:
            cg = b["cg"] if "cg" in b else torch.zeros(B, M, 16, device=dev)
            if self.training:
                keep_f = (torch.rand(B, 1, 1, device=dev) >= self.g_drop).float()
                keep_g = keep_f * keep_item
            else:
                keep_g = torch.ones(B, M, 1, device=dev)
            cg = cg * keep_g
            cg_m = (cg * cvalid[..., None]).sum(1, keepdim=True) / cvalid.sum(1, keepdim=True).clamp(min=1.0)[..., None]
            cg_v = (((cg - cg_m) ** 2) * cvalid[..., None]).sum(1, keepdim=True) / cvalid.sum(1, keepdim=True).clamp(min=1.0)[..., None]
            cg_z = ((cg - cg_m) / (cg_v.sqrt() + 0.05)).clamp(-4.0, 4.0) * cvalid[..., None]
            has_g = (b["sdays"][:, None, None] > 0.5).float() * keep_g
            feats += [cg.clamp(-6.0, 6.0), cg_z, has_g]

        scalars = torch.cat(feats, dim=-1)
        cont16 = torch.cat([
            cf, phi5[..., None], ucos, hmax1, cos_h90, cos_htx, st_rates[..., :1], cq_rate[..., :1],
            h_cat_dec90, h_cat_recency, f3_cat_pct, feed_cat_frac,
        ], dim=-1)
        h_per = self.periodic(cont16)
        h_num = self.scalar_net(scalars)
        h_had = self.hadamard(torch.cat([ce, ce * u[:, None, :], ce - u[:, None, :], ce * h90[:, None, :], ce * htx[:, None, :]], dim=-1))

        c = self.in_norm(self.item(ce) + self.ccat(b["ccat"]) + h_num + h_per + h_had)

        t = (
            self.item(he) + self.hcat(b["hcat"]) + self.htype(htype) + self.hsrc(hsrc)
            + self.hact(htype * N_SRC + hsrc) + self.hpos(torch.arange(H, device=dev))[None]
            + b["hmiss"][..., None] * self.hmiss
        )
        t = self.hist_enc(t, hvalid)

        has_hist = (~no_hist).float()[:, :, None]
        hpl = self.hpos_log[:H]
        cap_out, _ = self.capsules(c, t, hpad_attn)
        c = c + cap_out * has_hist
        c = c + self.drop(self.cross1(c, t, sim, same, hpl, htype, is_s2, hpad_attn)) * has_hist
        c = c + self.drop(self.cross2(c, t, sim, same, hpl, htype, is_s2, hpad_attn)) * has_hist
        c = c + self.mix(c)

        uu = self.u_tok(torch.cat([u, h90, htx], dim=-1))
        df1 = (f1[:, :, None] - f1[:, None, :]).clamp(-1.0, 1.0) * vm
        df4 = (f4[:, :, None] - f4[:, None, :]).clamp(-1.0, 1.0) * vm
        df5 = (f5[:, :, None] - f5[:, None, :]).clamp(-1.0, 1.0) * vm
        du = (ucos[:, :, 0][:, :, None] - ucos[:, :, 0][:, None, :]).abs().clamp(0.0, 2.0) * vm
        edge_c = torch.stack([cc, csame, sf2, sf1, sf3, df1, df4, df5, du], dim=-1)
        edge_full = F.pad(edge_c, (0, 0, 1, 0, 1, 0), value=0.0)

        x = torch.cat([uu[:, None], c], dim=1)
        pad = F.pad(cpad, (1, 0), value=False)
        for blk in self.set_pre:
            x = blk(x, pad, edge_full)

        # Explicit Hierarchical Category-Context Pooling & Cross-Category Attention!
        c_mid, cat_ctx = self.hier_cat(x[:, 1:], cpad, csame_incl)
        x = torch.cat([x[:, :1], c_mid], dim=1)

        for blk in self.set_post:
            x = blk(x, pad, edge_full)

        out = x[:, 1:].float()
        cat_ctx_f = cat_ctx.float()
        if self.pos_head is not None:
            with torch.autocast(device_type=out.device.type, enabled=False):
                self.pos_out = self.pos_head(out)
        with torch.autocast(device_type=out.device.type, enabled=False):
            cat_logits = self.cat_head(cat_ctx_f).squeeze(-1)
            self.cat_out = cat_logits
            item_logits = self.head(out).squeeze(-1)
            logits = item_logits + self.cat_blend * cat_logits
            return logits, cpad


def run_hc(model, b, with_pad=False):
    if next(model.parameters()).device.type == "cuda":
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, cpad = model(b)
        logits = logits.float()
    else:
        logits, cpad = model(b)
    return (logits, cpad) if with_pad else logits


@torch.inference_mode()
def predict_hc(model, split, feeds, budget, workers, max_hist):
    model.eval()
    scores = np.zeros(int(split.co[-1]), np.float32)
    batches = make_batches(split.m, feeds, budget, None, shuffle=False)
    dev = next(model.parameters()).device
    for b in mega_loader(split, batches, max_hist, workers):
        feeds_b = b.pop("feeds").numpy()
        logits = run_hc(model, to_device(b, dev)).float().cpu().numpy()
        for row, feed in enumerate(feeds_b):
            scores[split.co[feed] : split.co[feed + 1]] = logits[row, : split.m[feed]]
    return scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="artifacts/nn")
    p.add_argument("--data", default="data/competition")
    p.add_argument("--f32-dir", default="/data/avito_v042/f32")
    p.add_argument("--g16-dir", default="/data/avito_v042/global16")
    p.add_argument("--phi-npz", default="runs/v042/f5_physics.npz")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--init", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--epochs", type=float, default=8.5)
    p.add_argument("--stop-step", type=int, default=0)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--wd", type=float, default=0.03)
    p.add_argument("--budget", type=int, default=9000)
    p.add_argument("--d", type=int, default=352)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--set-layers", type=int, default=4)
    p.add_argument("--n-caps", type=int, default=12)
    p.add_argument("--dropout", type=float, default=0.14)
    p.add_argument("--max-hist", type=int, default=256)
    p.add_argument("--st-drop", type=float, default=0.25)
    p.add_argument("--use-g16", type=int, default=1)
    p.add_argument("--g-drop", type=float, default=0.25)
    p.add_argument("--bce", type=float, default=1.0)
    p.add_argument("--listwise", type=float, default=0.04)
    p.add_argument("--cat-aux", type=float, default=0.08)
    p.add_argument("--pos-aux", type=float, default=1.25)
    p.add_argument("--pos-pair", type=float, default=1.0)
    p.add_argument("--min-adv", type=float, default=-1.0)
    p.add_argument("--ema", type=float, default=0.9998)
    p.add_argument("--eval-every", type=int, default=15000)
    p.add_argument("--ram", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=905)
    p.add_argument("--device", default="cuda")
    p.add_argument("--predict-test", action="store_true")
    p.add_argument("--predict-only", action="store_true")
    p.add_argument("--predict-feeds", type=Path)
    p.add_argument("--predict-out", type=Path)
    a = p.parse_args()

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    a.output.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    phi_knots = np.load(a.phi_npz)["phi_knots"].astype(np.float32) if Path(a.phi_npz).exists() else None
    g16_dir = a.g16_dir if a.use_g16 else None
    val = MegaSplit(a.root, a.data, "val", a.f32_dir, g16_dir, mmap=False)
    val_feeds = np.arange(len(val))
    fit_v, tune_v, late_v = val_splits(a.root)
    llong_v = late_v & (val.m > 150)

    if a.resume and a.resume.exists():
        ck = torch.load(a.resume, weights_only=False, map_location="cpu")
        model = HierCatRanker(**ck["cfg"], phi_knots=phi_knots).to(dev)
        model.load_state_dict(ck["state"], strict=True)
        print(f"Resuming HierCatRanker from {a.resume} (step={ck.get('step', 0)})", flush=True)
    elif a.init and a.init.exists():
        ck = torch.load(a.init, weights_only=False, map_location="cpu")
        model = HierCatRanker(**ck["cfg"], phi_knots=phi_knots).to(dev)
        model.load_state_dict(ck["state"], strict=True)
        print(f"Initialized HierCatRanker from {a.init}", flush=True)
    else:
        model = HierCatRanker(
            d=a.d, heads=a.heads, set_layers=a.set_layers, n_caps=a.n_caps,
            dropout=a.dropout, max_hist=a.max_hist, st_drop=a.st_drop,
            use_g16=bool(a.use_g16), g_drop=a.g_drop,
            pos_aux=(a.pos_aux > 0), pos_pair=(a.pos_pair > 0), phi_knots=phi_knots,
        ).to(dev)

    print(f"HierCatRanker params: {sum(x.numel() for x in model.parameters()):,} on {dev}", flush=True)

    if a.predict_only:
        if a.predict_feeds is not None:
            tr = MegaSplit(a.root, a.data, "train", a.f32_dir, g16_dir, mmap=True)
            feeds = np.load(a.predict_feeds)
            sc = predict_hc(model, tr, feeds, a.budget * 2, a.workers, a.max_hist)
            rows = np.concatenate([np.arange(tr.co[f], tr.co[f + 1]) for f in feeds])
            out_p = a.predict_out or (a.output / "train_subset_scores.npy")
            np.save(out_p, sc[rows])
            print(f"Saved {len(rows):,} train subset scores to {out_p}", flush=True)
            return
        vsc = predict_hc(model, val, val_feeds, a.budget * 2, a.workers, a.max_hist)
        nd = ndcg_by_group(val.target, vsc, val.m, (None,))["ndcg"]
        print(f"VAL all={nd.mean():.6f} fit={nd[fit_v].mean():.6f} tune={nd[tune_v].mean():.6f} late={nd[late_v].mean():.6f} ll={nd[llong_v].mean():.6f}", flush=True)
        np.save(a.output / "val_scores.npy", vsc)
        if a.predict_test:
            te = MegaSplit(a.root, a.data, "test", a.f32_dir, g16_dir, mmap=False)
            np.save(a.output / "test_scores.npy", predict_hc(model, te, np.arange(len(te)), a.budget * 2, a.workers, a.max_hist))
        return

    train = MegaSplit(a.root, a.data, "train", a.f32_dir, g16_dir, mmap=not a.ram)
    train_feeds = np.arange(len(train))
    if a.min_adv >= 0.0:
        adv = np.load("artifacts/random_feeds/train_adv.npy")
        train_feeds = train_feeds[adv >= a.min_adv]

    decay = [x for x in model.parameters() if x.ndim > 1]
    rest = [x for x in model.parameters() if x.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": rest, "weight_decay": 0.0}], lr=a.lr, fused=(dev.type == "cuda"))

    ep_batches = len(make_batches(train.m, train_feeds, a.budget, rng, shuffle=True))
    total_steps = max(1, int(round(ep_batches * a.epochs)))
    warm = min(1000, max(100, total_steps // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1.0 + math.cos(math.pi * min(s, total_steps) / total_steps))
    )
    ema = [x.detach().clone() for x in model.parameters()] if a.ema > 0 else None

    step, best_nd, best_qsm, log = 0, -1.0, 99.0, []
    if a.resume and a.resume.exists():
        step = int(ck.get("step", 0))
        best_nd = float(ck.get("best_nd", -1.0))
        best_qsm = float(ck.get("best_qsm", 99.0))
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        if "sched" in ck:
            sched.load_state_dict(ck["sched"])
        if ema is not None and "ema" in ck:
            for e, sv in zip(ema, ck["ema"]):
                e.copy_(sv.to(dev))
        log = ck.get("log", [])

    print(f"Training HierCatRanker on {len(train_feeds):,} feeds, {ep_batches} b/ep, total={total_steps} (stop={a.stop_step}), step={step}", flush=True)
    t0 = time.time()

    def swap():
        if ema is not None:
            for x, e in zip(model.parameters(), ema):
                tmp = x.data.clone()
                x.data.copy_(e)
                e.copy_(tmp)

    def checkpoint(tag):
        nonlocal best_nd, best_qsm
        swap()
        vsc = predict_hc(model, val, val_feeds, a.budget * 2, a.workers, a.max_hist)
        nd = ndcg_by_group(val.target, vsc, val.m, (None,))["ndcg"]
        qa = qsm_loss_np(vsc, val.target, val.m, val.m > 0)
        ql = qsm_loss_np(vsc, val.target, val.m, late_v)
        rec = dict(
            step=step, tag=tag, minutes=round((time.time() - t0) / 60.0, 2),
            all=float(nd.mean()), fit=float(nd[fit_v].mean()), tune=float(nd[tune_v].mean()),
            late=float(nd[late_v].mean()), llong=float(nd[llong_v].mean()),
            qsm_all=qa, qsm_late=ql,
        )
        log.append(rec)
        print(
            f"  [{tag} step {step}/{total_steps} | {rec['minutes']:.1f}m] "
            f"NDCG all={rec['all']:.6f} fit={rec['fit']:.5f} tune={rec['tune']:.5f} late={rec['late']:.5f} ll={rec['llong']:.5f} | "
            f"QSM all={qa:.5f} late={ql:.5f}",
            flush=True,
        )
        if rec["all"] > best_nd:
            best_nd = rec["all"]
            torch.save({"cfg": model.cfg, "state": {k: v.cpu() for k, v in model.state_dict().items()}, "step": step, "ndcg": best_nd, "qsm_all": qa}, a.output / "best.pt")
            np.save(a.output / "val_scores.npy", vsc)
        if qa < best_qsm:
            best_qsm = qa
            torch.save({"cfg": model.cfg, "state": {k: v.cpu() for k, v in model.state_dict().items()}, "step": step, "ndcg": rec["all"], "qsm_all": qa}, a.output / "best_qsm.pt")
            np.save(a.output / "val_scores_qsm.npy", vsc)
        swap()
        torch.save({
            "cfg": model.cfg, "state": {k: v.cpu() for k, v in model.state_dict().items()},
            "ema": [e.cpu() for e in ema] if ema is not None else None,
            "opt": opt.state_dict(), "sched": sched.state_dict(),
            "step": step, "best_nd": best_nd, "best_qsm": best_qsm, "log": log,
        }, a.output / "last.pt")
        (a.output / "log.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}, "log": log}, indent=2))
        model.train()

    stop_at = a.stop_step if a.stop_step > 0 else total_steps
    ep = 0
    running, seen = 0.0, 0
    start_step = step
    while step < stop_at:
        ep += 1
        batches = make_batches(train.m, train_feeds, a.budget, rng, shuffle=True)
        model.train()
        for b in mega_loader(train, batches, a.max_hist, a.workers):
            b.pop("feeds")
            b = to_device(b, dev)
            logits, cpad = run_hc(model, b, with_pad=True)
            loss = loss_fn(logits, b["y"], cpad, a.bce, a.listwise, soft=False)
            if a.cat_aux > 0 and model.cat_out is not None:
                loss = loss + a.cat_aux * cat_qsm_loss(model.cat_out, b["y"], cpad, model.last_csame_incl)
            if model.pos_head is not None and a.pos_aux > 0 and "cpos" in b:
                pl, _, _ = pos_loss(model.pos_out, b["cpos"], cpad, b["m"])
                loss = loss + a.pos_aux * pl
                if a.pos_pair > 0:
                    loss = loss + a.pos_pair * pos_pair_loss(model.pos_out, b["cpos"], cpad)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if ema is not None:
                d_ema = min(a.ema, (1.0 + step) / (10.0 + step))
                with torch.no_grad():
                    torch._foreach_lerp_(ema, [x.data for x in model.parameters()], 1.0 - d_ema)
            running = running + loss.detach()
            seen += 1
            if step % 500 == 0:
                print(f"  ep {ep} step {step}/{stop_at} loss={float(running)/seen:.5f} lr={sched.get_last_lr()[0]:.2e} {(time.time()-t0)/max(step-start_step,1):.3f}s/st", flush=True)
                running, seen = 0.0, 0
            if step % a.eval_every == 0 or step == stop_at:
                checkpoint(f"ep{ep}")
                running, seen = 0.0, 0
            if step >= stop_at:
                break

    if a.predict_test:
        ckb = torch.load(a.output / "best.pt", weights_only=True, map_location=dev)
        model.load_state_dict(ckb["state"])
        te = MegaSplit(a.root, a.data, "test", a.f32_dir, g16_dir, mmap=False)
        np.save(a.output / "test_scores.npy", predict_hc(model, te, np.arange(len(te)), a.budget * 2, a.workers, a.max_hist))
        if (a.output / "best_qsm.pt").exists():
            ckq = torch.load(a.output / "best_qsm.pt", weights_only=True, map_location=dev)
            model.load_state_dict(ckq["state"])
            np.save(a.output / "test_scores_qsm.npy", predict_hc(model, te, np.arange(len(te)), a.budget * 2, a.workers, a.max_hist))
        print(f"Saved test_scores.npy & test_scores_qsm.npy in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
