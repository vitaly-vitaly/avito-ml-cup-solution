#!/usr/bin/env python3
"""v090 BREAKTHROUGH-I: `RawHist-SD-DCNv3-128K` — Non-Transformer State-Dependent Multi-Temp Soft-Attention +
High-Intent/Repulsion Contrast + Dual In-Feed Whitened (Content-128 & Behav-256) + Category-Contrastive DCNv3!

100% ZERO VAL LABELS! Structurally orthogonal to BOTH `RawHistWhiteCatNet` (Transformer) AND `GodKD-40K/60K` (GBDTs):
  1. Dual In-Feed Category Whitening on BOTH Content-128 (`wc_fc`) AND BehavMetric-256 (`wb_fc`)!
  2. Multi-Temperature Soft-Attention (`T = 0.08, 0.25, 0.70`) over ALL H<=256 events (Full + Same-Cat)!
  3. Explicit State-Dependent Exponential Recency Kernels (`tau = 2.5, 10.0, 40.0`) blended by learned
     `user_stability` gate (Reference Idea #2: stable user -> fast tau, shifting user -> slow tau)!
  4. Explicit High-Intent Attraction (`et in {10,6,5,8}` or `(et=1,es=4)`) vs Passive/Skip Repulsion (`et=9` or `(et=7,es=2)`)!
  5. Category-Relative Contrastive Pooling (`x - cat_mean`, `(x - cat_mean)/cat_std`, `x - cat_max`) ->
     4-Layer Low-Rank DCNv3 Cross-Network + SwiGLU ResNet + TabM(K=8) Head (NO Transformer!).
  6. Sharp-Temp (`T = 0.85`) Within-Cat God-KD + Click + HardNeg (`0.50*KD + 0.50*WC + 0.14*HN`),
     selecting best checkpoint by Late-Weighted Unsupervised LIVE-Orthogonal `0.65*dQl + 0.35*dQ`!
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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
sys.path.insert(0, str(ROOT / "tools/v060"))
sys.path.insert(0, str(ROOT / "tools/v090"))
from train_collab_item2vec_gpu import BehavioralContentEncoder
from train_rawhist_whitecat_128k_gpu import (
    SplitPack,
    _safe_l2,
    eval_zero_shot_on_live,
    predict_split,
    within_cat_kd_loss,
    within_cat_qsm_and_hn_loss,
)


class LowRankDCNLayer(nn.Module):
    """Low-rank CrossNet-v2 layer: x_{l+1} = x_l + x_0 * tanh(U (V^T norm(x_l)) + b)."""

    def __init__(self, d: int, rank: int = 48, drop: float = 0.15):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.v = nn.Linear(d, rank, bias=False)
        self.u = nn.Linear(rank, d, bias=True)
        self.drop = nn.Dropout(drop)
        nn.init.zeros_(self.u.weight)
        nn.init.zeros_(self.u.bias)

    def forward(self, x0: torch.Tensor, xl: torch.Tensor) -> torch.Tensor:
        h = self.u(F.silu(self.v(self.norm(xl))))
        return xl + self.drop(x0 * torch.tanh(h))


class SwiGLUResBlock(nn.Module):
    def __init__(self, d: int, drop: float = 0.15):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.w12 = nn.Linear(d, d * 4)
        self.w3 = nn.Linear(d * 2, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(self.norm(x)).chunk(2, dim=-1)
        return x + self.drop(self.w3(F.silu(a) * b))


class RawHistSDDCNNet(nn.Module):
    def __init__(
        self,
        mu_c: np.ndarray,
        mu_b: np.ndarray,
        behav_enc: BehavioralContentEncoder,
        d_model: int = 192,
        n_dcn_layers: int = 4,
        drop: float = 0.18,
        max_delta: float = 3.0,
        tabm_k: int = 8,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_delta = max_delta
        self.tabm_k = tabm_k

        self.behav_enc = behav_enc
        for p in self.behav_enc.parameters():
            p.requires_grad_(False)
        self.behav_enc.eval()
        self.register_buffer("mu_c", torch.from_numpy(mu_c.astype(np.float32)))
        self.register_buffer("mu_b", torch.from_numpy(mu_b.astype(np.float32)))
        self.n_cats_buf = int(mu_c.shape[0])

        # Learnable event_type & event_source intent weights (strictly positive via softplus!)
        self.et_logw = nn.Embedding(16, 2)  # [global_w, cat_w]
        self.es_logw = nn.Embedding(16, 2)
        nn.init.zeros_(self.et_logw.weight)
        nn.init.zeros_(self.es_logw.weight)

        # State-Dependent 3-Scale Decay Gate (tau=2.5, 10.0, 40.0) for BOTH Global & Same-Cat!
        self.sd_blend = nn.Sequential(
            nn.Linear(6, 32),
            nn.SiLU(),
            nn.Linear(32, 6),  # 3 logits for global + 3 logits for same-cat!
        )

        # Scalar feature summary -> 66 raw scalar features -> +cat_diff & +cat_z = 198 -> project to d_model
        self.n_scalars = 66
        # Dual-space semantic projections (compressed content & behav interactions)
        self.emb_proj_c = nn.Linear(128 * 3, 64)  # [wc_c, wc_fc, sd_proto_c]
        self.emb_proj_b = nn.Linear(256 * 3, 64)  # [wb_c, wb_fc, sd_proto_b]

        d_in = self.n_scalars * 3 + 128  # 198 + 128 = 326
        self.in_proj = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, d_model),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_model, d_model),
        )

        # Category-context blend block (injects category mean & max of hidden state -> zero transformer!)
        self.dcn_layers = nn.ModuleList([LowRankDCNLayer(d_model, rank=48, drop=drop) for _ in range(n_dcn_layers)])
        self.cat_ctx_fuse = nn.Sequential(
            nn.LayerNorm(d_model * 3),
            nn.Linear(d_model * 3, d_model),
            nn.SiLU(),
            nn.Dropout(drop),
        )
        self.res1 = SwiGLUResBlock(d_model, drop=drop)
        self.res2 = SwiGLUResBlock(d_model, drop=drop)

        # TabM(K=8) head
        self.head_norm = nn.LayerNorm(d_model)
        self.tabm_fc = nn.Linear(d_model, d_model)
        self.tabm_dr = nn.Parameter(torch.randn(1, 1, tabm_k, d_model) * 0.08)
        self.tabm_ds = nn.Parameter(torch.randn(1, 1, tabm_k, d_model) * 0.08)
        self.tabm_w = nn.Parameter(torch.randn(1, 1, tabm_k, d_model) * 0.02)

    def train(self, mode: bool = True):
        super().train(mode)
        self.behav_enc.eval()
        return self

    @torch.no_grad()
    def _encode_behav(self, raw_emb: torch.Tensor, cat: torch.Tensor, has_emb: torch.Tensor) -> torch.Tensor:
        B, L, _ = raw_emb.shape
        out = raw_emb.new_zeros((B, L, 256))
        flat_ok = has_emb.reshape(-1)
        if flat_ok.any():
            e_ok = raw_emb.reshape(-1, 128)[flat_ok].float()
            c_ok = cat.reshape(-1)[flat_ok].clamp(0, self.n_cats_buf - 1)
            z = F.normalize(self.behav_enc.encode_pure(e_ok, c_ok), dim=-1)
            out.reshape(-1, 256)[flat_ok] = z.to(out.dtype)
        return out

    def _project_wcat_zero_sum(self, raw_d: torch.Tensor, mask: torch.Tensor, same_cat: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=raw_d.device.type, enabled=False):
            valid_ij = same_cat & mask.unsqueeze(1) & mask.unsqueeze(2)
            vf = valid_ij.float()
            cnt = vf.sum(dim=-1, keepdim=True)
            multi = (cnt >= 1.5).float() * mask.float().unsqueeze(-1)
            mu1 = torch.bmm(vf, raw_d.float()) / cnt.clamp_min(1.0)
            c1 = (raw_d.float() - mu1) * multi
            d0 = self.max_delta * torch.tanh(c1 / self.max_delta)
            mu2 = torch.bmm(vf, d0) / cnt.clamp_min(1.0)
            return ((d0 - mu2) * multi).to(raw_d.dtype)

    def forward(
        self,
        c_emb: torch.Tensor, c_has: torch.Tensor, c_cat: torch.Tensor,
        c_f123: torch.Tensor, c_mask: torch.Tensor,
        h_emb: torch.Tensor, h_has: torch.Tensor, h_cat: torch.Tensor,
        h_et: torch.Tensor, h_es: torch.Tensor, h_mask: torch.Tensor,
        u_emb: torch.Tensor, h_len: torch.Tensor,
    ) -> torch.Tensor:
        B, M, _ = c_emb.shape
        H = h_emb.shape[1]
        dev = c_emb.device
        dtype = c_emb.dtype

        c_cat_c = c_cat.clamp(0, self.n_cats_buf - 1)
        h_cat_c = h_cat.clamp(0, self.n_cats_buf - 1)
        c_has_f = c_has.to(dtype).unsqueeze(-1)
        h_has_f = h_has.to(dtype).unsqueeze(-1)

        # 1. Dual-Space Global-Whitened + In-Feed Category-Whitened Embeddings (BOTH Content-128 AND Behav-256!)
        vb_c = self._encode_behav(c_emb, c_cat_c, c_has)
        vb_h = self._encode_behav(h_emb, h_cat_c, h_has)
        wc_c = _safe_l2(c_emb - self.mu_c[c_cat_c].to(dtype)).to(dtype) * c_has_f
        wc_h = _safe_l2(h_emb - self.mu_c[h_cat_c].to(dtype)).to(dtype) * h_has_f
        wb_c = _safe_l2(vb_c - self.mu_b[c_cat_c].to(dtype)).to(dtype) * c_has_f
        wb_h = _safe_l2(vb_h - self.mu_b[h_cat_c].to(dtype)).to(dtype) * h_has_f

        same_cat = (c_cat_c.unsqueeze(2) == c_cat_c.unsqueeze(1)) & c_mask.unsqueeze(1) & c_mask.unsqueeze(2)
        sc_f = same_cat.float()
        cat_cnt = sc_f.sum(dim=-1, keepdim=True).clamp_min(1.0)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            cat_mu_c = (torch.bmm(sc_f, c_emb.float()) / cat_cnt).to(dtype)
            cat_mu_b = (torch.bmm(sc_f, vb_c.float()) / cat_cnt).to(dtype)
        wc_fc = _safe_l2(c_emb - cat_mu_c).to(dtype) * c_has_f
        wb_fc = _safe_l2(vb_c - cat_mu_b).to(dtype) * c_has_f  # NEW: In-Feed Whitened Behav-256!

        sim_cat_proto_c = (c_emb.float() * _safe_l2(cat_mu_c)).sum(dim=-1) * c_has.float()
        sim_cat_proto_b = (vb_c.float() * _safe_l2(cat_mu_b)).sum(dim=-1) * c_has.float()
        u_f = u_emb.float().unsqueeze(1)
        sim_u_raw = (c_emb.float() * u_f).sum(dim=-1) * c_has.float()
        sim_u_white = (wc_c.float() * _safe_l2(u_f - self.mu_c[c_cat_c].float())).sum(dim=-1) * c_has.float()
        sim_u_fc = (wc_fc.float() * u_f).sum(dim=-1) * c_has.float()

        # 2. User Stability & Recency Indices
        same_cat_mh = (c_cat_c.unsqueeze(2) == h_cat_c.unsqueeze(1)) & h_mask.unsqueeze(1) & c_mask.unsqueeze(2)
        rank_in_cat_mh = (same_cat_mh.long().cumsum(dim=-1) - 1).clamp(0, 255)
        pos_h = torch.arange(H, device=dev, dtype=torch.float32)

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
        pos_masked = torch.where(same_cat_mh, pos_h.view(1, 1, H).expand(B, M, H), torch.full((B, M, H), 256.0, device=dev))
        min_pos_c = pos_masked.min(dim=-1).values
        log_h = torch.log1p(h_len).unsqueeze(1).expand(B, M)
        log_cat_cnt = torch.log1p(cat_cnt.squeeze(-1))
        state_vec = torch.stack([
            stab_glob.expand(B, M), stab_cat, torch.log1p(cat_hcnt),
            torch.log1p(min_pos_c), log_h, log_cat_cnt,
        ], dim=-1)

        # Learned State-Dependent 3-Scale Blend Weights [B, M, 3] for Global & Same-Cat!
        sd_logits = self.sd_blend(state_vec.float())
        w_sd_g = F.softmax(sd_logits[:, :, :3], dim=-1)  # [B, M, 3]
        w_sd_c = F.softmax(sd_logits[:, :, 3:], dim=-1)  # [B, M, 3]

        # 3. Pairwise Candidate x History Similarities (FP16 bmm)
        Sc = torch.bmm(wc_c, wc_h.transpose(1, 2)).float()
        Sb = torch.bmm(wb_c, wb_h.transpose(1, 2)).float()
        Sfc = torch.bmm(wc_fc, wc_h.transpose(1, 2)).float()
        Sfb = torch.bmm(wb_fc, wb_h.transpose(1, 2)).float()
        Sr = torch.bmm(c_emb, h_emb.transpose(1, 2)).float()
        Srb = torch.bmm(vb_c, vb_h.transpose(1, 2)).float()

        valid_mh = h_mask.unsqueeze(1) & h_has.unsqueeze(1) & c_mask.unsqueeze(2) & c_has.unsqueeze(2)
        valid_sc = valid_mh & same_cat_mh

        # Event intent weights & High-Intent vs Passive/Skip masks
        h_et_c = h_et.clamp(0, 15)
        h_es_c = h_es.clamp(0, 15)
        lw_ev = F.softplus(self.et_logw(h_et_c).float() + self.es_logw(h_es_c).float() + 0.5)  # [B, H, 2]
        wg_ev = lw_ev[:, :, 0]  # [B, H]
        wc_ev = lw_ev[:, :, 1]  # [B, H]

        is_hi = ((h_et_c == 10) | (h_et_c == 6) | (h_et_c == 5) | (h_et_c == 8) | ((h_et_c == 1) & (h_es_c == 4)))
        is_lo = ((h_et_c == 9) | ((h_et_c == 7) & (h_es_c == 2)))
        valid_hi = valid_mh & is_hi.unsqueeze(1)
        valid_lo = valid_mh & is_lo.unsqueeze(1)
        valid_hi_sc = valid_sc & is_hi.unsqueeze(1)

        def _w_pool(S: torch.Tensor, W: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
            wm = W * m.float()
            return (S * wm).sum(dim=-1) / wm.sum(dim=-1).clamp_min(1e-5)

        def _temp_attn(S: torch.Tensor, m: torch.Tensor, temp: float) -> torch.Tensor:
            has = m.any(dim=-1)
            att = F.softmax((S / temp).masked_fill(~m, -1e4), dim=-1) * m.float()
            return torch.where(has, (att * S).sum(dim=-1), torch.zeros_like(has, dtype=torch.float32))

        def _mmax(S: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
            has = m.any(dim=-1)
            return torch.where(has, S.masked_fill(~m, -1e4).max(dim=-1).values, torch.zeros_like(has, dtype=torch.float32))

        # 3-scale exponential temporal pools (tau = 2.5, 10, 40) + State-Dependent blended readout!
        taus = (2.5, 10.0, 40.0)
        g_sc_t, g_sb_t, g_sfc_t, g_sfb_t = [], [], [], []
        c_sc_t, c_sb_t, c_sfc_t, c_sfb_t = [], [], [], []
        proto_c_list, proto_b_list = [], []
        for tau in taus:
            kg = (wg_ev * torch.exp(-pos_h.unsqueeze(0) / tau)).unsqueeze(1)  # [B, 1, H]
            g_sc_t.append(_w_pool(Sc, kg, valid_mh))
            g_sb_t.append(_w_pool(Sb, kg, valid_mh))
            g_sfc_t.append(_w_pool(Sfc, kg, valid_mh))
            g_sfb_t.append(_w_pool(Sfb, kg, valid_mh))

            # Build normalized history prototype vectors for direct dot/concat [B, 128] / [B, 256]
            kg_m = (kg.squeeze(1) * (h_mask & h_has).float()).unsqueeze(-1)
            proto_c_list.append(_safe_l2((kg_m * wc_h.float()).sum(dim=1)))
            proto_b_list.append(_safe_l2((kg_m * wb_h.float()).sum(dim=1)))

            kc = wc_ev.unsqueeze(1) * torch.exp(-rank_in_cat_mh.float() / tau)  # [B, M, H]
            c_sc_t.append(_w_pool(Sc, kc, valid_sc))
            c_sb_t.append(_w_pool(Sb, kc, valid_sc))
            c_sfc_t.append(_w_pool(Sfc, kc, valid_sc))
            c_sfb_t.append(_w_pool(Sfb, kc, valid_sc))

        g_sc_sd = sum(w_sd_g[:, :, i] * g_sc_t[i] for i in range(3))
        g_sb_sd = sum(w_sd_g[:, :, i] * g_sb_t[i] for i in range(3))
        g_sfc_sd = sum(w_sd_g[:, :, i] * g_sfc_t[i] for i in range(3))
        g_sfb_sd = sum(w_sd_g[:, :, i] * g_sfb_t[i] for i in range(3))
        c_sc_sd = sum(w_sd_c[:, :, i] * c_sc_t[i] for i in range(3))
        c_sb_sd = sum(w_sd_c[:, :, i] * c_sb_t[i] for i in range(3))
        c_sfc_sd = sum(w_sd_c[:, :, i] * c_sfc_t[i] for i in range(3))
        c_sfb_sd = sum(w_sd_c[:, :, i] * c_sfb_t[i] for i in range(3))

        # State-dependent prototype vectors per candidate [B, M, 128] & [B, M, 256]
        sd_proto_c = sum(w_sd_g[:, :, i:i+1] * proto_c_list[i].unsqueeze(1) for i in range(3))
        sd_proto_b = sum(w_sd_g[:, :, i:i+1] * proto_b_list[i].unsqueeze(1) for i in range(3))

        # Multi-temperature soft attention (T = 0.08, 0.25, 0.70)
        ta_sc_08 = _temp_attn(Sc, valid_mh, 0.08); ta_sc_25 = _temp_attn(Sc, valid_mh, 0.25); ta_sc_70 = _temp_attn(Sc, valid_mh, 0.70)
        ta_sb_08 = _temp_attn(Sb, valid_mh, 0.08); ta_sb_25 = _temp_attn(Sb, valid_mh, 0.25); ta_sb_70 = _temp_attn(Sb, valid_mh, 0.70)
        ta_csc_08 = _temp_attn(Sc, valid_sc, 0.08); ta_csc_25 = _temp_attn(Sc, valid_sc, 0.25)
        ta_csb_08 = _temp_attn(Sb, valid_sc, 0.08); ta_csb_25 = _temp_attn(Sb, valid_sc, 0.25)
        ta_csfc_15 = _temp_attn(Sfc, valid_sc, 0.15); ta_csfb_15 = _temp_attn(Sfb, valid_sc, 0.15)

        # High-Intent Attraction vs Passive/Skip Repulsion!
        hi_sc_max = _mmax(Sc, valid_hi); hi_sb_max = _mmax(Sb, valid_hi)
        hi_sc_att = _temp_attn(Sc, valid_hi, 0.20); hi_sb_att = _temp_attn(Sb, valid_hi, 0.20)
        hi_csc_max = _mmax(Sc, valid_hi_sc); hi_csb_max = _mmax(Sb, valid_hi_sc)
        lo_sc_max = _mmax(Sc, valid_lo); lo_sb_max = _mmax(Sb, valid_lo)
        lo_sc_att = _temp_attn(Sc, valid_lo, 0.25); lo_sb_att = _temp_attn(Sb, valid_lo, 0.25)

        # Raw cosine maxima + Recent-16 vs Older-16..255
        sr_max = _mmax(Sr, valid_mh); srb_max = _mmax(Srb, valid_mh)
        sr_cmax = _mmax(Sr, valid_sc); srb_cmax = _mmax(Srb, valid_sc)
        rec16 = valid_mh & (pos_h.view(1, 1, H) < 16)
        old16 = valid_mh & (pos_h.view(1, 1, H) >= 16)
        sc_r16 = _mmax(Sc, rec16); sc_o16 = _mmax(Sc, old16)
        sb_r16 = _mmax(Sb, rec16); sb_o16 = _mmax(Sb, old16)

        f32 = c_f123.float()
        cat_share = cat_hcnt / h_len.unsqueeze(1).clamp_min(1.0)

        # Assemble 66 rich pure-content scalars [B, M, 66]
        scalars = torch.stack([
            f32[:, :, 0], f32[:, :, 1], f32[:, :, 2],
            sim_u_raw, sim_u_white, sim_u_fc, sim_cat_proto_c, sim_cat_proto_b,
            stab_glob.expand(B, M), stab_cat, torch.log1p(cat_hcnt), torch.log1p(min_pos_c),
            cat_share, log_h, log_cat_cnt, c_has.float(),
            g_sc_t[0], g_sc_t[1], g_sc_t[2], g_sc_sd,
            g_sb_t[0], g_sb_t[1], g_sb_t[2], g_sb_sd,
            g_sfc_sd, g_sfb_sd,
            c_sc_t[0], c_sc_t[1], c_sc_t[2], c_sc_sd,
            c_sb_t[0], c_sb_t[1], c_sb_t[2], c_sb_sd,
            c_sfc_sd, c_sfb_sd,
            ta_sc_08, ta_sc_25, ta_sc_70, ta_sb_08, ta_sb_25, ta_sb_70,
            ta_csc_08, ta_csc_25, ta_csb_08, ta_csb_25, ta_csfc_15, ta_csfb_15,
            hi_sc_max, hi_sb_max, hi_sc_att, hi_sb_att, hi_csc_max, hi_csb_max,
            lo_sc_max, lo_sb_max, lo_sc_att, lo_sb_att,
            hi_sc_att - lo_sc_att, hi_sb_att - lo_sb_att,
            sr_max, srb_max, sr_cmax, srb_cmax,
            sc_r16 - sc_o16, sb_r16 - sb_o16,
        ], dim=-1)  # [B, M, 66]

        # 4. Exact Within-Category Contrastive Features: raw + (x - cat_mean) + z_cat (strict FP32 bmm -> 0 FP16 overflow!)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            s_mu = torch.bmm(sc_f, scalars) / cat_cnt
            s_diff = (scalars - s_mu).clamp(-5.0, 5.0)
            s_var = (torch.bmm(sc_f, s_diff * s_diff) / cat_cnt).clamp_min(1e-4)
            s_z = (s_diff / s_var.sqrt()).clamp(-4.0, 4.0)

        ec = F.silu(self.emb_proj_c(torch.cat([wc_c.float(), wc_fc.float(), sd_proto_c], dim=-1).to(dtype)))
        eb = F.silu(self.emb_proj_b(torch.cat([wb_c.float(), wb_fc.float(), sd_proto_b], dim=-1).to(dtype)))
        x0 = self.in_proj(torch.cat([scalars, s_diff, s_z, ec.float(), eb.float()], dim=-1).to(dtype)) * c_mask.to(dtype).unsqueeze(-1)

        # 5. 4-Layer Low-Rank DCNv3 Cross-Network + Non-Transformer Category Context Pooling + SwiGLU ResNet
        xl = x0
        for layer in self.dcn_layers:
            xl = layer(x0, xl) * c_mask.to(dtype).unsqueeze(-1)

        # Inject category mean & std of DCN representation (strict FP32 bmm -> ZERO FP16 overflow on large M!)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            xl_f = xl.float()
            xl_cmean = torch.bmm(sc_f, xl_f) / cat_cnt
            xl_cdiff = (xl_f - xl_cmean).clamp(-20.0, 20.0)
            xl_cstd = (torch.bmm(sc_f, xl_cdiff * xl_cdiff) / cat_cnt).clamp_min(1e-4).sqrt()
        h = xl + self.cat_ctx_fuse(torch.cat([xl_f, xl_cdiff, xl_cstd], dim=-1).to(dtype)) * c_mask.to(dtype).unsqueeze(-1)
        h = self.res1(h) * c_mask.to(dtype).unsqueeze(-1)
        h = self.res2(h) * c_mask.to(dtype).unsqueeze(-1)

        # 6. TabM(K=8) Head + Exact Differentiable wcat_zero_sum!
        hn = self.head_norm(h).unsqueeze(2)
        ht = hn * (1.0 + self.tabm_dr.to(dtype))
        ht = F.silu(self.tabm_fc(ht)) * (1.0 + self.tabm_ds.to(dtype))
        raw_d = (ht * self.tabm_w.to(dtype)).sum(dim=-1)
        return self._project_wcat_zero_sum(raw_d, c_mask, same_cat)


def run_unit_test():
    print("[UNIT TEST] Running RawHistSDDCNNet CPU unit test...", flush=True)
    torch.manual_seed(42)
    B, M, H = 3, 24, 32
    mu_c = np.random.randn(60, 128).astype(np.float32) * 0.1
    mu_b = np.random.randn(60, 256).astype(np.float32) * 0.1
    behav = BehavioralContentEncoder(d_hid=512, d_out=256, use_id=False)
    net = RawHistSDDCNNet(mu_c, mu_b, behav, d_model=96, n_dcn_layers=3, drop=0.0)
    with torch.no_grad():
        net.tabm_w.normal_(0.0, 0.05)

    c_emb = F.normalize(torch.randn(B, M, 128), dim=-1)
    c_has = torch.ones(B, M, dtype=torch.bool); c_has[0, -1] = False
    c_cat = torch.randint(0, 4, (B, M)); c_cat[0, 0] = 55
    c_f123 = torch.randn(B, M, 3)
    c_mask = torch.ones(B, M, dtype=torch.bool); c_mask[2, 18:] = False
    h_emb = F.normalize(torch.randn(B, H, 128), dim=-1)
    h_has = torch.ones(B, H, dtype=torch.bool)
    h_cat = torch.randint(0, 4, (B, H))
    h_et = torch.randint(0, 12, (B, H))
    h_es = torch.randint(0, 6, (B, H))
    h_mask = torch.ones(B, H, dtype=torch.bool); h_mask[1, :] = False
    u_emb = F.normalize(torch.randn(B, 128), dim=-1)
    h_len = torch.tensor([32.0, 0.0, 32.0])
    c_y = torch.zeros(B, M); c_y[0, 2] = 1.0; c_y[1, 3] = 1.0; c_y[2, 4] = 1.0
    c_base = torch.randn(B, M)

    dk = net(c_emb, c_has, c_cat, c_f123, c_mask, h_emb, h_has, h_cat, h_et, h_es, h_mask, u_emb, h_len)
    assert torch.isfinite(dk).all(), "NaN/Inf in forward!"
    d = dk.mean(dim=-1)
    assert abs(float(d[0, 0])) < 1e-6, f"Singleton != 0: {d[0, 0]}"
    for c in range(4):
        idx = (c_cat[0] == c) & c_mask[0]
        if idx.sum() >= 2:
            assert abs(float(d[0, idx].sum())) < 1e-5, f"wcat_zero_sum failed for cat {c}"
    same_cat = (c_cat.unsqueeze(2) == c_cat.unsqueeze(1)) & c_mask.unsqueeze(1) & c_mask.unsqueeze(2)
    loss = 0.50 * within_cat_kd_loss(d, c_base, c_mask, same_cat, temp=0.85)
    lw, lh = within_cat_qsm_and_hn_loss(d, c_y, c_mask, same_cat)
    loss = loss + 0.50 * lw + 0.14 * lh
    loss.backward()
    n_grad = sum(1 for p in net.parameters() if p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all())
    n_req = sum(1 for p in net.parameters() if p.requires_grad)
    assert n_grad == n_req, f"Grads: {n_grad}/{n_req}"
    assert all(p.grad is None for p in net.behav_enc.parameters())
    print(f"[UNIT TEST PASS] d_shape={tuple(d.shape)} singleton={float(d[0,0]):.2e} loss={float(loss):.4f} grads={n_grad}/{n_req} OK!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit-test", action="store_true")
    ap.add_argument("--pack-dir", type=Path, default=ROOT / "v90/rawhist_128k_pack")
    ap.add_argument("--behav-encoder", type=Path, default=ROOT / "v90/ckpts/behav_pure_encoder.pt")
    ap.add_argument("--val-live", type=Path, default=ROOT / "v90/meta_v5_pack/val_live.npy")
    ap.add_argument("--output", type=Path, default=ROOT / "v90/outputs/rawhist_whitecat_128k/rh_sd_dcn_128k_s777")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-feeds", type=int, default=16)
    ap.add_argument("--lr", type=float, default=7e-4)
    ap.add_argument("--wd", type=float, default=2e-2)
    ap.add_argument("--drop", type=float, default=0.18)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--n-dcn-layers", type=int, default=4)
    ap.add_argument("--kd-temp", type=float, default=0.85)
    ap.add_argument("--kd-w", type=float, default=0.50)
    ap.add_argument("--wc-w", type=float, default=0.50)
    ap.add_argument("--hn-w", type=float, default=0.14)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--eval-every-steps", type=int, default=3500)
    a = ap.parse_args()

    if a.unit_test:
        run_unit_test()
        return

    t0 = time.time()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[RawHist-SD-DCNv3-128K] device={device} seed={a.seed} ep={a.epochs} d={a.d_model} dcn={a.n_dcn_layers} T={a.kd_temp}", flush=True)

    mu_c = np.load(a.pack_dir / "mu_train_c.npy")
    mu_b = np.load(a.pack_dir / "mu_train_b.npy")
    ck = torch.load(a.behav_encoder, map_location="cpu", weights_only=False)
    behav_enc = BehavioralContentEncoder(d_hid=int(ck["d_hid"]), d_out=int(ck["d_out"]), use_id=False)
    behav_enc.load_state_dict(ck["pure_state"], strict=False)
    behav_enc.eval()

    tr_sp = SplitPack("train", ROOT, pack_dir=a.pack_dir)
    va_sp = SplitPack("val", ROOT, base_path=a.val_live)
    te_sp = SplitPack("test", ROOT)

    model = RawHistSDDCNNet(
        mu_c, mu_b, behav_enc, d_model=a.d_model, n_dcn_layers=a.n_dcn_layers,
        drop=a.drop, max_delta=3.0, tabm_k=8,
    ).to(device)
    print(f"[Model] trainable params={sum(p.numel() for p in model.parameters() if p.requires_grad):,}", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=a.wd)
    steps_per_ep = math.ceil(tr_sp.n_feeds / a.batch_feeds)
    total_steps = steps_per_ep * a.epochs
    warmup_steps = min(600, total_steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: float(s + 1) / max(1, warmup_steps) if s < warmup_steps
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup_steps) / max(1, total_steps - warmup_steps))))
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    a.output.mkdir(parents=True, exist_ok=True)
    best_obj = 1e9; best_state = None; best_val_pred = None
    gstep = 0; rng = np.random.default_rng(a.seed)
    m_ord = np.argsort(tr_sp.m, kind="mergesort")
    bucket_sz = a.batch_feeds * 32
    cpu_dev = torch.device("cpu")

    def _to_dev(b_cpu: dict) -> dict:
        return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in b_cpu.items()}

    pool = ThreadPoolExecutor(max_workers=2)
    try:
        for ep in range(1, a.epochs + 1):
            model.train()
            batches = []
            for s0 in range(0, tr_sp.n_feeds, bucket_sz):
                sub = m_ord[s0:s0 + bucket_sz].copy()
                rng.shuffle(sub)
                bs_cur = min(a.batch_feeds, 8) if int(tr_sp.m[sub].max()) > 220 else a.batch_feeds
                for b0 in range(0, len(sub), bs_cur):
                    batches.append(sub[b0:b0 + bs_cur])
            rng.shuffle(batches)

            run_lg = run_lw = run_lh = 0.0; n_log = 0; t_ep = time.time()
            q_futs = [pool.submit(tr_sp.collate_feeds, batches[i], cpu_dev) for i in range(min(4, len(batches)))]
            next_idx = len(q_futs)

            for _ in range(len(batches)):
                b = _to_dev(q_futs.pop(0).result())
                if next_idx < len(batches):
                    q_futs.append(pool.submit(tr_sp.collate_feeds, batches[next_idx], cpu_dev))
                    next_idx += 1
                gstep += 1
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                    dk = model(
                        b["c_emb"], b["c_has"], b["c_cat"], b["c_f123"], b["c_mask"],
                        b["h_emb"], b["h_has"], b["h_cat"], b["h_et"], b["h_es"], b["h_mask"],
                        b["u_emb"], b["h_len"],
                    )
                    same_cat = (b["c_cat"].unsqueeze(2) == b["c_cat"].unsqueeze(1)) & b["c_mask"].unsqueeze(1) & b["c_mask"].unsqueeze(2)
                    teacher_s = b["c_base"].detach()
                    l_kd = 0.0; l_w = 0.0; l_h = 0.0
                    for ki in range(model.tabm_k):
                        sk = dk[:, :, ki]
                        if a.kd_w > 0.0:
                            l_kd = l_kd + within_cat_kd_loss(sk, teacher_s, b["c_mask"], same_cat, temp=a.kd_temp)
                        lwk, lhk = within_cat_qsm_and_hn_loss(sk, b["c_y"], b["c_mask"], same_cat)
                        l_w = l_w + lwk; l_h = l_h + lhk
                    l_kd = l_kd / model.tabm_k if a.kd_w > 0.0 else torch.zeros((), device=device)
                    l_w /= model.tabm_k; l_h /= model.tabm_k
                    loss = a.kd_w * l_kd + a.wc_w * l_w + a.hn_w * l_h

                if not torch.isfinite(loss):
                    opt.zero_grad(set_to_none=True)
                    continue
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt); scaler.update(); sched.step()

                run_lg += float(l_kd.detach()); run_lw += float(l_w.detach()); run_lh += float(l_h.detach()); n_log += 1
                if gstep % 400 == 0:
                    print(f"  [ep={ep} step={gstep:5d}/{total_steps}] lr={sched.get_last_lr()[0]:.2e} "
                          f"lkd={run_lg/n_log:.4f} lwc={run_lw/n_log:.4f} lhn={run_lh/n_log:.4f} ({time.time()-t_ep:.0f}s)", flush=True)
                    run_lg = run_lw = run_lh = 0.0; n_log = 0

                if (gstep % a.eval_every_steps == 0) or (gstep == total_steps):
                    t_ev = time.time()
                    dv = predict_split(model, va_sp, device, batch_feeds=24)
                    res = eval_zero_shot_on_live(dv, va_sp)
                    sel_obj = 0.65 * res["dQl"] + 0.35 * res["dQ"]
                    print(
                        f"  >>> [ZERO-SHOT DCN ep={ep} step={gstep}] std={res['dv_std']:.3f} WCat@1={res['wcat_top1']:.2f}% wz={res['alpha']:.3f} "
                        f"ALL={res['dALL']:+.5f} LA={res['dLA']:+.5f} M50={res['dM50']:+.5f} M160={res['dM160']:+.5f} "
                        f"| dQ={res['dQ']:+.5f} dQl={res['dQl']:+.5f} sel={sel_obj:+.5f} ({time.time()-t_ev:.1f}s)", flush=True
                    )
                    if sel_obj < best_obj:
                        best_obj = sel_obj
                        best_val_pred = dv.copy()
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if not k.startswith("behav_enc.")}
                        np.save(a.output / "val_zeroshot.npy", best_val_pred.astype(np.float32))
                        torch.save(best_state, a.output / "best_state.pt")
                        (a.output / "best_metrics.json").write_text(json.dumps({"step": gstep, "ep": ep, "sel_obj": sel_obj, **res}, indent=2))
                    model.train()
            if ep == a.epochs:
                last_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if not k.startswith("behav_enc.")}
                torch.save(last_sd, a.output / "last_state.pt")
                model.eval()
                dv_last = predict_split(model, va_sp, device, batch_feeds=24)
                dt_last = predict_split(model, te_sp, device, batch_feeds=24)
                np.save(a.output / "val_zeroshot_last.npy", dv_last.astype(np.float32))
                np.save(a.output / "test_zeroshot_last.npy", dt_last.astype(np.float32))
    finally:
        pool.shutdown(wait=False)

    assert best_state is not None and best_val_pred is not None
    cur_sd = model.state_dict(); cur_sd.update(best_state); model.load_state_dict(cur_sd)
    t_te = time.time()
    dt = predict_split(model, te_sp, device, batch_feeds=24)
    np.save(a.output / "val_zeroshot.npy", best_val_pred.astype(np.float32))
    np.save(a.output / "test_zeroshot.npy", dt.astype(np.float32))
    print(f"\n[DONE RawHist-SD-DCNv3-128K in {time.time()-t0:.1f}s] best_sel={best_obj:+.5f} | test={dt.shape} ({time.time()-t_te:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
