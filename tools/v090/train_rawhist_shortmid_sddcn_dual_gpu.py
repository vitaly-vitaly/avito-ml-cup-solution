#!/usr/bin/env python3
"""v090 BREAKTHROUGH-T: `RawHist-ShortMid-SD-DCNv3-Dual` — 100% NON-TRANSFORMER Architectural Twin
for BOTH Short/Mid/Long Within-Cat (`C1`) AND 256-Hist Neural Episode-Return `CatPrior` (`C9`)!

Zero Val Labels, Zero Teacher KD! Combines:
  1. `RawHistSDDCNNet` trunk: State-Dependent 3-Scale Exponential Decay (`tau=2.5, 10, 40`), Multi-Temp SoftAttn
     (`T=0.08, 0.25, 0.70`), High-Intent Attraction vs Skip Repulsion, Dual In-Feed Category Whitening (Content-128 &
     Behav-256), 4-Layer Low-Rank DCNv3 + SwiGLU ResNet + TabM(K=8) Head!
  2. Test-matched `rawhist_shortmid_150k_pack` (150K pure-random feeds in exact test length proportions)
     with exact 2D exposure deconfounding (`off_2d`) and exact equal per-feed loss weighting (`B_cur / 16.0`)!
  3. Dual strictly orthogonal heads with INDEPENDENT best-checkpoint selection (`best_wc` by `wc_dQ`, `best_cp` by `cp_dQ`):
     - Head 1 (`delta_wcat`): strictly `wcat_zero_sum` within `(feed, cat)` (`0` on singletons)
     - Head 2 (`delta_cat`):  strictly constant inside `(feed, cat)` + `feed_zero_sum` Episode-Return `CatPrior`!
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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
sys.path.insert(0, str(ROOT / "tools/v090"))

from train_collab_item2vec_gpu import BehavioralContentEncoder
from tools.v090.train_rawhist_sd_dcn_128k_gpu import RawHistSDDCNNet
from tools.v090.train_rawhist_shortmid_dual_gpu import (
    RawHistShortMidDualNet,
    ShortMidPack,
    deconf_category_qsm_loss,
    deconf_within_cat_qsm_and_hn_loss,
    eval_dual_zero_shot,
    predict_split_dual,
)
from tools.v090.train_rawhist_whitecat_128k_gpu import _safe_l2


class RawHistShortMidSDDCNDualNet(RawHistSDDCNNet):
    """Non-Transformer SD-DCNv3 Dual-Head 256-History Neural Expert (`delta_wcat` + `delta_cat`)."""

    def __init__(
        self,
        mu_c: np.ndarray,
        mu_b: np.ndarray,
        behav_enc: BehavioralContentEncoder,
        d_model: int = 192,
        n_dcn_layers: int = 4,
        drop: float = 0.20,
        max_delta: float = 3.0,
        tabm_k: int = 8,
    ):
        super().__init__(
            mu_c=mu_c, mu_b=mu_b, behav_enc=behav_enc,
            d_model=d_model, n_dcn_layers=n_dcn_layers, drop=drop,
            max_delta=max_delta, tabm_k=tabm_k,
        )
        d_ep = 14
        d_cat_in = d_model * 2 + self.n_scalars * 2 + d_ep
        self.cat_proj = nn.Sequential(
            nn.LayerNorm(d_cat_in),
            nn.Linear(d_cat_in, d_model),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_model, d_model),
        )
        self.cat_ctx_mlp = nn.Sequential(
            nn.LayerNorm(d_model * 3),
            nn.Linear(d_model * 3, d_model * 2),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
        )
        self.cat_out = nn.Linear(d_model, 1)
        nn.init.zeros_(self.cat_out.weight)
        nn.init.zeros_(self.cat_out.bias)

    def _compute_episode_feats(self, same_cat_mh, h_cat_c, h_et, h_mask, c_mask, cat_cnt, h_len):
        return RawHistShortMidDualNet._compute_episode_feats(
            self, same_cat_mh, h_cat_c, h_et, h_mask, c_mask, cat_cnt, h_len
        )

    def forward_dual(
        self,
        c_emb: torch.Tensor, c_has: torch.Tensor, c_cat: torch.Tensor,
        c_f123: torch.Tensor, c_mask: torch.Tensor,
        h_emb: torch.Tensor, h_has: torch.Tensor, h_cat: torch.Tensor,
        h_et: torch.Tensor, h_es: torch.Tensor, h_mask: torch.Tensor,
        u_emb: torch.Tensor, h_len: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, M, _ = c_emb.shape
        H = h_emb.shape[1]
        dev = c_emb.device
        dtype = c_emb.dtype

        c_cat_c = c_cat.clamp(0, self.n_cats_buf - 1)
        h_cat_c = h_cat.clamp(0, self.n_cats_buf - 1)
        c_has_f = c_has.to(dtype).unsqueeze(-1)
        h_has_f = h_has.to(dtype).unsqueeze(-1)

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
        wb_fc = _safe_l2(vb_c - cat_mu_b).to(dtype) * c_has_f

        sim_cat_proto_c = (c_emb.float() * _safe_l2(cat_mu_c)).sum(dim=-1) * c_has.float()
        sim_cat_proto_b = (vb_c.float() * _safe_l2(cat_mu_b)).sum(dim=-1) * c_has.float()
        u_f = u_emb.float().unsqueeze(1)
        sim_u_raw = (c_emb.float() * u_f).sum(dim=-1) * c_has.float()
        sim_u_white = (wc_c.float() * _safe_l2(u_f - self.mu_c[c_cat_c].float())).sum(dim=-1) * c_has.float()
        sim_u_fc = (wc_fc.float() * u_f).sum(dim=-1) * c_has.float()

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

        sd_logits = self.sd_blend(state_vec.float())
        w_sd_g = F.softmax(sd_logits[:, :, :3], dim=-1)
        w_sd_c = F.softmax(sd_logits[:, :, 3:], dim=-1)

        Sc = torch.bmm(wc_c, wc_h.transpose(1, 2)).float()
        Sb = torch.bmm(wb_c, wb_h.transpose(1, 2)).float()
        Sfc = torch.bmm(wc_fc, wc_h.transpose(1, 2)).float()
        Sfb = torch.bmm(wb_fc, wb_h.transpose(1, 2)).float()
        Sr = torch.bmm(c_emb, h_emb.transpose(1, 2)).float()
        Srb = torch.bmm(vb_c, vb_h.transpose(1, 2)).float()

        valid_mh = h_mask.unsqueeze(1) & h_has.unsqueeze(1) & c_mask.unsqueeze(2) & c_has.unsqueeze(2)
        valid_sc = valid_mh & same_cat_mh

        h_et_c = h_et.clamp(0, 15)
        h_es_c = h_es.clamp(0, 15)
        lw_ev = F.softplus(self.et_logw(h_et_c).float() + self.es_logw(h_es_c).float() + 0.5)
        wg_ev = lw_ev[:, :, 0]
        wc_ev = lw_ev[:, :, 1]

        is_hi = ((h_et_c == 10) | (h_et_c == 6) | (h_et_c == 5) | (h_et_c == 8) | ((h_et_c == 1) & (h_es_c == 4)))
        is_lo = ((h_et_c == 9) | ((h_et_c == 7) & (h_es_c == 2)))
        valid_hi = valid_mh & is_hi.unsqueeze(1)
        valid_lo = valid_mh & is_lo.unsqueeze(1)
        valid_hi_sc = valid_sc & is_hi.unsqueeze(1)

        def _w_pool(S, W, m):
            wm = W * m.float()
            return (S * wm).sum(dim=-1) / wm.sum(dim=-1).clamp_min(1e-5)

        def _temp_attn(S, m, temp):
            has = m.any(dim=-1)
            att = F.softmax((S / temp).masked_fill(~m, -1e4), dim=-1) * m.float()
            return torch.where(has, (att * S).sum(dim=-1), torch.zeros_like(has, dtype=torch.float32))

        def _mmax(S, m):
            has = m.any(dim=-1)
            return torch.where(has, S.masked_fill(~m, -1e4).max(dim=-1).values, torch.zeros_like(has, dtype=torch.float32))

        taus = (2.5, 10.0, 40.0)
        g_sc_t, g_sb_t, g_sfc_t, g_sfb_t = [], [], [], []
        c_sc_t, c_sb_t, c_sfc_t, c_sfb_t = [], [], [], []
        proto_c_list, proto_b_list = [], []
        for tau in taus:
            kg = (wg_ev * torch.exp(-pos_h.unsqueeze(0) / tau)).unsqueeze(1)
            g_sc_t.append(_w_pool(Sc, kg, valid_mh))
            g_sb_t.append(_w_pool(Sb, kg, valid_mh))
            g_sfc_t.append(_w_pool(Sfc, kg, valid_mh))
            g_sfb_t.append(_w_pool(Sfb, kg, valid_mh))

            kg_m = (kg.squeeze(1) * (h_mask & h_has).float()).unsqueeze(-1)
            proto_c_list.append(_safe_l2((kg_m * wc_h.float()).sum(dim=1)))
            proto_b_list.append(_safe_l2((kg_m * wb_h.float()).sum(dim=1)))

            kc = wc_ev.unsqueeze(1) * torch.exp(-rank_in_cat_mh.float() / tau)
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

        sd_proto_c = sum(w_sd_g[:, :, i:i+1] * proto_c_list[i].unsqueeze(1) for i in range(3))
        sd_proto_b = sum(w_sd_g[:, :, i:i+1] * proto_b_list[i].unsqueeze(1) for i in range(3))

        ta_sc_08 = _temp_attn(Sc, valid_mh, 0.08); ta_sc_25 = _temp_attn(Sc, valid_mh, 0.25); ta_sc_70 = _temp_attn(Sc, valid_mh, 0.70)
        ta_sb_08 = _temp_attn(Sb, valid_mh, 0.08); ta_sb_25 = _temp_attn(Sb, valid_mh, 0.25); ta_sb_70 = _temp_attn(Sb, valid_mh, 0.70)
        ta_csc_08 = _temp_attn(Sc, valid_sc, 0.08); ta_csc_25 = _temp_attn(Sc, valid_sc, 0.25)
        ta_csb_08 = _temp_attn(Sb, valid_sc, 0.08); ta_csb_25 = _temp_attn(Sb, valid_sc, 0.25)
        ta_csfc_15 = _temp_attn(Sfc, valid_sc, 0.15); ta_csfb_15 = _temp_attn(Sfb, valid_sc, 0.15)

        hi_sc_max = _mmax(Sc, valid_hi); hi_sb_max = _mmax(Sb, valid_hi)
        hi_sc_att = _temp_attn(Sc, valid_hi, 0.20); hi_sb_att = _temp_attn(Sb, valid_hi, 0.20)
        hi_csc_max = _mmax(Sc, valid_hi_sc); hi_csb_max = _mmax(Sb, valid_hi_sc)
        lo_sc_max = _mmax(Sc, valid_lo); lo_sb_max = _mmax(Sb, valid_lo)
        lo_sc_att = _temp_attn(Sc, valid_lo, 0.25); lo_sb_att = _temp_attn(Sb, valid_lo, 0.25)

        sr_max = _mmax(Sr, valid_mh); srb_max = _mmax(Srb, valid_mh)
        sr_cmax = _mmax(Sr, valid_sc); srb_cmax = _mmax(Srb, valid_sc)
        rec16 = valid_mh & (pos_h.view(1, 1, H) < 16)
        old16 = valid_mh & (pos_h.view(1, 1, H) >= 16)
        sc_r16 = _mmax(Sc, rec16); sc_o16 = _mmax(Sc, old16)
        sb_r16 = _mmax(Sb, rec16); sb_o16 = _mmax(Sb, old16)

        f32 = c_f123.float()
        cat_share = cat_hcnt / h_len.unsqueeze(1).clamp_min(1.0)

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
        ], dim=-1)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            s_mu = torch.bmm(sc_f, scalars) / cat_cnt
            s_diff = (scalars - s_mu).clamp(-5.0, 5.0)
            s_var = (torch.bmm(sc_f, s_diff * s_diff) / cat_cnt).clamp_min(1e-4)
            s_z = (s_diff / s_var.sqrt()).clamp(-4.0, 4.0)

        ec = F.silu(self.emb_proj_c(torch.cat([wc_c.float(), wc_fc.float(), sd_proto_c], dim=-1).to(dtype)))
        eb = F.silu(self.emb_proj_b(torch.cat([wb_c.float(), wb_fc.float(), sd_proto_b], dim=-1).to(dtype)))
        x0 = self.in_proj(torch.cat([scalars, s_diff, s_z, ec.float(), eb.float()], dim=-1).to(dtype)) * c_mask.to(dtype).unsqueeze(-1)

        xl = x0
        for layer in self.dcn_layers:
            xl = layer(x0, xl) * c_mask.to(dtype).unsqueeze(-1)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            xl_f = xl.float()
            xl_cmean = torch.bmm(sc_f, xl_f) / cat_cnt
            xl_cdiff = (xl_f - xl_cmean).clamp(-20.0, 20.0)
            xl_cstd = (torch.bmm(sc_f, xl_cdiff * xl_cdiff) / cat_cnt).clamp_min(1e-4).sqrt()
        h = xl + self.cat_ctx_fuse(torch.cat([xl_f, xl_cdiff, xl_cstd], dim=-1).to(dtype)) * c_mask.to(dtype).unsqueeze(-1)
        h = self.res1(h) * c_mask.to(dtype).unsqueeze(-1)
        h = self.res2(h) * c_mask.to(dtype).unsqueeze(-1)

        # Head 1: TabM(K=8) Within-Category Reranker (strictly wcat_zero_sum!)
        hn = self.head_norm(h).unsqueeze(2)
        ht = hn * (1.0 + self.tabm_dr.to(dtype))
        ht = F.silu(self.tabm_fc(ht)) * (1.0 + self.tabm_ds.to(dtype))
        raw_d = (ht * self.tabm_w.to(dtype)).sum(dim=-1)
        delta_wcat = self._project_wcat_zero_sum(raw_d, c_mask, same_cat)

        # Head 2: Strictly Constant-in-(feed,cat) Episode-Return Neural CatPrior (O(B*M*D) scatter_reduce, ZERO M^2*D OOM!)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            ep14 = self._compute_episode_feats(same_cat_mh, h_cat_c, h_et, h_mask, c_mask, cat_cnt, h_len)
            hf = h.float()
            h_cmean = torch.bmm(sc_f, hf) / cat_cnt
            # O(B*M*D) exact category-wise max via scatter_reduce over [B, n_cats, D]!
            nc = self.n_cats_buf
            idx_h = c_cat_c.unsqueeze(-1).expand(-1, -1, hf.size(-1))
            buf_h = torch.full((B, nc, hf.size(-1)), -1e4, device=dev, dtype=torch.float32)
            buf_h.scatter_reduce_(1, idx_h, torch.where(c_mask.unsqueeze(-1), hf, torch.full_like(hf, -1e4)), reduce="amax", include_self=True)
            h_cmax = torch.gather(buf_h, 1, idx_h) * c_mask.float().unsqueeze(-1)

            idx_s = c_cat_c.unsqueeze(-1).expand(-1, -1, scalars.size(-1))
            buf_s = torch.full((B, nc, scalars.size(-1)), -1e4, device=dev, dtype=torch.float32)
            buf_s.scatter_reduce_(1, idx_s, torch.where(c_mask.unsqueeze(-1), scalars, torch.full_like(scalars, -1e4)), reduce="amax", include_self=True)
            sc_cmax = torch.gather(buf_s, 1, idx_s) * c_mask.float().unsqueeze(-1)

            ep_cmean = torch.bmm(sc_f, ep14) / cat_cnt
            cat_in = torch.cat([h_cmean, h_cmax, s_mu, sc_cmax, ep_cmean], dim=-1)

        cz = self.cat_proj(cat_in.to(dtype)) * c_mask.to(dtype).unsqueeze(-1)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            czf = cz.float()
            # Deduplicated feed mean & max over unique categories (weight 1/cat_cnt per row!)
            u_w = c_mask.float() / cat_cnt.squeeze(-1)  # [B, M]
            u_den = u_w.sum(dim=-1, keepdim=True).clamp_min(1.0)
            f_mu = ((czf * u_w.unsqueeze(-1)).sum(dim=1, keepdim=True) / u_den.unsqueeze(-1)).expand_as(czf)
            f_mx = czf.masked_fill(~c_mask.unsqueeze(-1), -1e4).max(dim=1, keepdim=True).values.expand_as(czf)
            f_mx = torch.where(c_mask.unsqueeze(-1), f_mx, torch.zeros_like(f_mx))
            cat_ctx = torch.cat([czf, czf - f_mu, czf - f_mx], dim=-1)

        raw_cp = self.cat_out(self.cat_ctx_mlp(cat_ctx.to(dtype))).squeeze(-1)  # [B, M]
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            # Enforce exact constancy within (feed, cat) + bounded tanh + exact feed_zero_sum!
            cp_c = torch.bmm(sc_f, raw_cp.float().unsqueeze(-1)).squeeze(-1) / cat_cnt.squeeze(-1)
            cp_c = self.max_delta * torch.tanh(cp_c / self.max_delta) * c_mask.float()
            f_cnt = c_mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
            cp_mu = (cp_c * c_mask.float()).sum(dim=-1, keepdim=True) / f_cnt
            delta_cat = ((cp_c - cp_mu) * c_mask.float()).to(dtype)

        return delta_wcat, delta_cat


def run_unit_test():
    print("[UNIT TEST] Running RawHistShortMidSDDCNDualNet CPU unit test...", flush=True)
    torch.manual_seed(42)
    B, M, H = 3, 24, 32
    mu_c = np.random.randn(60, 128).astype(np.float32) * 0.1
    mu_b = np.random.randn(60, 256).astype(np.float32) * 0.1
    behav = BehavioralContentEncoder(d_hid=512, d_out=256, use_id=False)
    net = RawHistShortMidSDDCNDualNet(mu_c, mu_b, behav, d_model=96, n_dcn_layers=3, drop=0.0)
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
    h_et = torch.randint(0, 12, (B, H))
    h_es = torch.randint(0, 6, (B, H))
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
    for b in range(B):
        mb = c_mask[b]
        assert abs(float(dc[b, mb].sum())) < 1e-4, f"dc feed_zero_sum violated: {dc[b, mb].sum()}"
        for c in torch.unique(c_cat[b, mb]):
            vals = dc[b, mb & (c_cat[b] == c)]
            assert float(vals.max() - vals.min()) < 1e-5, f"dc not constant inside cat {c}: {vals}"

    same_cat = (c_cat.unsqueeze(2) == c_cat.unsqueeze(1)) & c_mask.unsqueeze(1) & c_mask.unsqueeze(2)
    l_wc, l_hn = deconf_within_cat_qsm_and_hn_loss(d, off_2d, c_y, c_mask, same_cat, feed_w)
    l_cp = deconf_category_qsm_loss(dc, off_2d, c_y, c_mask, same_cat, feed_w, torch.tensor([True, False, True]))
    loss = l_wc + 0.25 * l_hn + 0.55 * l_cp
    loss.backward()
    n_grad = sum(1 for p in net.parameters() if p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all())
    n_req = sum(1 for p in net.parameters() if p.requires_grad)
    assert n_grad == n_req, f"Missing/NaN grads: {n_grad}/{n_req}"
    print(f"[UNIT TEST PASS] SD-DCNv3-Dual dw={tuple(dw.shape)} dc={tuple(dc.shape)} l_wc={float(l_wc):.4f} l_cp={float(l_cp):.4f} grads={n_grad}/{n_req} OK!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit-test", action="store_true")
    ap.add_argument("--pack-dir", type=Path, default=ROOT / "runs/v090/rawhist_shortmid_150k_pack")
    ap.add_argument("--behav-encoder", type=Path, default=ROOT / "v90/ckpts/behav_pure_encoder.pt")
    ap.add_argument("--val-live", type=Path, default=ROOT / "v90/meta_v5_pack/val_live.npy")
    ap.add_argument("--output", type=Path, default=ROOT / "v90/outputs/rawhist_shortmid_150k/rh_sm_150k_sddcn_d192_s303")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--ref-bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=6.0e-4)
    ap.add_argument("--wd", type=float, default=2.5e-2)
    ap.add_argument("--drop", type=float, default=0.20)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--n-dcn-layers", type=int, default=4)
    ap.add_argument("--hn-w", type=float, default=0.25)
    ap.add_argument("--cat-w", type=float, default=0.55)
    ap.add_argument("--return-boost", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=303)
    ap.add_argument("--eval-every-steps", type=int, default=2500)
    a = ap.parse_args()

    if a.unit_test:
        run_unit_test()
        return

    t0 = time.time()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[RawHist-ShortMid-SD-DCNv3-Dual] device={device} seed={a.seed} ep={a.epochs} d={a.d_model} L={a.n_dcn_layers} cat_w={a.cat_w}", flush=True)

    mu_c = np.load(a.pack_dir / "mu_train_c.npy")
    mu_b = np.load(a.pack_dir / "mu_train_b.npy")
    ck = torch.load(a.behav_encoder, map_location="cpu", weights_only=False)
    behav_enc = BehavioralContentEncoder(d_hid=int(ck["d_hid"]), d_out=int(ck["d_out"]), use_id=False)
    behav_enc.load_state_dict(ck["pure_state"], strict=False)
    behav_enc.eval()

    tr_sp = ShortMidPack("train", ROOT, pack_dir=a.pack_dir)
    va_sp = ShortMidPack("val", ROOT, base_path=a.val_live)
    te_sp = ShortMidPack("test", ROOT)

    model = RawHistShortMidSDDCNDualNet(
        mu_c, mu_b, behav_enc, d_model=a.d_model, n_dcn_layers=a.n_dcn_layers, drop=a.drop, max_delta=3.0, tabm_k=8,
    ).to(device)
    print(f"[Model] trainable params={sum(p.numel() for p in model.parameters() if p.requires_grad):,}", flush=True)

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
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: (float(st + 1) / max(1, warmup_steps)) if st < warmup_steps else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (st - warmup_steps) / max(1, total_steps - warmup_steps))))),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    a.output.mkdir(parents=True, exist_ok=True)
    best_wc_score = 1e9; best_wc_state = None; best_wc_val = None
    best_acc_score = 1e9; best_acc_state = None; best_acc_val = None
    best_cp_score = 1e9; best_cp_state = None; best_cp_val = None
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
                    H_cur = b["h_mask"].size(1)
                    pos_h = torch.arange(H_cur, device=device).view(1, 1, H_cur)
                    sc_mh = (b["c_cat"].unsqueeze(2) == b["h_cat"].unsqueeze(1)) & b["h_mask"].unsqueeze(1) & b["c_mask"].unsqueeze(2)
                    in_r5 = (sc_mh & (pos_h < 5)).any(dim=-1)
                    in_deep = (sc_mh & (pos_h >= 5)).any(dim=-1)
                    pos_m = (b["c_y"] > 0.5) & b["c_mask"]
                    is_ret_f = (~(pos_m & in_r5).any(dim=-1)) & (pos_m & in_deep).any(dim=-1)

                    l_wc = 0.0; l_hn = 0.0
                    K_t = dw.size(-1)
                    for ki in range(K_t):
                        lw_k, lh_k = deconf_within_cat_qsm_and_hn_loss(dw[:, :, ki], b["off_2d"], b["c_y"], b["c_mask"], same_cat, b["feed_w"])
                        l_wc = l_wc + lw_k / K_t
                        l_hn = l_hn + lh_k / K_t
                    l_cp = deconf_category_qsm_loss(dc, b["off_2d"], b["c_y"], b["c_mask"], same_cat, b["feed_w"], is_ret_f, return_boost=a.return_boost)
                    loss = (float(B_cur) / float(a.ref_bs)) * (l_wc + a.hn_w * l_hn + a.cat_w * l_cp)

                if torch.isfinite(loss):
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()
                sched.step()

                run_wc += float(l_wc.detach()); run_hn += float(l_hn.detach()); run_cp += float(l_cp.detach()); n_log += 1
                if gstep % 400 == 0:
                    print(f"  [ep={ep} step={gstep:5d}/{total_steps}] lr={sched.get_last_lr()[0]:.2e} lwc={run_wc/n_log:.4f} lhn={run_hn/n_log:.4f} lcp={run_cp/n_log:.4f} ({time.time()-t0:.0f}s)", flush=True)
                    run_wc = run_hn = run_cp = 0.0; n_log = 0

                if (gstep % a.eval_every_steps == 0) or (bi_idx == len(batches) - 1):
                    vwc, vcp = predict_split_dual(model, va_sp, device)
                    ev = eval_dual_zero_shot(vwc, vcp, va_sp)
                    print(
                        f"  >> [VAL ep={ep} step={gstep}] WC: acc={ev['wc_acc']:.2f}% ALL={ev['wc_dALL']:+.5f} LA={ev['wc_dLA']:+.5f} "
                        f"M<50={ev['wc_dM50']:+.5f} M50-99={ev['wc_dM50_99']:+.5f} M160={ev['wc_dM160']:+.5f} dQ={ev['wc_dQ']:+.5f} dQl={ev['wc_dQl']:+.5f} | "
                        f"CP: winALL={ev['cp_win_all']:.2f}% winLA={ev['cp_win_late']:.2f}% ALL={ev['cp_dALL']:+.5f} M<50={ev['cp_dM50']:+.5f} dQ={ev['cp_dQ']:+.5f}",
                        flush=True,
                    )
                    # Save BOTH best LIVE-orth QSM (`best`, exact rh_278k_sddcn FWD=+56bps winner!) AND best wc_acc (`_acc`)!
                    if ev["wc_dQ"] < best_wc_score:
                        best_wc_score = ev["wc_dQ"]
                        best_wc_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        best_wc_val = vwc.copy()
                        np.save(a.output / "val_zeroshot.npy", best_wc_val)
                    if -ev["wc_acc"] < best_acc_score:
                        best_acc_score = -ev["wc_acc"]
                        best_acc_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        best_acc_val = vwc.copy()
                        np.save(a.output / "val_zeroshot_acc.npy", best_acc_val)
                    if ev["cp_dQ"] < best_cp_score:
                        best_cp_score = ev["cp_dQ"]
                        best_cp_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        best_cp_val = vcp.copy()
                        np.save(a.output / "val_catprior.npy", best_cp_val)
                    model.train()
    finally:
        pool.shutdown(wait=False)

    vwc_l, vcp_l = predict_split_dual(model, va_sp, device)
    twc_l, tcp_l = predict_split_dual(model, te_sp, device)
    np.save(a.output / "val_zeroshot_last.npy", vwc_l)
    np.save(a.output / "test_zeroshot_last.npy", twc_l)
    np.save(a.output / "val_catprior_last.npy", vcp_l)
    np.save(a.output / "test_catprior_last.npy", tcp_l)
    last_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if not k.startswith("behav_enc.")}
    torch.save({"state_dict": last_sd, "args": vars(a)}, a.output / "last_ckpt.pt")

    if best_wc_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_wc_state.items()})
        twc_b, _ = predict_split_dual(model, te_sp, device)
        np.save(a.output / "val_zeroshot.npy", best_wc_val)
        np.save(a.output / "test_zeroshot.npy", twc_b)
        best_sd = {k: v for k, v in best_wc_state.items() if not k.startswith("behav_enc.")}
        torch.save({"state_dict": best_sd, "args": vars(a)}, a.output / "best_ckpt.pt")
    if best_acc_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_acc_state.items()})
        twc_a, _ = predict_split_dual(model, te_sp, device)
        np.save(a.output / "val_zeroshot_acc.npy", best_acc_val)
        np.save(a.output / "test_zeroshot_acc.npy", twc_a)
    if best_cp_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_cp_state.items()})
        _, tcp_b = predict_split_dual(model, te_sp, device)
        np.save(a.output / "val_catprior.npy", best_cp_val)
        np.save(a.output / "test_catprior.npy", tcp_b)
    print(f"[DONE RawHist-ShortMid-SD-DCNv3-Dual in {(time.time()-t0)/60:.1f}m] -> {a.output}", flush=True)


if __name__ == "__main__":
    main()
