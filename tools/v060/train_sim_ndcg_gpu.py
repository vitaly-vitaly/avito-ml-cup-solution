#!/usr/bin/env python3
"""Gen-9 Family 3: SIM-NDCG (Target-Candidate Dual-GSU Attention + Direct NeuralNDCG/QSM Hybrid + b_exam).

Orthogonal to BOTH NextItem-v2 (global history causal Transformer) AND DCNTabM-v2 (attention-free DCN):
  1. Dual-GSU (General Search Unit) per-candidate history search:
     - Hard-GSU: Target-Candidate attention restricted strictly to SAME-CATEGORY history events
       (models exact intra-category taste trajectory: price/brand/condition evolution!).
     - Soft-GSU: Target-Candidate attention over TOP-16 cosine-nearest history events (cross-cat!).
  2. Lightweight Bilinear FiLM Conditioning + 2-layer SwiGLU Set-Residual + K=8 TabM head.
  3. Direct differentiable SoftNDCG/Lambda-Weighted Listwise + QSM Hybrid Loss on ALL 3.15M train feeds
     with exact Frozen 1-D `alpha * b_exam[rank]` strictly on hard-click losses!
"""
from __future__ import annotations

import argparse
import copy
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pretrain_584m_rope import RoPECausalHistoryFoundation, _safe_unit
from nextitem_v2_gpu import compute_compact_rank
from mmap_fast_split import MmapFastSplit

from avito.dcn_tabm_ranker import compute_ultra_dense_block, dcn_view_n_dense
from avito.megaranker import KNOT_MULT
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_opt import WSDSchedule, build_muon_adamw, set_lr
from avito.muon_tabr_ranker import (
    EMBEDDING_DIM,
    N_CATEGORIES,
    PADDING_LOGIT,
    RAND_DOM,
    VAL_DOM,
    ExplorationStream,
    FastSplit,
    _history_centroids,
    _pct_rank,
    compute_dense_stats,
    equal_feed_listwise_loss,
    full_precision,
    plan_bucket_batches,
    predict_split,
    prod_order_aux_loss,
)
from avito.nextitem_ranker import _safe_zscore


class DualGSUTargetAttention(nn.Module):
    """Per-candidate Target Attention over (a) Same-Category Hard-GSU and (b) Top-16 Cosine Soft-GSU."""
    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.10):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.hist_enc = nn.Sequential(
            nn.Linear(EMBEDDING_DIM + 32 + 16 + 16 + 4, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.h_cat = nn.Embedding(N_CATEGORIES, 32)
        self.h_et = nn.Embedding(16, 16)
        self.h_es = nn.Embedding(16, 16)

        # Separate Q/K/V projections for Hard (same-cat) and Soft (top-cos) target attention
        self.q_hard = nn.Linear(d_model, d_model, bias=False)
        self.k_hard = nn.Linear(d_model, d_model, bias=False)
        self.v_hard = nn.Linear(d_model, d_model, bias=False)

        self.q_soft = nn.Linear(d_model, d_model, bias=False)
        self.k_soft = nn.Linear(d_model, d_model, bias=False)
        self.v_soft = nn.Linear(d_model, d_model, bias=False)

        self.cos_bias_h = nn.Parameter(torch.full((n_heads,), 2.0))
        self.cos_bias_s = nn.Parameter(torch.full((n_heads,), 4.0))
        self.fuse = nn.Sequential(
            nn.LayerNorm(d_model * 2 + 4),
            nn.Linear(d_model * 2 + 4, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def _target_attn(self, q_lin, k_lin, v_lin, cos_b, tok: Tensor, h_tok: Tensor,
                     cos_h: Tensor, allowed: Tensor) -> tuple[Tensor, Tensor]:
        # tok: [B, M, D], h_tok: [B, K, D], cos_h: [B, M, K], allowed: [B, M, K] bool
        B, M, D = tok.shape
        K = h_tok.shape[1]
        if K == 0:
            return torch.zeros_like(tok), torch.zeros((B, M, 1), device=tok.device, dtype=tok.dtype)
        q = q_lin(tok).view(B, M, self.n_heads, self.d_head).transpose(1, 2)    # [B, H, M, dh]
        k = k_lin(h_tok).view(B, K, self.n_heads, self.d_head).transpose(1, 2)  # [B, H, K, dh]
        v = v_lin(h_tok).view(B, K, self.n_heads, self.d_head).transpose(1, 2)  # [B, H, K, dh]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)  # [B, H, M, K]
        scores = scores + cos_b.view(1, self.n_heads, 1, 1) * cos_h[:, None, :, :]
        has_any = allowed.any(dim=-1, keepdim=True)  # [B, M, 1]
        # Avoid all-masked NaN by keeping slot 0 unmasked for empty rows then zeroing output
        safe_allow = allowed.clone()
        safe_allow[:, :, 0] |= (~has_any.squeeze(-1))
        scores = scores.masked_fill(~safe_allow[:, None, :, :], -1e4)
        attn = F.softmax(scores.float(), dim=-1).to(tok.dtype)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, M, D)
        out = out * has_any.to(tok.dtype)
        return out, has_any.to(tok.dtype)

    def forward(self, tok: Tensor, batch: dict[str, Tensor], cos_h: Tensor) -> Tensor:
        B, K = batch["hist_mask"].shape
        if K == 0:
            return torch.zeros_like(tok)
        rec = torch.arange(K, device=tok.device, dtype=torch.float32)
        rec_f = torch.stack([
            1.0 / (1.0 + rec / 3.0),
            1.0 / (1.0 + rec / 12.0),
            torch.log1p(rec) / 4.0,
            (rec == 0).float(),
        ], dim=-1)[None, :, :].expand(B, -1, -1)
        h_in = torch.cat([
            batch["hist_unit"].float(),
            self.h_cat(batch["hist_cat"].clamp(0, N_CATEGORIES - 1)),
            self.h_et(batch["hist_et"].clamp(0, 15)),
            self.h_es(batch["hist_es"].clamp(0, 15)),
            rec_f,
        ], dim=-1).to(tok.dtype)
        h_tok = self.hist_enc(h_in) * batch["hist_mask"][..., None].to(tok.dtype)

        hm = batch["hist_mask"][:, None, :]
        # 1. Hard-GSU: same-category history events ONLY
        hard_mask = (batch["cand_cat"][:, :, None] == batch["hist_cat"][:, None, :]) & hm
        out_h, has_h = self._target_attn(self.q_hard, self.k_hard, self.v_hard, self.cos_bias_h, tok, h_tok, cos_h, hard_mask)

        # 2. Soft-GSU: top-16 cosine-similar history events ONLY
        if K > 16:
            c_masked = cos_h.masked_fill(~hm, -1e4)
            top_idx = torch.topk(c_masked, k=16, dim=-1).indices
            soft_mask = torch.zeros_like(hard_mask)
            soft_mask.scatter_(2, top_idx, True)
            soft_mask &= hm
        else:
            soft_mask = hm.expand_as(hard_mask)
        out_s, has_s = self._target_attn(self.q_soft, self.k_soft, self.v_soft, self.cos_bias_s, tok, h_tok, cos_h, soft_mask)

        # Summary stats of Hard-GSU match
        hard_cnt = torch.log1p(hard_mask.float().sum(dim=-1, keepdim=True))
        hard_max_cos = cos_h.masked_fill(~hard_mask, -2.0).max(dim=-1, keepdim=True).values * has_h
        stats = torch.cat([has_h, has_s, hard_cnt.to(tok.dtype), hard_max_cos.to(tok.dtype)], dim=-1)
        return self.fuse(torch.cat([out_h, out_s, stats], dim=-1))


def approx_ndcg_listwise_loss(scores: Tensor, targets: Tensor, mask: Tensor, tau: float = 1.0) -> Tensor:
    """Differentiable ApproxNDCG / Soft-Rank NDCG loss (fast O(B*M^2) or top-M exact per feed!)."""
    # scores: [B, M] or [B, M, K]
    if scores.ndim == 3:
        return sum(approx_ndcg_listwise_loss(scores[..., k], targets, mask, tau) for k in range(scores.shape[-1])) / scores.shape[-1]
    B, M = scores.shape
    s = scores.float()
    y = (targets.float() * mask.float())
    pos_cnt = y.sum(dim=1)
    has_p = pos_cnt > 0
    if not has_p.any():
        return s.sum() * 0.0
    s = s[has_p]; y = y[has_p]; mk = mask[has_p]
    # Soft rank_i = 1 + sum_{j != i} sigmoid((s_j - s_i) / tau)
    diff = (s.unsqueeze(1) - s.unsqueeze(2)) / tau  # [B', M, M], entry (i,j) = s_j - s_i
    valid_j = mk.unsqueeze(1) & (~torch.eye(M, device=s.device, dtype=torch.bool).unsqueeze(0))
    soft_rank = 1.0 + (torch.sigmoid(diff) * valid_j.float()).sum(dim=-1)  # [B', M]
    soft_dcg = (y / torch.log2(soft_rank + 1.0)).sum(dim=-1)
    # Exact IDCG per feed
    y_sorted = torch.sort(y, dim=-1, descending=True).values
    disc = 1.0 / torch.log2(torch.arange(2, M + 2, device=s.device, dtype=torch.float32))
    idcg = (y_sorted * disc.unsqueeze(0)).sum(dim=-1).clamp_min(1e-6)
    return (1.0 - soft_dcg / idcg).mean()


class SIMNDCGRanker(nn.Module):
    def __init__(self, view_name: str = "full_g16", d_model: int = 256, d_hist: int = 384,
                 n_history_layers: int = 4, tabm_k: int = 8, dropout: float = 0.10,
                 st_drop: float = 0.25, phi_knots: np.ndarray | None = None):
        super().__init__()
        self.view_name = view_name
        self.d_model = d_model
        self.tabm_k = tabm_k
        self.st_drop = st_drop
        self.n_dense = dcn_view_n_dense(view_name)
        self._val_domain = False
        self.finetune_mlp = None

        self.register_buffer("dense_mean", torch.zeros(self.n_dense))
        self.register_buffer("dense_std", torch.ones(self.n_dense))
        self.register_buffer("knot_mult", torch.tensor(KNOT_MULT, dtype=torch.float32))
        self.register_buffer("phi_knots", torch.from_numpy(np.asarray(phi_knots, dtype=np.float32)) if phi_knots is not None else torch.zeros(68))

        self.foundation = RoPECausalHistoryFoundation(
            d_model=d_hist, n_layers=n_history_layers, n_heads=max(4, d_hist // 64), dropout=dropout
        )
        self.intent_proj = nn.Sequential(nn.Linear(14, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.intent_wide = nn.Linear(14, 1, bias=False)
        nn.init.zeros_(self.intent_wide.weight)

        self.candidate_content = nn.Sequential(nn.Linear(EMBEDDING_DIM * 5, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.category = nn.Embedding(N_CATEGORIES, d_model)
        self.dense_mlp = nn.Sequential(nn.Linear(self.n_dense, d_model), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_model, d_model))
        self.candidate_missing_vec = nn.Parameter(torch.zeros(d_model))
        self.fbins = nn.ModuleList([nn.Embedding(68, 16) for _ in range(5)])
        self.fbin_proj = nn.Linear(80, d_model)
        self.candidate_norm = nn.LayerNorm(d_model)
        self.domain = nn.Embedding(3, d_model)
        nn.init.zeros_(self.domain.weight)
        self.inference_domain = RAND_DOM

        # Core SIM Dual-GSU Target Attention!
        self.dual_gsu = DualGSUTargetAttention(d_model=d_model, n_heads=4, dropout=dropout)

        # 3 FiLM-modulated Set-Residual SwiGLU layers with LayerScale=0.25 (contextualize SIM outputs across feed!)
        self.set_layers = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(d_model * 3), nn.Linear(d_model * 3, d_model * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
            for _ in range(3)
        ])
        self.set_gammas = nn.ParameterList([nn.Parameter(torch.full((d_model,), 0.25)) for _ in range(3)])

        self.wide = nn.Linear(self.n_dense, 1)
        self.head_norm = nn.LayerNorm(d_model)
        self.tabm_fc1 = nn.Linear(d_model, d_model)
        self.tabm_dr = nn.Parameter(torch.randn(1, 1, tabm_k, d_model) * 0.08)
        self.tabm_ds = nn.Parameter(torch.randn(1, 1, tabm_k, d_model) * 0.08)
        self.tabm_out = nn.Parameter(torch.randn(1, 1, tabm_k, d_model) * (1.0 / math.sqrt(d_model)))
        self.tabm_bias = nn.Parameter(torch.zeros(1, 1, tabm_k))
        self.position_head = nn.Linear(d_model, 1)

    def use_validation_domain(self):
        with torch.no_grad():
            self.domain.weight[VAL_DOM] = self.domain.weight[RAND_DOM]
        self.inference_domain = VAL_DOM

    def set_dense_scaling(self, mu: Tensor, sd: Tensor):
        self.dense_mean.copy_(mu.to(self.dense_mean.device))
        self.dense_std.copy_(sd.to(self.dense_std.device).clamp_min(1e-4))

    def dense_features(self, batch: dict[str, Tensor]) -> Tensor:
        return compute_ultra_dense_block(batch, self.view_name, self.phi_knots, st_drop_p=self.st_drop, training=self.training)

    def _compute_intent14(self, batch: dict[str, Tensor]) -> Tensor:
        cand, mask = batch["cand_unit"], batch["cand_mask"]
        B, M = mask.shape
        w = mask.float(); cnt = w.sum(1, keepdim=True).clamp_min(1.0)
        hl = batch["hist_mask"].sum(dim=1).long()
        K = batch["hist_unit"].shape[1]
        if K == 0:
            h_z = torch.zeros((B, 1, EMBEDDING_DIM), device=cand.device, dtype=cand.dtype)
            f_f = torch.zeros((B, 1), device=cand.device, dtype=torch.bool)
            z_l = torch.zeros((B, 1), device=cand.device, dtype=torch.long)
            z_ch = self.foundation.encode(batch["user_unit"], h_z, f_f, z_l, z_l, z_l, f_f)
            vmask = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=cand.device), f_f], dim=1)
        else:
            slots = torch.arange(K, device=cand.device)[None, :]
            valid_ch = slots < hl[:, None]
            perm = torch.where(valid_ch, (hl[:, None] - 1) - slots, slots).clamp(0, max(0, K - 1))
            def _g(t):
                return torch.gather(t, 1, perm[..., None].expand(-1, -1, t.shape[-1])) if t.ndim == 3 else torch.gather(t, 1, perm)
            z_ch = self.foundation.encode(
                batch["user_unit"], _g(batch["hist_unit"]), _g(batch["hist_has_emb"]) & valid_ch,
                _g(batch["hist_cat"]), _g(batch["hist_et"]), _g(batch["hist_es"]), valid_ch,
            )
            vmask = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=cand.device), valid_ch], dim=1)
        z_last = z_ch[torch.arange(B, device=cand.device), hl]
        mi_a = torch.softmax(self.foundation.mi_attn(z_ch).masked_fill(~vmask[..., None], PADDING_LOGIT).float(), dim=1).to(z_ch.dtype)
        mi_st = torch.einsum("blk,bld->bkd", mi_a, z_ch)
        with full_precision(z_last):
            c_ok_f = (~batch["cand_no_emb"]).float()
            c_ad = self.foundation.adapt_item(cand.float()) * c_ok_f[..., None]
            q1 = _safe_unit(self.foundation.next1_proj(z_last.float()))
            q_far = _safe_unit(self.foundation.next_far_proj(z_last.float()))
            q_fd = _safe_unit(self.foundation.next_feed_proj(z_last.float()))
            q_mi = _safe_unit(self.foundation.next1_proj(mi_st.float()))
            sims = torch.einsum("bmd,bqd->bmq", c_ad, torch.cat([q1[:, None, :], q_far[:, None, :], q_fd[:, None, :], q_mi], dim=1))
            sim1 = sims[..., 0]
            logp_cat = F.log_softmax(self.foundation.next_cat_head(z_last.float()), dim=-1)
            c_lp = logp_cat.gather(1, batch["cand_cat"].clamp(0, N_CATEGORIES - 1))
            return torch.stack([
                sim1, sims[..., 1], sims[..., 2], sims[..., 3], sims[..., 4], sims[..., 5], sims[..., 6],
                sims[..., 3:7].max(dim=-1).values, torch.einsum("bmd,bd->bm", cand.float(), q1) * c_ok_f,
                _safe_zscore(sim1, w, cnt).clamp(-5.0, 5.0), _pct_rank(sim1.detach(), mask, cnt),
                (c_lp + 4.0).clamp(-6.0, 4.0) / 4.0, _safe_zscore(c_lp, w, cnt).clamp(-5.0, 5.0),
                torch.sigmoid(self.foundation.next_tx_head(z_last.float())).expand(B, M),
            ], dim=-1)

    def forward(self, batch: dict[str, Tensor], dense: Tensor | None = None,
                with_position_scores: bool = False, return_members: bool = False):
        if dense is None:
            dense = self.dense_features(batch)
        dense = ((dense - self.dense_mean) / self.dense_std).clamp(-6.0, 6.0)
        cand, user, mask = batch["cand_unit"], batch["user_unit"], batch["cand_mask"]

        intent_feats = self._compute_intent14(batch)
        with torch.no_grad():
            c_ok_w = (mask & (~batch["cand_no_emb"])).float()[..., None]
            e_fmean = (cand.float() * c_ok_w).sum(dim=1, keepdim=True) / c_ok_w.sum(dim=1, keepdim=True).clamp_min(1.0)
            h85, _, htx, _ = _history_centroids(batch)
            cand_in = torch.cat([
                cand, (cand.float() - e_fmean).to(cand.dtype),
                cand * user[:, None, :], cand * h85[:, None, :].to(cand.dtype), cand * htx[:, None, :].to(cand.dtype),
            ], dim=-1)

        tok = (
            self.candidate_content(cand_in) + self.category(batch["cand_cat"]) + self.dense_mlp(dense)
            + self.intent_proj(intent_feats.to(dense.dtype))
            + batch["cand_no_emb"][..., None].float() * self.candidate_missing_vec
        )
        bins = (batch["cand_num"] * self.knot_mult).round().long().clamp(0, 67)
        tok = tok + self.fbin_proj(torch.cat([self.fbins[k](bins[..., k]) for k in range(5)], dim=-1))
        tok = self.candidate_norm(tok)
        mix = batch.get("domain_mix")
        if mix is None:
            mix = F.one_hot(torch.full((cand.shape[0],), self.inference_domain, device=cand.device), 3).float()
        dom = (mix.float() @ self.domain.weight)[:, None, :].to(tok.dtype)
        tok = tok + dom
        if self.finetune_mlp is not None:
            tok = tok + self.finetune_mlp(batch["finetune_extras"])

        # Dual-GSU Hard (same-cat) + Soft (top-16 cos) Target-Candidate Attention!
        cos_h = torch.einsum("bmd,bkd->bmk", cand, batch["hist_unit"]) * batch["hist_has_emb"][:, None, :]
        tok = tok + self.dual_gsu(tok, batch, cos_h)

        # Feed & Same-Category contextualization
        w_m = mask.to(tok.dtype).unsqueeze(-1)
        cnt = w_m.sum(dim=1, keepdim=True).clamp_min(1.0)
        same_cf = ((batch["cand_cat"][:, :, None] == batch["cand_cat"][:, None, :]) & mask[:, None, :]).to(tok.dtype)
        sc_den = same_cf.sum(dim=-1, keepdim=True).clamp_min(1.0)
        for blk, gm in zip(self.set_layers, self.set_gammas):
            f_mu = (tok * w_m).sum(dim=1, keepdim=True) / cnt
            c_mu = torch.bmm(same_cf, tok) / sc_den
            tok = tok + blk(torch.cat([tok, tok - f_mu, tok - c_mu], dim=-1)) * gm * w_m
        tok = tok + dom

        with full_precision(tok):
            wide = self.wide(dense.float()).squeeze(-1) + self.intent_wide(intent_feats.float()).squeeze(-1)
            hn = self.head_norm(tok.float())
            z = F.gelu(self.tabm_fc1(hn.unsqueeze(-2) * (1.0 + self.tabm_dr))) * (1.0 + self.tabm_ds)
            members = (z * self.tabm_out).sum(-1) + self.tabm_bias + wide.unsqueeze(-1)
            score = members if return_members else members.mean(dim=-1)

        if with_position_scores:
            with full_precision(tok):
                return score.float(), self.position_head(tok.float()).squeeze(-1).float()
        return score.float()


def _unit_test():
    from avito.muon_tabr_ranker import VIEW_SPECS
    torch.manual_seed(0)
    B, M, K = 4, 24, 20
    m = SIMNDCGRanker(view_name="poplight", d_model=64, d_hist=64, n_history_layers=2, tabm_k=4)
    ce, ue, he = torch.randn(B, M, 128), torch.randn(B, 128), torch.randn(B, K, 128)
    batch = {
        "cand_emb": ce, "cand_unit": F.normalize(ce, dim=-1),
        "user_emb": ue, "user_unit": F.normalize(ue, dim=-1),
        "cand_mask": torch.ones(B, M, dtype=torch.bool), "cand_no_emb": torch.zeros(B, M, dtype=torch.bool),
        "cand_cat": torch.randint(0, 8, (B, M)), "cand_num": torch.rand(B, M, 5),
        "inputs": torch.randn(B, M, VIEW_SPECS["poplight"]["n_inputs"]),
        "hist_emb": he, "hist_unit": F.normalize(he, dim=-1),
        "hist_mask": torch.ones(B, K, dtype=torch.bool), "hist_has_emb": torch.ones(B, K, dtype=torch.bool),
        "hist_cat": torch.randint(0, 8, (B, K)), "hist_et": torch.randint(0, 4, (B, K)), "hist_es": torch.randint(0, 4, (B, K)),
        "is_anon": torch.zeros(B, dtype=torch.bool), "domain_mix": F.one_hot(torch.ones(B, dtype=torch.long), 3).float(),
        "feed_size": torch.full((B,), M, dtype=torch.long), "hist_len": torch.full((B,), K, dtype=torch.long),
    }
    y = torch.zeros(B, M); y[:, 2] = 1.0; y[:, 7] = 1.0
    sc, pos_s = m(batch, with_position_scores=True, return_members=True)
    l_ndcg = approx_ndcg_listwise_loss(sc, y, batch["cand_mask"])
    l_ce = sum(equal_feed_listwise_loss(sc[..., k], y / y.sum(1, keepdim=True), batch["cand_mask"], B) for k in range(4)) / 4.0
    loss = 0.65 * l_ce + 0.35 * l_ndcg + 0.1 * pos_s.mean()
    loss.backward()
    gn = sum(p.grad.norm().item() for p in m.parameters() if p.grad is not None)
    assert torch.isfinite(loss).item() and gn > 0
    print(f"[UNIT-TEST OK] SIMNDCGRanker shape={tuple(sc.shape)} l_ce={l_ce.item():.3f} l_ndcg={l_ndcg.item():.3f} params={sum(p.numel() for p in m.parameters()):,} gn={gn:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit-test", action="store_true")
    ap.add_argument("--view", default="full_g16", choices=("full_g16", "poplight", "full_luo", "full_luo_g16"))
    ap.add_argument("--output", type=Path, default=Path("/content/avito/runs/v060/sim_ndcg"))
    ap.add_argument("--foundation-ckpt", type=Path, default=None)
    ap.add_argument("--b-exam", type=Path, default=None)
    ap.add_argument("--exam-alpha", type=float, default=0.45)
    ap.add_argument("--exam-mode", choices=("prod", "all"), default="prod")
    ap.add_argument("--ndcg-w", type=float, default=0.25)
    ap.add_argument("--nn-dir", type=Path, default=Path("/content/avito/artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("/content/avito/data/competition"))
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/content/avito/hivaze_feats"))
    ap.add_argument("--f32-dir", type=Path, default=Path("/content/avito/f32"))
    ap.add_argument("--g16-dir", type=Path, default=Path("/content/avito/global16"))
    ap.add_argument("--phi-npz", type=Path, default=Path("/content/avito/runs/v042/f5_physics.npz"))
    ap.add_argument("--p-rand", type=Path, default=Path("/content/avito/artifacts/random_feeds/train_adv.npy"))
    ap.add_argument("--teacher", type=Path, default=None)
    ap.add_argument("--teacher-weight", type=float, default=0.40)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--tabm-k", type=int, default=8)
    ap.add_argument("--epochs", type=float, default=6.0)
    ap.add_argument("--lr", type=float, default=1.8e-3)
    ap.add_argument("--found-lr-mult", type=float, default=0.25)
    ap.add_argument("--max-cand", type=int, default=24576)
    ap.add_argument("--max-feeds", type=int, default=384)
    ap.add_argument("--eval-every", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=2201)
    ap.add_argument("--storage", choices=("gpu", "cpu"), default="cpu")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    if a.unit_test:
        _unit_test()
        return

    t0 = time.time()
    a.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    phi_knots = np.load(a.phi_npz)["phi_knots"].astype(np.float32) if a.phi_npz.exists() else None
    f32 = a.f32_dir if a.f32_dir.exists() else None
    g16 = a.g16_dir if ("g16" in a.view and a.g16_dir.exists()) else None
    b_exam_g = torch.from_numpy(np.load(a.b_exam).astype(np.float32)).to(dev) if (a.b_exam and a.b_exam.exists() and a.exam_alpha > 0.0) else None

    tr = MmapFastSplit("train", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage=a.storage)
    val = FastSplit("val", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="gpu")
    test = FastSplit("test", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="gpu")

    p_rand = np.nan_to_num(np.load(a.p_rand).astype(np.float32), nan=0.0)
    p_rand[tr.feed_sizes < 50] = 0.0
    tr.set_domain_mix(p_rand)
    rand_feeds = np.flatnonzero((p_rand > 0.5) & (tr.feed_sizes >= 50))
    expl = ExplorationStream(tr.feed_sizes, rand_feeds, 0.03, a.seed + 77, a.max_cand, a.max_feeds)

    teacher = torch.from_numpy(np.asarray(np.load(a.teacher, mmap_mode="r"), dtype=np.float16)).to(tr.sdev) if (a.teacher and a.teacher.exists() and a.teacher_weight > 0.0) else None
    fck = torch.load(a.foundation_ckpt, map_location="cpu", weights_only=False) if (a.foundation_ckpt and a.foundation_ckpt.exists()) else None
    d_hist = int(fck["cfg"]["d_model"]) if fck is not None else 384
    n_hl = int(fck["cfg"]["n_layers"]) if fck is not None else 4

    model = SIMNDCGRanker(view_name=a.view, d_model=a.d_model, d_hist=d_hist, n_history_layers=n_hl, tabm_k=a.tabm_k, phi_knots=phi_knots).to(dev)
    if fck is not None:
        model.foundation.load_state_dict(fck["state"], strict=True)
    print(f"[SIM-NDCG] view={a.view} d={a.d_model} K={a.tabm_k} ndcg_w={a.ndcg_w} params={sum(p.numel() for p in model.parameters()):,}", flush=True)

    all_feeds = np.arange(tr.n_feeds, dtype=np.int64)
    mu, sd = compute_dense_stats(tr, model, all_feeds, n_batches=80, seed=a.seed)
    model.set_dense_scaling(mu, sd)

    opts = build_muon_adamw(model, learning_rate=a.lr, weight_decay=0.02, normuon=True)
    if fck is not None and a.found_lr_mult < 1.0:
        f_ids = {id(p) for p in model.foundation.parameters()}
        for o in opts:
            ng = []
            for g in o.param_groups:
                pf = [p for p in g["params"] if id(p) in f_ids]
                po = [p for p in g["params"] if id(p) not in f_ids]
                if po: ng.append(dict(g, params=po, lr_mult=1.0))
                if pf: ng.append(dict(g, params=pf, lr_mult=a.found_lr_mult))
            o.param_groups = ng

    rng = np.random.default_rng(a.seed)
    est_batches_ep = len(plan_bucket_batches(tr.feed_sizes, all_feeds, a.max_cand, a.max_feeds, shuffle=False))
    tot_steps = max(1, int(round(a.epochs * est_batches_ep)))
    sched = WSDSchedule.from_fraction(tot_steps, a.lr, 500, 0.20)
    _, _, late_v = val_splits(str(a.nn_dir))
    best_qsm, best_nd = 999.0, -1.0
    step = 0
    log_rows = []
    t_log = time.time()

    model.train()
    while step < tot_steps:
        for bf in plan_bucket_batches(tr.feed_sizes, all_feeds, a.max_cand, a.max_feeds, shuffle=True, rng=rng):
            if step >= tot_steps:
                break
            if sched.in_cooldown(step) and expl.should_replace():
                bf = expl.next_batch()
            bf_arr = np.asarray(bf, dtype=np.int64)
            base_lr = sched.lr(step)
            for o in opts:
                for g in o.param_groups:
                    g["lr"] = base_lr * g.get("lr_mult", 1.0) * g.get("lr_scale", 1.0)

            b = tr.gather(bf_arr, with_positions=True)
            dense = model.dense_features(b)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                members, pos_s = model(b, dense, with_position_scores=True, return_members=True)
            mask = b["cand_mask"]
            y = b["target"].float()
            y_norm = y / y.sum(1, keepdim=True).clamp_min(1.0)
            if b_exam_g is not None:
                rk = compute_compact_rank(b["position"], mask, max_r=len(b_exam_g) - 1)
                ex_w = b["domain_mix"][:, 0:1] if a.exam_mode == "prod" else 1.0
                s_hard = members + (a.exam_alpha * ex_w * b_exam_g[rk]).unsqueeze(-1)
            else:
                s_hard = members
            l_ce = sum(equal_feed_listwise_loss(s_hard[..., k], y_norm, mask, a.max_feeds) for k in range(a.tabm_k)) / float(a.tabm_k)
            if a.ndcg_w > 0.0:
                l_ndcg = approx_ndcg_listwise_loss(s_hard, y, mask, tau=1.0)
                l_hard = (1.0 - a.ndcg_w) * l_ce + a.ndcg_w * l_ndcg
            else:
                l_hard = l_ce

            if teacher is not None and a.teacher_weight > 0.0:
                t_sc = teacher[b["cand_row"].to(teacher.device)].to(dev, non_blocking=True).float()
                t_prob = torch.softmax(t_sc.masked_fill(~mask, PADDING_LOGIT), dim=1) * mask
                l_kl = sum(equal_feed_listwise_loss(members[..., k], t_prob, mask, a.max_feeds) for k in range(a.tabm_k)) / float(a.tabm_k)
                loss = (1.0 - a.teacher_weight) * l_hard + a.teacher_weight * l_kl
            else:
                loss = l_hard

            pw = sched.pos_weight(step, 0.45, 0.10)
            loss = loss + prod_order_aux_loss(pos_s, b["position"], mask, b["domain_mix"][:, 0], 10.0, pw, a.max_feeds)

            for o in opts:
                o.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for o in opts:
                o.step()
            step += 1
            if step == 20 or step % 500 == 0:
                el = time.time() - t0
                rate = step / max(el, 1e-3)
                print(f"  [SIM-NDCG hb] step {step:6d}/{tot_steps} ({100*step/tot_steps:4.1f}%) | loss={float(loss.item()):.4f} | {rate:.2f} step/s | eta={(tot_steps-step)/max(rate,1e-6)/60:.1f}m", flush=True)

            if step % a.eval_every == 0 or step == tot_steps:
                vp = predict_split(model, val)
                nd = ndcg_by_group(val.targets, vp, val.feed_sizes, (None,))["ndcg"]
                v_all, v_late = float(nd.mean()), float(nd[late_v].mean())
                q_all = float(qsm_loss_np(vp, val.targets, val.feed_sizes, val.feed_sizes > 0))
                q_late = float(qsm_loss_np(vp, val.targets, val.feed_sizes, late_v))
                dt = time.time() - t_log; t_log = time.time()
                print(f"  [SIM-NDCG] step {step:6d}/{tot_steps} ({100*step/tot_steps:4.1f}%) | VAL={v_all:.5f} late={v_late:.5f} Q={q_all:.5f} Ql={q_late:.5f} | {dt:.1f}s", flush=True)
                log_rows.append({"step": step, "val": v_all, "late": v_late, "qsm": q_all, "qlate": q_late})
                cfg = {"view_name": a.view, "d_model": a.d_model, "d_hist": d_hist, "n_history_layers": n_hl, "tabm_k": a.tabm_k}
                if q_all < best_qsm:
                    best_qsm = q_all
                    torch.save({"arch": "sim_ndcg", "state": model.state_dict(), "cfg": cfg, "val": v_all, "qsm": q_all}, a.output / "best_qsm.pt")
                    np.save(a.output / "val_scores_qsm.npy", vp.astype(np.float32))
                    np.save(a.output / "test_scores_qsm.npy", predict_split(model, test).astype(np.float32))
                if v_all > best_nd:
                    best_nd = v_all
                    torch.save({"arch": "sim_ndcg", "state": model.state_dict(), "cfg": cfg, "val": v_all, "qsm": q_all}, a.output / "best.pt")
                    np.save(a.output / "val_scores.npy", vp.astype(np.float32))
                    np.save(a.output / "test_scores.npy", predict_split(model, test).astype(np.float32))
                (a.output / "log.json").write_text(json.dumps(log_rows, indent=2))
                model.train()
    print(f"[SIM-NDCG] DONE in {time.time()-t0:.1f}s | best_val={best_nd:.5f} best_qsm={best_qsm:.5f}", flush=True)


if __name__ == "__main__":
    main()
