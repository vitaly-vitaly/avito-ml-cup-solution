#!/usr/bin/env python3
"""v090 Meta-v5c-WhiteCat-PureSubcell: Zero-Leak, Zero-Fresh-Drift, Same-Cat Contrastive Neural Reranker!

Four surgical fixes over Meta-v5 / Meta-v5b discovered via 16-gate forensic audit:
  1. `--pure-content-inputs`: Physically ZEROES `is_fresh`, `cp_z`, `cp_d`, `fr_d` inside node & edge tensors
     so the neural network CANNOT exploit val->test fresh-item or popularity shortcuts!
  2. `--zero-mode wcat_fw_subcell`: Exact differentiable zero-sum inside every `(feed, category, is_fresh)`
     sub-cell & strictly 0 on singletons -> ZERO cross-category drift AND ZERO fresh/warm bias by construction!
  3. `--within-cat-w` (Reference Section 7 Eq. 233): Exact differentiable within-category QuerySoftMax loss
     `L_within_f` added to global `lambda_ndcg_loss`, giving 100% full-strength gradient on same-category rivals!
  4. Feeds our brand-new `pure_content_v2_122.npy` (`pc98 + percat_sd12 + whitecat_sd12` — both +2.7..2.8σ
     5/5-fold zero-val-label breakthroughs!) + differentiable `--cp-shield`.
"""
from __future__ import annotations

import argparse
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
sys.path.insert(0, str(ROOT / "tools/v060"))
from train_top32_ndcg_reranker_gpu import (
    PairwiseAttentionBlock,
    eval_full_ndcg_hit1,
    lambda_ndcg_loss,
    make_seed42_user_folds,
)
from train_top48_v2_gpu import DualGatePairBlock, open_emb


def within_cat_qsm_loss(scores: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, same_cat: torch.Tensor) -> torch.Tensor:
    """Exact differentiable within-(feed, category) QuerySoftMax loss `L_within_f` (reference Section 7).
    scores, y: [B, K]; mask: [B, K] bool; same_cat: [B, K, K] bool.
    Computes log-softmax over same-category valid peers j for every positive item i inside multi-item categories.
    """
    valid_ij = same_cat & mask.unsqueeze(1) & mask.unsqueeze(2)  # [B, K, K]
    cnt = valid_ij.float().sum(dim=-1)  # [B, K]
    # Broadcast scores[b, j] across i -> [B, K, K]
    s_j = scores.unsqueeze(1).expand(-1, scores.size(1), -1)
    s_masked = s_j.masked_fill(~valid_ij, -1e4)
    lse = torch.logsumexp(s_masked.float(), dim=-1)  # [B, K]
    neg_lp = lse - scores.float()  # [B, K]
    # Only count positives inside multi-item categories that also have >= 1 negative peer
    pos_in_cat = (valid_ij.float() * y.unsqueeze(1)).sum(dim=-1)  # [B, K]
    active = (y > 0.5) & mask & (cnt >= 2.0) & (pos_in_cat < cnt - 0.5)
    if not active.any():
        return scores.new_zeros(())
    # Normalize by number of positives in the same category so every positive category has balanced weight
    w_i = torch.where(active, 1.0 / pos_in_cat.clamp_min(1.0), torch.zeros_like(neg_lp))
    return (neg_lp * w_i).sum() / w_i.sum().clamp_min(1.0)


class WCatDualBranchBlock(nn.Module):
    def __init__(self, d_model: int = 96, n_heads: int = 4, d_edge: int = 16, drop: float = 0.40):
        super().__init__()
        assert n_heads >= 2 and n_heads % 2 == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.edge_bias = nn.Sequential(
            nn.Linear(d_edge, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, n_heads),
        )
        self.edge_val = nn.Linear(d_edge, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(drop)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_model * 4)
        self.ff2 = nn.Linear(d_model * 2, d_model)

    def forward(self, x: torch.Tensor, edge: torch.Tensor, mask: torch.Tensor, same_cat: torch.Tensor) -> torch.Tensor:
        B, K, D = x.shape
        H, dh = self.n_heads, self.d_head
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, K, H, dh).transpose(1, 2)
        k = k.view(B, K, H, dh).transpose(1, 2)
        v = v.view(B, K, H, dh).transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(dh) + self.edge_bias(edge).permute(0, 3, 1, 2)
        valid_k = mask[:, None, None, :]
        wcat_ok = (same_cat & mask[:, None, :])[:, None, :, :]
        eye = torch.eye(K, dtype=torch.bool, device=x.device)[None, None, :, :]
        wcat_ok = wcat_ok | (eye & valid_k)
        half = H // 2
        head_mask = torch.cat([wcat_ok.expand(B, half, K, K), valid_k.expand(B, H - half, K, K)], dim=1)
        logits = logits.masked_fill(~head_mask, -1e4)
        attn = self.drop(F.softmax(logits.float(), dim=-1).to(x.dtype))
        out_v = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, K, D)
        out_e = torch.einsum("bij,bijd->bid", attn.mean(dim=1), self.edge_val(edge))
        x = x + self.drop(self.out_proj(out_v + out_e)) * mask.unsqueeze(-1)
        h2 = self.norm2(x)
        a, b = self.ff1(h2).chunk(2, dim=-1)
        return x + self.drop(self.ff2(F.silu(a) * b)) * mask.unsqueeze(-1)


class MetaV5cWhiteCat(nn.Module):
    def __init__(self, d_node: int, d_edge: int = 16, arch: str = "wcat_tx",
                 zero_mode: str = "wcat_fw_subcell", d_model: int = 96, n_layers: int = 3,
                 n_heads: int = 4, tabm_k: int = 8, drop: float = 0.48, max_delta: float = 0.25,
                 cp_shield: bool = True):
        super().__init__()
        self.arch = arch
        self.zero_mode = zero_mode
        self.max_delta = max_delta
        self.tabm_k = tabm_k
        self.cp_shield = cp_shield
        self.node_in = nn.Sequential(
            nn.LayerNorm(d_node),
            nn.Linear(d_node, d_model),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_model, d_model),
        )
        self.edge_norm = nn.LayerNorm(d_edge)
        if arch == "pair_tx":
            self.blocks = nn.ModuleList([PairwiseAttentionBlock(d_model, n_heads, d_edge, drop=drop) for _ in range(n_layers)])
        elif arch == "pair_mlp":
            self.blocks = nn.ModuleList([DualGatePairBlock(d_model, d_edge, drop=drop) for _ in range(n_layers)])
        elif arch == "wcat_tx":
            self.blocks = nn.ModuleList([WCatDualBranchBlock(d_model, n_heads, d_edge, drop=drop) for _ in range(n_layers)])
        else:
            raise ValueError(f"Unknown arch: {arch}")
        self.head_norm = nn.LayerNorm(d_model)
        self.tabm_fc = nn.Linear(d_model, d_model)
        self.tabm_dr = nn.Parameter(torch.randn(1, 1, tabm_k, d_model) * 0.08)
        self.tabm_ds = nn.Parameter(torch.randn(1, 1, tabm_k, d_model) * 0.08)
        self.tabm_w = nn.Parameter(torch.zeros(1, 1, tabm_k, d_model))

    def _project_delta(self, raw_d: torch.Tensor, mask: torch.Tensor,
                       is_fresh: torch.Tensor, same_cat: torch.Tensor,
                       cp_s: torch.Tensor | None = None) -> torch.Tensor:
        m_f = mask.float().unsqueeze(-1)
        if self.zero_mode in ("fresh_warm", "fresh_warm_cp0"):
            if self.zero_mode == "fresh_warm_cp0" and cp_s is not None:
                # Strict CP0 shield inside forward pass: never modify any |cp|>1e-5 row!
                act = mask & (cp_s.abs() <= 1e-5)
            else:
                act = mask
            mf_fr = (act & is_fresh).float().unsqueeze(-1)
            mf_wm = (act & (~is_fresh)).float().unsqueeze(-1)
            mu_fr = (raw_d * mf_fr).sum(dim=1, keepdim=True) / mf_fr.sum(dim=1, keepdim=True).clamp_min(1.0)
            mu_wm = (raw_d * mf_wm).sum(dim=1, keepdim=True) / mf_wm.sum(dim=1, keepdim=True).clamp_min(1.0)
            c1 = (raw_d - mu_fr) * mf_fr + (raw_d - mu_wm) * mf_wm
            d0 = self.max_delta * torch.tanh(c1 / self.max_delta)
            mu_fr2 = (d0 * mf_fr).sum(dim=1, keepdim=True) / mf_fr.sum(dim=1, keepdim=True).clamp_min(1.0)
            mu_wm2 = (d0 * mf_wm).sum(dim=1, keepdim=True) / mf_wm.sum(dim=1, keepdim=True).clamp_min(1.0)
            delta = ((d0 - mu_fr2) * mf_fr + (d0 - mu_wm2) * mf_wm) * act.float().unsqueeze(-1)
            if self.cp_shield and cp_s is not None and self.zero_mode == "fresh_warm":
                c = cp_s.unsqueeze(-1)
                c_fr = (c * mf_fr).sum(dim=1, keepdim=True) / mf_fr.sum(dim=1, keepdim=True).clamp_min(1.0)
                c_wm = (c * mf_wm).sum(dim=1, keepdim=True) / mf_wm.sum(dim=1, keepdim=True).clamp_min(1.0)
                cc = ((c - c_fr) * mf_fr + (c - c_wm) * mf_wm) * m_f
                dot_dc = (delta * cc).sum(dim=1, keepdim=True)
                dot_cc = (cc * cc).sum(dim=1, keepdim=True).clamp_min(1e-3)
                delta = delta + F.relu(-dot_dc / dot_cc) * cc
            return delta
        elif self.zero_mode in ("wcat_zero_sum", "wcat_fw_subcell"):
            if self.zero_mode == "wcat_fw_subcell":
                same_fw = (is_fresh.unsqueeze(2) == is_fresh.unsqueeze(1))
                cell = same_cat & same_fw
            else:
                cell = same_cat
            sc_valid = (cell & mask.unsqueeze(1) & mask.unsqueeze(2)).float()
            cnt = sc_valid.sum(dim=2, keepdim=True)
            multi = (cnt >= 2.0).float()
            mu1 = torch.einsum("bij,bjm->bim", sc_valid, raw_d) / cnt.clamp_min(1.0)
            d0 = self.max_delta * torch.tanh((raw_d - mu1) / self.max_delta) * multi
            mu2 = torch.einsum("bij,bjm->bim", sc_valid, d0) / cnt.clamp_min(1.0)
            delta = (d0 - mu2) * multi * m_f
            if self.cp_shield and cp_s is not None:
                c = cp_s.unsqueeze(-1)
                cmu = torch.einsum("bij,bjm->bim", sc_valid, c) / cnt.clamp_min(1.0)
                cc = (c - cmu) * multi * m_f
                dot_dc = (delta * cc).sum(dim=1, keepdim=True)
                dot_cc = (cc * cc).sum(dim=1, keepdim=True).clamp_min(1e-3)
                delta = delta + F.relu(-dot_dc / dot_cc) * cc
            return delta
        else:
            mean_d = (raw_d * m_f).sum(dim=1, keepdim=True) / m_f.sum(dim=1, keepdim=True).clamp_min(1.0)
            return self.max_delta * torch.tanh((raw_d - mean_d) / self.max_delta) * m_f

    def forward(self, base_s: torch.Tensor, node_x: torch.Tensor, edge_x: torch.Tensor,
                mask: torch.Tensor, is_fresh: torch.Tensor, same_cat: torch.Tensor,
                cp_s: torch.Tensor | None = None, return_members: bool = False) -> torch.Tensor:
        h = self.node_in(node_x) * mask.unsqueeze(-1)
        e = self.edge_norm(edge_x)
        for blk in self.blocks:
            if self.arch == "wcat_tx":
                h = blk(h, e, mask, same_cat)
            else:
                h = blk(h, e, mask)
        hn = self.head_norm(h)
        hk = hn.unsqueeze(2) * (1.0 + self.tabm_dr)
        hk = F.silu(self.tabm_fc(hk)) * (1.0 + self.tabm_ds)
        raw_d = (hk * self.tabm_w).sum(dim=-1)
        delta = self._project_delta(raw_d, mask, is_fresh, same_cat, cp_s=cp_s)
        sc_k = base_s.unsqueeze(-1) + delta
        if return_members:
            return sc_k
        return sc_k.mean(dim=-1)


def build_batch_edges_and_dup(bs_g: torch.Tensor, em_g: torch.Tensor, bz_g: torch.Tensor | None,
                              cat_g: torch.Tensor, cp_g: torch.Tensor, f5_g: torch.Tensor,
                              fr_g: torch.Tensor, mk_g: torch.Tensor, pure_content: bool = True):
    B, K = bs_g.shape
    em = em_g.float()
    cos_c = torch.bmm(em, em.transpose(1, 2))
    cos_b = torch.bmm(bz_g.float(), bz_g.float().transpose(1, 2)) if bz_g is not None else torch.zeros_like(cos_c)
    same_cat = (cat_g.unsqueeze(2) == cat_g.unsqueeze(1))
    same_cf = same_cat.float()

    tril = torch.tril(torch.ones(K, K, dtype=torch.bool, device=bs_g.device), diagonal=-1).unsqueeze(0)
    hi_m = tril & mk_g.unsqueeze(1)
    max_hi_c = cos_c.masked_fill(~hi_m, -2.0).max(dim=2).values.clamp_min(0.0)
    cnt_hi85 = (hi_m & (cos_c > 0.85)).float().sum(dim=2) / 4.0
    max_hi_sc_c = cos_c.masked_fill(~(hi_m & same_cat), -2.0).max(dim=2).values.clamp_min(0.0)
    max_hi_b = cos_b.masked_fill(~hi_m, -2.0).max(dim=2).values.clamp_min(0.0)
    max_hi_sc_b = cos_b.masked_fill(~(hi_m & same_cat), -2.0).max(dim=2).values.clamp_min(0.0)
    dup_node = torch.stack([max_hi_c, cnt_hi85, max_hi_sc_c, max_hi_b, max_hi_sc_b], dim=-1)

    bg = (bs_g.unsqueeze(2) - bs_g.unsqueeze(1)).clamp(-6.0, 6.0)
    if pure_content:
        cp_d = torch.zeros_like(bg)
        fr_d = torch.zeros_like(bg)
    else:
        cp_d = ((cp_g.unsqueeze(2) - cp_g.unsqueeze(1)) / 0.25).clamp(-4.0, 4.0)
        fr_f = fr_g.float()
        fr_d = fr_f.unsqueeze(2) - fr_f.unsqueeze(1)
    rk = torch.arange(K, dtype=torch.float32, device=bs_g.device) / float(K)
    rk_d = (rk.unsqueeze(1) - rk.unsqueeze(0)).unsqueeze(0).expand(B, K, K)
    f5_d = f5_g.unsqueeze(2) - f5_g.unsqueeze(1)

    edge = torch.cat([
        torch.stack([cos_c, same_cf, cos_c * same_cf, (cos_c > 0.85).float(), (cos_c > 0.92).float(), bg], dim=-1),
        f5_d,
        torch.stack([rk_d, cos_b, cos_b * same_cf, cp_d, fr_d], dim=-1),
    ], dim=-1)
    return edge, dup_node, same_cat


def build_topk_v5c_compact(base_s: np.ndarray, extra_x: np.ndarray, f5_cols: np.ndarray,
                           cp_col: np.ndarray, fr_col: np.ndarray, cat_ids: np.ndarray,
                           emb_u8: np.ndarray, emb_idx: np.ndarray, feed_sizes: np.ndarray,
                           targets: np.ndarray | None = None, behav_z: np.ndarray | None = None,
                           K: int = 64, pure_content: bool = True):
    n_feeds = len(feed_sizes)
    co = np.r_[0, np.cumsum(feed_sizes, dtype=np.int64)]
    d_ex = extra_x.shape[1]
    d_base_node = 7 + d_ex

    top_idx = np.zeros((n_feeds, K), dtype=np.int64)
    top_base = np.zeros((n_feeds, K), dtype=np.float32)
    top_mask = np.zeros((n_feeds, K), dtype=np.bool_)
    top_fresh = np.zeros((n_feeds, K), dtype=np.bool_)
    top_cat = np.zeros((n_feeds, K), dtype=np.int32)
    top_cp = np.zeros((n_feeds, K), dtype=np.float32)
    top_f5 = np.zeros((n_feeds, K, 5), dtype=np.float16)
    top_em = np.zeros((n_feeds, K, 128), dtype=np.float16)
    top_bz = np.zeros((n_feeds, K, behav_z.shape[1]), dtype=np.float16) if behav_z is not None else None
    top_y = np.zeros((n_feeds, K), dtype=np.float32)
    idcg_full = np.ones(n_feeds, dtype=np.float32)
    node_arr = np.zeros((n_feeds, K, d_base_node), dtype=np.float16)

    for f in range(n_feeds):
        s, e = int(co[f]), int(co[f + 1])
        M = e - s
        if M == 0:
            continue
        bf = base_s[s:e]
        ord_f = np.argsort(-bf, kind="mergesort")
        kk = min(K, M)
        sel = s + ord_f[:kk]
        top_idx[f, :kk] = sel
        top_mask[f, :kk] = True
        bs = base_s[sel].astype(np.float32)
        top_base[f, :kk] = bs
        top_fresh[f, :kk] = fr_col[sel]
        top_cat[f, :kk] = cat_ids[sel]
        cps = cp_col[sel].astype(np.float32)
        top_cp[f, :kk] = cps

        if targets is not None:
            p = int(targets[s:e].sum())
            if p > 0:
                idcg_full[f] = float((1.0 / np.log2(np.arange(2, p + 2, dtype=np.float64))).sum())
            top_y[f, :kk] = targets[sel].astype(np.float32)

        ei = emb_idx[sel].astype(np.int64)
        has_e = (ei >= 0)
        em = np.asarray(emb_u8[np.maximum(ei, 0)], dtype=np.float32)
        em /= np.maximum(np.linalg.norm(em, axis=1, keepdims=True), 1e-6)
        em *= has_e[:, None].astype(np.float32)
        top_em[f, :kk] = em.astype(np.float16)
        if top_bz is not None:
            top_bz[f, :kk] = behav_z[sel]

        f5s = f5_cols[sel].astype(np.float32)
        f5_std = np.maximum(f5s.std(axis=0, keepdims=True), 1e-4)
        top_f5[f, :kk] = np.clip((f5s - f5s.mean(axis=0, keepdims=True)) / f5_std, -5.0, 5.0).astype(np.float16)

        b_mean = bs.mean(); b_std = max(0.1, float(bs.std()))
        p_sm = np.exp(bs - bs.max()); p_sm /= p_sm.sum()
        rk = np.arange(kk, dtype=np.float32)
        cp_z = np.clip((cps - cps.mean()) / max(0.05, float(cps.std())), -5.0, 5.0)

        ex = extra_x[sel].astype(np.float32)
        ex_m = ex.mean(axis=0, keepdims=True)
        ex_s = np.maximum(ex.std(axis=0, keepdims=True), 1e-4)
        ex_z = np.clip((ex - ex_m) / ex_s, -5.0, 5.0)

        nf = np.empty((kk, d_base_node), dtype=np.float32)
        nf[:, 0] = (bs - b_mean) / b_std
        nf[:, 1] = bs - bs[0]
        nf[:, 2] = p_sm
        nf[:, 3] = rk / float(K)
        nf[:, 4] = np.log1p(rk)
        # ZERO out is_fresh and cp_z when pure_content=True so model CANNOT cheat!
        nf[:, 5] = 0.0 if pure_content else fr_col[sel].astype(np.float32)
        nf[:, 6] = 0.0 if pure_content else cp_z
        nf[:, 7:] = ex_z
        node_arr[f, :kk] = nf.astype(np.float16)

    return {
        "top_idx": top_idx, "top_base": top_base, "top_mask": top_mask,
        "top_fresh": top_fresh, "top_cat": top_cat, "top_cp": top_cp,
        "top_f5": top_f5, "top_em": top_em, "top_bz": top_bz,
        "top_y": top_y, "idcg_full": idcg_full, "node": node_arr,
    }


def _unit_test():
    torch.manual_seed(0)
    B, K, Dn = 6, 32, 40
    bs = torch.randn(B, K).sort(dim=1, descending=True).values
    em = F.normalize(torch.randn(B, K, 128), dim=-1)
    bz = F.normalize(torch.randn(B, K, 256), dim=-1)
    cat = torch.randint(0, 4, (B, K))
    cat[:, 0] = 99
    cp = torch.randn(B, K) * 0.2
    f5 = torch.randn(B, K, 5)
    fr = torch.rand(B, K) < 0.45
    mk = torch.ones(B, K, dtype=torch.bool); mk[:, -4:] = False
    y = (torch.rand(B, K) < 0.15).float() * mk.float()
    idcg = torch.ones(B)
    edge, dup, same_cat = build_batch_edges_and_dup(bs, em, bz, cat, cp, f5, fr, mk, pure_content=True)
    assert edge[..., 14].abs().max().item() == 0.0 and edge[..., 15].abs().max().item() == 0.0
    nx = torch.cat([torch.randn(B, K, Dn), dup], dim=-1)

    for arch in ("wcat_tx", "pair_mlp", "pair_tx"):
        for zm in ("wcat_fw_subcell", "fresh_warm"):
            m = MetaV5cWhiteCat(Dn + 5, 16, arch=arch, zero_mode=zm, d_model=64, n_layers=2, n_heads=4, tabm_k=8, drop=0.1, cp_shield=True)
            s0 = m(bs, nx, edge, mk, fr, same_cat, cp_s=cp)
            assert (s0 - bs).abs().max().item() < 1e-6
            with torch.no_grad():
                m.tabm_w.normal_(0.0, 0.2)
            s1 = m(bs, nx, edge, mk, fr, same_cat, cp_s=cp)
            d1 = s1 - bs
            if zm == "wcat_fw_subcell":
                for b in range(B):
                    assert abs(d1[b, 0].item()) < 1e-6
                    for c in cat[b, mk[b]].unique():
                        for fv in (False, True):
                            cm = mk[b] & (cat[b] == c) & (fr[b] == fv)
                            if cm.sum() == 1:
                                assert abs(d1[b, cm].item()) < 1e-5
                            elif cm.sum() >= 2:
                                assert abs(d1[b, cm].sum().item()) < 1e-4
            sk = m(bs, nx, edge, mk, fr, same_cat, cp_s=cp, return_members=True)
            loss = sum(
                lambda_ndcg_loss(sk[..., j], y, mk, idcg, qsm_w=0.80) + 0.20 * within_cat_qsm_loss(sk[..., j], y, mk, same_cat)
                for j in range(8)
            ) / 8.0
            loss.backward()
            gn = sum(p.grad.norm().item() for p in m.parameters() if p.grad is not None)
            assert torch.isfinite(loss).item() and gn > 0
            print(f"[UNIT-TEST OK] {arch:8s} | {zm:15s} | loss={loss.item():.4f} gn={gn:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit-test", action="store_true")
    ap.add_argument("--arch", choices=("pair_tx", "pair_mlp", "wcat_tx"), default="wcat_tx")
    ap.add_argument("--zero-mode", choices=("fresh_warm", "fresh_warm_cp0", "wcat_zero_sum", "wcat_fw_subcell", "feed_mean"), default="wcat_fw_subcell")
    ap.add_argument("--base-val", type=Path)
    ap.add_argument("--base-fwd", type=Path, default=None)
    ap.add_argument("--base-test", type=Path)
    ap.add_argument("--cp-val", type=Path)
    ap.add_argument("--cp-test", type=Path)
    ap.add_argument("--extra-val", type=Path, nargs="*", default=[])
    ap.add_argument("--extra-test", type=Path, nargs="*", default=[])
    ap.add_argument("--feed-ctx-val", type=Path, default=None)
    ap.add_argument("--feed-ctx-test", type=Path, default=None)
    ap.add_argument("--behav-encoder", type=Path, default=None)
    ap.add_argument("--nn-dir", type=Path, default=Path("/content/avito/artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("/content/avito/data/competition"))
    ap.add_argument("--f32-dir", type=Path, default=Path("/content/avito/data_ext/f32"))
    ap.add_argument("--output", type=Path)
    ap.add_argument("--topk", type=int, default=160)
    ap.add_argument("--m-min", type=int, default=100)
    ap.add_argument("--d-model", type=int, default=96)
    ap.add_argument("--n-layers", type=int, default=3)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--tabm-k", type=int, default=8)
    ap.add_argument("--drop", type=float, default=0.48)
    ap.add_argument("--max-delta", type=float, default=0.25)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--n-seeds", type=int, default=4)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--wd", type=float, default=0.50)
    ap.add_argument("--qsm-w", type=float, default=0.80)
    ap.add_argument("--within-cat-w", type=float, default=0.20)
    ap.add_argument("--delta-l2", type=float, default=0.02)
    ap.add_argument("--stop-metric", choices=("qsm", "last", "ndcg"), default="qsm")
    ap.add_argument("--batch-feeds", type=int, default=48)
    ap.add_argument("--cp-shield", action="store_true", default=True)
    ap.add_argument("--pure-content-inputs", action="store_true", default=True)
    ap.add_argument("--fullval-test", action="store_true", default=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    if a.unit_test:
        _unit_test()
        return

    t0 = time.time()
    a.output.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    amp_dtype = (torch.bfloat16 if torch.cuda.get_device_capability(dev)[0] >= 8 else torch.float16) if dev.type == "cuda" else torch.float32
    use_amp = (dev.type == "cuda")
    use_scaler = use_amp and (amp_dtype == torch.float16)

    def load_split(split: str, base_p: Path, cp_p: Path, ex_ps: list[Path]):
        sd = a.nn_dir / split
        base_s = np.load(base_p).astype(np.float32)
        cp_s = np.load(cp_p).astype(np.float32)
        m = np.load(sd / "m.npy").astype(np.int32)
        cat = np.load(sd / "category_id.npy").astype(np.int32)
        ei = np.load(sd / "item_id__embedding_idx.npy").astype(np.int64)
        fr = (np.load(sd / "st_ic.npy") == 0)
        y = np.load(sd / "target.npy").astype(np.float32) if (sd / "target.npy").exists() else None
        f5 = np.column_stack([
            np.load(a.f32_dir / f"{split}_f{k}.npy").astype(np.float32)
            if (a.f32_dir / f"{split}_f{k}.npy").exists()
            else np.load(sd / f"f{k}.npy").astype(np.float32)
            for k in (1, 2, 3, 4, 5)
        ])
        parts = [f5]
        for p in ex_ps:
            arr = np.load(p).astype(np.float32)
            if arr.ndim == 1:
                arr = arr[:, None]
            parts.append(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0))
        ex = np.hstack(parts).astype(np.float32)
        emb = open_emb(a.data_dir / split)
        return base_s, cp_s, ex, f5, fr, cat, emb, ei, m, y

    vb, vcp, vex, vf5, vfr, vcat, vemb, vei, vm, vy = load_split("val", a.base_val, a.cp_val, a.extra_val)
    vf_base = np.load(a.base_fwd).astype(np.float32) if (a.base_fwd and a.base_fwd.exists()) else vb
    # For pure-content inputs, strip col 4 (fresh_rate) and col 9 (cp_nonzero_rate) from fctx10!
    fctx_cols = [0, 1, 2, 3, 5, 6, 7, 8] if a.pure_content_inputs else list(range(10))
    v_fctx = np.nan_to_num(np.load(a.feed_ctx_val).astype(np.float32), nan=0.0)[:, fctx_cols] if a.feed_ctx_val else None
    t_fctx = np.nan_to_num(np.load(a.feed_ctx_test).astype(np.float32), nan=0.0)[:, fctx_cols] if a.feed_ctx_test else None
    b_enc_ck = torch.load(a.behav_encoder, map_location="cpu", weights_only=False) if (a.behav_encoder and a.behav_encoder.exists()) else None

    @torch.no_grad()
    def encode_behav_split(emb_mm, ei_arr, cat_arr):
        if b_enc_ck is None:
            return None
        from train_collab_item2vec_gpu import BehavioralContentEncoder
        b_enc = BehavioralContentEncoder(d_hid=int(b_enc_ck["d_hid"]), d_out=int(b_enc_ck["d_out"]), use_id=False).to(dev)
        b_enc.load_state_dict(b_enc_ck["pure_state"], strict=False)
        b_enc.eval()
        N = len(ei_arr)
        out = np.zeros((N, int(b_enc_ck["d_out"])), dtype=np.float16)
        for s in range(0, N, 65536):
            e = min(N, s + 65536)
            eic = ei_arr[s:e]; ok = eic >= 0
            em = np.asarray(emb_mm[np.maximum(eic, 0)], dtype=np.float32) * (1.0 / 127.0)
            em /= np.maximum(np.linalg.norm(em, axis=1, keepdims=True), 1e-6)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                z = b_enc.encode_pure(torch.from_numpy(em).to(dev), torch.from_numpy(cat_arr[s:e].astype(np.int64)).to(dev)).float().cpu().numpy()
            out[s:e] = (z * ok[:, None].astype(np.float32)).astype(np.float16)
        del b_enc
        return out

    v_bz = encode_behav_split(vemb, vei, vcat)
    elig_v = vm >= a.m_min
    print(f"[Meta-v5c:{a.arch}|{a.zero_mode}] K={a.topk} m_min={a.m_min} elig={elig_v.sum()}/{len(vm)} d_ex={vex.shape[1]} wc_w={a.within_cat_w} pure={a.pure_content_inputs} lr={a.lr}", flush=True)
    vd = build_topk_v5c_compact(vb, vex, vf5, vcp, vfr, vcat, vemb, vei, vm, vy, behav_z=v_bz, K=a.topk, pure_content=a.pure_content_inputs)
    vd_fwd = build_topk_v5c_compact(vf_base, vex, vf5, vcp, vfr, vcat, vemb, vei, vm, vy, behav_z=v_bz, K=a.topk, pure_content=a.pure_content_inputs) if a.base_fwd else vd
    del vex, vf5, vcat, vemb, vei, v_bz, vcp, vfr
    gc.collect()

    d_fctx = 0 if v_fctx is None else v_fctx.shape[1]
    d_node = vd["node"].shape[-1] + 5 + d_fctx

    def prep_batch(d, fctx_arr, f_mu, f_sd, idx):
        bs_g = torch.from_numpy(d["top_base"][idx]).to(dev)
        em_g = torch.from_numpy(d["top_em"][idx]).to(dev)
        bz_g = torch.from_numpy(d["top_bz"][idx]).to(dev) if d["top_bz"] is not None else None
        cat_g = torch.from_numpy(d["top_cat"][idx]).to(dev)
        cp_g = torch.from_numpy(d["top_cp"][idx]).to(dev)
        f5_g = torch.from_numpy(d["top_f5"][idx]).to(dev).float()
        fr_g = torch.from_numpy(d["top_fresh"][idx]).to(dev)
        mk_g = torch.from_numpy(d["top_mask"][idx]).to(dev)
        edge_g, dup_g, same_cat = build_batch_edges_and_dup(bs_g, em_g, bz_g, cat_g, cp_g, f5_g, fr_g, mk_g, pure_content=a.pure_content_inputs)
        nx = torch.from_numpy(d["node"][idx]).to(dev).float()
        if fctx_arr is not None:
            fc_n = np.clip((fctx_arr[idx] - f_mu) / f_sd, -5.0, 5.0).astype(np.float32)
            nx_g = torch.cat([nx, dup_g, torch.from_numpy(fc_n).to(dev).unsqueeze(1).expand(-1, a.topk, -1)], dim=-1)
        else:
            nx_g = torch.cat([nx, dup_g], dim=-1)
        return bs_g, nx_g, edge_g, mk_g, fr_g, same_cat, cp_g

    @torch.no_grad()
    def predict(model, d, fctx_arr, f_mu, f_sd, full_base, fids):
        model.eval()
        out = full_base.copy()
        if len(fids) == 0:
            return out
        bs_p = 128 if a.topk <= 64 else (64 if a.topk <= 128 else 48)
        for s in range(0, len(fids), bs_p):
            idx = fids[s:s + bs_p]
            bs_g, nx_g, ex_g, mk_g, fr_g, sc_g, cp_g = prep_batch(d, fctx_arr, f_mu, f_sd, idx)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                pr = model(bs_g, nx_g, ex_g, mk_g, fr_g, sc_g, cp_s=cp_g, return_members=False).float().cpu().numpy()
            for bi, f in enumerate(idx):
                mk = d["top_mask"][f]
                out[d["top_idx"][f, mk]] = pr[bi, mk]
        return out

    def fit_one(d_use, base_use, tr_i, ev_i, seed, fixed_epochs: int | None = None):
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        f_mu = v_fctx[tr_i].mean(0, keepdims=True) if v_fctx is not None else None
        f_sd = np.maximum(v_fctx[tr_i].std(0, keepdims=True), 1e-4) if v_fctx is not None else None
        model = MetaV5cWhiteCat(
            d_node, 16, arch=a.arch, zero_mode=a.zero_mode, d_model=a.d_model, n_layers=a.n_layers,
            n_heads=a.n_heads, tabm_k=a.tabm_k, drop=a.drop, max_delta=a.max_delta, cp_shield=a.cp_shield,
        ).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
        tot_ep = fixed_epochs if fixed_epochs is not None else a.epochs
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(tot_ep, 1))
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        ev_mask = np.zeros(len(vm), dtype=bool)
        if ev_i is not None:
            ev_mask[ev_i] = True
        best_score, best_ep, best_st = -1e9, tot_ep, None
        bs_tr = a.batch_feeds if a.topk <= 64 else min(a.batch_feeds, 32 if a.topk <= 128 else 24)
        for ep in range(1, tot_ep + 1):
            model.train()
            perm = rng.permutation(tr_i)
            for s in range(0, len(perm), bs_tr):
                idx = perm[s:s + bs_tr]
                bs_g, nx_g, ex_g, mk_g, fr_g, sc_g, cp_g = prep_batch(d_use, v_fctx, f_mu, f_sd, idx)
                yy_g = torch.from_numpy(d_use["top_y"][idx]).to(dev)
                id_g = torch.from_numpy(d_use["idcg_full"][idx]).to(dev)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    sk = model(bs_g, nx_g, ex_g, mk_g, fr_g, sc_g, cp_s=cp_g, return_members=True).float()
                    loss = sum(
                        lambda_ndcg_loss(sk[..., j], yy_g, mk_g, id_g, qsm_w=a.qsm_w)
                        + (a.within_cat_w * within_cat_qsm_loss(sk[..., j], yy_g, mk_g, sc_g) if a.within_cat_w > 0.0 else 0.0)
                        for j in range(a.tabm_k)
                    ) / float(a.tabm_k)
                    if a.delta_l2 > 0.0:
                        d_m = (sk - bs_g.unsqueeze(-1)) * mk_g.float().unsqueeze(-1)
                        loss = loss + a.delta_l2 * d_m.pow(2).sum() / mk_g.float().sum().clamp_min(1.0) / float(a.tabm_k)
                if not torch.isfinite(loss):
                    continue
                if use_scaler:
                    scaler.scale(loss).backward(); scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt); scaler.update()
                else:
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            sched.step()
            if fixed_epochs is not None or a.stop_metric == "last" or ev_i is None:
                if ep == tot_ep:
                    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}; best_ep = ep
            else:
                ev_p = predict(model, d_use, v_fctx, f_mu, f_sd, base_use, ev_i)
                nde, _, qe = eval_full_ndcg_hit1(ev_p, vy, vm, ev_mask)
                cur = -qe if a.stop_metric == "qsm" else nde
                if cur > best_score:
                    best_score = cur; best_ep = ep
                    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_st)
        return model, f_mu, f_sd, best_ep

    nd0, h10, q0 = eval_full_ndcg_hit1(vb, vy, vm)
    ts_v = np.load(a.nn_dir / "val/timestamp.npy")
    late_m = ts_v >= np.quantile(ts_v, 0.80)
    ndl0, _, ql0 = eval_full_ndcg_hit1(vf_base, vy, vm, late_m)
    print(f"[Meta-v5c BASE] ALL={nd0:.5f} H1={h10:.5f} Q={q0:.5f} | LIVE_FWD LATE={ndl0:.5f} Qlf={ql0:.5f}", flush=True)

    tr_f = np.flatnonzero((~late_m) & elig_v); ev_f = np.flatnonzero(late_m & elig_v)
    fwd_d = np.zeros_like(vf_base, dtype=np.float64)
    for sd in range(a.n_seeds):
        mf, fmu, fsd, _ = fit_one(vd_fwd, vf_base, tr_f, ev_f, 700 + sd * 17)
        fwd_d += (predict(mf, vd_fwd, v_fctx, fmu, fsd, vf_base, ev_f) - vf_base) / float(a.n_seeds)
        del mf
    fwd_p = vf_base.astype(np.float64) + fwd_d
    ndl1, _, ql1 = eval_full_ndcg_hit1(fwd_p.astype(np.float32), vy, vm, late_m)
    print(f"[Meta-v5c FWD ] LATE={ndl1:.5f} ({ndl1-ndl0:+.5f}) Qlf={ql1:.5f} ({ql1-ql0:+.5f})", flush=True)
    if vd_fwd is not vd:
        del vd_fwd; gc.collect()

    folds = make_seed42_user_folds(np.load(a.nn_dir / "val/user_id.npy"), np.load(a.nn_dir / "val/feed_id.npy"), 5)
    vco = np.r_[0, np.cumsum(vm, dtype=np.int64)]
    oof_v = vb.copy().astype(np.float64)
    saved_5f, best_eps = [], []
    for fl in range(5):
        ti = np.flatnonzero((folds != fl) & elig_v); ei = np.flatnonzero((folds == fl) & elig_v)
        fd = np.zeros_like(vb, dtype=np.float64)
        for sd in range(a.n_seeds):
            mk, fmu, fsd, bep = fit_one(vd, vb, ti, ei, 900 + fl * 31 + sd * 11)
            best_eps.append(bep)
            fd += (predict(mk, vd, v_fctx, fmu, fsd, vb, ei) - vb) / float(a.n_seeds)
            saved_5f.append(({k: v.detach().cpu().clone() for k, v in mk.state_dict().items()}, fmu, fsd))
            del mk
        fv = vb.astype(np.float64) + fd
        ev_all_fold = (folds == fl)
        nd_b, _, qb = eval_full_ndcg_hit1(vb, vy, vm, ev_all_fold)
        nd_f, _, qf = eval_full_ndcg_hit1(fv.astype(np.float32), vy, vm, ev_all_fold)
        print(f"  fold {fl}: {nd_b:.5f} -> {nd_f:.5f} ({nd_f-nd_b:+.5f}) | dQ={qf-qb:+.5f} (ep={np.mean(best_eps[-a.n_seeds:]):.1f})", flush=True)
        for f in ei:
            s, e = int(vco[f]), int(vco[f + 1])
            oof_v[s:e] = fv[s:e]

    saved_fv = []
    fv_ep = max(2, int(round(np.mean(best_eps))))
    if a.fullval_test:
        all_tr = np.flatnonzero(elig_v)
        for sd in range(a.n_seeds):
            mk, fmu, fsd, _ = fit_one(vd, vb, all_tr, None, 1900 + sd * 23, fixed_epochs=fv_ep)
            saved_fv.append(({k: v.detach().cpu().clone() for k, v in mk.state_dict().items()}, fmu, fsd))
            del mk

    del vd; gc.collect(); torch.cuda.empty_cache()

    tb, tcp, tex, tf5, tfr, tcat, temb, tei, tm, _ = load_split("test", a.base_test, a.cp_test, a.extra_test)
    tco = np.r_[0, np.cumsum(tm, dtype=np.int64)]
    d_5f = np.zeros_like(tb, dtype=np.float64); d_fv = np.zeros_like(tb, dtype=np.float64)
    model_inf = MetaV5cWhiteCat(
        d_node, 16, arch=a.arch, zero_mode=a.zero_mode, d_model=a.d_model, n_layers=a.n_layers,
        n_heads=a.n_heads, tabm_k=a.tabm_k, drop=a.drop, max_delta=a.max_delta, cp_shield=a.cp_shield,
    ).to(dev)
    for fs in range(0, len(tm), 4096):
        fe = min(len(tm), fs + 4096)
        rs, re = int(tco[fs]), int(tco[fe])
        tm_c = tm[fs:fe]; elig_c = np.flatnonzero(tm_c >= a.m_min)
        if len(elig_c) == 0:
            continue
        tb_c = tb[rs:re]
        tbz_c = encode_behav_split(temb, tei[rs:re], tcat[rs:re])
        td_c = build_topk_v5c_compact(tb_c, tex[rs:re], tf5[rs:re], tcp[rs:re], tfr[rs:re], tcat[rs:re], temb, tei[rs:re], tm_c, None, behav_z=tbz_c, K=a.topk, pure_content=a.pure_content_inputs)
        tfctx_c = t_fctx[fs:fe] if t_fctx is not None else None
        for st_d, fmu, fsd in saved_5f:
            model_inf.load_state_dict(st_d)
            d_5f[rs:re] += (predict(model_inf, td_c, tfctx_c, fmu, fsd, tb_c, elig_c) - tb_c) / float(len(saved_5f))
        for st_d, fmu, fsd in saved_fv:
            model_inf.load_state_dict(st_d)
            d_fv[rs:re] += (predict(model_inf, td_c, tfctx_c, fmu, fsd, tb_c, elig_c) - tb_c) / float(len(saved_fv))
        del td_c, tbz_c

    test_5f = tb.astype(np.float64) + d_5f
    np.save(a.output / "test_5f.npy", test_5f.astype(np.float32))
    if a.fullval_test and saved_fv:
        test_fv = tb.astype(np.float64) + d_fv
        np.save(a.output / "test_fullval.npy", test_fv.astype(np.float32))
        test_out = 0.50 * test_5f + 0.50 * test_fv
    else:
        test_out = test_5f

    oof_v = oof_v.astype(np.float32); test_out = test_out.astype(np.float32)
    nd1, h11, q1 = eval_full_ndcg_hit1(oof_v, vy, vm)
    par_tp = 100.0 * float((test_out - tb).std() / max(float((oof_v - vb).std()), 1e-8))
    print(f"[Meta-v5c:{a.arch}|{a.zero_mode} 5-FOLD] ALL={nd1:.5f} ({nd1-nd0:+.5f}) H1={h11:.5f} ({h11-h10:+.5f}) Q={q1:.5f} ({q1-q0:+.5f}) | dz_par={par_tp:.1f}% | {time.time()-t0:.1f}s", flush=True)
    np.save(a.output / "val_oof.npy", oof_v)
    np.save(a.output / "test_pred.npy", test_out)
    np.save(a.output / "val_fwd_late.npy", fwd_p.astype(np.float32))
    (a.output / "summary.json").write_text(json.dumps({
        "arch": a.arch, "zero_mode": a.zero_mode, "topk": a.topk, "m_min": a.m_min,
        "within_cat_w": a.within_cat_w, "pure_content": a.pure_content_inputs,
        "base_all": round(nd0, 5), "oof_all": round(nd1, 5),
        "d_all": round(nd1 - nd0, 5), "d_h1": round(h11 - h10, 5), "d_q": round(q1 - q0, 5),
        "d_fwd_late": round(ndl1 - ndl0, 5), "d_fwd_qlf": round(ql1 - ql0, 5),
        "dz_par_pct": round(par_tp, 1), "mean_best_ep": round(float(np.mean(best_eps)), 2),
    }, indent=2))


if __name__ == "__main__":
    main()
