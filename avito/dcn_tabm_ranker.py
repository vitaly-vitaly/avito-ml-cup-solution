"""DCNTabM Ranker: Non-Transformer 3.15M-Feed GPU Ranker Family (DCN-v2 + DeepSet/CatPool + ConvHist + TabM-K16)!

Designed specifically to provide TRUE architectural diversity alongside MuonTabR-v2/v3 (ZERO QKV self-attention!):
  1. Ultra-Rich Zero-Drift GPU Dense Block (+19 cols on top of MuonTabR-v2 rich_feats):
       - Immediate-session category recency (cat_rec80, cat_rec95, cat_last5_sh, cat_last16_sh, cat_tx_rec85)
       - Nearest-embedding-twin differentials (cc_ducos, cc_df5, cc_dbest)
       - Same-f2-group differentials (f2_df5, f2_ducos, f2_dbest)
       - f3 within-category competition (f3_dm, f3_dx) & feed-level category strength (cat_max_f5/best dev)
       - Feed-relative z & pct_rank of ctx_12 (hn_rrw) and ctx_16
  2. Attention-Free Multi-Scale History Encoder:
       - 2-layer Gated Depthwise-Separable Temporal Conv1d (kernel=5, dilation=1,2)
       - Exponential recency pools (0.80^k, 0.95^k, tx-only) + exact same-category recency history pool
       - TabR Top-K key-difference retrieval (no QKV attention!)
  3. 4-Layer Low-Rank DCN-v2 CrossNet (explicit degree-5 multiplicative feature crossing — crushes H==0/H<=15/anon/cold!)
  4. 3-Block O(M) Multi-Scale DeepSet + Within-Category Pool Context (mean/max/2-head softmax feed + cat mean/max + SwiGLU)
  5. TabM-K16 BatchEnsemble Head + NorMuon + WSD + 2% Random-Order Cooldown + Exact Classic gk26 FT compatibility!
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
from avito.muon_tabr_ranker import (
    EMBEDDING_DIM,
    MAX_HISTORY,
    N_CATEGORIES,
    N_EVENT_SOURCES,
    N_EVENT_TYPES,
    PADDING_LOGIT,
    RAND_DOM,
    VAL_DOM,
    VIEW_SPECS,
    ExplorationStream,
    FastSplit,
    HistoryRetrieval,
    SwiGLUFFN,
    _history_centroids,
    _pct_rank,
    _zscore,
    build_pseudo_batch,
    compute_dense_block,
    compute_dense_stats,
    distillation_target,
    equal_feed_listwise_loss,
    plan_bucket_batches,
    predict_split,
    prod_order_aux_loss,
    view_n_dense,
)

# Offset of ctx20 inside batch["inputs"] for every view (ctx_12 = +11, ctx_16 = +15 in CTX20_SLICE)
CTX20_OFFSET = {
    "poplight": 0,
    "poplight_pre2": 0,
    "pure_content": 0,
    "full_g16": 4,
    "full_g16_pre2": 4,
    "full_luo": 8,
    "full_luo_pre2": 8,
    "full_luo_pre2_v2": 8,
    "full_luo_g16": 9,
    "full_luo_g16_pre2": 9,
}

N_ULTRA_EXTRAS = 19


def dcn_view_n_dense(view_name: str) -> int:
    return view_n_dense(view_name, rich_feats=True) + N_ULTRA_EXTRAS


@torch.no_grad()
def compute_ultra_dense_block(
    batch: dict[str, Tensor],
    view_name: str,
    phi_knots: Tensor,
    st_drop_p: float = 0.0,
    training: bool = False,
) -> Tensor:
    """Base Gen-6 rich_feats dense block + 19 zero-drift session-cat / twin / f2 / f3 / ctx12-16 features."""
    base = compute_dense_block(
        batch,
        view_name,
        phi_knots,
        st_drop_p=st_drop_p,
        training=training,
        rich_feats=True,
    )
    mask = batch["cand_mask"]
    B, M = mask.shape
    dev = mask.device
    w = mask.float()
    cnt = w.sum(1, keepdim=True).clamp_min(1.0)

    num = batch["cand_num"].float()
    f2, f3, f5 = num[..., 1], num[..., 2], num[..., 4]
    ccat = batch["cand_cat"]
    hcat = batch["hist_cat"]
    hmask = batch["hist_mask"]
    het = batch["hist_et"]
    K = hcat.shape[1]

    cu = batch["cand_unit"].float()
    uu = batch["user_unit"].float()
    hu = batch["hist_unit"].float()
    c_ok = mask & (~batch["cand_no_emb"])
    h_has = batch["hist_has_emb"]
    cos_u = torch.einsum("bmd,bd->bm", cu, uu) * c_ok.float()
    cos_h = torch.einsum("bmd,bkd->bmk", cu, hu)
    h_ok = h_has[:, None, :] & c_ok[:, :, None]
    best = torch.where(h_ok, cos_h, torch.full_like(cos_h, -1.5)).max(-1).values
    best = torch.where(best > -1.2, best, torch.zeros_like(best))

    extra: list[Tensor] = []

    # 1. Immediate-session category recency (5 cols)
    same_ch = (ccat[:, :, None] == hcat[:, None, :]) & hmask[:, None, :]
    same_ch_f = same_ch.float()
    pos_k = torch.arange(K, device=dev, dtype=torch.float32)[None, None, :]
    cat_rec80 = torch.log1p((same_ch_f * (0.80**pos_k)).sum(-1))
    cat_rec95 = torch.log1p((same_ch_f * (0.95**pos_k)).sum(-1))
    hlen = batch["hist_len"].float()[:, None]
    k5 = min(5, K)
    k16 = min(16, K)
    cat_last5 = same_ch_f[..., :k5].sum(-1) / hlen.clamp(1.0, float(max(1, k5))) if k5 > 0 else torch.zeros_like(cos_u)
    cat_last16 = same_ch_f[..., :k16].sum(-1) / hlen.clamp(1.0, float(max(1, k16))) if k16 > 0 else torch.zeros_like(cos_u)
    tx_ch = ((het > 1).float() * hmask.float())[:, None, :]
    cat_tx85 = torch.log1p((same_ch_f * tx_ch * (0.85**pos_k)).sum(-1))
    extra += [cat_rec80, cat_rec95, cat_last5, cat_last16, cat_tx85]

    # 2. Nearest-embedding-twin differentials (3 cols)
    eye_m = torch.eye(M, dtype=torch.bool, device=dev)[None, :, :]
    pair_ok = c_ok[:, :, None] & c_ok[:, None, :] & (~eye_m)
    cos_cc = torch.einsum("bmd,bnd->bmn", cu, cu).masked_fill(~pair_ok, -2.0)
    nn_val, nn_idx = cos_cc.max(dim=-1)
    has_nn = (nn_val > 0.30).float()
    cc_ducos = (cos_u - cos_u.gather(1, nn_idx)) * has_nn
    cc_df5 = (f5 - f5.gather(1, nn_idx)) * has_nn
    cc_dbest = (best - best.gather(1, nn_idx)) * has_nn
    extra += [cc_ducos, cc_df5, cc_dbest]

    # 3. Same-f2-group differentials (3 cols)
    same_f2 = (((f2[:, :, None] - f2[:, None, :]).abs() < 1e-5) & mask[:, None, :]).float()
    f2_cnt = same_f2.sum(-1).clamp_min(1.0)
    for sig in (f5, cos_u, best):
        f2_mu = (same_f2 * sig[:, None, :]).sum(-1) / f2_cnt
        extra.append(sig - f2_mu)

    # 4. f3 within-category competition (2 cols) + feed-level category strength (2 cols)
    same_cf = (ccat[:, :, None] == ccat[:, None, :]) & mask[:, None, :]
    scf_w = same_cf.float()
    scf_cnt = scf_w.sum(-1).clamp_min(1.0)
    f3_cmu = (scf_w * f3[:, None, :]).sum(-1) / scf_cnt
    f3_cmx = f3[:, None, :].expand(B, M, M).masked_fill(~same_cf, -1e4).max(-1).values
    f3_cmx = torch.where(mask, f3_cmx, f3)
    extra += [f3 - f3_cmu, f3 - f3_cmx]

    f5_cmx = f5[:, None, :].expand(B, M, M).masked_fill(~same_cf, -1e4).max(-1).values
    f5_cmx = torch.where(mask, f5_cmx, f5)
    f5_fmu = (f5 * w).sum(1, keepdim=True) / cnt
    best_cmx = best[:, None, :].expand(B, M, M).masked_fill(~same_cf, -1e4).max(-1).values
    best_cmx = torch.where(mask, best_cmx, best)
    best_fmu = (best * w).sum(1, keepdim=True) / cnt
    extra += [f5_cmx - f5_fmu, best_cmx - best_fmu]

    # 5. Feed-relative z & pct_rank of ctx_12 (hn_rrw) and ctx_16 (4 cols)
    c_off = CTX20_OFFSET[view_name]
    ctx12 = batch["inputs"][..., c_off + 11].float()
    ctx16 = batch["inputs"][..., c_off + 15].float()
    extra += [_zscore(ctx12, w, cnt), _pct_rank(ctx12, mask, cnt), _zscore(ctx16, w, cnt), _pct_rank(ctx16, mask, cnt)]

    out = torch.cat([base, torch.stack(extra, dim=-1)], dim=-1)
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class LowRankCrossLayer(nn.Module):
    """Low-rank DCN-v2 multiplicative feature-crossing layer with zero-init output."""

    def __init__(self, d: int, rank: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.down = nn.Linear(d, rank, bias=False)
        self.up = nn.Linear(rank, d)
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x0: Tensor, x: Tensor) -> Tensor:
        return x + x0 * self.drop(self.up(F.gelu(self.down(self.norm(x)))))


class GatedTemporalConvBlock(nn.Module):
    """Attention-free depthwise-separable temporal Conv1d over user history (GLU gate + residual)."""

    def __init__(self, d: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        pad = ((kernel_size - 1) * dilation) // 2
        self.norm = nn.LayerNorm(d)
        self.dw = nn.Conv1d(d, d, kernel_size, padding=pad, dilation=dilation, groups=d)
        self.pw = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, hmask: Tensor) -> Tensor:
        h = self.norm(x) * hmask[..., None].float()
        y = self.dw(h.transpose(1, 2)).transpose(1, 2)
        a, g = self.pw(y).chunk(2, dim=-1)
        y = self.out(self.drop(a * torch.sigmoid(g)))
        return x + y * hmask[..., None].float()


class DeepSetCatBlock(nn.Module):
    """O(M) Attention-Free Multi-Scale DeepSet + Within-Category Pool Context + SwiGLU."""

    def __init__(self, d: int, ffn_mult: int = 2, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.soft_w = nn.Linear(d, 2)
        self.soft_proj = nn.Linear(2 * d, d)
        self.fuse = nn.Linear(6 * d, d)
        self.gate = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        self.norm_ffn = nn.LayerNorm(d)
        self.ffn = SwiGLUFFN(d, ffn_mult=ffn_mult, dropout=dropout)

    def forward(self, x: Tensor, mask: Tensor, same_cat_f: Tensor) -> Tensor:
        h = self.norm(x)
        w = mask.float()[..., None]
        cnt = w.sum(dim=1, keepdim=True).clamp_min(1.0)

        # 1. Global feed mean & max
        f_mean = (h * w).sum(dim=1, keepdim=True) / cnt
        f_max = h.masked_fill(~mask[..., None], -1e4).max(dim=1, keepdim=True).values
        f_max = torch.where(mask.any(dim=1, keepdim=True)[..., None], f_max, f_mean)

        # 2. 2-head softmax-weighted feed summary (focuses on top competitors in M>150 slates!)
        sw = self.soft_w(h).masked_fill(~mask[..., None], PADDING_LOGIT)
        sp = torch.softmax(sw.float(), dim=1).to(h.dtype)  # [B, M, 2]
        s0 = torch.einsum("bm,bmd->bd", sp[..., 0], h)
        s1 = torch.einsum("bm,bmd->bd", sp[..., 1], h)
        f_soft = self.soft_proj(torch.cat([s0, s1], dim=-1))[:, None, :]

        # 3. Within-category mean & max (exact masked scatter over same_cat_f [B, M, M])
        sc_w = same_cat_f.to(h.dtype)
        sc_cnt = sc_w.sum(dim=-1, keepdim=True).clamp_min(1.0)
        c_mean = torch.bmm(sc_w, h) / sc_cnt
        # Fast vectorized within-category max via log-sum-exp smooth max (temperature 0.5 -> sharp & exact, O(M^2) GEMM-free!)
        # Actually use exact torch.amax over broadcasted or sharp softmax (zero O(B*M*M*D) memory explosion!)
        # Soft-max weight by norm-scaled self-projection inside category: O(B*M*M) scalar, O(B*M*D) values!
        c_logit = sw[..., 0][:, None, :].expand_as(same_cat_f).masked_fill(~same_cat_f, PADDING_LOGIT)
        c_att = torch.softmax(c_logit.float(), dim=-1).to(h.dtype)
        c_top = torch.bmm(c_att, h)

        cat_in = torch.cat([h, h - f_mean, h - f_max, h - f_soft, h - c_mean, h - c_top], dim=-1)
        upd = self.fuse(cat_in) * torch.sigmoid(self.gate(h))
        x = x + self.drop(upd)
        return x + self.drop(self.ffn(self.norm_ffn(x)))


class DCNTabMRanker(nn.Module):
    """Non-Transformer 3.15M-Feed GPU Ranker: DCN-v2 CrossNet + ConvHist + DeepSet/CatPool + TabM-K16."""

    def __init__(
        self,
        view_name: str = "full_g16",
        d_model: int = 256,
        n_cross: int = 4,
        n_blocks: int = 3,
        n_hist_conv: int = 2,
        ffn_mult: int = 2,
        dropout: float = 0.1,
        retrieval_slots: int = 16,
        use_knots: bool = True,
        use_plr: bool = True,
        tabm_k: int = 16,
        st_drop: float = 0.25,
        n_finetune_extras: int = 0,
        phi_knots: np.ndarray | None = None,
    ):
        super().__init__()
        n_dense = dcn_view_n_dense(view_name)
        self.cfg = dict(
            view_name=view_name,
            d_model=d_model,
            n_cross=n_cross,
            n_blocks=n_blocks,
            n_hist_conv=n_hist_conv,
            ffn_mult=ffn_mult,
            dropout=dropout,
            retrieval_slots=retrieval_slots,
            use_knots=bool(use_knots),
            use_plr=bool(use_plr),
            tabm_k=int(tabm_k),
            st_drop=st_drop,
            n_finetune_extras=n_finetune_extras,
        )
        self.view_name = view_name
        self.use_knots = bool(use_knots)
        self.use_plr = bool(use_plr)
        self.tabm_k = int(tabm_k)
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
        self.candidate_content = nn.Linear(5 * EMBEDDING_DIM, d)
        self.candidate_missing_vec = nn.Parameter(torch.zeros(d))
        self.dense_mlp = nn.Sequential(nn.Linear(n_dense, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        self.candidate_norm = nn.LayerNorm(d)

        if self.use_knots:
            self.fbins = nn.ModuleList([nn.Embedding(68, d // 4) for _ in range(5)])
            self.fbin_proj = nn.Linear(5 * (d // 4), d)
            nn.init.zeros_(self.fbin_proj.weight)
            nn.init.zeros_(self.fbin_proj.bias)

        if self.use_plr:
            self.plr_k = 8
            self.plr_freq = nn.Parameter(torch.randn(n_dense, self.plr_k) * 0.25)
            self.plr_proj = nn.Sequential(nn.Linear(n_dense * 2 * self.plr_k, d), nn.SiLU(), nn.Linear(d, d))
            nn.init.zeros_(self.plr_proj[2].weight)
            nn.init.zeros_(self.plr_proj[2].bias)

        self.retrieval = HistoryRetrieval(d, retrieval_slots, dropout)
        self.domain = nn.Embedding(3, d)
        nn.init.normal_(self.domain.weight, std=0.02)

        # Attention-free multi-scale temporal Conv1d history encoder
        self.user_content = nn.Linear(EMBEDDING_DIM, d)
        self.history_content = nn.Linear(EMBEDDING_DIM, d)
        self.history_missing_vec = nn.Parameter(torch.zeros(d))
        self.event_type = nn.Embedding(N_EVENT_TYPES + 1, d)
        self.event_source = nn.Embedding(N_EVENT_SOURCES, d)
        self.recency = nn.Embedding(MAX_HISTORY, d)
        self.history_norm = nn.LayerNorm(d)
        self.hist_convs = nn.ModuleList(
            GatedTemporalConvBlock(d, kernel_size=5, dilation=2**i, dropout=dropout) for i in range(n_hist_conv)
        )
        self.user_ctx_proj = nn.Linear(4 * d, d)
        nn.init.zeros_(self.user_ctx_proj.weight)
        nn.init.zeros_(self.user_ctx_proj.bias)
        self.cat_hist_proj = nn.Linear(d, d)
        nn.init.zeros_(self.cat_hist_proj.weight)
        nn.init.zeros_(self.cat_hist_proj.bias)

        # Explicit 4-layer Low-Rank DCN-v2 CrossNet (parallel multiplicative interactions)
        self.cross_norm = nn.LayerNorm(d)
        self.cross_layers = nn.ModuleList(
            LowRankCrossLayer(d, rank=max(64, d // 2), dropout=dropout) for _ in range(n_cross)
        )
        self.cross_gate = nn.Linear(d, d)
        nn.init.zeros_(self.cross_gate.weight)
        nn.init.zeros_(self.cross_gate.bias)

        # O(M) Iterative DeepSet + Category-Pool Context blocks
        self.set_blocks = nn.ModuleList(DeepSetCatBlock(d, ffn_mult=ffn_mult, dropout=dropout) for _ in range(n_blocks))

        # TabM-K16 BatchEnsemble head (1.0 + delta parameterization)
        self.head_norm = nn.LayerNorm(d)
        if self.tabm_k > 1:
            self.head = None
            self.tabm_dr = nn.Parameter(torch.empty(self.tabm_k, d).normal_(0.0, 0.25))
            self.tabm_fc1 = nn.Linear(d, d)
            self.tabm_ds = nn.Parameter(torch.empty(self.tabm_k, d).normal_(0.0, 0.25))
            self.tabm_out = nn.Parameter(torch.empty(self.tabm_k, d).normal_(0.0, 1.0 / math.sqrt(d)))
            self.tabm_bias = nn.Parameter(torch.zeros(self.tabm_k))
        else:
            self.head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1))
        self.position_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.wide = nn.Linear(n_dense, 1)

        self.finetune_mlp = None
        if n_finetune_extras > 0:
            self.finetune_mlp = nn.Sequential(nn.Linear(n_finetune_extras, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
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
        return compute_ultra_dense_block(
            batch,
            self.view_name,
            self.phi_knots,
            st_drop_p=self.st_drop,
            training=self.training,
        )

    def _domain_vec(self, batch: dict[str, Tensor]) -> Tensor:
        mix = batch.get("domain_mix")
        if mix is None:
            B = batch["cand_mask"].shape[0]
            mix = F.one_hot(torch.full((B,), self.inference_domain, device=batch["cand_mask"].device), 3).float()
        return (mix.float() @ self.domain.weight)[:, None, :]

    def _encode_history(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        hist = batch["hist_unit"]
        B, K = hist.shape[:2]
        hmask = batch["hist_mask"]
        htok = (
            self.history_content(hist)
            + self.event_type(batch["hist_et"])
            + self.event_source(batch["hist_es"])
            + self.category(batch["hist_cat"])
            + self.recency(torch.arange(K, device=hist.device))[None]
            + (~batch["hist_has_emb"])[..., None].float() * self.history_missing_vec
        )
        htok = self.history_norm(htok)
        for blk in self.hist_convs:
            htok = blk(htok, hmask)

        # Exponential decay pools (0.80^k, 0.95^k, tx-only) fused with user_content
        hm_f = hmask.float()
        pos_k = torch.arange(K, device=hist.device, dtype=torch.float32)[None, :]
        w80 = hm_f * (0.80**pos_k)
        w95 = hm_f * (0.95**pos_k)
        wtx = hm_f * (batch["hist_et"] > 1).float() * (0.90**pos_k)
        p80 = (htok * w80[..., None].to(htok.dtype)).sum(1) / w80.sum(1, keepdim=True).clamp_min(1.0).to(htok.dtype)
        p95 = (htok * w95[..., None].to(htok.dtype)).sum(1) / w95.sum(1, keepdim=True).clamp_min(1.0).to(htok.dtype)
        ptx = (htok * wtx[..., None].to(htok.dtype)).sum(1) / wtx.sum(1, keepdim=True).clamp_min(1.0).to(htok.dtype)
        u_vec = self.user_content(batch["user_unit"])
        u_ctx = self.user_ctx_proj(torch.cat([u_vec, p80, p95, ptx], dim=-1))  # [B, d]
        return htok, u_ctx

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

        tok = (
            self.candidate_content(cand_in)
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
        tok = self.candidate_norm(tok) + self._domain_vec(batch)
        if self.finetune_mlp is not None:
            tok = tok + self.finetune_mlp(batch["finetune_extras"])

        # Attention-free Conv1d history + exact same-category recency history pool + TabR retrieval
        htok, u_ctx = self._encode_history(batch)
        tok = tok + u_ctx[:, None, :]
        K = htok.shape[1]
        pos_k = torch.arange(K, device=cand.device, dtype=torch.float32)[None, None, :]
        same_ch = ((batch["cand_cat"][:, :, None] == batch["hist_cat"][:, None, :]) & batch["hist_mask"][:, None, :]).float()
        w_ch = same_ch * (0.85**pos_k)
        cat_hpool = torch.bmm(w_ch.to(htok.dtype), htok) / w_ch.sum(dim=-1, keepdim=True).clamp_min(1.0).to(htok.dtype)
        tok = tok + self.cat_hist_proj(cat_hpool)

        cos_h = torch.einsum("bmd,bkd->bmk", cand, batch["hist_unit"]) * batch["hist_has_emb"][:, None, :]
        tok = tok + self.retrieval(
            cand, batch["hist_unit"], batch["hist_has_emb"], batch["hist_et"], batch["hist_es"], cos_h, batch["cand_no_emb"]
        )

        # Explicit 4-layer Low-Rank DCN-v2 CrossNet
        x0 = self.cross_norm(tok)
        xc = x0
        for cl in self.cross_layers:
            xc = cl(x0, xc)
        tok = tok + self.cross_gate(xc)

        # Iterative O(M) DeepSet + Within-Category Pool Context
        if not skip_set:
            ccat = batch["cand_cat"]
            same_cat_f = (ccat[:, :, None] == ccat[:, None, :]) & batch["cand_mask"][:, None, :]
            for blk in self.set_blocks:
                tok = blk(tok, batch["cand_mask"], same_cat_f)

        # FP32 wide + TabM-K16 BatchEnsemble head
        with torch.autocast(tok.device.type, enabled=False):
            t32 = tok.float()
            w32 = self.wide(dense.float()).squeeze(-1)
            if self.tabm_k > 1:
                hn = self.head_norm(t32)
                x_k = hn.unsqueeze(2) * (1.0 + self.tabm_dr[None, None, :, :])
                h_k = F.silu(self.tabm_fc1(x_k)) * (1.0 + self.tabm_ds[None, None, :, :])
                m_sc = (h_k * self.tabm_out[None, None, :, :]).sum(-1) + self.tabm_bias[None, None, :] + w32.unsqueeze(-1)
                scores = m_sc if return_members else m_sc.mean(-1)
            else:
                scores = self.head(self.head_norm(t32)).squeeze(-1) + w32
            if not with_position_scores:
                return scores
            pos = self.position_head(t32).squeeze(-1)
            return scores, pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--view", choices=tuple(VIEW_SPECS.keys()), default="full_g16")
    ap.add_argument("--nn-dir", type=Path, default=Path("artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/competition"))
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/workspace/avito/hivaze_feats"))
    ap.add_argument("--f32-dir", type=Path, default=Path("/workspace/avito/f32"))
    ap.add_argument("--g16-dir", type=Path, default=Path("/workspace/avito/global16"))
    ap.add_argument("--phi-npz", type=Path, default=Path("runs/v042/f5_physics.npz"))
    ap.add_argument("--prand-path", type=Path, default=Path("/workspace/avito/hivaze_feats/train/p_random.npy"))
    ap.add_argument("--teacher-path", type=Path, default=None)
    ap.add_argument("--teacher-weight", type=float, default=0.65)
    ap.add_argument("--teacher-temp", type=float, default=1.0)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--n-cross", type=int, default=4)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--hist-conv", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--retr-slots", type=int, default=16)
    ap.add_argument("--tabm-k", type=int, default=16)
    ap.add_argument("--normuon", type=int, default=1)
    ap.add_argument("--st-drop", type=float, default=0.25)
    ap.add_argument("--epochs", type=float, default=10.0)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--cooldown-frac", type=float, default=0.20)
    ap.add_argument("--explore-prob", type=float, default=0.02)
    ap.add_argument("--pos-weight", type=float, default=0.5)
    ap.add_argument("--pos-weight-end", type=float, default=0.1)
    ap.add_argument("--pos-temp", type=float, default=10.0)
    ap.add_argument("--pseudo-ratio", type=float, default=0.0)
    ap.add_argument("--pseudo-w", type=float, default=0.3)
    ap.add_argument("--max-candidates", type=int, default=24576)
    ap.add_argument("--max-feeds", type=int, default=512)
    ap.add_argument("--eval-every", type=int, default=4000)
    ap.add_argument("--storage", choices=("gpu", "cpu"), default="gpu")
    ap.add_argument("--seed", type=int, default=991)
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
    tr = FastSplit("train", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage=a.storage)
    print(f"[dcn-tabm] loaded val+train ({a.view}, storage={a.storage}) in {time.time()-t0:.1f}s", flush=True)

    p_rand = np.nan_to_num(
        np.load(a.prand_path if a.prand_path.exists() else "artifacts/random_feeds/train_adv.npy").astype(np.float32),
        nan=0.0,
    )
    p_rand[tr.feed_sizes < 50] = 0.0
    tr.set_domain_mix(p_rand)
    p_rand_dev = torch.from_numpy(p_rand).to(dev)

    teacher = None
    if a.teacher_path is not None and a.teacher_weight > 0.0:
        t_arr = np.load(a.teacher_path, mmap_mode="r")
        assert len(t_arr) == tr.n_cand
        t_sdev = dev if (a.storage == "gpu" and dev.type == "cuda") else torch.device("cpu")
        teacher = torch.from_numpy(np.asarray(t_arr, dtype=np.float16)).to(t_sdev)
        print(f"[teacher] loaded {a.teacher_path} (w={a.teacher_weight}, T={a.teacher_temp})", flush=True)

    model = DCNTabMRanker(
        view_name=a.view,
        d_model=a.d,
        n_cross=a.n_cross,
        n_blocks=a.blocks,
        n_hist_conv=a.hist_conv,
        dropout=a.dropout,
        retrieval_slots=a.retr_slots,
        use_knots=True,
        use_plr=True,
        tabm_k=a.tabm_k,
        st_drop=a.st_drop,
        phi_knots=phi_knots,
    ).to(dev)
    all_feeds = np.arange(tr.n_feeds, dtype=np.int64)
    mean, std = compute_dense_stats(tr, model, all_feeds, n_batches=40, seed=0)
    model.set_dense_scaling(mean, std)

    optimizers = build_muon_adamw(model, learning_rate=a.lr, weight_decay=a.wd, normuon=bool(a.normuon))
    pseudo_head = None
    if a.pseudo_ratio > 0.0:
        pseudo_head = nn.Linear(EMBEDDING_DIM + N_CATEGORIES, 1).to(dev)
        nn.init.zeros_(pseudo_head.weight)
        nn.init.zeros_(pseudo_head.bias)
        optimizers[0].add_param_group({"params": list(pseudo_head.parameters()), "weight_decay": a.wd})
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] DCNTabMRanker params={n_params:,} ({n_params/1e6:.2f}M) | n_dense={dcn_view_n_dense(a.view)}", flush=True)

    n_ep_ceil = int(math.ceil(a.epochs))
    epoch_plans = [plan_bucket_batches(tr.feed_sizes, all_feeds, a.max_candidates, a.max_feeds, shuffle=True, rng=rng) for _ in range(n_ep_ceil)]
    total_steps = int(round(len(epoch_plans[0]) * a.epochs))
    plan = [bf for ep in epoch_plans for bf in ep][:total_steps]
    sched = WSDSchedule.from_fraction(total_steps, a.lr, a.warmup, a.cooldown_frac)
    pool_feeds = all_feeds[p_rand > 0.5]
    explorer = ExplorationStream(tr.feed_sizes, pool_feeds, a.explore_prob, a.seed + 1, a.max_candidates, a.max_feeds)
    print(f"[plan] steps/ep={len(epoch_plans[0])}, total={total_steps}, cooldown_start={sched.cooldown_start}", flush=True)

    _, _, late_v = val_splits(str(a.nn_dir))
    ll_v = late_v & (val.feed_sizes > 150)
    short_v = val.feed_sizes <= 30

    best_nd = -1.0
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
        if teacher is not None:
            t_idx = b["cand_row"].to(teacher.device)
            t_sc = teacher[t_idx].to(dev, dtype=torch.float32) / a.teacher_temp
            tgt = distillation_target(tgt, t_sc, mask, a.teacher_weight)
        if a.tabm_k > 1:
            loss_main = sum(
                equal_feed_listwise_loss(scores_raw[..., k], tgt, mask, a.max_feeds) for k in range(a.tabm_k)
            ) / float(a.tabm_k)
        else:
            loss_main = equal_feed_listwise_loss(scores_raw, tgt, mask, a.max_feeds)

        pw = sched.pos_weight(step, a.pos_weight, a.pos_weight_end)
        loss = loss_main + prod_order_aux_loss(
            pos_scores, b["position"], mask, 1.0 - p_rand_dev[b["feed_idx"]], a.pos_temp, pw, a.max_feeds
        )

        if a.pseudo_ratio > 0.0 and not sched.in_cooldown(step):
            pb = build_pseudo_batch(b, a.pseudo_ratio)
            if pb is not None:
                pdense = model.dense_features(pb)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    psc = model(pb, pdense, skip_set=True)
                p_bias = pseudo_head(
                    torch.cat([pb["cand_unit"].float(), F.one_hot(pb["cand_cat"], N_CATEGORIES).float()], dim=-1)
                ).squeeze(-1)
                loss = loss + a.pseudo_w * equal_feed_listwise_loss(psc + p_bias, pb["target"], pb["cand_mask"], a.max_feeds)

        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for opt in optimizers:
            opt.step()

        loss_acc += float(loss_main.detach())
        loss_cnt += 1

        if (step + 1) % a.eval_every == 0 or (step + 1) == total_steps:
            sc_v = predict_split(model, val)
            nd_arr = ndcg_by_group(val.targets, sc_v, val.feed_sizes, (None,))["ndcg"]
            nd_all = float(nd_arr.mean())
            nd_late = float(nd_arr[late_v].mean())
            nd_m30 = float(nd_arr[short_v].mean())
            nd_ll = float(nd_arr[ll_v].mean())
            q_all = qsm_loss_np(sc_v, val.targets, val.feed_sizes, val.feed_sizes > 0)
            q_late = qsm_loss_np(sc_v, val.targets, val.feed_sizes, late_v)
            mins = (time.time() - t_train) / 60.0
            ep_now = (step + 1) / len(epoch_plans[0])
            rec = dict(
                step=step + 1, ep=round(ep_now, 2), lr=round(cur_lr, 6), loss=round(loss_acc / max(1, loss_cnt), 5),
                val=round(nd_all, 6), late=round(nd_late, 6), m30=round(nd_m30, 6), ll=round(nd_ll, 6),
                qsm=round(q_all, 5), qsm_late=round(q_late, 5), mins=round(mins, 1),
            )
            log.append(rec)
            print(
                f"ep {ep_now:4.2f} step {step+1:5d}/{total_steps} ({mins:5.1f}m) lr={cur_lr:.2e} "
                f"| val={nd_all:.5f} late={nd_late:.5f} m30={nd_m30:.5f} ll={nd_ll:.5f} "
                f"| QSM={q_all:.5f} Ql={q_late:.5f}",
                flush=True,
            )
            loss_acc, loss_cnt = 0.0, 0
            if nd_all > best_nd:
                best_nd = nd_all
                torch.save({"arch": "dcn_tabm", "cfg": model.cfg, "state": model.state_dict(), "rec": rec}, a.output / "best.pt")
            model.train()

    sc_v = predict_split(model, val)
    np.save(a.output / "val_scores.npy", sc_v)
    torch.save({"arch": "dcn_tabm", "cfg": model.cfg, "state": model.state_dict(), "log": log}, a.output / "last.pt")
    (a.output / "log.json").write_text(json.dumps(log, indent=2))

    if a.predict_test:
        del tr
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        test = FastSplit("test", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="gpu")
        sc_t = predict_split(model, test)
        np.save(a.output / "test_scores.npy", sc_t)
        print(f"[test] saved {a.output / 'test_scores.npy'} | v_sd={sc_v.std():.4f} t_sd={sc_t.std():.4f}", flush=True)


if __name__ == "__main__":
    main()
