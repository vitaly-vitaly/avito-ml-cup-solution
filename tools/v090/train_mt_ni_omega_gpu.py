#!/usr/bin/env python3
"""v090 BREAKTHROUGH FLAGSHIP ARCHITECTURE: `MT-NI-Omega-v1` (Innovation #1 + #2 Unified!).

Combines EVERY proven winning mechanism while eliminating EVERY bottleneck found in our deep audit:
  1. GPU HISTORY DEDUPLICATION + 10-BIT MULTI-EVENT FUNNEL (`31.3%` dup events -> 16/16 distinct TabR slots!):
       - Exact `is_most_recent_occ` mask deduplicates TabR Top-16 retrieval & dense `top3`!
       - Per-unique-item 10-bit event-type funnel (`et 1..10`) + `log1p(repeat_cnt)` + `log1p(dwell_span)`!
  2. PRETRAINED 584M RoPE FOUNDATION + 2-LAYER BIDIRECTIONAL POST-RoPE CONTEXTUALIZER:
       - Keeps 14-col causal generative next-item intent + ongoing `next_item_aux` (`NI2`'s edge),
       - Adds 2 bidirectional `GatedTransformerBlock` layers over `[user, hist]` (`MT20`'s edge)!
  3. FROZEN ZERO-LAG `BehavMetric-256` DUAL-SPACE INJECTION (trained on ALL `train+val+test` co-occurrences!):
       - Zero 10-day lag on Sep 26-29 test! Injected into candidate tokens, CH edges (7-ch), and
         CC edges (13-ch with O(1) Probe-3 near-dup micro-diff in BOTH raw & behavioral spaces!).
  4. WITHIN-CATEGORY RELATIVE PHYSICS (+12 cols) + PLR (`plr_k=8`) + QUANTILE `fbins` + BIT-EXACT `fp32 f1..f5` + CIRCADIAN TS (+4 cols):
       - Directly attacks our `+0.29025` within-category oracle gap (`wcat_z(f1..f5, cos_u, best)`, `wcat_pct(f5, cos_u, best)`)!
  5. FULL INNOVATION #1 OBJECTIVE + PRIVILEGED GOD-TEACHER (`v090_god_teacher_fp16`):
       - Exact 2D `delta_end[M, dist]` (ALL feeds) + `p_rand_v2 * b_pos[rank]` (RAND only) + `M<50` restored
       - Exact per-batch feed-mean (`/ w_feed.sum()`) + test-matched `w_M = clip((M/64)^0.25, 0.75, 1.50)`
       - Exact `1/IDCG(K)` + 239k Train Hindsight Soft Positives + O(B*P*M) within-cat `NDCG-Loss2++` (per TabM member!)
       - Annealed Privileged God-Teacher KD (`tw: 0.55 -> 0.25`) + Clean NorMuon (`wd=0` on TabM/PLR/emb)!
"""
from __future__ import annotations

import argparse
import gc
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

from avito.dcn_tabm_ranker import compute_ultra_dense_block, dcn_view_n_dense
from avito.megaranker import KNOT_MULT
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_opt import WSDSchedule
from avito.muon_tabr_ranker import (
    EMBEDDING_DIM,
    N_CATEGORIES,
    N_EVENT_SOURCES,
    N_EVENT_TYPES,
    PADDING_LOGIT,
    RAND_DOM,
    VAL_DOM,
    ExplorationStream,
    FastSplit,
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
from tools.v060.train_collab_item2vec_gpu import BehavioralContentEncoder
from tools.v060.mmap_fast_split import _evict_file, _malloc_trim
from tools.v080.gpu.train_onetrans_v2_gpu import ExactF32FastSplit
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

N_INTENT_V2 = 14
N_OMEGA_EXTRA_DENSE = 18  # 12 within-category + 4 circadian + 2 dedup-history stats
N_FUNNEL_DIM = 12         # 10 event-type bits + log1p(repeat_cnt) + log1p(dwell_span)


def _left_chrono_perm(hist_len: Tensor, K: int) -> tuple[Tensor, Tensor]:
    slots = torch.arange(K, device=hist_len.device)[None, :]
    hl = hist_len.clamp_max(K)[:, None]
    valid = slots < hl
    perm = torch.where(valid, (hl - 1) - slots, slots).clamp(0, max(0, K - 1))
    return perm, valid


def _gather_seq(x: Tensor, perm: Tensor) -> Tensor:
    if x.ndim == 2:
        return torch.gather(x, 1, perm)
    return torch.gather(x, 1, perm[..., None].expand(-1, -1, x.shape[-1]))


class OmegaFastSplit(ExactF32FastSplit):
    """ExactF32FastSplit augmented with RAM-resident `hist_iid` (int32) & `feed_ts` (int64) for all splits!"""

    def __init__(self, split, view_name, nn_dir, data_dir, hfeat_dir, f32_dir, g16_dir, compute_dev, storage="cpu"):
        super().__init__(split, view_name, nn_dir, data_dir, hfeat_dir, f32_dir, g16_dir, compute_dev, storage=storage)
        sd = nn_dir / split
        ts_arr = np.load(sd / "timestamp.npy").astype(np.int64)
        self.feed_ts = torch.from_numpy(np.ascontiguousarray(ts_arr)).to(self.sdev)
        del ts_arr
        _evict_file(sd / "timestamp.npy")
        # RAM-resident int32 history__item_id (2.33 GB; fits easily in 52 GiB w/ page-cache eviction -> 100% GPU util!)
        hi_p = sd / "history__item_id.npy"
        hi_arr = np.load(hi_p)
        if hi_arr.dtype != np.int32:
            hi_arr = hi_arr.astype(np.int32)
        self.hist_iid = torch.from_numpy(hi_arr) if self.sdev.type == "cpu" else torch.from_numpy(hi_arr).to(self.sdev)
        del hi_arr
        _evict_file(hi_p)
        _malloc_trim()

    @torch.no_grad()
    def gather(self, feed_ids: np.ndarray, with_positions: bool = False) -> dict[str, Tensor]:
        b = super().gather(feed_ids, with_positions=with_positions)
        sdev, cdev = self.sdev, self.compute_dev
        feed = torch.from_numpy(np.asarray(feed_ids, dtype=np.int64)).to(sdev, non_blocking=True)
        b["feed_ts"] = self.feed_ts[feed].to(cdev, non_blocking=True)
        K = b["hist_mask"].shape[1]
        if K > 0:
            h_slot = torch.arange(K, device=sdev)
            h_len = self.hist_len[feed]
            h_mask = h_slot[None, :] < h_len[:, None]
            h_row = torch.where(h_mask, self.hist_off[feed][:, None] + h_slot[None, :], self.hist_off[feed][:, None])
            h_iid = torch.where(h_mask, self.hist_iid[h_row].long(), torch.zeros_like(h_row))
            b["hist_iid"] = h_iid.to(cdev, non_blocking=True)
        else:
            b["hist_iid"] = torch.zeros((len(feed_ids), 0), dtype=torch.long, device=cdev)
        return b


@torch.no_grad()
def compute_history_dedup_and_funnel(hist_iid: Tensor, hist_et: Tensor, hist_mask: Tensor) -> tuple[Tensor, Tensor]:
    """Exact GPU history item deduplication & 12-d multi-event funnel vector!

    Returns:
      is_most_recent [B, K] bool: True iff slot k is the newest occurrence of its item_id (slot 0 = newest).
      funnel_feat    [B, K, 12] float32: [10-bit event_type presence (et=1..10), log1p(repeat_cnt), log1p(dwell_span)].
    """
    B, K = hist_mask.shape
    dev = hist_mask.device
    if K == 0:
        return hist_mask.clone(), torch.zeros((B, 0, N_FUNNEL_DIM), dtype=torch.float32, device=dev)

    valid_id = hist_mask & (hist_iid > 0)
    same = (hist_iid[:, :, None] == hist_iid[:, None, :]) & valid_id[:, :, None] & valid_id[:, None, :]  # [B, K, K]
    # Keep self-match for valid rows even if id==0
    eye = torch.eye(K, dtype=torch.bool, device=dev)[None, :, :]
    same = same | (eye & hist_mask[:, :, None])

    idx = torch.arange(K, device=dev)
    earlier = same & (idx[None, None, :] < idx[None, :, None])  # j < i (strictly more recent slot!)
    is_most_recent = hist_mask & (~earlier.any(dim=-1))

    rep_cnt = same.sum(dim=-1).float().clamp_min(1.0)
    # Dwell span = oldest_slot - newest_slot among matching occurrences
    j_exp = idx[None, None, :].expand(B, K, K)
    oldest = torch.where(same, j_exp, torch.full_like(j_exp, -1)).max(dim=-1).values
    newest = torch.where(same, j_exp, torch.full_like(j_exp, K + 1)).min(dim=-1).values
    dwell = (oldest - newest).clamp_min(0).float()

    et_oh = F.one_hot(hist_et.long().clamp(0, 10), 11)[..., 1:].float()  # [B, K, 10]
    funnel_bits = torch.bmm(same.float(), et_oh).clamp_max(1.0)          # [B, K, 10]
    funnel_feat = torch.cat(
        [funnel_bits, torch.log1p(rep_cnt - 1.0)[..., None], torch.log1p(dwell)[..., None]],
        dim=-1,
    ) * hist_mask.float()[..., None]
    return is_most_recent, funnel_feat


@torch.no_grad()
def compute_omega_dense_block(
    batch: dict[str, Tensor],
    view_name: str,
    phi_knots: Tensor,
    st_drop_p: float = 0.0,
    training: bool = False,
) -> Tensor:
    """Base ultra_dense + 18 zero-drift cols (12 within-category physics + 4 circadian + 2 dedup history)!"""
    base = compute_ultra_dense_block(batch, view_name, phi_knots, st_drop_p=st_drop_p, training=training)
    mask = batch["cand_mask"]
    B, M = mask.shape
    dev = mask.device
    w = mask.float()
    cnt = w.sum(1, keepdim=True).clamp_min(1.0)

    num = batch["cand_num"].float()
    ccat = batch["cand_cat"]
    cu = batch["cand_unit"].float()
    uu = batch["user_unit"].float()
    hu = batch["hist_unit"].float()
    c_ok = mask & (~batch["cand_no_emb"])
    h_has = batch["hist_has_emb"]
    cos_u = torch.einsum("bmd,bd->bm", cu, uu) * c_ok.float()
    cos_h = torch.einsum("bmd,bkd->bmk", cu, hu)

    # Deduplicated history top-3 similarity (fixes 36.6% collapsed top3!) + cache for forward()
    is_mr, funnel_feat = compute_history_dedup_and_funnel(batch["hist_iid"], batch["hist_et"], batch["hist_mask"])
    batch["_dedup_cache"] = (is_mr, funnel_feat)
    h_dedup_ok = (h_has & is_mr)[:, None, :] & c_ok[:, :, None]
    cos_h_d = torch.where(h_dedup_ok, cos_h, torch.full_like(cos_h, -1.5))
    best_h = cos_h_d.max(dim=-1).values
    best_h = torch.where(best_h > -1.2, best_h, torch.zeros_like(best_h))
    k3 = min(3, cos_h_d.shape[-1])
    if k3 > 0:
        t3v = cos_h_d.topk(k3, dim=-1).values
        t3m = (t3v > -1.2).float()
        top3_dedup = (t3v.clamp_min(-1.0) * t3m).sum(-1) / t3m.sum(-1).clamp_min(1.0)
        top3_dedup = torch.where(t3m.sum(-1) > 0, top3_dedup, torch.zeros_like(top3_dedup))
    else:
        top3_dedup = torch.zeros_like(cos_u)
    h_tot = batch["hist_mask"].float().sum(1, keepdim=True).clamp_min(1.0)
    h_uniq_ratio = (is_mr.float().sum(1, keepdim=True) / h_tot).expand(B, M)

    # Within-category relative z-scores & percentile ranks (+12 cols attacking +0.290 within-cat oracle gap!)
    same_c = (ccat[:, :, None] == ccat[:, None, :]) & mask[:, None, :]  # [B, M, M]
    sc_f = same_c.float()
    c_cnt = sc_f.sum(-1).clamp_min(1.0)  # [B, M]

    def wcat_z(x: Tensor) -> Tensor:
        mu = (sc_f * x[:, None, :]).sum(-1) / c_cnt
        var = (sc_f * (x[:, None, :] - mu[:, :, None]).pow(2)).sum(-1) / c_cnt
        z = (x - mu) / (var.sqrt() + 1e-4)
        return torch.where(c_cnt >= 2.0, z.clamp(-5.0, 5.0), torch.zeros_like(z))

    def wcat_pct(x: Tensor) -> Tensor:
        mine = x[:, :, None]
        other = x[:, None, :]
        below = ((other < mine) & same_c).sum(-1).float()
        equal = ((other == mine) & same_c).sum(-1).float() - 1.0
        p = (below + 0.5 * equal) / (c_cnt - 1.0).clamp_min(1.0)
        return torch.where(c_cnt >= 2.0, p, torch.full_like(p, 0.5))

    extra = [
        wcat_z(num[..., 0]), wcat_z(num[..., 1]), wcat_z(num[..., 2]), wcat_z(num[..., 3]), wcat_z(num[..., 4]),
        wcat_z(cos_u), wcat_z(best_h),
        wcat_pct(num[..., 4]), wcat_pct(cos_u), wcat_pct(best_h),
        torch.log1p(c_cnt), c_cnt / cnt,
    ]

    # Circadian Moscow timestamp features (+4 cols)
    ts_m = batch["feed_ts"].float() + 10800.0
    hr = ((ts_m % 86400.0) / 86400.0) * (2.0 * math.pi)
    dow = (((ts_m // 86400.0) % 7.0) / 7.0) * (2.0 * math.pi)
    extra += [
        torch.sin(hr)[:, None].expand(B, M),
        torch.cos(hr)[:, None].expand(B, M),
        torch.sin(dow)[:, None].expand(B, M),
        torch.cos(dow)[:, None].expand(B, M),
        top3_dedup,
        h_uniq_ratio,
    ]
    out = torch.cat([base, torch.stack(extra, dim=-1)], dim=-1)
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def omega_view_n_dense(view_name: str) -> int:
    return dcn_view_n_dense(view_name) + N_OMEGA_EXTRA_DENSE


class PeriodicEmbedding(nn.Module):
    """PLR periodic embeddings (Gorishniy et al. / MT20 secret weapon!) for continuous dense features."""

    def __init__(self, n_features: int, k_freq: int = 8, d_out: int = 64, sigma: float = 0.5):
        super().__init__()
        self.freq = nn.Parameter(torch.randn(n_features, k_freq) * sigma)
        self.proj = nn.Linear(2 * n_features * k_freq, d_out)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: Tensor) -> Tensor:
        ang = 2.0 * math.pi * x.unsqueeze(-1) * self.freq[None, None, :, :]
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).flatten(-2)
        return F.silu(self.proj(emb))


class DedupFunnelHistoryRetrieval(nn.Module):
    """Deduplicated Dual-Space (Raw + BehavMetric-256) Top-16 TabR Retrieval with 12-d Multi-Event Funnel Values!"""

    KEY_DIM = 64
    N_RECENCY_BUCKETS = 9

    def __init__(self, d: int, n_slots: int = 16, dropout: float = 0.1):
        super().__init__()
        self.n_slots = n_slots
        self.key = nn.Linear(EMBEDDING_DIM, self.KEY_DIM, bias=False)
        self.similarity_scale = nn.Parameter(torch.tensor(4.0))
        self.behav_scale = nn.Parameter(torch.tensor(2.0))
        self.type_bias = nn.Embedding(N_EVENT_TYPES + 1, 1)
        nn.init.zeros_(self.type_bias.weight)
        self.sink = nn.Parameter(torch.zeros(1))
        self.event_type = nn.Embedding(N_EVENT_TYPES + 1, d)
        self.event_source = nn.Embedding(N_EVENT_SOURCES, d)
        self.recency = nn.Embedding(self.N_RECENCY_BUCKETS, d)
        self.funnel_proj = nn.Linear(N_FUNNEL_DIM, d)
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
        hist_dedup_has_emb: Tensor,
        event_type: Tensor,
        event_source: Tensor,
        funnel_feat: Tensor,
        cos_raw: Tensor,
        cos_behav: Tensor | None,
        cand_no_emb: Tensor,
    ) -> Tensor:
        B, M, _ = candidate.shape
        K = history.shape[1]
        if K == 0:
            return torch.zeros((B, M, self.output.out_features), device=candidate.device, dtype=candidate.dtype)
        n_slots = min(self.n_slots, K)
        # Retrieve strictly DISTINCT items (hist_dedup_has_emb = hist_has_emb & is_most_recent_occ!)
        comb_sim = cos_raw.float() if cos_behav is None else (0.75 * cos_raw.float() + 0.25 * cos_behav.float())
        top, slot = comb_sim.masked_fill(~hist_dedup_has_emb[:, None, :], -2.0).topk(n_slots, -1)
        valid = (top > -1.5) & ~cand_no_emb[..., None]

        ck = self.key(candidate)
        hk = self.key(history)
        flat = (slot + (torch.arange(B, device=candidate.device) * K)[:, None, None]).reshape(-1)
        nk = hk.reshape(B * K, -1)[flat].view(B, M, n_slots, -1)
        diff = ck[:, :, None, :] - nk
        nt = event_type.reshape(-1)[flat].view(B, M, n_slots)
        ns = event_source.reshape(-1)[flat].view(B, M, n_slots)
        nf = funnel_feat.reshape(B * K, -1)[flat].view(B, M, n_slots, N_FUNNEL_DIM)
        bucket = torch.floor(torch.log2(1.0 + slot.float())).long().clamp_max(self.N_RECENCY_BUCKETS - 1)
        raw_t = cos_raw.float().gather(-1, slot)
        beh_t = cos_behav.float().gather(-1, slot) if cos_behav is not None else torch.zeros_like(raw_t)

        with full_precision(candidate):
            logit = -(diff.float() ** 2).sum(-1) + self.similarity_scale * raw_t + self.behav_scale * beh_t + self.type_bias(nt).squeeze(-1)
            logit = logit.masked_fill(~valid, float("-inf"))
            logit = torch.cat([self.sink.expand(B, M, 1), logit], -1)
            weight = torch.softmax(logit, -1)

        val = (
            self.event_type(nt)
            + self.event_source(ns)
            + self.recency(bucket)
            + self.funnel_proj(nf.to(candidate.dtype))
            + self.difference_out(self.dropout(F.relu(self.difference_in(diff))))
        )
        val = self.value_norm(val)
        summary = (weight[..., 1:, None].to(val.dtype) * val).sum(2)
        return self.output(summary)


class MTNIOmegaRanker(nn.Module):
    """v090 Flagship: 584M RoPE Foundation + 2L Bidirectional Post-RoPE + Dedup TabR + BehavMetric-256 + PLR + TabM-K8."""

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
        st_drop: float = 0.25,
        d_behav: int = 256,
        n_finetune_extras: int = 0,
        phi_knots: np.ndarray | None = None,
        grad_ckpt: bool = False,
    ):
        super().__init__()
        n_dense = omega_view_n_dense(view_name)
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
        # 1. Pretrained 584M RoPE Foundation + Bidirectional Post-RoPE Contextualizer + Funnel Injection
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

        # 2. Causal Foundation Intent (14) + BehavMetric-256 Dual-Space Intent (4) = 18 cols
        n_int = N_INTENT_V2 + 4
        self.intent_proj = nn.Sequential(nn.Linear(n_int, d), nn.GELU(), nn.Linear(d, d))
        nn.init.zeros_(self.intent_proj[2].weight); nn.init.zeros_(self.intent_proj[2].bias)
        self.intent_wide = nn.Linear(n_int, 1)
        nn.init.zeros_(self.intent_wide.weight); nn.init.zeros_(self.intent_wide.bias)

        # 3. Candidate Token + PLR + Quantile Knots
        self.category = nn.Embedding(N_CATEGORIES, d)
        self.candidate_content = nn.Linear(5 * EMBEDDING_DIM, d)
        self.candidate_missing_vec = nn.Parameter(torch.zeros(d))
        self.dense_mlp = nn.Sequential(nn.Linear(n_dense, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.plr = PeriodicEmbedding(5, k_freq=plr_k, d_out=d) if plr_k > 0 else None
        if self.use_knots:
            self.fbins = nn.ModuleList([nn.Embedding(68, d // 4) for _ in range(5)])
            self.fbin_proj = nn.Linear(5 * (d // 4), d)
            nn.init.zeros_(self.fbin_proj.weight); nn.init.zeros_(self.fbin_proj.bias)
        self.candidate_norm = nn.LayerNorm(d)
        self.domain = nn.Embedding(3, d)
        nn.init.normal_(self.domain.weight, std=0.02)

        # 4. Deduplicated Dual-Space TabR Retrieval + CrossNet + Interleaved Cross(7-ch)/Edge-Set(13-ch)/CatPool
        self.retrieval = DedupFunnelHistoryRetrieval(d, retrieval_slots, dropout)
        self.cross_net = nn.ModuleList(LowRankCross(d, rank=max(32, d // 4), dropout=dropout) for _ in range(n_cross))
        self.cross_blocks = nn.ModuleList(
            GatedTransformerBlock(d, n_heads, dropout, ffn_mult, edge_channels=7, use_swiglu=True, init_edge_ch0_sim=True)
            for _ in range(n_blocks)
        )
        self.set_blocks = nn.ModuleList(
            GatedTransformerBlock(d, n_heads, dropout, ffn_mult, edge_channels=13, use_swiglu=True)
            for _ in range(n_blocks)
        )
        self.cat_fuse = nn.ModuleList(nn.Linear(2 * d, d) for _ in range(n_blocks))
        for cf in self.cat_fuse:
            nn.init.zeros_(cf.weight); nn.init.zeros_(cf.bias)

        # 5. Collapse-Free TabM-K Head + Wide + Position Aux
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

        # Frozen zero-lag BehavMetric-256 encoder (non-trainable buffer module attached via attach_behav_encoder)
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
        print(f"[MT-NI-Omega] Attached frozen zero-lag BehavMetric-{d_out} from {ckpt_path.name}!", flush=True)

    def set_dense_scaling(self, mean: Tensor, std: Tensor) -> None:
        self.dense_mean.copy_(mean)
        self.dense_std.copy_(std.clamp_min(1e-3))

    def use_validation_domain(self) -> None:
        with torch.no_grad():
            self.domain.weight[VAL_DOM] = self.domain.weight[RAND_DOM]
        self.inference_domain = VAL_DOM

    def dense_features(self, batch: dict[str, Tensor]) -> Tensor:
        return compute_omega_dense_block(batch, self.view_name, self.phi_knots, st_drop_p=self.st_drop, training=self.training)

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
        # Inject multi-event funnel vector into history tokens, then run 2-layer Bidirectional Transformer!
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
    ):
        if dense is None:
            dense = self.dense_features(batch)
        dense = ((dense - self.dense_mean) / self.dense_std).clamp(-6.0, 6.0)
        cand, user = batch["cand_unit"], batch["user_unit"]
        mask = batch["cand_mask"]
        B, M = mask.shape
        w = mask.float()
        cnt = w.sum(1, keepdim=True).clamp_min(1.0)
        K = batch["hist_mask"].shape[1]

        # 0. GPU History Deduplication & Multi-Event Funnel (reuse cache from dense_features!)
        dedup_c = batch.pop("_dedup_cache", None)
        if dedup_c is not None:
            is_mr, funnel_feat = dedup_c
        else:
            is_mr, funnel_feat = compute_history_dedup_and_funnel(batch["hist_iid"], batch["hist_et"], batch["hist_mask"])
        hist_dedup_has = batch["hist_has_emb"] & is_mr

        # 1. Pretrained 584M RoPE Foundation + Bidirectional Post-RoPE Contextualizer
        ctx, cmask, z_ch, vmask, hl, perm, valid_ch = self._encode_foundation(batch, funnel_feat)
        next_loss = self.compute_next_item_aux(z_ch, batch, perm, valid_ch) if (with_next_aux and self.training) else None

        z_last = z_ch[torch.arange(B, device=cand.device), hl]
        mi_w = self.foundation.mi_attn(z_ch).masked_fill(~vmask[..., None], PADDING_LOGIT)
        mi_a = torch.softmax(mi_w.float(), dim=1).to(z_ch.dtype)
        mi_st = torch.einsum("blk,bld->bkd", mi_a, z_ch)

        # 2. Frozen Zero-Lag BehavMetric-256 Dual Space
        cos_behav_h = None
        cos_behav_cc = None
        b_cand = b_hist = bh85 = None
        if self._behav_enc is not None:
            with torch.no_grad(), torch.autocast(cand.device.type, dtype=torch.bfloat16, enabled=(cand.device.type == "cuda")):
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
                else:
                    b_best = torch.zeros_like(b_h85_s); b_top3 = torch.zeros_like(b_h85_s)
                bf_mean = _safe_unit((b_cand * (mask & (~batch["cand_no_emb"])).float()[..., None]).sum(dim=1, keepdim=True))
                b_fcent = (b_cand * bf_mean).sum(-1) * c_ok_f
        else:
            b_h85_s = b_best = b_top3 = b_fcent = torch.zeros((B, M), device=cand.device, dtype=torch.float32)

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
            logp_cat = F.log_softmax(self.foundation.next_cat_head(z_last.float()), dim=-1)
            c_lp = logp_cat.gather(1, batch["cand_cat"].clamp(0, N_CATEGORIES - 1))
            p_tx = torch.sigmoid(self.foundation.next_tx_head(z_last.float())).expand(B, M)
            intent_feats = torch.stack([
                sim1, sims[..., 1], sims[..., 2], sims[..., 3], sims[..., 4], sims[..., 5], sims[..., 6],
                sim_mi_max, sim_raw1, _safe_zscore(sim1, w, cnt).clamp(-5.0, 5.0), _pct_rank(sim1.detach(), mask, cnt),
                (c_lp + 4.0).clamp(-6.0, 4.0) / 4.0, _safe_zscore(c_lp, w, cnt).clamp(-5.0, 5.0), p_tx,
                b_h85_s, b_best, b_top3, b_fcent,
            ], dim=-1)  # [B, M, 18]

        # 3. Candidate Token + PLR + Quantile Knots + Domain
        with torch.no_grad():
            c_ok_w = (mask & (~batch["cand_no_emb"])).float()[..., None]
            e_fmean = (cand.float() * c_ok_w).sum(dim=1, keepdim=True) / c_ok_w.sum(dim=1, keepdim=True).clamp_min(1.0)
            h85, _, htx, _ = _history_centroids(batch)
            cand_in = torch.cat([
                cand, (cand.float() - e_fmean).to(cand.dtype), cand * user[:, None, :],
                cand * h85[:, None, :].to(cand.dtype), cand * htx[:, None, :].to(cand.dtype),
            ], dim=-1)

        tok = (
            self.candidate_content(cand_in)
            + self.category(batch["cand_cat"])
            + self.dense_mlp(dense)
            + self.intent_proj(intent_feats.to(dense.dtype))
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

        # 5. Interleaved Cross-Attention (7-ch) + Set-Attention (13-ch with O(1) Probe-3 micro-diffs!) + CatPool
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
            ], dim=-1)  # 7-ch!

            # 13-ch CC edges (9 base + cos_behav_cc + 3x O(1) Probe-3 near-dup micro-diffs!)
            c_ok_pair = (mask & (~batch["cand_no_emb"]))
            p_ok = c_ok_pair[:, :, None] & c_ok_pair[:, None, :]
            cos_cc = torch.einsum("bmd,bnd->bmn", cand.float(), cand.float()) * p_ok.float()
            same_cat = (batch["cand_cat"][:, :, None] == batch["cand_cat"][:, None, :]).float()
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
            ], dim=-1)  # 13-ch!
            cat_w = same_cat * mask[:, None, :].float()
            cat_den = cat_w.sum(-1, keepdim=True).clamp_min(1.0)

        for cb, sb, cf in zip(self.cross_blocks, self.set_blocks, self.cat_fuse):
            tok = cb(tok, cmask, context=ctx, edge_feat=cross_edge)
            tok = sb(tok, mask, edge_feat=cc_edge)
            cat_mean = torch.bmm((cat_w / cat_den).to(tok.dtype), tok)
            tok = tok + cf(torch.cat([tok, tok - cat_mean], dim=-1))

        # 6. Collapse-Free TabM-K Head + Wide + Intent Wide
        wide_s = self.wide(dense).squeeze(-1) + self.intent_wide(intent_feats.to(dense.dtype)).squeeze(-1)
        hn = self.head_norm(tok)
        z = hn[:, :, None, :] * (1.0 + self.tabm_dr[None, None, :, :])
        z = F.gelu(self.tabm_fc1(z))
        z = z * (1.0 + self.tabm_ds[None, None, :, :])
        sc_k = (z * self.tabm_out[None, None, :, :]).sum(-1) + self.tabm_bias[None, None, :] + wide_s.unsqueeze(-1)
        sc = sc_k if return_members else sc_k.mean(dim=-1)

        if with_position_scores:
            psc = self.position_head(tok).squeeze(-1)
            if with_next_aux:
                return sc, psc, next_loss
            return sc, psc
        return sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--view", choices=("full_g16", "poplight"), default="full_g16")
    ap.add_argument("--foundation-ckpt", type=Path, required=True)
    ap.add_argument("--init-ckpt", type=Path, default=None, help="Optional checkpoint to resume weights + dense stats from")
    ap.add_argument("--behav-ckpt", type=Path, default=None)
    ap.add_argument("--deconf-npz", type=Path, required=True)
    ap.add_argument("--p-rand", type=Path, required=True)
    ap.add_argument("--hindsight-rows", type=Path, default=None)
    ap.add_argument("--hs-weight", type=float, default=0.25)
    ap.add_argument("--nn-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--hfeat-dir", type=Path, required=True)
    ap.add_argument("--f32-dir", type=Path, required=True)
    ap.add_argument("--g16-dir", type=Path, required=True)
    ap.add_argument("--phi-npz", type=Path, required=True)
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--tw-start", type=float, default=0.55)
    ap.add_argument("--tw-end", type=float, default=0.25)
    ap.add_argument("--teacher-temp", type=float, default=1.02)
    ap.add_argument("--ndcg-w", type=float, default=0.12)
    ap.add_argument("--m-pow", type=float, default=0.25)
    ap.add_argument("--end-alpha", type=float, default=0.85)
    ap.add_argument("--pos-alpha", type=float, default=0.90)
    ap.add_argument("--next-w", type=float, default=0.06)
    ap.add_argument("--pos-w-start", type=float, default=0.35)
    ap.add_argument("--pos-w-end", type=float, default=0.08)
    ap.add_argument("--d", type=int, default=320)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--bidir-hist", type=int, default=2)
    ap.add_argument("--tabm-k", type=int, default=8)
    ap.add_argument("--st-drop", type=float, default=0.25)
    ap.add_argument("--epochs", type=float, default=6.5)
    ap.add_argument("--lr", type=float, default=1.6e-3)
    ap.add_argument("--found-lr-mult", type=float, default=0.25)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--cooldown-frac", type=float, default=0.25)
    ap.add_argument("--max-cand", type=int, default=18432)
    ap.add_argument("--max-feeds", type=int, default=384)
    ap.add_argument("--rand-cd-rate", type=float, default=0.04)
    ap.add_argument("--eval-every", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=9201)
    ap.add_argument("--grad-ckpt", action="store_true", default=False)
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
    print(f"[FOUNDATION] {a.foundation_ckpt.name}: d_hist={d_hist} n_layers={n_hL}", flush=True)

    phi_knots = np.load(a.phi_npz)["phi_knots"].astype(np.float32) if a.phi_npz.exists() else None
    f32 = a.f32_dir if a.f32_dir.exists() else None
    g16 = a.g16_dir if ("g16" in a.view and a.g16_dir.exists()) else None

    deconf = np.load(a.deconf_npz)
    delta_end_g = torch.from_numpy(deconf["delta_end"].astype(np.float32)).to(dev)
    b_pos_g = torch.from_numpy(deconf["b_pos"].astype(np.float32)).to(dev)
    idcg_lut = make_idcg_lut(dev)

    tr = OmegaFastSplit("train", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="cpu")
    val = OmegaFastSplit("val", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="cpu")
    test = OmegaFastSplit("test", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="cpu")

    p_rand = np.nan_to_num(np.load(a.p_rand).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    tr.set_domain_mix(p_rand)
    rand_feeds = np.flatnonzero(p_rand > 0.5)
    expl = ExplorationStream(tr.feed_sizes, rand_feeds, a.rand_cd_rate, a.seed + 77, a.max_cand, a.max_feeds)

    hs_mask_cpu = None
    if a.hindsight_rows is not None and a.hindsight_rows.exists() and a.hs_weight > 0.0:
        hs_rows = np.load(a.hindsight_rows)
        hs_mask_cpu = torch.zeros(tr.n_cand, dtype=torch.bool)
        hs_mask_cpu[torch.from_numpy(hs_rows.astype(np.int64))] = True
        print(f"[HINDSIGHT] {len(hs_rows):,} soft positives loaded", flush=True)

    teacher = torch.from_numpy(np.asarray(np.load(a.teacher, mmap_mode="r"), dtype=np.float16)).to(tr.sdev)
    _evict_file(a.teacher)
    model = MTNIOmegaRanker(
        view_name=a.view, d_model=a.d, n_heads=a.heads, d_hist=d_hist, n_history_layers=n_hL,
        n_bidir_hist=a.bidir_hist, n_blocks=a.blocks, tabm_k=a.tabm_k, st_drop=a.st_drop, phi_knots=phi_knots,
        grad_ckpt=a.grad_ckpt,
    ).to(dev)
    model.foundation.load_state_dict(fck["state"], strict=True)
    model.attach_behav_encoder(a.behav_ckpt, dev)

    all_feeds = np.arange(tr.n_feeds, dtype=np.int64)
    mu, sd = compute_dense_stats(tr, model, all_feeds, n_batches=50, seed=a.seed)
    model.set_dense_scaling(mu, sd)
    if a.init_ckpt is not None and a.init_ckpt.exists():
        ick = torch.load(a.init_ckpt, map_location="cpu", weights_only=False)
        miss, unexp = model.load_state_dict(ick.get("state", ick), strict=False)
        print(f"[INIT-CKPT] Loaded {a.init_ckpt.name} (step={ick.get('step', '?')}, miss={len(miss)}, unexp={len(unexp)})!", flush=True)
    print(f"[MT-NI-Omega] view={a.view} params={sum(p.numel() for p in model.parameters() if p.requires_grad):,} dense_dim={len(mu)}", flush=True)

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
        rec = dict(
            tag=tag, step=step, ep=round(step / steps_per_ep, 2), lr=round(sched.lr(step), 6),
            loss=round(loss_acc / max(1, n_acc), 5),
            val=round(float(nd.mean()), 6), late=round(float(nd[late_v].mean()), 6),
            m_lt50=round(float(nd[short_v].mean()), 6), m_gt160=round(float(nd[long_v].mean()), 6),
            qsm=round(qa, 5), qsm_late=round(ql, 5), mins=round((time.time() - t0) / 60.0, 1),
        )
        log.append(rec)
        mark = ""
        if rec["val"] > best_ndcg:
            best_ndcg = rec["val"]; mark += " *ND"
            np.save(a.output / "val_scores_best.npy", vs)
            np.save(a.output / "test_scores_best.npy", predict_split(model, test))
        if qa < best_qsm:
            best_qsm = qa; mark += " *QSM"
            np.save(a.output / "val_scores_qsm.npy", vs)
            np.save(a.output / "test_scores_qsm.npy", predict_split(model, test))
            torch.save({"arch": "mt_ni_omega", "cfg": model.cfg, "state": {k: v.cpu() for k, v in model.state_dict().items()}, "step": step, "log": log}, a.output / "best_qsm.pt")
        print(
            f"  [{tag:5s}] st={step:5d} ep={rec['ep']:.2f} | ALL={rec['val']:.5f} LA={rec['late']:.5f} "
            f"M<50={rec['m_lt50']:.5f} M>160={rec['m_gt160']:.5f} | Q={qa:.5f} Ql={ql:.5f} ({rec['mins']:.1f}m){mark}",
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
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            if a.next_w > 0.0:
                sc, psc, l_next = model(b, dense, with_position_scores=True, return_members=True, with_next_aux=True)
            else:
                sc, psc = model(b, dense, with_position_scores=True, return_members=True, with_next_aux=False)
                l_next = None

        mask = b["cand_mask"]; tgt = b["target"]; cat = b["cand_cat"]
        w_feed = compute_feed_weights(mask, tgt, m_pow=a.m_pow)
        deconf_off = compute_deconf_offset(b["position"], mask, b["domain_mix"][:, 1], delta_end_g, b_pos_g, a.end_alpha, a.pos_alpha)
        t_prob = torch.softmax((t_sc / a.teacher_temp).masked_fill(~mask, PADDING_LOGIT), dim=1) * mask.float()

        sc_ck = sc + deconf_off.unsqueeze(-1)
        loss_ck = deconf_idcg_listwise_loss(sc_ck, tgt, mask, w_feed, idcg_lut, hs_m, a.hs_weight)
        loss_kd = mean_kd_loss(sc, t_prob, mask, w_feed)
        loss_nd = (
            fast_within_cat_ndcg_loss2pp_members(sc_ck, tgt, mask, cat, w_feed, idcg_lut, same_cat_mult=2.0)
            if a.ndcg_w > 0.0 else sc.sum() * 0.0
        )

        loss = (1.0 - tw_cur) * (loss_ck + a.ndcg_w * loss_nd) + tw_cur * loss_kd
        pw = sched.pos_weight(step, a.pos_w_start, a.pos_w_end)
        loss = loss + mean_prod_order_aux_loss(psc, b["position"], mask, b["domain_mix"][:, 0], w_feed, temp=10.0, weight=pw)
        if l_next is not None:
            loss = loss + a.next_w * l_next

        for o in opts:
            o.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step()

        loss_acc += float(loss.item()); n_acc += 1; step += 1
        if step == 20 or step % 500 == 0:
            el = time.time() - t0; rate = step / max(el, 1e-3)
            print(f"  [Omega hb] st={step:5d}/{total_steps} ({100*step/total_steps:4.1f}%) | L={float(loss.item()):.4f} tw={tw_cur:.2f} | {rate:.2f} st/s eta={(total_steps-step)/max(rate,1e-6)/60:.1f}m", flush=True)
        if step % a.eval_every == 0:
            evaluate("eval")
            loss_acc = 0.0; n_acc = 0
            model.train()

    stop_ev.set(); th.join(timeout=5.0)
    if err_box:
        raise err_box[0]

    evaluate("final")
    np.save(a.output / "val_scores.npy", predict_split(model, val))
    np.save(a.output / "test_scores.npy", predict_split(model, test))
    torch.save({"arch": "mt_ni_omega", "cfg": model.cfg, "state": {k: v.cpu() for k, v in model.state_dict().items()}, "step": step, "log": log}, a.output / "last.pt")
    (a.output / "log.json").write_text(json.dumps(log, indent=2))
    print(f"[MT-NI-Omega DONE] {a.output} in {(time.time()-t0)/60:.1f}m | best_ND={best_ndcg:.5f} best_QSM={best_qsm:.5f}", flush=True)


if __name__ == "__main__":
    main()
