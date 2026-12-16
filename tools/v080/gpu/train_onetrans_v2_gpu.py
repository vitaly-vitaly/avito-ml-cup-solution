#!/usr/bin/env python3
"""v080 GPU WAVE-2 FLAGSHIP: `OneTrans-Unified v2` (Single-Stream [User, Hist, Cand] Co-Attention + Micro-Diff + BehavMetric-256)!

Upgrades over v070 `OneTrans-Unified` incorporating EVERY verified v080 forensic breakthrough:
  1. 14-CH PAIRWISE `cc_edges` WITH EXACT O(1) PROBE-3 NEAR-DUP MICRO-DIFFERENTIAL ATTENTION:
       For every candidate pair `(i, j)` with `cos(e_i, e_j) > 0.80`:
         `u_diff_ij · v = (e_i · v - e_j · v) / sqrt(max(2 * (1 - cos_ij), 1e-4))`
       for BOTH `v = h_rec85` (`+1.36s LA / +1.56s ~FUT / +1.78s XCOLD`) AND `v = user_unit`!
       Computed in O(1) scalar broadcasts (zero [B, M, M, 128] allocation!) inside every UnifiedCoAttnBlock!
  2. DYNAMIC `BehavMetric-128 / 256` DUAL-SPACE SUPPORT (`d_behav` read automatically from `behav_ckpt["d_out"]`).
  3. EXACT `1/IDCG(P_f)` NDCG WEIGHTING on the hard within-category & near-duplicate (`cos > 0.85/0.90`) pairwise loss.
  4. ASYNC CPU->GPU PREFETCHING (`prefetch_batches`) overlapping `gather()` with `bf16` CUDA forward/backward!
  5. BIT-EXACT FP32 `f1..f5` (`ExactF32FastSplit`) for BOTH `storage="cpu"` AND `storage="gpu"`.
  6. FULL `FT_reg_GOLD6` COMPATIBILITY (`arch="onetrans_v2"`, stores `d_behav` in `cfg`) + zero `g16` E08 OOD trap!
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

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools/v060"))

from pretrain_584m_rope import RoPECausalHistoryFoundation, _safe_unit, is_new_chronological
from mmap_fast_split import MmapFastSplit, _evict_file, _malloc_trim

from avito.dcn_tabm_ranker import compute_ultra_dense_block, dcn_view_n_dense
from avito.megaranker import KNOT_MULT
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_opt import ADAMW_BETAS, MUON_MOMENTUM, MuonCompat, WSDSchedule, muon_parameter_names
from avito.muon_tabr_ranker import (
    EMBEDDING_DIM,
    N_CATEGORIES,
    PADDING_LOGIT,
    RAND_DOM,
    VAL_DOM,
    ExplorationStream,
    FastSplit,
    HistoryRetrieval,
    _history_centroids,
    _pct_rank,
    compute_dense_stats,
    equal_feed_listwise_loss,
    full_precision,
    plan_bucket_batches,
    predict_split,
    prod_order_aux_loss,
)
from avito.nextitem_ranker import LowRankCross, _safe_zscore, gather_hist_items, make_uniform_subfeed_batch
from tools.v060.train_collab_item2vec_gpu import BehavioralContentEncoder

N_INTENT_V3 = 17  # 14 Foundation intent + 3 BehavMetric dual-space intent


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


class ExactF32FastSplit(MmapFastSplit):
    """MmapFastSplit preserving BIT-EXACT fp32 `f1..f5` on BOTH `storage='cpu'` and `storage='gpu'`."""

    def __init__(self, split, view_name, nn_dir, data_dir, hfeat_dir, f32_dir, g16_dir, compute_dev, storage="cpu"):
        super().__init__(split, view_name, nn_dir, data_dir, hfeat_dir, f32_dir, g16_dir, compute_dev, storage=storage)
        if split == "train" and f32_dir is not None and self.cand_num.dtype != torch.float32:
            cand_f32 = torch.empty((self.n_cand, 5), dtype=torch.float32, device=self.cand_num.device)
            for k, col in enumerate(("f1", "f2", "f3", "f4", "f5")):
                p = f32_dir / f"{split}_{col}.npy"
                if not p.exists():
                    p = nn_dir / split / f"{col}.npy"
                arr = np.load(p)
                cand_f32[:, k].copy_(torch.from_numpy(np.asarray(arr, dtype=np.float32)).to(cand_f32.device))
                del arr
                _evict_file(p)
            self.cand_num = cand_f32
            self._cand_f5_f32 = None
            _malloc_trim()
            print(f"[ExactF32FastSplit] Upgraded train f1..f5 to BIT-EXACT fp32 ({cand_f32.nbytes/1e9:.2f} GB on {cand_f32.device})!", flush=True)


class UnifiedCoAttnBlockV2(nn.Module):
    """Unified Single-Stream [User+Hist, Cand] Block with 8-ch CH + 14-ch CC Edge Biases + Query Sigmoid Gate + SwiGLU."""

    def __init__(self, d: int, n_heads: int, n_ch_edges: int = 8, n_cc_edges: int = 14,
                 ffn_mult: int = 2, dropout: float = 0.10):
        super().__init__()
        self.nh = n_heads
        self.dh = d // n_heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.gate = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.ch_edge_mlp = nn.Sequential(nn.Linear(n_ch_edges, n_heads * 2), nn.GELU(), nn.Linear(n_heads * 2, n_heads))
        self.hc_edge_mlp = nn.Sequential(nn.Linear(n_ch_edges, n_heads * 2), nn.GELU(), nn.Linear(n_heads * 2, n_heads))
        self.cc_edge_mlp = nn.Sequential(nn.Linear(n_cc_edges, n_heads * 2), nn.GELU(), nn.Linear(n_heads * 2, n_heads))
        for mlp in (self.ch_edge_mlp, self.hc_edge_mlp, self.cc_edge_mlp):
            nn.init.zeros_(mlp[2].weight)
            nn.init.zeros_(mlp[2].bias)
        self.block_bias = nn.Parameter(torch.zeros(n_heads, 4))
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d)
        h_dim = ((int(d * ffn_mult * 2 / 3) + 15) // 16) * 16
        self.w12 = nn.Linear(d, 2 * h_dim)
        self.w3 = nn.Linear(h_dim, d)
        self.cat_fuse = nn.Linear(2 * d, d)
        nn.init.zeros_(self.cat_fuse.weight)
        nn.init.zeros_(self.cat_fuse.bias)

    def forward(self, x_hist: Tensor, h_mask: Tensor, x_cand: Tensor, c_mask: Tensor,
                ch_edges: Tensor, cc_edges: Tensor, same_cf: Tensor) -> tuple[Tensor, Tensor]:
        B, Lh, D = x_hist.shape
        M = x_cand.shape[1]
        L = Lh + M

        x = torch.cat([x_hist, x_cand], dim=1)
        valid = torch.cat([h_mask, c_mask], dim=1)
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, L, self.nh, self.dh).transpose(1, 2)
        k = k.view(B, L, self.nh, self.dh).transpose(1, 2)
        v = v.view(B, L, self.nh, self.dh).transpose(1, 2)

        bias = x.new_zeros((B, self.nh, L, L))
        bias[:, :, :Lh, :Lh] = self.block_bias[:, 0][None, :, None, None]
        hc_b = self.hc_edge_mlp(ch_edges.to(x.dtype)).permute(0, 3, 2, 1)
        bias[:, :, :Lh, Lh:] = hc_b + self.block_bias[:, 1][None, :, None, None]
        ch_b = self.ch_edge_mlp(ch_edges.to(x.dtype)).permute(0, 3, 1, 2)
        bias[:, :, Lh:, :Lh] = ch_b + self.block_bias[:, 2][None, :, None, None]
        cc_b = self.cc_edge_mlp(cc_edges.to(x.dtype)).permute(0, 3, 1, 2)
        bias[:, :, Lh:, Lh:] = cc_b + self.block_bias[:, 3][None, :, None, None]
        bias = bias.masked_fill(~valid[:, None, None, :], -1e4)

        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=self.drop.p if self.training else 0.0)
        y = y * torch.sigmoid(self.gate(h)).view(B, L, self.nh, self.dh).transpose(1, 2)
        x = x + self.drop(self.out(y.transpose(1, 2).reshape(B, L, D)))
        a, b = self.w12(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.drop(self.w3(self.drop(F.silu(a) * b)))

        x_h_out = x[:, :Lh]
        x_c_out = x[:, Lh:]
        sc_w = same_cf.to(x_c_out.dtype)
        c_mu = torch.bmm(sc_w, x_c_out) / sc_w.sum(dim=-1, keepdim=True).clamp_min(1.0)
        x_c_out = x_c_out + self.cat_fuse(torch.cat([x_c_out, x_c_out - c_mu], dim=-1))
        return x_h_out, x_c_out


class OneTransUnifiedV2Ranker(nn.Module):
    """Gen-11 Flagship v2: RoPE Foundation-v2 + Frozen BehavMetric-128/256 + 14-ch Micro-Diff Co-Attention + TabM-K12."""

    def __init__(
        self,
        view_name: str = "full_g16",
        d_model: int = 384,
        n_heads: int = 8,
        d_hist: int = 384,
        n_history_layers: int = 4,
        d_behav: int = 128,
        n_cross: int = 3,
        n_unified_layers: int = 4,
        ffn_mult: int = 2,
        dropout: float = 0.10,
        retrieval_slots: int = 16,
        tabm_k: int = 12,
        st_drop: float = 0.25,
        xp_drop: float = 0.25,
        n_finetune_extras: int = 0,
        max_hist_uni: int = 48,
        phi_knots: np.ndarray | None = None,
    ):
        super().__init__()
        n_dense = dcn_view_n_dense(view_name)
        self.cfg = dict(
            view_name=view_name, d_model=d_model, n_heads=n_heads, d_hist=d_hist,
            n_history_layers=n_history_layers, d_behav=int(d_behav),
            n_cross=n_cross, n_unified_layers=n_unified_layers,
            ffn_mult=ffn_mult, dropout=dropout, retrieval_slots=retrieval_slots,
            tabm_k=int(tabm_k), st_drop=st_drop, xp_drop=xp_drop,
            n_finetune_extras=n_finetune_extras, max_hist_uni=int(max_hist_uni),
        )
        self.view_name = view_name
        self.d_model = d_model
        self.d_behav = int(d_behav)
        self.tabm_k = int(tabm_k)
        self.st_drop = st_drop
        self.xp_drop = xp_drop
        self.max_hist_uni = int(max_hist_uni)
        self.inference_domain = RAND_DOM

        if phi_knots is None:
            phi_knots = np.linspace(0.0, 1.0, 63, dtype=np.float32)
        self.register_buffer("phi_knots", torch.tensor(phi_knots, dtype=torch.float32))
        self.register_buffer("knot_mult", torch.tensor(KNOT_MULT, dtype=torch.float32))
        self.register_buffer("dense_mean", torch.zeros(n_dense))
        self.register_buffer("dense_std", torch.ones(n_dense))

        d = d_model
        self.foundation = RoPECausalHistoryFoundation(
            d_model=d_hist, n_heads=8, n_layers=n_history_layers, dropout=min(dropout, 0.08)
        )
        self.hist_to_rank = nn.Linear(d_hist, d) if d_hist != d else nn.Identity()
        self.hist_type_emb = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.cand_type_emb = nn.Parameter(torch.randn(1, 1, d) * 0.02)

        self.behav_enc: BehavioralContentEncoder | None = None

        self.intent_proj = nn.Sequential(nn.Linear(N_INTENT_V3, d), nn.GELU(), nn.Linear(d, d))
        nn.init.zeros_(self.intent_proj[2].weight); nn.init.zeros_(self.intent_proj[2].bias)
        self.intent_wide = nn.Linear(N_INTENT_V3, 1)
        nn.init.zeros_(self.intent_wide.weight); nn.init.zeros_(self.intent_wide.bias)

        self.category = nn.Embedding(N_CATEGORIES, d)
        self.candidate_content = nn.Linear(5 * EMBEDDING_DIM, d)
        self.behav_proj = nn.Linear(self.d_behav, d)
        nn.init.zeros_(self.behav_proj.weight); nn.init.zeros_(self.behav_proj.bias)
        self.candidate_missing_vec = nn.Parameter(torch.zeros(d))
        self.dense_mlp = nn.Sequential(nn.Linear(n_dense, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.candidate_norm = nn.LayerNorm(d)
        self.fbins = nn.ModuleList([nn.Embedding(68, d // 4) for _ in range(5)])
        self.fbin_proj = nn.Linear(5 * (d // 4), d)
        nn.init.zeros_(self.fbin_proj.weight); nn.init.zeros_(self.fbin_proj.bias)

        self.retrieval = HistoryRetrieval(d, retrieval_slots, dropout)
        self.domain = nn.Embedding(3, d)
        nn.init.normal_(self.domain.weight, std=0.02)
        self.cross_net = nn.ModuleList(LowRankCross(d, rank=max(32, d // 4), dropout=dropout) for _ in range(n_cross))

        self.unified_blocks = nn.ModuleList(
            UnifiedCoAttnBlockV2(d, n_heads, n_ch_edges=8, n_cc_edges=14, ffn_mult=ffn_mult, dropout=dropout)
            for _ in range(n_unified_layers)
        )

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

    def attach_behav_encoder(self, ckpt_path: Path | None, dev: torch.device):
        if ckpt_path is not None and ckpt_path.exists():
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            d_out = int(ck["d_out"])
            assert d_out == self.d_behav, f"BehavMetric d_out={d_out} != model d_behav={self.d_behav}"
            enc = BehavioralContentEncoder(d_hid=int(ck["d_hid"]), d_out=d_out, use_id=False).to(dev)
            enc.load_state_dict(ck["pure_state"], strict=False)
            enc.eval()
            for p in enc.parameters():
                p.requires_grad_(False)
            self.behav_enc = enc
            print(f"[OneTrans-v2] Attached frozen BehavMetric-{d_out} ({ckpt_path.name})!", flush=True)

    def set_dense_scaling(self, mean: Tensor, std: Tensor) -> None:
        self.dense_mean.copy_(mean)
        self.dense_std.copy_(std.clamp_min(1e-3))

    def use_validation_domain(self) -> None:
        with torch.no_grad():
            self.domain.weight[VAL_DOM] = self.domain.weight[RAND_DOM]
        self.inference_domain = VAL_DOM

    def dense_features(self, batch: dict[str, Tensor]) -> Tensor:
        if self.training and self.xp_drop > 0.0:
            xp_col = 3 if self.view_name == "full_g16" else (20 if self.view_name == "poplight" else (8 if self.view_name == "full_luo_g16" else -1))
            if xp_col >= 0:
                B = batch["cand_mask"].shape[0]
                drop_f = (torch.rand((B, 1), device=batch["inputs"].device) < self.xp_drop)
                if drop_f.any():
                    b2 = dict(batch)
                    inp = batch["inputs"].clone()
                    inp[:, :, xp_col] = inp[:, :, xp_col].masked_fill(drop_f, 0.0)
                    b2["inputs"] = inp
                    batch = b2
        return compute_ultra_dense_block(batch, self.view_name, self.phi_knots, st_drop_p=self.st_drop, training=self.training)

    def _domain_vec(self, batch: dict[str, Tensor]) -> Tensor:
        mix = batch.get("domain_mix")
        if mix is None:
            B = batch["cand_mask"].shape[0]
            mix = F.one_hot(torch.full((B,), self.inference_domain, device=batch["cand_mask"].device), 3).float()
        return (mix.float() @ self.domain.weight)[:, None, :]

    def _encode_foundation(self, batch: dict[str, Tensor]):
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
        z_ch = self.foundation.encode(
            batch["user_unit"], _gather_seq(hist_u, perm), _gather_seq(batch["hist_has_emb"], perm) & valid_ch,
            _gather_seq(batch["hist_cat"], perm), _gather_seq(batch["hist_et"], perm), _gather_seq(batch["hist_es"], perm), valid_ch,
        )
        z_hist_orig = _gather_seq(z_ch[:, 1:], perm)
        ctx = self.hist_to_rank(torch.cat([z_ch[:, :1], z_hist_orig], dim=1))
        cmask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=hist_u.device), batch["hist_mask"]], dim=1)
        vmask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=hist_u.device), valid_ch], dim=1)
        return ctx, cmask, z_ch, vmask, hl, perm, valid_ch

    def compute_next_item_aux(self, z_ch: Tensor, batch: dict[str, Tensor], hist_item_orig: Tensor,
                              perm: Tensor, valid_ch: Tensor, max_queries: int = 2048, bank_size: int = 4096) -> Tensor:
        if perm is None:
            return z_ch.sum() * 0.0
        dev = z_ch.device
        iid_ch = _gather_seq(hist_item_orig, perm)
        hh_ch = _gather_seq(batch["hist_has_emb"], perm) & valid_ch
        hu_ch = _gather_seq(batch["hist_unit"], perm)
        hc_ch = _gather_seq(batch["hist_cat"], perm)
        het_ch = _gather_seq(batch["hist_et"], perm)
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
            return l_emb + 0.30 * l_cat + 0.15 * l_tx

    def forward(self, batch: dict[str, Tensor], dense: Tensor | None = None,
                with_position_scores: bool = False, return_members: bool = False,
                hist_item_for_aux: Tensor | None = None):
        if dense is None:
            dense = self.dense_features(batch)
        dense = ((dense - self.dense_mean) / self.dense_std).clamp(-6.0, 6.0)
        cand, user = batch["cand_unit"], batch["user_unit"]
        mask = batch["cand_mask"]
        B, M = mask.shape
        K = batch["hist_unit"].shape[1]
        w = mask.float()
        cnt = w.sum(1, keepdim=True).clamp_min(1.0)

        ctx, cmask, z_ch, vmask, hl, perm, valid_ch = self._encode_foundation(batch)
        next_loss = self.compute_next_item_aux(z_ch, batch, hist_item_for_aux, perm, valid_ch) if (hist_item_for_aux is not None and self.training) else None

        c_ok_f = (~batch["cand_no_emb"]).float()
        if self.behav_enc is not None:
            with torch.no_grad():
                c_bh = self.behav_enc.encode_pure(cand.float().reshape(-1, 128), batch["cand_cat"].reshape(-1)).view(B, M, self.d_behav) * c_ok_f[..., None]
                if K > 0:
                    h_bh = self.behav_enc.encode_pure(batch["hist_unit"].float().reshape(-1, 128), batch["hist_cat"].reshape(-1)).view(B, K, self.d_behav) * batch["hist_has_emb"][..., None].float()
                else:
                    h_bh = c_bh.new_zeros((B, 0, self.d_behav))
        else:
            c_bh = cand.float() * c_ok_f[..., None]
            h_bh = batch["hist_unit"].float() * batch["hist_has_emb"][..., None].float()

        z_last = z_ch[torch.arange(B, device=cand.device), hl]
        mi_w = self.foundation.mi_attn(z_ch).masked_fill(~vmask[..., None], PADDING_LOGIT)
        mi_a = torch.softmax(mi_w.float(), dim=1).to(z_ch.dtype)
        mi_st = torch.einsum("blk,bld->bkd", mi_a, z_ch)

        with full_precision(z_last):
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

            if K > 0:
                cos_bh_h = torch.einsum("bmd,bkd->bmk", c_bh, h_bh) * batch["hist_has_emb"][:, None, :].float()
                bh_max = cos_bh_h.masked_fill(~batch["hist_has_emb"][:, None, :], -1.0).max(dim=-1).values.clamp_min(0.0) * c_ok_f
                tx_m = ((batch["hist_et"] > 1) & batch["hist_has_emb"]).float()[:, None, :]
                bh_tx = (cos_bh_h * tx_m).sum(dim=-1) / tx_m.sum(dim=-1).clamp_min(1.0)
            else:
                cos_bh_h = c_bh.new_zeros((B, M, 0))
                bh_max = torch.zeros((B, M), device=cand.device)
                bh_tx = torch.zeros((B, M), device=cand.device)

            intent_feats = torch.stack([
                sim1, sims[..., 1], sims[..., 2], sims[..., 3], sims[..., 4], sims[..., 5], sims[..., 6],
                sim_mi_max, sim_raw1,
                _safe_zscore(sim1, w, cnt).clamp(-5.0, 5.0),
                _pct_rank(sim1.detach(), mask, cnt),
                (c_lp + 4.0).clamp(-6.0, 4.0) / 4.0,
                _safe_zscore(c_lp, w, cnt).clamp(-5.0, 5.0),
                p_tx,
                bh_max, bh_tx, _safe_zscore(bh_max, w, cnt).clamp(-5.0, 5.0),
            ], dim=-1)

        with torch.no_grad():
            c_ok_w = (mask & (~batch["cand_no_emb"])).float()[..., None]
            e_fmean = (cand.float() * c_ok_w).sum(dim=1, keepdim=True) / c_ok_w.sum(dim=1, keepdim=True).clamp_min(1.0)
            h85, _, htx, _ = _history_centroids(batch)
            cand_in = torch.cat([
                cand, (cand.float() - e_fmean).to(cand.dtype),
                cand * user[:, None, :], cand * h85[:, None, :].to(cand.dtype), cand * htx[:, None, :].to(cand.dtype),
            ], dim=-1)
        tok = (
            self.candidate_content(cand_in)
            + self.behav_proj(c_bh.to(cand.dtype))
            + self.category(batch["cand_cat"])
            + self.dense_mlp(dense)
            + self.intent_proj(intent_feats.to(dense.dtype))
            + batch["cand_no_emb"][..., None].float() * self.candidate_missing_vec
        )
        bins = (batch["cand_num"] * self.knot_mult).round().long().clamp(0, 67)
        tok = tok + self.fbin_proj(torch.cat([self.fbins[k](bins[..., k]) for k in range(5)], dim=-1))
        tok = self.candidate_norm(tok)
        dom = self._domain_vec(batch)
        tok = tok + dom
        if self.finetune_mlp is not None:
            tok = tok + self.finetune_mlp(batch["finetune_extras"])

        cos_h = torch.einsum("bmd,bkd->bmk", cand, batch["hist_unit"]) * batch["hist_has_emb"][:, None, :]
        tok = tok + self.retrieval(cand, batch["hist_unit"], batch["hist_has_emb"], batch["hist_et"], batch["hist_es"], cos_h, batch["cand_no_emb"])
        x0 = tok
        for cr in self.cross_net:
            tok = cr(x0, tok)

        K_u = min(K, self.max_hist_uni)
        with torch.no_grad():
            hm_f = batch["hist_mask"][:, :K_u].float()
            cos_cu = torch.einsum("bmd,bd->bm", cand.float(), user.float())
            cos_ch85 = torch.einsum("bmd,bd->bm", cand.float(), h85.float())
            prior_r = torch.cat([cos_cu[..., None], cos_h[:, :, :K_u].float()], dim=-1)
            z_u = torch.zeros((B, M, 1), device=cand.device, dtype=torch.float32)
            o_u = torch.ones((B, M, 1), device=cand.device, dtype=torch.float32)
            prior_b = torch.cat([z_u, cos_bh_h[:, :, :K_u].float()], dim=-1)
            sc_ch = ((batch["cand_cat"][:, :, None] == batch["hist_cat"][:, None, :K_u]) & batch["hist_mask"][:, None, :K_u]).float()
            tx_ch = ((batch["hist_et"][:, :K_u] > 1).float() * hm_f)[:, None, :].expand(B, M, K_u)
            ck_ch = ((batch["hist_et"][:, :K_u] == 1).float() * hm_f)[:, None, :].expand(B, M, K_u)
            rec_v = (1.0 / (1.0 + torch.arange(K_u, device=cand.device, dtype=torch.float32) / 4.0))[None, None, :]
            rec_ch = (rec_v * hm_f[:, None, :]).expand(B, M, K_u)
            dup_h = (cos_h[:, :, :K_u].float() > 0.95).float()
            ch_edges = torch.stack([
                prior_r, prior_b,
                torch.cat([z_u, sc_ch], -1), torch.cat([z_u, tx_ch], -1), torch.cat([z_u, ck_ch], -1),
                torch.cat([z_u, rec_ch], -1), torch.cat([o_u, torch.zeros((B, M, K_u), device=cand.device)], -1),
                torch.cat([z_u, dup_h], -1),
            ], dim=-1)  # [B, M, 1+K_u, 8]

            num_f = batch["cand_num"].float()
            f1, f2, f3, f4, f5 = num_f[..., 0], num_f[..., 1], num_f[..., 2], num_f[..., 3], num_f[..., 4]
            cos_cc = torch.einsum("bmd,bnd->bmn", cand.float(), cand.float())
            cos_bh_cc = torch.einsum("bmd,bnd->bmn", c_bh, c_bh)
            same_cat = (batch["cand_cat"][:, :, None] == batch["cand_cat"][:, None, :]).float()
            same_cf = (batch["cand_cat"][:, :, None] == batch["cand_cat"][:, None, :]) & mask[:, None, :]
            same_f2 = ((f2[:, :, None] - f2[:, None, :]).abs() < 1e-5).float() * (f2[:, :, None] > 1e-5).float()
            same_f1 = ((f1[:, :, None] - f1[:, None, :]).abs() < 1e-5).float()
            same_f3 = ((f3[:, :, None] - f3[:, None, :]).abs() < 1e-5).float()
            dup85 = (cos_cc > 0.85).float()
            dup92 = (cos_cc > 0.92).float()
            df1 = (f1[:, :, None] - f1[:, None, :]).clamp(-3.0, 3.0)
            df4 = (f4[:, :, None] - f4[:, None, :]).clamp(-3.0, 3.0)
            df5 = (f5[:, :, None] - f5[:, None, :]).clamp(-1.0, 1.0)
            d_sim = (sim1[:, :, None] - sim1[:, None, :]).clamp(-1.0, 1.0).detach()

            # O(1) EXACT Probe-3 micro-difference cosine projection on near-dup pairs (cos > 0.80)!
            nd_mask = ((cos_cc > 0.80) & (cos_cc < 0.9999)).float() * c_ok_f[:, :, None] * c_ok_f[:, None, :]
            inv_dist = torch.rsqrt((2.0 * (1.0 - cos_cc)).clamp_min(1e-4))
            udiff_h85 = ((cos_ch85[:, :, None] - cos_ch85[:, None, :]) * inv_dist * nd_mask).clamp(-2.0, 2.0)
            udiff_u = ((cos_cu[:, :, None] - cos_cu[:, None, :]) * inv_dist * nd_mask).clamp(-2.0, 2.0)

            cc_edges = torch.stack([
                cos_cc, cos_bh_cc, same_cat, same_f2, same_f1, same_f3, dup85, dup92,
                df1, df4, df5, d_sim, udiff_h85, udiff_u,
            ], dim=-1)  # [B, M, M, 14]

        x_h = ctx[:, :1 + K_u] + self.hist_type_emb
        cmask_u = cmask[:, :1 + K_u]
        x_c = tok + self.cand_type_emb
        for blk in self.unified_blocks:
            x_h, x_c = blk(x_h, cmask_u, x_c, mask, ch_edges, cc_edges, same_cf)
        tok = x_c + dom

        with full_precision(tok):
            wide = self.wide(dense.float()).squeeze(-1) + self.intent_wide(intent_feats.float()).squeeze(-1)
            hn = self.head_norm(tok.float())
            z = F.gelu(self.tabm_fc1(hn.unsqueeze(-2) * (1.0 + self.tabm_dr))) * (1.0 + self.tabm_ds)
            members = (z * self.tabm_out).sum(-1) + self.tabm_bias + wide.unsqueeze(-1)
            score = members if return_members else members.mean(dim=-1)

        if with_position_scores:
            with full_precision(tok):
                pos_score = self.position_head(tok.float()).squeeze(-1)
            return (score.float(), pos_score.float(), next_loss) if hist_item_for_aux is not None else (score.float(), pos_score.float())
        return (score.float(), next_loss) if hist_item_for_aux is not None else score.float()


@torch.no_grad()
def compute_compact_rank_and_dist(pos: Tensor, mask: Tensor, max_r: int = 255, max_d: int = 15) -> tuple[Tensor, Tensor]:
    p_inf = pos.long().masked_fill(~mask, 10**9)
    order = torch.argsort(p_inf, dim=1)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(pos.shape[1], device=pos.device)[None, :].expand_as(order))
    feed_m = mask.long().sum(dim=1, keepdim=True)
    dist = (feed_m - 1 - rank).clamp(0, max_d)
    return rank.clamp(0, max_r), dist


def make_idcg_lut(dev: torch.device) -> Tensor:
    lut = torch.zeros(65, dtype=torch.float32, device=dev)
    acc = 0.0
    for k in range(1, 65):
        acc += 1.0 / math.log2(k + 1.0)
        lut[k] = 1.0 / acc
    return lut


def hard_cat_neardup_pairwise_loss_idcg(
    scores: Tensor, target: Tensor, mask: Tensor,
    cand_cat: Tensor, cand_unit: Tensor, idcg_lut: Tensor, exam_off: Tensor | None = None,
) -> Tensor:
    """1/IDCG-weighted hard pairwise logistic loss targeting within-category & near-duplicate swaps!"""
    s = scores + exam_off if exam_off is not None else scores
    pos_m = (target > 0.5) & mask
    neg_m = (target < 0.5) & mask
    if not pos_m.any():
        return scores.sum() * 0.0
    with torch.no_grad():
        cos = torch.einsum("bmd,bnd->bmn", cand_unit.float(), cand_unit.float())
        same_c = cand_cat[:, :, None] == cand_cat[:, None, :]
        pair_w = (pos_m[:, :, None] & neg_m[:, None, :]).float() * (
            same_c.float() + 1.5 * (cos > 0.85).float() + 2.0 * (cos > 0.90).float()
        )
        w_idcg = idcg_lut[target.sum(1).long().clamp(0, 64)]  # [B]
    w_sum = pair_w.sum(dim=(1, 2))
    ok = w_sum > 0
    if not ok.any():
        return scores.sum() * 0.0
    diff = s[:, :, None] - s[:, None, :]
    loss_mat = F.softplus(-diff) * pair_w
    per_feed = (loss_mat.sum(dim=(1, 2)) / w_sum.clamp_min(1.0)) * w_idcg
    return per_feed[ok].sum() / w_idcg[ok].sum().clamp_min(1e-6)


def build_clean_normuon_adamw(model: nn.Module, lr: float, wd: float, found_lr_mult: float):
    to_muon = muon_parameter_names(model)
    f_ids = {id(p) for p in model.foundation.parameters()}
    muon_main, muon_found = [], []
    adam_dec_main, adam_dec_found, adam_nod_main, adam_nod_found = [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_f = id(p) in f_ids
        if n in to_muon:
            (muon_found if is_f else muon_main).append(p)
        else:
            no_d = (p.ndim < 2) or ("tabm_" in n) or ("domain" in n) or ("emb" in n) or ("norm" in n) or ("block_bias" in n) or ("type_emb" in n) or ("category" in n) or ("fbins" in n)
            if no_d:
                (adam_nod_found if is_f else adam_nod_main).append(p)
            else:
                (adam_dec_found if is_f else adam_dec_main).append(p)

    adam_groups = []
    if adam_dec_main: adam_groups.append({"params": adam_dec_main, "weight_decay": wd, "lr_mult": 1.0})
    if adam_dec_found: adam_groups.append({"params": adam_dec_found, "weight_decay": wd, "lr_mult": found_lr_mult})
    if adam_nod_main: adam_groups.append({"params": adam_nod_main, "weight_decay": 0.0, "lr_mult": 1.0})
    if adam_nod_found: adam_groups.append({"params": adam_nod_found, "weight_decay": 0.0, "lr_mult": found_lr_mult})
    adamw = torch.optim.AdamW(adam_groups, lr=lr, betas=ADAMW_BETAS, fused=torch.cuda.is_available())

    muon_groups = []
    if muon_main: muon_groups.append({"params": muon_main, "lr_mult": 1.0})
    if muon_found: muon_groups.append({"params": muon_found, "lr_mult": found_lr_mult})
    muon = MuonCompat(muon_groups, lr=lr, weight_decay=wd, momentum=MUON_MOMENTUM, nesterov=True, adjust_lr_fn="match_rms_adamw", normuon=True)
    return [adamw, muon]


def prefetch_epoch_batches(split: FastSplit, batch_list: list[np.ndarray], maxsize: int = 3):
    q: queue.Queue = queue.Queue(maxsize=maxsize)
    sentinel = object()

    def worker():
        try:
            for bf_arr in batch_list:
                b = split.gather(bf_arr, with_positions=True)
                q.put((bf_arr, b))
        except BaseException as exc:
            q.put(exc)
        finally:
            q.put(sentinel)

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    while True:
        item = q.get()
        if item is sentinel:
            break
        if isinstance(item, BaseException):
            raise item
        yield item
    th.join(timeout=1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", default="full_g16", choices=("full_g16", "poplight"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--foundation-ckpt", type=Path, required=True)
    ap.add_argument("--behav-ckpt", type=Path, required=True)
    ap.add_argument("--b-exam-2d", type=Path, default=None)
    ap.add_argument("--exam-alpha", type=float, default=0.25)
    ap.add_argument("--nn-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--hfeat-dir", type=Path, required=True)
    ap.add_argument("--f32-dir", type=Path, required=True)
    ap.add_argument("--g16-dir", type=Path, default=None)
    ap.add_argument("--phi-npz", type=Path, required=True)
    ap.add_argument("--p-rand", type=Path, required=True)
    ap.add_argument("--scroll-npz", type=Path, default=None, help="Exact Scroll-MLE v2 table (beta_mle[raw_pos] on ALL feeds!)")
    ap.add_argument("--scroll-key", default="beta_mle")
    ap.add_argument("--scroll-alpha", type=float, default=0.85)
    ap.add_argument("--teacher", type=Path, default=None)
    ap.add_argument("--teacher-weight", type=float, default=0.58)
    ap.add_argument("--fm-prob", type=float, default=0.25)
    ap.add_argument("--dup-w", type=float, default=0.15)
    ap.add_argument("--next-w", type=float, default=0.08)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--n-cross", type=int, default=3)
    ap.add_argument("--n-unified", type=int, default=4)
    ap.add_argument("--max-hist-uni", type=int, default=48)
    ap.add_argument("--tabm-k", type=int, default=12)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--st-drop", type=float, default=0.25)
    ap.add_argument("--xp-drop", type=float, default=0.25)
    ap.add_argument("--epochs", type=float, default=7.0)
    ap.add_argument("--warmup-steps", type=int, default=800)
    ap.add_argument("--cooldown-frac", type=float, default=0.22)
    ap.add_argument("--rand-cd-rate", type=float, default=0.10)
    ap.add_argument("--max-cand", type=int, default=24576)
    ap.add_argument("--max-feeds", type=int, default=384)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--found-lr-mult", type=float, default=0.25)
    ap.add_argument("--pos-w-start", type=float, default=0.40)
    ap.add_argument("--pos-w-end", type=float, default=0.08)
    ap.add_argument("--pos-temp", type=float, default=10.0)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=3101)
    ap.add_argument("--storage", choices=("gpu", "cpu"), default="cpu")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    a.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    phi_knots = np.load(a.phi_npz)["phi_knots"].astype(np.float32) if a.phi_npz.exists() else None
    f32 = a.f32_dir if a.f32_dir.exists() else None
    g16_tr = a.g16_dir if ("g16" in a.view and a.g16_dir is not None and a.g16_dir.exists()) else None

    scroll_tbl = None
    if a.scroll_npz is not None and a.scroll_npz.exists() and a.scroll_alpha > 0.0:
        arr_s = np.load(a.scroll_npz)
        s_vec = arr_s[a.scroll_key].astype(np.float32) if hasattr(arr_s, "files") else arr_s.astype(np.float32)
        scroll_tbl = torch.from_numpy((a.scroll_alpha * s_vec).astype(np.float32)).to(dev)
        print(f"[OneTrans-v3 SCROLL-MLE v2] Loaded {a.scroll_npz.name}[{a.scroll_key}] alpha={a.scroll_alpha} pos0={float(scroll_tbl[0]):+.4f} (ALL feeds!)", flush=True)
    b_exam_2d = None if scroll_tbl is not None else (torch.from_numpy(np.load(a.b_exam_2d).astype(np.float32)).to(dev) if (a.b_exam_2d is not None and a.b_exam_2d.exists() and a.exam_alpha > 0.0) else None)
    idcg_lut = make_idcg_lut(dev)

    tr = ExactF32FastSplit("train", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16_tr, dev, storage=a.storage)
    val = FastSplit("val", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16_tr, dev, storage=a.storage)
    test = FastSplit("test", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16_tr, dev, storage=a.storage)

    p_rand = np.nan_to_num(np.load(a.p_rand).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    p_rand[tr.feed_sizes < 50] = 0.0
    tr.set_domain_mix(p_rand)
    rand_feeds = np.flatnonzero((p_rand > 0.5) & (tr.feed_sizes >= 50))
    expl = ExplorationStream(tr.feed_sizes, rand_feeds, a.rand_cd_rate, a.seed + 77, a.max_cand, a.max_feeds)

    tr_hist_item = tr_hist_off = tr_hist_len = None
    if a.next_w > 0.0:
        tr_hist_item = np.load(a.nn_dir / "train/history__item_id.npy", mmap_mode="r")
        tr_hist_len = np.load(a.nn_dir / "train/h.npy").astype(np.int64)
        tr_hist_off = np.r_[0, np.cumsum(tr_hist_len[:-1], dtype=np.int64)]

    teacher = None
    if a.teacher is not None and a.teacher.exists() and a.teacher_weight > 0.0:
        teacher = torch.from_numpy(np.asarray(np.load(a.teacher, mmap_mode="r"), dtype=np.float16)).to(tr.sdev)
        print(f"[OneTrans-v2] Loaded teacher {a.teacher.name} (tw={a.teacher_weight}, fm_prob={a.fm_prob})", flush=True)

    fck = torch.load(a.foundation_ckpt, map_location="cpu", weights_only=False) if a.foundation_ckpt.exists() else None
    d_hist = int(fck["cfg"]["d_model"]) if fck is not None else 384
    n_hl = int(fck["cfg"]["n_layers"]) if fck is not None else 4
    d_behav = int(torch.load(a.behav_ckpt, map_location="cpu", weights_only=False)["d_out"]) if a.behav_ckpt.exists() else 128

    model = OneTransUnifiedV2Ranker(
        view_name=a.view, d_model=a.d_model, n_heads=a.n_heads, d_hist=d_hist, n_history_layers=n_hl,
        d_behav=d_behav, n_cross=a.n_cross, n_unified_layers=a.n_unified, tabm_k=a.tabm_k,
        dropout=a.dropout, st_drop=a.st_drop, xp_drop=a.xp_drop, max_hist_uni=a.max_hist_uni, phi_knots=phi_knots,
    ).to(dev)
    if fck is not None:
        model.foundation.load_state_dict(fck["state"], strict=True)
    model.attach_behav_encoder(a.behav_ckpt, dev)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[OneTrans-v2] view={a.view} d={a.d_model} d_hist={d_hist}({n_hl}L) d_behav={d_behav} L_uni={a.n_unified} params={n_params:,}", flush=True)

    all_feeds = np.arange(tr.n_feeds, dtype=np.int64)
    mu, sd = compute_dense_stats(tr, model, all_feeds, n_batches=80, seed=a.seed)
    model.set_dense_scaling(mu, sd)

    opts = build_clean_normuon_adamw(model, lr=a.lr, wd=0.02, found_lr_mult=a.found_lr_mult)
    steps_per_ep = len(plan_bucket_batches(tr.feed_sizes, all_feeds, a.max_cand, a.max_feeds, shuffle=False))
    total_steps = int(round(steps_per_ep * a.epochs))
    sched = WSDSchedule.from_fraction(total_steps, a.lr, a.warmup_steps, a.cooldown_frac)
    print(f"[OneTrans-v2] steps/ep={steps_per_ep:,} total={total_steps:,} cooldown_from={sched.cooldown_start:,}", flush=True)

    _, _, late_v = val_splits(str(a.nn_dir))
    all_v = val.feed_sizes > 0
    rng = np.random.default_rng(a.seed)
    best_ndcg, best_qsm = -1.0, 999.0
    log = []
    step = 0
    loss_acc = dup_acc = 0.0
    n_acc = 0

    def evaluate(tag: str):
        nonlocal best_ndcg, best_qsm
        vs = predict_split(model, val)
        nd = ndcg_by_group(val.targets, vs, val.feed_sizes, (None,))["ndcg"]
        qa = float(qsm_loss_np(vs, val.targets, val.feed_sizes, all_v))
        ql = float(qsm_loss_np(vs, val.targets, val.feed_sizes, late_v))
        co_v = np.r_[0, np.cumsum(val.feed_sizes, dtype=np.int64)]
        h1 = float(np.mean([val.targets[co_v[i] + int(np.argmax(vs[co_v[i]:co_v[i+1]]))] for i in range(len(val.feed_sizes))]))
        rec = dict(
            step=step, ep=round(step / steps_per_ep, 2), lr=round(sched.lr(step), 6),
            loss=round(loss_acc / max(1, n_acc), 5), dup_l=round(dup_acc / max(1, n_acc), 4),
            val=round(float(nd.mean()), 6), late=round(float(nd[late_v].mean()), 6), h1=round(h1, 5),
            qsm=round(qa, 5), qsm_late=round(ql, 5), mins=round((time.time() - t0) / 60.0, 1),
        )
        log.append(rec)
        print(
            f"  [{tag:5s}] step={step:6d} ep={rec['ep']:.2f} | val={rec['val']:.5f} late={rec['late']:.5f} H@1={rec['h1']:.5f} "
            f"| QSM={qa:.5f} Ql={ql:.5f} | L={rec['loss']:.4f} Ldup={rec['dup_l']:.3f} ({rec['mins']:.1f}m)",
            flush=True,
        )
        if rec["val"] > best_ndcg:
            best_ndcg = rec["val"]
            np.save(a.output / "val_scores_best.npy", vs)
            np.save(a.output / "test_scores_best.npy", predict_split(model, test))
        if qa < best_qsm:
            best_qsm = qa
            np.save(a.output / "val_scores_qsm.npy", vs)
            np.save(a.output / "test_scores_qsm.npy", predict_split(model, test))
            st = {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("behav_enc.")}
            torch.save({"arch": "onetrans_v2", "cfg": model.cfg, "state": st, "step": step, "log": log}, a.output / "best_qsm.pt")

    model.train()
    t_train = time.time()
    while step < total_steps:
        raw_batches = plan_bucket_batches(tr.feed_sizes, all_feeds, a.max_cand, a.max_feeds, shuffle=True, rng=rng)
        ep_batches = []
        sim_step = step
        for bf in raw_batches:
            if sim_step >= total_steps:
                break
            if sched.in_cooldown(sim_step) and expl.should_replace():
                bf = expl.next_batch()
            ep_batches.append(np.asarray(bf, dtype=np.int64))
            sim_step += 1

        for bf_arr, b in prefetch_epoch_batches(tr, ep_batches, maxsize=3):
            base_lr = sched.lr(step)
            for o in opts:
                for g in o.param_groups:
                    g["lr"] = base_lr * g.get("lr_mult", 1.0)

            is_fm = (a.fm_prob > 0.0) and (rng.random() < a.fm_prob)
            if is_fm:
                b = make_uniform_subfeed_batch(b, p_lo=0.55, p_hi=0.90)
            h_items = gather_hist_items(bf_arr, tr_hist_item, tr_hist_off, tr_hist_len, b["hist_mask"].shape[1], dev) if tr_hist_item is not None else None

            dense = model.dense_features(b)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                out = model(b, dense, with_position_scores=True, return_members=True, hist_item_for_aux=h_items)
            sc, psc, l_next = (out[0], out[1], out[2]) if h_items is not None else (out[0], out[1], None)

            exam_off = None
            if scroll_tbl is not None:
                exam_off = scroll_tbl[b["position"].long().clamp(0, len(scroll_tbl) - 1)] * b["cand_mask"].float()
            elif b_exam_2d is not None and not is_fm:
                rk, dist = compute_compact_rank_and_dist(b["position"], b["cand_mask"], b_exam_2d.shape[0] - 1, b_exam_2d.shape[1] - 1)
                exam_off = a.exam_alpha * b_exam_2d[rk, dist] * b["domain_mix"][:, 0:1]

            y_norm = b["target"] / b["target"].sum(1, keepdim=True).clamp_min(1.0)
            sc_ck = sc + exam_off.unsqueeze(-1) if exam_off is not None else sc
            loss_ck = sum(equal_feed_listwise_loss(sc_ck[..., k], y_norm, b["cand_mask"], a.max_feeds) for k in range(a.tabm_k)) / float(a.tabm_k)

            if teacher is not None:
                t_sc = teacher[b["cand_row"].to(teacher.device)].to(dev, non_blocking=True).float()
                t_prob = torch.softmax(t_sc.masked_fill(~b["cand_mask"], PADDING_LOGIT), dim=1) * b["cand_mask"]
                loss_kd = sum(equal_feed_listwise_loss(sc[..., k], t_prob, b["cand_mask"], a.max_feeds) for k in range(a.tabm_k)) / float(a.tabm_k)
                loss = (1.0 - a.teacher_weight) * loss_ck + a.teacher_weight * loss_kd
            else:
                loss = loss_ck

            if a.dup_w > 0.0:
                l_dup = hard_cat_neardup_pairwise_loss_idcg(sc.mean(dim=-1), b["target"], b["cand_mask"], b["cand_cat"], b["cand_unit"], idcg_lut, exam_off)
                loss = loss + a.dup_w * l_dup
                dup_acc += float(l_dup.item())

            pw = sched.pos_weight(step, a.pos_w_start, a.pos_w_end)
            if not is_fm:
                loss = loss + prod_order_aux_loss(psc, b["position"], b["cand_mask"], b["domain_mix"][:, 0], a.pos_temp, pw, a.max_feeds)
            if l_next is not None:
                loss = loss + a.next_w * l_next

            for o in opts:
                o.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for o in opts:
                o.step()
            loss_acc += float(loss.item())
            n_acc += 1
            step += 1

            if step == 25 or step % 500 == 0:
                el = time.time() - t_train
                rate = step / max(el, 1e-3)
                print(f"  [OneTrans-v2 hb] step {step:6d}/{total_steps} ({100*step/total_steps:4.1f}%) | L={float(loss.item()):.4f} | {rate:.2f} st/s | eta={(total_steps-step)/max(rate,1e-6)/60:.1f}m", flush=True)
            if step % a.eval_every == 0:
                evaluate("eval")
                loss_acc = dup_acc = 0.0; n_acc = 0
                model.train()

    evaluate("final")
    vs = predict_split(model, val)
    ts = predict_split(model, test)
    np.save(a.output / "val_scores.npy", vs)
    np.save(a.output / "test_scores.npy", ts)
    st = {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("behav_enc.")}
    torch.save({"arch": "onetrans_v2", "cfg": model.cfg, "state": st, "step": step, "log": log}, a.output / "last.pt")
    (a.output / "log.json").write_text(json.dumps(log, indent=2))
    print(f"[OneTrans-v2] DONE {a.output} in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
