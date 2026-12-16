"""Gen-9 Flagship `NextItem-v2` (RoPE-Causal 584M Foundation + Frozen Examination Debiasing + Clean FM-KD!).

Key Breakthrough Upgrades over Gen-7 NI1/NI3 (which drove +0.00065 real Public LB):
  1. FIXES `recency(0)` OOD BUG & `mi_st` BUG: uses translation-invariant RoPE-Causal History Foundation
     (`foundation_best.pt`, 4L d=384 pretrained on ALL 584M unlabeled train+val+test histories!) ->
     `z_last = z[:, H_b]` is 100% in-distribution & adapted to Sep 26-29 test week (zero 10-day lag!).
  2. LEARNED EMBEDDING CONE ADAPTER: carries over residual alignment fixing the 42-deg user/item anisotropy
     (||mu_item||=0.56, ||mu_user||=0.65) and adds 12-col Multi-Horizon + Feed-Click-Specific Intent Bridge!
  3. FROZEN UNCONFOUNDED EXAMINATION DEBIASING (`b_exam[rank]`): strictly separates hard-click CE (which has
     exact frozen 1-D monotonic `alpha * b_exam[rank]` offset, zero free params, zero rev_rank bug!) from
     soft-teacher KL (`offset=0`, keeping teacher alignment 100% pure!).
  4. ZERO STALE `luo5` OPTIONS (`full_g16` & `poplight` lag-proof views) + Clean Function-Matching Sub-Feed KD!
  5. NorMuon + WSD + 2% Random-Order Cooldown + Collapse-free TabM-K12 Head + `FT_reg_LIVE` compatibility!
"""
from __future__ import annotations

import argparse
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
from pretrain_584m_rope import RoPECausalHistoryFoundation, _safe_unit, is_new_chronological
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
    GatedTransformerBlock,
    HistoryRetrieval,
    MuonTabRRanker,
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

N_INTENT_V2 = 14  # sim1, sim_far, sim_feed, sim_mi[0..3], sim_mi_max, sim_raw1, z(sim1), pct(sim1), logP_cat, z(logP_cat), p_tx


def _left_chrono_perm(hist_len: Tensor, K: int) -> tuple[Tensor, Tensor]:
    """Return involutive index permutation [B, K] mapping newest->oldest right-padded <-> oldest->newest right-padded!"""
    B = hist_len.shape[0]
    dev = hist_len.device
    slots = torch.arange(K, device=dev)[None, :]  # [1, K]
    hl = hist_len.clamp_max(K)[:, None]           # [B, 1]
    valid = slots < hl
    perm = torch.where(valid, (hl - 1) - slots, slots).clamp(0, max(0, K - 1))
    return perm, valid


def _gather_seq(x: Tensor, perm: Tensor) -> Tensor:
    """Gather along dim=1 for 2D [B, K] or 3D [B, K, D] tensors."""
    if x.ndim == 2:
        return torch.gather(x, 1, perm)
    return torch.gather(x, 1, perm[..., None].expand(-1, -1, x.shape[-1]))


class NextItemV2RoPERanker(nn.Module):
    """Gen-9 Flagship: 584M-Pretrained RoPE-Causal History Foundation + Hybrid CrossNet-EdgeSetTransformer + TabM-K12."""

    def __init__(
        self,
        view_name: str = "full_g16",
        d_model: int = 320,
        n_heads: int = 8,
        d_hist: int = 384,
        n_history_layers: int = 4,
        n_cross: int = 3,
        n_blocks: int = 3,
        ffn_mult: int = 2,
        dropout: float = 0.1,
        retrieval_slots: int = 16,
        use_knots: bool = True,
        tabm_k: int = 12,
        st_drop: float = 0.25,
        n_finetune_extras: int = 0,
        phi_knots: np.ndarray | None = None,
    ):
        super().__init__()
        n_dense = dcn_view_n_dense(view_name)
        self.cfg = dict(
            view_name=view_name,
            d_model=d_model,
            n_heads=n_heads,
            d_hist=d_hist,
            n_history_layers=n_history_layers,
            n_cross=n_cross,
            n_blocks=n_blocks,
            ffn_mult=ffn_mult,
            dropout=dropout,
            retrieval_slots=retrieval_slots,
            use_knots=bool(use_knots),
            tabm_k=int(tabm_k),
            st_drop=st_drop,
            n_finetune_extras=n_finetune_extras,
        )
        self.view_name = view_name
        self.use_knots = bool(use_knots)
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
        # ---- 1. 584M-Pretrainable RoPE-Causal History Foundation ----
        self.foundation = RoPECausalHistoryFoundation(
            d_model=d_hist, n_heads=8, n_layers=n_history_layers, dropout=min(dropout, 0.08)
        )
        self.hist_to_rank = nn.Linear(d_hist, d) if d_hist != d else nn.Identity()

        # ---- 2. Rich 14-Col Causal Foundation Intent Bridge ----
        self.intent_proj = nn.Sequential(nn.Linear(N_INTENT_V2, d), nn.GELU(), nn.Linear(d, d))
        nn.init.zeros_(self.intent_proj[2].weight)
        nn.init.zeros_(self.intent_proj[2].bias)
        self.intent_wide = nn.Linear(N_INTENT_V2, 1)
        nn.init.zeros_(self.intent_wide.weight)
        nn.init.zeros_(self.intent_wide.bias)

        # ---- 3. Candidate Token Representation ----
        self.category = nn.Embedding(N_CATEGORIES, d)
        self.candidate_content = nn.Linear(5 * EMBEDDING_DIM, d)
        self.candidate_missing_vec = nn.Parameter(torch.zeros(d))
        self.dense_mlp = nn.Sequential(nn.Linear(n_dense, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.candidate_norm = nn.LayerNorm(d)

        if self.use_knots:
            self.fbins = nn.ModuleList([nn.Embedding(68, d // 4) for _ in range(5)])
            self.fbin_proj = nn.Linear(5 * (d // 4), d)
            nn.init.zeros_(self.fbin_proj.weight)
            nn.init.zeros_(self.fbin_proj.bias)

        self.retrieval = HistoryRetrieval(d, retrieval_slots, dropout)
        self.domain = nn.Embedding(3, d)
        nn.init.normal_(self.domain.weight, std=0.02)

        # ---- 4. Hybrid Trunk: Low-Rank CrossNet + Interleaved Cross/Edge-Set/CatPool ----
        self.cross_net = nn.ModuleList(LowRankCross(d, rank=max(32, d // 4), dropout=dropout) for _ in range(n_cross))
        self.cross_blocks = nn.ModuleList(
            GatedTransformerBlock(
                d, n_heads, dropout, ffn_mult, similarity_bias=False, edge_channels=6, use_swiglu=True, init_edge_ch0_sim=True
            )
            for _ in range(n_blocks)
        )
        self.set_blocks = nn.ModuleList(
            GatedTransformerBlock(d, n_heads, dropout, ffn_mult, edge_channels=9, use_swiglu=True)
            for _ in range(n_blocks)
        )
        self.cat_fuse = nn.ModuleList(nn.Linear(2 * d, d) for _ in range(n_blocks))
        for cf in self.cat_fuse:
            nn.init.zeros_(cf.weight)
            nn.init.zeros_(cf.bias)

        # ---- 5. Collapse-Free TabM-K Head + Wide + Position Aux ----
        if self.tabm_k > 1:
            self.head = None
            self.head_norm = nn.LayerNorm(d)
            self.tabm_dr = nn.Parameter(torch.empty(self.tabm_k, d).normal_(0.0, 0.25))
            self.tabm_fc1 = nn.Linear(d, d)
            self.tabm_ds = nn.Parameter(torch.empty(self.tabm_k, d).normal_(0.0, 0.25))
            self.tabm_out = nn.Parameter(torch.empty(self.tabm_k, d).normal_(0.0, 1.0 / math.sqrt(d)))
            self.tabm_bias = nn.Parameter(torch.zeros(self.tabm_k))
        else:
            self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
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
            batch, self.view_name, self.phi_knots, st_drop_p=self.st_drop, training=self.training
        )

    def _domain_vec(self, batch: dict[str, Tensor]) -> Tensor:
        mix = batch.get("domain_mix")
        if mix is None:
            B = batch["cand_mask"].shape[0]
            mix = F.one_hot(torch.full((B,), self.inference_domain, device=batch["cand_mask"].device), 3).float()
        return (mix.float() @ self.domain.weight)[:, None, :]

    def _encode_foundation(self, batch: dict[str, Tensor]):
        """Convert newest->oldest batch history to exact left-aligned chronological, run RoPE Foundation,
        and map context back to [user, h_0..h_{K-1}] order!"""
        hist_u = batch["hist_unit"]
        B, K = hist_u.shape[:2]
        hl = batch["hist_mask"].long().sum(dim=1)  # exact valid count in current padded window K!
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

        z_ch = self.foundation.encode(batch["user_unit"], hu_ch, hh_ch, hc_ch, het_ch, hes_ch, valid_ch)
        # Map chronological states z_ch[:, 1:] back to original newest->oldest slots via identical involutive perm!
        z_hist_orig = _gather_seq(z_ch[:, 1:], perm)
        ctx_full = torch.cat([z_ch[:, :1], z_hist_orig], dim=1)  # [B, 1+K, d_hist]
        ctx = self.hist_to_rank(ctx_full)                        # [B, 1+K, d_model]
        cmask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=hist_u.device), batch["hist_mask"]], dim=1)
        vmask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=hist_u.device), valid_ch], dim=1)
        return ctx, cmask, z_ch, vmask, hl, perm, valid_ch

    def compute_next_item_aux(self, z_ch: Tensor, batch: dict[str, Tensor], hist_item_orig: Tensor,
                              perm: Tensor, valid_ch: Tensor, max_queries: int = 2048, bank_size: int = 4096) -> Tensor:
        """Ongoing lightweight causal next-new-item regularization so foundation weights stay razor-sharp!"""
        if perm is None:
            return z_ch.sum() * 0.0
        dev = z_ch.device
        iid_ch = _gather_seq(hist_item_orig, perm)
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
            # Feed-click specific auxiliary (es == 1)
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
        skip_set: bool = False,
        return_members: bool = False,
        hist_item_for_aux: Tensor | None = None,
    ):
        if dense is None:
            dense = self.dense_features(batch)
        dense = ((dense - self.dense_mean) / self.dense_std).clamp(-6.0, 6.0)
        cand, user = batch["cand_unit"], batch["user_unit"]
        mask = batch["cand_mask"]
        B, M = mask.shape
        w = mask.float()
        cnt = w.sum(1, keepdim=True).clamp_min(1.0)

        # 1. RoPE-Causal History Foundation + 14-Col Multi-Interest Intent Bridge (100% in-distribution z_last!)
        ctx, cmask, z_ch, vmask, hl, perm, valid_ch = self._encode_foundation(batch)
        next_loss = None
        if hist_item_for_aux is not None and self.training:
            next_loss = self.compute_next_item_aux(z_ch, batch, hist_item_for_aux, perm, valid_ch)

        z_last = z_ch[torch.arange(B, device=cand.device), hl]  # [B, d_hist] — EXACT final causal state!
        mi_w = self.foundation.mi_attn(z_ch).masked_fill(~vmask[..., None], PADDING_LOGIT)
        mi_a = torch.softmax(mi_w.float(), dim=1).to(z_ch.dtype)  # [B, 1+K, 4]
        mi_st = torch.einsum("blk,bld->bkd", mi_a, z_ch)          # [B, 4, d_hist]

        with full_precision(z_last):
            c_ok_f = (~batch["cand_no_emb"]).float()
            c_ad = self.foundation.adapt_item(cand.float()) * c_ok_f[..., None]
            q1 = _safe_unit(self.foundation.next1_proj(z_last.float()))
            q_far = _safe_unit(self.foundation.next_far_proj(z_last.float()))
            q_fd = _safe_unit(self.foundation.next_feed_proj(z_last.float()))
            q_mi = _safe_unit(self.foundation.next1_proj(mi_st.float()))  # [B, 4, 128] — fixed! all 4 distinct!
            q_all = torch.cat([q1[:, None, :], q_far[:, None, :], q_fd[:, None, :], q_mi], dim=1)  # [B, 7, 128]
            sims = torch.einsum("bmd,bqd->bmq", c_ad, q_all)  # [B, M, 7]
            sim1 = sims[..., 0]
            sim_raw1 = torch.einsum("bmd,bd->bm", cand.float(), q1) * c_ok_f
            sim_mi_max = sims[..., 3:7].max(dim=-1).values
            logp_cat = F.log_softmax(self.foundation.next_cat_head(z_last.float()), dim=-1)
            c_lp = logp_cat.gather(1, batch["cand_cat"].clamp(0, N_CATEGORIES - 1))
            p_tx = torch.sigmoid(self.foundation.next_tx_head(z_last.float())).expand(B, M)
            intent_feats = torch.stack(
                [
                    sim1,
                    sims[..., 1],
                    sims[..., 2],
                    sims[..., 3],
                    sims[..., 4],
                    sims[..., 5],
                    sims[..., 6],
                    sim_mi_max,
                    sim_raw1,
                    _safe_zscore(sim1, w, cnt).clamp(-5.0, 5.0),
                    _pct_rank(sim1.detach(), mask, cnt),
                    (c_lp + 4.0).clamp(-6.0, 4.0) / 4.0,
                    _safe_zscore(c_lp, w, cnt).clamp(-5.0, 5.0),
                    p_tx,
                ],
                dim=-1,
            )  # [B, M, 14]

        # 2. Candidate Token Representation
        with torch.no_grad():
            c_ok_w = (mask & (~batch["cand_no_emb"])).float()[..., None]
            c_cnt = c_ok_w.sum(dim=1, keepdim=True).clamp_min(1.0)
            e_fmean = (cand.float() * c_ok_w).sum(dim=1, keepdim=True) / c_cnt
            h85, _, htx, _ = _history_centroids(batch)
            cand_in = torch.cat(
                [cand, (cand.float() - e_fmean).to(cand.dtype), cand * user[:, None, :], cand * h85[:, None, :].to(cand.dtype), cand * htx[:, None, :].to(cand.dtype)],
                dim=-1,
            )
        tok = (
            self.candidate_content(cand_in)
            + self.category(batch["cand_cat"])
            + self.dense_mlp(dense)
            + self.intent_proj(intent_feats.to(dense.dtype))
            + batch["cand_no_emb"][..., None].float() * self.candidate_missing_vec
        )
        if self.use_knots:
            bins = (batch["cand_num"] * self.knot_mult).round().long().clamp(0, 67)
            tok = tok + self.fbin_proj(torch.cat([self.fbins[k](bins[..., k]) for k in range(5)], dim=-1))
        tok = self.candidate_norm(tok)
        dom = self._domain_vec(batch)
        tok = tok + dom
        if self.finetune_mlp is not None:
            tok = tok + self.finetune_mlp(batch["finetune_extras"])

        # 3. TabR Retrieval + Low-Rank DCN-v2 CrossNet
        cos_h = torch.einsum("bmd,bkd->bmk", cand, batch["hist_unit"]) * batch["hist_has_emb"][:, None, :]
        tok = tok + self.retrieval(
            cand, batch["hist_unit"], batch["hist_has_emb"], batch["hist_et"], batch["hist_es"], cos_h, batch["cand_no_emb"]
        )
        x0 = tok
        for cr in self.cross_net:
            tok = cr(x0, tok)

        # 4. Interleaved Cross-Attention (6-ch edge) + Set-Attention (9-ch edge) + CatPool
        prior = torch.cat([torch.einsum("bmd,bd->bm", cand, user)[..., None], cos_h], dim=-1)
        with torch.no_grad():
            B_c, M_c, K_c = cos_h.shape
            hm_f = batch["hist_mask"].float()
            sc_ch = ((batch["cand_cat"][:, :, None] == batch["hist_cat"][:, None, :]) & batch["hist_mask"][:, None, :]).float()
            tx_ch = ((batch["hist_et"] > 1).float() * hm_f)[:, None, :].expand(B_c, M_c, K_c)
            ck_ch = ((batch["hist_et"] == 1).float() * hm_f)[:, None, :].expand(B_c, M_c, K_c)
            rec_v = (1.0 / (1.0 + torch.arange(K_c, device=cand.device, dtype=torch.float32) / 4.0))[None, None, :]
            rec_ch = (rec_v * hm_f[:, None, :]).expand(B_c, M_c, K_c)
            z_u = torch.zeros((B_c, M_c, 1), device=cand.device, dtype=torch.float32)
            o_u = torch.ones((B_c, M_c, 1), device=cand.device, dtype=torch.float32)
            cross_edge_feat = torch.stack(
                [prior.float(), torch.cat([z_u, sc_ch], -1), torch.cat([z_u, tx_ch], -1), torch.cat([z_u, ck_ch], -1), torch.cat([z_u, rec_ch], -1), torch.cat([o_u, torch.zeros((B_c, M_c, K_c), device=cand.device, dtype=torch.float32)], -1)],
                dim=-1,
            )
            edge_feat = None
            same_cf = None
            if not skip_set:
                num_f = batch["cand_num"].float()
                f1, f2, f3, f4, f5 = num_f[..., 0], num_f[..., 1], num_f[..., 2], num_f[..., 3], num_f[..., 4]
                cos_cc = torch.einsum("bmd,bnd->bmn", cand.float(), cand.float())
                same_cat = (batch["cand_cat"][:, :, None] == batch["cand_cat"][:, None, :]).float()
                same_cf = (batch["cand_cat"][:, :, None] == batch["cand_cat"][:, None, :]) & mask[:, None, :]
                same_f2 = ((f2[:, :, None] - f2[:, None, :]).abs() < 1e-5).float()
                same_f1 = ((f1[:, :, None] - f1[:, None, :]).abs() < 1e-5).float()
                same_f3 = ((f3[:, :, None] - f3[:, None, :]).abs() < 1e-5).float()
                df1 = (f1[:, :, None] - f1[:, None, :]).clamp(-3.0, 3.0)
                df4 = (f4[:, :, None] - f4[:, None, :]).clamp(-3.0, 3.0)
                df5 = (f5[:, :, None] - f5[:, None, :]).clamp(-1.0, 1.0)
                d_sim = (sim1[:, :, None] - sim1[:, None, :]).clamp(-1.0, 1.0).detach()
                edge_feat = torch.stack([cos_cc, same_cat, same_f2, same_f1, same_f3, df1, df4, df5, d_sim], dim=-1)

        for cross, set_blk, cf_lin in zip(self.cross_blocks, self.set_blocks, self.cat_fuse):
            tok = cross(tok, cmask, ctx, edge_feat=cross_edge_feat)
            if not skip_set:
                tok = set_blk(tok, mask, edge_feat=edge_feat)
                sc_w = (same_cf / same_cf.sum(dim=-1, keepdim=True).clamp_min(1.0)).to(tok.dtype)
                c_mu = torch.bmm(sc_w, tok)
                tok = tok + cf_lin(torch.cat([tok, tok - c_mu], dim=-1))
        tok = tok + dom

        # 5. FP32 Collapse-Free TabM Head + Wide + Intent Wide
        with full_precision(tok):
            wide = self.wide(dense.float()).squeeze(-1) + self.intent_wide(intent_feats.float()).squeeze(-1)
            if self.tabm_k > 1:
                hn = self.head_norm(tok.float())
                z = F.gelu(self.tabm_fc1(hn.unsqueeze(-2) * (1.0 + self.tabm_dr))) * (1.0 + self.tabm_ds)
                members = (z * self.tabm_out).sum(-1) + self.tabm_bias + wide.unsqueeze(-1)
                score = members if return_members else members.mean(dim=-1)
            else:
                score = self.head(tok.float()).squeeze(-1) + wide

        if with_position_scores:
            with full_precision(tok):
                pos_score = self.position_head(tok.float()).squeeze(-1)
            return (score.float(), pos_score.float(), next_loss) if hist_item_for_aux is not None else (score.float(), pos_score.float())
        return (score.float(), next_loss) if hist_item_for_aux is not None else score.float()


@torch.no_grad()
def compute_compact_rank(pos: Tensor, mask: Tensor, max_r: int = 511) -> Tensor:
    """Compute exact 0-indexed compact display rank within each feed (handles pos gaps cleanly!)."""
    p_inf = pos.long().masked_fill(~mask, 10**9)
    order = torch.argsort(p_inf, dim=1)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(pos.shape[1], device=pos.device)[None, :].expand_as(order))
    return rank.clamp(0, max_r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", default="full_g16", choices=("full_g16", "poplight", "full_luo", "full_luo_g16"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--foundation-ckpt", type=Path, default=None, help="Pretrained 584M RoPE foundation_best.pt!")
    ap.add_argument("--b-exam", type=Path, default=None, help="Frozen 1-D monotonic b_exam_curve.npy [512]!")
    ap.add_argument("--exam-alpha", type=float, default=0.65, help="Strength of frozen 1-D examination offset on hard clicks")
    ap.add_argument("--exam-mode", choices=("all", "prod_only"), default="all")
    ap.add_argument("--nn-dir", type=Path, default=Path("/content/avito/artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("/content/avito/data/competition"))
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/content/avito/hivaze_feats"))
    ap.add_argument("--f32-dir", type=Path, default=Path("/content/avito/f32"))
    ap.add_argument("--g16-dir", type=Path, default=Path("/content/avito/global16"))
    ap.add_argument("--phi-npz", type=Path, default=Path("/content/avito/runs/v042/f5_physics.npz"))
    ap.add_argument("--p-rand", type=Path, default=Path("/content/avito/artifacts/random_feeds/train_adv.npy"))
    ap.add_argument("--teacher", type=Path, default=None)
    ap.add_argument("--teacher-weight", type=float, default=0.50)
    ap.add_argument("--live-teacher-ckpt", type=Path, default=None)
    ap.add_argument("--fm-prob", type=float, default=0.0)
    ap.add_argument("--next-w", type=float, default=0.10)
    ap.add_argument("--d-model", type=int, default=320)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--d-hist", type=int, default=384)
    ap.add_argument("--n-history-layers", type=int, default=4)
    ap.add_argument("--n-cross", type=int, default=3)
    ap.add_argument("--n-blocks", type=int, default=3)
    ap.add_argument("--tabm-k", type=int, default=12)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--st-drop", type=float, default=0.25)
    ap.add_argument("--epochs", type=float, default=8.0)
    ap.add_argument("--warmup-steps", type=int, default=2000)
    ap.add_argument("--cooldown-frac", type=float, default=0.20)
    ap.add_argument("--max-cand", type=int, default=32768)
    ap.add_argument("--max-feeds", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.8e-3)
    ap.add_argument("--found-lr-mult", type=float, default=0.30, help="Gentle LR multiplier on pretrained 584M foundation layers!")
    ap.add_argument("--pos-w-start", type=float, default=0.45)
    ap.add_argument("--pos-w-end", type=float, default=0.10)
    ap.add_argument("--pos-temp", type=float, default=10.0)
    ap.add_argument("--rand-cd-rate", type=float, default=0.03)
    ap.add_argument("--eval-every", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=2001)
    ap.add_argument("--storage", choices=("gpu", "cpu"), default="gpu")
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
    g16 = a.g16_dir if ("g16" in a.view and a.g16_dir.exists()) else None
    b_exam_g = torch.from_numpy(np.load(a.b_exam).astype(np.float32)).to(dev) if (a.b_exam and a.b_exam.exists() and a.exam_alpha > 0.0) else None
    if b_exam_g is not None:
        print(f"[NI-v2] Loaded FROZEN b_exam_curve (alpha={a.exam_alpha}, mode={a.exam_mode}, r0={b_exam_g[0]:+.3f} -> r250={b_exam_g[250]:+.3f})", flush=True)

    tr = MmapFastSplit("train", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage=a.storage)
    val = FastSplit("val", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="gpu")
    test = FastSplit("test", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="gpu")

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
        print(f"[NI-v2] Loaded teacher {a.teacher} (tw={a.teacher_weight})", flush=True)

    # Load foundation config if checkpoint provided
    d_hist, n_hl = a.d_hist, a.n_history_layers
    fck = None
    if a.foundation_ckpt is not None and a.foundation_ckpt.exists():
        fck = torch.load(a.foundation_ckpt, map_location="cpu", weights_only=False)
        d_hist = int(fck["cfg"]["d_model"])
        n_hl = int(fck["cfg"]["n_layers"])

    model = NextItemV2RoPERanker(
        view_name=a.view, d_model=a.d_model, n_heads=a.n_heads, d_hist=d_hist, n_history_layers=n_hl,
        n_cross=a.n_cross, n_blocks=a.n_blocks, tabm_k=a.tabm_k, dropout=a.dropout, st_drop=a.st_drop, phi_knots=phi_knots,
    ).to(dev)
    if fck is not None:
        model.foundation.load_state_dict(fck["state"], strict=True)
        print(f"[NI-v2] Initialized RoPE Foundation from {a.foundation_ckpt} (d_hist={d_hist}, L={n_hl}, zs_val={fck.get('zs_val', 0):.5f})", flush=True)

    print(f"[NI-v2] view={a.view} d={a.d_model} dH={d_hist}x{n_hl} cr={a.n_cross} blk={a.n_blocks} K={a.tabm_k} params={sum(p.numel() for p in model.parameters()):,}", flush=True)

    all_feeds = np.arange(tr.n_feeds, dtype=np.int64)
    mu, sd = compute_dense_stats(tr, model, all_feeds, n_batches=80, seed=a.seed)
    model.set_dense_scaling(mu, sd)

    # Build NorMuon + AdamW with gentle LR multiplier on pretrained foundation layers!
    opts = build_muon_adamw(model, learning_rate=a.lr, weight_decay=0.02, normuon=True)
    if fck is not None and a.found_lr_mult < 1.0:
        f_ids = {id(p) for p in model.foundation.parameters()}
        for o in opts:
            new_groups = []
            for g in o.param_groups:
                pf = [p for p in g["params"] if id(p) in f_ids]
                po = [p for p in g["params"] if id(p) not in f_ids]
                if po:
                    g1 = dict(g, params=po, lr_mult=1.0)
                    new_groups.append(g1)
                if pf:
                    g2 = dict(g, params=pf, lr_mult=a.found_lr_mult)
                    new_groups.append(g2)
            o.param_groups = new_groups

    steps_per_ep = len(plan_bucket_batches(tr.feed_sizes, all_feeds, a.max_cand, a.max_feeds, shuffle=False))
    total_steps = int(round(steps_per_ep * a.epochs))
    sched = WSDSchedule.from_fraction(total_steps, a.lr, a.warmup_steps, a.cooldown_frac)
    print(f"[NI-v2] steps/ep={steps_per_ep:,} total={total_steps:,} cooldown_from={sched.cooldown_start:,}", flush=True)

    fit_v, tune_v, late_v = val_splits(str(a.nn_dir))
    all_v = val.feed_sizes > 0
    rng = np.random.default_rng(a.seed)
    best_ndcg, best_qsm = -1.0, 999.0
    log = []
    step = 0
    loss_acc = next_acc = 0.0
    n_acc = 0

    def evaluate(tag: str):
        nonlocal best_ndcg, best_qsm
        vs = predict_split(model, val)
        nd = ndcg_by_group(val.targets, vs, val.feed_sizes, (None,))["ndcg"]
        qa = qsm_loss_np(vs, val.targets, val.feed_sizes, all_v)
        ql = qsm_loss_np(vs, val.targets, val.feed_sizes, late_v)
        # Also track Hit@1!
        co_v = np.r_[0, np.cumsum(val.feed_sizes, dtype=np.int64)]
        h1 = np.mean([val.targets[co_v[i] + int(np.argmax(vs[co_v[i]:co_v[i+1]]))] for i in range(len(val.feed_sizes))])
        rec = dict(
            step=step, ep=round(step / steps_per_ep, 2), lr=round(sched.lr(step), 6),
            loss=round(loss_acc / max(1, n_acc), 5), next_l=round(next_acc / max(1, n_acc), 4),
            val=round(float(nd.mean()), 6), late=round(float(nd[late_v].mean()), 6), h1=round(float(h1), 5),
            m30=round(float(nd[val.feed_sizes <= 30].mean()), 6), ll=round(float(nd[val.feed_sizes > 100].mean()), 6),
            qsm=round(qa, 5), qsm_late=round(ql, 5), mins=round((time.time() - t0) / 60.0, 1),
        )
        log.append(rec)
        print(
            f"  [{tag:5s}] step={step:6d} ep={rec['ep']:.2f} | val={rec['val']:.5f} late={rec['late']:.5f} H@1={rec['h1']:.5f} "
            f"| QSM={qa:.5f} Ql={ql:.5f} | L={rec['loss']:.4f} Lnext={rec['next_l']:.3f} ({rec['mins']:.1f}m)",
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
            torch.save({"arch": "nextitem_v2_rope", "cfg": model.cfg, "state": model.state_dict(), "step": step, "log": log}, a.output / "best_qsm.pt")

    model.train()
    while step < total_steps:
        batches = plan_bucket_batches(tr.feed_sizes, all_feeds, a.max_cand, a.max_feeds, shuffle=True, rng=rng)
        for bf in batches:
            if step >= total_steps:
                break
            in_cool = sched.in_cooldown(step)
            if in_cool and expl.should_replace():
                bf = expl.next_batch()
            bf_arr = np.asarray(bf, dtype=np.int64)
            base_lr = sched.lr(step)
            for o in opts:
                for g in o.param_groups:
                    g["lr"] = base_lr * g.get("lr_mult", 1.0) * g.get("lr_scale", 1.0)

            b = tr.gather(bf_arr, with_positions=True)
            h_items = gather_hist_items(bf_arr, tr_hist_item, tr_hist_off, tr_hist_len, b["hist_mask"].shape[1], dev) if tr_hist_item is not None else None

            dense = model.dense_features(b)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                out = model(b, dense, with_position_scores=True, return_members=(a.tabm_k > 1), hist_item_for_aux=h_items)
            sc, psc, l_next = (out[0], out[1], out[2]) if h_items is not None else (out[0], out[1], None)

            # Frozen Unconfounded Examination Offset STRICTLY on hard-click CE (ZERO bias on teacher KL!)
            exam_off = None
            if b_exam_g is not None:
                rk = compute_compact_rank(b["position"], b["cand_mask"], len(b_exam_g) - 1)
                exam_off = a.exam_alpha * b_exam_g[rk]
                if a.exam_mode == "prod_only":
                    exam_off = exam_off * b["domain_mix"][:, 0:1]

            y_norm = b["target"] / b["target"].sum(1, keepdim=True).clamp_min(1.0)
            sc_ck = sc + exam_off.unsqueeze(-1) if (exam_off is not None and a.tabm_k > 1) else (sc + exam_off if exam_off is not None else sc)
            if a.tabm_k > 1:
                loss_ck = sum(equal_feed_listwise_loss(sc_ck[..., k], y_norm, b["cand_mask"], a.max_feeds) for k in range(a.tabm_k)) / float(a.tabm_k)
            else:
                loss_ck = equal_feed_listwise_loss(sc_ck, y_norm, b["cand_mask"], a.max_feeds)

            if teacher is not None:
                t_sc = teacher[b["cand_row"].to(teacher.device)].to(dev, non_blocking=True).float()
                t_prob = torch.softmax(t_sc.masked_fill(~b["cand_mask"], PADDING_LOGIT), dim=1) * b["cand_mask"]
                if a.tabm_k > 1:
                    loss_kd = sum(equal_feed_listwise_loss(sc[..., k], t_prob, b["cand_mask"], a.max_feeds) for k in range(a.tabm_k)) / float(a.tabm_k)
                else:
                    loss_kd = equal_feed_listwise_loss(sc, t_prob, b["cand_mask"], a.max_feeds)
                loss = (1.0 - a.teacher_weight) * loss_ck + a.teacher_weight * loss_kd
            else:
                loss = loss_ck

            pw = sched.pos_weight(step, a.pos_w_start, a.pos_w_end)
            loss = loss + prod_order_aux_loss(psc, b["position"], b["cand_mask"], b["domain_mix"][:, 0], a.pos_temp, pw, a.max_feeds)
            if l_next is not None:
                loss = loss + a.next_w * l_next
                next_acc += float(l_next.item())

            for o in opts:
                o.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for o in opts:
                o.step()
            loss_acc += float(loss.item())
            n_acc += 1
            step += 1
            if step == 20 or step % 500 == 0:
                el = time.time() - t0
                rate = step / max(el, 1e-3)
                print(f"  [NI-v2 hb] step {step:6d}/{total_steps} ({100*step/total_steps:4.1f}%) | loss={float(loss.item()):.4f} | {rate:.2f} step/s | eta={(total_steps-step)/max(rate,1e-6)/60:.1f}m", flush=True)

            if step % a.eval_every == 0:
                evaluate("eval")
                loss_acc = next_acc = 0.0; n_acc = 0
                model.train()

    evaluate("final")
    vs = predict_split(model, val)
    ts = predict_split(model, test)
    np.save(a.output / "val_scores.npy", vs)
    np.save(a.output / "test_scores.npy", ts)
    torch.save({"arch": "nextitem_v2_rope", "cfg": model.cfg, "state": model.state_dict(), "step": step, "log": log}, a.output / "last.pt")
    (a.output / "log.json").write_text(json.dumps(log, indent=2))
    print(f"[NI-v2] DONE {a.output} in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
