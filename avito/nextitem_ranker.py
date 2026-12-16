"""NextItem-CrossSet Ranker (Gen-7 Breakthrough):
  1. 2-Layer Causal History Transformer trained JOINTLY with 463M-event Next-New-Item Contrastive InfoNCE
     (128-d embedding prediction against 4,096 in-batch negatives, zero item-ID memorization -> 100% lag-proof!)
     + Next-Category CE + Next-High-Intent BCE, strictly masked to genuinely NEW items vs older history.
  2. Live Multi-Interest Causal Intent Bridge: projects final causal states (newest, newest-tx, newest-click,
     4-head attention pool) into 4 predicted next-item embedding vectors Q_next + P(next_cat | history) and
     scores every candidate (including 100% cold Private Day-4 items!) via explicit affinity + within-feed z/pct.
  3. Hybrid Non-Transformer + Transformer Trunk:
     - All 119 ultra-dense zero-drift features (100 rich_feats + 19 DCN1 session/twin/f2/f3/ctx12-16 cols)
     - 2-Layer Low-Rank DCN-v2 CrossNet (explicit multiplicative feature crossing, strong on H=0..15/anon/cold)
     - 3-Block Interleaved [GatedCrossAttn(6-ch edge bias) -> GatedSetAttn(9-ch pairwise edge bias) + CatPool]
     - Collapse-free TabM-K8 BatchEnsemble Head (1.0 + delta parameterization, per-member loss)
  4. Clean Live-Teacher Function-Matching Sub-Feed Distillation (FM-KD):
     - Uniformly subsamples ALL candidates (positives & negatives at identical rate p ~ U[0.50, 0.90]),
       recomputes all within-feed z/pct/cat/cc features, and scores the exact sub-feed live with a frozen teacher!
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

from avito.dcn_tabm_ranker import compute_ultra_dense_block, dcn_view_n_dense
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
    ExplorationStream,
    FastSplit,
    GatedTransformerBlock,
    HistoryRetrieval,
    MuonTabRRanker,
    _history_centroids,
    _pct_rank,
    build_pseudo_batch,
    compute_dense_stats,
    distillation_target,
    equal_feed_listwise_loss,
    full_precision,
    plan_bucket_batches,
    predict_split,
    prod_order_aux_loss,
)

N_INTENT_FEATS = 9  # 4 multi-interest sims + max_sim + z(sim0) + pct(sim0) + logP(cat) + z(logP(cat))


def _safe_unit(x: Tensor, eps: float = 1e-6) -> Tensor:
    """Gradient-safe L2 normalization (eps INSIDE sqrt prevents SqrtBackward0 NaN when x == 0!)."""
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def _safe_zscore(x: Tensor, w: Tensor, cnt: Tensor, eps: float = 1e-4) -> Tensor:
    """Gradient-safe masked within-feed z-score (eps INSIDE sqrt prevents SqrtBackward0 NaN on constant feeds!)."""
    mu = (x * w).sum(1, keepdim=True) / cnt
    var = (((x - mu) * w) ** 2).sum(1, keepdim=True) / cnt
    return (x - mu) * torch.rsqrt(var + eps)


class CausalGatedBlock(nn.Module):
    """Strict causal self-attention block with SwiGLU & query sigmoid gate (oldest -> newest)."""

    def __init__(self, d: int, n_heads: int, dropout: float = 0.1, ffn_mult: int = 2):
        super().__init__()
        self.n_heads = n_heads
        self.dropout = dropout
        self.norm1 = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.g = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d)
        h = max(64, ((int(d * ffn_mult * 2 / 3) + 31) // 32) * 32)
        self.w12 = nn.Linear(d, 2 * h)
        self.w3 = nn.Linear(h, d)

    def forward(self, x: Tensor, valid_mask: Tensor) -> Tensor:
        # x: [B, L, D] ordered chronologically oldest -> newest (pos 0 = user_bos, pos 1..K = oldest..newest)
        # valid_mask: [B, L] bool (pos 0 is always True)
        B, L, D = x.shape
        nh = self.n_heads
        h = self.norm1(x)
        q = self.q(h).view(B, L, nh, D // nh).transpose(1, 2)
        k = self.k(h).view(B, L, nh, D // nh).transpose(1, 2)
        v = self.v(h).view(B, L, nh, D // nh).transpose(1, 2)
        # Strict lower-triangular causal mask AND valid key mask (pos 0 always valid so no all-masked rows)
        causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=x.device))
        am = causal[None, None, :, :] & valid_mask[:, None, None, :]
        # Keep diagonal True for padded queries so softmax never sees all -inf
        eye = torch.eye(L, dtype=torch.bool, device=x.device)[None, None, :, :]
        am = am | eye
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=am, dropout_p=self.dropout if self.training else 0.0)
        y = y * torch.sigmoid(self.g(h)).view(B, L, nh, D // nh).transpose(1, 2)
        x = x + self.drop(self.out(y.transpose(1, 2).reshape(B, L, D)))
        a, b = self.w12(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.drop(self.w3(self.drop(F.silu(a) * b)))
        return x


class LowRankCross(nn.Module):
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


@torch.no_grad()
def compute_is_new_vs_older(hist_item: Tensor, hist_mask: Tensor) -> Tensor:
    """Return bool [B, K] where True iff hist_item[b, t] > 0 AND does NOT occur in strictly older slots > t."""
    # hist_item is ordered newest (0) -> oldest (K-1).
    B, K = hist_item.shape
    if K == 0:
        return torch.zeros((B, 0), dtype=torch.bool, device=hist_item.device)
    # Pairwise equality [B, K, K] where strictly older means j > t (upper triangle excluding diagonal)
    eq = (hist_item[:, :, None] == hist_item[:, None, :]) & hist_mask[:, None, :]
    older = torch.triu(torch.ones(K, K, dtype=torch.bool, device=hist_item.device), diagonal=1)[None, :, :]
    seen_before = (eq & older).any(dim=-1)
    return hist_mask & (hist_item > 0) & (~seen_before)


class NextItemCrossSetRanker(nn.Module):
    """Gen-7 Flagship: Joint 463M-Event Causal Next-New-Item Encoder + Hybrid CrossNet-SetTransformer + TabM."""

    def __init__(
        self,
        view_name: str = "full_g16",
        d_model: int = 256,
        n_heads: int = 8,
        n_history_layers: int = 2,
        n_cross: int = 2,
        n_blocks: int = 3,
        ffn_mult: int = 2,
        dropout: float = 0.1,
        retrieval_slots: int = 16,
        use_knots: bool = True,
        tabm_k: int = 8,
        st_drop: float = 0.25,
        n_finetune_extras: int = 0,
        phi_knots: np.ndarray | None = None,
        multi_horizon: bool = False,
    ):
        super().__init__()
        n_dense = dcn_view_n_dense(view_name)
        self.cfg = dict(
            view_name=view_name,
            d_model=d_model,
            n_heads=n_heads,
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
        self.multi_horizon = bool(multi_horizon)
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

        # ---- 2-Layer Causal History Encoder (chronological oldest -> newest!) ----
        self.user_content = nn.Linear(EMBEDDING_DIM, d)
        self.history_content = nn.Linear(EMBEDDING_DIM, d)
        self.history_missing_vec = nn.Parameter(torch.zeros(d))
        self.event_type = nn.Embedding(N_EVENT_TYPES + 1, d)
        self.event_source = nn.Embedding(N_EVENT_SOURCES, d)
        self.recency = nn.Embedding(MAX_HISTORY, d)
        self.history_norm = nn.LayerNorm(d)
        self.causal_history = nn.ModuleList(
            CausalGatedBlock(d, n_heads, dropout=dropout, ffn_mult=ffn_mult) for _ in range(n_history_layers)
        )
        self.causal_out_norm = nn.LayerNorm(d)

        # ---- Next-New-Item Self-Supervised Prediction Heads (463M events, 100% lag-proof!) ----
        self.next_emb_proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, EMBEDDING_DIM))
        self.next_log_tau = nn.Parameter(torch.tensor(math.log(14.0)))
        self.next_cat_head = nn.Linear(d, N_CATEGORIES)
        self.next_tx_head = nn.Linear(d, 1)

        # ---- Multi-Interest Dynamic Routing from Causal History -> Candidate Intent Bridge ----
        self.mi_queries = nn.Linear(d, 4)  # 4 learned attention heads over causal states
        self.mi_emb_proj = nn.Linear(d, EMBEDDING_DIM)  # residual multi-interest offset on top of 463M next_emb_proj
        self.intent_proj = nn.Sequential(nn.Linear(N_INTENT_FEATS, d), nn.GELU(), nn.Linear(d, d))
        nn.init.zeros_(self.intent_proj[2].weight)
        nn.init.zeros_(self.intent_proj[2].bias)
        self.intent_wide = nn.Linear(N_INTENT_FEATS, 1)
        nn.init.zeros_(self.intent_wide.weight)
        nn.init.zeros_(self.intent_wide.bias)

        # ---- Hybrid Trunk: Low-Rank DCN-v2 CrossNet + Interleaved Cross/Edge-Set/CatPool ----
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
        # Lightweight zero-init within-category mean/top residual gate after each set block
        self.cat_fuse = nn.ModuleList(nn.Linear(2 * d, d) for _ in range(n_blocks))
        for cf in self.cat_fuse:
            nn.init.zeros_(cf.weight)
            nn.init.zeros_(cf.bias)

        # ---- Collapse-Free TabM-K BatchEnsemble Head ----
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

    def _causal_context(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Run strict oldest->newest causal encoder; return:
          - ctx_orig [B, 1+K, D] in [user, h_0..h_{K-1}] order for cross-attention
          - cmask    [B, 1+K] bool
          - z_chrono [B, 1+K, D] chronological causal states (z_chrono[:, p] sees user + oldest p events)
          - valid_chrono [B, 1+K] bool
        """
        hist = batch["hist_unit"]
        B, K = hist.shape[:2]
        user = self.user_content(batch["user_unit"])[:, None, :]
        # Build history tokens in original newest->oldest order first (so recency(0) = newest)
        tok = (
            self.history_content(hist)
            + self.event_type(batch["hist_et"])
            + self.event_source(batch["hist_es"])
            + self.category(batch["hist_cat"])
            + self.recency(torch.arange(K, device=hist.device))[None]
            + (~batch["hist_has_emb"])[..., None].float() * self.history_missing_vec
        )
        tok = self.history_norm(tok)
        # Flip history to strict chronological oldest -> newest!
        tok_ch = torch.flip(tok, dims=[1])
        hmask_ch = torch.flip(batch["hist_mask"], dims=[1])
        seq = torch.cat([user, tok_ch], dim=1)  # [B, 1+K, D]
        vmask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=hist.device), hmask_ch], dim=1)
        for blk in self.causal_history:
            seq = blk(seq, vmask)
        z_ch = self.causal_out_norm(seq)
        # Flip history states back to [user, h_0..h_{K-1}] order for candidate cross-attention
        ctx_orig = torch.cat([z_ch[:, :1], torch.flip(z_ch[:, 1:], dims=[1])], dim=1)
        cmask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=hist.device), batch["hist_mask"]], dim=1)
        return ctx_orig, cmask, z_ch, vmask

    def compute_next_item_loss(
        self,
        z_ch: Tensor,
        vmask: Tensor,
        batch: dict[str, Tensor],
        hist_item: Tensor,
        max_queries: int = 3072,
        bank_size: int = 4096,
    ) -> Tensor:
        """Dense causal Next-New-Item InfoNCE + Next-Category CE + Next-TX BCE on strictly NEW history items."""
        hmask = batch["hist_mask"]
        h_has = batch["hist_has_emb"]
        is_new = compute_is_new_vs_older(hist_item, hmask) & h_has
        # Flip targets to chronological oldest -> newest so z_ch[:, p] predicts target[:, p] (p = 0..K-1)!
        new_ch = torch.flip(is_new, dims=[1])
        emb_ch = torch.flip(batch["hist_unit"], dims=[1])
        cat_ch = torch.flip(batch["hist_cat"], dims=[1])
        et_ch = torch.flip(batch["hist_et"], dims=[1])
        iid_ch = torch.flip(hist_item, dims=[1])

        pred_states = z_ch[:, :-1]  # [B, K, D]: pos 0 (user) predicts oldest; pos K-1 predicts newest h_0!
        pred_valid = vmask[:, :-1]
        idx = torch.nonzero(new_ch, as_tuple=False)
        if idx.shape[0] < 8:
            return z_ch.sum() * 0.0
        if idx.shape[0] > max_queries:
            perm = torch.randperm(idx.shape[0], device=z_ch.device)[:max_queries]
            idx = idx[perm]
        b_i, p_i = idx[:, 0], idx[:, 1]
        # When H < K, the oldest valid event at p = K - H has a PAD slot at p_i; route its predictor to user BOS (0)!
        p_src = torch.where(pred_valid[b_i, p_i], p_i, torch.zeros_like(p_i))
        z_sel = pred_states[b_i, p_src]
        pos_emb = emb_ch[b_i, p_i].float()
        pos_cat = cat_ch[b_i, p_i]
        pos_tx = (et_ch[b_i, p_i] > 1).float()
        pos_iid = iid_ch[b_i, p_i]

        # Build negative bank from valid history items in the SAME batch (100% real item distribution, zero ID table!)
        val_idx = torch.nonzero(hmask & h_has & (hist_item > 0), as_tuple=False)
        if val_idx.shape[0] < 16:
            return z_ch.sum() * 0.0
        n_b = min(bank_size, val_idx.shape[0])
        bperm = torch.randperm(val_idx.shape[0], device=z_ch.device)[:n_b]
        bi, ki = val_idx[bperm, 0], val_idx[bperm, 1]
        bank_emb = batch["hist_unit"][bi, ki].float()
        bank_iid = hist_item[bi, ki]

        with full_precision(z_sel):
            q = _safe_unit(self.next_emb_proj(z_sel.float()))
            tau = self.next_log_tau.float().exp().clamp(1.0, 30.0)
            pos_logit = (q * pos_emb).sum(-1, keepdim=True) * tau  # [Nq, 1]
            neg_logit = (q @ bank_emb.T) * tau                    # [Nq, Nb]
            # Mask exact same-item collisions in negative bank!
            same_id = pos_iid[:, None] == bank_iid[None, :]
            neg_logit = neg_logit.masked_fill(same_id, -1e4)
            logits = torch.cat([pos_logit, neg_logit], dim=1)
            l_emb = F.cross_entropy(logits, torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device))
            l_cat = F.cross_entropy(self.next_cat_head(z_sel.float()), pos_cat.clamp(0, N_CATEGORIES - 1))
            l_tx = F.binary_cross_entropy_with_logits(self.next_tx_head(z_sel.float()).squeeze(-1), pos_tx)
            loss_tot = l_emb + 0.35 * l_cat + 0.15 * l_tx

            # Gen-8 Multi-Horizon Session Contrastive (t -> t+2..t+4): directly supervises mi_emb_proj for longer-horizon intent!
            k_len = int(new_ch.shape[1])
            if self.multi_horizon and k_len >= 4:
                step_far = torch.randint(2, 5, (p_i.shape[0],), device=z_ch.device)
                p_far = p_i + step_far
                ok_far = p_far < k_len
                p_far_c = p_far.clamp_max(k_len - 1)
                ok_far = ok_far & new_ch[b_i, p_far_c]
                if ok_far.sum() >= 8:
                    z_f = z_sel[ok_far].float()
                    bf, pf = b_i[ok_far], p_far_c[ok_far]
                    pos_emb_f = emb_ch[bf, pf].float()
                    pos_cat_f = cat_ch[bf, pf]
                    pos_iid_f = iid_ch[bf, pf]
                    q_far = _safe_unit(self.next_emb_proj(z_f) + 0.25 * self.mi_emb_proj(z_f))
                    pl_f = (q_far * pos_emb_f).sum(-1, keepdim=True) * tau
                    nl_f = (q_far @ bank_emb.T) * tau
                    nl_f = nl_f.masked_fill(pos_iid_f[:, None] == bank_iid[None, :], -1e4)
                    l_emb_f = F.cross_entropy(torch.cat([pl_f, nl_f], dim=1), torch.zeros(pl_f.shape[0], dtype=torch.long, device=logits.device))
                    l_cat_f = F.cross_entropy(self.next_cat_head(z_f), pos_cat_f.clamp(0, N_CATEGORIES - 1))
                    loss_tot = loss_tot + 0.35 * l_emb_f + 0.15 * l_cat_f
        return loss_tot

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
        w = mask.float()
        cnt = w.sum(1, keepdim=True).clamp_min(1.0)

        # 1. Causal History Encoder + Multi-Interest Next-Item Intent Bridge
        ctx, cmask, z_ch, vmask = self._causal_context(batch)
        next_loss = None
        if hist_item_for_aux is not None and self.training:
            next_loss = self.compute_next_item_loss(z_ch, vmask, batch, hist_item_for_aux)

        # Extract final causal state (newest valid step = last position z_ch[:, -1] if H>0 else user z_ch[:, 0])
        has_any_h = batch["hist_mask"].any(dim=1)
        z_last = torch.where(has_any_h[:, None], z_ch[:, -1], z_ch[:, 0])  # [B, D]
        # 4-head learned multi-interest pooling over all valid causal states
        mi_w = self.mi_queries(z_ch).masked_fill(~vmask[..., None], PADDING_LOGIT)
        mi_a = torch.softmax(mi_w.float(), dim=1).to(z_ch.dtype)  # [B, 1+K, 4]
        mi_st = torch.einsum("blk,bld->bkd", mi_a, z_ch)          # [B, 4, D]
        with full_precision(z_last):
            q0 = _safe_unit(self.next_emb_proj(z_last.float()))  # [B, 128] (463M-event supervised!)
            q_extra_each = torch.stack(
                [
                    _safe_unit(self.next_emb_proj(mi_st[:, 0].float()) + 0.25 * self.mi_emb_proj(mi_st[:, 0].float())),
                    _safe_unit(self.next_emb_proj(mi_st[:, 1].float()) + 0.25 * self.mi_emb_proj(mi_st[:, 1].float())),
                    _safe_unit(self.next_emb_proj(mi_st[:, 2].float()) + 0.25 * self.mi_emb_proj(mi_st[:, 3].float())),
                ],
                dim=1,
            )  # [B, 3, 128]
            q_all = torch.cat([q0[:, None, :], q_extra_each], dim=1)  # [B, 4, 128]
            sim_next = torch.einsum("bmd,bqd->bmq", cand.float(), q_all) * (~batch["cand_no_emb"])[..., None].float()
            sim0 = sim_next[..., 0]
            sim_max = sim_next.max(dim=-1).values
            logp_cat = F.log_softmax(self.next_cat_head(z_last.float()), dim=-1)  # [B, 54]
            c_logp_cat = logp_cat.gather(1, batch["cand_cat"].clamp(0, N_CATEGORIES - 1))
            intent_feats = torch.stack(
                [
                    sim_next[..., 0],
                    sim_next[..., 1],
                    sim_next[..., 2],
                    sim_next[..., 3],
                    sim_max,
                    _safe_zscore(sim0, w, cnt).clamp(-5.0, 5.0),
                    _pct_rank(sim0.detach(), mask, cnt),
                    (c_logp_cat + 4.0).clamp(-6.0, 4.0) / 4.0,
                    _safe_zscore(c_logp_cat, w, cnt).clamp(-5.0, 5.0),
                ],
                dim=-1,
            )  # [B, M, 9]

        # 2. Candidate Token Representation (5x content + category + dense + knots + causal intent)
        with torch.no_grad():
            c_ok_w = (mask & (~batch["cand_no_emb"])).float()[..., None]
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

        # 3. TabR Retrieval + Low-Rank DCN-v2 CrossNet (explicit multiplicative feature crossing!)
        cos_h = torch.einsum("bmd,bkd->bmk", cand, batch["hist_unit"]) * batch["hist_has_emb"][:, None, :]
        tok = tok + self.retrieval(
            cand, batch["hist_unit"], batch["hist_has_emb"], batch["hist_et"], batch["hist_es"], cos_h, batch["cand_no_emb"]
        )
        x0 = tok
        for cr in self.cross_net:
            tok = cr(x0, tok)

        # 4. Interleaved Cross-Attention (6-ch edge) + Set-Attention (9-ch edge incl. d_sim_next) + CatPool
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
                [
                    prior.float(),
                    torch.cat([z_u, sc_ch], dim=-1),
                    torch.cat([z_u, tx_ch], dim=-1),
                    torch.cat([z_u, ck_ch], dim=-1),
                    torch.cat([z_u, rec_ch], dim=-1),
                    torch.cat([o_u, torch.zeros((B_c, M_c, K_c), device=cand.device, dtype=torch.float32)], dim=-1),
                ],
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
                d_sim = (sim0[:, :, None] - sim0[:, None, :]).clamp(-1.0, 1.0).detach()
                edge_feat = torch.stack([cos_cc, same_cat, same_f2, same_f1, same_f3, df1, df4, df5, d_sim], dim=-1)

        for cross, set_blk, cf_lin in zip(self.cross_blocks, self.set_blocks, self.cat_fuse):
            tok = cross(tok, cmask, ctx, edge_feat=cross_edge_feat)
            if not skip_set:
                tok = set_blk(tok, mask, edge_feat=edge_feat)
                # Within-category mean residual (boosts category-level competition on long feeds!)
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
            if hist_item_for_aux is not None:
                return score.float(), pos_score.float(), next_loss
            return score.float(), pos_score.float()
        if hist_item_for_aux is not None:
            return score.float(), next_loss
        return score.float()


@torch.no_grad()
def make_uniform_subfeed_batch(batch: dict[str, Tensor], p_lo: float = 0.55, p_hi: float = 0.90) -> dict[str, Tensor]:
    """Clean Function-Matching sub-feed: uniformly drops ALL candidates (positives & negatives identically!)."""
    mask = batch["cand_mask"]
    B, M = mask.shape
    dev = mask.device
    p = torch.empty((B, 1), device=dev).uniform_(p_lo, p_hi)
    keep = mask & (torch.rand((B, M), device=dev) < p)
    # Guarantee at least 4 candidates per feed (keep first 4 valid slots if a short feed dropped below 4)
    too_few = keep.sum(dim=1) < 4
    if too_few.any():
        keep[too_few] = mask[too_few]
    out = dict(batch)
    out["cand_mask"] = keep
    out["target"] = batch["target"] * keep.float()
    return out


def gather_hist_items(
    feed_idx: np.ndarray, hist_item: np.ndarray, hist_off: np.ndarray, hist_len: np.ndarray, K_pad: int, dev: torch.device
) -> Tensor:
    slots = np.arange(K_pad, dtype=np.int64)[None, :]
    hl = np.minimum(hist_len[feed_idx], K_pad)[:, None]
    m = slots < hl
    ev = np.clip(hist_off[feed_idx][:, None] + slots, 0, len(hist_item) - 1)
    out = np.where(m, hist_item[ev], 0).astype(np.int32, copy=False)
    return torch.from_numpy(out).to(dev, non_blocking=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", default="full_g16", choices=("full_luo", "poplight", "full_g16", "full_luo_g16"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--nn-dir", type=Path, default=Path("artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/competition"))
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/workspace/avito/hivaze_feats"))
    ap.add_argument("--f32-dir", type=Path, default=Path("/workspace/avito/f32"))
    ap.add_argument("--g16-dir", type=Path, default=Path("/workspace/avito/global16"))
    ap.add_argument("--phi-npz", type=Path, default=Path("runs/v042/f5_physics.npz"))
    ap.add_argument("--p-rand", type=Path, default=Path("artifacts/random_feeds/train_adv.npy"))
    ap.add_argument("--teacher", type=Path, default=None, help="Precomputed full-feed teacher scores fp16/fp32 [n_train_cand]")
    ap.add_argument("--teacher-weight", type=float, default=0.50)
    ap.add_argument("--live-teacher-ckpt", type=Path, default=None, help="Frozen MuonTabR ckpt for live Clean FM-KD sub-feed scoring!")
    ap.add_argument("--live-teacher-view", type=str, default="full_g16")
    ap.add_argument("--fm-prob", type=float, default=0.0, help="Fraction of batches using Clean Function-Matching sub-feeds (e.g. 0.40)")
    ap.add_argument("--next-w", type=float, default=0.15, help="Weight on 463M-event Causal Next-New-Item InfoNCE loss")
    ap.add_argument("--multi-horizon", type=int, default=0, help="Enable Gen-8 multi-horizon (t+2..t+4) session contrastive loss")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--n-history-layers", type=int, default=2)
    ap.add_argument("--n-cross", type=int, default=2)
    ap.add_argument("--n-blocks", type=int, default=3)
    ap.add_argument("--tabm-k", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--st-drop", type=float, default=0.25)
    ap.add_argument("--epochs", type=float, default=8.0)
    ap.add_argument("--warmup-steps", type=int, default=2000)
    ap.add_argument("--cooldown-frac", type=float, default=0.20)
    ap.add_argument("--max-cand", type=int, default=32768)
    ap.add_argument("--max-feeds", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--normuon", type=int, default=1)
    ap.add_argument("--pos-w-start", type=float, default=0.5)
    ap.add_argument("--pos-w-end", type=float, default=0.1)
    ap.add_argument("--pos-temp", type=float, default=10.0)
    ap.add_argument("--rand-cd-rate", type=float, default=0.02)
    ap.add_argument("--pseudo-w", type=float, default=0.0)
    ap.add_argument("--pseudo-ratio", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=1001)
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

    tr = FastSplit("train", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage=a.storage)
    val = FastSplit("val", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="gpu")
    test = FastSplit("test", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="gpu")

    p_rand = np.nan_to_num(np.load(a.p_rand).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    p_rand[tr.feed_sizes < 50] = 0.0
    tr.set_domain_mix(p_rand)
    rand_feeds = np.flatnonzero((p_rand > 0.5) & (tr.feed_sizes >= 50))
    expl = ExplorationStream(tr.feed_sizes, rand_feeds, a.rand_cd_rate, a.seed + 77, a.max_cand, a.max_feeds)

    # Load train history__item_id.npy into CPU RAM (~1.85 GB) ONLY when next_w > 0 for fast <0.2ms vectorized gather!
    tr_hist_item = None
    tr_hist_off = None
    tr_hist_len = None
    if a.next_w > 0.0:
        tr_hist_item = np.asarray(np.load(a.nn_dir / "train/history__item_id.npy"), dtype=np.int32)
        tr_hist_len = np.load(a.nn_dir / "train/h.npy").astype(np.int64)
        tr_hist_off = np.r_[0, np.cumsum(tr_hist_len[:-1], dtype=np.int64)]
        print(f"[nextitem] Loaded train history__item_id into RAM ({tr_hist_item.nbytes / 1e9:.2f} GB)", flush=True)

    teacher = None
    if a.teacher is not None and a.teacher.exists() and a.teacher_weight > 0.0:
        t_np = np.load(a.teacher, mmap_mode="r")
        teacher = torch.from_numpy(np.asarray(t_np, dtype=np.float16)).to(tr.sdev)
        print(f"[nextitem] Loaded teacher {a.teacher} ({teacher.shape}, tw={a.teacher_weight})", flush=True)

    # Optional frozen live teacher for Clean Function-Matching sub-feed scoring!
    live_teacher = None
    live_tr_inputs = None
    if a.live_teacher_ckpt is not None and a.live_teacher_ckpt.exists() and a.fm_prob > 0.0:
        from avito.muon_tabr_ranker import VIEW_SPECS, _build_view_inputs_fp16

        tck = torch.load(a.live_teacher_ckpt, map_location="cpu", weights_only=False)
        if tck.get("arch") == "nextitem_crossset":
            live_teacher = NextItemCrossSetRanker(**tck["cfg"], phi_knots=phi_knots).to(dev)
        else:
            live_teacher = MuonTabRRanker(**tck["cfg"], phi_knots=phi_knots).to(dev)
        live_teacher.load_state_dict(tck["state"], strict=True)
        live_teacher.eval()
        for p_t in live_teacher.parameters():
            p_t.requires_grad_(False)
        t_view = tck["cfg"]["view_name"]
        if t_view != a.view:
            # Keep wide teacher inputs (>=40 fp16 cols) in CPU RAM to avoid 20GB VRAM blowup!
            g16_t = a.g16_dir if ("g16" in t_view and a.g16_dir.exists()) else None
            inp_dev = torch.device("cpu") if (tr.sdev.type == "cuda" and VIEW_SPECS[t_view]["n_inputs"] >= 40) else tr.sdev
            live_tr_inputs = _build_view_inputs_fp16("train", t_view, a.hfeat_dir, g16_t, inp_dev, tr.n_cand)
        print(f"[nextitem] Loaded LIVE frozen FM-KD teacher {a.live_teacher_ckpt} (view={t_view}, fm_prob={a.fm_prob})", flush=True)

    model = NextItemCrossSetRanker(
        view_name=a.view,
        d_model=a.d_model,
        n_heads=a.n_heads,
        n_history_layers=a.n_history_layers,
        n_cross=a.n_cross,
        n_blocks=a.n_blocks,
        dropout=a.dropout,
        use_knots=True,
        tabm_k=a.tabm_k,
        st_drop=a.st_drop,
        phi_knots=phi_knots,
        multi_horizon=bool(a.multi_horizon),
    ).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[nextitem] view={a.view} d={a.d_model} H={a.n_heads} hL={a.n_history_layers} cr={a.n_cross} blk={a.n_blocks} tabm={a.tabm_k} next_w={a.next_w} fm={a.fm_prob} params={n_params:,}", flush=True)

    all_feeds = np.arange(tr.n_feeds, dtype=np.int64)
    mu, sd = compute_dense_stats(tr, model, all_feeds, n_batches=80, seed=a.seed)
    model.set_dense_scaling(mu, sd)

    opts = build_muon_adamw(model, learning_rate=a.lr, weight_decay=0.02, normuon=bool(a.normuon))
    steps_per_ep = len(plan_bucket_batches(tr.feed_sizes, all_feeds, a.max_cand, a.max_feeds, shuffle=False))
    total_steps = int(round(steps_per_ep * a.epochs))
    sched = WSDSchedule.from_fraction(total_steps, a.lr, a.warmup_steps, a.cooldown_frac)
    print(f"[nextitem] steps/ep={steps_per_ep:,} total={total_steps:,} cooldown_from={sched.cooldown_start:,}", flush=True)

    fit_v, tune_v, late_v = val_splits(str(a.nn_dir))
    all_v = val.feed_sizes > 0
    rng = np.random.default_rng(a.seed)
    best_ndcg, best_qsm = -1.0, 999.0
    log: list[dict] = []
    step = 0
    loss_acc = next_acc = 0.0
    n_acc = 0

    def evaluate(tag: str) -> tuple[float, float]:
        nonlocal best_ndcg, best_qsm
        vs = predict_split(model, val)
        nd = ndcg_by_group(val.targets, vs, val.feed_sizes, (None,))["ndcg"]
        qa = qsm_loss_np(vs, val.targets, val.feed_sizes, all_v)
        ql = qsm_loss_np(vs, val.targets, val.feed_sizes, late_v)
        rec = dict(
            step=step, ep=round(step / steps_per_ep, 2), lr=round(sched.lr(step), 6),
            loss=round(loss_acc / max(1, n_acc), 5), next_l=round(next_acc / max(1, n_acc), 4),
            val=round(float(nd.mean()), 6), late=round(float(nd[late_v].mean()), 6),
            m30=round(float(nd[val.feed_sizes <= 30].mean()), 6), ll=round(float(nd[val.feed_sizes > 100].mean()), 6),
            qsm=round(qa, 5), qsm_late=round(ql, 5), mins=round((time.time() - t0) / 60.0, 1),
        )
        log.append(rec)
        print(
            f"  [{tag:5s}] step={step:6d} ep={rec['ep']:.2f} | val={rec['val']:.5f} late={rec['late']:.5f} M>100={rec['ll']:.5f} "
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
            torch.save({"arch": "nextitem_crossset", "cfg": model.cfg, "state": model.state_dict(), "step": step, "log": log}, a.output / "best_qsm.pt")
        return rec["val"], qa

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
            set_lr(opts, sched.lr(step))

            b = tr.gather(bf_arr, with_positions=True)
            use_fm = (live_teacher is not None) and (a.fm_prob > 0.0) and (rng.random() < a.fm_prob)
            h_items = (
                gather_hist_items(bf_arr, tr_hist_item, tr_hist_off, tr_hist_len, b["hist_mask"].shape[1], dev)
                if tr_hist_item is not None
                else None
            )

            if use_fm:
                # Clean Function-Matching Sub-Feed Distillation!
                b_sub = make_uniform_subfeed_batch(b, 0.55, 0.90)
                dense = model.dense_features(b_sub)
                with torch.no_grad():
                    if live_tr_inputs is not None:
                        b_t = dict(b_sub)
                        row_idx = b_sub["cand_row"].to(live_tr_inputs.device)
                        b_t["inputs"] = live_tr_inputs[row_idx].to(dev, non_blocking=True).float() * b_sub["cand_mask"][..., None]
                    else:
                        b_t = b_sub
                    t_dense = live_teacher.dense_features(b_t)
                    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        t_sub = live_teacher(b_t, t_dense).float()
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    out = model(b_sub, dense, with_position_scores=False, return_members=(a.tabm_k > 1), hist_item_for_aux=h_items)
                if h_items is not None:
                    sc, l_next = out
                else:
                    sc, l_next = out, None
                t_prob = torch.softmax(t_sub.masked_fill(~b_sub["cand_mask"], PADDING_LOGIT), dim=1) * b_sub["cand_mask"]
                n_ck = b_sub["target"].sum(1, keepdim=True)
                has_ck = (n_ck > 0).float()
                # Blend hard+teacher when clicks remain, pure teacher KL when 0 clicks remain (100% unbiased!)
                tgt = has_ck * (0.40 * b_sub["target"] / n_ck.clamp_min(1.0) + 0.60 * t_prob) + (1.0 - has_ck) * t_prob
                if a.tabm_k > 1:
                    loss = sum(equal_feed_listwise_loss(sc[..., k], tgt, b_sub["cand_mask"], a.max_feeds) for k in range(a.tabm_k)) / float(a.tabm_k)
                else:
                    loss = equal_feed_listwise_loss(sc, tgt, b_sub["cand_mask"], a.max_feeds)
                if l_next is not None:
                    loss = loss + a.next_w * l_next
                    next_acc += float(l_next.item())
            else:
                dense = model.dense_features(b)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    out = model(b, dense, with_position_scores=True, return_members=(a.tabm_k > 1), hist_item_for_aux=h_items)
                if h_items is not None:
                    sc, psc, l_next = out
                else:
                    sc, psc, l_next = out[0], out[1], None
                if teacher is not None:
                    t_idx = b["cand_row"].to(teacher.device)
                    t_sc = teacher[t_idx].to(dev, non_blocking=True).float()
                    tgt = distillation_target(b["target"], t_sc, b["cand_mask"], a.teacher_weight)
                else:
                    tgt = b["target"] / b["target"].sum(1, keepdim=True).clamp_min(1.0)
                if a.tabm_k > 1:
                    loss = sum(equal_feed_listwise_loss(sc[..., k], tgt, b["cand_mask"], a.max_feeds) for k in range(a.tabm_k)) / float(a.tabm_k)
                else:
                    loss = equal_feed_listwise_loss(sc, tgt, b["cand_mask"], a.max_feeds)
                pw = sched.pos_weight(step, a.pos_w_start, a.pos_w_end)
                loss = loss + prod_order_aux_loss(psc, b["position"], b["cand_mask"], b["domain_mix"][:, 0], a.pos_temp, pw, a.max_feeds)
                if l_next is not None:
                    loss = loss + a.next_w * l_next
                    next_acc += float(l_next.item())
                if (not in_cool) and a.pseudo_w > 0.0 and a.pseudo_ratio > 0.0:
                    pb = build_pseudo_batch(b, a.pseudo_ratio)
                    if pb is not None:
                        pdense = model.dense_features(pb)
                        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                            p_sc = model(pb, pdense, skip_set=True, return_members=(a.tabm_k > 1))
                        ptgt = pb["target"]
                        if a.tabm_k > 1:
                            ploss = sum(equal_feed_listwise_loss(p_sc[..., k], ptgt, pb["cand_mask"], a.max_feeds) for k in range(a.tabm_k)) / float(a.tabm_k)
                        else:
                            ploss = equal_feed_listwise_loss(p_sc, ptgt, pb["cand_mask"], a.max_feeds)
                        loss = loss + a.pseudo_w * ploss

            for o in opts:
                o.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for o in opts:
                o.step()
            loss_acc += float(loss.item())
            n_acc += 1
            step += 1

            if step % a.eval_every == 0:
                evaluate("eval")
                loss_acc = next_acc = 0.0
                n_acc = 0
                model.train()

    evaluate("final")
    vs = predict_split(model, val)
    ts = predict_split(model, test)
    np.save(a.output / "val_scores.npy", vs)
    np.save(a.output / "test_scores.npy", ts)
    torch.save({"arch": "nextitem_crossset", "cfg": model.cfg, "state": model.state_dict(), "step": step, "log": log}, a.output / "last.pt")
    (a.output / "log.json").write_text(json.dumps(log, indent=2))
    print(f"[nextitem] DONE {a.output} in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
