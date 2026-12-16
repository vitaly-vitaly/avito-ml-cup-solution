#!/usr/bin/env python3
"""Gen-9 Family 5: SlatePair-v2 — End-to-End Pairwise-Edge Biased Slate Transformer on ALL 3.15M Train Feeds!

Orthogonal to NextItem-v2, DCNTabM-v2, AND SIM-NDCG:
  1. Uses ALL 14 pretrained zero-shot next-item / multi-interest / next-category features from the
     584M-event RoPE-Causal History Foundation (+ z_last FiLM conditioning, fine-tuned at 0.25x LR!).
  2. Builds exact on-the-fly 8-d Pairwise Candidate Edge Matrix E[B, M, M, 8] in GPU BF16:
       [cos_emb(i,j), same_cat(i,j), cos*same_cat, I(cos>0.85), I(cos>0.92),
        f1_z(i)-f1_z(j), f4_z(i)-f4_z(j), f5_z(i)-f5_z(j)]
     + 4 duplicate cannibalization & category dominance node summaries!
  3. Runs a 2-Layer Pairwise-Edge-Biased Multi-Head Slate Transformer across ALL M candidates in the feed!
  4. TabM-8 Multi-Member Head + Wide skip + Exact Frozen b_exam Position Debias + QSM/ApproxNDCG + Teacher KL!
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
from pretrain_584m_rope import RoPECausalHistoryFoundation, _safe_unit
from nextitem_v2_gpu import compute_compact_rank
from train_sim_ndcg_gpu import approx_ndcg_listwise_loss
from mmap_fast_split import MmapFastSplit

from avito.dcn_tabm_ranker import compute_ultra_dense_block, dcn_view_n_dense
from avito.megaranker import KNOT_MULT
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_opt import WSDSchedule, build_muon_adamw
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


class PairwiseSlateBlock(nn.Module):
    """Edge-biased multi-head self-attention across ALL M candidates in a feed + SwiGLU."""
    def __init__(self, d_model: int = 256, n_heads: int = 8, d_edge: int = 8, dropout: float = 0.12):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out = nn.Linear(d_model, d_model)
        self.edge_bias = nn.Sequential(
            nn.Linear(d_edge, 16),
            nn.SiLU(),
            nn.Linear(16, n_heads),
        )
        self.gamma1 = nn.Parameter(torch.full((d_model,), 0.25))
        self.drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_model * 4)
        self.ff2 = nn.Linear(d_model * 2, d_model)
        self.gamma2 = nn.Parameter(torch.full((d_model,), 0.25))

    def forward(self, x: Tensor, edge: Tensor, mask: Tensor) -> Tensor:
        B, M, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, M, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, M, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, M, self.n_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        scores = scores + self.edge_bias(edge).permute(0, 3, 1, 2)
        # Keep slot 0 unmasked if a whole row were padded (impossible for real feeds, safe in tests)
        scores = scores.masked_fill(~mask[:, None, None, :], -1e4)
        attn = self.drop(F.softmax(scores.float(), dim=-1).to(x.dtype))
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, M, D)
        x = x + self.drop(self.out(ctx)) * self.gamma1 * mask.unsqueeze(-1).to(x.dtype)

        h2 = self.norm2(x)
        a, b = self.ff1(h2).chunk(2, dim=-1)
        return x + self.drop(self.ff2(F.silu(a) * b)) * self.gamma2 * mask.unsqueeze(-1).to(x.dtype)


class SlatePairV2Ranker(nn.Module):
    def __init__(
        self,
        view_name: str = "full_g16",
        d_model: int = 256,
        d_hist: int = 384,
        n_history_layers: int = 4,
        n_slate_layers: int = 2,
        n_heads: int = 8,
        tabm_k: int = 8,
        dropout: float = 0.12,
        st_drop: float = 0.20,
        phi_knots: np.ndarray | None = None,
    ):
        super().__init__()
        self.view_name = view_name
        self.d_model = d_model
        self.d_hist = d_hist
        self.tabm_k = tabm_k
        self.st_drop = st_drop
        self.n_dense = dcn_view_n_dense(view_name)
        self.finetune_mlp = None

        self.register_buffer("dense_mean", torch.zeros(self.n_dense))
        self.register_buffer("dense_std", torch.ones(self.n_dense))
        self.register_buffer("phi_knots", torch.from_numpy(np.asarray(phi_knots, dtype=np.float32)) if phi_knots is not None else torch.zeros(68))

        self.foundation = RoPECausalHistoryFoundation(
            d_model=d_hist, n_layers=n_history_layers, n_heads=max(4, d_hist // 64), dropout=dropout
        )
        self.intent_proj = nn.Sequential(nn.Linear(14, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.intent_wide = nn.Linear(14, 1, bias=False)
        nn.init.zeros_(self.intent_wide.weight)

        self.candidate_content = nn.Sequential(nn.Linear(EMBEDDING_DIM * 5, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.category = nn.Embedding(N_CATEGORIES, d_model)
        self.dense_mlp = nn.Sequential(nn.Linear(self.n_dense + 4, d_model), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_model, d_model))
        self.candidate_missing_vec = nn.Parameter(torch.zeros(d_model))
        self.fbins = nn.ModuleList([nn.Embedding(68, 16) for _ in range(5)])
        self.fbin_proj = nn.Linear(80, d_model)
        self.domain = nn.Embedding(3, d_model)
        nn.init.zeros_(self.domain.weight)
        self.inference_domain = RAND_DOM
        self.candidate_norm = nn.LayerNorm(d_model)

        self.film_g = nn.Linear(d_hist, d_model)
        self.film_b = nn.Linear(d_hist, d_model)
        nn.init.zeros_(self.film_g.weight); nn.init.zeros_(self.film_g.bias)
        nn.init.zeros_(self.film_b.weight); nn.init.zeros_(self.film_b.bias)

        self.slate_blocks = nn.ModuleList([
            PairwiseSlateBlock(d_model=d_model, n_heads=n_heads, d_edge=8, dropout=dropout)
            for _ in range(n_slate_layers)
        ])
        self.wide = nn.Linear(self.n_dense, 1)
        self.head_norm = nn.LayerNorm(d_model)

        self.tabm_fc = nn.Linear(d_model, d_model)
        self.tabm_dr = nn.Parameter(torch.randn(1, 1, tabm_k, d_model) * 0.1)
        self.tabm_ds = nn.Parameter(torch.randn(1, 1, tabm_k, d_model) * 0.1)
        self.tabm_w = nn.Parameter(torch.randn(1, 1, tabm_k, d_model) / math.sqrt(d_model))
        self.tabm_b = nn.Parameter(torch.zeros(1, 1, tabm_k))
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

    def _compute_intent14_and_state(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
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
            intent14 = torch.stack([
                sim1, sims[..., 1], sims[..., 2], sims[..., 3], sims[..., 4], sims[..., 5], sims[..., 6],
                sims[..., 3:7].max(dim=-1).values, torch.einsum("bmd,bd->bm", cand.float(), q1) * c_ok_f,
                _safe_zscore(sim1, w, cnt).clamp(-5.0, 5.0), _pct_rank(sim1.detach(), mask, cnt),
                (c_lp + 4.0).clamp(-6.0, 4.0) / 4.0, _safe_zscore(c_lp, w, cnt).clamp(-5.0, 5.0),
                torch.sigmoid(self.foundation.next_tx_head(z_last.float())).expand(B, M),
            ], dim=-1)
        return intent14, z_last

    def _build_pairwise_edges(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        mask = batch["cand_mask"]
        B, M = mask.shape
        cu = batch["cand_unit"].float() * (~batch["cand_no_emb"]).float().unsqueeze(-1)
        cos_m = torch.bmm(cu, cu.transpose(1, 2)).clamp(-1.0, 1.0)
        cat = batch["cand_cat"]
        same_c = (cat[:, :, None] == cat[:, None, :]).float()

        cn = batch["cand_num"].float()
        mf = mask.float().unsqueeze(-1)
        cnt = mf.sum(dim=1, keepdim=True).clamp_min(1.0)
        f145 = torch.stack([cn[:, :, 0], cn[:, :, 3], cn[:, :, 4]], dim=-1)
        f_mean = (f145 * mf).sum(dim=1, keepdim=True) / cnt
        f_var = (((f145 - f_mean) ** 2) * mf).sum(dim=1, keepdim=True) / cnt
        f_z = ((f145 - f_mean) / f_var.sqrt().clamp_min(1e-3)).clamp(-4.0, 4.0)
        f_diff = (f_z[:, :, None, :] - f_z[:, None, :, :]).clamp(-5.0, 5.0)

        dup85 = (cos_m > 0.85).float()
        dup92 = (cos_m > 0.92).float()
        E = torch.cat([
            cos_m.unsqueeze(-1), same_c.unsqueeze(-1), (cos_m * same_c).unsqueeze(-1),
            dup85.unsqueeze(-1), dup92.unsqueeze(-1), f_diff,
        ], dim=-1)

        eye = torch.eye(M, device=mask.device, dtype=torch.bool)[None, :, :]
        peer_ok = mask[:, None, :] & (~eye)
        has_peer = peer_ok.any(dim=-1, keepdim=True).float()
        max_peer_cos = cos_m.masked_fill(~peer_ok, -2.0).max(dim=-1, keepdim=True).values.clamp_min(0.0) * has_peer
        cnt_dup85 = torch.log1p((dup85 * peer_ok.float()).sum(dim=-1, keepdim=True))
        sc_ok = peer_ok & (same_c > 0.5)
        has_sc = sc_ok.any(dim=-1, keepdim=True).float()
        max_sc_cos = cos_m.masked_fill(~sc_ok, -2.0).max(dim=-1, keepdim=True).values.clamp_min(0.0) * has_sc
        cat_share = (same_c * mask[:, None, :].float()).sum(dim=-1, keepdim=True) / cnt
        node_dup = torch.cat([max_peer_cos, cnt_dup85, max_sc_cos, cat_share], dim=-1)
        return E, node_dup

    def forward(
        self,
        batch: dict[str, Tensor],
        dense: Tensor | None = None,
        with_position_scores: bool = False,
        return_members: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        if dense is None:
            dense = self.dense_features(batch)
        dense = ((dense - self.dense_mean) / self.dense_std).clamp(-6.0, 6.0)
        cand, user, mask = batch["cand_unit"], batch["user_unit"], batch["cand_mask"]
        B, M = mask.shape

        intent14, z_last = self._compute_intent14_and_state(batch)
        E, node_dup = self._build_pairwise_edges(batch)

        with torch.no_grad():
            c_ok_w = (mask & (~batch["cand_no_emb"])).float()[..., None]
            e_fmean = (cand.float() * c_ok_w).sum(dim=1, keepdim=True) / c_ok_w.sum(dim=1, keepdim=True).clamp_min(1.0)
            h85, _, htx, _ = _history_centroids(batch)
            content_in = torch.cat([
                cand, (cand.float() - e_fmean).to(cand.dtype),
                cand * user[:, None, :],
                cand * h85[:, None, :].to(cand.dtype),
                cand * htx[:, None, :].to(cand.dtype),
            ], dim=-1)

        fb = torch.cat([
            self.fbins[k]((batch["cand_num"][:, :, k].clamp(0.0, 1.0) * KNOT_MULT[k]).long().clamp(0, 67))
            for k in range(5)
        ], dim=-1)

        mix = batch.get("domain_mix")
        if mix is None:
            mix = F.one_hot(torch.full((B,), self.inference_domain, device=cand.device), 3).float()
        dom_e = (mix.float() @ self.domain.weight)[:, None, :].to(cand.dtype)

        h = (
            self.candidate_content(content_in)
            + self.category(batch["cand_cat"].clamp(0, N_CATEGORIES - 1))
            + self.dense_mlp(torch.cat([dense.to(cand.dtype), node_dup.to(cand.dtype)], dim=-1))
            + self.fbin_proj(fb)
            + self.intent_proj(intent14.to(cand.dtype))
            + dom_e
            + batch["cand_no_emb"][..., None].to(cand.dtype) * self.candidate_missing_vec
        )
        h = self.candidate_norm(h)
        h = h * (1.0 + 0.3 * torch.tanh(self.film_g(z_last.to(h.dtype)))[:, None, :]) + 0.3 * self.film_b(z_last.to(h.dtype))[:, None, :]
        if self.finetune_mlp is not None:
            h = h + self.finetune_mlp(batch["finetune_extras"]).to(h.dtype)
        h = h * mask.unsqueeze(-1).to(h.dtype)

        e_in = E.to(h.dtype)
        for blk in self.slate_blocks:
            h = blk(h, e_in, mask)
        hn = self.head_norm(h)

        hk = hn.unsqueeze(2) * (1.0 + self.tabm_dr)
        hk = F.silu(self.tabm_fc(hk)) * (1.0 + self.tabm_ds)
        skip = (self.wide(dense.to(hn.dtype)) + self.intent_wide(intent14.to(hn.dtype))).float()
        members = ((hk * self.tabm_w).sum(dim=-1) + self.tabm_b).float() + skip
        scores = members.mean(dim=-1)
        out_s = members if return_members else scores
        if with_position_scores:
            return out_s, self.position_head(hn).squeeze(-1).float()
        return out_s


def _unit_test():
    from avito.muon_tabr_ranker import VIEW_SPECS
    torch.manual_seed(0)
    B, M, K = 4, 32, 20
    m = SlatePairV2Ranker(view_name="poplight", d_model=64, d_hist=64, n_history_layers=2, n_slate_layers=2, n_heads=4, tabm_k=4)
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
    y = torch.zeros(B, M); y[:, 2] = 1.0; y[:, 9] = 1.0
    sc, pos_s = m(batch, with_position_scores=True, return_members=True)
    l_ce = sum(equal_feed_listwise_loss(sc[..., k], y / y.sum(1, keepdim=True), batch["cand_mask"], B) for k in range(4)) / 4.0
    l_ndcg = approx_ndcg_listwise_loss(sc, y, batch["cand_mask"])
    loss = 0.80 * l_ce + 0.20 * l_ndcg + 0.1 * pos_s.mean()
    loss.backward()
    gn = sum(p.grad.norm().item() for p in m.parameters() if p.grad is not None)
    assert sc.shape == (B, M, 4) and torch.isfinite(loss).item() and gn > 0
    print(f"[UNIT-TEST OK] SlatePairV2Ranker shape={tuple(sc.shape)} l_ce={l_ce.item():.3f} l_ndcg={l_ndcg.item():.3f} params={sum(p.numel() for p in m.parameters()):,} gn={gn:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit-test", action="store_true")
    ap.add_argument("--view", default="full_g16", choices=("full_g16", "poplight", "full_luo", "full_luo_g16"))
    ap.add_argument("--output", type=Path, default=Path("/content/avito/runs/v060/slatepair_v2_full_g16"))
    ap.add_argument("--foundation-ckpt", type=Path, default=None)
    ap.add_argument("--b-exam", type=Path, default=None)
    ap.add_argument("--exam-alpha", type=float, default=0.45)
    ap.add_argument("--exam-mode", choices=("prod", "all"), default="prod")
    ap.add_argument("--ndcg-w", type=float, default=0.20)
    ap.add_argument("--nn-dir", type=Path, default=Path("/content/avito/artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("/content/avito/data/competition"))
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/content/avito/hivaze_feats"))
    ap.add_argument("--f32-dir", type=Path, default=Path("/content/avito/f32"))
    ap.add_argument("--g16-dir", type=Path, default=Path("/content/avito/global16"))
    ap.add_argument("--phi-npz", type=Path, default=Path("/content/avito/runs/v042/f5_physics.npz"))
    ap.add_argument("--p-rand", type=Path, default=Path("/content/avito/artifacts/random_feeds/train_adv.npy"))
    ap.add_argument("--teacher", type=Path, default=None)
    ap.add_argument("--teacher-weight", type=float, default=0.45)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-slate-layers", type=int, default=2)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--tabm-k", type=int, default=8)
    ap.add_argument("--epochs", type=float, default=6.0)
    ap.add_argument("--lr", type=float, default=1.6e-3)
    ap.add_argument("--found-lr-mult", type=float, default=0.25)
    ap.add_argument("--max-cand", type=int, default=16384)
    ap.add_argument("--max-feeds", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=2301)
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

    model = SlatePairV2Ranker(
        view_name=a.view, d_model=a.d_model, d_hist=d_hist, n_history_layers=n_hl,
        n_slate_layers=a.n_slate_layers, n_heads=a.n_heads, tabm_k=a.tabm_k, phi_knots=phi_knots,
    ).to(dev)
    if fck is not None:
        model.foundation.load_state_dict(fck["state"], strict=True)
    print(f"[SlatePair-v2] view={a.view} d={a.d_model} L_slate={a.n_slate_layers} K={a.tabm_k} params={sum(p.numel() for p in model.parameters()):,}", flush=True)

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
                print(f"  [SlatePair-v2 hb] step {step:6d}/{tot_steps} ({100*step/tot_steps:4.1f}%) | loss={float(loss.item()):.4f} | {rate:.2f} step/s | eta={(tot_steps-step)/max(rate,1e-6)/60:.1f}m", flush=True)

            if step % a.eval_every == 0 or step == tot_steps:
                vp = predict_split(model, val, max_cand=16384)
                nd = ndcg_by_group(val.targets, vp, val.feed_sizes, (None,))["ndcg"]
                v_all, v_late = float(nd.mean()), float(nd[late_v].mean())
                q_all = float(qsm_loss_np(vp, val.targets, val.feed_sizes, val.feed_sizes > 0))
                q_late = float(qsm_loss_np(vp, val.targets, val.feed_sizes, late_v))
                dt = time.time() - t_log; t_log = time.time()
                print(f"  [SlatePair-v2] step {step:6d}/{tot_steps} ({100*step/tot_steps:4.1f}%) | VAL={v_all:.5f} late={v_late:.5f} Q={q_all:.5f} Ql={q_late:.5f} | {dt:.1f}s", flush=True)
                log_rows.append({"step": step, "val": v_all, "late": v_late, "qsm": q_all, "qlate": q_late})
                cfg = {"view_name": a.view, "d_model": a.d_model, "d_hist": d_hist, "n_history_layers": n_hl, "n_slate_layers": a.n_slate_layers, "n_heads": a.n_heads, "tabm_k": a.tabm_k}
                if q_all < best_qsm:
                    best_qsm = q_all
                    torch.save({"arch": "slatepair_v2", "state": model.state_dict(), "cfg": cfg, "val": v_all, "qsm": q_all}, a.output / "best_qsm.pt")
                    np.save(a.output / "val_scores_qsm.npy", vp.astype(np.float32))
                    np.save(a.output / "test_scores_qsm.npy", predict_split(model, test, max_cand=16384).astype(np.float32))
                if v_all > best_nd:
                    best_nd = v_all
                    torch.save({"arch": "slatepair_v2", "state": model.state_dict(), "cfg": cfg, "val": v_all, "qsm": q_all}, a.output / "best.pt")
                    np.save(a.output / "val_scores.npy", vp.astype(np.float32))
                    np.save(a.output / "test_scores.npy", predict_split(model, test, max_cand=16384).astype(np.float32))
                (a.output / "log.json").write_text(json.dumps(log_rows, indent=2))
                model.train()
    print(f"[SlatePair-v2] DONE in {time.time()-t0:.1f}s | best_val={best_nd:.5f} best_qsm={best_qsm:.5f}", flush=True)


if __name__ == "__main__":
    main()
