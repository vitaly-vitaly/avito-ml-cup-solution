#!/usr/bin/env python3
"""Gen-9 Family 2 (Attention-Free): DCNTabM-v2 + 584M RoPE Foundation Bridge + Frozen b_exam.

Genuinely orthogonal to Transformer rankers (NextItem-v2):
  - ZERO candidate self-attention / ZERO candidate-history attention in ranker body!
  - Injects the 14-col Causal Foundation Intent Bridge (from pretrained foundation_best.pt)
    plus HistoryRetrieval (TabR distance-weighted kernel over history).
  - Core body: 6-layer Low-Rank DCN-v2 CrossNet interleaved with permutation-equivariant
    Feed & Same-Category Statistical Context Pooling (mean, max, cat_mean).
  - Head: Collapse-free K=12 TabM BatchEnsemble Multi-Head MLP + Wide + Intent-Wide.
  - Loss: Exact Frozen 1-D `alpha * b_exam[rank]` strictly on hard-click CE + unbiased soft KL!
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
from avito.nextitem_ranker import LowRankCross, _safe_zscore


class SetContextPoolBlock(nn.Module):
    """Attention-free permutation-equivariant feed + same-category statistical context block."""
    def __init__(self, d_model: int, dropout: float = 0.10):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model * 4, d_model * 2)
        self.out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, mask: Tensor, same_cf: Tensor) -> Tensor:
        h = self.norm(x)
        w = mask.to(h.dtype).unsqueeze(-1)
        cnt = w.sum(dim=1, keepdim=True).clamp_min(1.0)
        f_mean = (h * w).sum(dim=1, keepdim=True) / cnt
        f_max = h.masked_fill(~mask.unsqueeze(-1), -1e4).max(dim=1, keepdim=True).values
        sc_w = same_cf.to(h.dtype)
        c_mean = torch.bmm(sc_w, h) / sc_w.sum(dim=-1, keepdim=True).clamp_min(1.0)
        a, b = self.proj(torch.cat([h, h - f_mean, h - f_max, h - c_mean], dim=-1)).chunk(2, dim=-1)
        return x + self.drop(self.out(F.silu(a) * b)) * w


class DCNTabMV2Ranker(nn.Module):
    def __init__(
        self,
        view_name: str = "full_g16",
        d_model: int = 320,
        d_hist: int = 384,
        n_history_layers: int = 4,
        n_dcn_layers: int = 6,
        dcn_rank: int = 64,
        tabm_k: int = 12,
        dropout: float = 0.10,
        st_drop: float = 0.25,
        phi_knots: np.ndarray | None = None,
    ):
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
        if phi_knots is not None:
            self.register_buffer("phi_knots", torch.from_numpy(np.asarray(phi_knots, dtype=np.float32)))
        else:
            self.register_buffer("phi_knots", torch.zeros(68, dtype=torch.float32))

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

        self.retrieval = HistoryRetrieval(d_model, 16, dropout)
        self.cross_layers = nn.ModuleList([LowRankCross(d_model, rank=dcn_rank, dropout=dropout) for _ in range(n_dcn_layers)])
        self.pool_layers = nn.ModuleList([SetContextPoolBlock(d_model, dropout=dropout) for _ in range(n_dcn_layers // 2)])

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
        return compute_ultra_dense_block(
            batch, self.view_name, self.phi_knots, st_drop_p=self.st_drop, training=self.training
        )

    def _compute_intent14(self, batch: dict[str, Tensor]) -> Tensor:
        cand = batch["cand_unit"]
        mask = batch["cand_mask"]
        B, M = mask.shape
        w = mask.float()
        cnt = w.sum(1, keepdim=True).clamp_min(1.0)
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

            hu = _g(batch["hist_unit"])
            hh = _g(batch["hist_has_emb"]) & valid_ch
            hc = _g(batch["hist_cat"])
            het = _g(batch["hist_et"])
            hes = _g(batch["hist_es"])
            z_ch = self.foundation.encode(batch["user_unit"], hu, hh, hc, het, hes, valid_ch)
            vmask = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=cand.device), valid_ch], dim=1)
        z_last = z_ch[torch.arange(B, device=cand.device), hl]
        mi_w = self.foundation.mi_attn(z_ch).masked_fill(~vmask[..., None], PADDING_LOGIT)
        mi_a = torch.softmax(mi_w.float(), dim=1).to(z_ch.dtype)
        mi_st = torch.einsum("blk,bld->bkd", mi_a, z_ch)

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
            return torch.stack([
                sim1, sims[..., 1], sims[..., 2], sims[..., 3], sims[..., 4], sims[..., 5], sims[..., 6],
                sim_mi_max, sim_raw1, _safe_zscore(sim1, w, cnt).clamp(-5.0, 5.0),
                _pct_rank(sim1.detach(), mask, cnt), (c_lp + 4.0).clamp(-6.0, 4.0) / 4.0,
                _safe_zscore(c_lp, w, cnt).clamp(-5.0, 5.0), p_tx,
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
            self.candidate_content(cand_in)
            + self.category(batch["cand_cat"])
            + self.dense_mlp(dense)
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

        cos_h = torch.einsum("bmd,bkd->bmk", cand, batch["hist_unit"]) * batch["hist_has_emb"][:, None, :]
        tok = tok + self.retrieval(cand, batch["hist_unit"], batch["hist_has_emb"], batch["hist_et"], batch["hist_es"], cos_h, batch["cand_no_emb"])

        same_cf = (batch["cand_cat"][:, :, None] == batch["cand_cat"][:, None, :]) & mask[:, None, :]
        x0 = tok
        for i, cr in enumerate(self.cross_layers):
            tok = cr(x0, tok)
            if i % 2 == 1:
                tok = self.pool_layers[i // 2](tok, mask, same_cf)
        tok = tok + dom

        with full_precision(tok):
            wide = self.wide(dense.float()).squeeze(-1) + self.intent_wide(intent_feats.float()).squeeze(-1)
            hn = self.head_norm(tok.float())
            z = F.gelu(self.tabm_fc1(hn.unsqueeze(-2) * (1.0 + self.tabm_dr))) * (1.0 + self.tabm_ds)
            members = (z * self.tabm_out).sum(-1) + self.tabm_bias + wide.unsqueeze(-1)
            score = members if return_members else members.mean(dim=-1)

        if with_position_scores:
            with full_precision(tok):
                pos_s = self.position_head(tok.float()).squeeze(-1)
            return score.float(), pos_s.float()
        return score.float()


def _unit_test():
    from avito.muon_tabr_ranker import VIEW_SPECS
    torch.manual_seed(0)
    B, M, K = 4, 24, 16
    m = DCNTabMV2Ranker(view_name="poplight", d_model=64, d_hist=64, n_history_layers=2, n_dcn_layers=4, dcn_rank=16, tabm_k=4)
    ce = torch.randn(B, M, 128)
    ue = torch.randn(B, 128)
    he = torch.randn(B, K, 128)
    batch = {
        "cand_emb": ce,
        "cand_unit": F.normalize(ce, dim=-1),
        "user_emb": ue,
        "user_unit": F.normalize(ue, dim=-1),
        "cand_mask": torch.ones(B, M, dtype=torch.bool),
        "cand_no_emb": torch.zeros(B, M, dtype=torch.bool),
        "cand_cat": torch.randint(0, 40, (B, M)),
        "cand_num": torch.rand(B, M, 5),
        "inputs": torch.randn(B, M, VIEW_SPECS["poplight"]["n_inputs"]),
        "hist_emb": he,
        "hist_unit": F.normalize(he, dim=-1),
        "hist_mask": torch.ones(B, K, dtype=torch.bool),
        "hist_has_emb": torch.ones(B, K, dtype=torch.bool),
        "hist_cat": torch.randint(0, 40, (B, K)),
        "hist_et": torch.randint(0, 4, (B, K)),
        "hist_es": torch.randint(0, 4, (B, K)),
        "is_anon": torch.zeros(B, dtype=torch.bool),
        "domain_mix": F.one_hot(torch.ones(B, dtype=torch.long), 3).float(),
        "feed_size": torch.full((B,), M, dtype=torch.long),
        "hist_len": torch.full((B,), K, dtype=torch.long),
    }
    sc, pos_s = m(batch, with_position_scores=True, return_members=True)
    loss = sc.mean() + 0.1 * pos_s.mean()
    loss.backward()
    gn = sum(p.grad.norm().item() for p in m.parameters() if p.grad is not None)
    assert sc.shape == (B, M, 4) and torch.isfinite(loss).item() and gn > 0
    print(f"[UNIT-TEST OK] DCNTabMV2Ranker shape={tuple(sc.shape)} params={sum(p.numel() for p in m.parameters()):,} grad_norm={gn:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit-test", action="store_true")
    ap.add_argument("--view", default="full_g16", choices=("full_g16", "poplight", "full_luo", "full_luo_g16"))
    ap.add_argument("--output", type=Path, default=Path("/content/avito/runs/v060/dcn_v2"))
    ap.add_argument("--foundation-ckpt", type=Path, default=None)
    ap.add_argument("--b-exam", type=Path, default=None)
    ap.add_argument("--exam-alpha", type=float, default=0.45)
    ap.add_argument("--exam-mode", choices=("prod", "all"), default="prod")
    ap.add_argument("--nn-dir", type=Path, default=Path("/content/avito/artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("/content/avito/data/competition"))
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/content/avito/hivaze_feats"))
    ap.add_argument("--f32-dir", type=Path, default=Path("/content/avito/f32"))
    ap.add_argument("--g16-dir", type=Path, default=Path("/content/avito/global16"))
    ap.add_argument("--phi-npz", type=Path, default=Path("/content/avito/runs/v042/f5_physics.npz"))
    ap.add_argument("--p-rand", type=Path, default=Path("/content/avito/artifacts/random_feeds/train_adv.npy"))
    ap.add_argument("--teacher", type=Path, default=None)
    ap.add_argument("--teacher-weight", type=float, default=0.50)
    ap.add_argument("--d-model", type=int, default=320)
    ap.add_argument("--n-dcn-layers", type=int, default=6)
    ap.add_argument("--tabm-k", type=int, default=12)
    ap.add_argument("--epochs", type=float, default=7.0)
    ap.add_argument("--lr", type=float, default=1.8e-3)
    ap.add_argument("--found-lr-mult", type=float, default=0.25)
    ap.add_argument("--max-cand", type=int, default=32768)
    ap.add_argument("--max-feeds", type=int, default=512)
    ap.add_argument("--eval-every", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=2101)
    ap.add_argument("--storage", choices=("gpu", "cpu"), default="cpu")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    if a.unit_test:
        _unit_test()
        return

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

    tr = MmapFastSplit("train", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage=a.storage)
    val = FastSplit("val", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="gpu")
    test = FastSplit("test", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="gpu")

    p_rand = np.nan_to_num(np.load(a.p_rand).astype(np.float32), nan=0.0)
    p_rand[tr.feed_sizes < 50] = 0.0
    tr.set_domain_mix(p_rand)
    rand_feeds = np.flatnonzero((p_rand > 0.5) & (tr.feed_sizes >= 50))
    expl = ExplorationStream(tr.feed_sizes, rand_feeds, 0.03, a.seed + 77, a.max_cand, a.max_feeds)

    teacher = None
    if a.teacher is not None and a.teacher.exists() and a.teacher_weight > 0.0:
        teacher = torch.from_numpy(np.asarray(np.load(a.teacher, mmap_mode="r"), dtype=np.float16)).to(tr.sdev)

    fck = torch.load(a.foundation_ckpt, map_location="cpu", weights_only=False) if (a.foundation_ckpt and a.foundation_ckpt.exists()) else None
    d_hist = int(fck["cfg"]["d_model"]) if fck is not None else 384
    n_hl = int(fck["cfg"]["n_layers"]) if fck is not None else 4

    model = DCNTabMV2Ranker(
        view_name=a.view, d_model=a.d_model, d_hist=d_hist, n_history_layers=n_hl,
        n_dcn_layers=a.n_dcn_layers, tabm_k=a.tabm_k, phi_knots=phi_knots,
    ).to(dev)
    if fck is not None:
        model.foundation.load_state_dict(fck["state"], strict=True)
    print(f"[DCN-v2] view={a.view} d={a.d_model} dcn={a.n_dcn_layers} K={a.tabm_k} params={sum(p.numel() for p in model.parameters()):,}", flush=True)

    all_feeds = np.arange(tr.n_feeds, dtype=np.int64)
    mu, sd = compute_dense_stats(tr, model, all_feeds, n_batches=80, seed=a.seed)
    model.set_dense_scaling(mu, sd)

    opts = build_muon_adamw(model, learning_rate=a.lr, weight_decay=0.02, normuon=True)
    if fck is not None and a.found_lr_mult < 1.0:
        f_ids = {id(p) for p in model.foundation.parameters()}
        for o in opts:
            new_groups = []
            for g in o.param_groups:
                pf = [p for p in g["params"] if id(p) in f_ids]
                po = [p for p in g["params"] if id(p) not in f_ids]
                if po:
                    new_groups.append(dict(g, params=po, lr_mult=1.0))
                if pf:
                    new_groups.append(dict(g, params=pf, lr_mult=a.found_lr_mult))
            o.param_groups = new_groups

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
            y_norm = b["target"] / b["target"].sum(1, keepdim=True).clamp_min(1.0)
            if b_exam_g is not None:
                rk = compute_compact_rank(b["position"], mask, max_r=len(b_exam_g) - 1)
                ex_w = b["domain_mix"][:, 0:1] if a.exam_mode == "prod" else 1.0
                s_ck = members + (a.exam_alpha * ex_w * b_exam_g[rk]).unsqueeze(-1)
            else:
                s_ck = members
            l_ce = sum(equal_feed_listwise_loss(s_ck[..., k], y_norm, mask, a.max_feeds) for k in range(a.tabm_k)) / float(a.tabm_k)

            if teacher is not None and a.teacher_weight > 0.0:
                t_sc = teacher[b["cand_row"].to(teacher.device)].to(dev, non_blocking=True).float()
                t_prob = torch.softmax(t_sc.masked_fill(~mask, PADDING_LOGIT), dim=1) * mask
                l_kl = sum(equal_feed_listwise_loss(members[..., k], t_prob, mask, a.max_feeds) for k in range(a.tabm_k)) / float(a.tabm_k)
                loss = (1.0 - a.teacher_weight) * l_ce + a.teacher_weight * l_kl
            else:
                loss = l_ce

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
                print(f"  [DCN-v2 hb] step {step:6d}/{tot_steps} ({100*step/tot_steps:4.1f}%) | loss={float(loss.item()):.4f} | {rate:.2f} step/s | eta={(tot_steps-step)/max(rate,1e-6)/60:.1f}m", flush=True)

            if step % a.eval_every == 0 or step == tot_steps:
                vp = predict_split(model, val)
                nd = ndcg_by_group(val.targets, vp, val.feed_sizes, (None,))["ndcg"]
                v_all, v_late = float(nd.mean()), float(nd[late_v].mean())
                q_all = float(qsm_loss_np(vp, val.targets, val.feed_sizes, val.feed_sizes > 0))
                q_late = float(qsm_loss_np(vp, val.targets, val.feed_sizes, late_v))
                dt = time.time() - t_log; t_log = time.time()
                print(f"  [DCN-v2] step {step:6d}/{tot_steps} ({100*step/tot_steps:4.1f}%) | VAL={v_all:.5f} late={v_late:.5f} Q={q_all:.5f} Ql={q_late:.5f} | {dt:.1f}s", flush=True)
                log_rows.append({"step": step, "val": v_all, "late": v_late, "qsm": q_all, "qlate": q_late})
                cfg = {"view_name": a.view, "d_model": a.d_model, "d_hist": d_hist, "n_history_layers": n_hl, "n_dcn_layers": a.n_dcn_layers, "tabm_k": a.tabm_k}
                if q_all < best_qsm:
                    best_qsm = q_all
                    torch.save({"arch": "dcn_v2", "state": model.state_dict(), "cfg": cfg, "val": v_all, "qsm": q_all}, a.output / "best_qsm.pt")
                    np.save(a.output / "val_scores_qsm.npy", vp.astype(np.float32))
                    np.save(a.output / "test_scores_qsm.npy", predict_split(model, test).astype(np.float32))
                if v_all > best_nd:
                    best_nd = v_all
                    torch.save({"arch": "dcn_v2", "state": model.state_dict(), "cfg": cfg, "val": v_all, "qsm": q_all}, a.output / "best.pt")
                    np.save(a.output / "val_scores.npy", vp.astype(np.float32))
                    np.save(a.output / "test_scores.npy", predict_split(model, test).astype(np.float32))
                (a.output / "log.json").write_text(json.dumps(log_rows, indent=2))
                model.train()

    print(f"[DCN-v2] DONE in {time.time()-t0:.1f}s | best_val={best_nd:.5f} best_qsm={best_qsm:.5f}", flush=True)


if __name__ == "__main__":
    main()
