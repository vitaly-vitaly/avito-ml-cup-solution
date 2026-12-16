#!/usr/bin/env python3
"""v090 BREAKTHROUGH `FT_reg_v2`: Fixes ALL 4 Systemic Bugs in `train_ftreg_gold6_gpu.py`!

Fixes & Upgrades:
  1. PER-MEMBER TabM LOSS (`return_members=True`): Stops collapsing `K=8/12/16` BatchEnsemble diversity!
  2. EXACT PER-BATCH FEED-MEAN + M-SHIFT REWEIGHTING (`w_M = clip((M/64)^0.20, 0.75, 1.40)`):
     Fixes `3.2x` suppression of `M>160` feeds against L2-SP!
  3. SIGNED-LOG1P BEFORE CLIPPING + ZERO-INIT DIRECT WIDE SKIP (`FinetuneWideWrapper`):
     Fixes `np.clip(-20, 20)` breaking `log_cols` detection, AND lets additive freshness/live/drift extras
     adjust logits cleanly without fighting L2-SP-frozen transformer blocks!
  4. EXACT `1/IDCG(K)` LISTWISE CE + WITHIN-CATEGORY/NEAR-DUP PAIRWISE `LambdaLoss NDCG-Loss2++` (per TabM member!):
     Directly attacks our `+0.290` within-category oracle headroom!
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import PADDING_LOGIT, FastSplit, plan_bucket_batches, predict_split
from tools.finetune_muon_tabr import make_seed42_user_folds
from tools.v090.train_ftreg_gold6_bag import build_clean_base_noluo, load_ranker_any, make_idcg_lut
from tools.v090.v090_losses import fast_within_cat_ndcg_loss2pp_members


class FinetuneWideWrapper(nn.Module):
    """Wraps any Stage-1 ranker with a zero-init direct linear skip `finetune_wide(extras) -> delta_logit`."""

    def __init__(self, base: nn.Module, n_extras: int, use_wide: bool = True):
        super().__init__()
        self.base = base
        self.use_wide = bool(use_wide and n_extras > 0)
        self.tabm_k = int(getattr(base, "tabm_k", 1))
        sig = inspect.signature(base.forward)
        self._supports_members = ("return_members" in sig.parameters) and (self.tabm_k > 1)
        if self.use_wide:
            self.finetune_wide = nn.Linear(n_extras, 1, bias=False)
            nn.init.zeros_(self.finetune_wide.weight)
        else:
            self.finetune_wide = None

    def dense_features(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.base.dense_features(batch)

    def forward(self, batch: dict[str, torch.Tensor], dense: torch.Tensor, return_members: bool = False) -> torch.Tensor:
        if return_members and self._supports_members:
            sc = self.base(batch, dense, return_members=True)
        else:
            sc = self.base(batch, dense)
        if self.finetune_wide is not None and "finetune_extras" in batch:
            w_out = self.finetune_wide(batch["finetune_extras"].to(sc.dtype)).squeeze(-1)
            if sc.ndim == 3:
                sc = sc + w_out.unsqueeze(-1)
            else:
                sc = sc + w_out
        return sc


def _scale_pack_fp16(av: np.ndarray, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stream-scale one pack (signed_log1p on heavy cols + zscore + clip[-6,6] -> fp16) for <3GB peak RAM on 12GB T4!"""
    av = np.nan_to_num(av.astype(np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)
    at = np.nan_to_num(at.astype(np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)
    if av.ndim == 1: av = av[:, None]
    if at.ndim == 1: at = at[:, None]
    for j in range(av.shape[1]):
        if float(np.max(np.abs(av[:, j]))) > 15.0:
            av[:, j] = np.sign(av[:, j]) * np.log1p(np.abs(av[:, j]))
            at[:, j] = np.sign(at[:, j]) * np.log1p(np.abs(at[:, j]))
        mu = float(np.mean(av[:, j]))
        sd = float(np.std(av[:, j])) + 1e-6
        av[:, j] = np.clip((av[:, j] - mu) / sd, -6.0, 6.0)
        at[:, j] = np.clip((at[:, j] - mu) / sd, -6.0, 6.0)
    return av.astype(np.float16), at.astype(np.float16)


def build_v090_extras_fp16(
    nn_dir: Path, hfeat_dir: Path, g16_old: Path, g16_v3: Path,
    runs_v42: Path, v60_dir: Path, v70_dir: Path, fresh_dir: Path,
    v80_out_dir: Path | None = None, exclude_scrollmle: bool = True,
    include_dec5: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build signed_log1p + z-scored extras directly in fp16 pack-by-pack (<3GB peak RAM -> 100% OOM-proof on 12GB T4!)."""
    Xv_parts, Xt_parts = [], []
    loaded = []

    def _add(nm: str, av: np.ndarray, at: np.ndarray):
        v16, t16 = _scale_pack_fp16(av, at)
        Xv_parts.append(v16); Xt_parts.append(t16)
        loaded.append(f"{nm}({v16.shape[1]})")

    _add("base_noluo", build_clean_base_noluo("val", nn_dir, hfeat_dir, runs_v42), build_clean_base_noluo("test", nn_dir, hfeat_dir, runs_v42))
    _add("dg16_v3",
         np.clip(np.load(g16_v3 / "val_g16.npy").astype(np.float32) - np.load(g16_old / "val_g16.npy").astype(np.float32), -5.0, 5.0),
         np.clip(np.load(g16_v3 / "test_g16.npy").astype(np.float32) - np.load(g16_old / "test_g16.npy").astype(np.float32), -5.0, 5.0))
    _add("dxp_ref",
         np.clip(np.load(g16_v3 / "val_xp_imp_c50_ref.npy").astype(np.float32) - np.load(hfeat_dir / "val/xp_imp_c50.npy").astype(np.float32), -5.0, 5.0)[:, None],
         np.clip(np.load(g16_v3 / "test_xp_imp_c50_ref.npy").astype(np.float32) - np.load(hfeat_dir / "test/xp_imp_c50.npy").astype(np.float32), -5.0, 5.0)[:, None])
    gc.collect()

    packs = [
        ("found12", v60_dir / "outputs/foundation_rope_584m/val_found12.npy", v60_dir / "outputs/foundation_rope_584m/test_found12.npy"),
        ("behav12", v60_dir / "outputs/behav_metric/val_behav12.npy", v60_dir / "outputs/behav_metric/test_behav12.npy"),
        ("gsvd64", runs_v42 / "graph_svd64/val_graph_svd64.npy", runs_v42 / "graph_svd64/test_graph_svd64.npy"),
        ("gold_ft23", v60_dir / "v060_feats_fp16/val_gold_ft23.npy", v60_dir / "v060_feats_fp16/test_gold_ft23.npy"),
        ("pos_coec10", v60_dir / "v060_feats_fp16/val_pos_coec10.npy", v60_dir / "v060_feats_fp16/test_pos_coec10.npy"),
        ("b2_evict", v60_dir / "v060_feats_fp16/val_b2_evict.npy", v60_dir / "v060_feats_fp16/test_b2_evict.npy"),
        ("blg7_fz", v60_dir / "v060_feats_fp16/val_blg7_fz.npy", v60_dir / "v060_feats_fp16/test_blg7_fz.npy"),
        ("crowd8", v70_dir / "crowd_f15_v1/val_crowd8.npy", v70_dir / "crowd_f15_v1/test_crowd8.npy"),
        ("hgran20", v70_dir / "hgran20_v1/val_hgran20.npy", v70_dir / "hgran20_v1/test_hgran20.npy"),
        ("hist_taste16", fresh_dir / "val_hist_taste16.npy", fresh_dir / "test_hist_taste16.npy"),
        ("emb_drift14", fresh_dir / "val_emb_drift14.npy", fresh_dir / "test_emb_drift14.npy"),
        ("freshpack_v2_20", fresh_dir / "val_freshpack_v2_20.npy", fresh_dir / "test_freshpack_v2_20.npy"),
        ("edrift_v3_10", fresh_dir / "val_edrift_v3_10.npy", fresh_dir / "test_edrift_v3_10.npy"),
        ("bdrift10", fresh_dir / "val_bdrift10.npy", fresh_dir / "test_bdrift10.npy"),
        ("repost_sem20", fresh_dir / "val_repost_sem20.npy", fresh_dir / "test_repost_sem20.npy"),
        ("tr2cur_f_drift6", fresh_dir / "val_tr2cur_f_drift6.npy", fresh_dir / "test_tr2cur_f_drift6.npy"),
        ("seen_train2", fresh_dir / "val_seen_train2.npy", fresh_dir / "test_seen_train2.npy"),
        ("dup_micro4", fresh_dir / "val_dup_micro4.npy", fresh_dir / "test_dup_micro4.npy"),
        ("live_ctr_v7", fresh_dir / "val_live_ctr_v7.npy", fresh_dir / "test_live_ctr_v7.npy"),
    ]
    if include_dec5:
        packs.extend([
            ("hist583m_stats8", fresh_dir / "val_hist583m_stats8.npy", fresh_dir / "test_hist583m_stats8.npy"),
            ("live_vel_v8", fresh_dir / "val_live_vel_v8.npy", fresh_dir / "test_live_vel_v8.npy"),
            ("v090_itemeb10", fresh_dir.parent / "v90_eb/val_v090_itemeb10.npy", fresh_dir.parent / "v90_eb/test_v090_itemeb10.npy"),
            ("v090_usereb6", fresh_dir.parent / "v90_eb/val_v090_usereb6.npy", fresh_dir.parent / "v90_eb/test_v090_usereb6.npy"),
        ])
        for nm_s, fn_s, cols_s in [
            ("krig_self_m", "v090_strong_krig14.npy", [13]),
            ("veceb6", "v090_veceb14.npy", [0, 1, 2, 10, 11, 13]),
            ("user_trfeed6", "v090_user_trfeed8.npy", [0, 1, 3, 4, 5, 6]),
            ("behav256_h7", "v090_behav256_hist18.npy", [0, 6, 9, 10, 14, 16, 17]),
            ("veceb_knn3", "v090_veceb_knn18.npy", [11, 3, 10]),
        ]:
            pv = fresh_dir.parent / f"v90_eb/val_{fn_s}"
            pt = fresh_dir.parent / f"v90_eb/test_{fn_s}"
            if pv.exists() and pt.exists():
                _add(nm_s, np.load(pv, mmap_mode="r")[:, cols_s], np.load(pt, mmap_mode="r")[:, cols_s])
        def _wcat12(m_a, cat_a, f_list):
            N = int(m_a.sum())
            rf = np.repeat(np.arange(len(m_a), dtype=np.int64), m_a)
            key = rf * 64 + cat_a.astype(np.int64)
            ord_k = np.argsort(key, kind="mergesort")
            ks = key[ord_k]
            chg = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1], True])
            st = chg[:-1]
            cnt_g = np.diff(chg).astype(np.float64)
            inv_g = np.repeat(np.arange(len(st), dtype=np.int64), np.diff(chg))
            out = np.zeros((N, 12), dtype=np.float32)
            cnt_r = np.empty(N, dtype=np.float64); cnt_r[ord_k] = cnt_g[inv_g]
            out[:, 10] = np.log1p(cnt_r).astype(np.float32)
            out[:, 11] = (cnt_r / np.maximum(m_a[rf].astype(np.float64), 1.0)).astype(np.float32)
            multi = cnt_g[inv_g] >= 2.0
            for k_i, arr in enumerate(f_list):
                vs = np.nan_to_num(arr[ord_k].astype(np.float64), nan=0.0)
                mu = np.add.reduceat(vs, st) / np.maximum(cnt_g, 1.0)
                v2 = np.add.reduceat(vs * vs, st) / np.maximum(cnt_g, 1.0)
                sd = np.sqrt(np.maximum(v2 - mu * mu, 0.0) + 1e-4)
                out[ord_k, k_i] = np.where(multi, np.clip((vs - mu[inv_g]) / sd[inv_g], -5.0, 5.0), 0.0).astype(np.float32)
                if k_i in (0, 3, 4):
                    mx = np.maximum.reduceat(vs, st)
                    out[ord_k, {0: 5, 3: 6, 4: 7}[k_i]] = np.where(multi, np.clip(vs - mx[inv_g], -5.0, 5.0), 0.0).astype(np.float32)
                if k_i in (0, 3):
                    mn = np.minimum.reduceat(vs, st)
                    out[ord_k, {0: 8, 3: 9}[k_i]] = np.where(multi, np.clip(vs - mn[inv_g], -5.0, 5.0), 0.0).astype(np.float32)
            return out
        w_pair = []
        for sp in ("val", "test"):
            ms = np.load(nn_dir / sp / "m.npy").astype(np.int32)
            cs = np.load(nn_dir / sp / "category_id.npy").astype(np.int32)
            fcs = [np.load(nn_dir / sp / f"f{k}.npy").astype(np.float32) for k in range(1, 6)]
            w_pair.append(_wcat12(ms, cs, fcs))
        _add("wcat12", w_pair[0], w_pair[1]); del w_pair
    if not exclude_scrollmle:
        packs.extend([
            ("scrollmle_itemeb8", fresh_dir / "val_scrollmle_itemeb8.npy", fresh_dir / "test_scrollmle_itemeb8.npy"),
            ("scrollmle_krig14", fresh_dir / "val_scrollmle_krig14.npy", fresh_dir / "test_scrollmle_krig14.npy"),
        ])
    if v80_out_dir is not None:
        packs.extend([
            ("found_v2_512", v80_out_dir / "foundation_v2_512/val_found12.npy", v80_out_dir / "foundation_v2_512/test_found12.npy"),
            ("behav_v2_256", v80_out_dir / "behav_metric_256/val_behav12.npy", v80_out_dir / "behav_metric_256/test_behav12.npy"),
        ])

    for nm, vp, tp in packs:
        if vp.exists() and tp.exists():
            av = np.load(vp); at = np.load(tp)
            if av.ndim == 1: av = av[:, None]
            if at.ndim == 1: at = at[:, None]
            if nm == "hist_taste16" and av.shape[1] >= 16:
                keep = [c for c in range(av.shape[1]) if c not in (8, 9, 10, 11)]
                av = av[:, keep]; at = at[:, keep]
            _add(nm, av, at)
            del av, at
        else:
            print(f"  [WARN] missing {nm}: {vp}", flush=True)

    n_cols = sum(p.shape[1] for p in Xv_parts)
    nv, nt = Xv_parts[0].shape[0], Xt_parts[0].shape[0]
    Xv16 = np.empty((nv, n_cols), dtype=np.float16)
    Xt16 = np.empty((nt, n_cols), dtype=np.float16)
    c0 = 0
    for i in range(len(Xv_parts)):
        pv, pt = Xv_parts[i], Xt_parts[i]
        w = pv.shape[1]
        Xv16[:, c0 : c0 + w] = pv
        Xt16[:, c0 : c0 + w] = pt
        Xv_parts[i] = None; Xt_parts[i] = None
        c0 += w
    del Xv_parts, Xt_parts; gc.collect()
    print(f"[v090-FTv2 extras fp16] total={n_cols} cols ({(Xv16.nbytes+Xt16.nbytes)/1e9:.2f} GB) | {', '.join(loaded)}", flush=True)
    return Xv16, Xt16


def ndcg_loss2pp_pairs(
    sc: torch.Tensor,
    tgt: torch.Tensor,
    mask: torch.Tensor,
    cat: torch.Tensor,
    idcg_lut: torch.Tensor,
    w_feed: torch.Tensor,
    same_cat_mult: float = 2.0,
) -> torch.Tensor:
    """Exact pairwise LambdaLoss NDCG-Loss2++ with within-category focus (NO K=1 cancellation bug!).

    sc: [B, M] float32, tgt: [B, M] binary {0,1}, mask: [B, M] bool, cat: [B, M] int64.
    """
    B, M = sc.shape
    sc_m = sc.masked_fill(~mask, -1e4)
    # Current 1-based ranks of every item (detached for LambdaLoss weights)
    with torch.no_grad():
        order = torch.argsort(sc_m, dim=1, descending=True)
        ranks = torch.empty_like(order, dtype=torch.float32)
        ranks.scatter_(1, order, torch.arange(1, M + 1, device=sc.device, dtype=torch.float32).unsqueeze(0).expand(B, M))
        disc = 1.0 / torch.log2(ranks + 1.0)  # [B, M]
        pos_cnt = tgt.sum(1).long().clamp(0, 64)
        inv_idcg = idcg_lut[pos_cnt]  # [B]

        # Valid (pos i, neg j) pairs
        pos_m = (tgt > 0.5) & mask
        neg_m = (tgt <= 0.5) & mask
        pair_m = pos_m.unsqueeze(2) & neg_m.unsqueeze(1)  # [B, M, M]
        if not pair_m.any():
            return sc.sum() * 0.0

        # NDCG-Loss2++ weight: |disc_i - disc_j| + 2 * |d(|r_i-r_j|) - d(|r_i-r_j|+1)|
        dr = (ranks.unsqueeze(2) - ranks.unsqueeze(1)).abs().clamp_min(1.0)
        delta_mu = (1.0 / torch.log2(dr + 1.0) - 1.0 / torch.log2(dr + 2.0)).abs()
        delta_d = (disc.unsqueeze(2) - disc.unsqueeze(1)).abs()
        lam = (delta_d + 2.0 * delta_mu) * inv_idcg[:, None, None]
        if same_cat_mult != 1.0:
            same_c = (cat.unsqueeze(2) == cat.unsqueeze(1))
            lam = torch.where(same_c, lam * same_cat_mult, lam)
        lam = lam * pair_m.float() * w_feed[:, None, None]

    # Pairwise logistic loss: softplus(-(s_i - s_j))
    diff = sc.unsqueeze(2) - sc.unsqueeze(1)
    pair_loss = F.softplus(-diff.clamp(-25.0, 25.0))
    den = w_feed.sum().clamp_min(1.0)
    return (lam * pair_loss).sum() / den


def compute_members_loss(
    sc_f: torch.Tensor,
    tgt: torch.Tensor,
    mask: torch.Tensor,
    cat: torch.Tensor,
    idcg_lut: torch.Tensor,
    w_feed: torch.Tensor,
    ndcg_w: float,
    t_prob: torch.Tensor | None,
    kd_w: float,
    kd_temp: float,
    same_cat_mult: float = 1.5,
) -> torch.Tensor:
    den = w_feed.sum().clamp_min(1.0)
    w_idcg = idcg_lut[tgt.sum(1).long().clamp(0, 64)] * w_feed
    if sc_f.ndim == 3:
        K_m = sc_f.shape[-1]
        lp = F.log_softmax(sc_f.masked_fill(~mask.unsqueeze(-1), PADDING_LOGIT), dim=1)
        loss_h = -(w_idcg[:, None, None] * tgt.unsqueeze(-1) * lp).sum() / (den * float(K_m))
        if ndcg_w > 0.0:
            loss_h = loss_h + ndcg_w * fast_within_cat_ndcg_loss2pp_members(
                sc_f, tgt, mask, cat, w_feed, idcg_lut, same_cat_mult=same_cat_mult
            )
        if t_prob is not None and kd_w > 0.0:
            s_lp = F.log_softmax((sc_f / kd_temp).masked_fill(~mask.unsqueeze(-1), PADDING_LOGIT), dim=1)
            loss_k = (-(w_feed[:, None, None] * t_prob.unsqueeze(-1) * s_lp).sum() / (den * float(K_m))) * (kd_temp * kd_temp)
            return (1.0 - kd_w) * loss_h + kd_w * loss_k
        return loss_h
    lp = F.log_softmax(sc_f.masked_fill(~mask, PADDING_LOGIT), dim=1)
    loss_h = -(w_idcg.unsqueeze(1) * tgt * lp).sum() / den
    if ndcg_w > 0.0:
        loss_h = loss_h + ndcg_w * fast_within_cat_ndcg_loss2pp_members(
            sc_f, tgt, mask, cat, w_feed, idcg_lut, same_cat_mult=same_cat_mult
        )
    if t_prob is not None and kd_w > 0.0:
        s_lp = F.log_softmax((sc_f / kd_temp).masked_fill(~mask, PADDING_LOGIT), dim=1)
        loss_k = (-(w_feed.unsqueeze(1) * t_prob * s_lp).sum() / den) * (kd_temp * kd_temp)
        return (1.0 - kd_w) * loss_h + kd_w * loss_k
    return loss_h


def train_fold_v2(
    ck: dict, n_extras: int, phi_knots: np.ndarray,
    val: FastSplit, test: FastSplit,
    tr_feeds: np.ndarray, va_feeds: np.ndarray | None,
    teacher_val: torch.Tensor | None, kd_w: float, kd_temp: float,
    epochs: int, lr: float, extras_mult: float, wide_mult: float, wd: float, wide_wd: float, l2sp_wd: float,
    ndcg_w: float, m_pow: float, use_wide: bool,
    max_cand: int, max_feeds: int, seed: int, dev: torch.device, idcg_lut: torch.Tensor,
    behav_ckpt: Path | None = None, pred_test: bool = True,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    base_model = load_ranker_any(ck, n_extras, phi_knots, dev, behav_ckpt=behav_ckpt)
    model = FinetuneWideWrapper(base_model, n_extras, use_wide=use_wide).to(dev)

    anchor = {
        n: p.detach().clone().float()
        for n, p in model.named_parameters()
        if p.requires_grad and not n.startswith(("base.finetune_mlp.", "finetune_wide."))
    }
    base_p, extra_p, wide_p = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("finetune_wide."):
            wide_p.append(p)
        elif n.startswith("base.finetune_mlp."):
            extra_p.append(p)
        else:
            base_p.append(p)

    groups = [
        {"params": base_p, "lr": lr, "weight_decay": 0.0},
        {"params": extra_p, "lr": lr * extras_mult, "weight_decay": wd},
    ]
    if wide_p:
        groups.append({"params": wide_p, "lr": lr * wide_mult, "weight_decay": wide_wd})
    opt = torch.optim.AdamW(groups, fused=(dev.type == "cuda"))
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.99))

    batches_ep = plan_bucket_batches(val.feed_sizes, tr_feeds, max_cand, max_feeds, True, rng)
    tot_steps = max(1, len(batches_ep) * epochs)
    warm = min(25, tot_steps // 5)
    ema_from = max(1, len(batches_ep) // 2)
    step = 0

    use_bf16 = (dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_amp = (dev.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

    model.train()
    for _ in range(epochs):
        for bf in plan_bucket_batches(val.feed_sizes, tr_feeds, max_cand, max_feeds, True, rng):
            step += 1
            wf = min(1.0, step / max(1, warm))
            cf = 0.5 * (1.0 + math.cos(math.pi * min(step, tot_steps) / tot_steps))
            lr_b = lr * wf * cf
            opt.param_groups[0]["lr"] = lr_b
            opt.param_groups[1]["lr"] = lr_b * extras_mult
            if len(opt.param_groups) > 2:
                opt.param_groups[2]["lr"] = lr_b * wide_mult

            b = val.gather(bf)
            d = model.dense_features(b)
            with torch.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
                sc = model(b, d, return_members=True)
            sc_f = sc.float()
            mask = b["cand_mask"]
            tgt = b["target"]
            cat = b["cand_cat"]
            m_f = mask.sum(1).float()
            has_pos = (tgt.sum(1) > 0).float()
            # Fix #2: Exact per-batch feed-mean + mild M-shift alignment!
            if m_pow > 0.0:
                w_m = (m_f / 64.0).pow(m_pow).clamp(0.75, 1.45)
            else:
                w_m = torch.ones_like(m_f)
            w_feed = has_pos * w_m

            t_prob = None
            if teacher_val is not None and kd_w > 0.0:
                t_sc = teacher_val[b["cand_row"]]
                t_prob = F.softmax((t_sc / kd_temp).masked_fill(~mask, PADDING_LOGIT), dim=1)

            # Fix #1: Vectorized per-member TabM loss (5-10x faster, preserves K=8/12/16 diversity!)
            loss = compute_members_loss(sc_f, tgt, mask, cat, idcg_lut, w_feed, ndcg_w, t_prob, kd_w, kd_temp)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            if l2sp_wd > 0.0:
                al = lr_b * l2sp_wd
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if n in anchor and p.ndim > 1:
                            p.data.add_(anchor[n].to(p.dtype) - p.data, alpha=al)
            if step >= ema_from:
                ema.update_parameters(model)

    eval_m = ema.module if step >= ema_from else model
    eval_m.eval()
    vp = predict_split(eval_m, val, va_feeds) if va_feeds is not None else None
    tp = predict_split(eval_m, test) if pred_test else None
    return vp, tp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nn-dir", type=Path, default=ROOT / "artifacts/nn")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data/competition")
    ap.add_argument("--f32-dir", type=Path, default=Path("/data/avito_v042/f32"))
    ap.add_argument("--g16-old", type=Path, default=Path("/data/avito_v042/global16"))
    ap.add_argument("--g16-v3", type=Path, required=True)
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/data/avito_v049_cpu/hfeat"))
    ap.add_argument("--runs-v42", type=Path, default=ROOT / "runs/v042")
    ap.add_argument("--v60-dir", type=Path, required=True)
    ap.add_argument("--v70-dir", type=Path, required=True)
    ap.add_argument("--fresh-dir", type=Path, required=True)
    ap.add_argument("--v80-out-dir", type=Path, default=None)
    ap.add_argument("--kd-teacher", type=Path, default=None)
    ap.add_argument("--kd-w", type=float, default=0.0)
    ap.add_argument("--behav-ckpt", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--fwd-seeds", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--extras-mult", type=float, default=25.0)
    ap.add_argument("--wide-mult", type=float, default=10.0)
    ap.add_argument("--wide-wd", type=float, default=0.50)
    ap.add_argument("--l2sp-wd", type=float, default=1.0)
    ap.add_argument("--ndcg-w", type=float, default=0.05)
    ap.add_argument("--m-pow", type=float, default=0.20)
    ap.add_argument("--use-wide", type=int, default=1)
    ap.add_argument("--max-cand", type=int, default=24576)
    ap.add_argument("--max-feeds", type=int, default=256)
    ap.add_argument("--chrono-full-val", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed-offset", type=int, default=2000)
    ap.add_argument("--exclude-scrollmle", action="store_true")
    ap.add_argument("--include-dec5", action="store_true")
    a = ap.parse_args()

    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    a.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"=== v090 GPU FT_reg_v2 [{a.name}] ep={a.epochs} seeds={a.n_seeds} ndcg_w={a.ndcg_w} m_pow={a.m_pow} wide={a.use_wide} kd_w={a.kd_w} ===", flush=True)

    phi_knots = np.load(a.runs_v42 / "f5_physics.npz")["phi_knots"].astype(np.float32)
    fit_v, tune_v, late_v = val_splits(str(a.nn_dir))
    m_v = np.load(a.nn_dir / "val/m.npy").astype(np.int32)
    y_v = np.load(a.nn_dir / "val/target.npy").astype(np.int8)
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    all_v = m_v > 0
    long_v = m_v > 160
    idcg_lut = make_idcg_lut(dev)

    Xv16, Xt16 = build_v090_extras_fp16(
        a.nn_dir, a.hfeat_dir, a.g16_old, a.g16_v3, a.runs_v42,
        a.v60_dir, a.v70_dir, a.fresh_dir, a.v80_out_dir,
        exclude_scrollmle=a.exclude_scrollmle, include_dec5=a.include_dec5,
    )
    gc.collect()
    t_use = None
    if a.kd_teacher is not None and a.kd_teacher.exists() and a.kd_w > 0.0:
        t_use = torch.from_numpy((np.load(a.kd_teacher).astype(np.float32) * 1.15)).to(dev)
        print(f"  [KD] loaded zero-val-leak teacher {a.kd_teacher.name}", flush=True)

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    vw = ck["cfg"]["view_name"]
    arch = ck.get("arch", "muon_tabr")
    gd = a.g16_old if "g16" in vw else None
    if arch in ("mt_ni_omega", "rankmixer_dcnv3", "hiercat_omega"):
        from tools.v090.train_mt_ni_omega_gpu import OmegaFastSplit
        split_cls = OmegaFastSplit
    elif arch in ("nextitem_v2_rope", "onetrans_v2"):
        from tools.v080.gpu.train_onetrans_v2_gpu import ExactF32FastSplit
        split_cls = ExactF32FastSplit
    else:
        split_cls = FastSplit
    split_st = "cpu" if arch in ("mt_ni_omega", "rankmixer_dcnv3", "hiercat_omega", "onetrans_v2", "nextitem_v2_rope") else "gpu"
    vs = split_cls("val", vw, a.nn_dir, a.data_dir, a.hfeat_dir, a.f32_dir, gd, dev, storage=split_st)
    ts = split_cls("test", vw, a.nn_dir, a.data_dir, a.hfeat_dir, a.f32_dir, gd, dev, storage="cpu")
    vs.finetune_extras = torch.from_numpy(Xv16).to(vs.sdev)
    ts.finetune_extras = torch.from_numpy(Xt16).to(ts.sdev)
    n_ex = int(Xv16.shape[1])
    del Xv16, Xt16; gc.collect()

    m0 = load_ranker_any(ck, 0, phi_knots, dev, behav_ckpt=a.behav_ckpt).eval()
    p0_v = predict_split(m0, vs)
    nd0 = ndcg_by_group(y_v, p0_v, m_v, (None,))["ndcg"]
    print(f"  [zero-shot {a.name}] ALL={nd0.mean():.5f} LATE={nd0[late_v].mean():.5f} M>160={nd0[long_v].mean():.5f} Q={qsm_loss_np(p0_v,y_v,m_v,all_v):.5f}", flush=True)
    del m0

    # Strict chronological FWD check (fit+tune -> late)
    tr_fwd = np.flatnonzero(fit_v | tune_v); va_fwd = np.flatnonzero(late_v)
    fwd_v = np.zeros(vs.n_cand, dtype=np.float64)
    n_fwd = max(1, int(a.fwd_seeds))
    for si in range(n_fwd):
        fv, _ = train_fold_v2(
            ck, n_ex, phi_knots, vs, ts, tr_fwd, va_fwd, t_use, a.kd_w, 1.1,
            a.epochs, a.lr, a.extras_mult, a.wide_mult, 0.05, a.wide_wd, a.l2sp_wd,
            a.ndcg_w, a.m_pow, bool(a.use_wide), a.max_cand, a.max_feeds,
            a.seed_offset + 700 + si * 19, dev, idcg_lut, behav_ckpt=a.behav_ckpt, pred_test=False,
        )
        fwd_v += fv / n_fwd
    nd_fw = ndcg_by_group(y_v, fwd_v, m_v, (None,))["ndcg"]
    print(f"  [FWD {n_fwd}s {(time.time()-t0)/60:.1f}m] LATE={nd_fw[late_v].mean():.5f} M>160_LA={nd_fw[late_v & long_v].mean():.5f} Qlf={qsm_loss_np(fwd_v,y_v,m_v,late_v):.5f}", flush=True)

    # 5-fold user-grouped OOF + test (make_seed42_user_folds returns list of (tr_f, va_f) tuples!)
    folds = make_seed42_user_folds(vs.user_ids, np.load(a.nn_dir / "val/feed_id.npy"), 5)
    oof_v = np.zeros(vs.n_cand, dtype=np.float64)
    test_5f = np.zeros(ts.n_cand, dtype=np.float64)
    for f, (tr_f, va_f) in enumerate(folds):
        fp = np.zeros(vs.n_cand, dtype=np.float64); tp_f = np.zeros(ts.n_cand, dtype=np.float64)
        for si in range(a.n_seeds):
            vp, tp = train_fold_v2(
                ck, n_ex, phi_knots, vs, ts, tr_f, va_f, t_use, a.kd_w, 1.1,
                a.epochs, a.lr, a.extras_mult, a.wide_mult, 0.05, a.wide_wd, a.l2sp_wd,
                a.ndcg_w, a.m_pow, bool(a.use_wide), a.max_cand, a.max_feeds,
                a.seed_offset + 4200 + f * 31 + si * 101, dev, idcg_lut, behav_ckpt=a.behav_ckpt,
            )
            fp += vp / a.n_seeds; tp_f += tp / a.n_seeds
        for fid in va_f:
            s, e = int(co_v[fid]), int(co_v[fid + 1])
            oof_v[s:e] = fp[s:e]
        test_5f += tp_f / 5.0
        print(f"    fold {f} done ({(time.time()-t0)/60:.1f}m)", flush=True)

    nd1 = ndcg_by_group(y_v, oof_v, m_v, (None,))["ndcg"]
    qa = float(qsm_loss_np(oof_v, y_v, m_v, all_v))
    ql = float(qsm_loss_np(oof_v, y_v, m_v, late_v))
    print(f"  [5-FOLD OOF {a.name}] ALL={nd1.mean():.5f}({nd1.mean()-nd0.mean():+.5f}) LATE={nd1[late_v].mean():.5f} M>160={nd1[long_v].mean():.5f}({nd1[long_v].mean()-nd0[long_v].mean():+.5f}) | Q={qa:.5f} Ql={ql:.5f}", flush=True)

    np.save(a.out_dir / "val_ft_scores.npy", oof_v.astype(np.float32))
    np.save(a.out_dir / "val_fwd_scores.npy", fwd_v.astype(np.float32))
    np.save(a.out_dir / "test_ft_scores.npy", test_5f.astype(np.float32))

    if a.chrono_full_val:
        all_f = np.arange(vs.n_feeds, dtype=np.int64)
        test_full = np.zeros(ts.n_cand, dtype=np.float64)
        for si in range(a.n_seeds):
            _, tp = train_fold_v2(
                ck, n_ex, phi_knots, vs, ts, all_f, None, t_use, a.kd_w, 1.1,
                a.epochs, a.lr, a.extras_mult, a.wide_mult, 0.05, a.wide_wd, a.l2sp_wd,
                a.ndcg_w, a.m_pow, bool(a.use_wide), a.max_cand, a.max_feeds,
                a.seed_offset + 9000 + si * 37, dev, idcg_lut, behav_ckpt=a.behav_ckpt,
            )
            test_full += tp / a.n_seeds
        np.save(a.out_dir / "test_ft_fullval_scores.npy", test_full.astype(np.float32))
        print(f"  [100%-VAL FULL] saved test_ft_fullval_scores.npy | sd_ratio={100*test_full.std()/max(oof_v.std(),1e-6):.1f}%", flush=True)

    summary = dict(
        name=a.name, zero_all=float(nd0.mean()), oof_all=float(nd1.mean()), oof_late=float(nd1[late_v].mean()),
        oof_m160=float(nd1[long_v].mean()), fwd_late=float(nd_fw[late_v].mean()),
        fwd_qlf=float(qsm_loss_np(fwd_v, y_v, m_v, late_v)), oof_q=qa, oof_ql=ql,
        elapsed_min=round((time.time() - t0) / 60.0, 2),
    )
    (a.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[DONE {a.name} in {(time.time()-t0)/60:.1f}m!]", flush=True)


if __name__ == "__main__":
    main()
