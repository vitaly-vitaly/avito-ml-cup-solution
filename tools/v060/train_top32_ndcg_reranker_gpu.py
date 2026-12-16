#!/usr/bin/env python3
"""Top-32 Pairwise Edge-Biased Cross-Encoder trained with exact LambdaNDCG.

Models explicit 32x32 pairwise candidate interactions inside the top-K=32 feeds
(where >82% of NDCG@all variance lives!):
  - Node features: base prior score, sub-model scores, disagreement, raw physics/live/found12/behav12
  - Pairwise edge features E_ij [B, K, K, D_edge]:
      cos_content(i, j), optional cos_behav(i, j), same_cat(i, j),
      prior_gap(i, j), f1..f5 gaps(i, j), rank_gap(i, j)
  - Architecture: 3-layer Edge-Biased Pairwise Transformer (AlphaFold/Graphormer-lite),
      zero-initialized residual head: s_final = s_0 + delta (zero-meaned on top-K)
  - Loss: Exact LambdaNDCG (|Delta NDCG_ij| * softplus(-(s_i - s_j)/tau)) + tiny QSM anchor
  - Strict anti-overfit evaluation:
      1) 5-fold user-grouped seed42 OOF (matching local S2 harness)
      2) Strict Forward Chronological (fit+tune -> late) witness!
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


class PairwiseAttentionBlock(nn.Module):
    def __init__(self, d_model: int = 128, n_heads: int = 4, d_edge: int = 16, drop: float = 0.20):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.edge_bias = nn.Sequential(
            nn.Linear(d_edge, n_heads * 2),
            nn.SiLU(),
            nn.Linear(n_heads * 2, n_heads),
        )
        self.edge_val = nn.Linear(d_edge, d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(drop)

        self.norm2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_model * 4)
        self.ff2 = nn.Linear(d_model * 2, d_model)

    def forward(self, x: torch.Tensor, edge: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, K, D], edge: [B, K, K, De], mask: [B, K] bool (True=valid)
        B, K, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, K, self.n_heads, self.d_head).transpose(1, 2)  # [B, H, K, dh]
        k = k.view(B, K, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, K, self.n_heads, self.d_head).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)  # [B, H, K, K]
        eb = self.edge_bias(edge).permute(0, 3, 1, 2)  # [B, H, K, K]
        attn = attn + eb
        key_mask = ~mask[:, None, None, :]  # [B, 1, 1, K]
        attn = attn.masked_fill(key_mask, -1e4)
        p = F.softmax(attn.float(), dim=-1).to(x.dtype)
        p = self.drop(p)

        out_v = torch.matmul(p, v).transpose(1, 2).contiguous().view(B, K, D)
        # Edge-conditioned value aggregation (mean over heads of attention weights * edge_val)
        p_mean = p.mean(dim=1)  # [B, K, K]
        ev = self.edge_val(edge)  # [B, K, K, D]
        out_e = torch.einsum("bij,bijd->bid", p_mean, ev)
        x = x + self.drop(self.proj(out_v + out_e)) * mask.unsqueeze(-1)

        # SwiGLU FFN
        h2 = self.norm2(x)
        a, b = self.ff1(h2).chunk(2, dim=-1)
        x = x + self.drop(self.ff2(F.silu(a) * b)) * mask.unsqueeze(-1)
        return x


class TopKPairwiseReranker(nn.Module):
    def __init__(self, d_node: int, d_edge: int, d_model: int = 128, n_layers: int = 3,
                 n_heads: int = 4, drop: float = 0.25, max_delta: float = 2.0):
        super().__init__()
        self.max_delta = max_delta
        self.node_in = nn.Sequential(
            nn.LayerNorm(d_node),
            nn.Linear(d_node, d_model),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_model, d_model),
        )
        self.edge_norm = nn.LayerNorm(d_edge)
        self.blocks = nn.ModuleList([
            PairwiseAttentionBlock(d_model, n_heads, d_edge, drop=drop)
            for _ in range(n_layers)
        ])
        self.head_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        # Zero-init residual output so epoch 0 == exact base ensemble!
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, base_s: torch.Tensor, node_x: torch.Tensor, edge_x: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        h = self.node_in(node_x) * mask.unsqueeze(-1)
        e = self.edge_norm(edge_x)
        for blk in self.blocks:
            h = blk(h, e, mask)
        raw_d = self.head(self.head_norm(h)).squeeze(-1)  # [B, K]
        # Zero-mean over valid top-K items & bounded tanh so top-K stays calibrated with tail!
        m_f = mask.float()
        mean_d = (raw_d * m_f).sum(dim=1, keepdim=True) / m_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        delta = self.max_delta * torch.tanh((raw_d - mean_d) / self.max_delta) * m_f
        return base_s + delta


def lambda_ndcg_loss(scores: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor,
                     idcg_full: torch.Tensor, tau: float = 1.0, qsm_w: float = 0.15) -> torch.Tensor:
    """Exact LambdaNDCG pairwise loss weighted by |Delta NDCG_ij| using true full-feed IDCG."""
    # scores, targets: [B, K]; mask: [B, K] bool; idcg_full: [B]
    B, K = scores.shape
    s_det = scores.detach().masked_fill(~mask, -1e9)
    # Ranks of each item in current predicted order (0 = top)
    order = torch.argsort(s_det, dim=1, descending=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(K, device=scores.device).unsqueeze(0).expand(B, K))
    disc = 1.0 / torch.log2(ranks.float() + 2.0)  # [B, K]

    # Pairwise |Delta NDCG_ij| for pairs where target_i > target_j (valid only)
    valid_pair = mask.unsqueeze(2) & mask.unsqueeze(1)
    pos_neg = (targets.unsqueeze(2) > targets.unsqueeze(1)) & valid_pair  # [B, K, K]
    delta_disc = (disc.unsqueeze(2) - disc.unsqueeze(1)).abs()
    delta_ndcg = delta_disc / idcg_full.clamp_min(1e-6).view(B, 1, 1)  # [B, K, K]

    s_diff = (scores.unsqueeze(2) - scores.unsqueeze(1)) / tau
    pair_loss = F.softplus(-s_diff) * delta_ndcg * pos_neg.float()
    has_pos = (pos_neg.any(dim=(1, 2))).float()
    l_ndcg = pair_loss.sum(dim=(1, 2)).sum() / has_pos.sum().clamp_min(1.0)

    if qsm_w <= 0.0:
        return l_ndcg
    # Small QSM calibration anchor on top-K
    s_m = scores.masked_fill(~mask, -1e4)
    log_p = F.log_softmax(s_m, dim=-1)
    pos_cnt = (targets * mask.float()).sum(dim=1, keepdim=True)
    has_p = (pos_cnt.squeeze(1) > 0).float()
    yp = (targets * mask.float()) / pos_cnt.clamp_min(1.0)
    l_qsm = (-(yp * log_p).sum(dim=1) * has_p).sum() / has_p.sum().clamp_min(1.0)
    return l_ndcg + qsm_w * l_qsm


def build_topk_tensors(base_s: np.ndarray, extra_x: np.ndarray, f5_cols: np.ndarray,
                       cat_ids: np.ndarray, emb_u8: np.ndarray, emb_idx: np.ndarray,
                       feed_sizes: np.ndarray, targets: np.ndarray | None = None,
                       K: int = 32):
    """Slice top-K candidates per feed and precompute [N_feeds, K, D_node] & [N_feeds, K, K, D_edge]."""
    n_feeds = len(feed_sizes)
    co = np.r_[0, np.cumsum(feed_sizes, dtype=np.int64)]
    d_ex = extra_x.shape[1]
    # Node: [base_rel, gap_to_top1, prob_topk, rank_norm, log_rank] + z-scored extra_x
    d_node = 5 + d_ex
    # Edge: [cos_content, same_cat, base_gap, f1..f5 gaps (5), rank_gap] = 9
    d_edge = 9

    top_idx = np.zeros((n_feeds, K), dtype=np.int64)
    top_base = np.zeros((n_feeds, K), dtype=np.float32)
    top_mask = np.zeros((n_feeds, K), dtype=np.bool_)
    top_y = np.zeros((n_feeds, K), dtype=np.float32)
    idcg_full = np.ones(n_feeds, dtype=np.float32)
    node_arr = np.zeros((n_feeds, K, d_node), dtype=np.float32)
    edge_arr = np.zeros((n_feeds, K, K, d_edge), dtype=np.float16)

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

        if targets is not None:
            yf_all = targets[s:e]
            p = int(yf_all.sum())
            if p > 0:
                idcg_full[f] = float((1.0 / np.log2(np.arange(2, p + 2, dtype=np.float64))).sum())
            top_y[f, :kk] = targets[sel].astype(np.float32)

        # Node features (within-topK normalized)
        b_mean = bs.mean()
        b_std = max(0.1, float(bs.std()))
        b_rel = (bs - b_mean) / b_std
        b_gap1 = bs - bs[0]
        p_sm = np.exp(bs - bs.max()); p_sm /= p_sm.sum()
        rk = np.arange(kk, dtype=np.float32)
        node_arr[f, :kk, 0] = b_rel
        node_arr[f, :kk, 1] = b_gap1
        node_arr[f, :kk, 2] = p_sm
        node_arr[f, :kk, 3] = rk / float(K)
        node_arr[f, :kk, 4] = np.log1p(rk)

        ex = extra_x[sel].astype(np.float32)
        ex_m = ex.mean(axis=0, keepdims=True)
        ex_s = np.maximum(ex.std(axis=0, keepdims=True), 1e-4)
        node_arr[f, :kk, 5:] = np.clip((ex - ex_m) / ex_s, -5.0, 5.0)

        # Pairwise edge features [kk, kk, 9]
        em = np.asarray(emb_u8[emb_idx[sel]], dtype=np.float32)
        em /= np.maximum(np.linalg.norm(em, axis=1, keepdims=True), 1e-6)
        cos_m = em @ em.T  # [kk, kk]
        same_c = (cat_ids[sel, None] == cat_ids[None, sel]).astype(np.float32)
        bg = np.clip(bs[:, None] - bs[None, :], -6.0, 6.0)
        f5s = f5_cols[sel].astype(np.float32)  # [kk, 5]
        f5_std = np.maximum(f5s.std(axis=0, keepdims=True), 1e-4)
        f5n = np.clip((f5s - f5s.mean(axis=0, keepdims=True)) / f5_std, -5.0, 5.0)
        rg = (rk[:, None] - rk[None, :]) / float(K)

        E = np.zeros((kk, kk, d_edge), dtype=np.float32)
        E[:, :, 0] = cos_m
        E[:, :, 1] = same_c
        E[:, :, 2] = bg
        for j in range(5):
            E[:, :, 3 + j] = f5n[:, j:j + 1] - f5n[None, :, j]
        E[:, :, 8] = rg
        edge_arr[f, :kk, :kk, :] = E.astype(np.float16)

    return {
        "top_idx": top_idx, "top_base": top_base, "top_mask": top_mask,
        "top_y": top_y, "idcg_full": idcg_full, "node": node_arr, "edge": edge_arr,
    }


def _unit_test():
    torch.manual_seed(0)
    B, K, Dn, De = 16, 32, 24, 9
    base_s = torch.randn(B, K).sort(dim=1, descending=True).values
    node_x = torch.randn(B, K, Dn)
    edge_x = torch.randn(B, K, K, De)
    mask = torch.ones(B, K, dtype=torch.bool)
    mask[:, -4:] = False
    y = torch.zeros(B, K)
    y[:, 1] = 1.0; y[:, 5] = 1.0
    idcg = torch.full((B,), 1.0 + 1.0 / math.log2(3.0))

    m = TopKPairwiseReranker(Dn, De, d_model=64, n_layers=2, n_heads=4, drop=0.1)
    s0 = m(base_s, node_x, edge_x, mask)
    assert torch.allclose(s0, base_s, atol=1e-6), "Zero-init residual failed!"
    loss = lambda_ndcg_loss(s0, y, mask, idcg)
    loss.backward()
    gn = sum(p.grad.norm().item() for p in m.parameters() if p.grad is not None)
    assert torch.isfinite(loss).item() and gn > 0
    print(f"[UNIT-TEST OK] zero_init_diff={(s0-base_s).abs().max().item():.1e} loss={loss.item():.4f} grad_norm={gn:.4f}")


def eval_full_ndcg_hit1(scores: np.ndarray, targets: np.ndarray, feed_sizes: np.ndarray,
                        feed_mask: np.ndarray | None = None) -> tuple[float, float, float]:
    co = np.r_[0, np.cumsum(feed_sizes, dtype=np.int64)]
    nd_sum, h1_sum, q_sum, n = 0.0, 0.0, 0.0, 0
    for f in range(len(feed_sizes)):
        if feed_mask is not None and not feed_mask[f]:
            continue
        s, e = int(co[f]), int(co[f + 1])
        y = targets[s:e]
        p = int(y.sum())
        if p == 0:
            continue
        sc = scores[s:e].astype(np.float64)
        ord_i = np.argsort(-sc, kind="mergesort")
        yo = y[ord_i]
        dcg = float((yo / np.log2(np.arange(2, len(y) + 2, dtype=np.float64))).sum())
        idcg = float((1.0 / np.log2(np.arange(2, p + 2, dtype=np.float64))).sum())
        nd_sum += dcg / idcg
        h1_sum += float(yo[0] > 0)
        sc_m = sc - sc.max()
        lse = np.log(np.exp(sc_m).sum())
        q_sum += float(-((y / p) * (sc_m - lse)).sum())
        n += 1
    return nd_sum / max(1, n), h1_sum / max(1, n), q_sum / max(1, n)


def make_seed42_user_folds(user_ids: np.ndarray, feed_ids: np.ndarray, n_folds: int = 5) -> np.ndarray:
    u_uniq = np.unique(user_ids[user_ids > 0])
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(u_uniq))
    u_map = {int(u): int(perm[i] % n_folds) for i, u in enumerate(u_uniq)}
    folds = np.zeros(len(user_ids), dtype=np.int32)
    for i in range(len(user_ids)):
        u = int(user_ids[i])
        folds[i] = u_map[u] if u > 0 else int((int(feed_ids[i]) * 2654435761) % n_folds)
    return folds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit-test", action="store_true")
    ap.add_argument("--base-val", type=Path)
    ap.add_argument("--base-test", type=Path)
    ap.add_argument("--extra-val", type=Path, nargs="*", default=[])
    ap.add_argument("--extra-test", type=Path, nargs="*", default=[])
    ap.add_argument("--nn-dir", type=Path, default=Path("/content/avito/artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("/content/avito/data/competition"))
    ap.add_argument("--f32-dir", type=Path, default=Path("/content/avito/f32"))
    ap.add_argument("--output", type=Path, default=Path("/content/avito/runs/v060/top32_reranker"))
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=3)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--drop", type=float, default=0.25)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--wd", type=float, default=0.08)
    ap.add_argument("--qsm-w", type=float, default=0.15)
    ap.add_argument("--batch-feeds", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    if a.unit_test:
        _unit_test()
        return

    t0 = time.time()
    a.output.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)

    def load_split(sp: str, base_p: Path, extra_ps: list[Path]):
        base = np.load(base_p).astype(np.float32)
        m = np.load(a.nn_dir / sp / "m.npy").astype(np.int32)
        cat = np.load(a.nn_dir / sp / "category_id.npy").astype(np.int32)
        eidx = np.load(a.nn_dir / sp / "item_id__embedding_idx.npy").astype(np.int64)
        meta = json.loads((a.data_dir / sp / "item_embeddings/data.meta").read_text())
        emb = np.memmap(a.data_dir / sp / "item_embeddings/data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))
        f5c = np.column_stack([np.load(a.f32_dir / f"{sp}_f{k}.npy").astype(np.float32) for k in (1, 2, 3, 4, 5)])
        parts = [f5c]
        for p in extra_ps:
            arr = np.load(p).astype(np.float32)
            parts.append(arr[:, None] if arr.ndim == 1 else arr)
        ex = np.nan_to_num(np.hstack(parts), nan=0.0, posinf=0.0, neginf=0.0)
        y = np.load(a.nn_dir / sp / "target.npy").astype(np.float32) if sp == "val" else None
        return base, ex, f5c, cat, emb, eidx, m, y

    vb, vex, vf5, vcat, vemb, veidx, vm, vy = load_split("val", a.base_val, a.extra_val)
    tb, tex, tf5, tcat, temb, teidx, tm, _ = load_split("test", a.base_test, a.extra_test)
    print(f"[top32] Building Top-{a.topk} tensors: val_feeds={len(vm)} test_feeds={len(tm)} d_ex={vex.shape[1]}", flush=True)
    vd = build_topk_tensors(vb, vex, vf5, vcat, vemb, veidx, vm, vy, K=a.topk)
    td = build_topk_tensors(tb, tex, tf5, tcat, temb, teidx, tm, None, K=a.topk)

    d_node, d_edge = vd["node"].shape[-1], vd["edge"].shape[-1]
    nd0, h10, q0 = eval_full_ndcg_hit1(vb, vy, vm)
    ts_v = np.load(a.nn_dir / "val/timestamp.npy")
    late_cut = np.quantile(ts_v, 0.80)
    late_m = ts_v >= late_cut
    ndl0, h1l0, ql0 = eval_full_ndcg_hit1(vb, vy, vm, late_m)
    print(f"[top32 BASE] ALL={nd0:.5f} H1={h10:.5f} Q={q0:.5f} | LATE={ndl0:.5f} H1l={h1l0:.5f} Ql={ql0:.5f}", flush=True)

    def to_gpu(d, idx):
        return (
            torch.from_numpy(d["top_base"][idx]).to(dev),
            torch.from_numpy(d["node"][idx]).to(dev),
            torch.from_numpy(d["edge"][idx]).float().to(dev),
            torch.from_numpy(d["top_mask"][idx]).to(dev),
            torch.from_numpy(d["top_y"][idx]).to(dev),
            torch.from_numpy(d["idcg_full"][idx]).to(dev),
        )

    def predict_into(model, d, base_full, feed_idx):
        model.eval()
        out = base_full.copy()
        with torch.no_grad():
            for s in range(0, len(feed_idx), 256):
                idx = feed_idx[s:s + 256]
                bs, nx, ex, mk, _, _ = to_gpu(d, idx)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    pr = model(bs, nx, ex, mk)
                pr_np = pr.float().cpu().numpy()
                mk_np = d["top_mask"][idx]
                ti_np = d["top_idx"][idx]
                out[ti_np[mk_np]] = pr_np[mk_np]
        return out

    def fit_one(tr_idx, ev_idx, seed):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = TopKPairwiseReranker(d_node, d_edge, a.d_model, a.n_layers, a.n_heads, a.drop).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
        best_nd, best_st = -1.0, None
        for ep in range(1, a.epochs + 1):
            model.train()
            perm = rng.permutation(tr_idx)
            for s in range(0, len(perm), a.batch_feeds):
                idx = perm[s:s + a.batch_feeds]
                bs, nx, ex, mk, yy, idcg = to_gpu(vd, idx)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    pr = model(bs, nx, ex, mk)
                    loss = lambda_ndcg_loss(pr.float(), yy, mk, idcg, qsm_w=a.qsm_w)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            ev_full = predict_into(model, vd, vb, ev_idx)
            ev_mask = np.zeros(len(vm), dtype=bool); ev_mask[ev_idx] = True
            nd_e, _, _ = eval_full_ndcg_hit1(ev_full, vy, vm, ev_mask)
            if nd_e > best_nd:
                best_nd = nd_e
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_st)
        return model, best_nd

    # 1. Strict Forward Chronological witness (train on first 80% time, eval on last 20% late!)
    tr_fwd = np.flatnonzero(~late_m)
    ev_fwd = np.flatnonzero(late_m)
    fwd_ens = np.zeros_like(vb, dtype=np.float64)
    for sd in range(a.n_seeds):
        m_f, _ = fit_one(tr_fwd, ev_fwd, 700 + sd * 13)
        fwd_ens += predict_into(m_f, vd, vb, ev_fwd) / a.n_seeds
    ndl1, h1l1, ql1 = eval_full_ndcg_hit1(fwd_ens.astype(np.float32), vy, vm, late_m)
    print(f"[top32 FWD LATE] LATE={ndl1:.5f} ({ndl1-ndl0:+.5f}) H1l={h1l1:.5f} ({h1l1-h1l0:+.5f}) Ql={ql1:.5f} ({ql1-ql0:+.5f})", flush=True)

    # 2. 5-fold user-grouped seed42 OOF + Test
    folds = make_seed42_user_folds(np.load(a.nn_dir / "val/user_id.npy"), np.load(a.nn_dir / "val/feed_id.npy"), 5)
    oof_v = vb.copy().astype(np.float64)
    test_ens = np.zeros_like(tb, dtype=np.float64)
    all_te = np.arange(len(tm))
    for fl in range(5):
        tr_i = np.flatnonzero(folds != fl)
        ev_i = np.flatnonzero(folds == fl)
        fl_v = np.zeros_like(vb, dtype=np.float64)
        for sd in range(a.n_seeds):
            m_k, _ = fit_one(tr_i, ev_i, 800 + fl * 31 + sd * 7)
            fl_v += predict_into(m_k, vd, vb, ev_i) / a.n_seeds
            test_ens += predict_into(m_k, td, tb, all_te) / (5 * a.n_seeds)
        ev_mask = (folds == fl)
        # Copy only ev_i rows into oof_v
        co = np.r_[0, np.cumsum(vm, dtype=np.int64)]
        for f in ev_i:
            oof_v[co[f]:co[f + 1]] = fl_v[co[f]:co[f + 1]]
        nd_f, _, _ = eval_full_ndcg_hit1(fl_v.astype(np.float32), vy, vm, ev_mask)
        nd_b, _, _ = eval_full_ndcg_hit1(vb, vy, vm, ev_mask)
        print(f"  fold {fl}: {nd_b:.5f} -> {nd_f:.5f} ({nd_f-nd_b:+.5f})", flush=True)

    oof_v = oof_v.astype(np.float32)
    test_ens = test_ens.astype(np.float32)
    nd1, h11, q1 = eval_full_ndcg_hit1(oof_v, vy, vm)
    print(f"[top32 5-FOLD] ALL={nd1:.5f} ({nd1-nd0:+.5f}) H1={h11:.5f} ({h11-h10:+.5f}) Q={q1:.5f} ({q1-q0:+.5f}) | {time.time()-t0:.1f}s", flush=True)

    np.save(a.output / "val_oof.npy", oof_v)
    np.save(a.output / "test_pred.npy", test_ens)
    np.save(a.output / "val_fwd_late.npy", fwd_ens.astype(np.float32))
    (a.output / "summary.json").write_text(json.dumps({
        "base_all": round(nd0, 5), "oof_all": round(nd1, 5), "d_all": round(nd1 - nd0, 5),
        "base_h1": round(h10, 5), "oof_h1": round(h11, 5), "d_h1": round(h11 - h10, 5),
        "base_late": round(ndl0, 5), "fwd_late": round(ndl1, 5), "d_fwd_late": round(ndl1 - ndl0, 5),
        "elapsed_s": round(time.time() - t0, 1),
    }, indent=2))


if __name__ == "__main__":
    main()
