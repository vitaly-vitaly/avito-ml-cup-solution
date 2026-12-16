#!/usr/bin/env python3
"""Top-48 Pairwise Cross-Encoder v2 (Two Orthogonal Archs: Pairwise Transformer & Edge-Gated Interaction Net) + TabM-8.

Upgrades over v1 Top-32 (+0.00082 ALL / +0.00246 LATE / +0.00116 FWD LATE on v053d):
  1. K=48 top candidates (>90% of NDCG mass) with proper emb_idx<0 masking
  2. Rich 12-d (or 13-d with BehavMetric-128!) pairwise edges:
       [cos_content, same_cat, cos*same_cat, I(cos>0.85), I(cos>0.92), base_gap, f1..f5 gaps, rank_gap, (cos_behav)]
     plus explicit higher-rank duplicate cannibalization node features [max_hi_cos, cnt_hi85, max_hi_sc]
  3. Zero-initialized TabM-8 multi-member residual head (lower variance & sharper QSM calibration!)
  4. Two orthogonal pairwise architectures:
       --arch pair_tx  : Edge-Biased Pairwise Transformer (AlphaFold/Graphormer-lite)
       --arch pair_mlp : Attention-Free Dual-Gate Cannibalization / Synergy Pairwise Interaction Net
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_top32_ndcg_reranker_gpu import (
    PairwiseAttentionBlock,
    eval_full_ndcg_hit1,
    lambda_ndcg_loss,
    make_seed42_user_folds,
)


def open_emb(split_dir: Path) -> np.ndarray:
    d = split_dir / "item_embeddings"
    meta = json.loads((d / "data.meta").read_text())
    return np.memmap(d / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))


class DualGatePairBlock(nn.Module):
    """Attention-free pairwise interaction block with separate higher-rank & global gated message passing."""
    def __init__(self, d_model: int = 96, d_edge: int = 12, drop: float = 0.35):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.src_proj = nn.Linear(d_model, d_model)
        self.edge_gate = nn.Sequential(nn.Linear(d_edge, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 2))
        self.edge_msg = nn.Linear(d_edge, d_model, bias=False)
        self.out_proj = nn.Linear(d_model * 2, d_model)
        self.drop = nn.Dropout(drop)

        self.norm2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_model * 4)
        self.ff2 = nn.Linear(d_model * 2, d_model)

    def forward(self, x: torch.Tensor, edge: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, K, D = x.shape
        h = self.norm1(x)
        sv = self.src_proj(h)  # [B, K, D]
        gates = self.edge_gate(edge)  # [B, K, K, 2]
        # Channel 0: global softmax over all valid peers; Channel 1: strictly higher-ranked peers (j < i)
        g0 = gates[..., 0].masked_fill(~mask[:, None, :], -1e4)
        p0 = self.drop(F.softmax(g0.float(), dim=-1).to(x.dtype))

        tri = torch.tril(torch.ones(K, K, dtype=torch.bool, device=x.device), diagonal=-1)
        m_hi = mask[:, None, :] & tri[None, :, :]
        has_hi = m_hi.any(dim=-1, keepdim=True)
        g1 = gates[..., 1].masked_fill(~m_hi, -1e4)
        p1 = self.drop(F.softmax(g1.float(), dim=-1).to(x.dtype)) * has_hi.to(x.dtype)

        em = self.edge_msg(edge)  # [B, K, K, D]
        m0 = torch.matmul(p0, sv) + torch.einsum("bij,bijd->bid", p0, em)
        m1 = torch.matmul(p1, sv) + torch.einsum("bij,bijd->bid", p1, em)
        x = x + self.drop(self.out_proj(torch.cat([m0, m1], dim=-1))) * mask.unsqueeze(-1)

        h2 = self.norm2(x)
        a, b = self.ff1(h2).chunk(2, dim=-1)
        return x + self.drop(self.ff2(F.silu(a) * b)) * mask.unsqueeze(-1)


class TopKPairwiseV2(nn.Module):
    def __init__(self, d_node: int, d_edge: int, arch: str = "pair_tx", d_model: int = 96,
                 n_layers: int = 3, n_heads: int = 4, tabm_k: int = 8, drop: float = 0.35, max_delta: float = 2.0):
        super().__init__()
        self.max_delta = max_delta
        self.tabm_k = tabm_k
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
        else:
            raise ValueError(f"Unknown arch {arch}")
        self.head_norm = nn.LayerNorm(d_model)
        # Zero-initialized TabM-K multi-member residual head!
        self.tabm_fc = nn.Linear(d_model, d_model)
        self.tabm_dr = nn.Parameter(torch.randn(1, 1, tabm_k, d_model) * 0.08)
        self.tabm_ds = nn.Parameter(torch.randn(1, 1, tabm_k, d_model) * 0.08)
        self.tabm_w = nn.Parameter(torch.zeros(1, 1, tabm_k, d_model))

    def forward(self, base_s: torch.Tensor, node_x: torch.Tensor, edge_x: torch.Tensor,
                mask: torch.Tensor, return_members: bool = False) -> torch.Tensor:
        h = self.node_in(node_x) * mask.unsqueeze(-1)
        e = self.edge_norm(edge_x)
        for blk in self.blocks:
            h = blk(h, e, mask)
        hn = self.head_norm(h)
        # TabM-K rank-1 adapter ensemble: [B, K, M_tab, D]
        hk = hn.unsqueeze(2) * (1.0 + self.tabm_dr)
        hk = F.silu(self.tabm_fc(hk)) * (1.0 + self.tabm_ds)
        raw_d = (hk * self.tabm_w).sum(dim=-1)  # [B, K, tabm_k]

        m_f = mask.float().unsqueeze(-1)  # [B, K, 1]
        mean_d = (raw_d * m_f).sum(dim=1, keepdim=True) / m_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        delta = self.max_delta * torch.tanh((raw_d - mean_d) / self.max_delta) * m_f
        sc_k = base_s.unsqueeze(-1) + delta  # [B, K, tabm_k]
        if return_members:
            return sc_k
        return sc_k.mean(dim=-1)


def build_topk_v2(base_s: np.ndarray, extra_x: np.ndarray, f5_cols: np.ndarray,
                  cat_ids: np.ndarray, emb_u8: np.ndarray, emb_idx: np.ndarray,
                  feed_sizes: np.ndarray, targets: np.ndarray | None = None,
                  behav_z: np.ndarray | None = None, K: int = 48):
    n_feeds = len(feed_sizes)
    co = np.r_[0, np.cumsum(feed_sizes, dtype=np.int64)]
    d_ex = extra_x.shape[1]
    d_node = 8 + d_ex  # 5 base + 3 higher-rank duplicate cannibalization + d_ex
    d_edge = 13 if behav_z is not None else 12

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
            p = int(targets[s:e].sum())
            if p > 0:
                idcg_full[f] = float((1.0 / np.log2(np.arange(2, p + 2, dtype=np.float64))).sum())
            top_y[f, :kk] = targets[sel].astype(np.float32)

        # Safe content embeddings (mask emb_idx < 0!)
        ei = emb_idx[sel].astype(np.int64)
        has_e = (ei >= 0)
        em = np.asarray(emb_u8[np.maximum(ei, 0)], dtype=np.float32)
        em /= np.maximum(np.linalg.norm(em, axis=1, keepdims=True), 1e-6)
        em *= has_e[:, None].astype(np.float32)
        cos_m = em @ em.T
        same_c = (cat_ids[sel, None] == cat_ids[None, sel]).astype(np.float32)

        # Higher-rank duplicate cannibalization node features (j < i)
        upper = np.triu(np.ones((kk, kk), dtype=bool), k=1).T
        cos_hi = np.where(upper, cos_m, -2.0)
        max_hi_cos = np.where(np.arange(kk) > 0, np.maximum(cos_hi.max(axis=1), 0.0), 0.0)
        cnt_hi85 = np.where(upper & (cos_m > 0.85), 1.0, 0.0).sum(axis=1) / 4.0
        cos_hi_sc = np.where(upper & (same_c > 0.5), cos_m, -2.0)
        max_hi_sc = np.where(np.arange(kk) > 0, np.maximum(cos_hi_sc.max(axis=1), 0.0), 0.0)

        b_mean = bs.mean(); b_std = max(0.1, float(bs.std()))
        p_sm = np.exp(bs - bs.max()); p_sm /= p_sm.sum()
        rk = np.arange(kk, dtype=np.float32)
        node_arr[f, :kk, 0] = (bs - b_mean) / b_std
        node_arr[f, :kk, 1] = bs - bs[0]
        node_arr[f, :kk, 2] = p_sm
        node_arr[f, :kk, 3] = rk / float(K)
        node_arr[f, :kk, 4] = np.log1p(rk)
        node_arr[f, :kk, 5] = max_hi_cos
        node_arr[f, :kk, 6] = cnt_hi85
        node_arr[f, :kk, 7] = max_hi_sc

        ex = extra_x[sel].astype(np.float32)
        ex_m = ex.mean(axis=0, keepdims=True)
        ex_s = np.maximum(ex.std(axis=0, keepdims=True), 1e-4)
        node_arr[f, :kk, 8:] = np.clip((ex - ex_m) / ex_s, -5.0, 5.0)

        bg = np.clip(bs[:, None] - bs[None, :], -6.0, 6.0)
        f5s = f5_cols[sel].astype(np.float32)
        f5_std = np.maximum(f5s.std(axis=0, keepdims=True), 1e-4)
        f5n = np.clip((f5s - f5s.mean(axis=0, keepdims=True)) / f5_std, -5.0, 5.0)
        rg = (rk[:, None] - rk[None, :]) / float(K)

        E = np.zeros((kk, kk, d_edge), dtype=np.float32)
        E[:, :, 0] = cos_m
        E[:, :, 1] = same_c
        E[:, :, 2] = cos_m * same_c
        E[:, :, 3] = (cos_m > 0.85).astype(np.float32)
        E[:, :, 4] = (cos_m > 0.92).astype(np.float32)
        E[:, :, 5] = bg
        for j in range(5):
            E[:, :, 6 + j] = f5n[:, j:j + 1] - f5n[None, :, j]
        E[:, :, 11] = rg
        if behav_z is not None:
            bz = behav_z[sel].astype(np.float32)
            E[:, :, 12] = bz @ bz.T
        edge_arr[f, :kk, :kk, :] = E.astype(np.float16)

    return {
        "top_idx": top_idx, "top_base": top_base, "top_mask": top_mask,
        "top_y": top_y, "idcg_full": idcg_full, "node": node_arr, "edge": edge_arr,
    }


def _unit_test():
    torch.manual_seed(0)
    B, K, Dn, De = 8, 48, 32, 12
    bs = torch.randn(B, K).sort(dim=1, descending=True).values
    nx = torch.randn(B, K, Dn)
    ex = torch.randn(B, K, K, De)
    mk = torch.ones(B, K, dtype=torch.bool); mk[:, -5:] = False
    y = (torch.rand(B, K) < 0.12).float() * mk.float()
    idcg = torch.ones(B)
    for arch in ("pair_tx", "pair_mlp"):
        m = TopKPairwiseV2(Dn, De, arch=arch, d_model=64, n_layers=2, n_heads=4, tabm_k=8, drop=0.1)
        s0 = m(bs, nx, ex, mk)
        assert (s0 - bs).abs().max().item() < 1e-6, f"Zero-init failed for {arch}"
        sk = m(bs, nx, ex, mk, return_members=True)
        loss = sum(lambda_ndcg_loss(sk[..., j], y, mk, idcg, qsm_w=0.25) for j in range(8)) / 8.0
        loss.backward()
        gn = sum(p.grad.norm().item() for p in m.parameters() if p.grad is not None)
        assert torch.isfinite(loss).item() and gn > 0
        print(f"[UNIT-TEST OK] {arch:8s} zero_init=0.0 loss={loss.item():.4f} grad_norm={gn:.4f} params={sum(p.numel() for p in m.parameters()):,}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit-test", action="store_true")
    ap.add_argument("--arch", choices=("pair_tx", "pair_mlp"), default="pair_tx")
    ap.add_argument("--base-val", type=Path)
    ap.add_argument("--base-test", type=Path)
    ap.add_argument("--extra-val", type=Path, nargs="*", default=[])
    ap.add_argument("--extra-test", type=Path, nargs="*", default=[])
    ap.add_argument("--behav-encoder", type=Path, default=None, help="Optional behav_pure_encoder.pt -> 13th pairwise edge cos_behav(i,j)!")
    ap.add_argument("--nn-dir", type=Path, default=Path("/content/avito/artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("/content/avito/data/competition"))
    ap.add_argument("--f32-dir", type=Path, default=Path("/content/avito/f32"))
    ap.add_argument("--output", type=Path, default=Path("/content/avito/runs/v060/top48_v2"))
    ap.add_argument("--topk", type=int, default=48)
    ap.add_argument("--d-model", type=int, default=96)
    ap.add_argument("--n-layers", type=int, default=3)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--tabm-k", type=int, default=8)
    ap.add_argument("--drop", type=float, default=0.35)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.16)
    ap.add_argument("--qsm-w", type=float, default=0.25)
    ap.add_argument("--stop-metric", choices=("qsm", "last", "ndcg"), default="qsm", help="Smooth val_QSM or fixed-last stopping avoids fold-NDCG optimism!")
    ap.add_argument("--batch-feeds", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    if a.unit_test:
        _unit_test()
        return

    t0 = time.time()
    a.output.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    use_bf16 = (dev.type == "cuda")

    def load_split(split: str, base_p: Path, ex_ps: list[Path]):
        sd = a.nn_dir / split
        base_s = np.load(base_p).astype(np.float32)
        m = np.load(sd / "m.npy").astype(np.int32)
        cat = np.load(sd / "category_id.npy").astype(np.int32)
        ei = np.load(sd / "item_id__embedding_idx.npy").astype(np.int64)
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
        return base_s, ex, f5, cat, emb, ei, m, y

    vb, vex, vf5, vcat, vemb, vei, vm, vy = load_split("val", a.base_val, a.extra_val)
    tb, tex, tf5, tcat, temb, tei, tm, _ = load_split("test", a.base_test, a.extra_test)

    v_bz, t_bz = None, None
    if a.behav_encoder is not None and a.behav_encoder.exists():
        from train_collab_item2vec_gpu import BehavioralContentEncoder
        ck = torch.load(a.behav_encoder, map_location="cpu", weights_only=False)
        b_enc = BehavioralContentEncoder(d_hid=int(ck["d_hid"]), d_out=int(ck["d_out"]), use_id=False).to(dev)
        b_enc.load_state_dict(ck["pure_state"], strict=False)
        b_enc.eval()
        @torch.no_grad()
        def encode_behav_split(emb_mm, ei_arr, cat_arr):
            N = len(ei_arr)
            out = np.zeros((N, int(ck["d_out"])), dtype=np.float16)
            for s in range(0, N, 65536):
                e = min(N, s + 65536)
                eic = ei_arr[s:e]
                ok = (eic >= 0)
                em = np.asarray(emb_mm[np.maximum(eic, 0)], dtype=np.float32) * (1.0 / 127.0)
                em /= np.maximum(np.linalg.norm(em, axis=1, keepdims=True), 1e-6)
                et = torch.from_numpy(em).to(dev)
                ct = torch.from_numpy(cat_arr[s:e].astype(np.int64)).to(dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    z = b_enc.encode_pure(et, ct).float().cpu().numpy()
                z *= ok[:, None].astype(np.float32)
                out[s:e] = z.astype(np.float16)
            return out
        v_bz = encode_behav_split(vemb, vei, vcat)
        t_bz = encode_behav_split(temb, tei, tcat)
        del b_enc
        print(f"[top48-v2:{a.arch}] Encoded 13th pairwise edge cos_behav(i,j): val={v_bz.shape} test={t_bz.shape}", flush=True)

    print(f"[top48-v2:{a.arch}] Building Top-{a.topk} tensors: val={len(vm)} test={len(tm)} d_ex={vex.shape[1]}", flush=True)
    vd = build_topk_v2(vb, vex, vf5, vcat, vemb, vei, vm, vy, behav_z=v_bz, K=a.topk)
    td = build_topk_v2(tb, tex, tf5, tcat, temb, tei, tm, None, behav_z=t_bz, K=a.topk)
    d_node, d_edge = vd["node"].shape[-1], vd["edge"].shape[-1]

    @torch.no_grad()
    def predict(model, d, full_base, fids):
        model.eval()
        out = full_base.copy()
        for s in range(0, len(fids), 256):
            idx = fids[s:s + 256]
            bs_g = torch.from_numpy(d["top_base"][idx]).to(dev)
            nx_g = torch.from_numpy(d["node"][idx]).to(dev)
            ex_g = torch.from_numpy(d["edge"][idx].astype(np.float32)).to(dev)
            mk_g = torch.from_numpy(d["top_mask"][idx]).to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                pr = model(bs_g, nx_g, ex_g, mk_g, return_members=False).float().cpu().numpy()
            for bi, f in enumerate(idx):
                mk = d["top_mask"][f]
                out[d["top_idx"][f, mk]] = pr[bi, mk]
        return out

    def fit_one(tr_i, ev_i, seed):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = TopKPairwiseV2(d_node, d_edge, arch=a.arch, d_model=a.d_model, n_layers=a.n_layers,
                               n_heads=a.n_heads, tabm_k=a.tabm_k, drop=a.drop).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
        ev_mask = np.zeros(len(vm), dtype=bool); ev_mask[ev_i] = True
        best_score, best_st = -1e9, None
        for ep in range(1, a.epochs + 1):
            model.train()
            perm = rng.permutation(tr_i)
            for s in range(0, len(perm), a.batch_feeds):
                idx = perm[s:s + a.batch_feeds]
                bs_g = torch.from_numpy(vd["top_base"][idx]).to(dev)
                nx_g = torch.from_numpy(vd["node"][idx]).to(dev)
                ex_g = torch.from_numpy(vd["edge"][idx].astype(np.float32)).to(dev)
                mk_g = torch.from_numpy(vd["top_mask"][idx]).to(dev)
                yy_g = torch.from_numpy(vd["top_y"][idx]).to(dev)
                id_g = torch.from_numpy(vd["idcg_full"][idx]).to(dev)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    sk = model(bs_g, nx_g, ex_g, mk_g, return_members=True).float()
                    loss = sum(lambda_ndcg_loss(sk[..., j], yy_g, mk_g, id_g, qsm_w=a.qsm_w) for j in range(a.tabm_k)) / float(a.tabm_k)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            if a.stop_metric == "last":
                if ep == a.epochs:
                    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                ev_p = predict(model, vd, vb, ev_i)
                nde, _, qe = eval_full_ndcg_hit1(ev_p, vy, vm, ev_mask)
                cur = -qe if a.stop_metric == "qsm" else nde
                if cur > best_score:
                    best_score = cur
                    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_st)
        return model

    nd0, h10, q0 = eval_full_ndcg_hit1(vb, vy, vm)
    ts_v = np.load(a.nn_dir / "val/timestamp.npy")
    late_m = ts_v >= np.quantile(ts_v, 0.80)
    ndl0, h1l0, ql0 = eval_full_ndcg_hit1(vb, vy, vm, late_m)
    print(f"[top48-v2:{a.arch} BASE] ALL={nd0:.5f} H1={h10:.5f} Q={q0:.5f} | LATE={ndl0:.5f} H1l={h1l0:.5f} Ql={ql0:.5f}", flush=True)

    # 1. Strict Forward Chronological
    tr_f, ev_f = np.flatnonzero(~late_m), np.flatnonzero(late_m)
    fwd_p = np.zeros_like(vb, dtype=np.float64)
    for sd in range(a.n_seeds):
        mf = fit_one(tr_f, ev_f, 700 + sd * 17)
        fwd_p += predict(mf, vd, vb, ev_f) / a.n_seeds
    ndl1, h1l1, ql1 = eval_full_ndcg_hit1(fwd_p.astype(np.float32), vy, vm, late_m)
    print(f"[top48-v2:{a.arch} FWD ] LATE={ndl1:.5f} ({ndl1-ndl0:+.5f}) H1l={h1l1:.5f} ({h1l1-h1l0:+.5f}) Ql={ql1:.5f} ({ql1-ql0:+.5f})", flush=True)

    # 2. 5-fold seed42 OOF + Test
    folds = make_seed42_user_folds(np.load(a.nn_dir / "val/user_id.npy"), np.load(a.nn_dir / "val/feed_id.npy"), 5)
    vco = np.r_[0, np.cumsum(vm, dtype=np.int64)]
    oof_v = vb.copy().astype(np.float64)
    test_p = np.zeros_like(tb, dtype=np.float64)
    all_te = np.arange(len(tm))
    for fl in range(5):
        ti, ei = np.flatnonzero(folds != fl), np.flatnonzero(folds == fl)
        fv = np.zeros_like(vb, dtype=np.float64)
        for sd in range(a.n_seeds):
            mk = fit_one(ti, ei, 900 + fl * 31 + sd * 11)
            fv += predict(mk, vd, vb, ei) / a.n_seeds
            test_p += predict(mk, td, tb, all_te) / (5 * a.n_seeds)
        ev_mask = (folds == fl)
        nd_b, _, _ = eval_full_ndcg_hit1(vb, vy, vm, ev_mask)
        nd_f, _, _ = eval_full_ndcg_hit1(fv.astype(np.float32), vy, vm, ev_mask)
        print(f"  fold {fl}: {nd_b:.5f} -> {nd_f:.5f} ({nd_f-nd_b:+.5f})", flush=True)
        for f in ei:
            s, e = int(vco[f]), int(vco[f + 1])
            oof_v[s:e] = fv[s:e]

    oof_v = oof_v.astype(np.float32); test_p = test_p.astype(np.float32)
    nd1, h11, q1 = eval_full_ndcg_hit1(oof_v, vy, vm)
    print(f"[top48-v2:{a.arch} 5-FOLD] ALL={nd1:.5f} ({nd1-nd0:+.5f}) H1={h11:.5f} ({h11-h10:+.5f}) Q={q1:.5f} ({q1-q0:+.5f}) | {time.time()-t0:.1f}s", flush=True)
    np.save(a.output / "val_oof.npy", oof_v)
    np.save(a.output / "test_pred.npy", test_p)
    np.save(a.output / "val_fwd_late.npy", fwd_p.astype(np.float32))
    (a.output / "summary.json").write_text(json.dumps({
        "arch": a.arch, "topk": a.topk, "base_all": round(nd0, 5), "oof_all": round(nd1, 5),
        "d_all": round(nd1 - nd0, 5), "d_h1": round(h11 - h10, 5), "d_q": round(q1 - q0, 5),
        "d_fwd_late": round(ndl1 - ndl0, 5), "d_fwd_h1": round(h1l1 - h1l0, 5), "d_fwd_ql": round(ql1 - ql0, 5),
    }, indent=2))


if __name__ == "__main__":
    main()
