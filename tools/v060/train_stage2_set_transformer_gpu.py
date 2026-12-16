#!/usr/bin/env python3
"""GPU Stage-2 Full-Feed Edge-Biased Set-Transformer + TabM-8 Meta-Ranker (QSM + ApproxNDCG Hybrid).

Models full-feed M x M pairwise candidate interactions in Stage-2 (something pointwise LightGBM/CatBoost
cannot express!):
  - Pairwise M x M edge features: cos_content(i,j), same_cat, same_f2, same_f3, base_gap(i,j), f5_gap(i,j)
  - Node features: base score (within-feed z, gap to #1, softmax prob), arbitrary extra feature matrices
    (e.g. ProdCoFeedSVD-128, SuperSVD-192, Twin-User CF-12, Found12, Behav12, LG33, SEM17, sub-model scores!)
  - Zero-initialized residual output: s_final = base + max_delta * tanh(delta / max_delta)
  - Strict anti-overfit gates: Forward Chronological (fit+tune -> late) + 5-fold seed42 user-grouped OOF!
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


class FullFeedPairBlock(nn.Module):
    def __init__(self, d_model: int = 128, n_heads: int = 4, d_edge: int = 6, drop: float = 0.25):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.edge_bias = nn.Sequential(nn.Linear(d_edge, n_heads * 2), nn.SiLU(), nn.Linear(n_heads * 2, n_heads))
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(drop)

        self.norm2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_model * 4)
        self.ff2 = nn.Linear(d_model * 2, d_model)

    def forward(self, x: torch.Tensor, edge: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, M, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, M, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, M, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, M, self.n_heads, self.d_head).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        attn = attn + self.edge_bias(edge).permute(0, 3, 1, 2)
        attn = attn.masked_fill(~mask[:, None, None, :], -1e4)
        p = self.drop(F.softmax(attn.float(), dim=-1).to(x.dtype))
        out = torch.matmul(p, v).transpose(1, 2).contiguous().view(B, M, D)
        x = x + self.drop(self.proj(out)) * mask.unsqueeze(-1)

        h2 = self.norm2(x)
        a, b = self.ff1(h2).chunk(2, dim=-1)
        return x + self.drop(self.ff2(F.silu(a) * b)) * mask.unsqueeze(-1)


class Stage2SetTransformer(nn.Module):
    def __init__(self, d_node: int, d_edge: int = 6, d_model: int = 128, n_layers: int = 2,
                 n_heads: int = 4, tabm_k: int = 8, drop: float = 0.28, max_delta: float = 1.5):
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
        self.blocks = nn.ModuleList([FullFeedPairBlock(d_model, n_heads, d_edge, drop=drop) for _ in range(n_layers)])
        self.head_norm = nn.LayerNorm(d_model)
        # TabM-K multi-member residual head (zero-initialized!)
        self.tabm_fc = nn.Linear(d_model, d_model)
        self.tabm_dr = nn.Parameter(torch.randn(1, 1, tabm_k, d_model) * 0.10)
        self.tabm_ds = nn.Parameter(torch.randn(1, 1, tabm_k, d_model) * 0.10)
        self.tabm_out = nn.Parameter(torch.zeros(1, 1, tabm_k, d_model))
        self.wide = nn.Linear(d_node, 1, bias=False)
        nn.init.zeros_(self.wide.weight)

    def forward(self, base_s: torch.Tensor, node_x: torch.Tensor, edge_x: torch.Tensor,
                mask: torch.Tensor, return_members: bool = False) -> torch.Tensor:
        m_f = mask.to(node_x.dtype)
        h = self.node_in(node_x) * m_f.unsqueeze(-1)
        e = self.edge_norm(edge_x)
        for blk in self.blocks:
            h = blk(h, e, mask)
        hn = self.head_norm(h.float())
        z = F.gelu(self.tabm_fc(hn.unsqueeze(-2) * (1.0 + self.tabm_dr))) * (1.0 + self.tabm_ds)
        raw_d = (z * self.tabm_out).sum(-1) + self.wide(node_x.float())  # [B, M, K]
        # Zero-mean per feed per member
        cnt = mask.float().sum(dim=1, keepdim=True).clamp_min(1.0).unsqueeze(-1)
        mu = (raw_d * mask.float().unsqueeze(-1)).sum(dim=1, keepdim=True) / cnt
        delta = self.max_delta * torch.tanh((raw_d - mu) / self.max_delta) * mask.float().unsqueeze(-1)
        out = base_s.float().unsqueeze(-1) + delta
        return out if return_members else out.mean(dim=-1)


def hybrid_qsm_ndcg_loss(scores_k: torch.Tensor, y: torch.Tensor, mask: torch.Tensor,
                         ndcg_w: float = 0.25) -> torch.Tensor:
    """Combined exact QSM + differentiable ApproxNDCG over K TabM members."""
    B, M, K = scores_k.shape
    yf = y.float() * mask.float()
    pos_cnt = yf.sum(dim=1, keepdim=True)
    has_p = (pos_cnt.squeeze(1) > 0)
    if not has_p.any():
        return scores_k.sum() * 0.0
    sk = scores_k[has_p]; yf = yf[has_p]; mk = mask[has_p]; yp = yf / pos_cnt[has_p].clamp_min(1.0)
    # QSM
    lp = F.log_softmax(sk.masked_fill(~mk.unsqueeze(-1), -1e4), dim=1)
    l_qsm = -(yp.unsqueeze(-1) * lp).sum(dim=1).mean()
    if ndcg_w <= 0.0:
        return l_qsm
    # ApproxNDCG on top-48 candidates (fast & exact where NDCG lives!)
    m_mean = sk.mean(dim=-1).detach().masked_fill(~mk, -1e9)
    kk = min(48, M)
    top_i = torch.topk(m_mean, k=kk, dim=1).indices
    mk_t = torch.gather(mk, 1, top_i)
    y_t = torch.gather(yf, 1, top_i)
    # Full-feed IDCG
    y_sorted = torch.sort(yf, dim=1, descending=True).values
    disc = 1.0 / torch.log2(torch.arange(2, M + 2, device=sk.device, dtype=torch.float32))
    idcg = (y_sorted * disc.unsqueeze(0)).sum(dim=1).clamp_min(1e-6)
    valid_j = mk_t.unsqueeze(1) & (~torch.eye(kk, device=sk.device, dtype=torch.bool).unsqueeze(0))
    l_nd = 0.0
    for k in range(K):
        st = torch.gather(sk[..., k], 1, top_i)
        diff = st.unsqueeze(1) - st.unsqueeze(2)
        sr = 1.0 + (torch.sigmoid(diff) * valid_j.float()).sum(dim=-1)
        sdcg = (y_t / torch.log2(sr + 1.0)).sum(dim=-1)
        l_nd = l_nd + (1.0 - sdcg / idcg).mean() / float(K)
    return (1.0 - ndcg_w) * l_qsm + ndcg_w * l_nd


def _unit_test():
    torch.manual_seed(0)
    B, M, Dn, De = 8, 40, 20, 6
    m = Stage2SetTransformer(Dn, De, d_model=64, n_layers=2, n_heads=4, tabm_k=4)
    bs = torch.randn(B, M); nx = torch.randn(B, M, Dn); ex = torch.randn(B, M, M, De)
    mk = torch.ones(B, M, dtype=torch.bool); mk[:, -5:] = False
    y = torch.zeros(B, M); y[:, 1] = 1.0; y[:, 9] = 1.0
    s0 = m(bs, nx, ex, mk, return_members=True)
    assert torch.allclose(s0.mean(-1), bs, atol=1e-6), "Zero-init residual failed!"
    loss = hybrid_qsm_ndcg_loss(s0, y, mk, ndcg_w=0.30)
    loss.backward()
    gn = sum(p.grad.norm().item() for p in m.parameters() if p.grad is not None)
    assert torch.isfinite(loss).item() and gn > 0
    print(f"[UNIT-TEST OK] Stage2SetTransformer zero_init=0.0 loss={loss.item():.4f} gn={gn:.3f}")


def eval_metrics(scores: np.ndarray, targets: np.ndarray, m: np.ndarray, feed_mask=None):
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    nd, h1, q, n = 0.0, 0.0, 0.0, 0
    for f in range(len(m)):
        if feed_mask is not None and not feed_mask[f]:
            continue
        s, e = int(co[f]), int(co[f + 1])
        y = targets[s:e]; p = int(y.sum())
        if p == 0: continue
        sc = scores[s:e].astype(np.float64)
        oi = np.argsort(-sc, kind="mergesort")
        yo = y[oi]
        nd += float((yo / np.log2(np.arange(2, len(y) + 2))).sum()) / float((1.0 / np.log2(np.arange(2, p + 2))).sum())
        h1 += float(yo[0] > 0)
        sm = sc - sc.max()
        q += float(-((y / p) * (sm - np.log(np.exp(sm).sum()))).sum())
        n += 1
    return nd / max(1, n), h1 / max(1, n), q / max(1, n)


def make_seed42_folds(uid, fid, n_folds=5):
    u_uniq = np.unique(uid[uid > 0])
    perm = np.random.default_rng(42).permutation(len(u_uniq))
    umap = {int(u): int(perm[i] % n_folds) for i, u in enumerate(u_uniq)}
    return np.array([umap[int(uid[i])] if uid[i] > 0 else int((int(fid[i]) * 2654435761) % n_folds) for i in range(len(uid))], dtype=np.int32)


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
    ap.add_argument("--output", type=Path, default=Path("/content/avito/runs/v060/s2_set_tx"))
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--tabm-k", type=int, default=8)
    ap.add_argument("--drop", type=float, default=0.30)
    ap.add_argument("--ndcg-w", type=float, default=0.25)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--wd", type=float, default=0.10)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    if a.unit_test:
        _unit_test()
        return

    t0 = time.time()
    a.output.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)

    def load_sp(sp: str, base_p: Path, ex_ps: list[Path]):
        base = np.load(base_p).astype(np.float32)
        m = np.load(a.nn_dir / sp / "m.npy").astype(np.int32)
        co = np.r_[0, np.cumsum(m, dtype=np.int64)]
        cat = np.load(a.nn_dir / sp / "category_id.npy").astype(np.int32)
        eidx = np.load(a.nn_dir / sp / "item_id__embedding_idx.npy").astype(np.int64)
        meta = json.loads((a.data_dir / sp / "item_embeddings/data.meta").read_text())
        emb_mm = np.memmap(a.data_dir / sp / "item_embeddings/data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))
        emb = np.asarray(emb_mm[eidx], dtype=np.float32)
        emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-6)
        f2 = np.load(a.f32_dir / f"{sp}_f2.npy").astype(np.float32)
        f3 = np.load(a.f32_dir / f"{sp}_f3.npy").astype(np.float32)
        f5 = np.load(a.f32_dir / f"{sp}_f5.npy").astype(np.float32)
        parts = [np.load(a.f32_dir / f"{sp}_f{k}.npy").astype(np.float32)[:, None] for k in (1, 2, 3, 4, 5)]
        for p in ex_ps:
            arr = np.load(p).astype(np.float32)
            parts.append(arr[:, None] if arr.ndim == 1 else arr)
        raw_x = np.nan_to_num(np.hstack(parts), nan=0.0, posinf=0.0, neginf=0.0)
        # Pre-compute within-feed z-scored node features + 4 base summary cols
        node = np.zeros((len(base), 4 + raw_x.shape[1]), dtype=np.float32)
        for f in range(len(m)):
            s, e = int(co[f]), int(co[f + 1])
            if s == e: continue
            bf = base[s:e]
            bm = bf - bf.max()
            pf = np.exp(bm); pf /= pf.sum()
            node[s:e, 0] = (bf - bf.mean()) / max(0.1, float(bf.std()))
            node[s:e, 1] = bf - bf.max()
            node[s:e, 2] = pf
            node[s:e, 3] = math.log1p(e - s)
            rx = raw_x[s:e]
            node[s:e, 4:] = np.clip((rx - rx.mean(0, keepdims=True)) / np.maximum(rx.std(0, keepdims=True), 1e-4), -5.0, 5.0)
        y = np.load(a.nn_dir / sp / "target.npy").astype(np.float32) if sp == "val" else None
        return dict(base=base, node=node, emb=emb.astype(np.float16), cat=cat, f2=f2, f3=f3, f5=f5, m=m, co=co, y=y)

    vd = load_sp("val", a.base_val, a.extra_val)
    td = load_sp("test", a.base_test, a.extra_test)
    d_node = vd["node"].shape[1]

    def gather_batch(d, fids):
        ms = d["m"][fids]
        M = int(ms.max())
        B = len(fids)
        bs = np.zeros((B, M), dtype=np.float32)
        nx = np.zeros((B, M, d_node), dtype=np.float32)
        em = np.zeros((B, M, 128), dtype=np.float32)
        ca = np.zeros((B, M), dtype=np.int32)
        f2 = np.zeros((B, M), dtype=np.float32)
        f3 = np.zeros((B, M), dtype=np.float32)
        f5 = np.zeros((B, M), dtype=np.float32)
        mk = np.zeros((B, M), dtype=np.bool_)
        yy = np.zeros((B, M), dtype=np.float32)
        for bi, f in enumerate(fids):
            s, e = int(d["co"][f]), int(d["co"][f + 1])
            L = e - s
            bs[bi, :L] = d["base"][s:e]
            nx[bi, :L] = d["node"][s:e]
            em[bi, :L] = d["emb"][s:e].astype(np.float32)
            ca[bi, :L] = d["cat"][s:e]
            f2[bi, :L] = d["f2"][s:e]
            f3[bi, :L] = d["f3"][s:e]
            f5[bi, :L] = d["f5"][s:e]
            mk[bi, :L] = True
            if d["y"] is not None:
                yy[bi, :L] = d["y"][s:e]
        bs_g = torch.from_numpy(bs).to(dev)
        nx_g = torch.from_numpy(nx).to(dev)
        em_g = torch.from_numpy(em).to(dev)
        ca_g = torch.from_numpy(ca).to(dev)
        f2_g = torch.from_numpy(f2).to(dev)
        f3_g = torch.from_numpy(f3).to(dev)
        f5_g = torch.from_numpy(f5).to(dev)
        mk_g = torch.from_numpy(mk).to(dev)
        yy_g = torch.from_numpy(yy).to(dev)
        # Build [B, M, M, 6] edge tensor directly on GPU (instant!)
        with torch.no_grad():
            cos_m = torch.bmm(em_g, em_g.transpose(1, 2))
            sc = (ca_g[:, :, None] == ca_g[:, None, :]).float()
            sf2 = ((f2_g[:, :, None] - f2_g[:, None, :]).abs() < 1e-5).float() * sc
            sf3 = ((f3_g[:, :, None] - f3_g[:, None, :]).abs() < 1e-5).float() * sc
            bg = (bs_g[:, :, None] - bs_g[:, None, :]).clamp(-5.0, 5.0)
            f5g = (f5_g[:, :, None] - f5_g[:, None, :]).clamp(-1.0, 1.0)
            edge_g = torch.stack([cos_m, sc, sf2, sf3, bg, f5g], dim=-1)
        return bs_g, nx_g, edge_g, mk_g, yy_g

    def bucket_batches(m_arr, fids, max_cand=8192, rng=None):
        fids = np.asarray(fids, dtype=np.int64)
        ord_i = np.argsort(m_arr[fids])
        fids = fids[ord_i]
        batches, cur, cm = [], [], 0
        for f in fids:
            mf = int(m_arr[f])
            if cur and (len(cur) + 1) * max(cm, mf) > max_cand:
                batches.append(np.array(cur, dtype=np.int64))
                cur, cm = [f], mf
            else:
                cur.append(f); cm = max(cm, mf)
        if cur:
            batches.append(np.array(cur, dtype=np.int64))
        if rng is not None:
            rng.shuffle(batches)
        return batches

    @torch.no_grad()
    def predict_feeds(model, d, fids):
        model.eval()
        out = d["base"].copy()
        for bf in bucket_batches(d["m"], fids, max_cand=12288):
            bs_g, nx_g, ex_g, mk_g, _ = gather_batch(d, bf)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                pr = model(bs_g, nx_g, ex_g, mk_g, return_members=False)
            pr_np = pr.float().cpu().numpy()
            for bi, f in enumerate(bf):
                s, e = int(d["co"][f]), int(d["co"][f + 1])
                out[s:e] = pr_np[bi, :e - s]
        return out

    def fit_one(tr_i, ev_i, seed):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = Stage2SetTransformer(d_node, 6, a.d_model, a.n_layers, 4, a.tabm_k, a.drop).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
        best_q, best_st = 999.0, None
        ev_mask = np.zeros(len(vd["m"]), dtype=bool); ev_mask[ev_i] = True
        for ep in range(1, a.epochs + 1):
            model.train()
            for bf in bucket_batches(vd["m"], tr_i, max_cand=8192, rng=rng):
                bs_g, nx_g, ex_g, mk_g, yy_g = gather_batch(vd, bf)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    sk = model(bs_g, nx_g, ex_g, mk_g, return_members=True)
                    loss = hybrid_qsm_ndcg_loss(sk, yy_g, mk_g, ndcg_w=a.ndcg_w)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            ev_p = predict_feeds(model, vd, ev_i)
            _, _, qe = eval_metrics(ev_p, vd["y"], vd["m"], ev_mask)
            if qe < best_q:
                best_q = qe
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_st)
        return model

    nd0, h10, q0 = eval_metrics(vd["base"], vd["y"], vd["m"])
    ts_v = np.load(a.nn_dir / "val/timestamp.npy")
    late_m = ts_v >= np.quantile(ts_v, 0.80)
    ndl0, h1l0, ql0 = eval_metrics(vd["base"], vd["y"], vd["m"], late_m)
    print(f"[s2-set-tx BASE] d_node={d_node} | ALL={nd0:.5f} H1={h10:.5f} Q={q0:.5f} | LATE={ndl0:.5f} Ql={ql0:.5f}", flush=True)

    # 1. Strict Forward Chronological check
    tr_f, ev_f = np.flatnonzero(~late_m), np.flatnonzero(late_m)
    fwd_p = np.zeros_like(vd["base"], dtype=np.float64)
    for sd in range(a.n_seeds):
        mf = fit_one(tr_f, ev_f, 700 + sd * 17)
        fwd_p += predict_feeds(mf, vd, ev_f) / a.n_seeds
    ndl1, h1l1, ql1 = eval_metrics(fwd_p.astype(np.float32), vd["y"], vd["m"], late_m)
    print(f"[s2-set-tx FWD ] LATE={ndl1:.5f} ({ndl1-ndl0:+.5f}) H1l={h1l1:.5f} ({h1l1-h1l0:+.5f}) Ql={ql1:.5f} ({ql1-ql0:+.5f})", flush=True)

    # 2. 5-fold seed42 OOF + Test
    folds = make_seed42_folds(np.load(a.nn_dir / "val/user_id.npy"), np.load(a.nn_dir / "val/feed_id.npy"), 5)
    oof_v = vd["base"].copy().astype(np.float64)
    test_p = np.zeros_like(td["base"], dtype=np.float64)
    all_te = np.arange(len(td["m"]))
    for fl in range(5):
        ti, ei = np.flatnonzero(folds != fl), np.flatnonzero(folds == fl)
        fv = np.zeros_like(vd["base"], dtype=np.float64)
        for sd in range(a.n_seeds):
            mk = fit_one(ti, ei, 900 + fl * 31 + sd * 11)
            fv += predict_feeds(mk, vd, ei) / a.n_seeds
            test_p += predict_feeds(mk, td, all_te) / (5 * a.n_seeds)
        for f in ei:
            s, e = int(vd["co"][f]), int(vd["co"][f + 1])
            oof_v[s:e] = fv[s:e]
    oof_v = oof_v.astype(np.float32); test_p = test_p.astype(np.float32)
    nd1, h11, q1 = eval_metrics(oof_v, vd["y"], vd["m"])
    print(f"[s2-set-tx OOF ] ALL={nd1:.5f} ({nd1-nd0:+.5f}) H1={h11:.5f} ({h11-h10:+.5f}) Q={q1:.5f} ({q1-q0:+.5f}) | {time.time()-t0:.1f}s", flush=True)
    np.save(a.output / "val_oof.npy", oof_v)
    np.save(a.output / "test_pred.npy", test_p)
    np.save(a.output / "val_fwd_late.npy", fwd_p.astype(np.float32))


if __name__ == "__main__":
    main()
