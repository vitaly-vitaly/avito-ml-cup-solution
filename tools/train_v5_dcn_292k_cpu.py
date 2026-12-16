"""CPU-Trained Deep Cross Network v2 + SwiGLU Listwise Tabular Ranker (DCNv2_292k_v5) on ALL 292,754 Randomized Feeds!

A genuinely distinct paradigm from BOTH Transformers (MuonTabR/MegaV2/DeepInt) AND GBDTs (LightGBM/XGBoost/CatBoost):
  - Operates on the full ~299-feature clean causal tabular representation (X170 + g16 + ctx21 + covis3 + gk26 + COEC12 + hdiv8)
    which MuonTabR never saw all together!
  - Uses Categorical embedding (category_id) + Periodic/Linear numeric projection + 3-layer Low-Rank CrossNet (DCNv2)
    + 2-layer SwiGLU ResNet + Feed-Level Context Gating (within-feed mean/max pooling injected into every candidate!)
  - Trained with Exact Equal-Feed Listwise Softmax Cross-Entropy (QSM) + Cosine LR + EMA on 32 AVX2 CPU cores!
  - Optional --resid-base mode: trains as a zero-init residual on top of MT18+MR3+DIR2!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import equal_feed_listwise_loss, plan_bucket_batches
from tools.train_v5_standalone_292k_cpu import BASE, GK, NN, assemble_matrix


class DCNv2CrossLayer(nn.Module):
    def __init__(self, d: int, rank: int = 48, dropout: float = 0.1):
        super().__init__()
        self.u = nn.Linear(d, rank, bias=False)
        self.v = nn.Linear(rank, d, bias=True)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x0: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.drop(x0 * self.v(self.u(x))))


class SwiGLUBlock(nn.Module):
    def __init__(self, d: int, mult: int = 2, dropout: float = 0.1):
        super().__init__()
        h = d * mult
        self.norm = nn.LayerNorm(d)
        self.w12 = nn.Linear(d, 2 * h)
        self.w3 = nn.Linear(h, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(self.norm(x)).chunk(2, dim=-1)
        return x + self.drop(self.w3(F.silu(a) * b))


class FeedContextDCNv2Ranker(nn.Module):
    def __init__(self, n_num: int, d: int = 256, n_cross: int = 3, dropout: float = 0.12, zero_init_head: bool = False):
        super().__init__()
        self.cat_emb = nn.Embedding(128, 24)
        self.in_proj = nn.Sequential(nn.Linear(n_num + 24, d), nn.LayerNorm(d), nn.GELU())
        self.cross = nn.ModuleList([DCNv2CrossLayer(d, rank=48, dropout=dropout) for _ in range(n_cross)])
        # Lightweight O(B*M*d) feed-level context pooling (mean + max across feed!) -> true slate awareness on CPU!
        self.slate_gate = nn.Sequential(nn.Linear(3 * d, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout))
        self.res1 = SwiGLUBlock(d, mult=2, dropout=dropout)
        self.res2 = SwiGLUBlock(d, mult=2, dropout=dropout)
        self.out_norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)
        if zero_init_head:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, x_num: torch.Tensor, cat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x0 = self.in_proj(torch.cat([x_num, self.cat_emb(cat.clamp(0, 127))], dim=-1))
        xc = x0
        for layer in self.cross:
            xc = layer(x0, xc)
        # Feed-level mean & max context pooling (masked!)
        w = mask.float().unsqueeze(-1)
        cnt = w.sum(dim=1, keepdim=True).clamp_min(1.0)
        f_mean = (xc * w).sum(dim=1, keepdim=True) / cnt
        f_max = xc.masked_fill(~mask.unsqueeze(-1), -1e4).max(dim=1, keepdim=True).values
        ctx = self.slate_gate(torch.cat([xc, xc - f_mean, xc - f_max], dim=-1))
        h = self.res2(self.res1(xc + ctx))
        return self.head(self.out_norm(h)).squeeze(-1)


def standardize_inplace(X_tr: np.ndarray, X_v: np.ndarray, X_t: np.ndarray, cat_idx: int):
    """Clip heavy tails & z-normalize numeric columns using train_292k statistics (leaves cat_idx intact)."""
    n_cols = X_tr.shape[1]
    # Subsample 2M rows for fast exact stats
    sub = X_tr[::13]
    mu = np.zeros(n_cols, dtype=np.float32)
    sd = np.ones(n_cols, dtype=np.float32)
    for j in range(n_cols):
        if j == cat_idx:
            continue
        col = sub[:, j].astype(np.float64)
        m = float(np.mean(col))
        s = float(np.std(col))
        mu[j] = m
        sd[j] = s if s > 1e-5 else 1.0
    for arr in (X_tr, X_v, X_t):
        for s in range(0, len(arr), 2_000_000):
            e = min(s + 2_000_000, len(arr))
            cat_save = arr[s:e, cat_idx].copy()
            arr[s:e] -= mu
            arr[s:e] /= sd
            np.clip(arr[s:e], -6.0, 6.0, out=arr[s:e])
            arr[s:e, cat_idx] = cat_save


@torch.inference_mode()
def predict_all(model: nn.Module, X: np.ndarray, m: np.ndarray, cat_idx: int, num_mask: np.ndarray, base: np.ndarray | None = None) -> np.ndarray:
    model.eval()
    co = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    batches = plan_bucket_batches(m.astype(np.int64), np.arange(len(m), dtype=np.int64), 16384, 256, shuffle=False)
    out = np.zeros(len(X), dtype=np.float32)
    for bf in batches:
        sz = m[bf]
        W = int(sz.max())
        B = len(bf)
        xn = np.zeros((B, W, int(num_mask.sum())), dtype=np.float32)
        ct = np.zeros((B, W), dtype=np.int64)
        mk = np.zeros((B, W), dtype=bool)
        for ri, f in enumerate(bf):
            k = int(m[f])
            o = int(co[f])
            sl = X[o : o + k]
            xn[ri, :k] = sl[:, num_mask]
            ct[ri, :k] = sl[:, cat_idx].astype(np.int64)
            mk[ri, :k] = True
        sc = model(torch.from_numpy(xn), torch.from_numpy(ct), torch.from_numpy(mk)).numpy()
        for ri, f in enumerate(bf):
            k = int(m[f])
            o = int(co[f])
            out[o : o + k] = sc[ri, :k]
    if base is not None:
        out = out + base.astype(np.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20269)
    ap.add_argument("--resid-dir", type=Path, default=None, help="If set, train residual on MT18+MR3+DIR2 base!")
    ap.add_argument("--out", type=Path, default=BASE / "standalone_v5")
    ap.add_argument("--tag", default="S5_DCNv2_QSM")
    a = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)

    feeds_all = np.load(GK / "feeds_292k.npy").astype(np.int64)
    m_full = np.load(NN / "train/m.npy")
    co_full = np.r_[0, np.cumsum(m_full, dtype=np.int64)]
    rows_all = np.concatenate([np.arange(co_full[f], co_full[f + 1], dtype=np.int64) for f in feeds_all])

    X_v = np.load(BASE / "val_X299.npy").copy()
    X_t = np.load(BASE / "test_X299.npy").copy()
    X_tr, m_tr, _ = assemble_matrix("train_292k", feeds_all, rows_all)
    y_tr = np.load(BASE / "train_292k_y.npy").astype(np.float32)
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.float32)
    m_t = np.load(NN / "test/m.npy").astype(np.int32)
    _, _, late_v = val_splits()

    base_tr = base_v = None
    if a.resid_dir is not None:
        from tools.train_v5_resid_muon_292k_cpu import build_neural_meta
        specs = [
            ("MT18", 0.48, a.resid_dir / "train_292k_MT18.npy", Path("/data/avito_v045/MT18_edge_g16_pfdclean_s972/val_scores.npy"), Path("/data/avito_v045/MT18_edge_g16_pfdclean_s972/test_scores.npy")),
            ("MR3",  0.28, a.resid_dir / "train_292k_MR3.npy",  Path("/data/avito_v044/MR3_MegaV2_d384/val_scores.npy"),              Path("/data/avito_v044/MR3_MegaV2_d384/test_scores.npy")),
            ("DIR2", 0.24, a.resid_dir / "train_292k_DIR2.npy", Path("/data/avito_v044/DIR2_DeepInt_G16/val_scores.npy"),             Path("/data/avito_v044/DIR2_DeepInt_G16/test_scores.npy")),
        ]
        tr_l, v_l, t_l = [], [], []
        for nm, w, ptr, pv, pt in specs:
            if ptr.exists():
                tr_l.append((nm, w, np.load(ptr)))
                v_l.append((nm, w, np.load(pv)))
                t_l.append((nm, w, np.load(pt)))
        s_tr, M_tr = build_neural_meta(tr_l, m_tr, X_tr[:, 169].astype(np.int32))
        s_v, M_v = build_neural_meta(v_l, m_v, X_v[:, 169].astype(np.int32))
        s_t, M_t = build_neural_meta(t_l, m_t, X_t[:, 169].astype(np.int32))
        base_tr = (s_tr * 1.15).astype(np.float32)
        base_v = (s_v * 1.15).astype(np.float32)
        X_tr = np.hstack([X_tr, M_tr])
        X_v = np.hstack([X_v, M_v])
        X_t = np.hstack([X_t, M_t])
        del M_tr, M_v, M_t

    cat_idx = 169
    standardize_inplace(X_tr, X_v, X_t, cat_idx)
    num_mask = np.ones(X_tr.shape[1], dtype=bool)
    num_mask[cat_idx] = False
    n_num = int(num_mask.sum())

    model = FeedContextDCNv2Ranker(n_num=n_num, d=a.d, n_cross=3, dropout=0.12, zero_init_head=(base_tr is not None))
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[{a.tag}] params={n_par:,} | n_num={n_num} | feeds={len(m_tr):,} | resid={base_tr is not None}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.02)
    co_tr = np.r_[0, np.cumsum(m_tr[:-1], dtype=np.int64)]
    all_f = np.arange(len(m_tr), dtype=np.int64)
    steps_per_ep = len(plan_bucket_batches(m_tr.astype(np.int64), all_f, 16384, 256, shuffle=False))
    total_steps = steps_per_ep * a.epochs
    warmup = 150
    step = 0
    ema_state = None
    ema_decay = 0.995

    for ep in range(a.epochs):
        t_ep = time.time()
        batches = plan_bucket_batches(m_tr.astype(np.int64), all_f, 16384, 256, shuffle=True, rng=rng)
        model.train()
        l_acc = 0.0
        for bi, bf in enumerate(batches):
            w_fac = min(1.0, (step + 1) / warmup)
            c_fac = 0.5 * (1.0 + math.cos(math.pi * min(step, total_steps) / total_steps))
            lr_now = a.lr * w_fac * c_fac
            for g in opt.param_groups:
                g["lr"] = lr_now

            sz = m_tr[bf]
            W = int(sz.max())
            B = len(bf)
            xn = np.zeros((B, W, n_num), dtype=np.float32)
            ct = np.zeros((B, W), dtype=np.int64)
            yt = np.zeros((B, W), dtype=np.float32)
            mk = np.zeros((B, W), dtype=bool)
            bt = np.zeros((B, W), dtype=np.float32) if base_tr is not None else None
            for ri, f in enumerate(bf):
                k = int(m_tr[f])
                o = int(co_tr[f])
                sl = X_tr[o : o + k]
                xn[ri, :k] = sl[:, num_mask]
                ct[ri, :k] = sl[:, cat_idx].astype(np.int64)
                yt[ri, :k] = y_tr[o : o + k]
                mk[ri, :k] = True
                if bt is not None:
                    bt[ri, :k] = base_tr[o : o + k]

            sc = model(torch.from_numpy(xn), torch.from_numpy(ct), torch.from_numpy(mk))
            if bt is not None:
                sc = sc + torch.from_numpy(bt)
            loss = equal_feed_listwise_loss(sc, torch.from_numpy(yt), torch.from_numpy(mk), max_feeds=256)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            l_acc += float(loss.detach())

            if ep >= 2:
                if ema_state is None:
                    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    for k, v in model.state_dict().items():
                        ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
            step += 1

        vp = predict_all(model, X_v, m_v, cat_idx, num_mask, base=None)
        vc_eval = vp + (base_v if base_v is not None else 0.0)
        nd = ndcg_by_group(y_v, vc_eval, m_v, (None,))["ndcg"]
        qa = qsm_loss_np(vc_eval, y_v, m_v, m_v > 0)
        ql = qsm_loss_np(vc_eval, y_v, m_v, late_v)
        print(
            f"  ep {ep+1}/{a.epochs} ({(time.time()-t_ep)/60:.1f}m) loss={l_acc/len(batches):.4f} | "
            f"val={nd.mean():.6f} late={nd[late_v].mean():.5f} m<=30={nd[m_v<=30].mean():.5f} | QSM={qa:.5f} late={ql:.5f}",
            flush=True,
        )

    if ema_state is not None:
        model.load_state_dict(ema_state)
    vp = predict_all(model, X_v, m_v, cat_idx, num_mask, base=None)
    tp = predict_all(model, X_t, m_t, cat_idx, num_mask, base=None)
    vc_eval = vp + (base_v if base_v is not None else 0.0)
    nd = ndcg_by_group(y_v, vc_eval, m_v, (None,))["ndcg"]
    qa = qsm_loss_np(vc_eval, y_v, m_v, m_v > 0)
    ql = qsm_loss_np(vc_eval, y_v, m_v, late_v)
    print(f"  [EMA FINAL {a.tag}] val={nd.mean():.6f} late={nd[late_v].mean():.5f} | QSM={qa:.5f} late={ql:.5f} | par={100*tp.std()/vp.std():.1f}%", flush=True)
    np.save(a.out / f"val_{a.tag}.npy", vp.astype(np.float32))
    np.save(a.out / f"test_{a.tag}.npy", tp.astype(np.float32))
    torch.save({"state": model.state_dict(), "args": vars(a)}, a.out / f"{a.tag}.pt")
    print(f"[{a.tag}] SAVED in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
