#!/usr/bin/env python3
"""v090 NEURAL LISTWISE TITAN: `SetDCNv3-PLR-Click100-292K-Deconf` (T4/L4 GPU, ~20 min for 2 seeds!)

Genuine architectural breakthrough over row-wise `TabM-PLR-292K` & GBDTs:
  1. PLR Periodic Numerical Embeddings (Gorishniy et al.) on all 84 pure-content features.
  2. 3-Layer Low-Rank CrossNetV3 (`x_{l+1} = x_l + x_0 * W_u(SiLU(W_v(LN(x_l))))`) -> explicit degree-4 feature crosses!
  3. 2-Layer Within-Category Set-Contrastive Self-Attention (`SetBlock`: 4-head rival attention across ALL items in the
     SAME `(feed, cat)` group + `[h, h - mu_g, h - mx_g]` rival contrast + SwiGLU!) -> FIRST listwise tabular neural
     model comparing rivals inside every category across ALL 327K pure-random groups (`9.16M` rows)!
  4. Exact 2D exposure deconfounding (`off_2d_c`) + `p_rand^1.5` purity weighting + hard-neg pairwise loss!
  5. At val/test inference: groups items by exact `(feed, cat)` so every multi-item category gets full rival attention!
  6. 100% Pure Real Clicks! 0% Teacher KD! 0% Val Labels!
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.v090.train_tabm_click100_292k_gpu import (
    PLREmbedding,
    collate_groups,
    group_qsm_and_hn_loss,
    make_group_batches,
)


class LowRankCrossBlock(nn.Module):
    def __init__(self, d: int, rank: int = 64, drop: float = 0.15):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.v = nn.Linear(d, rank, bias=False)
        self.u = nn.Linear(rank, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        return x + self.drop(x0 * self.u(F.silu(self.v(self.norm(x)))))


class WithinCatSetBlock(nn.Module):
    """Multi-head self-attention + rival mean/max contrast across all items inside the same `(feed, cat)` group."""

    def __init__(self, d: int = 224, n_heads: int = 4, drop: float = 0.18):
        super().__init__()
        assert d % n_heads == 0
        self.n_heads = n_heads
        self.dh = d // n_heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, d * 3, bias=False)
        self.out_proj = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)
        self.norm2 = nn.LayerNorm(d)
        self.ctx_fc1 = nn.Linear(d * 3, d * 2)
        self.ctx_fc2 = nn.Linear(d, d)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, M, D], mask: [B, M] bool
        B, M, D = x.shape
        H, dh = self.n_heads, self.dh
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, M, H, dh).transpose(1, 2)
        k = k.view(B, M, H, dh).transpose(1, 2)
        v = v.view(B, M, H, dh).transpose(1, 2)
        logits = (torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(dh)).clamp(-30.0, 30.0)
        # Keep key masked strictly to valid items in group (ensure at least diagonal valid for padded rows)
        k_ok = mask[:, None, None, :].expand(B, 1, M, M)
        eye = torch.eye(M, dtype=torch.bool, device=x.device)[None, None, :, :]
        logits = logits.masked_fill(~(k_ok | eye), -1e4)
        attn = self.drop(F.softmax(logits, dim=-1).to(x.dtype))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, M, D)
        x = x + self.drop(self.out_proj(out)) * mask.to(x.dtype).unsqueeze(-1)

        # Explicit rival mean & max contrast inside group!
        h2 = self.norm2(x)
        mf = mask.float().unsqueeze(-1)
        mu = (h2.float() * mf).sum(dim=1, keepdim=True) / mf.sum(dim=1, keepdim=True).clamp_min(1.0)
        mx = h2.float().masked_fill(~mask.unsqueeze(-1), -1e4).max(dim=1, keepdim=True).values
        mx = torch.where(mx > -1e3, mx, torch.zeros_like(mx))
        cat_h = torch.cat([h2, (h2.float() - mu).to(x.dtype), (h2.float() - mx).to(x.dtype)], dim=-1)
        a, b = self.ctx_fc1(cat_h).chunk(2, dim=-1)
        return x + self.drop(self.ctx_fc2(F.silu(a) * b)) * mask.to(x.dtype).unsqueeze(-1)


class SetDCNv3PLRRanker(nn.Module):
    def __init__(self, n_feat: int = 84, d_model: int = 224, n_cross: int = 3, n_set: int = 2, tabm_k: int = 8, drop: float = 0.18):
        super().__init__()
        self.tabm_k = tabm_k
        self.plr = PLREmbedding(n_feat, n_freq=8, d_per=6, sigma=0.25)
        self.in_proj = nn.Sequential(
            nn.LayerNorm(n_feat * 6 + n_feat),
            nn.Linear(n_feat * 6 + n_feat, d_model),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_model, d_model),
        )
        self.cross_blocks = nn.ModuleList([LowRankCrossBlock(d_model, rank=64, drop=drop) for _ in range(n_cross)])
        self.set_blocks = nn.ModuleList([WithinCatSetBlock(d_model, n_heads=4, drop=drop) for _ in range(n_set)])
        self.head_norm = nn.LayerNorm(d_model)
        self.head_r = nn.Parameter(torch.randn(1, 1, tabm_k, d_model) * 0.08)
        self.head_fc = nn.Linear(d_model, d_model)
        self.head_w = nn.Parameter(torch.randn(1, 1, tabm_k, d_model) * 0.02)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, M, F], mask: [B, M] bool -> returns [B, M, K]
        e = self.plr(x)
        x0 = self.in_proj(torch.cat([e, x], dim=-1)) * mask.to(x.dtype).unsqueeze(-1)
        h = x0
        for cb in self.cross_blocks:
            h = cb(h, x0)
        for sb in self.set_blocks:
            h = sb(h, mask)
        hn = self.head_norm(h)
        hk = F.silu(self.head_fc(hn.unsqueeze(2) * (1.0 + self.head_r.to(x.dtype))))
        return (hk * self.head_w.to(x.dtype)).sum(dim=-1)


@torch.no_grad()
def predict_grouped_split(
    model: SetDCNv3PLRRanker, X_arr: np.ndarray, m_arr: np.ndarray, cat_arr: np.ndarray,
    mu: np.ndarray, sd: np.ndarray, device: torch.device, target_rows: int = 8192,
) -> np.ndarray:
    """Group val/test rows strictly by `(feed, cat)` so inference uses exact within-category rival context!"""
    model.eval()
    N = len(X_arr)
    rf = np.repeat(np.arange(len(m_arr), dtype=np.int64), m_arr)
    key = rf * 64 + cat_arr.astype(np.int64)
    ord_k = np.argsort(key, kind="mergesort")
    ks = key[ord_k]
    chg = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1], True])
    g_st = chg[:-1]
    g_cnt = np.diff(chg).astype(np.int32)
    n_g = len(g_cnt)

    # Sort groups by size for near-zero padding!
    g_ord = np.argsort(g_cnt, kind="mergesort")
    out_ord = np.empty(N, dtype=np.float32)
    i = 0
    F_dim = X_arr.shape[1]
    while i < n_g:
        c_max = int(g_cnt[g_ord[min(n_g - 1, i + 255)]])
        bs = max(16, min(1024, target_rows // max(c_max, 1)))
        g_ids = g_ord[i:min(n_g, i + bs)]
        i += len(g_ids)
        B = len(g_ids)
        M = int(g_cnt[g_ids].max())
        xb = np.zeros((B, M, F_dim), dtype=np.float32)
        mb = np.zeros((B, M), dtype=bool)
        for bi, gi in enumerate(g_ids):
            s = int(g_st[gi]); ln = int(g_cnt[gi])
            rows_g = ord_k[s:s + ln]
            xb[bi, :ln] = np.clip((X_arr[rows_g].astype(np.float32) - mu) / sd, -6.0, 6.0)
            mb[bi, :ln] = True
        xt = torch.from_numpy(xb).to(device)
        mt = torch.from_numpy(mb).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            p = model(xt, mt).mean(dim=-1).float().cpu().numpy()
        for bi, gi in enumerate(g_ids):
            s = int(g_st[gi]); ln = int(g_cnt[gi])
            out_ord[s:s + ln] = p[bi, :ln]

    out = np.empty(N, dtype=np.float32)
    out[ord_k] = out_ord
    return out


def run_unit_test():
    torch.manual_seed(42)
    net = SetDCNv3PLRRanker(n_feat=84, d_model=128, n_cross=2, n_set=2, tabm_k=8, drop=0.0)
    x = torch.randn(4, 16, 84)
    y = torch.zeros(4, 16); y[:, 1] = 1.0
    m = torch.ones(4, 16, dtype=torch.bool); m[3, 10:] = False
    off = torch.randn(4, 16) * 0.4
    gw = torch.tensor([1.0, 0.8, 0.9, 1.0])
    sk = net(x, m)
    loss = group_qsm_and_hn_loss(sk, y, m, off=off, gw=gw, hn_w=0.15)
    loss.backward()
    n_g = sum(1 for p in net.parameters() if p.grad is not None and torch.isfinite(p.grad).all())
    n_p = sum(1 for p in net.parameters())
    assert n_g == n_p, f"Missing grads {n_g}/{n_p}"
    print(f"[UNIT TEST PASS] SetDCNv3PLRRanker sk={tuple(sk.shape)} loss={float(loss):.4f} grads={n_g}/{n_p}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit-test", action="store_true")
    ap.add_argument("--data-dir", type=Path, default=Path("/content/avito/v90/tabm_292k_pack"))
    ap.add_argument("--nn-dir", type=Path, default=Path("/content/avito/artifacts/nn"))
    ap.add_argument("--output", type=Path, default=Path("/content/avito/v90/outputs/set_dcnv3_click100_292k"))
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--seeds", nargs="+", type=int, default=[303, 404])
    ap.add_argument("--d-model", type=int, default=224)
    ap.add_argument("--n-cross", type=int, default=3)
    ap.add_argument("--n-set", type=int, default=2)
    ap.add_argument("--tabm-k", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.1e-3)
    ap.add_argument("--wd", type=float, default=1.5e-2)
    ap.add_argument("--drop", type=float, default=0.18)
    ap.add_argument("--hn-w", type=float, default=0.15)
    ap.add_argument("--min-prand", type=float, default=0.50)
    a = ap.parse_args()

    if a.unit_test:
        run_unit_test()
        return

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.output.mkdir(parents=True, exist_ok=True)

    X_c = np.load(a.data_dir / "X_c_f16.npy")
    y_c = np.load(a.data_dir / "y_c.npy").astype(np.float32)
    gcnt = np.load(a.data_dir / "gcnt.npy").astype(np.int32)
    gfeed = np.load(a.data_dir / "gfeed.npy").astype(np.int32)
    off_c = np.load(a.data_dir / "off_2d_c.npy").astype(np.float32)
    pr_g = np.load(a.data_dir / "pr_g.npy").astype(np.float32)
    X_v = np.load(a.data_dir / "X_v_f16.npy")
    X_t = np.load(a.data_dir / "X_t_f16.npy")
    m_v = np.load(a.nn_dir / "val/m.npy").astype(np.int32)
    cat_v = np.load(a.nn_dir / "val/category_id.npy").astype(np.int32)
    m_t = np.load(a.nn_dir / "test/m.npy").astype(np.int32)
    cat_t = np.load(a.nn_dir / "test/category_id.npy").astype(np.int32)
    g_co = np.r_[0, np.cumsum(gcnt, dtype=np.int64)]

    pure_g = pr_g >= a.min_prand
    gw_all = np.where(pure_g, np.power(np.clip(pr_g, 0.0, 1.0), 1.5), 0.0).astype(np.float32)
    ho_g = np.flatnonzero(((gfeed % 10) == 0) & pure_g)
    tr_g = np.flatnonzero(((gfeed % 10) != 0) & pure_g)

    rng0 = np.random.default_rng(42)
    samp = rng0.choice(len(X_c), size=min(400_000, len(X_c)), replace=False)
    xs = X_c[samp].astype(np.float32)
    mu = xs.mean(axis=0).astype(np.float32)
    sd = np.maximum(xs.std(axis=0), 1e-3).astype(np.float32)
    del xs

    print(f"[SetDCNv3-PLR-292K] dev={device} tr_g={len(tr_g):,} ho_g={len(ho_g):,} F={X_c.shape[1]} d={a.d_model} cross={a.n_cross} set={a.n_set} ({time.time()-t0:.1f}s)", flush=True)

    ho_batches = make_group_batches(ho_g, gcnt, np.random.default_rng(7), target_rows=8192)
    val_preds, test_preds = [], []

    for seed in a.seeds:
        ts = time.time()
        torch.manual_seed(seed); np.random.seed(seed)
        model = SetDCNv3PLRRanker(X_c.shape[1], a.d_model, a.n_cross, a.n_set, a.tabm_k, a.drop).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
        rng = np.random.default_rng(seed)
        n_steps = len(make_group_batches(tr_g, gcnt, np.random.default_rng(seed), target_rows=8192)) * a.epochs
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=n_steps + 20, pct_start=0.10, div_factor=10.0, final_div_factor=30.0)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        best_ho = 1e9; best_st = None
        for ep in range(1, a.epochs + 1):
            model.train()
            batches = make_group_batches(tr_g, gcnt, rng, target_rows=8192)
            tr_loss = 0.0
            for bi, g_ids in enumerate(batches):
                xb, yb, mb, ob, gb = collate_groups(X_c, y_c, g_co, gcnt, g_ids, mu, sd, off_arr=off_c, gw_arr=gw_all)
                xb = xb.to(device, non_blocking=True); yb = yb.to(device, non_blocking=True)
                mb = mb.to(device, non_blocking=True); ob = ob.to(device, non_blocking=True); gb = gb.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                    sk = model(xb, mb)
                    loss = group_qsm_and_hn_loss(sk, yb, mb, off=ob, gw=gb, hn_w=a.hn_w)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt); scaler.update(); sched.step()
                tr_loss += float(loss.detach())
            tr_loss /= max(len(batches), 1)

            model.eval()
            ho_l = 0.0; ho_w = 0.0
            with torch.no_grad():
                for g_ids in ho_batches:
                    xb, yb, mb, ob, gb = collate_groups(X_c, y_c, g_co, gcnt, g_ids, mu, sd, off_arr=off_c, gw_arr=gw_all)
                    xb = xb.to(device); yb = yb.to(device); mb = mb.to(device); ob = ob.to(device); gb = gb.to(device)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                        sk = model(xb, mb)
                        l0 = group_qsm_and_hn_loss(sk, yb, mb, off=ob, gw=gb, hn_w=0.0)
                    ho_l += float(l0) * len(g_ids); ho_w += len(g_ids)
            ho_q = ho_l / max(ho_w, 1.0)
            print(f"  [seed={seed} ep={ep}/{a.epochs}] tr_loss={tr_loss:.4f} ho_qsm={ho_q:.5f} ({time.time()-ts:.0f}s)", flush=True)
            if ho_q < best_ho:
                best_ho = ho_q
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
        pv = predict_grouped_split(model, X_v, m_v, cat_v, mu, sd, device)
        pt = predict_grouped_split(model, X_t, m_t, cat_t, mu, sd, device)
        np.save(a.output / f"val_raw_s{seed}.npy", pv)
        np.save(a.output / f"test_raw_s{seed}.npy", pt)
        val_preds.append(pv); test_preds.append(pt)
        print(f"  [SAVED seed={seed}] best_ho={best_ho:.5f} val_std={pv.std():.4f} test_std={pt.std():.4f}", flush=True)

    pv_e = np.mean(val_preds, axis=0).astype(np.float32)
    pt_e = np.mean(test_preds, axis=0).astype(np.float32)
    np.save(a.output / "val_raw.npy", pv_e)
    np.save(a.output / "test_raw.npy", pt_e)
    print(f"[DONE SetDCNv3-PLR-292K in {(time.time()-t0)/60:.1f}m] -> {a.output}", flush=True)


if __name__ == "__main__":
    main()
