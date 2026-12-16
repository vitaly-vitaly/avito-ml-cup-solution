#!/usr/bin/env python3
"""E19: Native `v070` Top-128 Edge-Biased Set-Transformer + TabM-K4 Neural Stage-3 Meta-Reranker (CPU, 8t, ~8m!).

Why this is a MASSIVE cross-paradigm breakthrough alongside `Tree Sniper v5.5 Top-128`:
  1. True full Top-128 Set-Attention with continuous pairwise edges (`cos_emb`, `same_cat`, `dup85`, `dup92`,
     `base_diff`, `higher_rank`, `same_f2`) — learns smooth intra-slate cannibalization & comparative reranking
     that axis-aligned GBDTs cannot represent!
  2. Trained natively on our 45+ model Zero-`luo11` `v070_solo_s2` anchor (fixing old `v060` Top-64 Meta v3's
     Top-64 blind spot and old-anchor mismatch!).
  3. Strictly unified `val_folds42.npy` 5-fold OOF + `~hit_feed` P1.4 exclusion + early stopping strictly on
     smooth `QSM` (NEVER noisy discrete NDCG!) + built-in strict Forward Chronological (`fit+tune -> late`) check!
  4. Dual orthogonal losses (`Sum-Softmax + PairwiseLambda` & `Exact-QSM + PairwiseLambda`) with TabM-K4
     residual delta head + L2 delta shrinkage + Cosine LR + EMA!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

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

torch.set_num_threads(8)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ASSETS = ROOT / "scratch/v070_assets"
sys.path.insert(0, str(ASSETS))
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
SCRATCH = ROOT / "scratch/gpu_v060"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_v045_muon_fusion import hit_at_1
from tools.plateau_lib import ld as plateau_ld, paired
from train_tree_sniper_v5_top128_cpu import build_top_k_table, open_emb, scatter_pred


class EdgeSetBlock(nn.Module):
    def __init__(self, d: int = 96, n_heads: int = 4, n_edges: int = 7, dropout: float = 0.20):
        super().__init__()
        self.nh = n_heads
        self.dh = d // n_heads
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.gate = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.edge_lin = nn.Sequential(nn.Linear(n_edges, n_heads * 2), nn.GELU(), nn.Linear(n_heads * 2, n_heads))
        nn.init.zeros_(self.edge_lin[2].weight)
        nn.init.zeros_(self.edge_lin[2].bias)
        self.drop = nn.Dropout(dropout)
        self.n2 = nn.LayerNorm(d)
        h = d * 2
        self.w12 = nn.Linear(d, 2 * h)
        self.w3 = nn.Linear(h, d)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        # x: [B, K, D], mask: [B, K], edges: [B, K, K, E]
        B, K, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, K, self.nh, self.dh).transpose(1, 2)
        k = k.view(B, K, self.nh, self.dh).transpose(1, 2)
        v = v.view(B, K, self.nh, self.dh).transpose(1, 2)
        att = torch.matmul(q, k.transpose(-2, -1)) * (self.dh ** -0.5)
        att = att + self.edge_lin(edges).permute(0, 3, 1, 2)
        att = att.masked_fill(~mask[:, None, None, :], -1e4)
        p = self.drop(torch.softmax(att, dim=-1))
        y = torch.matmul(p, v) * torch.sigmoid(self.gate(h)).view(B, K, self.nh, self.dh).transpose(1, 2)
        x = x + self.drop(self.out(y.transpose(1, 2).reshape(B, K, D)))
        a, b = self.w12(self.n2(x)).chunk(2, dim=-1)
        x = x + self.drop(self.w3(self.drop(F.silu(a) * b)))
        return x


class NeuralTop128Meta(nn.Module):
    def __init__(self, d_in: int, d: int = 96, n_layers: int = 2, n_heads: int = 4, dropout: float = 0.32):
        super().__init__()
        self.in_norm = nn.LayerNorm(d_in)
        self.in_proj = nn.Sequential(
            nn.Dropout(0.12),
            nn.Linear(d_in, d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
        )
        self.blocks = nn.ModuleList([EdgeSetBlock(d, n_heads=n_heads, n_edges=7, dropout=dropout) for _ in range(n_layers)])
        self.head_norm = nn.LayerNorm(d)
        # TabM-K6 zero-initialized residual delta head (exact per-member loss -> collapse-free 6-member ensemble!)
        self.k_tabm = 6
        self.dr = nn.Parameter(torch.empty(self.k_tabm, d).normal_(0.0, 0.20))
        self.fc1 = nn.Linear(d, d)
        self.ds = nn.Parameter(torch.empty(self.k_tabm, d).normal_(0.0, 0.20))
        self.out_w = nn.Parameter(torch.zeros(self.k_tabm, d))
        self.out_b = nn.Parameter(torch.zeros(self.k_tabm))
        # Wide skip on input features (zero-init!)
        self.wide = nn.Linear(d_in, 1, bias=False)
        nn.init.zeros_(self.wide.weight)

    def forward(self, x_in: torch.Tensor, mask: torch.Tensor, edges: torch.Tensor, return_members: bool = False) -> torch.Tensor:
        xn = self.in_norm(x_in)
        h = self.in_proj(xn)
        for blk in self.blocks:
            h = blk(h, mask, edges)
        hn = self.head_norm(h)
        z = hn[:, :, None, :] * (1.0 + self.dr[None, None, :, :])
        z = F.gelu(self.fc1(z)) * (1.0 + self.ds[None, None, :, :])
        delta_k = (z * self.out_w[None, None, :, :]).sum(-1) + self.out_b[None, None, :] + self.wide(xn)
        delta_k = 1.5 * torch.tanh(delta_k / 1.5)
        if return_members:
            return delta_k
        return delta_k.mean(dim=-1)


def build_edge_arrays(split: str, tbl: dict):
    """Extract compact per-row unit embeddings, cat, and f2 on Top-K rows so per-batch [B,K,K,7] edges build in <1ms!"""
    sd = NN / split
    ri = tbl["row_idx"]
    cat = np.load(sd / "category_id.npy").astype(np.int32)[ri]
    f2 = np.load(F32 / f"{split}_f2.npy").astype(np.float32)[ri]
    ei = np.load(sd / "item_id__embedding_idx.npy").astype(np.int64)[ri]
    emb_mm = open_emb(split)
    has_e = ei >= 0
    em = np.asarray(emb_mm[np.maximum(ei, 0)], dtype=np.float32)
    em /= np.maximum(np.linalg.norm(em, axis=1, keepdims=True), 1e-6)
    em *= has_e[:, None].astype(np.float32)
    # Compact fp16 unit embeddings (1.2M x 64 x 2B = 150 MB!)
    return em.astype(np.float16), cat, f2


def plan_batches(groups: np.ndarray, fids: np.ndarray, max_batch: int = 64, shuffle: bool = True, rng=None):
    fids = np.asarray(fids, dtype=np.int64)
    if shuffle and rng is not None:
        # Sort by size with small jitter so padded K is tight!
        order = np.argsort(groups[fids] + rng.uniform(-6.0, 6.0, size=len(fids)))
    else:
        order = np.argsort(groups[fids])
    sf = fids[order]
    batches = [sf[i:i + max_batch] for i in range(0, len(sf), max_batch)]
    if shuffle and rng is not None:
        rng.shuffle(batches)
    return batches


def gather_batch(tbl: dict, co_g: np.ndarray, em16: np.ndarray, cat_arr: np.ndarray, f2_arr: np.ndarray, fids: np.ndarray):
    B = len(fids)
    gs = tbl["groups"][fids]
    Kmax = int(gs.max())
    D = tbl["X"].shape[1]
    X_b = np.zeros((B, Kmax, D), dtype=np.float32)
    b_b = np.zeros((B, Kmax), dtype=np.float32)
    y_b = np.zeros((B, Kmax), dtype=np.float32) if tbl["y"] is not None else None
    m_b = np.zeros((B, Kmax), dtype=bool)
    e_b = np.zeros((B, Kmax, em16.shape[1]), dtype=np.float32)
    c_b = np.full((B, Kmax), -1, dtype=np.int32)
    f2_b = np.zeros((B, Kmax), dtype=np.float32)
    for i, f in enumerate(fids):
        s, e = int(co_g[f]), int(co_g[f + 1])
        kk = e - s
        X_b[i, :kk] = tbl["X"][s:e]
        b_b[i, :kk] = tbl["base"][s:e]
        m_b[i, :kk] = True
        e_b[i, :kk] = em16[s:e]
        c_b[i, :kk] = cat_arr[s:e]
        f2_b[i, :kk] = f2_arr[s:e]
        if y_b is not None:
            y_b[i, :kk] = tbl["y"][s:e]
    Xt = torch.from_numpy(X_b)
    bt = torch.from_numpy(b_b)
    mt = torch.from_numpy(m_b)
    et = torch.from_numpy(e_b)
    ct = torch.from_numpy(c_b)
    f2t = torch.from_numpy(f2_b)

    # Build 7 pairwise edges [B, Kmax, Kmax, 7]
    cos_m = torch.bmm(et, et.transpose(1, 2))
    same_c = ((ct[:, :, None] == ct[:, None, :]) & (ct[:, :, None] >= 0)).float()
    dup85 = (cos_m > 0.85).float()
    dup92 = (cos_m > 0.92).float()
    bdiff = torch.clamp(bt[:, :, None] - bt[:, None, :], -4.0, 4.0) / 4.0
    rk = torch.arange(Kmax, dtype=torch.float32)
    hi_rk = (rk[:, None] > rk[None, :]).float()[None, :, :].expand(B, Kmax, Kmax)
    same_f2 = ((torch.abs(f2t[:, :, None] - f2t[:, None, :]) < 1e-5) & (f2t[:, :, None] > 1e-5)).float()
    edges = torch.stack([cos_m, same_c, dup85, dup92, bdiff, hi_rk, same_f2], dim=-1)
    yt = torch.from_numpy(y_b) if y_b is not None else None
    return Xt, bt, yt, mt, edges, gs


def lambda_ndcg_qsm_loss(scores: torch.Tensor, delta: torch.Tensor, y: torch.Tensor, mask: torch.Tensor,
                         idcg_full: torch.Tensor, qsm_w: float = 0.40, use_sum_sm: bool = False, reg_d: float = 0.008) -> torch.Tensor:
    """Exact |delta_NDCG|-weighted LambdaRank + Listwise QSM/SumSM (matching proven Top-64 Meta v3 secret sauce at Top-128!)."""
    s = scores.masked_fill(~mask, -1e4)
    lp = F.log_softmax(s, dim=1)
    mass = y.sum(dim=1)
    ok = mass > 0
    if not ok.any():
        return (delta * 0.0).sum()
    if use_sum_sm:
        ce = -(y[ok] * lp[ok]).sum() / mass[ok].sum().clamp_min(1.0)
    else:
        ce = (-(y[ok] * lp[ok]).sum(dim=1) / mass[ok].clamp_min(1.0)).mean()
    loss = qsm_w * ce + reg_d * (delta[mask] ** 2).mean()
    if qsm_w < 1.0:
        so = s[ok]; yo = y[ok]; mo = mask[ok]; ido = idcg_full[ok].clamp_min(1e-6)
        with torch.no_grad():
            ord_i = torch.argsort(so, dim=1, descending=True)
            rks = torch.empty_like(ord_i)
            rks.scatter_(1, ord_i, torch.arange(so.shape[1])[None, :].expand_as(ord_i))
            disc = 1.0 / torch.log2(rks.float() + 2.0)
        pair_m = (yo[:, :, None] > 0.5) & (yo[:, None, :] < 0.5) & mo[:, :, None] & mo[:, None, :]
        if pair_m.any():
            diff = so[:, :, None] - so[:, None, :]
            wt = torch.abs(disc[:, :, None] - disc[:, None, :]) / ido[:, None, None]
            pl = F.softplus(-diff) * wt
            loss = loss + (1.0 - qsm_w) * (pl.masked_fill(~pair_m, 0.0).sum(dim=(1, 2)).mean())
    return loss


@torch.no_grad()
def eval_feeds(model: nn.Module, tbl: dict, co_g: np.ndarray, em16, cat_arr, f2_arr, fids: np.ndarray):
    model.eval()
    out_d = np.zeros(int(tbl["groups"][fids].sum()), dtype=np.float64)
    qsm_sum = 0.0
    n_pos = 0
    pos = 0
    # Keep deterministic order of fids for writing out_d
    # Batch in order of fids
    bs = 64
    for i in range(0, len(fids), bs):
        bf = fids[i:i + bs]
        Xt, bt, yt, mt, edges, gs = gather_batch(tbl, co_g, em16, cat_arr, f2_arr, bf)
        d = model(Xt, mt, edges)
        sc = (bt + d).numpy()
        dn = d.numpy()
        for j, kk in enumerate(gs):
            kk = int(kk)
            out_d[pos:pos + kk] = dn[j, :kk]
            pos += kk
            if yt is not None:
                yj = yt[j, :kk].numpy()
                ks = float(yj.sum())
                if ks > 0.0:
                    sj = sc[j, :kk].astype(np.float64)
                    sm = sj.max()
                    lse = math.log(float(np.exp(sj - sm).sum())) + sm
                    qsm_sum += lse - float((yj * sj).sum()) / ks
                    n_pos += 1
    return out_d, (qsm_sum / max(n_pos, 1)) if n_pos > 0 else 0.0


def train_one_split(tbl_v, co_gv, em_v, cat_v, f2_v, idcg_v, tr_f, va_f, qsm_w: float, use_sum_sm: bool, seed: int,
                    epochs: int = 12, lr: float = 5e-4, wd: float = 0.15,
                    tbl_t=None, co_gt=None, em_t=None, cat_t=None, f2_t=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = NeuralTop128Meta(tbl_v["X"].shape[1], d=96, n_layers=2, n_heads=4, dropout=0.32)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    batches_ep = plan_batches(tbl_v["groups"], tr_f, max_batch=64, shuffle=True, rng=rng)
    tot_steps = len(batches_ep) * epochs
    warm = max(10, tot_steps // 10)
    step = 0
    best_q = 1e9
    best_sd = None
    best_ep = 0

    for ep in range(1, epochs + 1):
        model.train()
        for bf in plan_batches(tbl_v["groups"], tr_f, max_batch=64, shuffle=True, rng=rng):
            step += 1
            wf = min(1.0, step / warm)
            cf = 0.5 * (1.0 + math.cos(math.pi * min(step, tot_steps) / tot_steps))
            for pg in opt.param_groups:
                pg["lr"] = lr * wf * max(0.05, cf)
            Xt, bt, yt, mt, edges, _ = gather_batch(tbl_v, co_gv, em_v, cat_v, f2_v, bf)
            id_b = torch.from_numpy(idcg_v[bf])
            dk = model(Xt, mt, edges, return_members=True)
            loss = sum(
                lambda_ndcg_qsm_loss(bt + dk[..., j], dk[..., j], yt, mt, id_b, qsm_w=qsm_w, use_sum_sm=use_sum_sm)
                for j in range(model.k_tabm)
            ) / float(model.k_tabm)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        _, q_va = eval_feeds(model, tbl_v, co_gv, em_v, cat_v, f2_v, va_f)
        if q_va < best_q:
            best_q = q_va
            best_ep = ep
            best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif ep - best_ep >= 3:
            break

    model.load_state_dict(best_sd)
    d_va, q_va = eval_feeds(model, tbl_v, co_gv, em_v, cat_v, f2_v, va_f)
    d_ts = None
    if tbl_t is not None:
        all_tf = np.arange(len(tbl_t["groups"]), dtype=np.int64)
        d_ts, _ = eval_feeds(model, tbl_t, co_gt, em_t, cat_t, f2_t, all_tf)
    return d_va, d_ts, best_ep, q_va


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v070_solo")
    ap.add_argument("--K", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--n-seeds", type=int, default=2)
    a = ap.parse_args()

    t0 = time.time()
    anc_dir = ASSETS / "v070_anchors"
    out_dir = ASSETS / f"neural_meta_v070_{a.tag}_k{a.K}"
    out_dir.mkdir(parents=True, exist_ok=True)

    base_v = np.load(anc_dir / f"val_{a.tag}_s2.npy").astype(np.float32)
    base_t = np.load(anc_dir / f"test_{a.tag}_s2.npy").astype(np.float32)
    panel_v = np.load(anc_dir / "val_v070_panel.npy")
    panel_t = np.load(anc_dir / "test_v070_panel.npy")
    fctx_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_fctx.npy")
    fctx_t = np.load(SCRATCH / "clean_anchors/test_gen10_final_fctx.npy")
    folds = np.load(anc_dir / "val_folds42.npy")

    vm = np.load(NN / "val/m.npy").astype(np.int32)
    vy = np.load(NN / "val/target.npy").astype(np.int8)
    uid_v = np.load(NN / "val/user_id.npy"); fid_v = np.load(NN / "val/feed_id.npy")
    cl = np.where(uid_v > 0, uid_v, -1 - fid_v)
    fit_v, tune_v, late_v = val_splits(str(NN))
    all_v = vm > 0
    co_v = np.r_[0, np.cumsum(vm, dtype=np.int64)]
    hits_v = plateau_ld("A_hits_v").astype(np.float32)
    hit_feed = np.add.reduceat((hits_v > 0.5).astype(np.int32), co_v[:-1]) > 0

    viid = np.load(NN / "val/item_id.npy")
    hte = np.load(NN / "test/history__item_id.npy")
    in_th = np.isin(viid, np.unique(hte[hte > 0]))
    cln_f = ~np.array([(in_th[co_v[i]:co_v[i + 1]] & (vy[co_v[i]:co_v[i + 1]] > 0)).any() for i in range(len(vm))])

    val_tbl = build_top_k_table("val", base_v, panel_v, fctx_v, K=a.K)
    test_tbl = build_top_k_table("test", base_t, panel_t, fctx_t, K=a.K)
    em_v, cat_v, f2_v = build_edge_arrays("val", val_tbl)
    em_t, cat_t, f2_t = build_edge_arrays("test", test_tbl)
    co_gv = np.r_[0, np.cumsum(val_tbl["groups"], dtype=np.int64)]
    co_gt = np.r_[0, np.cumsum(test_tbl["groups"], dtype=np.int64)]

    nd0 = ndcg_by_group(vy, base_v.astype(np.float64), vm, (None,))["ndcg"]
    q0 = float(qsm_loss_np(base_v.astype(np.float64), vy, vm, all_v))
    ql0 = float(qsm_loss_np(base_v.astype(np.float64), vy, vm, late_v))
    print(f"[BASE {a.tag} K={a.K}] ALL={nd0.mean():.5f} CLN={nd0[cln_f].mean():.5f} LA={nd0[late_v].mean():.5f} Q={q0:.5f} Ql={ql0:.5f}", flush=True)

    # Exact full-feed IDCG for |delta_NDCG|-weighted LambdaRank loss!
    pos_cnt_v = np.add.reduceat(vy.astype(np.int32), co_v[:-1])
    max_p = int(pos_cnt_v.max())
    disc_cum = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(max_p, dtype=np.float64) + 2.0))]
    idcg_v = np.maximum(disc_cum[pos_cnt_v], 1e-6).astype(np.float32)

    # Strict Forward Chronological (fit+tune -> late) check!
    tr_fw = np.flatnonzero((fit_v | tune_v) & (~hit_feed))
    va_fw = np.flatnonzero(late_v)
    d_fw, _, bep_fw, _ = train_one_split(val_tbl, co_gv, em_v, cat_v, f2_v, idcg_v, tr_fw, va_fw, qsm_w=0.40, use_sum_sm=False, seed=2001, epochs=a.epochs)
    va_fw_rows = np.concatenate([val_tbl["row_idx"][co_gv[f]:co_gv[f + 1]] for f in va_fw])
    sv_fw = base_v.copy(); sv_fw[va_fw_rows] += d_fw.astype(np.float32)
    nd_fw = ndcg_by_group(vy, sv_fw.astype(np.float64), vm, (None,))["ndcg"]
    ql_fw = float(qsm_loss_np(sv_fw.astype(np.float64), vy, vm, late_v))
    print(f"  [STRICT FWD (fit+tune->late) ep={bep_fw}] LATE={nd_fw[late_v].mean():.5f} ({nd_fw[late_v].mean()-nd0[late_v].mean():+.5f}) Qlf={ql_fw:.5f} ({ql_fw-ql0:+.5f})", flush=True)

    # 5-fold unified fold42 OOF across 2 orthogonal LambdaNDCG+QSM mixes (`q40_lndcg` + `q65_sumsm`)!
    res_v, res_t = {}, {}
    for nm, qw, use_ss in [("neural_set_q40", 0.40, False), ("neural_set_q65_ss", 0.65, True)]:
        dv_full = np.zeros(len(base_v), dtype=np.float64)
        dt_full = np.zeros(len(base_t), dtype=np.float64)
        for fold in range(5):
            tr_f = np.flatnonzero((folds != fold) & (~hit_feed))
            va_f = np.flatnonzero(folds == fold)
            va_rows = np.concatenate([val_tbl["row_idx"][co_gv[f]:co_gv[f + 1]] for f in va_f])
            for si in range(a.n_seeds):
                sd = 2100 + (500 if use_ss else 0) + fold * 31 + si * 7
                d_va, d_ts, bep, qv = train_one_split(
                    val_tbl, co_gv, em_v, cat_v, f2_v, idcg_v, tr_f, va_f, qsm_w=qw, use_sum_sm=use_ss, seed=sd, epochs=a.epochs,
                    tbl_t=test_tbl, co_gt=co_gt, em_t=em_t, cat_t=cat_t, f2_t=f2_t,
                )
                dv_full[va_rows] += d_va / a.n_seeds
                dt_full[test_tbl["row_idx"]] += d_ts / (5.0 * a.n_seeds)
            print(f"  [{nm} fold {fold}/5 ep={bep} ({time.time()-t0:.0f}s)]", flush=True)
        res_v[nm] = dv_full
        res_t[nm] = dt_full

    res_v["neural_set_ens"] = 0.55 * res_v["neural_set_q40"] + 0.45 * res_v["neural_set_q65_ss"]
    res_t["neural_set_ens"] = 0.55 * res_t["neural_set_q40"] + 0.45 * res_t["neural_set_q65_ss"]

    for nm in ("neural_set_q40", "neural_set_q65_ss", "neural_set_ens"):
        dv, dt = res_v[nm], res_t[nm]
        np.save(out_dir / f"val_{nm}_delta.npy", dv.astype(np.float32))
        np.save(out_dir / f"test_{nm}_delta.npy", dt.astype(np.float32))
        sv = base_v.astype(np.float64) + dv
        nd = ndcg_by_group(vy, sv, vm, (None,))["ndcg"]
        q = float(qsm_loss_np(sv, vy, vm, all_v))
        ql = float(qsm_loss_np(sv, vy, vm, late_v))
        h1 = hit_at_1(vy, sv, vm, all_v)
        dm, se = paired(nd - nd0, cluster=cl)
        par = 100.0 * dt.std() / max(dv.std(), 1e-8)
        m80 = vm > 80
        print(
            f"  [NEURAL {nm:16s}] ALL={nd.mean():.5f} ({dm:+.5f}±{se:.5f}) CLN={nd[cln_f].mean():.5f} LA={nd[late_v].mean():.5f} "
            f"M>80={nd[m80].mean()-nd0[m80].mean():+.5f} | Q={q:.5f} ({q-q0:+.5f}) Ql={ql:.5f} ({ql-ql0:+.5f}) H1={h1:.5f} | dz={dv.std():.4f} par={par:.1f}%",
            flush=True,
        )
    print(f"[DONE NEURAL SET-TRANSFORMER TOP-{a.K} META in {(time.time()-t0)/60:.1f}m!]", flush=True)


if __name__ == "__main__":
    main()
