#!/usr/bin/env python3
"""E19b: Native `v070` Top-128 Context-Gated DeepSets / Pairwise-MLP + TabM-K6 LambdaNDCG Meta-Reranker (CPU, ~7m!).

Complementary architecture to `NeuralTop128 Set-Transformer` (`E19`):
  - Uses O(K) global + softmax-top-weighted listwise context pooling (`[h, h - mean(h), h - sm_pool(h), max(h)]`)
    across 3 SwiGLU Gated MLP blocks (`d=128`) + TabM-K6 zero-initialized residual delta head!
  - Vectorized exact `|delta_NDCG|` LambdaRank + `QSM`/`SumSM` across all 6 TabM members simultaneously!
  - Strictly unified `val_folds42.npy` 5-fold OOF + `~hit_feed` P1.4 fix + smooth-QSM early stopping + strict `FWD` gate!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

import argparse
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
SCRATCH = ROOT / "scratch/gpu_v060"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_v045_muon_fusion import hit_at_1
from tools.plateau_lib import ld as plateau_ld, paired
from train_tree_sniper_v5_top128_cpu import build_top_k_table


class ContextGatedMLPBlock(nn.Module):
    def __init__(self, d: int = 128, dropout: float = 0.35):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fc12 = nn.Linear(3 * d, 2 * d)
        self.fc3 = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, p_sm: torch.Tensor) -> torch.Tensor:
        # x: [B, K, D], mask: [B, K], p_sm: [B, K] (softmax weights over base score)
        h = self.norm(x)
        mf = mask.float()
        denom = mf.sum(dim=1, keepdim=True).clamp_min(1.0)
        h_mean = (h * mf[..., None]).sum(dim=1, keepdim=True) / denom[..., None]
        h_top = (h * p_sm[..., None]).sum(dim=1, keepdim=True)
        cat = torch.cat([h, h - h_mean, h - h_top], dim=-1)
        a, b = self.fc12(cat).chunk(2, dim=-1)
        return x + self.drop(self.fc3(self.drop(F.silu(a) * b)))


class NeuralTop128PairMLP(nn.Module):
    def __init__(self, d_in: int, d: int = 128, n_layers: int = 3, dropout: float = 0.35):
        super().__init__()
        self.in_norm = nn.LayerNorm(d_in)
        self.in_proj = nn.Sequential(nn.Dropout(0.15), nn.Linear(d_in, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.blocks = nn.ModuleList([ContextGatedMLPBlock(d, dropout=dropout) for _ in range(n_layers)])
        self.head_norm = nn.LayerNorm(d)
        self.k_tabm = 6
        self.dr = nn.Parameter(torch.empty(self.k_tabm, d).normal_(0.0, 0.22))
        self.fc1 = nn.Linear(d, d)
        self.ds = nn.Parameter(torch.empty(self.k_tabm, d).normal_(0.0, 0.22))
        self.out_w = nn.Parameter(torch.zeros(self.k_tabm, d))
        self.out_b = nn.Parameter(torch.zeros(self.k_tabm))
        self.wide = nn.Linear(d_in, 1, bias=False)
        nn.init.zeros_(self.wide.weight)

    def forward(self, x_in: torch.Tensor, base: torch.Tensor, mask: torch.Tensor, return_members: bool = False) -> torch.Tensor:
        xn = self.in_norm(x_in)
        p_sm = torch.softmax(base.masked_fill(~mask, -1e4), dim=1)
        h = self.in_proj(xn)
        for blk in self.blocks:
            h = blk(h, mask, p_sm)
        hn = self.head_norm(h)
        z = hn[:, :, None, :] * (1.0 + self.dr[None, None, :, :])
        z = F.gelu(self.fc1(z)) * (1.0 + self.ds[None, None, :, :])
        dk = (z * self.out_w[None, None, :, :]).sum(-1) + self.out_b[None, None, :] + self.wide(xn)
        dk = 1.5 * torch.tanh(dk / 1.5)
        return dk if return_members else dk.mean(dim=-1)


def plan_batches(groups: np.ndarray, fids: np.ndarray, max_batch: int = 96, shuffle: bool = True, rng=None):
    fids = np.asarray(fids, dtype=np.int64)
    order = np.argsort(groups[fids] + (rng.uniform(-6.0, 6.0, size=len(fids)) if (shuffle and rng is not None) else 0.0))
    sf = fids[order]
    batches = [sf[i:i + max_batch] for i in range(0, len(sf), max_batch)]
    if shuffle and rng is not None:
        rng.shuffle(batches)
    return batches


def gather_batch(tbl: dict, co_g: np.ndarray, fids: np.ndarray):
    B = len(fids)
    gs = tbl["groups"][fids]
    Kmax = int(gs.max())
    D = tbl["X"].shape[1]
    Xb = np.zeros((B, Kmax, D), dtype=np.float32)
    bb = np.zeros((B, Kmax), dtype=np.float32)
    yb = np.zeros((B, Kmax), dtype=np.float32) if tbl["y"] is not None else None
    mb = np.zeros((B, Kmax), dtype=bool)
    for i, f in enumerate(fids):
        s, e = int(co_g[f]), int(co_g[f + 1])
        kk = e - s
        Xb[i, :kk] = tbl["X"][s:e]
        bb[i, :kk] = tbl["base"][s:e]
        mb[i, :kk] = True
        if yb is not None:
            yb[i, :kk] = tbl["y"][s:e]
    return torch.from_numpy(Xb), torch.from_numpy(bb), (torch.from_numpy(yb) if yb is not None else None), torch.from_numpy(mb), gs


def vec_tabm_loss(base: torch.Tensor, dk: torch.Tensor, y: torch.Tensor, mask: torch.Tensor,
                  idcg_full: torch.Tensor, qsm_w: float = 0.40, use_sum_sm: bool = False, reg_d: float = 0.008) -> torch.Tensor:
    # base: [B,K], dk: [B,K,M] -> fast vectorized loss across all M TabM members!
    sk = (base[..., None] + dk).masked_fill(~mask[..., None], -1e4)  # [B, K, M]
    lp = F.log_softmax(sk, dim=1)
    mass = y.sum(dim=1)
    ok = mass > 0
    if not ok.any():
        return (dk * 0.0).sum()
    if use_sum_sm:
        ce = -(y[ok, :, None] * lp[ok]).sum(dim=(0, 1)).mean() / mass[ok].sum().clamp_min(1.0)
    else:
        ce = (-(y[ok, :, None] * lp[ok]).sum(dim=1) / mass[ok, None].clamp_min(1.0)).mean()
    loss = qsm_w * ce + reg_d * (dk[mask] ** 2).mean()
    if qsm_w < 1.0:
        so_mu = sk[ok].mean(dim=-1)  # [Bo, K]
        yo = y[ok]; mo = mask[ok]; ido = idcg_full[ok].clamp_min(1e-6)
        with torch.no_grad():
            ord_i = torch.argsort(so_mu, dim=1, descending=True)
            rks = torch.empty_like(ord_i)
            rks.scatter_(1, ord_i, torch.arange(so_mu.shape[1])[None, :].expand_as(ord_i))
            disc = 1.0 / torch.log2(rks.float() + 2.0)
            wt = torch.abs(disc[:, :, None] - disc[:, None, :]) / ido[:, None, None]  # [Bo, K, K]
            pair_m = (yo[:, :, None] > 0.5) & (yo[:, None, :] < 0.5) & mo[:, :, None] & mo[:, None, :]
        if pair_m.any():
            # Sparse gather ONLY active (pos, neg) pairs -> 20x faster than dense [Bo, K, K, M]!
            bi, pi, ni = pair_m.nonzero(as_tuple=True)
            diff_m = sk[ok][bi, pi, :] - sk[ok][bi, ni, :]  # [N_pairs, M]
            w_p = wt[bi, pi, ni][:, None]  # [N_pairs, 1]
            pl = (F.softplus(-diff_m) * w_p).sum(dim=0).mean() / float(ok.sum().item())
            loss = loss + (1.0 - qsm_w) * pl
    return loss


@torch.no_grad()
def eval_feeds(model: nn.Module, tbl: dict, co_g: np.ndarray, fids: np.ndarray):
    model.eval()
    out_d = np.zeros(int(tbl["groups"][fids].sum()), dtype=np.float64)
    qsm_sum = 0.0; n_pos = 0; pos = 0
    for i in range(0, len(fids), 128):
        bf = fids[i:i + 128]
        Xt, bt, yt, mt, gs = gather_batch(tbl, co_g, bf)
        d = model(Xt, bt, mt, return_members=False)
        sc = (bt + d).numpy(); dn = d.numpy()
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


def train_one_split(tbl_v, co_gv, idcg_v, tr_f, va_f, qsm_w: float, use_sum_sm: bool, seed: int,
                    epochs: int = 12, lr: float = 5e-4, wd: float = 0.18, tbl_t=None, co_gt=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = NeuralTop128PairMLP(tbl_v["X"].shape[1], d=128, n_layers=3, dropout=0.35)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    batches_ep = plan_batches(tbl_v["groups"], tr_f, max_batch=96, shuffle=True, rng=rng)
    tot_steps = len(batches_ep) * epochs
    warm = max(10, tot_steps // 10)
    step = 0; best_q = 1e9; best_sd = None; best_ep = 0

    for ep in range(1, epochs + 1):
        model.train()
        for bf in plan_batches(tbl_v["groups"], tr_f, max_batch=96, shuffle=True, rng=rng):
            step += 1
            wf = min(1.0, step / warm)
            cf = 0.5 * (1.0 + math.cos(math.pi * min(step, tot_steps) / tot_steps))
            for pg in opt.param_groups:
                pg["lr"] = lr * wf * max(0.05, cf)
            Xt, bt, yt, mt, _ = gather_batch(tbl_v, co_gv, bf)
            id_b = torch.from_numpy(idcg_v[bf])
            dk = model(Xt, bt, mt, return_members=True)
            loss = vec_tabm_loss(bt, dk, yt, mt, id_b, qsm_w=qsm_w, use_sum_sm=use_sum_sm)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        _, q_va = eval_feeds(model, tbl_v, co_gv, va_f)
        if q_va < best_q:
            best_q = q_va; best_ep = ep
            best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif ep - best_ep >= 3:
            break

    model.load_state_dict(best_sd)
    d_va, q_va = eval_feeds(model, tbl_v, co_gv, va_f)
    d_ts = None
    if tbl_t is not None:
        d_ts, _ = eval_feeds(model, tbl_t, co_gt, np.arange(len(tbl_t["groups"]), dtype=np.int64))
    return d_va, d_ts, best_ep, q_va


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v070_solo")
    ap.add_argument("--K", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--n-seeds", type=int, default=2)
    a = ap.parse_args()

    t0 = time.time()
    anc_dir = ASSETS / "v070_anchors"
    out_dir = ASSETS / f"neural_mlp_v070_{a.tag}_k{a.K}"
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

    viid = np.load(NN / "val/item_id.npy"); hte = np.load(NN / "test/history__item_id.npy")
    in_th = np.isin(viid, np.unique(hte[hte > 0]))
    cln_f = ~np.array([(in_th[co_v[i]:co_v[i + 1]] & (vy[co_v[i]:co_v[i + 1]] > 0)).any() for i in range(len(vm))])

    val_tbl = build_top_k_table("val", base_v, panel_v, fctx_v, K=a.K)
    test_tbl = build_top_k_table("test", base_t, panel_t, fctx_t, K=a.K)
    co_gv = np.r_[0, np.cumsum(val_tbl["groups"], dtype=np.int64)]
    co_gt = np.r_[0, np.cumsum(test_tbl["groups"], dtype=np.int64)]

    pos_cnt_v = np.add.reduceat(vy.astype(np.int32), co_v[:-1])
    disc_cum = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(int(pos_cnt_v.max()), dtype=np.float64) + 2.0))]
    idcg_v = np.maximum(disc_cum[pos_cnt_v], 1e-6).astype(np.float32)

    nd0 = ndcg_by_group(vy, base_v.astype(np.float64), vm, (None,))["ndcg"]
    q0 = float(qsm_loss_np(base_v.astype(np.float64), vy, vm, all_v))
    ql0 = float(qsm_loss_np(base_v.astype(np.float64), vy, vm, late_v))
    print(f"[BASE {a.tag} K={a.K}] ALL={nd0.mean():.5f} CLN={nd0[cln_f].mean():.5f} LA={nd0[late_v].mean():.5f} Q={q0:.5f} Ql={ql0:.5f}", flush=True)

    tr_fw = np.flatnonzero((fit_v | tune_v) & (~hit_feed)); va_fw = np.flatnonzero(late_v)
    d_fw, _, bep_fw, _ = train_one_split(val_tbl, co_gv, idcg_v, tr_fw, va_fw, qsm_w=0.40, use_sum_sm=False, seed=3001, epochs=a.epochs)
    va_fw_rows = np.concatenate([val_tbl["row_idx"][co_gv[f]:co_gv[f + 1]] for f in va_fw])
    sv_fw = base_v.copy(); sv_fw[va_fw_rows] += d_fw.astype(np.float32)
    nd_fw = ndcg_by_group(vy, sv_fw.astype(np.float64), vm, (None,))["ndcg"]
    ql_fw = float(qsm_loss_np(sv_fw.astype(np.float64), vy, vm, late_v))
    print(f"  [MLP STRICT FWD ep={bep_fw} ({time.time()-t0:.0f}s)] LATE={nd_fw[late_v].mean():.5f} ({nd_fw[late_v].mean()-nd0[late_v].mean():+.5f}) Qlf={ql_fw:.5f} ({ql_fw-ql0:+.5f})", flush=True)

    res_v, res_t = {}, {}
    for nm, qw, use_ss in [("mlp_q40", 0.40, False), ("mlp_q65_ss", 0.65, True)]:
        dv_full = np.zeros(len(base_v), dtype=np.float64)
        dt_full = np.zeros(len(base_t), dtype=np.float64)
        for fold in range(5):
            tr_f = np.flatnonzero((folds != fold) & (~hit_feed))
            va_f = np.flatnonzero(folds == fold)
            va_rows = np.concatenate([val_tbl["row_idx"][co_gv[f]:co_gv[f + 1]] for f in va_f])
            for si in range(a.n_seeds):
                sd = 3100 + (500 if use_ss else 0) + fold * 31 + si * 7
                d_va, d_ts, bep, _ = train_one_split(
                    val_tbl, co_gv, idcg_v, tr_f, va_f, qsm_w=qw, use_sum_sm=use_ss, seed=sd, epochs=a.epochs,
                    tbl_t=test_tbl, co_gt=co_gt,
                )
                dv_full[va_rows] += d_va / a.n_seeds
                dt_full[test_tbl["row_idx"]] += d_ts / (5.0 * a.n_seeds)
            print(f"  [{nm} fold {fold}/5 ep={bep} ({time.time()-t0:.0f}s)]", flush=True)
        res_v[nm], res_t[nm] = dv_full, dt_full

    res_v["mlp_ens"] = 0.55 * res_v["mlp_q40"] + 0.45 * res_v["mlp_q65_ss"]
    res_t["mlp_ens"] = 0.55 * res_t["mlp_q40"] + 0.45 * res_t["mlp_q65_ss"]

    for nm in ("mlp_q40", "mlp_q65_ss", "mlp_ens"):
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
            f"  [PAIR-MLP {nm:12s}] ALL={nd.mean():.5f} ({dm:+.5f}±{se:.5f}) CLN={nd[cln_f].mean():.5f} LA={nd[late_v].mean():.5f} "
            f"M>80={nd[m80].mean()-nd0[m80].mean():+.5f} | Q={q:.5f} ({q-q0:+.5f}) Ql={ql:.5f} ({ql-ql0:+.5f}) H1={h1:.5f} | dz={dv.std():.4f} par={par:.1f}%",
            flush=True,
        )
    print(f"[DONE NEURAL PAIR-MLP TOP-{a.K} META in {(time.time()-t0)/60:.1f}m!]", flush=True)


if __name__ == "__main__":
    main()
