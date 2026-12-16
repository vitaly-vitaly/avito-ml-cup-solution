"""Train 2 Extra Zero-Val-Leak LIVE-GRAPH Families on train_292k to Upgrade LG_eq3 -> 5-Paradigm LG_5P!

Adds:
  1. LG_XGB_lg63   (lossguide leaf-wise XGBoost max_leaves=63, 2 seeds, Stage-A absorbed)
  2. LG_Neural_QSM (PyTorch SwiGLU-TabM-K4 residual trained with exact listwise QuerySoftMax on intact
                    positive train_292k feeds + Stage-A baseline + exact null-subtraction f(lg36, ctx) - f(0, ctx)!)

100% zero val labels! Reuses exact same Stage-A 3-window OOF absorber & train_292k_lg36.npy cache!
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_v047b_gate import NN
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.exp_counter_physics import build_context
from tools.f5_future import raw_column
from tools.make_sub_v043 import fc
from tools.train_counter_v11_cavity_gpu import assign_outage_clean_windows
from tools.train_counter_v12_clean_cpu import load_clean_extra_ctx
from tools.train_live_graph_cpu import build_v049_clean_vt, build_vt_ctx, compute_f5_summary_cols

BASE = Path("/data/avito_v049_cpu")
GK = Path("runs/v042/causal_292k_graph_ev")
LG_DIR = BASE / "live_graph"


def malloc_trim():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


class TabMResBlock(nn.Module):
    """Lightweight BatchEnsemble K-head SwiGLU residual block for smooth cosine x rate physics."""

    def __init__(self, d: int, k: int = 4, drop: float = 0.10):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.r1 = nn.Parameter(torch.ones(k, d))
        self.fc1 = nn.Linear(d, d * 2)
        self.s1 = nn.Parameter(torch.ones(k, d))
        self.fc2 = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, K, D]
        h = self.norm(x) * self.r1.unsqueeze(0)
        u, v = self.fc1(h).chunk(2, dim=-1)
        h = F.silu(u) * v * self.s1.unsqueeze(0)
        h = self.drop(self.fc2(h))
        return x + h


class LiveGraphNeuralQSM(nn.Module):
    """Smooth TabM-K4 SwiGLU Residual Network with exact null-invariance via f(lg, ctx) - f(0, ctx)."""

    def __init__(self, d_in: int, d_hid: int = 160, k: int = 4, n_blocks: int = 2):
        super().__init__()
        self.k = k
        self.in_scale = nn.Parameter(torch.ones(k, d_in))
        self.in_proj = nn.Linear(d_in, d_hid)
        self.blocks = nn.ModuleList([TabMResBlock(d_hid, k=k, drop=0.10) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(d_hid)
        self.heads = nn.Parameter(torch.zeros(k, d_hid))
        self.bias = nn.Parameter(torch.zeros(k))

    def forward_raw(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, d_in] -> returns [B, K]
        h = x.unsqueeze(1) * self.in_scale.unsqueeze(0)
        h = F.silu(self.in_proj(h))
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)
        return (h * self.heads.unsqueeze(0)).sum(dim=-1) + self.bias.unsqueeze(0)

    def forward(self, x: torch.Tensor, x_null: torch.Tensor) -> torch.Tensor:
        return self.forward_raw(x) - self.forward_raw(x_null)


def qsm_loss_batch_k(logits_k: torch.Tensor, base: torch.Tensor, y: torch.Tensor, gid: torch.Tensor, n_g: int) -> torch.Tensor:
    """Vectorized QuerySoftMax loss averaged across K TabM heads for a batch of intact feeds."""
    # logits_k: [N, K], base: [N], y: [N], gid: [N] in [0..n_g-1]
    s = base.unsqueeze(1) + logits_k  # [N, K]
    # Group max for numerical stability
    g_max = torch.full((n_g, s.shape[1]), -1e9, device=s.device, dtype=s.dtype)
    g_max.scatter_reduce_(0, gid.unsqueeze(1).expand_as(s), s, reduce="amax", include_self=True)
    s_sh = s - g_max[gid]
    es = torch.exp(s_sh)
    g_sum = torch.zeros((n_g, s.shape[1]), device=s.device, dtype=s.dtype)
    g_sum.index_add_(0, gid, es)
    log_p = s_sh - torch.log(g_sum[gid].clamp_min(1e-12))
    # Normalize each group's positives to sum to 1 (matching qsm_loss_np)
    g_pos = torch.zeros(n_g, device=s.device, dtype=s.dtype)
    g_pos.index_add_(0, gid, y)
    yp = y / g_pos[gid].clamp_min(1.0)
    return -(yp.unsqueeze(1) * log_p).sum() / (float(n_g) * float(s.shape[1]))


def train_neural_lg_qsm(
    X_cb: np.ndarray,
    y_cb: np.ndarray,
    fid_cb: np.ndarray,
    oof_a_cb: np.ndarray,
    X_val: np.ndarray,
    X_val_n: np.ndarray,
    X_tst: np.ndarray,
    X_tst_n: np.ndarray,
    n_lg: int = 36,
    n_threads: int = 20,
    seeds: tuple[int, ...] = (36501, 36502),
) -> tuple[np.ndarray, np.ndarray]:
    torch.set_num_threads(n_threads)
    # Filter to intact positive feeds (cnt >= 2, pos > 0)
    _, grp_st, grp_cnt = np.unique(fid_cb, return_index=True, return_counts=True)
    grp_pos = np.add.reduceat(y_cb, grp_st)
    ok_g = (grp_pos > 0) & (grp_cnt >= 2)
    ok_ids = np.flatnonzero(ok_g)
    # Cap at ~3.5M rows (~38k positive feeds) for crisp 5-minute CPU training
    cs = np.cumsum(grp_cnt[ok_ids])
    n_keep_g = int(np.searchsorted(cs, 3_500_000))
    ok_ids = ok_ids[: max(n_keep_g, 1000)]
    g_starts = grp_st[ok_ids]
    g_lens = grp_cnt[ok_ids]
    n_feeds = len(ok_ids)

    # Fit robust standardization (median/IQR or mean/std clipped) on train rows ONLY!
    # Keep ZERO mapped to ZERO for LG columns (0..n_lg-1) so null invariance is exact!
    sel_sample = X_cb[g_starts[0] : g_starts[-1] + g_lens[-1] : 7]
    mu = np.zeros(X_cb.shape[1], dtype=np.float32)
    sd = np.ones(X_cb.shape[1], dtype=np.float32)
    for j in range(X_cb.shape[1]):
        col = np.nan_to_num(sel_sample[:, j], nan=0.0, posinf=0.0, neginf=0.0)
        if j < n_lg:
            # Zero-preserving scaling for LG36!
            mu[j] = 0.0
            sd[j] = float(np.sqrt(np.mean(col * col))) + 1e-5
        else:
            mu[j] = float(col.mean())
            sd[j] = float(col.std()) + 1e-5

    def norm_mat(M: np.ndarray) -> np.ndarray:
        Z = np.nan_to_num(M, nan=0.0, posinf=0.0, neginf=0.0)
        Z = (Z - mu) / sd
        return np.clip(Z, -6.0, 6.0).astype(np.float32)

    # Pre-normalize contiguous feed rows
    keep_rows = np.concatenate([np.arange(s, s + ln, dtype=np.int64) for s, ln in zip(g_starts, g_lens)])
    Xn_tr = norm_mat(X_cb[keep_rows])
    yn_tr = y_cb[keep_rows].astype(np.float32)
    bn_tr = oof_a_cb[keep_rows].astype(np.float32)
    co_f = np.r_[0, np.cumsum(g_lens, dtype=np.int64)]

    Xn_v, Xn_vn = norm_mat(X_val), norm_mat(X_val_n)
    Xn_t, Xn_tn = norm_mat(X_tst), norm_mat(X_tst_n)

    dv_acc = np.zeros(len(X_val), dtype=np.float64)
    dt_acc = np.zeros(len(X_tst), dtype=np.float64)

    for sd_i in seeds:
        ts0 = time.time()
        torch.manual_seed(sd_i)
        rng = np.random.default_rng(sd_i)
        model = LiveGraphNeuralQSM(d_in=X_cb.shape[1], d_hid=160, k=4, n_blocks=2)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-2)
        epochs = 6
        batch_feeds = 256
        n_steps = epochs * ((n_feeds + batch_feeds - 1) // batch_feeds)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)

        model.train()
        for ep in range(epochs):
            perm = rng.permutation(n_feeds)
            loss_sum = 0.0
            nb = 0
            for b0 in range(0, n_feeds, batch_feeds):
                bf = perm[b0 : b0 + batch_feeds]
                r_idx = np.concatenate([np.arange(co_f[i], co_f[i + 1], dtype=np.int64) for i in bf])
                lens_b = g_lens[bf]
                gid_b = np.repeat(np.arange(len(bf), dtype=np.int64), lens_b)
                xb = torch.from_numpy(Xn_tr[r_idx])
                xbn = xb.clone()
                xbn[:, :n_lg] = 0.0
                yb = torch.from_numpy(yn_tr[r_idx])
                bb = torch.from_numpy(bn_tr[r_idx])
                gb = torch.from_numpy(gid_b)
                opt.zero_grad(set_to_none=True)
                out_k = model(xb, xbn)
                loss = qsm_loss_batch_k(out_k, bb, yb, gb, len(bf))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
                loss_sum += float(loss.item())
                nb += 1
            if ep in (0, 2, epochs - 1):
                print(f"    [LG_Neural_QSM sd={sd_i} ep={ep+1}/{epochs}] qsm={loss_sum/max(1,nb):.5f} ({time.time()-ts0:.1f}s)", flush=True)

        model.eval()
        with torch.no_grad():
            def pred_chunks(A_m, A_n, bs=65536):
                res = np.empty(len(A_m), dtype=np.float64)
                for i in range(0, len(A_m), bs):
                    xm = torch.from_numpy(A_m[i : i + bs])
                    xn = torch.from_numpy(A_n[i : i + bs])
                    res[i : i + bs] = model(xm, xn).mean(dim=-1).numpy()
                return res

            dv_acc += pred_chunks(Xn_v, Xn_vn) / len(seeds)
            dt_acc += pred_chunks(Xn_t, Xn_tn) / len(seeds)

    return dv_acc, dt_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=LG_DIR / "models")
    ap.add_argument("--neg-keep", type=float, default=0.15)
    ap.add_argument("--cb-feeds", type=int, default=100000)
    ap.add_argument("--threads", type=int, default=24)
    args = ap.parse_args()

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. Exact same train_292k assembly & Stage-A 3-window OOF absorber as train_live_graph_cpu.py!
    feeds = np.load(GK / "feeds_292k.npy").astype(np.int64)
    m_tr = np.load(BASE / "train_292k_m.npy").astype(np.int32)
    y_tr = np.load(BASE / "train_292k_y.npy").astype(np.float32)
    shard_f = np.load(LG_DIR / "train_292k_shard_f.npy").astype(np.int32)
    s_mr3 = fc(np.load(BASE / "neural_292k/train_292k_MR3.npy").astype(np.float64), m_tr)
    s_dir = fc(np.load(BASE / "neural_292k/train_292k_DIR2.npy").astype(np.float64), m_tr)
    s_raw = fc(0.55 * (s_mr3 / (float(s_mr3.std()) + 1e-8)) + 0.45 * (s_dir / (float(s_dir.std()) + 1e-8)), m_tr)
    del s_mr3, s_dir

    def load_tr(n):
        return np.load(NN / "train" / f"{n}.npy", mmap_mode="r")
    m_all = np.asarray(load_tr("m"))
    h_all = np.asarray(load_tr("h"))
    ts_all = np.asarray(load_tr("timestamp")).astype(np.int64)
    co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    ts_f = ts_all[feeds]
    win_f, _ = assign_outage_clean_windows(ts_f)
    keep_f = win_f >= 0
    rows_all = np.concatenate([np.arange(co_all[f], co_all[f + 1], dtype=np.int64) for f in feeds])
    row_keep = np.repeat(keep_f, m_tr)
    m_fk, ts_fk, win_fk, sh_fk, h_fk = m_tr[keep_f], ts_f[keep_f], win_f[keep_f], shard_f[keep_f], h_all[feeds[keep_f]]
    rows_k = rows_all[row_keep]
    s_raw_k = s_raw[row_keep]
    y_r = y_tr[row_keep]
    del rows_all, s_raw

    n_rows = len(rows_k)
    m_r = np.repeat(m_fk, m_fk).astype(np.float64)
    ts_r = np.repeat(ts_fk, m_fk)
    win_r = np.repeat(win_fk, m_fk)
    sh_r = np.repeat(sh_fk, m_fk)
    h_r = np.log1p(np.repeat(h_fk.astype(np.float32), m_fk))
    fid_r = np.repeat(np.arange(len(m_fk), dtype=np.int32), m_fk)
    item_r = np.asarray(load_tr("item_id")[rows_k])
    cat_r = np.asarray(load_tr("category_id")[rows_k])
    st_ic_r = np.asarray(load_tr("st_ic")[rows_k])
    st_ip_r = np.asarray(load_tr("st_ip")[rows_k])
    f4_r = raw_column("train", "f4")[rows_k]
    f5_r = raw_column("train", "f5")[rows_k]
    fr_r = (st_ic_r == 0).astype(np.float32)

    Xc = np.column_stack([s_raw_k, np.log(m_r), np.ones(n_rows)])
    w_cal = minimize(
        lambda w, x=Xc[::5], y=y_r[::5]: np.mean(np.logaddexp(0.0, x @ w) - y * (x @ w)),
        [1.1, -0.2, -3.5],
        method="BFGS",
    ).x
    tr_init = (Xc @ w_cal).astype(np.float64)
    del Xc, s_raw_k

    ws_r = win_r.astype(np.int64) * 10 + sh_r.astype(np.int64)
    f5_sum_r = compute_f5_summary_cols(item_r, ts_r, f5_r, f4_r, ws_r)
    extra_ctx_r = load_clean_extra_ctx("train_292k")[row_keep]
    ctx_r = np.hstack([
        build_context(
            ts_r, cat_r, st_ic_r, st_ip_r,
            np.asarray(load_tr("pq_u")[rows_k]), np.asarray(load_tr("pq_t1")[rows_k]), np.asarray(load_tr("pq_tx")[rows_k]),
            tr_init, m_fk,
        ),
        extra_ctx_r, f5_sum_r, h_r[:, None], fr_r[:, None],
    ]).astype(np.float32)
    del row_keep, item_r, cat_r, st_ic_r, st_ip_r, f4_r, f5_r, f5_sum_r, extra_ctx_r, h_r, fr_r, ts_r, m_r, ws_r, sh_r, rows_k
    malloc_trim()

    lg_tr_all = np.load(LG_DIR / "train_292k_lg36.npy", mmap_mode="r")
    co_292 = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]
    keep_row_idx = np.concatenate([np.arange(co_292[i], co_292[i + 1], dtype=np.int64) for i in np.flatnonzero(keep_f)])
    lg_r = np.asarray(lg_tr_all[keep_row_idx], dtype=np.float32)
    del lg_tr_all, keep_row_idx
    active_r = (lg_r[:, 0] > 0.0) | (lg_r[:, 11] > 0.0)

    rng = np.random.default_rng(2026360)
    keep_bce = active_r | (rng.random(n_rows) < args.neg_keep)
    w_bce = np.where(active_r[keep_bce], 1.0, 1.0 / args.neg_keep).astype(np.float32)
    n_lg = 36
    X_bce = np.hstack([lg_r[keep_bce], ctx_r[keep_bce]]).astype(np.float32)
    y_bce = y_r[keep_bce]
    i_bce = tr_init[keep_bce]
    win_bce = win_r[keep_bce]

    rng_cb = np.random.default_rng(2026361)
    cb_sel_f = np.sort(rng_cb.choice(len(m_fk), size=min(args.cb_feeds, len(m_fk)), replace=False))
    cb_feed_mask = np.zeros(len(m_fk), dtype=bool)
    cb_feed_mask[cb_sel_f] = True
    cb_row_mask = np.repeat(cb_feed_mask, m_fk)
    X_cb = np.hstack([lg_r[cb_row_mask], ctx_r[cb_row_mask]]).astype(np.float32)
    y_cb = y_r[cb_row_mask]
    i_cb = tr_init[cb_row_mask]
    win_cb = win_r[cb_row_mask]
    fid_cb = fid_r[cb_row_mask]
    del lg_r, ctx_r, y_r, tr_init, win_r, fid_r, active_r, keep_bce, cb_row_mask
    malloc_trim()

    # 2. Stage-A 3-window OOF absorber
    oof_a_bce = np.empty(len(y_bce), dtype=np.float64)
    oof_a_cb = np.empty(len(y_cb), dtype=np.float64)
    p_a = dict(
        objective="binary:logistic", tree_method="hist", device="cpu", nthread=args.threads,
        learning_rate=0.04, max_depth=5, min_child_weight=100.0, subsample=0.8,
        colsample_bytree=0.8, reg_lambda=50.0, max_bin=256,
    )
    t_sa = time.time()
    for w in (1, 2, 3):
        tr, te = win_bce != w, win_bce == w
        dtr = xgb.QuantileDMatrix(np.ascontiguousarray(X_bce[tr, n_lg:]), label=y_bce[tr], base_margin=i_bce[tr], weight=w_bce[tr])
        bst_a = xgb.train({**p_a, "seed": 3640 + w}, dtr, num_boost_round=300)
        del dtr
        oof_a_bce[te] = i_bce[te] + bst_a.predict(xgb.DMatrix(np.ascontiguousarray(X_bce[te, n_lg:])), output_margin=True)
        te_cb = win_cb == w
        if te_cb.any():
            oof_a_cb[te_cb] = i_cb[te_cb] + bst_a.predict(xgb.DMatrix(np.ascontiguousarray(X_cb[te_cb, n_lg:])), output_margin=True)
        del bst_a
        malloc_trim()
    print(f"[LG_v2] Stage-A done in {time.time()-t_sa:.1f}s", flush=True)
    del i_bce, win_bce, i_cb, win_cb
    malloc_trim()

    # 3. Build val & test matrices
    V = build_v049_clean_vt()
    A = V["A"]
    y_v, m_v, m_t, pub_r, fr_t = A["y_v"], A["m_v"], A["m_t"], A["pub_r"], A["fr_t"]
    _, _, late_v = val_splits(str(NN))
    lg_v = np.load(LG_DIR / "val_lg36.npy").astype(np.float32)
    lg_t = np.load(LG_DIR / "test_lg36.npy").astype(np.float32)
    ctx_v = build_vt_ctx("val", V["val_raw_init"], m_v)
    ctx_t = build_vt_ctx("test", V["test_raw_init"], m_t)
    X_val = np.hstack([lg_v, ctx_v]).astype(np.float32)
    X_val_n = np.hstack([np.zeros_like(lg_v), ctx_v]).astype(np.float32)
    X_tst = np.hstack([lg_t, ctx_t]).astype(np.float32)
    X_tst_n = np.hstack([np.zeros_like(lg_t), ctx_t]).astype(np.float32)
    act_v = (lg_v[:, 0] > 0.0) | (lg_v[:, 11] > 0.0)
    act_t = (lg_t[:, 0] > 0.0) | (lg_t[:, 11] > 0.0)
    del lg_v, lg_t, ctx_v, ctx_t
    malloc_trim()

    vc_ref, tc_ref = V["vc"], V["tc"]
    nd_ref = ndcg_by_group(y_v, vc_ref, m_v, (None,))["ndcg"]
    q_ref = qsm_loss_np(vc_ref, y_v, m_v, m_v > 0)

    def eval_lg(tag: str, dv: np.ndarray, dt: np.ndarray, alpha: float = 0.50):
        nd = ndcg_by_group(y_v, vc_ref + alpha * dv, m_v, (None,))["ndcg"]
        q = qsm_loss_np(vc_ref + alpha * dv, y_v, m_v, m_v > 0)
        fl = audit_top1_flips_pub(fc(tc_ref + alpha * dt, m_t), tc_ref, m_t, V["pub_f"], V["f5_t"], A["cp5_t"], fr_t)
        print(
            f"  [{tag:18s} a={alpha:.2f}] dALL={nd.mean()-nd_ref.mean():+.5f} late={nd[late_v].mean()-nd_ref[late_v].mean():+.5f} "
            f"dQ={q-q_ref:+.5f} | sd(act) v/tp/pr={dv[act_v].std():.4f}/{dt[pub_r&act_t].std():.4f}/{dt[(~pub_r)&act_t].std():.4f} "
            f"| flips={fl['flips']}(df5={fl['df5']:+.4f},dcp={fl['dcp']:+.4f},dfr={fl['dfr']:+.2f}%)",
            flush=True,
        )

    # 4a. Family 4: XGBoost Lossguide leaf-wise (max_leaves=63, 2 seeds!)
    t1 = time.time()
    dtr = xgb.QuantileDMatrix(X_bce, label=y_bce, base_margin=oof_a_bce, weight=w_bce, max_bin=256)
    dval, dval_n = xgb.DMatrix(X_val), xgb.DMatrix(X_val_n)
    dtst, dtst_n = xgb.DMatrix(X_tst), xgb.DMatrix(X_tst_n)
    p_lg = dict(
        objective="binary:logistic", tree_method="hist", device="cpu", nthread=args.threads,
        grow_policy="lossguide", max_leaves=63, max_depth=0, learning_rate=0.03,
        min_child_weight=140.0, subsample=0.8, colsample_bytree=0.75,
        reg_lambda=55.0, reg_alpha=5.0, max_bin=256,
    )
    dv_lg = np.zeros(len(y_v), dtype=np.float64)
    dt_lg = np.zeros(len(X_tst), dtype=np.float64)
    for sd in (36401, 36402):
        bst = xgb.train({**p_lg, "seed": sd}, dtr, num_boost_round=750)
        dv_lg += (bst.predict(dval, output_margin=True) - bst.predict(dval_n, output_margin=True)) / 2.0
        dt_lg += (bst.predict(dtst, output_margin=True) - bst.predict(dtst_n, output_margin=True)) / 2.0
        del bst
    dv_lg = np.where(act_v, dv_lg, 0.0)
    dt_lg = np.where(act_t, dt_lg, 0.0)
    np.save(args.out / "val_LG_XGB_lg63.npy", dv_lg.astype(np.float32))
    np.save(args.out / "test_LG_XGB_lg63.npy", dt_lg.astype(np.float32))
    print(f"[LG_v2] XGB_lg63 done in {time.time()-t1:.1f}s", flush=True)
    eval_lg("LG_XGB_lg63", dv_lg, dt_lg, alpha=0.50)
    del dtr, dval, dval_n, dtst, dtst_n, X_bce, y_bce, w_bce, oof_a_bce
    malloc_trim()

    # 4b. Family 5: PyTorch Smooth SwiGLU-TabM-K4 Listwise QuerySoftMax (2 seeds!)
    t2 = time.time()
    dv_nn, dt_nn = train_neural_lg_qsm(
        X_cb, y_cb, fid_cb, oof_a_cb, X_val, X_val_n, X_tst, X_tst_n,
        n_lg=n_lg, n_threads=args.threads, seeds=(36501, 36502),
    )
    dv_nn = np.where(act_v, dv_nn, 0.0)
    dt_nn = np.where(act_t, dt_nn, 0.0)
    np.save(args.out / "val_LG_Neural_QSM.npy", dv_nn.astype(np.float32))
    np.save(args.out / "test_LG_Neural_QSM.npy", dt_nn.astype(np.float32))
    print(f"[LG_v2] Neural_QSM done in {time.time()-t2:.1f}s", flush=True)
    eval_lg("LG_Neural_QSM", dv_nn, dt_nn, alpha=0.50)
    eval_lg("LG_Neural_QSM", dv_nn, dt_nn, alpha=0.80)

    # Evaluate 5-Paradigm Grand Ensemble!
    gx_v, gx_t = np.load(args.out / "val_LG_XGB_d6.npy").astype(np.float64), np.load(args.out / "test_LG_XGB_d6.npy").astype(np.float64)
    gl_v, gl_t = np.load(args.out / "val_LG_LGB_BCE.npy").astype(np.float64), np.load(args.out / "test_LG_LGB_BCE.npy").astype(np.float64)
    gc_v, gc_t = np.load(args.out / "val_LG_CB_QSM_d6.npy").astype(np.float64), np.load(args.out / "test_LG_CB_QSM_d6.npy").astype(np.float64)
    dv_5p = 0.22 * gx_v + 0.18 * dv_lg + 0.18 * gl_v + 0.20 * gc_v + 0.22 * dv_nn
    dt_5p = 0.22 * gx_t + 0.18 * dt_lg + 0.18 * gl_t + 0.20 * gc_t + 0.22 * dt_nn
    np.save(args.out / "val_LG_5P_ENS.npy", dv_5p.astype(np.float32))
    np.save(args.out / "test_LG_5P_ENS.npy", dt_5p.astype(np.float32))
    print("\n=== 5-PARADIGM LIVE-GRAPH GRAND ENSEMBLE (ZERO VAL LABELS!) ===", flush=True)
    for a in (0.35, 0.45, 0.55, 0.65):
        eval_lg("LG_5P_ENS", dv_5p, dt_5p, alpha=a)
    print(f"\n[LG_v2] Complete in {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
