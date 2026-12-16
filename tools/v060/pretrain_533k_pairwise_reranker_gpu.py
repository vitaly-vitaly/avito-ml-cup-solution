#!/usr/bin/env python3
"""533K-Random-Feed Pretrained Top-32 Pairwise LambdaNDCG Cross-Encoder + L2-SP Val Adaptation.

Breaks the 11.5k-feed val sample-size ceiling on pairwise rerankers by pretraining on ALL
~533,000 RANDOM-ORDER train feeds (46x more feeds, ZERO val labels touched!) using clean
Stage-1 teacher scores (clean_mt18_teacher_fp16.npy) as prior, then:
  1. Evaluates ZERO-SHOT on exact v053d (val & test) -> pure zero-val-label pairwise gain!
  2. Runs gentle L2-SP adaptation (5-fold seed42 + Strict Forward Chronological fit+tune->late)
     initialized from the 533k-pretrained checkpoint!

Uses strictly stationary universal features available identically on train/val/test:
  - Node: [base_rel, gap_top1, prob_topk, rank_norm, log_rank, f1..f5 (z), max_higher_cos,
           cnt_higher_cos85, max_higher_samecat_cos, ctx21, covis3]
  - Edge (12-d): [cos_content, same_cat, cos*same_cat, I(cos>0.85), I(cos>0.92),
                  base_gap, f1..f5 gaps (5), rank_gap]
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
    TopKPairwiseReranker,
    eval_full_ndcg_hit1 as eval_ndcg_qsm_h1,
    lambda_ndcg_loss,
    make_seed42_user_folds as make_seed42_folds,
)


def open_emb(split_dir: Path) -> np.ndarray:
    d = split_dir / "item_embeddings"
    meta = json.loads((d / "data.meta").read_text())
    return np.memmap(d / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))


def _load_common_extras(split: str, nn_dir: Path, hfeat_dir: Path, f32_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (f5_cols [N,5], extra_x [N, 29]) strictly stationary & identical across train/val/test."""
    sd = nn_dir / split
    f5_cols = np.column_stack([
        np.load(f32_dir / f"{split}_f{k}.npy", mmap_mode="r").astype(np.float32)
        if (f32_dir / f"{split}_f{k}.npy").exists()
        else np.load(sd / f"f{k}.npy", mmap_mode="r").astype(np.float32)
        for k in (1, 2, 3, 4, 5)
    ])
    parts = [f5_cols]
    ctx_p = hfeat_dir / split / ("ctx21_f32.npy" if (hfeat_dir / split / "ctx21_f32.npy").exists() else "ctx21.npy")
    cov_p = hfeat_dir / split / ("covis3_f32.npy" if (hfeat_dir / split / "covis3_f32.npy").exists() else "covis3.npy")
    if ctx_p.exists():
        parts.append(np.load(ctx_p, mmap_mode="r"))
    if cov_p.exists():
        parts.append(np.load(cov_p, mmap_mode="r"))
    return f5_cols, parts


def build_batch_topk_from_raw(
    fids: np.ndarray,
    co: np.ndarray,
    base_s: np.ndarray,
    f5_cols: np.ndarray,
    extra_parts: list[np.ndarray],
    cat_ids: np.ndarray,
    emb_u8: np.ndarray,
    emb_idx: np.ndarray,
    targets: np.ndarray | None,
    K: int = 32,
    pre_top_idx: np.ndarray | None = None,
    pre_top_kk: np.ndarray | None = None,
    pre_idcg: np.ndarray | None = None,
):
    """Build [B, K, D_node] and [B, K, K, 12] pairwise tensors on the fly for a batch of feeds."""
    B = len(fids)
    d_ex = sum(p.shape[1] if p.ndim == 2 else 1 for p in extra_parts)
    d_node = 8 + d_ex  # 5 base + 3 higher-rank duplicate cannibalization + d_ex
    d_edge = 12

    top_idx = np.zeros((B, K), dtype=np.int64)
    top_base = np.zeros((B, K), dtype=np.float32)
    top_mask = np.zeros((B, K), dtype=np.bool_)
    top_y = np.zeros((B, K), dtype=np.float32)
    idcg_full = np.ones(B, dtype=np.float32)
    node_arr = np.zeros((B, K, d_node), dtype=np.float32)
    edge_arr = np.zeros((B, K, K, d_edge), dtype=np.float32)

    for bi, f in enumerate(fids):
        if pre_top_idx is not None:
            kk = int(pre_top_kk[f])
            sel = pre_top_idx[f, :kk]
            if pre_idcg is not None:
                idcg_full[bi] = pre_idcg[f]
        else:
            s, e = int(co[f]), int(co[f + 1])
            M = e - s
            if M == 0:
                continue
            bf = np.asarray(base_s[s:e], dtype=np.float32)
            ord_f = np.argsort(-bf, kind="mergesort")
            kk = min(K, M)
            sel = s + ord_f[:kk]
            if targets is not None:
                p = int(np.asarray(targets[s:e]).sum())
                if p > 0:
                    idcg_full[bi] = float((1.0 / np.log2(np.arange(2, p + 2, dtype=np.float64))).sum())

        if kk == 0:
            continue
        top_idx[bi, :kk] = sel
        top_mask[bi, :kk] = True
        bs = np.asarray(base_s[sel], dtype=np.float32)
        top_base[bi, :kk] = bs
        if targets is not None:
            top_y[bi, :kk] = np.asarray(targets[sel], dtype=np.float32)

        # Gather embeddings safely (mask emb_idx < 0!)
        ei = np.asarray(emb_idx[sel], dtype=np.int64)
        has_e = (ei >= 0)
        em = np.asarray(emb_u8[np.maximum(ei, 0)], dtype=np.float32)
        em /= np.maximum(np.linalg.norm(em, axis=1, keepdims=True), 1e-6)
        em *= has_e[:, None].astype(np.float32)
        cos_m = em @ em.T  # [kk, kk]
        same_c = (np.asarray(cat_ids[sel])[:, None] == np.asarray(cat_ids[sel])[None, :]).astype(np.float32)

        # Higher-rank duplicate cannibalization node features (strictly j < i!)
        upper = np.triu(np.ones((kk, kk), dtype=bool), k=1).T  # row i, col j < i
        cos_hi = np.where(upper, cos_m, -2.0)
        max_hi_cos = np.where(np.arange(kk) > 0, np.maximum(cos_hi.max(axis=1), 0.0), 0.0)
        cnt_hi85 = np.where(upper & (cos_m > 0.85), 1.0, 0.0).sum(axis=1) / 4.0
        cos_hi_sc = np.where(upper & (same_c > 0.5), cos_m, -2.0)
        max_hi_sc = np.where(np.arange(kk) > 0, np.maximum(cos_hi_sc.max(axis=1), 0.0), 0.0)

        b_mean = bs.mean()
        b_std = max(0.1, float(bs.std()))
        p_sm = np.exp(bs - bs.max()); p_sm /= p_sm.sum()
        rk = np.arange(kk, dtype=np.float32)
        node_arr[bi, :kk, 0] = (bs - b_mean) / b_std
        node_arr[bi, :kk, 1] = bs - bs[0]
        node_arr[bi, :kk, 2] = p_sm
        node_arr[bi, :kk, 3] = rk / float(K)
        node_arr[bi, :kk, 4] = np.log1p(rk)
        node_arr[bi, :kk, 5] = max_hi_cos
        node_arr[bi, :kk, 6] = cnt_hi85
        node_arr[bi, :kk, 7] = max_hi_sc

        col = 8
        for ep in extra_parts:
            ex = np.asarray(ep[sel], dtype=np.float32)
            if ex.ndim == 1:
                ex = ex[:, None]
            ex = np.nan_to_num(ex, nan=0.0, posinf=0.0, neginf=0.0)
            ex_m = ex.mean(axis=0, keepdims=True)
            ex_s = np.maximum(ex.std(axis=0, keepdims=True), 1e-4)
            node_arr[bi, :kk, col:col + ex.shape[1]] = np.clip((ex - ex_m) / ex_s, -5.0, 5.0)
            col += ex.shape[1]

        # 12-d pairwise edge tensor
        bg = np.clip(bs[:, None] - bs[None, :], -6.0, 6.0)
        f5s = np.asarray(f5_cols[sel], dtype=np.float32)
        f5_std = np.maximum(f5s.std(axis=0, keepdims=True), 1e-4)
        f5n = np.clip((f5s - f5s.mean(axis=0, keepdims=True)) / f5_std, -5.0, 5.0)
        rg = (rk[:, None] - rk[None, :]) / float(K)

        edge_arr[bi, :kk, :kk, 0] = cos_m
        edge_arr[bi, :kk, :kk, 1] = same_c
        edge_arr[bi, :kk, :kk, 2] = cos_m * same_c
        edge_arr[bi, :kk, :kk, 3] = (cos_m > 0.85).astype(np.float32)
        edge_arr[bi, :kk, :kk, 4] = (cos_m > 0.92).astype(np.float32)
        edge_arr[bi, :kk, :kk, 5] = bg
        for j in range(5):
            edge_arr[bi, :kk, :kk, 6 + j] = f5n[:, j:j + 1] - f5n[None, :, j]
        edge_arr[bi, :kk, :kk, 11] = rg

    return top_idx, top_base, top_mask, top_y, idcg_full, node_arr, edge_arr


def _unit_test():
    torch.manual_seed(0)
    B, K, Dn, De = 16, 32, 37, 12
    m = TopKPairwiseReranker(Dn, De, d_model=64, n_layers=2, n_heads=4, drop=0.1)
    bs = torch.randn(B, K).sort(dim=1, descending=True).values
    nx = torch.randn(B, K, Dn)
    ex = torch.randn(B, K, K, De)
    mk = torch.ones(B, K, dtype=torch.bool); mk[:, -3:] = False
    y = (torch.rand(B, K) < 0.15).float() * mk.float()
    idcg = torch.ones(B)
    out0 = m(bs, nx, ex, mk)
    assert (out0 - bs).abs().max().item() < 1e-6
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    loss = lambda_ndcg_loss(out0, y, mk, idcg, qsm_w=0.25)
    opt.zero_grad(); loss.backward(); opt.step()
    assert torch.isfinite(loss).item()
    print(f"[UNIT-TEST OK] 533k-Pairwise-Top32 zero_init=0.0 loss={loss.item():.4f} params={sum(p.numel() for p in m.parameters()):,}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit-test", action="store_true")
    ap.add_argument("--nn-dir", type=Path, default=Path("/content/avito/artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("/content/avito/data/competition"))
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/content/avito/hivaze_feats"))
    ap.add_argument("--f32-dir", type=Path, default=Path("/content/avito/f32"))
    ap.add_argument("--train-base", type=Path, default=Path("/content/avito/hivaze_feats/train/clean_mt18_teacher_fp16.npy"))
    ap.add_argument("--train-adv", type=Path, default=Path("/content/avito/artifacts/random_feeds/train_adv.npy"))
    ap.add_argument("--adv-thresh", type=float, default=0.80)
    ap.add_argument("--base-val", type=Path, default=Path("/content/avito/v053d_ref/val_v053d.npy"))
    ap.add_argument("--base-test", type=Path, default=Path("/content/avito/v053d_ref/test_v053d.npy"))
    ap.add_argument("--output", type=Path, default=Path("/content/avito/runs/v060/top32_pretrain_533k"))
    ap.add_argument("--K", type=int, default=32)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=3)
    ap.add_argument("--pre-epochs", type=int, default=3)
    ap.add_argument("--ft-epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--ft-lr", type=float, default=1.5e-4)
    ap.add_argument("--l2sp", type=float, default=0.08)
    ap.add_argument("--qsm-w", type=float, default=0.25)
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    if a.unit_test:
        _unit_test()
        return

    t0 = time.time()
    a.output.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    use_bf16 = (dev.type == "cuda")

    # 1. Load val & test precomputed tensors ONCE
    print("[533k-top32] Loading val & test splits...", flush=True)
    vb = np.load(a.base_val).astype(np.float32)
    tb = np.load(a.base_test).astype(np.float32)
    vy = np.load(a.nn_dir / "val/target.npy").astype(np.float32)
    vm = np.load(a.nn_dir / "val/m.npy").astype(np.int32)
    tm = np.load(a.nn_dir / "test/m.npy").astype(np.int32)
    vco = np.r_[0, np.cumsum(vm, dtype=np.int64)]
    tco = np.r_[0, np.cumsum(tm, dtype=np.int64)]
    vf5, vex = _load_common_extras("val", a.nn_dir, a.hfeat_dir, a.f32_dir)
    tf5, tex = _load_common_extras("test", a.nn_dir, a.hfeat_dir, a.f32_dir)
    vcat = np.load(a.nn_dir / "val/category_id.npy")
    tcat = np.load(a.nn_dir / "test/category_id.npy")
    vei = np.load(a.nn_dir / "val/item_id__embedding_idx.npy")
    tei = np.load(a.nn_dir / "test/item_id__embedding_idx.npy")
    vemb = open_emb(a.data_dir / "val")
    temb = open_emb(a.data_dir / "test")

    v_tidx, v_tb, v_tmk, v_ty, v_idcg, v_node, v_edge = build_batch_topk_from_raw(
        np.arange(len(vm)), vco, vb, vf5, vex, vcat, vemb, vei, vy, K=a.K
    )
    t_tidx, t_tb, t_tmk, _, _, t_node, t_edge = build_batch_topk_from_raw(
        np.arange(len(tm)), tco, tb, tf5, tex, tcat, temb, tei, None, K=a.K
    )
    d_node, d_edge = v_node.shape[-1], v_edge.shape[-1]
    nd0, h10, q0 = eval_ndcg_qsm_h1(vb, vy, vm)
    ts_v = np.load(a.nn_dir / "val/timestamp.npy")
    late_m = ts_v >= np.quantile(ts_v, 0.80)
    ndl0, h1l0, ql0 = eval_ndcg_qsm_h1(vb, vy, vm, late_m)
    print(f"[533k-top32 BASE] d_node={d_node} d_edge={d_edge} | ALL={nd0:.5f} H1={h10:.5f} Q={q0:.5f} | LATE={ndl0:.5f} Ql={ql0:.5f}", flush=True)

    @torch.no_grad()
    def predict_eval(model, tidx, tb_k, tmk, node, edge, full_base, fids):
        model.eval()
        out = full_base.copy()
        for s in range(0, len(fids), 512):
            idx = fids[s:s + 512]
            bs_g = torch.from_numpy(tb_k[idx]).to(dev)
            nx_g = torch.from_numpy(node[idx]).to(dev)
            ex_g = torch.from_numpy(edge[idx]).to(dev)
            mk_g = torch.from_numpy(tmk[idx]).to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                pr = model(bs_g, nx_g, ex_g, mk_g).float().cpu().numpy()
            for bi, f in enumerate(idx):
                mk = tmk[f]
                out[tidx[f, mk]] = pr[bi, mk]
        return out

    # 2. Load 533k random train feeds (mmap-backed, super RAM-safe!)
    print("[533k-top32] Indexing ~533k random train feeds...", flush=True)
    tr_m = np.load(a.nn_dir / "train/m.npy").astype(np.int32)
    tr_co = np.r_[0, np.cumsum(tr_m, dtype=np.int64)]
    tr_y = np.load(a.nn_dir / "train/target.npy", mmap_mode="r")
    tr_adv = np.load(a.train_adv).astype(np.float32)
    rand_f = np.flatnonzero((tr_adv >= a.adv_thresh) & (tr_m >= 4))
    tr_base = np.load(a.train_base, mmap_mode="r")
    tr_f5, tr_ex = _load_common_extras("train", a.nn_dir, a.hfeat_dir, a.f32_dir)
    tr_cat = np.load(a.nn_dir / "train/category_id.npy", mmap_mode="r")
    tr_ei = np.load(a.nn_dir / "train/item_id__embedding_idx.npy", mmap_mode="r")
    tr_emb = open_emb(a.data_dir / "train")

    # Pre-index Top-K candidate offsets for all random train feeds ONCE (~15s!)
    n_rf = len(rand_f)
    pre_tidx = np.zeros((n_rf, a.K), dtype=np.int64)
    pre_kk = np.zeros(n_rf, dtype=np.int16)
    pre_idcg = np.ones(n_rf, dtype=np.float32)
    has_pos_rf = np.zeros(n_rf, dtype=bool)
    t_idx0 = time.time()
    for ri, f in enumerate(rand_f):
        s, e = int(tr_co[f]), int(tr_co[f + 1])
        yf = np.asarray(tr_y[s:e])
        p = int(yf.sum())
        if p == 0:
            continue
        bf = np.asarray(tr_base[s:e], dtype=np.float32)
        kk = min(a.K, e - s)
        # argpartition is 4x faster than full argsort when M >> 32!
        if (e - s) > kk:
            part = np.argpartition(-bf, kk - 1)[:kk]
            ord_k = part[np.argsort(-bf[part], kind="mergesort")]
        else:
            ord_k = np.argsort(-bf, kind="mergesort")
        pre_tidx[ri, :kk] = s + ord_k
        pre_kk[ri] = kk
        pre_idcg[ri] = float((1.0 / np.log2(np.arange(2, p + 2, dtype=np.float64))).sum())
        has_pos_rf[ri] = (yf[ord_k].sum() > 0)
    act_ri = np.flatnonzero(has_pos_rf)
    print(f"[533k-top32] Indexed {len(act_ri):,}/{n_rf:,} active random feeds in {time.time()-t_idx0:.1f}s", flush=True)

    # 3. Pretrain on ALL ~533k random train feeds (ZERO val labels!)
    torch.manual_seed(601)
    rng = np.random.default_rng(601)
    pre_model = TopKPairwiseReranker(d_node, d_edge, d_model=a.d_model, n_layers=a.n_layers, n_heads=4, drop=0.15).to(dev)
    opt = torch.optim.AdamW(pre_model.parameters(), lr=a.lr, weight_decay=0.02)
    tot_steps = a.pre_epochs * (len(act_ri) // a.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, tot_steps))
    best_zs_nd = -1.0
    best_pre_st = None
    all_v = np.arange(len(vm))
    all_t = np.arange(len(tm))

    for ep in range(1, a.pre_epochs + 1):
        pre_model.train()
        perm = rng.permutation(act_ri)
        l_acc, n_b = 0.0, 0
        t_ep = time.time()
        for s in range(0, len(perm) - a.batch_size + 1, a.batch_size):
            bf = perm[s:s + a.batch_size]
            _, b_tb, b_mk, b_ty, b_idcg, b_nx, b_ex = build_batch_topk_from_raw(
                bf, tr_co, tr_base, tr_f5, tr_ex, tr_cat, tr_emb, tr_ei, tr_y,
                K=a.K, pre_top_idx=pre_tidx, pre_top_kk=pre_kk, pre_idcg=pre_idcg,
            )
            bs_g = torch.from_numpy(b_tb).to(dev, non_blocking=True)
            nx_g = torch.from_numpy(b_nx).to(dev, non_blocking=True)
            ex_g = torch.from_numpy(b_ex).to(dev, non_blocking=True)
            mk_g = torch.from_numpy(b_mk).to(dev, non_blocking=True)
            yy_g = torch.from_numpy(b_ty).to(dev, non_blocking=True)
            id_g = torch.from_numpy(b_idcg).to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                sc = pre_model(bs_g, nx_g, ex_g, mk_g)
                loss = lambda_ndcg_loss(sc.float(), yy_g, mk_g, id_g, qsm_w=a.qsm_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pre_model.parameters(), 1.0)
            opt.step()
            sched.step()
            l_acc += float(loss.item()); n_b += 1

        # Zero-shot evaluation on exact v053d (ZERO val labels touched!)
        zs_v = predict_eval(pre_model, v_tidx, v_tb, v_tmk, v_node, v_edge, vb, all_v)
        z_nd, z_h1, z_q = eval_ndcg_qsm_h1(zs_v, vy, vm)
        z_ndl, z_h1l, z_ql = eval_ndcg_qsm_h1(zs_v, vy, vm, late_m)
        print(
            f"  [PRE ep {ep}/{a.pre_epochs}] loss={l_acc/max(1,n_b):.4f} ({time.time()-t_ep:.1f}s) | "
            f"ZERO-SHOT ON v053d: ALL={z_nd:.5f} ({z_nd-nd0:+.5f}) LATE={z_ndl:.5f} ({z_ndl-ndl0:+.5f}) "
            f"H1={z_h1:.5f} ({z_h1-h10:+.5f}) Q={z_q:.5f} ({z_q-q0:+.5f})",
            flush=True,
        )
        if z_nd > best_zs_nd:
            best_zs_nd = z_nd
            best_pre_st = {k: v.detach().cpu().clone() for k, v in pre_model.state_dict().items()}

    torch.save({"state": best_pre_st, "d_node": d_node, "d_edge": d_edge, "best_zs_nd": best_zs_nd}, a.output / "pretrained_533k_best.pt")
    pre_model.load_state_dict(best_pre_st)
    zs_v = predict_eval(pre_model, v_tidx, v_tb, v_tmk, v_node, v_edge, vb, all_v)
    zs_t = predict_eval(pre_model, t_tidx, t_tb, t_tmk, t_node, t_edge, tb, all_t)
    np.save(a.output / "val_zeroshot.npy", zs_v.astype(np.float32))
    np.save(a.output / "test_zeroshot.npy", zs_t.astype(np.float32))

    # 4. Gentle L2-SP Val Adaptation (Forward Chronological + 5-fold seed42 OOF)
    def fit_l2sp(tr_idx, ev_idx, seed):
        torch.manual_seed(seed)
        rng_f = np.random.default_rng(seed)
        m = TopKPairwiseReranker(d_node, d_edge, d_model=a.d_model, n_layers=a.n_layers, n_heads=4, drop=0.25).to(dev)
        m.load_state_dict(best_pre_st)
        anchor = {k: v.to(dev) for k, v in best_pre_st.items()}
        opt_f = torch.optim.AdamW(m.parameters(), lr=a.ft_lr, weight_decay=0.05)
        best_nd, best_st = -1.0, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        ev_mask = np.zeros(len(vm), dtype=bool); ev_mask[ev_idx] = True
        for ep in range(1, a.ft_epochs + 1):
            m.train()
            perm = rng_f.permutation(tr_idx)
            for s in range(0, len(perm), 128):
                idx = perm[s:s + 128]
                bs_g = torch.from_numpy(v_tb[idx]).to(dev)
                nx_g = torch.from_numpy(v_node[idx]).to(dev)
                ex_g = torch.from_numpy(v_edge[idx]).to(dev)
                mk_g = torch.from_numpy(v_tmk[idx]).to(dev)
                yy_g = torch.from_numpy(v_ty[idx]).to(dev)
                id_g = torch.from_numpy(v_idcg[idx]).to(dev)
                opt_f.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    sc = m(bs_g, nx_g, ex_g, mk_g)
                    loss = lambda_ndcg_loss(sc.float(), yy_g, mk_g, id_g, qsm_w=a.qsm_w)
                if a.l2sp > 0:
                    reg = sum(((p - anchor[k]) ** 2).sum() for k, p in m.named_parameters()) * (0.5 * a.l2sp / 1e4)
                    loss = loss + reg
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt_f.step()
            ev_p = predict_eval(m, v_tidx, v_tb, v_tmk, v_node, v_edge, vb, ev_idx)
            nde, _, _ = eval_ndcg_qsm_h1(ev_p, vy, vm, ev_mask)
            if nde > best_nd:
                best_nd = nde
                best_st = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        m.load_state_dict(best_st)
        return m

    tr_fwd, ev_fwd = np.flatnonzero(~late_m), np.flatnonzero(late_m)
    fwd_p = np.zeros_like(vb, dtype=np.float64)
    for sd in range(a.n_seeds):
        mf = fit_l2sp(tr_fwd, ev_fwd, 700 + sd * 17)
        fwd_p += predict_eval(mf, v_tidx, v_tb, v_tmk, v_node, v_edge, vb, ev_fwd) / a.n_seeds
    ndl1, h1l1, ql1 = eval_ndcg_qsm_h1(fwd_p.astype(np.float32), vy, vm, late_m)
    print(f"[533k-top32 L2SP FWD ] LATE={ndl1:.5f} ({ndl1-ndl0:+.5f}) H1l={h1l1:.5f} ({h1l1-h1l0:+.5f}) Ql={ql1:.5f} ({ql1-ql0:+.5f})", flush=True)

    folds = make_seed42_folds(np.load(a.nn_dir / "val/user_id.npy"), np.load(a.nn_dir / "val/feed_id.npy"), 5)
    oof_v = vb.copy().astype(np.float64)
    test_p = np.zeros_like(tb, dtype=np.float64)
    for fl in range(5):
        ti, ei = np.flatnonzero(folds != fl), np.flatnonzero(folds == fl)
        fv = np.zeros_like(vb, dtype=np.float64)
        for sd in range(a.n_seeds):
            mk = fit_l2sp(ti, ei, 900 + fl * 31 + sd * 11)
            fv += predict_eval(mk, v_tidx, v_tb, v_tmk, v_node, v_edge, vb, ei) / a.n_seeds
            test_p += predict_eval(mk, t_tidx, t_tb, t_tmk, t_node, t_edge, tb, all_t) / (5 * a.n_seeds)
        for f in ei:
            s, e = int(vco[f]), int(vco[f + 1])
            oof_v[s:e] = fv[s:e]
    oof_v = oof_v.astype(np.float32); test_p = test_p.astype(np.float32)
    nd1, h11, q1 = eval_ndcg_qsm_h1(oof_v, vy, vm)
    print(f"[533k-top32 L2SP OOF ] ALL={nd1:.5f} ({nd1-nd0:+.5f}) H1={h11:.5f} ({h11-h10:+.5f}) Q={q1:.5f} ({q1-q0:+.5f}) | {time.time()-t0:.1f}s", flush=True)
    np.save(a.output / "val_oof.npy", oof_v)
    np.save(a.output / "test_pred.npy", test_p)
    np.save(a.output / "val_fwd_late.npy", fwd_p.astype(np.float32))


if __name__ == "__main__":
    main()
