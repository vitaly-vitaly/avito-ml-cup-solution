#!/usr/bin/env python3
"""v080 BREAKTHROUGH ENGINE 2D (Local CPU, $0 GPU):
Clean De-Leaked `FeedCatSet-DCN-SwiGLU-TabM16` with Exact Split-Branch `Scroll-MLE v2` (`0.85 * beta_mle`) + `Gen-11 Super-Teacher`!

Fixes ALL FIVE limitations of v080 Engine 2A (`S1_TabM420`):
  1. Purges ALL leaked/drifted cols (`hist_taste16[8..11]` = 392..395 + `pq_u` shifted cols) -> 412 clean full / 294 TRUE zero-drift poplight!
  2. Exact Split-Branch `Scroll-MLE v2`:
       - Hard-click branch: `log_softmax(logits_k + 0.85 * beta_mle[pos])`
       - Soft-teacher branch: `log_softmax(logits_k)` (ZERO scroll offset on teacher KD!)
  3. Unbiased `CLONE-48K` early stopping: `QSM(preds + 0.85 * beta_mle[pos_ho], ho_y)`!
  4. Upgrades teacher to `gen11_super_teacher_fp16.npy` (`VAL ALL=0.40201, LA=0.40196, COLD=0.39652`)!
  5. Trains 2-seed Clean Full (`412` cols) + 2-seed Clean True-Poplight (`294` cols)!
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "22")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "22")
os.environ.setdefault("MKL_NUM_THREADS", "22")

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
NN = ROOT / "artifacts/nn"
BASE = Path("/data/avito_v049_cpu")
GK = ROOT / "runs/v042/causal_292k_graph_ev"
SCR70 = ROOT / "scratch/v070_assets"
OUT80 = ROOT / "scratch/v080"
OUT = OUT80 / "s1_tabm_v2_scrollmle"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import PADDING_LOGIT, plan_bucket_batches
from tools.make_sub_v043 import fc
from tools.v080.train_s1_tabm_dcn_kd_cpu import (
    FeedCatSetDCNTabM,
    build_420_matrix,
    fit_stats,
    malloc_trim,
    predict_all,
    to_std_f16,
)
from tools.v080.train_s1_trees_v2_scrollmle_cpu import log_full_audit, make_clean_masks


def gather_batch_scroll(
    X16: np.ndarray, cat: np.ndarray, m: np.ndarray, co: np.ndarray,
    fids: np.ndarray, col_idx: np.ndarray,
    y: np.ndarray | None = None, teacher: np.ndarray | None = None, scroll_off: np.ndarray | None = None,
) -> dict[str, torch.Tensor]:
    sz = m[fids]
    W = int(((int(sz.max()) + 15) // 16) * 16)
    slot = np.arange(W, dtype=np.int64)[None, :]
    mask_np = slot < sz[:, None]
    row_np = np.where(mask_np, co[fids][:, None] + slot, co[fids][:, None])
    flat = row_np.ravel()
    xf = X16[flat][:, col_idx]
    out = dict(
        x=torch.from_numpy(xf.astype(np.float32)).view(len(fids), W, -1),
        cat=torch.from_numpy(cat[row_np].astype(np.int64)),
        mask=torch.from_numpy(mask_np),
        row=torch.from_numpy(row_np),
    )
    if y is not None:
        out["y"] = torch.from_numpy(y[row_np].astype(np.float32)) * out["mask"].float()
    if teacher is not None:
        out["t"] = torch.from_numpy(teacher[row_np].astype(np.float32))
    if scroll_off is not None:
        out["s_off"] = torch.from_numpy(scroll_off[row_np].astype(np.float32)) * out["mask"].float()
    return out


def train_variant(
    tag: str,
    X_tr16: np.ndarray, cat_tr: np.ndarray, tr_m: np.ndarray, tr_y: np.ndarray, tr_t: np.ndarray, tr_sc: np.ndarray,
    X_ho16: np.ndarray, cat_ho: np.ndarray, ho_m: np.ndarray, ho_y: np.ndarray, ho_sc: np.ndarray,
    X_v16: np.ndarray, cat_v: np.ndarray, vm: np.ndarray, vy: np.ndarray, late_v: np.ndarray, pos_seen: np.ndarray, vst: np.ndarray, live_v: np.ndarray,
    X_t16: np.ndarray, cat_t: np.ndarray, tm: np.ndarray,
    col_idx: np.ndarray,
    alpha_kd: float, temp_kd: float, epochs: int, seed: int, d_model: int = 256, lr: float = 1.5e-3,
):
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_feat = len(col_idx)
    model = FeedCatSetDCNTabM(n_feat=n_feat, d=d_model, k_tabm=8, d_head=96, dropout=0.10)
    print(f"\n=== [{tag}] feat={n_feat} d={d_model} a_kd={alpha_kd} T={temp_kd} ep={epochs} sd={seed} params={sum(p.numel() for p in model.parameters()):,} ===", flush=True)

    decay_p, nodecay_p = [], []
    for n, p in model.named_parameters():
        if p.ndim <= 1 or "norm" in n or "emb" in n or "tabm_" in n or "bias" in n or "per_freq" in n:
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW([
        {"params": decay_p, "lr": lr, "weight_decay": 0.015},
        {"params": nodecay_p, "lr": lr, "weight_decay": 0.0},
    ])

    co_tr = np.r_[0, np.cumsum(tr_m, dtype=np.int64)]
    pos_f = np.add.reduceat(tr_y.astype(np.int32), co_tr[:-1]) > 0
    use_f = np.arange(len(tr_m), dtype=np.int64) if alpha_kd > 0.0 else np.flatnonzero(pos_f)
    sample_plan = plan_bucket_batches(tr_m.astype(np.int32), use_f, max_candidates=12288, max_feeds=128, shuffle=True, rng=rng)
    tot_steps = len(sample_plan) * epochs
    warm_steps = max(50, int(0.06 * tot_steps))

    best_ho_qm = 1e9
    best_ho = best_v = None
    best_state = None
    step = 0

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        plan = plan_bucket_batches(tr_m.astype(np.int32), use_f, max_candidates=12288, max_feeds=128, shuffle=True, rng=rng)
        model.train()
        loss_ema = 0.0
        for bi, bf in enumerate(plan):
            step += 1
            if step <= warm_steps:
                lr_c = lr * (step / warm_steps)
            else:
                prog = min(1.0, (step - warm_steps) / max(1, tot_steps - warm_steps))
                lr_c = lr * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr_c

            b = gather_batch_scroll(X_tr16, cat_tr, tr_m, co_tr, bf, col_idx, tr_y, tr_t if alpha_kd > 0 else None, tr_sc)
            logits_k = model(b["x"], b["cat"], b["mask"], return_members=True)  # [B, M, K]
            mask3 = ~b["mask"][..., None]

            y_m = b["y"]
            pos_sum = y_m.sum(dim=1)
            has_pos = pos_sum > 0
            q_hard = y_m / pos_sum.clamp_min(1.0)[:, None]

            # Exact Split-Branch Scroll-MLE: add scroll offset ONLY to hard-click branch!
            logits_hard = logits_k + b["s_off"][..., None]
            lp_hard = F.log_softmax(logits_hard.masked_fill(mask3, PADDING_LOGIT), dim=1)
            ce_hard = -(q_hard[..., None] * lp_hard).sum(dim=1).mean(dim=-1)  # [B]

            if alpha_kd > 0.0:
                lp_soft = F.log_softmax(logits_k.masked_fill(mask3, PADDING_LOGIT), dim=1)
                q_soft = torch.softmax((b["t"] / temp_kd).masked_fill(~b["mask"], PADDING_LOGIT), dim=1)
                ce_soft = -(q_soft[..., None] * lp_soft).sum(dim=1).mean(dim=-1)  # [B]
                feed_loss = torch.where(has_pos, (1.0 - alpha_kd) * ce_hard + alpha_kd * ce_soft, 0.35 * ce_soft)
                w_den = torch.where(has_pos, torch.ones_like(pos_sum), torch.full_like(pos_sum, 0.35))
            else:
                feed_loss = ce_hard * has_pos.float()
                w_den = has_pos.float()

            loss = feed_loss.sum() / 128.0
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            lv = float((feed_loss.sum() / w_den.sum().clamp_min(1.0)).item())
            loss_ema = lv if (ep == 1 and bi == 0) else (0.97 * loss_ema + 0.03 * lv)
            if (bi + 1) % 600 == 0:
                fps_c = sum(len(plan[j]) for j in range(bi + 1)) / max(time.time() - ep_t0, 1e-3)
                print(f"    [ep {ep} step {bi+1:4d}/{len(plan)}] lr={lr_c:.5f} ce={loss_ema:.4f} ({fps_c:.0f} f/s)", flush=True)

        p_ho = fc(predict_all(model, X_ho16, cat_ho, ho_m, col_idx), ho_m)
        ho_qm = float(qsm_loss_np(p_ho + ho_sc, ho_y, ho_m, ho_m > 0))
        p_v = fc(predict_all(model, X_v16, cat_v, vm, col_idx), vm)
        log_full_audit(f"{tag[:18]}_e{ep}", p_ho, ho_y, ho_m, ho_sc, p_v, vy, vm, late_v, pos_seen, vst, live_v, time.time() - ep_t0)

        if ho_qm < best_ho_qm:
            best_ho_qm = ho_qm
            best_ho = p_ho.copy()
            best_v = p_v.copy()
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            np.save(OUT / f"clone48k_{tag}.npy", best_ho.astype(np.float32))
            np.save(OUT / f"val_{tag}.npy", best_v.astype(np.float32))
            torch.save({"state": best_state, "best_ho_qm": best_ho_qm, "tag": tag, "ep": ep}, OUT / f"{tag}_best.pt")

    assert best_state is not None
    model.load_state_dict(best_state)
    p_t = fc(predict_all(model, X_t16, cat_t, tm, col_idx), tm)
    np.save(OUT / f"clone48k_{tag}.npy", best_ho.astype(np.float32))
    np.save(OUT / f"val_{tag}.npy", best_v.astype(np.float32))
    np.save(OUT / f"test_{tag}.npy", p_t.astype(np.float32))
    print(f"  [SAVED {tag}] best_CLONE_Qm={best_ho_qm:.5f} | parity={100*p_t.std()/max(best_v.std(),1e-6):.1f}% ({(time.time()-t0)/60:.1f}m)", flush=True)
    return best_ho, best_v, p_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=22)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--alpha-kd", type=float, default=0.50)
    ap.add_argument("--temp-kd", type=float, default=1.20)
    ap.add_argument("--scroll-alpha", type=float, default=0.85)
    ap.add_argument("--teacher", type=Path, default=OUT80 / "gpu_outputs/gen11_super_teacher_fp16.npy")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()

    _, _, late_v = val_splits(str(NN))
    live_v = np.load(OUT80 / "candidates/val_v080_pregpu_eqqsm_hgate.npy").astype(np.float64)
    vst = np.load(NN / "val/st_ic.npy").astype(np.int32)
    feeds_292k = np.load(GK / "feeds_292k.npy").astype(np.int64)
    m_full = np.load(NN / "train/m.npy").astype(np.int64)
    co_full = np.r_[0, np.cumsum(m_full, dtype=np.int64)]
    tr_rows_292k = np.concatenate([np.arange(co_full[f], co_full[f + 1], dtype=np.int64) for f in feeds_292k])

    m292 = np.load(BASE / "train_292k_m.npy").astype(np.int32)
    ws = np.load(SCR70 / "transgraph_v1/train_292k_win_shard.npy")
    tr_f = np.flatnonzero((ws >= 0) & ((ws % 6) != 0))
    ho_f = np.flatnonzero((ws >= 0) & ((ws % 6) == 0))
    full_m, pop_m = make_clean_masks(420)
    full_idx = np.flatnonzero(full_m)
    pop_idx = np.flatnonzero(pop_m)
    print(f"=== v080 Engine 2D: CLEAN Split-Branch Scroll-MLE v2 TabM | tr={len(tr_f):,} ho={len(ho_f):,} full={len(full_idx)} pop={len(pop_idx)} th={a.threads} ===", flush=True)

    beta_mle = np.load(OUT80 / "exact_scroll_mle_v2.npz")["beta_mle"].astype(np.float32)
    pos292 = np.load(OUT80 / "train_292k_pos.npy").astype(np.int32)
    co292 = np.r_[0, np.cumsum(m292, dtype=np.int64)]
    tr_loc_rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in tr_f])
    ho_loc_rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in ho_f])
    tr_sc = (a.scroll_alpha * beta_mle[np.clip(pos292[tr_loc_rows], 0, len(beta_mle) - 1)]).astype(np.float32)
    ho_sc = (a.scroll_alpha * beta_mle[np.clip(pos292[ho_loc_rows], 0, len(beta_mle) - 1)]).astype(np.float64)

    tr_glob_rows = tr_rows_292k[tr_loc_rows]
    t_mm = np.load(a.teacher, mmap_mode="r")
    tr_t = np.asarray(t_mm[tr_glob_rows], dtype=np.float16)
    del pos292, tr_loc_rows, ho_loc_rows, tr_glob_rows

    X_tr, tr_m, tr_y, cat_tr = build_420_matrix("train_292k", tr_f, feeds_292k, tr_rows_292k)
    mu, sd = fit_stats(X_tr)
    X_tr16 = to_std_f16(X_tr, mu, sd)
    del X_tr; malloc_trim()

    X_ho, ho_m, ho_y, cat_ho = build_420_matrix("train_292k", ho_f, feeds_292k, tr_rows_292k)
    X_ho16 = to_std_f16(X_ho, mu, sd)
    del X_ho; malloc_trim()

    Xv, vm, vy, cat_v = build_420_matrix("val")
    X_v16 = to_std_f16(Xv, mu, sd)
    del Xv; malloc_trim()

    Xt, tm, _, cat_t = build_420_matrix("test")
    X_t16 = to_std_f16(Xt, mu, sd)
    del Xt; malloc_trim()

    co_v = np.r_[0, np.cumsum(vm, dtype=np.int64)]
    pos_seen = np.array([((vy[co_v[i]:co_v[i + 1]] > 0) & (vst[co_v[i]:co_v[i + 1]] > 0)).any() for i in range(len(vm))])

    ho_f1, v_f1, t_f1 = train_variant(
        "S1_TabM_v2_Full_s501", X_tr16, cat_tr, tr_m, tr_y, tr_t, tr_sc,
        X_ho16, cat_ho, ho_m, ho_y, ho_sc, X_v16, cat_v, vm, vy, late_v, pos_seen, vst, live_v,
        X_t16, cat_t, tm, full_idx, a.alpha_kd, a.temp_kd, a.epochs, 501, a.d_model,
    )
    ho_f2, v_f2, t_f2 = train_variant(
        "S1_TabM_v2_Full_s502", X_tr16, cat_tr, tr_m, tr_y, tr_t, tr_sc,
        X_ho16, cat_ho, ho_m, ho_y, ho_sc, X_v16, cat_v, vm, vy, late_v, pos_seen, vst, live_v,
        X_t16, cat_t, tm, full_idx, a.alpha_kd, a.temp_kd, a.epochs, 502, a.d_model,
    )
    np.save(OUT / "clone48k_S1_TabM_v2_CleanScroll_Full.npy", (0.5 * (ho_f1 + ho_f2)).astype(np.float32))
    np.save(OUT / "val_S1_TabM_v2_CleanScroll_Full.npy", (0.5 * (v_f1 + v_f2)).astype(np.float32))
    np.save(OUT / "test_S1_TabM_v2_CleanScroll_Full.npy", (0.5 * (t_f1 + t_f2)).astype(np.float32))
    log_full_audit("TabM_v2_Full_ens2", 0.5 * (ho_f1 + ho_f2), ho_y, ho_m, ho_sc, 0.5 * (v_f1 + v_f2), vy, vm, late_v, pos_seen, vst, live_v, time.time() - t0)

    ho_p1, v_p1, t_p1 = train_variant(
        "S1_TabM_v2_TruePop_s601", X_tr16, cat_tr, tr_m, tr_y, tr_t, tr_sc,
        X_ho16, cat_ho, ho_m, ho_y, ho_sc, X_v16, cat_v, vm, vy, late_v, pos_seen, vst, live_v,
        X_t16, cat_t, tm, pop_idx, a.alpha_kd, a.temp_kd, a.epochs, 601, a.d_model,
    )
    ho_p2, v_p2, t_p2 = train_variant(
        "S1_TabM_v2_TruePop_s602", X_tr16, cat_tr, tr_m, tr_y, tr_t, tr_sc,
        X_ho16, cat_ho, ho_m, ho_y, ho_sc, X_v16, cat_v, vm, vy, late_v, pos_seen, vst, live_v,
        X_t16, cat_t, tm, pop_idx, a.alpha_kd, a.temp_kd, a.epochs, 602, a.d_model,
    )
    np.save(OUT / "clone48k_S1_TabM_v2_CleanScroll_TruePop.npy", (0.5 * (ho_p1 + ho_p2)).astype(np.float32))
    np.save(OUT / "val_S1_TabM_v2_CleanScroll_TruePop.npy", (0.5 * (v_p1 + v_p2)).astype(np.float32))
    np.save(OUT / "test_S1_TabM_v2_CleanScroll_TruePop.npy", (0.5 * (t_p1 + t_p2)).astype(np.float32))
    log_full_audit("TabM_v2_TruePop_ens2", 0.5 * (ho_p1 + ho_p2), ho_y, ho_m, ho_sc, 0.5 * (v_p1 + v_p2), vy, vm, late_v, pos_seen, vst, live_v, time.time() - t0)
    print(f"\n[DONE Engine 2D CLEAN Scroll-MLE v2 TabM in {(time.time()-t0)/60:.1f}m!]", flush=True)


if __name__ == "__main__":
    main()
