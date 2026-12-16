#!/usr/bin/env python3
"""v080 ENGINE 3: CPU `FT_reg_GOLD6` on Saved Gen-9/10 `.pt` Checkpoints!

Key Upgrades over v060 `FT_reg` (which was poisoned by `luo11` cols [1:15] & missed `g16_v3`, `emb_drift`, `hist_taste`, `hgran20`, `crowd8`!):
  1. STRICTLY ZERO `luo11` (strips cols [1:15] from `build_finetune_extras_matrix`).
  2. Keeps frozen `FastSplit` inputs on exact training-time `global16` (zero OOD shift!), while injecting
     `g16_v3_clean - g16_old` (16) + `xp_ref - xp_old` (1) + `found12 + behav12 + graph_svd64 + gold_ft23 +
     pos_coec10 + b2_evict + blg7_fz + crowd8 + hgran20 + hist_taste16 + emb_drift14 + freshpack_v2_20`
     DIRECTLY into `finetune_mlp` BEFORE Cross-Attention & Set-Attention!
  3. Exact equal-per-feed listwise QSM loss (`sum_feeds / max_feeds`), L2-SP anchor (`l2sp_wd=1.0`), EMA (0.99),
     unified `seed42` 5-fold user CV + strict chronological `FWD` (`fit+tune -> late`) diagnostic!
  4. Optional 100% ZERO-VAL-LEAK Privileged Teacher KD (`--kd-teacher <npy> --kd-w 0.25`)!
  5. Supports launching individual checkpoints cleanly via `--model mt18|dcn_e60|sim_e34|slate_e52|ni2_pop|ni2_e60|dcn_w1`
     so we can parallelize 2 checkpoints simultaneously across 12+12 CPU threads!
"""
from __future__ import annotations

import os
import argparse
import gc
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
COMP = ROOT / "data/competition"
F32 = Path("/data/avito_v042/f32")
G16_OLD = Path("/data/avito_v042/global16")
HFEAT = Path("/data/avito_v049_cpu/hfeat")
D45 = Path("/data/avito_v045")
SCR60 = ROOT / "scratch/gpu_v060"
SCR70 = ROOT / "scratch/v070_assets"
OUT80 = ROOT / "scratch/v080"
FRESH = OUT80 / "freshpack"
G16_V3 = SCR70 / "g16_v3_clean"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import PADDING_LOGIT, FastSplit, plan_bucket_batches, predict_split
from tools.finetune_muon_tabr import attach_scaled_extras, build_finetune_extras_matrix, make_seed42_user_folds
from tools.v060.train_ft_reg_live_gpu import load_ranker_with_extras

CKPT_MAP = {
    "mt18": D45 / "MT18_edge_g16_pfdclean_s972/last.pt",
    "mt17": D45 / "MT17_edge_luo_g16_clean_s971/last.pt",
    "dcn_e60": SCR60 / "outputs/dcn_v2_g4_e60/best_qsm.pt",
    "dcn_w1": SCR60 / "outputs/dcn_v2_full_g16/best_qsm.pt",
    "slate_e52": SCR60 / "outputs/slatepair_v2_g4_e52/best_qsm.pt",
    "sim_e34": SCR60 / "outputs/sim_qsm_g4_e34/best_qsm.pt",
    "ni2_pop": SCR60 / "outputs/gen9_ni2_poplight/best_qsm.pt",
    "ni2_e60": SCR60 / "outputs/ni2_full_g4_e60/best_qsm.pt",
}


def listwise_ce_equal_feed(scores: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, max_feeds: float) -> torch.Tensor:
    log_p = F.log_softmax(scores.masked_fill(~mask, PADDING_LOGIT), dim=1)
    mass = target.sum(1)
    ok = (mass > 0).float()
    per_feed = -(target * log_p).sum(1) / mass.clamp_min(1.0)
    return (per_feed * ok).sum() / max(max_feeds, 1.0)


def listwise_kl_equal_feed(scores: torch.Tensor, teacher_logits: torch.Tensor, mask: torch.Tensor, max_feeds: float, temp: float = 1.1) -> torch.Tensor:
    s_lp = F.log_softmax((scores / temp).masked_fill(~mask, PADDING_LOGIT), dim=1)
    t_p = F.softmax((teacher_logits / temp).masked_fill(~mask, PADDING_LOGIT), dim=1)
    kl = -(t_p * s_lp).sum(1)
    return (kl.sum() / max(max_feeds, 1.0)) * (temp * temp)


def _build_clean_base_noluo(split: str) -> np.ndarray:
    """Self-contained zero-luo11 base extras directly from HFEAT (`ctx21`, `covis3`, `hmatch3`, `gk26`)."""
    from tools.finetune_muon_tabr import _feed_rank_z_gap
    sd = HFEAT / split
    m = np.load(NN / split / "m.npy")
    ctx_p = sd / "ctx21_f32.npy" if (sd / "ctx21_f32.npy").exists() else sd / "ctx21.npy"
    cov_p = sd / "covis3_f32.npy" if (sd / "covis3_f32.npy").exists() else sd / "covis3.npy"
    ctx = np.load(ctx_p).astype(np.float32)
    cov3 = np.load(cov_p).astype(np.float32)
    cov_rk, _, _ = _feed_rank_z_gap(cov3[:, 0], m)
    parts = [ctx[:, 10:11], cov3[:, 0:1], cov_rk[:, None], cov3[:, 1:2], ctx[:, :10]]
    if (sd / "hmatch3.npy").exists():
        parts.append(np.load(sd / "hmatch3.npy").astype(np.float32))
    gk_p = ROOT / f"runs/v042/causal_292k_graph_ev/{split}_gk_ev.npy"
    if gk_p.exists():
        parts.append(np.load(gk_p).astype(np.float32))
    pre_p = HFEAT / f"traj_enc/{split}_pre.npy"
    if pre_p.exists():
        parts.append(np.load(pre_p).astype(np.float32))
    return np.hstack(parts).astype(np.float32)


def build_gold6_extras(include_freshpack_v2: bool = True) -> tuple[np.ndarray, np.ndarray]:
    bv = _build_clean_base_noluo("val")
    bt = _build_clean_base_noluo("test")

    g16_dv = np.clip(np.load(G16_V3 / "val_g16.npy").astype(np.float32) - np.load(G16_OLD / "val_g16.npy").astype(np.float32), -5.0, 5.0)
    g16_dt = np.clip(np.load(G16_V3 / "test_g16.npy").astype(np.float32) - np.load(G16_OLD / "test_g16.npy").astype(np.float32), -5.0, 5.0)
    xp_dv = np.clip(np.load(G16_V3 / "val_xp_imp_c50_ref.npy").astype(np.float32) - np.load(HFEAT / "val/xp_imp_c50.npy").astype(np.float32), -5.0, 5.0)[:, None]
    xp_dt = np.clip(np.load(G16_V3 / "test_xp_imp_c50_ref.npy").astype(np.float32) - np.load(HFEAT / "test/xp_imp_c50.npy").astype(np.float32), -5.0, 5.0)[:, None]

    Xv_parts, Xt_parts = [bv, g16_dv, xp_dv], [bt, g16_dt, xp_dt]
    loaded = [f"base_noluo({bv.shape[1]})", "dg16_v3(16)", "dxp_ref(1)"]

    packs = [
        ("found12", SCR60 / "outputs/foundation_rope_584m/val_found12.npy", SCR60 / "outputs/foundation_rope_584m/test_found12.npy"),
        ("behav12", SCR60 / "outputs/behav_metric/val_behav12.npy", SCR60 / "outputs/behav_metric/test_behav12.npy"),
        ("gsvd64", ROOT / "runs/v042/graph_svd64/val_graph_svd64.npy", ROOT / "runs/v042/graph_svd64/test_graph_svd64.npy"),
        ("gold_ft23", SCR60 / "v060_feats_fp16/val_gold_ft23.npy", SCR60 / "v060_feats_fp16/test_gold_ft23.npy"),
        ("pos_coec10", SCR60 / "v060_feats_fp16/val_pos_coec10.npy", SCR60 / "v060_feats_fp16/test_pos_coec10.npy"),
        ("b2_evict", SCR60 / "v060_feats_fp16/val_b2_evict.npy", SCR60 / "v060_feats_fp16/test_b2_evict.npy"),
        ("blg7_fz", SCR60 / "v060_feats_fp16/val_blg7_fz.npy", SCR60 / "v060_feats_fp16/test_blg7_fz.npy"),
        ("crowd8", SCR70 / "crowd_f15_v1/val_crowd8.npy", SCR70 / "crowd_f15_v1/test_crowd8.npy"),
        ("hgran20", SCR70 / "hgran20_v1/val_hgran20.npy", SCR70 / "hgran20_v1/test_hgran20.npy"),
        ("hist_taste16", FRESH / "val_hist_taste16.npy", FRESH / "test_hist_taste16.npy"),
        ("emb_drift14", FRESH / "val_emb_drift14.npy", FRESH / "test_emb_drift14.npy"),
    ]
    if include_freshpack_v2:
        packs.extend([
            ("freshpack_v2_20", FRESH / "val_freshpack_v2_20.npy", FRESH / "test_freshpack_v2_20.npy"),
            ("edrift_v3_10", FRESH / "val_edrift_v3_10.npy", FRESH / "test_edrift_v3_10.npy"),
            ("bdrift10", FRESH / "val_bdrift10.npy", FRESH / "test_bdrift10.npy"),
            ("repost_sem20", FRESH / "val_repost_sem20.npy", FRESH / "test_repost_sem20.npy"),
            ("tr2cur_f_drift6", FRESH / "val_tr2cur_f_drift6.npy", FRESH / "test_tr2cur_f_drift6.npy"),
            ("seen_train2", FRESH / "val_seen_train2.npy", FRESH / "test_seen_train2.npy"),
            ("dup_micro4", FRESH / "val_dup_micro4.npy", FRESH / "test_dup_micro4.npy"),
        ])

    for nm, vp, tp in packs:
        if vp.exists() and tp.exists():
            av = np.load(vp).astype(np.float32)
            at = np.load(tp).astype(np.float32)
            if av.ndim == 1: av = av[:, None]
            if at.ndim == 1: at = at[:, None]
            Xv_parts.append(np.clip(np.nan_to_num(av, nan=0.0, posinf=0.0, neginf=0.0), -20.0, 20.0))
            Xt_parts.append(np.clip(np.nan_to_num(at, nan=0.0, posinf=0.0, neginf=0.0), -20.0, 20.0))
            loaded.append(f"{nm}({av.shape[1]})")
        else:
            print(f"  [WARN] missing pack {nm}: {vp}", flush=True)

    Xv = np.clip(np.nan_to_num(np.hstack(Xv_parts), nan=0.0, posinf=0.0, neginf=0.0), -20.0, 20.0).astype(np.float32)
    Xt = np.clip(np.nan_to_num(np.hstack(Xt_parts), nan=0.0, posinf=0.0, neginf=0.0), -20.0, 20.0).astype(np.float32)
    assert np.isfinite(Xv).all() and np.isfinite(Xt).all(), "Non-finite GOLD6 extras!"
    print(f"[GOLD6 extras] total={Xv.shape[1]} cols (100% finite!) | packs: {', '.join(loaded)}", flush=True)
    return Xv, Xt


def train_gold6_fold(
    ck: dict, n_extras: int, phi_knots: np.ndarray,
    val: FastSplit, test: FastSplit,
    tr_feeds: np.ndarray, va_feeds: np.ndarray,
    teacher_val: torch.Tensor | None, kd_w: float, kd_temp: float,
    epochs: int, lr: float, extras_mult: float, wd: float, l2sp_wd: float,
    max_cand: int, max_feeds: int, seed: int, dev: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = load_ranker_with_extras(ck, n_extras, phi_knots, dev)
    anchor = {n: p.detach().clone().float() for n, p in model.named_parameters() if p.requires_grad and not n.startswith("finetune_mlp.")}

    extra_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("finetune_mlp.")]
    base_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("finetune_mlp.")]
    opt = torch.optim.AdamW([
        {"params": base_p, "lr": lr, "weight_decay": 0.0},
        {"params": extra_p, "lr": lr * extras_mult, "weight_decay": wd},
    ])
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.99))
    batches_ep = plan_bucket_batches(val.feed_sizes, tr_feeds, max_cand, max_feeds, True, rng)
    total_steps = max(1, len(batches_ep) * epochs)
    warm = min(25, total_steps // 5)
    ema_from = max(1, len(batches_ep) // 2)
    step = 0

    model.train()
    for _ in range(epochs):
        plan = plan_bucket_batches(val.feed_sizes, tr_feeds, max_cand, max_feeds, True, rng)
        for bf in plan:
            step += 1
            wf = min(1.0, step / max(1, warm))
            cf = 0.5 * (1.0 + math.cos(math.pi * min(step, total_steps) / total_steps))
            lr_b = lr * wf * cf
            opt.param_groups[0]["lr"] = lr_b
            opt.param_groups[1]["lr"] = lr_b * extras_mult

            b = val.gather(bf)
            d = model.dense_features(b)
            sc = model(b, d)
            loss_h = listwise_ce_equal_feed(sc.float(), b["target"], b["cand_mask"], float(max_feeds))
            if teacher_val is not None and kd_w > 0.0:
                t_sc = teacher_val[b["cand_row"]]
                loss_k = listwise_kl_equal_feed(sc.float(), t_sc, b["cand_mask"], float(max_feeds), temp=kd_temp)
                loss = (1.0 - kd_w) * loss_h + kd_w * loss_k
            else:
                loss = loss_h

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if l2sp_wd > 0.0:
                al = lr_b * l2sp_wd
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if n in anchor and p.ndim > 1:
                            p.data.add_(anchor[n].to(p.dtype) - p.data, alpha=al)
            if step >= ema_from:
                ema.update_parameters(model)

    eval_m = ema.module if step >= ema_from else model
    eval_m.eval()
    return predict_split(eval_m, val, va_feeds), predict_split(eval_m, test)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(CKPT_MAP.keys()))
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--n-seeds", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--kd-teacher", type=Path, default=None)
    ap.add_argument("--kd-w", type=float, default=0.0)
    ap.add_argument("--tag-suffix", default="")
    ap.add_argument("--no-fpv2", action="store_true")
    a = ap.parse_args()

    os.environ["OMP_NUM_THREADS"] = str(a.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(a.threads)
    torch.set_num_threads(a.threads)
    dev = torch.device("cpu")
    t0 = time.time()

    ck_p = CKPT_MAP[a.model]
    assert ck_p.exists(), f"Missing ckpt: {ck_p}"
    out_dir = OUT80 / f"ftreg_gold6_{a.model}{a.tag_suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== v080 CPU FT_reg_GOLD6 [{a.model}{a.tag_suffix}] ep={a.epochs} seeds={a.n_seeds} kd_w={a.kd_w} th={a.threads} ===", flush=True)

    phi_knots = np.load(ROOT / "runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)
    fit_v, tune_v, late_v = val_splits(str(NN))
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.int8)
    all_v = m_v > 0
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]

    Xv, Xt = build_gold6_extras(include_freshpack_v2=not a.no_fpv2)
    t_use = None
    if a.kd_teacher is not None and a.kd_w > 0.0:
        t_use = torch.from_numpy((np.load(a.kd_teacher).astype(np.float32) * 1.15))
        print(f"  [KD] loaded zero-val-leak teacher {a.kd_teacher.name}", flush=True)

    ck = torch.load(ck_p, map_location="cpu", weights_only=False)
    vw = ck["cfg"]["view_name"]
    gd = G16_OLD if "g16" in vw else None
    vs = FastSplit("val", vw, NN, COMP, HFEAT, F32, gd, dev, storage="cpu")
    ts = FastSplit("test", vw, NN, COMP, HFEAT, F32, gd, dev, storage="cpu")
    n_ex = attach_scaled_extras(vs, ts, Xv, Xt)
    del Xv, Xt; gc.collect()

    # Zero-shot baseline check
    m0 = load_ranker_with_extras(ck, 0, phi_knots, dev).eval()
    p0_v = predict_split(m0, vs)
    nd0 = ndcg_by_group(y_v, p0_v, m_v, (None,))["ndcg"]
    print(f"  [zero-shot {a.model}] ALL={nd0.mean():.5f} LATE={nd0[late_v].mean():.5f} Q={qsm_loss_np(p0_v,y_v,m_v,all_v):.5f}", flush=True)
    del m0

    # Strict chronological FWD check (fit+tune -> late)
    tr_fwd = np.flatnonzero(fit_v | tune_v)
    va_fwd = np.flatnonzero(late_v)
    fwd_v = np.zeros(vs.n_cand, dtype=np.float64)
    for si in range(a.n_seeds):
        ts_f = time.time()
        fv, _ = train_gold6_fold(ck, n_ex, phi_knots, vs, ts, tr_fwd, va_fwd, t_use, a.kd_w, 1.1,
                                 a.epochs, a.lr, 25.0, 0.05, 1.0, 12288, 128, 700 + si * 19, dev)
        fwd_v += fv / a.n_seeds
        print(f"  [FWD s{si}] LATE={ndcg_by_group(y_v, fv, m_v, (None,))['ndcg'][late_v].mean():.5f} Qlf={qsm_loss_np(fv,y_v,m_v,late_v):.5f} ({(time.time()-ts_f)/60:.1f}m)", flush=True)

    # Full 5-fold unified seed42 OOF + bagged test
    folds = make_seed42_user_folds(np.load(NN / "val/user_id.npy"), np.load(NN / "val/feed_id.npy"), 5)
    oof_v = np.zeros(vs.n_cand, dtype=np.float64)
    bag_t = np.zeros(ts.n_cand, dtype=np.float64)
    for k, (tr_f, va_f) in enumerate(folds):
        for si in range(a.n_seeds):
            ts_k = time.time()
            vv, tt = train_gold6_fold(ck, n_ex, phi_knots, vs, ts, tr_f, va_f, t_use, a.kd_w, 1.1,
                                      a.epochs, a.lr, 25.0, 0.05, 1.0, 12288, 128, 100 + k * 37 + si * 11, dev)
            for f in va_f:
                sl = slice(int(co_v[f]), int(co_v[f + 1]))
                oof_v[sl] += vv[sl] / a.n_seeds
            bag_t += tt / float(5 * a.n_seeds)
            # Fold diagnostic
            f_rows = np.concatenate([np.arange(co_v[f], co_v[f + 1], dtype=np.int64) for f in va_f])
            f_nd = float(ndcg_by_group(y_v[f_rows], vv[f_rows], m_v[va_f], (None,))["ndcg"].mean())
            print(f"  [fold {k+1}/5 s{si}] fold_ND={f_nd:.5f} ({(time.time()-ts_k)/60:.1f}m)", flush=True)

    nd = ndcg_by_group(y_v, oof_v, m_v, (None,))["ndcg"]
    ndf = ndcg_by_group(y_v, fwd_v, m_v, (None,))["ndcg"]
    q = float(qsm_loss_np(oof_v, y_v, m_v, all_v))
    ql = float(qsm_loss_np(oof_v, y_v, m_v, late_v))
    qlf = float(qsm_loss_np(fwd_v, y_v, m_v, late_v))
    np.save(out_dir / "val_ft_scores.npy", oof_v.astype(np.float32))
    np.save(out_dir / "val_fwd_scores.npy", fwd_v.astype(np.float32))
    np.save(out_dir / "test_ft_scores.npy", bag_t.astype(np.float32))
    print(f"\n[DONE GOLD6 {a.model}{a.tag_suffix} in {(time.time()-t0)/60:.1f}m] "
          f"ALL={nd.mean():.5f} ({nd.mean()-nd0.mean():+.5f}) LATE={nd[late_v].mean():.5f} FWD={ndf[late_v].mean():.5f} "
          f"| Q={q:.5f} Ql={ql:.5f} Qlf={qlf:.5f} | par={100*bag_t.std()/max(oof_v.std(),1e-6):.1f}%", flush=True)


if __name__ == "__main__":
    main()
