#!/usr/bin/env python3
"""v080 GPU WAVE-1 ENGINE B: Blazing-Fast bf16 CUDA `FT_reg_GOLD6` on ALL 8+ Flagship Checkpoints!

Key Upgrades over CPU `train_ftreg_gold6_cpu.py` & v060 `FT_reg_GOLD4`:
  1. `bf16` CUDA + `storage="gpu"` + `fused=True` AdamW -> **~4-5 min per checkpoint (3 seeds, 5 folds + FWD!)**
     (ALL 8 saved flagships complete in ~35-40 minutes on A100/H100/4090!)
  2. FULL 262-col ZERO-`luo11` FreshPack v1-v6 extras injected BEFORE Cross-Attention & Set-Attention:
       base_noluo(40) + dg16_v3(16) + dxp_ref(1) + found12 + behav12 + gsvd64(10) + gold_ft23 + pos_coec10 +
       b2_evict + blg7_fz + crowd8 + hgran20 + hist_taste16 + emb_drift14 + freshpack_v2_20 + edrift_v3_10 +
       bdrift10 + repost_sem20 + tr2cur_f_drift6 + seen_train2 + dup_micro4!
  3. Exact NDCG-matched `1/IDCG(P_f)` equal-per-feed loss + L2-SP (`l2sp_wd=1.0`) + EMA (0.99)!
  4. Fixed `b["cand_row"]` 100% Zero-Val-Leak Privileged LUPI KD Teacher (`--kd-teacher --kd-w 0.25`)!
  5. Optional `--chrono-full-val` mode (Wave-4): also trains a 3-seed bagged 100%-val model with exact validated
     epochs/LR from strict chronological `FWD` CV for maximum `test` Days 25-29 freshness!
"""
from __future__ import annotations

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

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import PADDING_LOGIT, FastSplit, plan_bucket_batches, predict_split
from tools.finetune_muon_tabr import attach_scaled_extras, make_seed42_user_folds, _feed_rank_z_gap
from tools.v060.train_ft_reg_live_gpu import load_ranker_with_extras as _load_v60_ranker


def load_ranker_any(ck: dict, n_extras: int, phi_knots: np.ndarray | None, dev: torch.device, behav_ckpt: Path | None = None):
    arch = ck.get("arch", "muon_tabr")
    if arch == "hiercat_omega":
        from tools.v090.train_hiercat_coldshield_omega_gpu import HierCatColdShieldOmega
        cfg = dict(ck["cfg"])
        cfg["n_finetune_extras"] = n_extras
        model = HierCatColdShieldOmega(**cfg, phi_knots=phi_knots).to(dev)
        model.load_state_dict(ck["state"], strict=False)
        model.attach_behav_encoder(behav_ckpt, dev)
        model.use_validation_domain()
        return model
    if arch == "mt_ni_omega":
        from tools.v090.train_mt_ni_omega_gpu import MTNIOmegaRanker
        cfg = dict(ck["cfg"])
        cfg["n_finetune_extras"] = n_extras
        model = MTNIOmegaRanker(**cfg, phi_knots=phi_knots).to(dev)
        model.load_state_dict(ck["state"], strict=False)
        model.attach_behav_encoder(behav_ckpt, dev)
        model.use_validation_domain()
        return model
    if arch == "rankmixer_dcnv3":
        from tools.v090.train_rankmixer_dcnv3_gpu import RankMixerDCNv3Ranker
        cfg = dict(ck["cfg"])
        cfg["n_finetune_extras"] = n_extras
        model = RankMixerDCNv3Ranker(**cfg, phi_knots=phi_knots).to(dev)
        model.load_state_dict(ck["state"], strict=False)
        model.attach_behav_encoder(behav_ckpt, dev)
        model.use_validation_domain()
        return model
    if arch == "onetrans_v2":
        from tools.v080.gpu.train_onetrans_v2_gpu import OneTransUnifiedV2Ranker
        cfg = dict(ck["cfg"])
        cfg["n_finetune_extras"] = n_extras
        model = OneTransUnifiedV2Ranker(**cfg, phi_knots=phi_knots).to(dev)
        model.load_state_dict(ck["state"], strict=False)
        model.attach_behav_encoder(behav_ckpt, dev)
        model.use_validation_domain()
        return model
    if arch == "onetrans_unified":
        from tools.v070.train_onetrans_unified_gpu import OneTransUnifiedRanker
        cfg = dict(ck["cfg"])
        cfg["n_finetune_extras"] = n_extras
        model = OneTransUnifiedRanker(**cfg, phi_knots=phi_knots).to(dev)
        model.load_state_dict(ck["state"], strict=False)
        model.attach_behav_encoder(behav_ckpt, dev)
        model.use_validation_domain()
        return model
    return _load_v60_ranker(ck, n_extras, phi_knots, dev)


def build_clean_base_noluo(split: str, nn_dir: Path, hfeat_dir: Path, runs_v42: Path) -> np.ndarray:
    sd = hfeat_dir / split
    m = np.load(nn_dir / split / "m.npy")
    ctx_p = sd / "ctx21_f32.npy" if (sd / "ctx21_f32.npy").exists() else sd / "ctx21.npy"
    cov_p = sd / "covis3_f32.npy" if (sd / "covis3_f32.npy").exists() else sd / "covis3.npy"
    ctx = np.load(ctx_p).astype(np.float32)
    cov3 = np.load(cov_p).astype(np.float32)
    cov_rk, _, _ = _feed_rank_z_gap(cov3[:, 0], m)
    parts = [ctx[:, 10:11], cov3[:, 0:1], cov_rk[:, None], cov3[:, 1:2], ctx[:, :10]]
    if (sd / "hmatch3.npy").exists():
        parts.append(np.load(sd / "hmatch3.npy").astype(np.float32))
    gk_p = runs_v42 / f"causal_292k_graph_ev/{split}_gk_ev.npy"
    if gk_p.exists():
        parts.append(np.load(gk_p).astype(np.float32))
    pre_p = hfeat_dir / f"traj_enc/{split}_pre.npy"
    if pre_p.exists():
        parts.append(np.load(pre_p).astype(np.float32))
    return np.hstack(parts).astype(np.float32)


def build_gold6_gpu_extras(
    nn_dir: Path, hfeat_dir: Path, g16_old: Path, g16_v3: Path,
    runs_v42: Path, v60_dir: Path, v70_dir: Path, fresh_dir: Path,
    v80_out_dir: Path | None = None, exclude_scrollmle: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    bv = build_clean_base_noluo("val", nn_dir, hfeat_dir, runs_v42)
    bt = build_clean_base_noluo("test", nn_dir, hfeat_dir, runs_v42)
    g16_dv = np.clip(np.load(g16_v3 / "val_g16.npy").astype(np.float32) - np.load(g16_old / "val_g16.npy").astype(np.float32), -5.0, 5.0)
    g16_dt = np.clip(np.load(g16_v3 / "test_g16.npy").astype(np.float32) - np.load(g16_old / "test_g16.npy").astype(np.float32), -5.0, 5.0)
    xp_dv = np.clip(np.load(g16_v3 / "val_xp_imp_c50_ref.npy").astype(np.float32) - np.load(hfeat_dir / "val/xp_imp_c50.npy").astype(np.float32), -5.0, 5.0)[:, None]
    xp_dt = np.clip(np.load(g16_v3 / "test_xp_imp_c50_ref.npy").astype(np.float32) - np.load(hfeat_dir / "test/xp_imp_c50.npy").astype(np.float32), -5.0, 5.0)[:, None]

    Xv_parts, Xt_parts = [bv, g16_dv, xp_dv], [bt, g16_dt, xp_dt]
    loaded = [f"base_noluo({bv.shape[1]})", "dg16_v3(16)", "dxp_ref(1)"]

    packs = [
        ("found12", v60_dir / "outputs/foundation_rope_584m/val_found12.npy", v60_dir / "outputs/foundation_rope_584m/test_found12.npy"),
        ("behav12", v60_dir / "outputs/behav_metric/val_behav12.npy", v60_dir / "outputs/behav_metric/test_behav12.npy"),
        ("gsvd64", runs_v42 / "graph_svd64/val_graph_svd64.npy", runs_v42 / "graph_svd64/test_graph_svd64.npy"),
        ("gold_ft23", v60_dir / "v060_feats_fp16/val_gold_ft23.npy", v60_dir / "v060_feats_fp16/test_gold_ft23.npy"),
        ("pos_coec10", v60_dir / "v060_feats_fp16/val_pos_coec10.npy", v60_dir / "v060_feats_fp16/test_pos_coec10.npy"),
        ("b2_evict", v60_dir / "v060_feats_fp16/val_b2_evict.npy", v60_dir / "v060_feats_fp16/test_b2_evict.npy"),
        ("blg7_fz", v60_dir / "v060_feats_fp16/val_blg7_fz.npy", v60_dir / "v060_feats_fp16/test_blg7_fz.npy"),
        ("crowd8", v70_dir / "crowd_f15_v1/val_crowd8.npy", v70_dir / "crowd_f15_v1/test_crowd8.npy"),
        ("hgran20", v70_dir / "hgran20_v1/val_hgran20.npy", v70_dir / "hgran20_v1/test_hgran20.npy"),
        ("hist_taste16", fresh_dir / "val_hist_taste16.npy", fresh_dir / "test_hist_taste16.npy"),
        ("emb_drift14", fresh_dir / "val_emb_drift14.npy", fresh_dir / "test_emb_drift14.npy"),
        ("freshpack_v2_20", fresh_dir / "val_freshpack_v2_20.npy", fresh_dir / "test_freshpack_v2_20.npy"),
        ("edrift_v3_10", fresh_dir / "val_edrift_v3_10.npy", fresh_dir / "test_edrift_v3_10.npy"),
        ("bdrift10", fresh_dir / "val_bdrift10.npy", fresh_dir / "test_bdrift10.npy"),
        ("repost_sem20", fresh_dir / "val_repost_sem20.npy", fresh_dir / "test_repost_sem20.npy"),
        # Brand-new FreshPack v6 + v7 verified forensic packs!
        ("tr2cur_f_drift6", fresh_dir / "val_tr2cur_f_drift6.npy", fresh_dir / "test_tr2cur_f_drift6.npy"),
        ("seen_train2", fresh_dir / "val_seen_train2.npy", fresh_dir / "test_seen_train2.npy"),
        ("dup_micro4", fresh_dir / "val_dup_micro4.npy", fresh_dir / "test_dup_micro4.npy"),
        ("live_ctr_v7", fresh_dir / "val_live_ctr_v7.npy", fresh_dir / "test_live_ctr_v7.npy"),
        *([] if exclude_scrollmle else [
            ("scrollmle_itemeb8", fresh_dir / "val_scrollmle_itemeb8.npy", fresh_dir / "test_scrollmle_itemeb8.npy"),
            ("scrollmle_krig14", fresh_dir / "val_scrollmle_krig14.npy", fresh_dir / "test_scrollmle_krig14.npy"),
        ]),
    ]
    if v80_out_dir is not None:
        packs.extend([
            ("found_v2_512", v80_out_dir / "foundation_v2_512/val_found12.npy", v80_out_dir / "foundation_v2_512/test_found12.npy"),
            ("behav_v2_256", v80_out_dir / "behav_metric_256/val_behav12.npy", v80_out_dir / "behav_metric_256/test_behav12.npy"),
        ])
    for nm, vp, tp in packs:
        if vp.exists() and tp.exists():
            av = np.load(vp).astype(np.float32); at = np.load(tp).astype(np.float32)
            if av.ndim == 1: av = av[:, None]
            if at.ndim == 1: at = at[:, None]
            if nm == "hist_taste16" and av.shape[1] >= 16:
                # Purge +0.39sigma-drifted sess_rec col 8!
                keep = [c for c in range(av.shape[1]) if c != 8]
                av = av[:, keep]; at = at[:, keep]
            Xv_parts.append(np.clip(np.nan_to_num(av, nan=0.0, posinf=0.0, neginf=0.0), -20.0, 20.0))
            Xt_parts.append(np.clip(np.nan_to_num(at, nan=0.0, posinf=0.0, neginf=0.0), -20.0, 20.0))
            loaded.append(f"{nm}({av.shape[1]})")
        else:
            print(f"  [WARN] missing {nm}: {vp}", flush=True)

    Xv = np.clip(np.nan_to_num(np.hstack(Xv_parts), nan=0.0, posinf=0.0, neginf=0.0), -20.0, 20.0).astype(np.float32)
    Xt = np.clip(np.nan_to_num(np.hstack(Xt_parts), nan=0.0, posinf=0.0, neginf=0.0), -20.0, 20.0).astype(np.float32)
    assert np.isfinite(Xv).all() and np.isfinite(Xt).all()
    print(f"[GOLD6-GPU extras] total={Xv.shape[1]} clean cols | {', '.join(loaded)}", flush=True)
    return Xv, Xt


def make_idcg_lut(dev: torch.device) -> torch.Tensor:
    lut = torch.zeros(65, dtype=torch.float32, device=dev)
    acc = 0.0
    for k in range(1, 65):
        acc += 1.0 / math.log2(k + 1.0)
        lut[k] = 1.0 / acc
    return lut


def train_fold_gpu(
    ck: dict, n_extras: int, phi_knots: np.ndarray,
    val: FastSplit, test: FastSplit,
    tr_feeds: np.ndarray, va_feeds: np.ndarray | None,
    teacher_val: torch.Tensor | None, kd_w: float, kd_temp: float,
    epochs: int, lr: float, extras_mult: float, wd: float, l2sp_wd: float,
    max_cand: int, max_feeds: int, seed: int, dev: torch.device, idcg_lut: torch.Tensor,
    behav_ckpt: Path | None = None,
) -> tuple[np.ndarray | None, np.ndarray]:
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = load_ranker_any(ck, n_extras, phi_knots, dev, behav_ckpt=behav_ckpt)
    anchor = {n: p.detach().clone().float() for n, p in model.named_parameters() if p.requires_grad and not n.startswith("finetune_mlp.")}
    extra_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("finetune_mlp.")]
    base_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("finetune_mlp.")]
    opt = torch.optim.AdamW([
        {"params": base_p, "lr": lr, "weight_decay": 0.0},
        {"params": extra_p, "lr": lr * extras_mult, "weight_decay": wd},
    ], fused=(dev.type == "cuda"))
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.99))
    batches_ep = plan_bucket_batches(val.feed_sizes, tr_feeds, max_cand, max_feeds, True, rng)
    tot_steps = max(1, len(batches_ep) * epochs)
    warm = min(25, tot_steps // 5)
    ema_from = max(1, len(batches_ep) // 2)
    step = 0

    use_bf16 = (dev.type == "cuda" and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_amp = (dev.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

    model.train()
    for _ in range(epochs):
        for bf in plan_bucket_batches(val.feed_sizes, tr_feeds, max_cand, max_feeds, True, rng):
            step += 1
            wf = min(1.0, step / max(1, warm))
            cf = 0.5 * (1.0 + math.cos(math.pi * min(step, tot_steps) / tot_steps))
            lr_b = lr * wf * cf
            opt.param_groups[0]["lr"] = lr_b
            opt.param_groups[1]["lr"] = lr_b * extras_mult
            b = val.gather(bf)
            d = model.dense_features(b)
            with torch.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
                sc = model(b, d)
            sc_f = sc.float()
            mask = b["cand_mask"]; tgt = b["target"]
            lp = F.log_softmax(sc_f.masked_fill(~mask, PADDING_LOGIT), dim=1)
            w_idcg = idcg_lut[tgt.sum(1).long().clamp(0, 64)].unsqueeze(1)
            loss_h = -(w_idcg * tgt * lp).sum() / float(max_feeds)
            if teacher_val is not None and kd_w > 0.0:
                t_sc = teacher_val[b["cand_row"]]
                s_lp = F.log_softmax((sc_f / kd_temp).masked_fill(~mask, PADDING_LOGIT), dim=1)
                t_p = F.softmax((t_sc / kd_temp).masked_fill(~mask, PADDING_LOGIT), dim=1)
                loss_k = (-(t_p * s_lp).sum() / float(max_feeds)) * (kd_temp * kd_temp)
                loss = (1.0 - kd_w) * loss_h + kd_w * loss_k
            else:
                loss = loss_h
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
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
    vp = predict_split(eval_m, val, va_feeds) if va_feeds is not None else None
    tp = predict_split(eval_m, test)
    return vp, tp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nn-dir", type=Path, default=ROOT / "artifacts/nn")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data/competition")
    ap.add_argument("--f32-dir", type=Path, default=Path("/data/avito_v042/f32"))
    ap.add_argument("--g16-old", type=Path, default=Path("/data/avito_v042/global16"))
    ap.add_argument("--g16-v3", type=Path, required=True)
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/data/avito_v049_cpu/hfeat"))
    ap.add_argument("--runs-v42", type=Path, default=ROOT / "runs/v042")
    ap.add_argument("--v60-dir", type=Path, required=True)
    ap.add_argument("--v70-dir", type=Path, required=True)
    ap.add_argument("--fresh-dir", type=Path, required=True)
    ap.add_argument("--v80-out-dir", type=Path, default=None)
    ap.add_argument("--kd-teacher", type=Path, default=None)
    ap.add_argument("--kd-w", type=float, default=0.0)
    ap.add_argument("--behav-ckpt", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--max-cand", type=int, default=24576)
    ap.add_argument("--max-feeds", type=int, default=256)
    ap.add_argument("--chrono-full-val", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed-offset", type=int, default=1000, help="Added to all internal fold/fwd/fullval seeds for independent seed bagging.")
    ap.add_argument("--exclude-scrollmle", action="store_true", help="Match exact Dec-4 Gen-11 GOLD6/7 feature columns (omit Dec-5 scrollmle_itemeb8/krig14).")
    a = ap.parse_args()

    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    a.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"=== v080 GPU FT_reg_GOLD6 [{a.name}] ep={a.epochs} seeds={a.n_seeds} kd_w={a.kd_w} dev={dev} ===", flush=True)

    phi_knots = np.load(a.runs_v42 / "f5_physics.npz")["phi_knots"].astype(np.float32)
    fit_v, tune_v, late_v = val_splits(str(a.nn_dir))
    m_v = np.load(a.nn_dir / "val/m.npy").astype(np.int32)
    y_v = np.load(a.nn_dir / "val/target.npy").astype(np.int8)
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    all_v = m_v > 0
    idcg_lut = make_idcg_lut(dev)

    Xv, Xt = build_gold6_gpu_extras(a.nn_dir, a.hfeat_dir, a.g16_old, a.g16_v3, a.runs_v42, a.v60_dir, a.v70_dir, a.fresh_dir, a.v80_out_dir, exclude_scrollmle=a.exclude_scrollmle)
    t_use = None
    if a.kd_teacher is not None and a.kd_teacher.exists() and a.kd_w > 0.0:
        t_use = torch.from_numpy((np.load(a.kd_teacher).astype(np.float32) * 1.15)).to(dev)
        print(f"  [KD] loaded zero-val-leak teacher {a.kd_teacher.name}", flush=True)

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    vw = ck["cfg"]["view_name"]
    gd = a.g16_old if "g16" in vw else None
    vs = FastSplit("val", vw, a.nn_dir, a.data_dir, a.hfeat_dir, a.f32_dir, gd, dev, storage="gpu")
    ts = FastSplit("test", vw, a.nn_dir, a.data_dir, a.hfeat_dir, a.f32_dir, gd, dev, storage="gpu")
    n_ex = attach_scaled_extras(vs, ts, Xv, Xt)
    del Xv, Xt; gc.collect()

    m0 = load_ranker_any(ck, 0, phi_knots, dev, behav_ckpt=a.behav_ckpt).eval()
    p0_v = predict_split(m0, vs)
    nd0 = ndcg_by_group(y_v, p0_v, m_v, (None,))["ndcg"]
    print(f"  [zero-shot {a.name}] ALL={nd0.mean():.5f} LATE={nd0[late_v].mean():.5f} Q={qsm_loss_np(p0_v,y_v,m_v,all_v):.5f}", flush=True)
    del m0

    # Strict chronological FWD check (fit+tune -> late)
    tr_fwd = np.flatnonzero(fit_v | tune_v); va_fwd = np.flatnonzero(late_v)
    fwd_v = np.zeros(vs.n_cand, dtype=np.float64)
    for si in range(a.n_seeds):
        fv, _ = train_fold_gpu(ck, n_ex, phi_knots, vs, ts, tr_fwd, va_fwd, t_use, a.kd_w, 1.1,
                               a.epochs, a.lr, 25.0, 0.05, 1.0, a.max_cand, a.max_feeds, a.seed_offset + 700 + si * 19, dev, idcg_lut, behav_ckpt=a.behav_ckpt)
        fwd_v += fv / a.n_seeds
    print(f"  [FWD {a.n_seeds}s] LATE={ndcg_by_group(y_v,fwd_v,m_v,(None,))['ndcg'][late_v].mean():.5f} Qlf={qsm_loss_np(fwd_v,y_v,m_v,late_v):.5f}", flush=True)

    # Full 5-fold unified seed42 OOF + bagged test
    folds = make_seed42_user_folds(np.load(a.nn_dir / "val/user_id.npy"), np.load(a.nn_dir / "val/feed_id.npy"), 5)
    oof_v = np.zeros(vs.n_cand, dtype=np.float64)
    bag_t = np.zeros(ts.n_cand, dtype=np.float64)
    for k, (tr_f, va_f) in enumerate(folds):
        for si in range(a.n_seeds):
            vv, tt = train_fold_gpu(ck, n_ex, phi_knots, vs, ts, tr_f, va_f, t_use, a.kd_w, 1.1,
                                    a.epochs, a.lr, 25.0, 0.05, 1.0, a.max_cand, a.max_feeds, a.seed_offset + 100 + k * 37 + si * 11, dev, idcg_lut, behav_ckpt=a.behav_ckpt)
            for f in va_f:
                sl = slice(int(co_v[f]), int(co_v[f + 1]))
                oof_v[sl] += vv[sl] / a.n_seeds
            bag_t += tt / float(5 * a.n_seeds)

    np.save(a.out_dir / "val_ft_scores.npy", oof_v.astype(np.float32))
    np.save(a.out_dir / "val_fwd_scores.npy", fwd_v.astype(np.float32))
    np.save(a.out_dir / "test_ft_scores.npy", bag_t.astype(np.float32))

    if a.chrono_full_val:
        full_f = np.arange(len(m_v), dtype=np.int64)
        full_t = np.zeros(ts.n_cand, dtype=np.float64)
        for si in range(a.n_seeds):
            _, tt = train_fold_gpu(ck, n_ex, phi_knots, vs, ts, full_f, None, t_use, a.kd_w, 1.1,
                                   a.epochs, a.lr, 25.0, 0.05, 1.0, a.max_cand, a.max_feeds, a.seed_offset + 900 + si * 23, dev, idcg_lut, behav_ckpt=a.behav_ckpt)
            full_t += tt / a.n_seeds
        np.save(a.out_dir / "test_ft_fullval_scores.npy", full_t.astype(np.float32))

    nd = ndcg_by_group(y_v, oof_v, m_v, (None,))["ndcg"]
    ndf = ndcg_by_group(y_v, fwd_v, m_v, (None,))["ndcg"]
    print(f"[DONE GPU GOLD6 {a.name} in {(time.time()-t0)/60:.1f}m] ALL={nd.mean():.5f} ({nd.mean()-nd0.mean():+.5f}) "
          f"LATE={nd[late_v].mean():.5f} FWD={ndf[late_v].mean():.5f} | "
          f"Q={qsm_loss_np(oof_v,y_v,m_v,all_v):.5f} Ql={qsm_loss_np(oof_v,y_v,m_v,late_v):.5f} Qlf={qsm_loss_np(fwd_v,y_v,m_v,late_v):.5f} | "
          f"par={100*bag_t.std()/max(oof_v.std(),1e-6):.1f}%", flush=True)


if __name__ == "__main__":
    main()
