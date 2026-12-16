#!/usr/bin/env python3
"""Wave-1 GPU Suite Part B: `FT_reg_GOLD5` across ALL 7 saved Gen-9/10 checkpoints!

Design (strictly honoring E08 falsification of zero-shot g16_v3 input hot-swap!):
  - Frozen `FastSplit` inputs keep their EXACT training-time `global16` & `xp_imp_c50` distributions (zero OOD shift!).
  - Instead, `g16_v3_clean - g16_old` (16 cols) + `xp_imp_c50_ref - xp_imp_c50_old` (1 col) +
    `crowd8` (+1.60s..+2.14s) + `lgv3` past-only features (14 cols) are appended directly into `finetune_extras`
    so the fine-tuning MLP learns the exact zero-lag freshness residual cleanly!
  - ZERO `luo11` poison (strips cols [1:15]), exact per-pos-feed `denom` fix,
    and clean 2-way ablation of Zero-Val-Leak Privileged Soft-Target KD (`kd_w=0.0` vs `0.30`)!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

sys.path.insert(0, "/content/avito")
sys.path.insert(0, "/content/avito/gpu_v060")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import PADDING_LOGIT, FastSplit, plan_bucket_batches, predict_split
from tools.finetune_muon_tabr import attach_scaled_extras, build_finetune_extras_matrix, make_seed42_user_folds
from tools.v060.train_ft_reg_live_gpu import load_ranker_with_extras


def xp_col_index(view_name: str) -> int:
    if view_name == "full_g16":
        return 3
    if view_name == "full_luo_g16":
        return 8
    if view_name == "poplight":
        return 20
    return -1


def override_xp(split_obj: FastSplit, view_name: str, xp_path: Path):
    col = xp_col_index(view_name)
    if col >= 0 and xp_path.exists():
        xp = np.clip(np.load(xp_path).astype(np.float32), -10.0, 10.0)
        split_obj.inputs[:, col] = torch.from_numpy(xp).to(device=split_obj.inputs.device, dtype=split_obj.inputs.dtype)


def listwise_ce_exact(scores: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    log_p = F.log_softmax(scores.masked_fill(~mask, PADDING_LOGIT), dim=1)
    mass = target.sum(1)
    ok = (mass > 0).float()
    per_feed = -(target * log_p).sum(1) / mass.clamp_min(1.0)
    return (per_feed * ok).sum() / ok.sum().clamp_min(1.0)


def listwise_kl_soft(scores: torch.Tensor, teacher_logits: torch.Tensor, mask: torch.Tensor, temp: float = 1.0) -> torch.Tensor:
    s_lp = F.log_softmax((scores / temp).masked_fill(~mask, PADDING_LOGIT), dim=1)
    t_p = F.softmax((teacher_logits / temp).masked_fill(~mask, PADDING_LOGIT), dim=1)
    kl = -(t_p * s_lp).sum(1)
    return kl.mean() * (temp * temp)


def train_gold5_fold(
    ck: dict, n_extras: int, phi_knots: np.ndarray | None,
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
    opt = torch.optim.AdamW(
        [{"params": base_p, "lr": lr, "weight_decay": 0.0}, {"params": extra_p, "lr": lr * extras_mult, "weight_decay": wd}],
        fused=(dev.type == "cuda"),
    )
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.99))
    batches_ep = plan_bucket_batches(val.feed_sizes, tr_feeds, max_cand, max_feeds, True, rng)
    total_steps = max(1, len(batches_ep) * epochs)
    warm = min(30, total_steps // 5)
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
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                sc = model(b, d)
            loss_h = listwise_ce_exact(sc.float(), b["target"], b["cand_mask"])
            if teacher_val is not None and kd_w > 0.0:
                t_sc = teacher_val[b["cand_rows"].to(teacher_val.device)].to(dev, non_blocking=True)
                loss_k = listwise_kl_soft(sc.float(), t_sc, b["cand_mask"], temp=kd_temp)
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
    ap.add_argument("--base", type=Path, default=Path("/content/avito"))
    ap.add_argument("--tg-out", type=Path, default=Path("/content/avito/runs/v070/transgraph_v1"))
    ap.add_argument("--out", type=Path, default=Path("/content/avito/runs/v070/wave1_rescore_gold5"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    nn_dir = a.base / "artifacts/nn"
    data_dir = a.base / "data/competition"
    hfeat_dir = a.base / "hivaze_feats"
    f32_dir = a.base / "f32"
    g16_old = a.base / "global16"
    g16_v3 = a.base / "g16_v3_clean"
    phi_knots = np.load(a.base / "runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)

    fit_v, tune_v, late_v = val_splits(str(nn_dir))
    m_v = np.load(nn_dir / "val/m.npy").astype(np.int32)
    y_v = np.load(nn_dir / "val/target.npy").astype(np.int8)
    all_v = m_v > 0

    models_spec = [
        ("ni2_e60", a.base / "ckpts/ni2_full_g4_e60_best_qsm.pt"),
        ("dcn_e60", a.base / "ckpts/dcn_v2_g4_e60_best_qsm.pt"),
        ("dcn_w1", a.base / "ckpts/dcn_v2_full_g16_best_qsm.pt"),
        ("slate_e52", a.base / "ckpts/slatepair_v2_g4_e52_best_qsm.pt"),
        ("sim_e34", a.base / "ckpts/sim_qsm_g4_e34_best_qsm.pt"),
        ("mt18", a.base / "ckpts/MT18_last.pt"),
        ("ni2_pop", a.base / "ckpts/gen9_ni2_poplight_best_qsm.pt"),
    ]
    models_spec = [(nm, p) for nm, p in models_spec if p.exists()]

    # =========================================================================
    # PART 1: LOAD EXACT TRAIN-ONLY BASELINES (NO ZERO-SHOT g16_v3 OOD SWAP!)
    # =========================================================================
    print("=== PART 1: BUILD 100% ZERO-VAL-LEAK PRIVILEGED TEACHER (ORIG g16!) ===", flush=True)
    rescore_dir = a.out / "rescore_g16v3"
    rescore_dir.mkdir(parents=True, exist_ok=True)
    tr_preds_v = {}
    splits_cache = {}
    for nm, ck_p in models_spec:
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        vw = ck["cfg"]["view_name"]
        if vw not in splits_cache:
            gd = g16_old if "g16" in vw else None
            vs = FastSplit("val", vw, nn_dir, data_dir, hfeat_dir, f32_dir, gd, dev, storage="gpu")
            splits_cache[vw] = vs
        vs = splits_cache[vw]
        m = load_ranker_with_extras(ck, 0, phi_knots, dev).eval()
        pv = predict_split(m, vs)
        tr_preds_v[nm] = pv.astype(np.float64)
        nd = ndcg_by_group(y_v, pv, m_v, (None,))["ndcg"]
        print(f"  [tr_base] {nm:10s} ({vw:8s}) | ALL={nd.mean():.5f} LATE={nd[late_v].mean():.5f} Q={qsm_loss_np(pv,y_v,m_v,all_v):.5f}", flush=True)
        del m
    del splits_cache
    torch.cuda.empty_cache()

    def fc_local(s, m):
        co = np.r_[0, np.cumsum(m, dtype=np.int64)]
        st = co[:-1]
        mu = np.repeat(np.add.reduceat(s, st) / m, m)
        sd = np.repeat(np.sqrt(np.add.reduceat((s - mu) ** 2, st) / m) + 1e-8, m)
        return (s - mu) / sd

    ens_w = {"ni2_e60": 0.25, "dcn_e60": 0.16, "dcn_w1": 0.08, "slate_e52": 0.16, "sim_e34": 0.08, "mt18": 0.12, "ni2_pop": 0.15}

    # =========================================================================
    # PART 2: FT_reg_GOLD5 (orig g16 FastSplit + g16_v3_delta + crowd8 + lgv3_past + ZERO luo11!)
    # =========================================================================
    print("\n=== PART 2: FT_reg_GOLD5 (orig g16 FastSplit + g16_v3_delta + crowd8 + ZERO luo11) ===", flush=True)
    extra_dirs = {"pre": hfeat_dir / "traj_enc", "gk26": a.base / "runs/v042/causal_292k_graph_ev"}
    bv = build_finetune_extras_matrix("val", hfeat_dir, nn_dir, extra_dirs)
    bt = build_finetune_extras_matrix("test", hfeat_dir, nn_dir, extra_dirs)
    # Strip poisoned luo11 cols [1:15]!
    bv = np.hstack([bv[:, :1], bv[:, 15:]])
    bt = np.hstack([bt[:, :1], bt[:, 15:]])

    # Append CLEAN zero-lag residual deltas (`g16_v3 - g16_old` + `xp_ref - xp_old` + `crowd8` + `lgv3` past!)
    g16_dv = np.clip(np.load(g16_v3 / "val_g16.npy").astype(np.float32) - np.load(g16_old / "val_g16.npy").astype(np.float32), -5.0, 5.0)
    g16_dt = np.clip(np.load(g16_v3 / "test_g16.npy").astype(np.float32) - np.load(g16_old / "test_g16.npy").astype(np.float32), -5.0, 5.0)
    xp_dv = np.clip(np.load(g16_v3 / "val_xp_imp_c50_ref.npy").astype(np.float32) - np.load(hfeat_dir / "val/xp_imp_c50.npy").astype(np.float32), -5.0, 5.0)[:, None]
    xp_dt = np.clip(np.load(g16_v3 / "test_xp_imp_c50_ref.npy").astype(np.float32) - np.load(hfeat_dir / "test/xp_imp_c50.npy").astype(np.float32), -5.0, 5.0)[:, None]

    Xv_parts, Xt_parts = [bv, g16_dv, xp_dv], [bt, g16_dt, xp_dt]
    for vp, tp in [
        (a.base / "gpu_v060/outputs/foundation_rope_584m/val_found12.npy", a.base / "gpu_v060/outputs/foundation_rope_584m/test_found12.npy"),
        (a.base / "gpu_v060/outputs/behav_metric/val_behav12.npy", a.base / "gpu_v060/outputs/behav_metric/test_behav12.npy"),
        (a.base / "runs/v042/graph_svd64/val_graph_svd64.npy", a.base / "runs/v042/graph_svd64/test_graph_svd64.npy"),
        (a.base / "v060_feats_fp16/val_gold_ft23.npy", a.base / "v060_feats_fp16/test_gold_ft23.npy"),
        (a.base / "v060_feats_fp16/val_pos_coec10.npy", a.base / "v060_feats_fp16/test_pos_coec10.npy"),
        (a.base / "v060_feats_fp16/val_b2_evict.npy", a.base / "v060_feats_fp16/test_b2_evict.npy"),
        (a.base / "v060_feats_fp16/val_blg7_fz.npy", a.base / "v060_feats_fp16/test_blg7_fz.npy"),
        (a.base / "crowd_f15_v1/val_crowd8.npy", a.base / "crowd_f15_v1/test_crowd8.npy"),
    ]:
        if vp.exists() and tp.exists():
            av, at = np.load(vp).astype(np.float32), np.load(tp).astype(np.float32)
            if av.ndim == 1: av = av[:, None]
            if at.ndim == 1: at = at[:, None]
            Xv_parts.append(av); Xt_parts.append(at)
    Xv = np.nan_to_num(np.hstack(Xv_parts), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    Xt = np.nan_to_num(np.hstack(Xt_parts), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    print(f"[GOLD5] Total clean zero-luo11 extras={Xv.shape[1]} cols", flush=True)

    # Build 100% ZERO-VAL-LABEL-LEAK Privileged Teacher on val!
    # Combines train-only 7-arch v3_g16_xp ensemble + TransGraph-Net v1 delta (trained strictly on train_292k)!
    t_priv_v = np.zeros(len(y_v), dtype=np.float64)
    for nm, w in ens_w.items():
        if nm in tr_preds_v:
            t_priv_v += w * fc_local(tr_preds_v[nm], m_v)
    t_priv_v = fc_local(t_priv_v, m_v)
    tg_v_p = a.tg_out / "val_transgraph_v1.npy"
    if tg_v_p.exists():
        d_tg = np.load(tg_v_p).astype(np.float64)
        t_priv_v = t_priv_v + d_tg
        print(f"[GOLD5] Built 100% ZERO-VAL-LABEL-LEAK Privileged Teacher (7-Arch tr + TransGraph-v1): ALL={ndcg_by_group(y_v, t_priv_v, m_v, (None,))['ndcg'].mean():.5f} Q={qsm_loss_np(t_priv_v, y_v, m_v, all_v):.5f}", flush=True)
    else:
        print(f"[GOLD5] Built 100% ZERO-VAL-LABEL-LEAK 7-Arch tr Teacher (no TG yet): ALL={ndcg_by_group(y_v, t_priv_v, m_v, (None,))['ndcg'].mean():.5f} Q={qsm_loss_np(t_priv_v, y_v, m_v, all_v):.5f}", flush=True)
    # Match logit scale (~1.05 * feed_z) so softmax temperature is calibrated to click entropy!
    t_priv_t = torch.from_numpy((t_priv_v * 1.15).astype(np.float32))

    folds = make_seed42_user_folds(np.load(nn_dir / "val/user_id.npy"), np.load(nn_dir / "val/feed_id.npy"), 5)
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    tr_fwd = np.flatnonzero(fit_v | tune_v)
    va_fwd = np.flatnonzero(late_v)

    def run_gold5_model(nm: str, ck_p: Path, kd_w: float, out_sub: Path):
        out_sub.mkdir(parents=True, exist_ok=True)
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        vw = ck["cfg"]["view_name"]
        gd = g16_old if "g16" in vw else None
        vs = FastSplit("val", vw, nn_dir, data_dir, hfeat_dir, f32_dir, gd, dev, storage="gpu")
        ts = FastSplit("test", vw, nn_dir, data_dir, hfeat_dir, f32_dir, gd, dev, storage="gpu")
        n_ex = attach_scaled_extras(vs, ts, Xv, Xt)
        t_use = t_priv_t if kd_w > 0.0 else None

        # Forward check (fit+tune -> late)
        fwd_v = np.zeros(vs.n_cand, dtype=np.float64)
        for si in range(a.n_seeds):
            fv, _ = train_gold5_fold(ck, n_ex, phi_knots, vs, ts, tr_fwd, va_fwd, t_use, kd_w, 1.0,
                                     a.epochs, 1.5e-5, 25.0, 0.05, 1.0, 24576, 256, 700 + si * 19, dev)
            fwd_v += fv / a.n_seeds

        # Full 5-fold seed42 OOF + 15-bag test
        oof_v = np.zeros(vs.n_cand, dtype=np.float64)
        bag_t = np.zeros(ts.n_cand, dtype=np.float64)
        for k, (tr_f, va_f) in enumerate(folds):
            for si in range(a.n_seeds):
                vv, tt = train_gold5_fold(ck, n_ex, phi_knots, vs, ts, tr_f, va_f, t_use, kd_w, 1.0,
                                          a.epochs, 1.5e-5, 25.0, 0.05, 1.0, 24576, 256, 100 + k * 37 + si * 11, dev)
                for f in va_f:
                    sl = slice(int(co_v[f]), int(co_v[f + 1]))
                    oof_v[sl] += vv[sl] / a.n_seeds
                bag_t += tt / float(5 * a.n_seeds)

        nd = ndcg_by_group(y_v, oof_v, m_v, (None,))["ndcg"]
        ndf = ndcg_by_group(y_v, fwd_v, m_v, (None,))["ndcg"]
        q = float(qsm_loss_np(oof_v, y_v, m_v, all_v))
        ql = float(qsm_loss_np(oof_v, y_v, m_v, late_v))
        qlf = float(qsm_loss_np(fwd_v, y_v, m_v, late_v))
        np.save(out_sub / "val_ft_scores.npy", oof_v.astype(np.float32))
        np.save(out_sub / "val_fwd_scores.npy", fwd_v.astype(np.float32))
        np.save(out_sub / "test_ft_scores.npy", bag_t.astype(np.float32))
        print(
            f"  [GOLD5 {nm:10s} kd={kd_w:.2f}] ALL={nd.mean():.5f} LATE={nd[late_v].mean():.5f} FWD={ndf[late_v].mean():.5f} "
            f"| Q={q:.5f} Ql={ql:.5f} Qlf={qlf:.5f} | par={100*bag_t.std()/max(oof_v.std(),1e-6):.1f}%",
            flush=True,
        )
        del vs, ts
        torch.cuda.empty_cache()
        return q, qlf

    # Step 2a: Clean ablation on ni2_e60: kd_w=0.0 vs kd_w=0.30!
    ni2_ck = dict(models_spec)["ni2_e60"]
    q_h, qlf_h = run_gold5_model("ni2_e60", ni2_ck, 0.00, a.out / "gold5_hard_ni2_e60")
    q_k, qlf_k = run_gold5_model("ni2_e60", ni2_ck, 0.30, a.out / "gold5_kd30_ni2_e60")
    best_kd = 0.30 if (q_k < q_h and qlf_k <= qlf_h + 0.0005) else 0.00
    print(f"\n[GOLD5 ABLATION WINNER] best_kd={best_kd:.2f} (hard Q={q_h:.5f}/Qlf={qlf_h:.5f} vs kd30 Q={q_k:.5f}/Qlf={qlf_k:.5f})", flush=True)

    # Step 2b: Run winning GOLD5 across all remaining 6 checkpoints!
    for nm, ck_p in models_spec:
        if nm == "ni2_e60":
            continue
        run_gold5_model(nm, ck_p, best_kd, a.out / f"gold5_{nm}")

    print(f"\n[DONE WAVE-1 RESCORE + GOLD5 ALL COMPLETE in {(time.time()-t0)/60:.1f}m!]", flush=True)


if __name__ == "__main__":
    main()
