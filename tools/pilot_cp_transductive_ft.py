"""Pilot: transductive val fine-tune with Counter-Physics soft labels on the unlabelled held-out fold (CPU).

See runs/plateau_audit/pilot_gate.md for the pre-registered gate. Arms share folds, seeds, epochs and the
labelled-feed step schedule; only the extra unlabelled feeds (held-out fold, soft targets) differ.

  .venv/bin/python -u -m tools.pilot_cp_transductive_ft --arm ctrl|cp|nocp [--time-probe]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from avito.muon_tabr_ranker import (
    PADDING_LOGIT,
    FastSplit,
    MuonTabRRanker,
    plan_bucket_batches,
    predict_split,
)
from tools.finetune_muon_tabr import (
    attach_scaled_extras,
    build_finetune_extras_matrix,
    make_seed42_user_folds,
)

CKPT = Path("/data/avito_v045/MT18_edge_g16_pfdclean_s972/last.pt")
NN = Path("artifacts/nn")
C = Path("runs/plateau_audit/cache")
OUT = Path("runs/plateau_audit/pilot")


def teacher_logits(with_cp: bool) -> np.ndarray:
    """Calibrated, label-free-per-feed v049 val score (every val-trained part is OOF)."""
    ld = lambda n: np.load(C / f"{n}.npy").astype(np.float64)  # noqa: E731
    y = np.load(C / "A_y_v.npy").astype(np.float64)
    s = ld("v049_s1_vo") + ld("rv_v") + ld("v049_s2_o") + (ld("wcp_v") if with_cp else 0.0)
    a = minimize(lambda w: np.mean(np.logaddexp(0.0, w[0] * s + w[1]) - y * (w[0] * s + w[1])), [1.0, -4.0], method="BFGS").x
    return (a[0] * s).astype(np.float32)


def loss_fn(sc, tgt, mask, unl, soft, max_feeds, w_unl):
    log_p = torch.log_softmax(sc.masked_fill(~mask, PADDING_LOGIT), dim=1)
    clicks = tgt.sum(1)
    t_hard = tgt / clicks.clamp_min(1.0).unsqueeze(1)
    w = (clicks > 0).float()
    if soft is not None:
        t_soft = torch.softmax(soft.masked_fill(~mask, PADDING_LOGIT), dim=1) * mask
        t = torch.where(unl.unsqueeze(1), t_soft, t_hard)
        w = torch.where(unl, torch.full_like(w, w_unl), w)
    else:
        t = t_hard
    return ((-(t * log_p).sum(1)) * w).sum() / float(max_feeds)


def train(ck, phi, val, lab_f, unl_f, soft_g, n_extras, seed, a, dev, time_probe=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cfg = dict(ck["cfg"])
    cfg["n_finetune_extras"] = n_extras
    model = MuonTabRRanker(**cfg, phi_knots=phi).to(dev)
    missing, unexpected = model.load_state_dict(ck["state"], strict=False)
    assert all(k.startswith("finetune_mlp.") for k in missing) and not unexpected
    model.use_validation_domain()
    model.train()
    named = list(model.named_parameters())
    opt = torch.optim.AdamW([
        {"params": [p for n, p in named if not n.startswith("finetune_mlp.")], "lr_mult": 1.0},
        {"params": [p for n, p in named if n.startswith("finetune_mlp.")], "lr_mult": a.extras_mult},
    ], lr=a.lr, weight_decay=0.02)
    unl_set = np.zeros(len(val.feed_sizes), bool)
    if unl_f is not None:
        unl_set[unl_f] = True
    feeds = lab_f if unl_f is None else np.concatenate([lab_f, unl_f])
    # equal labelled exposure for all arms: `epochs` full passes over (labelled + unlabelled) feeds,
    # so every arm sees each labelled feed exactly `epochs` times; unlabelled feeds only add steps
    steps_per_ep = len(plan_bucket_batches(val.feed_sizes, feeds, a.max_cand, a.max_feeds, shuffle=False))
    total = steps_per_ep * a.epochs
    ema_from = int(0.5 * steps_per_ep)
    avg, step, t0 = None, 0, time.time()
    while step < total:
        for bf in plan_bucket_batches(val.feed_sizes, feeds, a.max_cand, a.max_feeds, shuffle=True, rng=rng):
            if step >= total:
                break
            lr = a.lr * min(1.0, (step + 1) / 30) * 0.5 * (1 + math.cos(math.pi * step / total))
            for g in opt.param_groups:
                g["lr"] = lr * g["lr_mult"]
            b = val.gather(bf)
            sc = model(b, model.dense_features(b))
            unl = torch.from_numpy(unl_set[np.asarray(bf)]).to(dev)
            soft = soft_g[b["cand_row"]] if soft_g is not None else None
            loss = loss_fn(sc, b["target"], b["cand_mask"], unl, soft, a.max_feeds, a.w_unl)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step >= ema_from:
                if avg is None:
                    avg = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.99))
                avg.update_parameters(model)
            step += 1
            if time_probe and step == 20:
                dt = (time.time() - t0) / 20
                print(f"[probe] {dt:.2f}s/step, steps/fold={total}, est per fold {dt*total/60:.1f} min", flush=True)
                return None
    return avg.module


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("ctrl", "cp", "nocp"), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--extras-mult", type=float, default=10.0)
    ap.add_argument("--w-unl", type=float, default=0.5)
    ap.add_argument("--max-cand", type=int, default=8192)
    ap.add_argument("--max-feeds", type=int, default=128)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--time-probe", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device("cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    vn = ck["cfg"]["view_name"]
    phi = np.load("runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)
    hfeat = Path("/data/avito_v045/hivaze_feats")  # fine-tune extras (ctx21_f32, luo11, covis3_f32, hmatch3, traj_enc)
    vfeat = Path("/data/avito_v049_cpu/hfeat")  # model view inputs (covis3, ctx21, xp_imp_c50)
    val = FastSplit("val", vn, NN, Path("data/competition"), vfeat, Path("/data/avito_v042/f32"), Path("/data/avito_v042/global16"), dev, storage="gpu")
    test = FastSplit("test", vn, NN, Path("data/competition"), vfeat, Path("/data/avito_v042/f32"), Path("/data/avito_v042/global16"), dev, storage="gpu")
    extra = {"pre": hfeat / "traj_enc", "gk26": Path("runs/v042/causal_292k_graph_ev")}
    n_extras = attach_scaled_extras(val, test, build_finetune_extras_matrix("val", hfeat, NN, extra), build_finetune_extras_matrix("test", hfeat, NN, extra))
    print(f"[pilot] arm={a.arm} view={vn} n_extras={n_extras}", flush=True)
    # Guard: CPU inference of the stored checkpoint must reproduce MT18's stored train-only val scores
    base_mod = MuonTabRRanker(**ck["cfg"], phi_knots=phi).to(dev)
    base_mod.load_state_dict(ck["state"], strict=True)
    with torch.no_grad():
        bv = predict_split(base_mod, val)
    ref = np.load("/data/avito_v045/MT18_edge_g16_pfdclean_s972/val_scores.npy").astype(np.float64)
    corr = float(np.corrcoef(bv, ref)[0, 1])
    print(f"[pilot] checkpoint parity vs stored val_scores: corr={corr:.6f} max|d|={np.abs(bv-ref).max():.4f}", flush=True)
    assert corr > 0.999, "CPU checkpoint does not reproduce stored MT18 scores — inputs mismatch"
    np.save(OUT / "val_base_cpu.npy", bv)
    del base_mod
    soft_g = None
    if a.arm != "ctrl":
        soft_g = torch.from_numpy(teacher_logits(with_cp=(a.arm == "cp"))).to(dev)
    folds = make_seed42_user_folds(val.user_ids, np.load(NN / "val/feed_id.npy"), 5)
    oof = np.zeros(val.n_cand, np.float32)
    t0 = time.time()
    for fi, (tr_f, va_f) in enumerate(folds):
        mod = train(ck, phi, val, tr_f, None if a.arm == "ctrl" else va_f, soft_g, n_extras, 1000 * fi + a.seed, a, dev, a.time_probe)
        if mod is None:
            return
        mod.eval()
        with torch.no_grad():
            oof += predict_split(mod, val, va_f)
        print(f"  fold {fi} done ({(time.time()-t0)/60:.1f} min)", flush=True)
        del mod
    np.save(OUT / f"val_oof_{a.arm}_s{a.seed}.npy", oof)
    (OUT / f"done_{a.arm}_s{a.seed}.json").write_text(json.dumps(dict(minutes=(time.time() - t0) / 60, args=vars(a))))
    print(f"[pilot] saved {a.arm} in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
