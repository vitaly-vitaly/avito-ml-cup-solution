"""Decoupled L2-SP 5-Fold User-Grouped + Forward Chronological Fine-Tune (`FT_reg_LIVE` / `FT_reg_Found12`)!

Upgrades over tools/finetune_muon_tabr.py:
  1. Supports MuonTabRRanker, NextItemCrossSetRanker, AND NextItemV2RoPERanker checkpoints automatically!
  2. Uses exact Decoupled L2-SP anchor (`--l2sp-wd 1.0 --lr 1.5e-5 --extras-mult 25.0 --epochs 3`, proven to crush
     orig_FT by -0.009 to -0.015 QSM on NI1/NI3/NI4!).
  3. Injects brand-new orthogonal extras directly BEFORE Cross/Set-Attention:
       - Exact classic hivaze 31 + pre + gk26 (68 cols)
       - Optional 584M RoPE Foundation 12-col Sep-29-fresh causal intent (`--found12-dir`)
       - Optional 64-d Collaborative Spectral Graph SVD 10-col (`--gsvd-dir`)
       - Optional Zero-s1 Real-Time In-Window Physics: LG36_pure (33) + SEM24_pure (17) (`--include-live 1`)
  4. Runs BOTH exact 5-fold seed42 user-grouped OOF AND strict Forward Chronological (`fit+tune -> late`)!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import (
    PADDING_LOGIT,
    FastSplit,
    MuonTabRRanker,
    plan_bucket_batches,
    predict_split,
)
from avito.nextitem_ranker import NextItemCrossSetRanker
from tools.finetune_muon_tabr import (
    attach_scaled_extras,
    build_finetune_extras_matrix,
    make_seed42_user_folds,
)

SEM_PURE_COLS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 16, 20, 21]
LG_PURE_COLS = [0, 1, 2, 3, 4, 5, 6, 7] + list(range(11, 36))


def load_ranker_with_extras(ck: dict, n_extras: int, phi_knots: np.ndarray | None, dev: torch.device):
    arch = ck.get("arch", "muon_tabr")
    cfg = dict(ck["cfg"])
    cfg["n_finetune_extras"] = n_extras
    if arch == "nextitem_v2_rope":
        from nextitem_v2_gpu import NextItemV2RoPERanker
        model = NextItemV2RoPERanker(**cfg, phi_knots=phi_knots).to(dev)
    elif arch == "dcn_v2":
        from train_dcn_v2_gpu import DCNTabMV2Ranker
        cfg.pop("n_finetune_extras", None); cfg.pop("arch", None)
        model = DCNTabMV2Ranker(**cfg, phi_knots=phi_knots).to(dev)
        if n_extras > 0:
            d = model.d_model
            model.finetune_mlp = torch.nn.Sequential(torch.nn.Linear(n_extras, 2 * d), torch.nn.GELU(), torch.nn.Linear(2 * d, d)).to(dev)
            torch.nn.init.zeros_(model.finetune_mlp[2].weight); torch.nn.init.zeros_(model.finetune_mlp[2].bias)
    elif arch == "sim_ndcg":
        from train_sim_ndcg_gpu import SIMNDCGRanker
        cfg.pop("n_finetune_extras", None); cfg.pop("arch", None)
        model = SIMNDCGRanker(**cfg, phi_knots=phi_knots).to(dev)
        if n_extras > 0:
            d = model.d_model
            model.finetune_mlp = torch.nn.Sequential(torch.nn.Linear(n_extras, 2 * d), torch.nn.GELU(), torch.nn.Linear(2 * d, d)).to(dev)
            torch.nn.init.zeros_(model.finetune_mlp[2].weight); torch.nn.init.zeros_(model.finetune_mlp[2].bias)
    elif arch == "slatepair_v2":
        from train_slatepair_v2_gpu import SlatePairV2Ranker
        cfg.pop("n_finetune_extras", None); cfg.pop("arch", None)
        model = SlatePairV2Ranker(**cfg, phi_knots=phi_knots).to(dev)
        if n_extras > 0:
            d = model.d_model
            model.finetune_mlp = torch.nn.Sequential(torch.nn.Linear(n_extras, 2 * d), torch.nn.GELU(), torch.nn.Linear(2 * d, d)).to(dev)
            torch.nn.init.zeros_(model.finetune_mlp[2].weight); torch.nn.init.zeros_(model.finetune_mlp[2].bias)
    elif arch == "nextitem_crossset":
        model = NextItemCrossSetRanker(**cfg, phi_knots=phi_knots).to(dev)
    else:
        model = MuonTabRRanker(**cfg, phi_knots=phi_knots).to(dev)
    missing, unexpected = model.load_state_dict(ck["state"], strict=False)
    for k in missing:
        assert k.startswith("finetune_mlp."), f"Unexpected missing key: {k}"
    assert not unexpected, f"Unexpected keys: {unexpected}"
    model.use_validation_domain()
    return model


def listwise_ce(scores: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, max_feeds: int) -> torch.Tensor:
    log_p = torch.log_softmax(scores.masked_fill(~mask, PADDING_LOGIT), dim=1)
    mass = target.sum(1)
    ok = (mass > 0).float()
    per_feed = -(target * log_p).sum(1) / mass.clamp_min(1.0)
    return (per_feed * ok).sum() / float(max_feeds)


def train_one_fold(
    ck: dict, n_extras: int, phi_knots: np.ndarray | None, val: FastSplit, test: FastSplit,
    tr_feeds: np.ndarray, va_feeds: np.ndarray, a, seed: int, dev: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = load_ranker_with_extras(ck, n_extras, phi_knots, dev)
    anchor = {n: p.detach().clone().float() for n, p in model.named_parameters() if p.requires_grad and not n.startswith("finetune_mlp.")}

    extra_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("finetune_mlp.")]
    base_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("finetune_mlp.")]
    opt = torch.optim.AdamW(
        [
            {"params": base_p, "lr": a.lr, "weight_decay": 0.0},
            {"params": extra_p, "lr": a.lr * a.extras_mult, "weight_decay": a.wd},
        ],
        fused=(dev.type == "cuda"),
    )
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.99))
    batches_ep = plan_bucket_batches(val.feed_sizes, tr_feeds, a.max_cand, a.max_feeds, True, rng)
    total_steps = max(1, len(batches_ep) * a.epochs)
    warm = min(30, total_steps // 5)
    ema_from = max(1, len(batches_ep) // 2)
    step = 0

    model.train()
    for ep in range(a.epochs):
        plan = plan_bucket_batches(val.feed_sizes, tr_feeds, a.max_cand, a.max_feeds, True, rng)
        for bf in plan:
            step += 1
            w_f = min(1.0, step / max(1, warm))
            c_f = 0.5 * (1.0 + math.cos(math.pi * min(step, total_steps) / total_steps))
            lr_b = a.lr * w_f * c_f
            opt.param_groups[0]["lr"] = lr_b
            opt.param_groups[1]["lr"] = lr_b * a.extras_mult

            b = val.gather(bf)
            d = model.dense_features(b)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                sc = model(b, d)
            loss = listwise_ce(sc, b["target"], b["cand_mask"], a.max_feeds)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if a.l2sp_wd > 0.0:
                al = lr_b * a.l2sp_wd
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
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--nn-dir", type=Path, default=Path("/content/avito/artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("/content/avito/data/competition"))
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/content/avito/hivaze_feats"))
    ap.add_argument("--f32-dir", type=Path, default=Path("/content/avito/f32"))
    ap.add_argument("--g16-dir", type=Path, default=Path("/content/avito/global16"))
    ap.add_argument("--gk26-dir", type=Path, default=Path("/content/avito/runs/v042/causal_292k_graph_ev"))
    ap.add_argument("--gsvd-dir", type=Path, default=None)
    ap.add_argument("--found12-dir", type=Path, default=None)
    ap.add_argument("--behav12-dir", type=Path, default=None)
    ap.add_argument("--live-dir", type=Path, default=None, help="Dir containing val/test_lg36.npy & val/test_sem24.npy")
    ap.add_argument("--include-live", type=int, default=0)
    ap.add_argument("--extra-val", type=Path, nargs="*", default=[], help="Optional extra clean val .npy feature packs")
    ap.add_argument("--extra-test", type=Path, nargs="*", default=[], help="Optional extra clean test .npy feature packs")
    ap.add_argument("--no-luo11", type=int, default=1, help="Strip poisoned future-test-leaking luo11 cols [1:15] from hivaze extras (ALWAYS 1!)")
    ap.add_argument("--phi-npz", type=Path, default=Path("/content/avito/runs/v042/f5_physics.npz"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--extras-mult", type=float, default=25.0)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--l2sp-wd", type=float, default=1.0)
    ap.add_argument("--max-cand", type=int, default=24576)
    ap.add_argument("--max-feeds", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    a.output.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    view_name = ck["cfg"]["view_name"]
    phi_knots = np.load(a.phi_npz)["phi_knots"].astype(np.float32) if a.phi_npz.exists() else None
    f32 = a.f32_dir if a.f32_dir.exists() else None
    g16 = a.g16_dir if ("g16" in view_name and a.g16_dir.exists()) else None

    val = FastSplit("val", view_name, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="gpu")
    test = FastSplit("test", view_name, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="gpu")

    extra_dirs = {"pre": a.hfeat_dir / "traj_enc", "gk26": a.gk26_dir}
    bv = build_finetune_extras_matrix("val", a.hfeat_dir, a.nn_dir, extra_dirs)
    bt = build_finetune_extras_matrix("test", a.hfeat_dir, a.nn_dir, extra_dirs)
    if a.no_luo11:
        # Cols 1..14 are luo11[0], luo_rk, luo_zsl, luo_gap, luo11[1:11] -> future-test history leak!
        bv = np.hstack([bv[:, :1], bv[:, 15:]])
        bt = np.hstack([bt[:, :1], bt[:, 15:]])
        print(f"[FT_reg] STRIPPED 14 poisoned luo11 cols -> clean base extras={bv.shape[1]}!", flush=True)
    Xv_parts = [bv]
    Xt_parts = [bt]

    if a.found12_dir and (a.found12_dir / "val_found12.npy").exists():
        Xv_parts.append(np.load(a.found12_dir / "val_found12.npy").astype(np.float32))
        Xt_parts.append(np.load(a.found12_dir / "test_found12.npy").astype(np.float32))
        print("[FT_reg] +12 584M RoPE Foundation Intent cols!", flush=True)
    if a.behav12_dir and (a.behav12_dir / "val_behav12.npy").exists():
        Xv_parts.append(np.load(a.behav12_dir / "val_behav12.npy").astype(np.float32))
        Xt_parts.append(np.load(a.behav12_dir / "test_behav12.npy").astype(np.float32))
        print("[FT_reg] +12 584M Dual-Space Behavioral Metric cols!", flush=True)
    if a.gsvd_dir and (a.gsvd_dir / "val_graph_svd64.npy").exists():
        Xv_parts.append(np.load(a.gsvd_dir / "val_graph_svd64.npy").astype(np.float32))
        Xt_parts.append(np.load(a.gsvd_dir / "test_graph_svd64.npy").astype(np.float32))
        print("[FT_reg] +10 Collaborative Graph-SVD64 cols!", flush=True)
    if a.include_live and a.live_dir:
        v_lg = np.load(a.live_dir / "val_lg36.npy").astype(np.float32)[:, LG_PURE_COLS]
        t_lg = np.load(a.live_dir / "test_lg36.npy").astype(np.float32)[:, LG_PURE_COLS]
        v_sm = np.load(a.live_dir / "val_sem24.npy").astype(np.float32)[:, SEM_PURE_COLS]
        t_sm = np.load(a.live_dir / "test_sem24.npy").astype(np.float32)[:, SEM_PURE_COLS]
        Xv_parts.extend([v_lg, v_sm])
        Xt_parts.extend([t_lg, t_sm])
        print("[FT_reg] +50 Real-Time In-Window Live-Physics cols (LG33 + SEM17)!", flush=True)
    for vp, tp in zip(a.extra_val, a.extra_test):
        av = np.load(vp).astype(np.float32)
        at = np.load(tp).astype(np.float32)
        if av.ndim == 1: av = av[:, None]
        if at.ndim == 1: at = at[:, None]
        Xv_parts.append(av)
        Xt_parts.append(at)
        print(f"[FT_reg] +{av.shape[1]} extra clean cols ({vp.name})!", flush=True)

    Xv = np.nan_to_num(np.hstack(Xv_parts), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    Xt = np.nan_to_num(np.hstack(Xt_parts), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    n_extras = attach_scaled_extras(val, test, Xv, Xt)
    print(f"[FT_reg] ckpt={a.ckpt.name} arch={ck.get('arch','mt')} view={view_name} n_extras={n_extras} seeds={a.n_seeds}", flush=True)

    # Baseline zero-FT eval
    m0 = load_ranker_with_extras(ck, n_extras, phi_knots, dev).eval()
    base_v = predict_split(m0, val)
    fit_v, tune_v, late_v = val_splits(str(a.nn_dir))
    all_v = val.feed_sizes > 0
    nd0 = ndcg_by_group(val.targets, base_v, val.feed_sizes, (None,))["ndcg"]
    q0 = qsm_loss_np(base_v, val.targets, val.feed_sizes, all_v)
    ql0 = qsm_loss_np(base_v, val.targets, val.feed_sizes, late_v)
    print(f"  [BASE] VAL={nd0.mean():.5f} late={nd0[late_v].mean():.5f} Q={q0:.5f} Ql={ql0:.5f}", flush=True)
    del m0

    # Strict Forward Chronological check (fit+tune -> late!)
    tr_fwd = np.flatnonzero(fit_v | tune_v)
    va_fwd = np.flatnonzero(late_v)
    fwd_v = np.zeros(val.n_cand, dtype=np.float64)
    for si in range(a.n_seeds):
        fv, _ = train_one_fold(ck, n_extras, phi_knots, val, test, tr_fwd, va_fwd, a, 700 + si * 19, dev)
        fwd_v += fv / float(a.n_seeds)
    ndf = ndcg_by_group(val.targets, fwd_v, val.feed_sizes, (None,))["ndcg"]
    qlf = qsm_loss_np(fwd_v, val.targets, val.feed_sizes, late_v)
    print(f"  [FWD ] late={ndf[late_v].mean():.5f} ({ndf[late_v].mean()-nd0[late_v].mean():+.5f}) Ql={qlf:.5f} ({qlf-ql0:+.5f})", flush=True)

    # Full 5-fold seed42 user-grouped OOF + bagged test
    folds = make_seed42_user_folds(np.load(a.nn_dir / "val/user_id.npy"), np.load(a.nn_dir / "val/feed_id.npy"), 5)
    co_v = np.r_[0, np.cumsum(val.feed_sizes, dtype=np.int64)]
    oof_v = np.zeros(val.n_cand, dtype=np.float64)
    bag_t = np.zeros(test.n_cand, dtype=np.float64)
    for k, (tr_f, va_f) in enumerate(folds):
        for si in range(a.n_seeds):
            vv, tt = train_one_fold(ck, n_extras, phi_knots, val, test, tr_f, va_f, a, 100 + k * 37 + si * 11, dev)
            for f in va_f:
                sl = slice(int(co_v[f]), int(co_v[f + 1]))
                oof_v[sl] += vv[sl] / float(a.n_seeds)
            bag_t += tt / float(5 * a.n_seeds)

    nd_o = ndcg_by_group(val.targets, oof_v, val.feed_sizes, (None,))["ndcg"]
    qo = qsm_loss_np(oof_v, val.targets, val.feed_sizes, all_v)
    qlo = qsm_loss_np(oof_v, val.targets, val.feed_sizes, late_v)
    np.save(a.output / "val_ft_scores.npy", oof_v.astype(np.float32))
    np.save(a.output / "val_fwd_scores.npy", fwd_v.astype(np.float32))
    np.save(a.output / "test_ft_scores.npy", bag_t.astype(np.float32))
    print(
        f"[DONE FT_reg] VAL={nd_o.mean():.5f} ({nd_o.mean()-nd0.mean():+.5f}) late={nd_o[late_v].mean():.5f} "
        f"| Q={qo:.5f} ({qo-q0:+.5f}) Ql={qlo:.5f} ({qlo-ql0:+.5f}) | par={100*bag_t.std()/max(oof_v.std(),1e-6):.1f}% in {(time.time()-t0)/60:.1f}m!",
        flush=True,
    )


if __name__ == "__main__":
    main()
