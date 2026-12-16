"""Clean 5-Fold User-Grouped (user_id==0 UNGROUPED!) + Forward Chronological Val Fine-Tune for MuonTabR!

Matches hivaze's exact proven +0.00048 Public LB fine-tune protocol:
  1. GroupKFold(5) by user_id, with EVERY user_id==0 feed assigned its own unique group (-1, -2, ...).
  2. Zero-init finetune_mlp extra branch (n_extras -> 2d -> d) at 10x LR (5e-4 vs 5e-5 base), wd=0.02.
  3. Validation domain row (copied from random-order row), pure listwise CE, 4 epochs, 30-step warmup + cosine.
  4. EMA (0.99 from epoch 0.5) kept at last step (no OOF checkpoint selection!).
  5. Multi-seed averaging (3 seeds per fold -> 3 models OOF per val row, 15 models averaged per test row!).
  6. Also runs strict FORWARD CHRONOLOGICAL check (fit+tune -> late) so we verify zero leakage & true late gain!
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import (
    PADDING_LOGIT,
    FastSplit,
    MuonTabRRanker,
    plan_bucket_batches,
    predict_split,
)
from avito.seqrank import feed_hash_fold


def make_seed42_user_folds(user_ids: np.ndarray, feed_ids: np.ndarray, n_folds: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Exact unified 5-fold user-grouped split matching cv_user_qsm (seed=42) — eliminates P1.6 fold overlap!"""
    u = np.asarray(user_ids, dtype=np.int64)
    f = np.asarray(feed_ids, dtype=np.int64)
    keys = np.where(u > 0, u, -1 - f)
    fold_of_feed = feed_hash_fold(keys.astype(np.uint64), n_folds, seed=42)
    out = []
    for k in range(n_folds):
        tr = np.flatnonzero(fold_of_feed != k)
        va = np.flatnonzero(fold_of_feed == k)
        shared = np.intersect1d(u[tr][u[tr] > 0], u[va][u[va] > 0])
        assert len(shared) == 0, f"Seed42 fold {k} user leak: {len(shared)}"
        out.append((tr, va))
    return out


def make_user_folds(user_ids: np.ndarray, n_folds: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Greedy balanced GroupKFold by user_id with every user_id==0 feed as its own singleton group."""
    u = np.asarray(user_ids, dtype=np.int64)
    groups = np.where(u == 0, -1 - np.arange(len(u), dtype=np.int64), u)
    ug, inv, cnts = np.unique(groups, return_inverse=True, return_counts=True)
    # Assign groups largest-first to fold with fewest feeds (identical to sklearn GroupKFold)
    order = np.argsort(-cnts, kind="stable")
    fold_of_g = np.empty(len(ug), dtype=np.int64)
    fold_sizes = np.zeros(n_folds, dtype=np.int64)
    for gi in order:
        f = int(np.argmin(fold_sizes))
        fold_of_g[gi] = f
        fold_sizes[f] += cnts[gi]
    fold_of_feed = fold_of_g[inv]
    out = []
    for k in range(n_folds):
        tr = np.flatnonzero(fold_of_feed != k)
        va = np.flatnonzero(fold_of_feed == k)
        # Strict leakage assertion for logged-in users
        shared = np.intersect1d(u[tr][u[tr] > 0], u[va][u[va] > 0])
        assert len(shared) == 0, f"Fold {k} user leak: {len(shared)}"
        out.append((tr, va))
    return out


def _feed_rank_z_gap(x: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    co = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    rk = np.empty(len(x), dtype=np.float32)
    z = np.empty(len(x), dtype=np.float32)
    gap = np.empty(len(x), dtype=np.float32)
    for f in range(len(m)):
        o, k = int(co[f]), int(m[f])
        v = np.nan_to_num(x[o : o + k].astype(np.float64), nan=0.0)
        # Average-tie percentile rank (prevents arbitrary row-order rank on 89% zero-tied covis!)
        ord_i = np.argsort(v, kind="mergesort")
        vs = v[ord_i]
        left = np.searchsorted(vs, vs, side="left")
        right = np.searchsorted(vs, vs, side="right") - 1
        r = np.empty(k, dtype=np.float64)
        r[ord_i] = (0.5 * (left + right)) / max(1, k - 1)
        rk[o : o + k] = r.astype(np.float32)
        mu = v.mean()
        sd = v.std()
        z[o : o + k] = ((v - mu) / (sd + 1e-6)).astype(np.float32)
        gap[o : o + k] = (v - v.max()).astype(np.float32)
    return rk, z, gap


def build_finetune_extras_matrix(
    split: str,
    hfeat_dir: Path,
    nn_dir: Path,
    extra_dirs: dict[str, Path] | None = None,
) -> np.ndarray:
    """Assemble clean val/test-only fine-tune extras (exact hivaze 31 non-encoder cols + optional encoder/graph cols)."""
    sd = hfeat_dir / split
    m = np.load(nn_dir / f"{split}/m.npy")
    ctx = np.load(sd / "ctx21_f32.npy").astype(np.float32)  # [N, 21]
    luo11 = np.load(sd / "luo11.npy").astype(np.float32)    # [N, 11]
    cov3 = np.load(sd / "covis3_f32.npy").astype(np.float32)  # [N, 3]
    hm3 = np.load(sd / "hmatch3.npy").astype(np.float32)    # [N, 3]

    luo_rk, luo_z, luo_gap = _feed_rank_z_gap(luo11[:, 0], m)
    luo_zsl = np.sign(luo_z) * np.log1p(np.abs(luo_z))
    cov_rk, _, _ = _feed_rank_z_gap(cov3[:, 0], m)

    parts = [
        ctx[:, 10:11],           # centrality (1)
        luo11[:, 0:1],           # it_hist_all_luo (1)
        luo_rk[:, None], luo_zsl[:, None], luo_gap[:, None],  # (3)
        luo11[:, 1:11],          # it_hist_et1..10_luo (10)
        cov3[:, 0:1], cov_rk[:, None], cov3[:, 1:2],  # seq_cv_invd20, rk, pop (3)
        hm3,                     # seq_max_all, seq_top3, seq_argmax_hpos (3)
        ctx[:, :10],             # ctx_nd_* (10)
    ]  # 31 exact hivaze non-encoder extras!

    # Optional: Trajectory Encoder scores (if built!)
    if extra_dirs and "pre" in extra_dirs and (extra_dirs["pre"] / f"{split}_pre.npy").exists():
        parts.append(np.load(extra_dirs["pre"] / f"{split}_pre.npy").astype(np.float32))
    # Optional: our causal Graph KNN v4 + ev10 + Semantic-Twin (zero-leak!)
    if extra_dirs and "gk26" in extra_dirs and (extra_dirs["gk26"] / f"{split}_gk_ev.npy").exists():
        parts.append(np.load(extra_dirs["gk26"] / f"{split}_gk_ev.npy").astype(np.float32))

    return np.hstack(parts).astype(np.float32)


def attach_scaled_extras(val: FastSplit, test: FastSplit, Xv: np.ndarray, Xt: np.ndarray) -> int:
    log_cols = (np.nanmin(Xv, axis=0) >= 0.0) & (np.nanmax(Xv, axis=0) > 20.0)
    Xv = Xv.copy()
    Xt = Xt.copy()
    Xv[:, log_cols] = np.log1p(np.maximum(Xv[:, log_cols], 0.0))
    Xt[:, log_cols] = np.log1p(np.maximum(Xt[:, log_cols], 0.0))
    mu = np.nanmean(Xv, axis=0)
    sd = np.nanstd(Xv, axis=0) + 1e-6
    Xv = np.nan_to_num(np.clip((Xv - mu) / sd, -6.0, 6.0), nan=0.0).astype(np.float32)
    Xt = np.nan_to_num(np.clip((Xt - mu) / sd, -6.0, 6.0), nan=0.0).astype(np.float32)
    val.finetune_extras = torch.from_numpy(Xv).to(val.sdev)
    test.finetune_extras = torch.from_numpy(Xt).to(test.sdev)
    return Xv.shape[1]


def mean_listwise_loss(
    scores: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    max_feeds: int = 128,
    soft_logits: torch.Tensor | None = None,
    soft_alpha: float = 0.0,
    soft_temp: float = 1.0,
) -> torch.Tensor:
    log_p = torch.log_softmax(scores.masked_fill(~mask, PADDING_LOGIT), dim=1)
    clicks = targets.sum(1)
    w = (clicks > 0).float()
    t_hard = targets / clicks.clamp_min(1.0).unsqueeze(1)
    if soft_logits is not None and soft_alpha > 0.0:
        t_soft = torch.softmax((soft_logits / max(soft_temp, 1e-3)).masked_fill(~mask, PADDING_LOGIT), dim=1) * mask
        t_use = (1.0 - soft_alpha) * t_hard + soft_alpha * t_soft
    else:
        t_use = t_hard
    per_feed = -(t_use * log_p).sum(1)
    return (per_feed * w).sum() / float(max(1, max_feeds))


def train_fold(
    ck: dict,
    phi_knots: np.ndarray | None,
    val: FastSplit,
    tr_feeds: np.ndarray,
    n_extras: int,
    seed: int,
    epochs: int,
    lr: float,
    extras_mult: float,
    wd: float,
    warmup: int,
    ema_decay: float,
    ema_start_ep: float,
    max_cand: int,
    max_feeds: int,
    dev: torch.device,
    soft_teacher_g: torch.Tensor | None = None,
    soft_alpha: float = 0.0,
    soft_temp: float = 1.0,
    l2sp_wd: float = 0.0,
) -> MuonTabRRanker:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cfg = dict(ck["cfg"])
    cfg["n_finetune_extras"] = n_extras
    if ck.get("arch") == "dcn_tabm":
        from avito.dcn_tabm_ranker import DCNTabMRanker
        model = DCNTabMRanker(**cfg, phi_knots=phi_knots).to(dev)
    elif ck.get("arch") == "nextitem_crossset":
        from avito.nextitem_ranker import NextItemCrossSetRanker
        model = NextItemCrossSetRanker(**cfg, phi_knots=phi_knots).to(dev)
    else:
        model = MuonTabRRanker(**cfg, phi_knots=phi_knots).to(dev)
    # Load pretrained state (strict=False only for newly initialized finetune_mlp)
    missing, unexpected = model.load_state_dict(ck["state"], strict=False)
    assert all(k.startswith("finetune_mlp.") for k in missing), f"Unexpected missing keys: {missing}"
    assert len(unexpected) == 0, f"Unexpected keys: {unexpected}"
    model.use_validation_domain()
    model.train()

    named = list(model.named_parameters())
    init_backbone = (
        {n: p.detach().clone() for n, p in named if (not n.startswith("finetune_mlp.")) and p.ndim >= 2}
        if l2sp_wd > 0.0
        else None
    )
    opt = torch.optim.AdamW(
        [
            {"params": [p for n, p in named if not n.startswith("finetune_mlp.")], "lr_mult": 1.0, "weight_decay": 0.0 if l2sp_wd > 0.0 else wd},
            {"params": [p for n, p in named if n.startswith("finetune_mlp.")], "lr_mult": extras_mult, "weight_decay": wd},
        ],
        lr=lr,
        weight_decay=wd,
        fused=(dev.type == "cuda"),
    )
    steps_per_ep = len(plan_bucket_batches(val.feed_sizes, tr_feeds, max_cand, max_feeds, shuffle=False))
    total_steps = steps_per_ep * epochs
    ema_from = int(ema_start_ep * steps_per_ep)
    avg = None
    step = 0
    for _ in range(epochs):
        batches = plan_bucket_batches(val.feed_sizes, tr_feeds, max_cand, max_feeds, shuffle=True, rng=rng)
        for bf in batches:
            w_fac = min(1.0, (step + 1) / max(1, warmup))
            c_fac = 0.5 * (1.0 + math.cos(math.pi * min(step, total_steps) / max(1, total_steps)))
            cur_lr = lr * w_fac * c_fac
            for g in opt.param_groups:
                g["lr"] = cur_lr * g["lr_mult"]
            b = val.gather(bf)
            dense = model.dense_features(b)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                sc = model(b, dense)
            slg = soft_teacher_g[b["cand_row"]] if (soft_teacher_g is not None and soft_alpha > 0.0) else None
            loss = mean_listwise_loss(sc, b["target"], b["cand_mask"], max_feeds, slg, soft_alpha, soft_temp)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if init_backbone is not None and cur_lr > 0.0:
                alpha_sp = cur_lr * float(l2sp_wd)
                with torch.no_grad():
                    for n, p in named:
                        if n in init_backbone:
                            p.add_(init_backbone[n] - p, alpha=alpha_sp)
            if step >= ema_from:
                if avg is None:
                    avg = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(ema_decay))
                avg.update_parameters(model)
            step += 1
    assert avg is not None
    return avg.module


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--nn-dir", type=Path, default=Path("artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/competition"))
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/workspace/avito/hivaze_feats"))
    ap.add_argument("--f32-dir", type=Path, default=Path("/workspace/avito/f32"))
    ap.add_argument("--g16-dir", type=Path, default=Path("/workspace/avito/global16"))
    ap.add_argument("--gk26-dir", type=Path, default=Path("/workspace/avito/runs/v042/causal_292k_graph_ev"))
    ap.add_argument("--no-gk26", action="store_true", help="Exclude stale train-only gk26 extras (pure 42-col drift-free FT!)")
    ap.add_argument("--seed42-folds", action="store_true", help="P1.6: Use unified cv_user_qsm seed=42 user folds!")
    ap.add_argument("--soft-teacher-val", type=Path, default=None, help="Breakthrough #5: zero-val-label privileged teacher logits [n_val_cand] (e.g. 10-MT tr + CP_val)")
    ap.add_argument("--soft-alpha", type=float, default=0.35, help="Soft-target weight alpha in (1-alpha)*y + alpha*softmax(teacher/T)")
    ap.add_argument("--soft-temp", type=float, default=1.0, help="Temperature T for privileged soft targets")
    ap.add_argument("--pre-dir", type=Path, default=Path("/workspace/avito/hivaze_feats/traj_enc"))
    ap.add_argument("--phi-npz", type=Path, default=Path("runs/v042/f5_physics.npz"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--extras-mult", type=float, default=10.0)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--l2sp-wd", type=float, default=0.0, help="L2-SP anchor penalty toward pretrained backbone weights")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--ema", type=float, default=0.99)
    ap.add_argument("--ema-start", type=float, default=0.5)
    ap.add_argument("--max-cand", type=int, default=8192)
    ap.add_argument("--max-feeds", type=int, default=128)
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
    extra_dirs = {}
    if a.pre_dir.exists():
        extra_dirs["pre"] = a.pre_dir
    if (not a.no_gk26) and a.gk26_dir.exists():
        extra_dirs["gk26"] = a.gk26_dir
    Xv = build_finetune_extras_matrix("val", a.hfeat_dir, a.nn_dir, extra_dirs)
    Xt = build_finetune_extras_matrix("test", a.hfeat_dir, a.nn_dir, extra_dirs)
    n_extras = attach_scaled_extras(val, test, Xv, Xt)
    print(f"[ft] {a.ckpt} (view={view_name}, n_extras={n_extras}, user0={(val.user_ids==0).sum()})", flush=True)

    # Baseline train-only score
    if ck.get("arch") == "dcn_tabm":
        from avito.dcn_tabm_ranker import DCNTabMRanker
        base_mod = DCNTabMRanker(**ck["cfg"], phi_knots=phi_knots).to(dev)
    elif ck.get("arch") == "nextitem_crossset":
        from avito.nextitem_ranker import NextItemCrossSetRanker
        base_mod = NextItemCrossSetRanker(**ck["cfg"], phi_knots=phi_knots).to(dev)
    else:
        base_mod = MuonTabRRanker(**ck["cfg"], phi_knots=phi_knots).to(dev)
    base_mod.load_state_dict(ck["state"], strict=True)
    base_v = predict_split(base_mod, val)
    base_t = predict_split(base_mod, test)
    del base_mod

    fit_v, tune_v, late_v = val_splits(str(a.nn_dir))
    if a.seed42_folds:
        val_fid = np.load(a.nn_dir / "val/feed_id.npy")
        folds = make_seed42_user_folds(val.user_ids, val_fid, a.folds)
    else:
        folds = make_user_folds(val.user_ids, a.folds)
    soft_teacher_g = None
    if a.soft_teacher_val is not None and a.soft_teacher_val.exists() and a.soft_alpha > 0.0:
        st_np = np.clip(np.load(a.soft_teacher_val).astype(np.float32), -15.0, 15.0)
        assert len(st_np) == val.n_cand
        soft_teacher_g = torch.from_numpy(st_np).to(dev)
        print(f"  [B5 Soft-Target FT] loaded {a.soft_teacher_val} std={st_np.std():.3f} alpha={a.soft_alpha:.2f} T={a.soft_temp:.2f}", flush=True)
    oof_v = np.zeros(val.n_cand, dtype=np.float32)
    ft_t = np.zeros(test.n_cand, dtype=np.float32)

    for fi, (tr_f, va_f) in enumerate(folds):
        for s in range(a.seeds):
            mod = train_fold(
                ck, phi_knots, val, tr_f, n_extras, 1000 * fi + s,
                a.epochs, a.lr, a.extras_mult, a.wd, a.warmup, a.ema, a.ema_start, a.max_cand, a.max_feeds, dev,
                soft_teacher_g=soft_teacher_g, soft_alpha=a.soft_alpha, soft_temp=a.soft_temp, l2sp_wd=a.l2sp_wd,
            )
            oof_v += predict_split(mod, val, va_f) / float(a.seeds)
            ft_t += predict_split(mod, test) / float(a.folds * a.seeds)
            del mod
        print(f"  fold {fi} done ({(time.time()-t0)/60:.1f}m)", flush=True)

    # Strict Forward Chronological (fit+tune -> late) check!
    fwd_tr = np.flatnonzero(fit_v | tune_v)
    fwd_late_f = np.flatnonzero(late_v)
    fwd_v = base_v.copy()
    fwd_accum = np.zeros(val.n_cand, dtype=np.float32)
    for s in range(a.seeds):
        mod = train_fold(
            ck, phi_knots, val, fwd_tr, n_extras, 9000 + s,
            a.epochs, a.lr, a.extras_mult, a.wd, a.warmup, a.ema, a.ema_start, a.max_cand, a.max_feeds, dev,
            soft_teacher_g=soft_teacher_g, soft_alpha=a.soft_alpha, soft_temp=a.soft_temp, l2sp_wd=a.l2sp_wd,
        )
        fwd_accum += predict_split(mod, val, fwd_late_f) / float(a.seeds)
        del mod
    late_rows = np.repeat(late_v, val.feed_sizes)
    fwd_v[late_rows] = fwd_accum[late_rows]

    def report(tag, sc):
        nd = ndcg_by_group(val.targets, sc, val.feed_sizes, (None,))["ndcg"]
        qa = qsm_loss_np(sc, val.targets, val.feed_sizes, val.feed_sizes > 0)
        ql = qsm_loss_np(sc, val.targets, val.feed_sizes, late_v)
        print(
            f"  {tag:14s} | val={nd.mean():.6f} late={nd[late_v].mean():.5f} m<=30={nd[val.feed_sizes<=30].mean():.5f} "
            f"| QSM all={qa:.5f} late={ql:.5f}",
            flush=True,
        )

    report("train_only", base_v)
    report("ft_oof", oof_v)
    report("ft_fwd->late", fwd_v)
    report("mix_50_50", 0.5 * base_v + 0.5 * oof_v)
    report("mix_50_fwd", 0.5 * base_v + 0.5 * fwd_v)
    print(f"  Parity std v/t: base={base_v.std():.3f}/{base_t.std():.3f} | ft={oof_v.std():.3f}/{ft_t.std():.3f} ({100*ft_t.std()/oof_v.std():.1f}%)", flush=True)

    np.save(a.output / "val_ft_scores.npy", oof_v)
    np.save(a.output / "val_fwd_scores.npy", fwd_v)
    np.save(a.output / "test_ft_scores.npy", ft_t)
    print(f"[ft] SAVED to {a.output} in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
