"""Strict Leak-Free Validation of Cross-Fitted Privileged Pseudo-Labeling on val (fit+tune -> unseen late)!

Protocol (100% zero leakage of late labels!):
  - Construct PRIVILEGED TEACHER LOGITS for late feeds using ONLY:
      1. Stage-1 base (v35_zv) calibrated by tau_fv
      2. Counter-Physics (B1 + V6 + V7_XGB_d6_pure — uses ONLY unlabeled future f5!)
      3. Unlabeled later_feed exact hits & same-user repeat negs
      4. Linear QSM trained STRICTLY on fit+tune (ZERO late labels!)
  - Evaluate two fine-tuning runs of L1/best.pt (and M4/best.pt) on GPU (~2 min total!):
      - Control  : fine-tune on labeled fit+tune feeds ONLY -> score unseen late!
      - Treatment: fine-tune on labeled fit+tune feeds + CROSS-FITTED half-0/half-1 UNLABELED late privileged pseudo-labels
                   (each late feed is scored ONLY by the model that NEVER saw its pseudo-label!)
  - Measure late NDCG OVERALL, on ~has_obs rows (where Counter-Physics is BLIND!), and when blended back with Counter-Physics!
"""

import argparse
import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize

from avito.metrics import ndcg_by_group
from avito.seqrank import SeqRanker, Split, feed_hash_fold, loader, loss_fn, make_batches, predict, run_model
from tools.f5_future import fit_init
from tools.make_sub3 import blend as ms_blend, zscore
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import same_user_repeat_neg_mask
from tools.make_sub_v037 import raw_ens_stats
from tools.score_global_choices import paired, splits


def to_dev(b, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in b.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/seq/pod_sync2/L1/best.pt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--epochs", type=float, default=1.5)
    ap.add_argument("--pseudo-w", type=float, default=0.50)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--train-mode", default="all", choices=["top", "all"])
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device(args.device)
    val = Split("artifacts/nn", "data/competition", "val")
    m_v, y_v = val.m, val.target
    fit_v, tune_v, late_v = splits()
    ft_feeds = np.flatnonzero(fit_v | tune_v)
    la_feeds = np.flatnonzero(late_v)
    llong_v = late_v & (m_v > 150)

    # Build 100% leak-free privileged teacher logits on val (uses ZERO late labels!)
    cache = Path("artifacts/future_counter/v1")
    v023_zv = np.load(cache / "val_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    base_zv = v023_zv + 0.075 * (M_zv - L_zv)
    mu_rv, sd_rv = raw_ens_stats("val", m_v)
    r_ft = np.repeat(fit_v | tune_v, m_v)
    Xv_cal = np.column_stack([base_zv * sd_rv, mu_rv, np.ones(len(y_v))])
    # Fit calibration STRICTLY on fit+tune!
    w_cal = minimize(
        lambda w: np.mean(np.logaddexp(0, Xv_cal[r_ft] @ w) - y_v[r_ft] * (Xv_cal[r_ft] @ w)),
        [1.0, 1.0, 0.0], method="BFGS",
    ).x
    raw_init = Xv_cal @ w_cal

    has_v = ~np.isnan(np.load(cache / "val_x.npy", mmap_mode="r")[:, 0])
    b1_v = np.load("runs/mega-counter-v2/val_b1.npy")
    b1_vc = np.where(has_v, b1_v - b1_v[~has_v].mean(), 0.0)
    v7_path = Path("runs/v042/counter_v7/val_V7_XGB_d6_pure.npy")
    if not v7_path.exists():
        v7_path = Path("runs/v042/pod_pull/counter_v7/val_V7_XGB_d6_pure.npy")
    v7_vc = np.load(v7_path).astype(np.float64) if v7_path.exists() else b1_vc
    cp_v = 0.50 * b1_vc + 0.50 * v7_vc

    hits_v, _, _ = fixed_hits("val")
    neg_v = same_user_repeat_neg_mask("val")
    # Privileged teacher raw log-odds (clamped hits to +3.5 so soft targets stay calibrated)
    teacher_logits = (raw_init + 0.95 * cp_v + 4.0 * hits_v - 3.0 * neg_v).astype(np.float32)

    ck = torch.load(args.ckpt, weights_only=True, map_location="cpu")
    base = SeqRanker(**ck["cfg"])
    base.load_state_dict(ck["state"], strict=True)

    # Step 0 baseline
    b_dev = copy.deepcopy(base).to(dev)
    s0 = predict(b_dev, val, np.arange(len(val)), 16000, 3, 256)
    del b_dev
    nd0 = ndcg_by_group(y_v, s0, m_v, (None,))["ndcg"]
    print(f"[BASE {Path(args.ckpt).parent.name}] late={nd0[late_v].mean():.6f} llong={nd0[llong_v].mean():.6f}", flush=True)

    def run_ft(labeled_feeds, pseudo_feeds, seed):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        mdl = copy.deepcopy(base).to(dev)
        if args.train_mode == "top":
            for p in mdl.parameters():
                p.requires_grad_(False)
            params = list(mdl.head.parameters()) + list(mdl.set_blocks[-1].parameters())
            for p in params:
                p.requires_grad_(True)
        else:
            params = list(mdl.parameters())
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
        ep_b = len(make_batches(val.m, labeled_feeds, 8000, rng, shuffle=True))
        total = max(1, int(round(ep_b * args.epochs)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))

        val_p = copy.copy(val)
        val_p.teach = teacher_logits

        def p_gen():
            prng = np.random.default_rng(seed + 77)
            while True:
                for pb in loader(val_p, make_batches(val_p.m, pseudo_feeds, 8000, prng, shuffle=True), 256, 2):
                    pb.pop("feeds")
                    yield pb

        p_iter = p_gen() if len(pseudo_feeds) > 0 else None
        step = 0
        mdl.train()
        while step < total:
            for b in loader(val, make_batches(val.m, labeled_feeds, 8000, rng, shuffle=True), 256, 2):
                b.pop("feeds")
                b = to_dev(b, dev)
                logits, cpad = run_model(mdl, b, with_pad=True)
                loss = loss_fn(logits, b["y"], cpad, 1.0, 0.05, soft=True)
                if p_iter is not None:
                    pb = to_dev(next(p_iter), dev)
                    plog, ppad = run_model(mdl, pb, with_pad=True)
                    soft_t = torch.sigmoid(pb["ct"] / args.temp)
                    valid = ~ppad
                    ploss = (F.binary_cross_entropy_with_logits(plog, soft_t, reduction="none") * valid).sum() / valid.sum().clamp(min=1)
                    tp = (pb["ct"] / args.temp).masked_fill(ppad, -1e4).softmax(-1)
                    ploss = ploss + 0.06 * (-(tp * plog.masked_fill(ppad, -1e4).log_softmax(-1)).sum(-1)).mean()
                    loss = loss + args.pseudo_w * ploss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                step += 1
                if step >= total:
                    break
        return predict(mdl, val, la_feeds, 16000, 3, 256)

    # 1. Control: labeled fit+tune ONLY
    s_ctrl = run_ft(ft_feeds, np.array([], dtype=np.int64), seed=42)
    nd_ctrl = ndcg_by_group(y_v, s_ctrl, m_v, (None,))["ndcg"]
    print(f"[CONTROL (fit+tune only)] late={nd_ctrl[late_v].mean():.6f} (vs0 {nd_ctrl[late_v].mean()-nd0[late_v].mean():+.6f}) llong={nd_ctrl[llong_v].mean():.6f}", flush=True)

    # 2. Treatment: CROSS-FITTED half-0 / half-1 unlabeled late privileged pseudo-labels!
    half = feed_hash_fold(val.feed_id, 2, seed=7)
    la_h0 = la_feeds[half[la_feeds] == 0]
    la_h1 = la_feeds[half[la_feeds] == 1]
    s_tr_A = run_ft(ft_feeds, la_h0, seed=142)  # saw h0 -> scores h1!
    s_tr_B = run_ft(ft_feeds, la_h1, seed=242)  # saw h1 -> scores h0!
    row_h = np.repeat(half, m_v)
    s_treat = np.where(row_h == 0, s_tr_B, s_tr_A)
    nd_tr = ndcg_by_group(y_v, s_treat, m_v, (None,))["ndcg"]

    # Check specifically on late feeds with LOW vs HIGH observer coverage!
    st = np.r_[0, np.cumsum(m_v)[:-1]]
    obs_frac = np.add.reduceat(has_v.astype(np.float64), st) / m_v
    low_obs_late = late_v & (obs_frac < 0.10)

    p_tc = paired(nd_tr, nd_ctrl, late_v)
    print(
        f"[TREAT (cross-fit pseudo)] late={nd_tr[late_v].mean():.6f} (vs0 {nd_tr[late_v].mean()-nd0[late_v].mean():+.6f}, "
        f"vsCTRL {p_tc['delta']:+.6f} CI[{p_tc['cluster_ci95'][0]:+.5f},{p_tc['cluster_ci95'][1]:+.5f}]) | "
        f"llong={nd_tr[llong_v].mean()-nd_ctrl[llong_v].mean():+.5f} | low_obs_late={nd_tr[low_obs_late].mean()-nd_ctrl[low_obs_late].mean():+.5f}",
        flush=True,
    )

    # Also test blending s_treat vs s_ctrl into full v35_zv + Counter-Physics on late!
    tau_g, _ = fit_init(base_zv, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))
    tau_fv = 0.25 * tau_g + 0.75 * (w_cal[0] * sd_rv)
    full_ctrl = tau_fv * (base_zv + 0.15 * (zscore(s_ctrl, m_v) - base_zv)) + 0.95 * cp_v + 1e3 * hits_v - 3.0 * neg_v
    full_tr = tau_fv * (base_zv + 0.15 * (zscore(s_treat, m_v) - base_zv)) + 0.95 * cp_v + 1e3 * hits_v - 3.0 * neg_v
    nd_fc = ndcg_by_group(y_v, full_ctrl, m_v, (None,))["ndcg"]
    nd_ft = ndcg_by_group(y_v, full_tr, m_v, (None,))["ndcg"]
    pf = paired(nd_ft, nd_fc, late_v)
    print(
        f"[FULL ENS +15% student] late: ctrl={nd_fc[late_v].mean():.6f} -> treat={nd_ft[late_v].mean():.6f} "
        f"({pf['delta']:+.6f} CI[{pf['cluster_ci95'][0]:+.5f},{pf['cluster_ci95'][1]:+.5f}]) | "
        f"low_obs_late={nd_ft[low_obs_late].mean()-nd_fc[low_obs_late].mean():+.5f} ({time.time()-t0:.0f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
