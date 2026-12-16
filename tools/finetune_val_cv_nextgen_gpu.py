"""Strict User-Grouped 5-Fold + Forward Chronological (fit+tune -> late) Anchored Val Fine-Tuning (ftv)
for Next-Gen Architectures (MegaRankerV2, DeepInteractRanker, HierCatRanker)!

Key Anti-Overfit Innovations over old ftv_L:
  1. Strict USER-GROUPED 5-fold CV (zero repeat-user leakage between train fold & OOF fold!).
  2. Built-in STRICT FORWARD CHRONOLOGICAL SPLIT (train on fit+tune Days 16-18 -> evaluate strictly on unseen late Days 18-19!),
     reporting BOTH 5-fold OOF AND FWD->late NDCG + QSM + val/test std parity!
  3. 50/50 Randomized-533k Anchor Mixing: every optimizer step combines 1 val-fold batch + 1 randomized-533k train batch
     at gentle lr=1.5e-5 for fixed steps (no OOF checkpoint cherry-picking!) -> adapts to Sep 20-24 recency WITHOUT forgetting!
  4. Saves val_scores.npy (strict 5-fold OOF), fwd_scores.npy (strict fit+tune -> late), and test_scores.npy (mean of 5 fold models).
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from avito.deep_interact_ranker import DeepInteractRanker, predict_dir, run_dir
from avito.hiercat_ranker import HierCatRanker, predict_hc, run_hc
from avito.megaranker import MegaSplit, mega_loader, to_device
from avito.megaranker_v2 import MegaRankerV2, predict_v2, qsm_loss_np, run_model, val_splits
from avito.metrics import ndcg_by_group
from avito.seqrank import feed_hash_fold, loss_fn, make_batches


def load_arch(arch, ck, phi_knots, dev):
    if arch == "mega":
        m = MegaRankerV2(**ck["cfg"], phi_knots=phi_knots).to(dev)
        run_fn, pred_fn = run_model, predict_v2
    elif arch == "dir":
        m = DeepInteractRanker(**ck["cfg"], phi_knots=phi_knots).to(dev)
        run_fn, pred_fn = run_dir, predict_dir
    elif arch == "hc":
        m = HierCatRanker(**ck["cfg"], phi_knots=phi_knots).to(dev)
        run_fn, pred_fn = run_hc, predict_hc
    else:
        raise ValueError(f"Unknown arch: {arch}")
    m.load_state_dict(ck["state"], strict=True)
    return m, run_fn, pred_fn


def train_one_split(arch, ck, phi_knots, val, tr, val_tr_feeds, tr_anchor_feeds, steps, lr, wd, budget, listwise, feed_bal, anchor_w, ema_decay, workers, seed, dev):
    torch.manual_seed(seed)
    rng_v = np.random.default_rng(seed)
    rng_t = np.random.default_rng(seed + 137)
    model, run_fn, pred_fn = load_arch(arch, ck, phi_knots, dev)
    model.st_drop = 0.0
    if hasattr(model, "g_drop"):
        model.g_drop = 0.0
    decay = [p for p in model.parameters() if p.ndim > 1]
    rest = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": wd}, {"params": rest, "weight_decay": 0.0}], lr=lr, fused=True)
    warm = max(25, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1.0 + math.cos(math.pi * min(s, steps) / steps)))
    ema = [p.detach().clone() for p in model.parameters()]

    def v_gen():
        while True:
            for vb in mega_loader(val, make_batches(val.m, val_tr_feeds, budget, rng_v, shuffle=True), 256, 2):
                vb.pop("feeds")
                yield vb

    def t_gen():
        while True:
            for tb in mega_loader(tr, make_batches(tr.m, tr_anchor_feeds, budget, rng_t, shuffle=True), 256, workers):
                tb.pop("feeds")
                yield tb

    vi, ti = v_gen(), t_gen()
    model.train()
    for step in range(1, steps + 1):
        bv = to_device(next(vi), dev)
        lv, cpv = run_fn(model, bv, with_pad=True)
        loss = loss_fn(lv, bv["y"], cpv, 1.0, listwise, feed_bal=feed_bal, soft=False)
        if anchor_w > 0.0:
            bt = to_device(next(ti), dev)
            lt, cpt = run_fn(model, bt, with_pad=True)
            loss = loss + anchor_w * loss_fn(lt, bt["y"], cpt, 1.0, listwise, feed_bal=feed_bal, soft=False)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        d_ema = min(ema_decay, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            torch._foreach_lerp_(ema, [x.data for x in model.parameters()], 1.0 - d_ema)

    for x, e in zip(model.parameters(), ema):
        x.data.copy_(e)
    return model, pred_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=("mega", "dir", "hc"), required=True)
    ap.add_argument("--base-ckpt", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--f32-dir", default="/workspace/avito/f32")
    ap.add_argument("--g16-dir", default="/workspace/avito/global16")
    ap.add_argument("--phi-npz", default="runs/v042/f5_physics.npz")
    ap.add_argument("--steps", type=int, default=350)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--budget", type=int, default=9000)
    ap.add_argument("--listwise", type=float, default=0.25)
    ap.add_argument("--feed-bal", type=float, default=0.45)
    ap.add_argument("--anchor-w", type=float, default=0.60)
    ap.add_argument("--ema", type=float, default=0.994)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=701)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    a.output.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ck = torch.load(a.base_ckpt, weights_only=False, map_location="cpu")
    phi_knots = np.load(a.phi_npz)["phi_knots"].astype(np.float32) if Path(a.phi_npz).exists() else None
    g16_dir = a.g16_dir if bool(ck["cfg"].get("use_g16", False)) else None

    val = MegaSplit("artifacts/nn", "data/competition", "val", a.f32_dir, g16_dir, mmap=False)
    te = MegaSplit("artifacts/nn", "data/competition", "test", a.f32_dir, g16_dir, mmap=False)
    tr = MegaSplit("artifacts/nn", "data/competition", "train", a.f32_dir, g16_dir, mmap=True)
    adv = np.load("artifacts/random_feeds/train_adv.npy")
    tr_anchor_feeds = np.flatnonzero(adv >= 0.50)

    fit_v, tune_v, late_v = val_splits("artifacts/nn")
    llong_v = late_v & (val.m > 150)
    uid_v = np.load("artifacts/nn/val/user_id.npy")
    keys_u = np.where(uid_v > 0, uid_v.astype(np.int64), -1 - val.feed_id.astype(np.int64))
    folds = feed_hash_fold(keys_u.astype(np.uint64), 5, seed=42)

    m0, _, pred_fn = load_arch(a.arch, ck, phi_knots, dev)
    vsc0 = pred_fn(m0, val, np.arange(len(val)), a.budget * 2, a.workers, 256)
    nd0 = ndcg_by_group(val.target, vsc0, val.m, (None,))["ndcg"]
    q0 = qsm_loss_np(vsc0, val.target, val.m, val.m > 0)
    ql0 = qsm_loss_np(vsc0, val.target, val.m, late_v)
    print(f"[FTV_CV {a.arch}] base={a.base_ckpt} | BASE all={nd0.mean():.6f} late={nd0[late_v].mean():.6f} ll={nd0[llong_v].mean():.5f} QSM={q0:.5f}/{ql0:.5f}", flush=True)
    del m0

    # 1. Strict Chronological Forward Validation (fit+tune -> late) FIRST!
    tf = time.time()
    mf, pred_fn = train_one_split(
        a.arch, ck, phi_knots, val, tr, np.flatnonzero(fit_v | tune_v), tr_anchor_feeds,
        a.steps, a.lr, a.wd, a.budget, a.listwise, a.feed_bal, a.anchor_w, a.ema, a.workers, a.seed + 99, dev,
    )
    fwd_sc = pred_fn(mf, val, np.arange(len(val)), a.budget * 2, a.workers, 256)
    ndf = ndcg_by_group(val.target, fwd_sc, val.m, (None,))["ndcg"]
    qfl = qsm_loss_np(fwd_sc, val.target, val.m, late_v)
    print(
        f"  [STRICT FWD fit+tune->late] ({time.time()-tf:.0f}s) | late={ndf[late_v].mean():.6f}({ndf[late_v].mean()-nd0[late_v].mean():+.5f}) "
        f"ll={ndf[llong_v].mean():.5f}({ndf[llong_v].mean()-nd0[llong_v].mean():+.5f}) | fwdQSM_L={qfl:.5f}({qfl-ql0:+.5f})",
        flush=True,
    )
    del mf

    # 2. Strict User-Grouped 5-Fold OOF + 5-Fold Mean Test Predictions!
    val_oof = np.zeros(int(val.co[-1]), dtype=np.float32)
    test_ens = np.zeros(int(te.co[-1]), dtype=np.float64)
    all_te = np.arange(len(te))
    for k in range(5):
        tk = time.time()
        tr_f = np.flatnonzero(folds != k)
        ev_f = np.flatnonzero(folds == k)
        mk, pred_fn = train_one_split(
            a.arch, ck, phi_knots, val, tr, tr_f, tr_anchor_feeds,
            a.steps, a.lr, a.wd, a.budget, a.listwise, a.feed_bal, a.anchor_w, a.ema, a.workers, a.seed + k * 19, dev,
        )
        ev_sc = pred_fn(mk, val, ev_f, a.budget * 2, a.workers, 256)
        for fi in ev_f:
            sl = slice(val.co[fi], val.co[fi + 1])
            val_oof[sl] = ev_sc[sl]
        test_ens += pred_fn(mk, te, all_te, a.budget * 2, a.workers, 256) / 5.0
        print(f"  Fold {k} done in {time.time()-tk:.0f}s", flush=True)
        del mk

    nd = ndcg_by_group(val.target, val_oof, val.m, (None,))["ndcg"]
    qa = qsm_loss_np(val_oof, val.target, val.m, val.m > 0)
    ql = qsm_loss_np(val_oof, val.target, val.m, late_v)
    np.save(a.output / "val_scores.npy", val_oof)
    np.save(a.output / "fwd_scores.npy", fwd_sc)
    np.save(a.output / "test_scores.npy", test_ens.astype(np.float32))
    print(
        f"FINAL FTV_CV {a.arch} ({time.time()-t0:.0f}s) | OOF all={nd.mean():.6f}({nd.mean()-nd0.mean():+.5f}) "
        f"late={nd[late_v].mean():.6f}({nd[late_v].mean()-nd0[late_v].mean():+.5f}) ll={nd[llong_v].mean():.5f} "
        f"| QSM={qa:.5f}({qa-q0:+.5f})/{ql:.5f}({ql-ql0:+.5f}) | std v/t={val_oof.std():.4f}/{test_ens.std():.4f} ({100*test_ens.std()/val_oof.std():.1f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
