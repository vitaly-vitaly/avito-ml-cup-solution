"""Blazing-Fast GPU 5-Fold User-Grouped Val Fine-Tuner for BOTH SeqRanker (M4..M9) AND MegaGraft (MG1..MG6)!
Also prints strict forward chronological verification (fit+tune -> unseen future late) so we NEVER overfit val!
Runs in ~40-60 seconds per model on L40S!
"""

import argparse
import copy
import math
import time
from pathlib import Path

import numpy as np
import torch

from avito.megagraft import MegaGraftRanker, predict_graft
from avito.megaranker import MegaSplit, mega_loader, run_mega, to_device
from avito.metrics import ndcg_by_group
from avito.seqrank import SeqRanker, Split, feed_hash_fold, loader, loss_fn, make_batches, predict, run_model
from tools.score_global_choices import splits


def user_grouped_folds(feed_ids, user_ids, n_folds=5, seed=42):
    keys = np.where(user_ids > 0, user_ids.astype(np.int64), -1 - feed_ids.astype(np.int64))
    return feed_hash_fold(keys.astype(np.uint64), n_folds, seed=seed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", nargs="+", required=True, help="List of name:path pairs")
    p.add_argument("--out", type=Path, default=Path("runs/v042/ftv_gpu"))
    p.add_argument("--f32-dir", default="/workspace/avito/f32")
    p.add_argument("--g16-dir", default="/workspace/avito/global16")
    p.add_argument("--gk26-dir", default=None)
    p.add_argument("--lr", type=float, default=3.5e-5)
    p.add_argument("--epochs", type=float, default=1.5)
    p.add_argument("--listwise", type=float, default=0.06)
    p.add_argument("--lambda-w", type=float, default=0.02)
    p.add_argument("--train", default="top", choices=["top", "all"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    dev = torch.device(a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    phi_knots = np.load("runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)

    val_s = Split("artifacts/nn", "data/competition", "val")
    test_s = Split("artifacts/nn", "data/competition", "test")
    val_m = MegaSplit("artifacts/nn", "data/competition", "val", a.f32_dir, a.g16_dir, gk26_dir=a.gk26_dir, mmap=False)
    test_m = MegaSplit("artifacts/nn", "data/competition", "test", a.f32_dir, a.g16_dir, gk26_dir=a.gk26_dir, mmap=False)

    uid = np.load("artifacts/nn/val/user_id.npy")
    folds = user_grouped_folds(val_s.feed_id, uid, n_folds=5, seed=42)
    fit_v, tune_v, late_v = splits()
    llong_v = late_v & (val_s.m > 150)

    for idx_m, spec in enumerate(a.ckpts):
        name, ck_path = spec.split(":", 1)
        mdir = a.out / name
        mdir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        ck = torch.load(ck_path, weights_only=True, map_location="cpu")
        is_mg = "graft_cfg" in ck
        if is_mg:
            base = MegaGraftRanker(**ck["graft_cfg"], phi_knots=phi_knots)
            base.load_state_dict(ck["state"], strict=True)
            v_sp, t_sp = val_m, test_m
            ld_fn, pred_fn, run_fn = mega_loader, predict_graft, run_mega
        else:
            base = SeqRanker(**ck["cfg"])
            base.load_state_dict(ck["state"], strict=True)
            v_sp, t_sp = val_s, test_s
            ld_fn, pred_fn, run_fn = loader, predict, run_model

        base_d = copy.deepcopy(base).to(dev)
        s0_all = pred_fn(base_d, v_sp, np.arange(len(v_sp)), 16000, 3, 256)
        nd0 = ndcg_by_group(v_sp.target, s0_all, v_sp.m, (None,))["ndcg"]
        del base_d

        def ft_split(tr_feeds, te_feeds, seed_f, score_test=False):
            torch.manual_seed(seed_f)
            rng = np.random.default_rng(seed_f)
            mdl = copy.deepcopy(base).to(dev)
            if a.train == "top":
                for p_par in mdl.parameters():
                    p_par.requires_grad_(False)
                params = list(mdl.head.parameters()) + list(mdl.set_blocks[-1].parameters())
                if is_mg:
                    gp, _ = mdl.graft_parameters()
                    params = params + gp
                for p_par in params:
                    p_par.requires_grad_(True)
            else:
                params = list(mdl.parameters())
            opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
            batches = make_batches(v_sp.m, tr_feeds, 8000, rng, shuffle=True)
            total = max(1, int(round(len(batches) * a.epochs)))
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
            step = 0
            mdl.train()
            while step < total:
                for b in ld_fn(v_sp, make_batches(v_sp.m, tr_feeds, 8000, rng, shuffle=True), 256, 3):
                    b.pop("feeds")
                    b = to_device(b, dev)
                    logits, cpad = run_fn(mdl, b, with_pad=True)
                    loss = loss_fn(logits, b["y"], cpad, 1.0, a.listwise, lam_w=a.lambda_w, soft=True)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    sched.step()
                    step += 1
                    if step >= total:
                        break
            s_te = pred_fn(mdl, v_sp, te_feeds, 16000, 3, 256)
            s_tst = pred_fn(mdl, t_sp, np.arange(len(t_sp)), 16000, 3, 256) if score_test else None
            return s_te, s_tst

        oof = np.zeros(int(v_sp.co[-1]), dtype=np.float32)
        tst = np.zeros(int(t_sp.co[-1]), dtype=np.float32)
        for k in range(5):
            tr, te = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
            s_te, s_tst = ft_split(tr, te, a.seed + 100 * idx_m + k, score_test=True)
            for f in te:
                sl = slice(v_sp.co[f], v_sp.co[f + 1])
                oof[sl] = s_te[sl]
            tst += s_tst / 5.0

        # Strict forward chronological check: fit+tune -> unseen late!
        s_fwd, _ = ft_split(np.flatnonzero(fit_v | tune_v), np.flatnonzero(late_v), a.seed + 999 + idx_m, score_test=False)
        fwd_all = s0_all.copy()
        for f in np.flatnonzero(late_v):
            sl = slice(v_sp.co[f], v_sp.co[f + 1])
            fwd_all[sl] = s_fwd[sl]
        nd1 = ndcg_by_group(v_sp.target, oof, v_sp.m, (None,))["ndcg"]
        nd_fwd = ndcg_by_group(v_sp.target, fwd_all, v_sp.m, (None,))["ndcg"]
        print(
            f"[{name:16s}] ({time.time()-t0:.0f}s) | val {nd0.mean():.6f}->{nd1.mean():.6f} ({nd1.mean()-nd0.mean():+.6f}) "
            f"| fit={nd1[fit_v].mean()-nd0[fit_v].mean():+.5f} tune={nd1[tune_v].mean()-nd0[tune_v].mean():+.5f} late={nd1[late_v].mean()-nd0[late_v].mean():+.5f} "
            f"| FWD->late={nd_fwd[late_v].mean()-nd0[late_v].mean():+.5f} (ll={nd_fwd[llong_v].mean()-nd0[llong_v].mean():+.5f})",
            flush=True,
        )
        np.save(mdir / "val_scores.npy", oof)
        np.save(mdir / "test_scores.npy", tst)


if __name__ == "__main__":
    main()
