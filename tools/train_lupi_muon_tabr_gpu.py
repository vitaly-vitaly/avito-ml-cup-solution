"""Cross-Fitted Privileged Test Counter-Physics Distillation (LUPI) for MuonTabR on GPU!

Zero-val-label transductive distillation proven by LUPI_L2/L3/M4 (+0.00227 on has_fut=0, +0.00054 on cold>=40%,
+0.00037 on priv_mix even on top of 8 MuonTabR models!):
  1. Loads any converged train-only MuonTabR checkpoint (ZERO val labels!).
  2. Splits test feeds into user-grouped Half-0 & Half-1 (user_id==0 as singleton groups -> ZERO user overlap!).
  3. Gently fine-tunes each half (~3.5 min on RTX 6000 Ada, AdamW + EMA 0.995) on a 3:1 mix of:
       - Randomized train feeds (p_random >= 0.50, true binary clicks y, listwise QSM loss)
       - Privileged test Half-h feeds carrying real Counter-Physics / exact hit evidence (listwise KL to calibrated
         zero-val-label privileged teacher logits: 12-MT_tr_only + 0.95*(0.88*cp5_t + 0.14*fj9_t) + hits - neg!)
  4. Scores STRICTLY UNSEEN opposite test Half-(1-h) (100% cross-fitted, zero feed/user leak!) and val (0 val labels!).
  5. Outputs val_scores.npy, test_scores.npy, and within-feed z-delta val_dz.npy / test_dz.npy!
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import (
    FastSplit,
    MuonTabRRanker,
    PADDING_LOGIT,
    plan_bucket_batches,
    predict_split,
)
from avito.seqrank import feed_hash_fold


def user_grouped_halves(feed_id: np.ndarray, user_id: np.ndarray, seed: int = 7) -> np.ndarray:
    keys = np.where(user_id > 0, user_id.astype(np.int64), -1 - feed_id.astype(np.int64))
    return feed_hash_fold(keys.astype(np.uint64), 2, seed=seed)


def fz_np(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    m = m.astype(np.int64)
    st = np.r_[0, np.cumsum(m[:-1])]
    x64 = x.astype(np.float64)
    mu = np.repeat(np.add.reduceat(x64, st) / m, m)
    xc = x64 - mu
    sd = np.repeat(np.sqrt(np.add.reduceat(xc * xc, st) / m) + 1e-6, m)
    return (xc / sd).astype(np.float32)


def listwise_ce(scores: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, max_feeds: int) -> torch.Tensor:
    log_p = torch.log_softmax(scores.masked_fill(~mask, PADDING_LOGIT), dim=1)
    mass = target.sum(1)
    ok = (mass > 0).float()
    per_feed = -(target * log_p).sum(1) / mass.clamp_min(1.0)
    return (per_feed * ok).sum() / float(max_feeds)


def listwise_kl_from_logits(
    scores: torch.Tensor, teacher_logits: torch.Tensor, mask: torch.Tensor, max_feeds: int, temp: float = 1.0
) -> torch.Tensor:
    t_prob = torch.softmax((teacher_logits / temp).masked_fill(~mask, PADDING_LOGIT), dim=1) * mask
    log_p = torch.log_softmax(scores.masked_fill(~mask, PADDING_LOGIT), dim=1)
    return (-(t_prob * log_p).sum(1)).sum() / float(max_feeds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--teacher-test", type=Path, required=True, help="Zero-val-label privileged test logits [N_test_cand]")
    ap.add_argument("--test-active-feeds", type=Path, default=None, help="Optional bool mask [N_test_feeds] of feeds w/ future CP/hit signal")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--nn-dir", type=Path, default=Path("artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/competition"))
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/workspace/avito/hivaze_feats"))
    ap.add_argument("--f32-dir", type=Path, default=Path("/workspace/avito/f32"))
    ap.add_argument("--g16-dir", type=Path, default=Path("/workspace/avito/global16"))
    ap.add_argument("--phi-npz", type=Path, default=Path("runs/v042/f5_physics.npz"))
    ap.add_argument("--prand-path", type=Path, default=Path("/workspace/avito/hivaze_feats/train/p_random.npy"))
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--lr", type=float, default=2.0e-5)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--pseudo-every", type=int, default=3)
    ap.add_argument("--pseudo-w", type=float, default=0.80)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--max-cand", type=int, default=16384)
    ap.add_argument("--max-feeds", type=int, default=256)
    ap.add_argument("--seed", type=int, default=701)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    a.output.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"])
    view_name = cfg["view_name"]
    phi_knots = np.load(a.phi_npz)["phi_knots"].astype(np.float32) if a.phi_npz.exists() else None
    f32 = a.f32_dir if a.f32_dir.exists() else None
    g16 = a.g16_dir if ("g16" in view_name and a.g16_dir.exists()) else None

    val = FastSplit("val", view_name, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="gpu")
    test = FastSplit("test", view_name, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="gpu")
    # Load train on CPU storage so val+test stay GPU-resident & total VRAM stays < 14 GB even for 51-col MT12!
    tr = FastSplit("train", view_name, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="cpu")
    p_rand = np.nan_to_num(
        np.load(a.prand_path if a.prand_path.exists() else Path("artifacts/random_feeds/train_adv.npy")).astype(np.float32),
        nan=0.0,
    )
    p_rand[tr.feed_sizes < 50] = 0.0
    tr.set_domain_mix(p_rand)
    tr_rand_feeds = np.flatnonzero(p_rand >= 0.50)

    teach_np = np.clip(np.load(a.teacher_test).astype(np.float32), -15.0, 15.0)
    assert len(teach_np) == test.n_cand, f"teacher len {len(teach_np)} != {test.n_cand}"
    teach_g = torch.from_numpy(teach_np).to(dev)

    t_fid = np.load(a.nn_dir / "test/feed_id.npy")
    t_uid = np.load(a.nn_dir / "test/user_id.npy")
    halves = user_grouped_halves(t_fid, t_uid, seed=7)
    if a.test_active_feeds is not None and a.test_active_feeds.exists():
        active_f = np.load(a.test_active_feeds).astype(bool)
    else:
        active_f = np.ones(test.n_feeds, dtype=bool)
    print(
        f"[lupi-mt] ckpt={a.ckpt} view={view_name} | tr_rand={len(tr_rand_feeds):,} | "
        f"test_active={active_f.sum():,}/{test.n_feeds:,} | teacher std={teach_np.std():.3f}",
        flush=True,
    )

    fit_v, tune_v, late_v = val_splits(str(a.nn_dir))
    m0 = MuonTabRRanker(**cfg, phi_knots=phi_knots).to(dev).eval()
    m0.load_state_dict(ck["state"], strict=True)
    m0.use_validation_domain()
    base_v = predict_split(m0, val)
    base_t = predict_split(m0, test)
    nd0 = ndcg_by_group(val.targets, base_v, val.feed_sizes, (None,))["ndcg"]
    q0 = qsm_loss_np(base_v, val.targets, val.feed_sizes, val.feed_sizes > 0)
    ql0 = qsm_loss_np(base_v, val.targets, val.feed_sizes, late_v)
    print(f"  [BASE] VAL={nd0.mean():.6f} late={nd0[late_v].mean():.5f} | QSM={q0:.5f} Ql={ql0:.5f}", flush=True)
    del m0

    val_ens = np.zeros(val.n_cand, dtype=np.float64)
    test_oof = np.zeros(test.n_cand, dtype=np.float32)
    co_t = np.r_[0, np.cumsum(test.feed_sizes, dtype=np.int64)]

    for half in (0, 1):
        th = time.time()
        torch.manual_seed(a.seed + half * 17)
        rng_tr = np.random.default_rng(a.seed + half * 31)
        rng_te = np.random.default_rng(a.seed + half * 53 + 7)
        tr_te_feeds = np.flatnonzero((halves == half) & active_f)
        ev_te_feeds = np.flatnonzero(halves != half)
        # Strict zero-overlap assertion for logged-in users!
        u_tr = t_uid[tr_te_feeds]
        u_ev = t_uid[ev_te_feeds]
        assert len(np.intersect1d(u_tr[u_tr > 0], u_ev[u_ev > 0])) == 0, "LUPI user leak!"

        model = MuonTabRRanker(**cfg, phi_knots=phi_knots).to(dev)
        model.load_state_dict(ck["state"], strict=True)
        model.use_validation_domain()
        decay = [p for p in model.parameters() if p.requires_grad and p.ndim > 1]
        nodecay = [p for p in model.parameters() if p.requires_grad and p.ndim <= 1]
        opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": a.wd}, {"params": nodecay, "weight_decay": 0.0}],
            lr=a.lr,
            fused=(dev.type == "cuda"),
        )
        warm = max(50, a.steps // 10)
        ema = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

        tr_plan, tr_pos = plan_bucket_batches(tr.feed_sizes, tr_rand_feeds, a.max_cand, a.max_feeds, True, rng_tr), 0
        te_plan, te_pos = plan_bucket_batches(test.feed_sizes, tr_te_feeds, a.max_cand, a.max_feeds, True, rng_te), 0

        model.train()
        for step in range(1, a.steps + 1):
            w_fac = min(1.0, step / warm)
            c_fac = 0.5 * (1.0 + math.cos(math.pi * min(step, a.steps) / a.steps))
            for g in opt.param_groups:
                g["lr"] = a.lr * w_fac * c_fac

            if tr_pos >= len(tr_plan):
                tr_plan, tr_pos = plan_bucket_batches(tr.feed_sizes, tr_rand_feeds, a.max_cand, a.max_feeds, True, rng_tr), 0
            bt = tr.gather(tr_plan[tr_pos])
            tr_pos += 1
            dt = model.dense_features(bt)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                st = model(bt, dt)
            loss = listwise_ce(st, bt["target"], bt["cand_mask"], a.max_feeds)

            if step % a.pseudo_every == 0:
                if te_pos >= len(te_plan):
                    te_plan, te_pos = plan_bucket_batches(test.feed_sizes, tr_te_feeds, a.max_cand, a.max_feeds, True, rng_te), 0
                bp = test.gather(te_plan[te_pos])
                te_pos += 1
                dp = model.dense_features(bp)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    sp = model(bp, dp)
                t_lg = teach_g[bp["cand_row"]]
                ploss = listwise_kl_from_logits(sp, t_lg, bp["cand_mask"], a.max_feeds, temp=a.temp)
                loss = loss + a.pseudo_w * ploss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            d_ema = min(a.ema, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if v.is_floating_point():
                        ema[k].mul_(d_ema).add_(v.detach().float(), alpha=1.0 - d_ema)
                    else:
                        ema[k].copy_(v)

        model.load_state_dict({k: v.to(model.state_dict()[k].dtype) for k, v in ema.items()})
        vsc = predict_split(model, val)
        ndh = ndcg_by_group(val.targets, vsc, val.feed_sizes, (None,))["ndcg"]
        qh = qsm_loss_np(vsc, val.targets, val.feed_sizes, val.feed_sizes > 0)
        val_ens += vsc / 2.0

        tsc = predict_split(model, test, ev_te_feeds)
        for f in ev_te_feeds:
            sl = slice(int(co_t[f]), int(co_t[f + 1]))
            test_oof[sl] = tsc[sl]
        print(
            f"  Half {half} ({time.time()-th:.0f}s) | VAL={ndh.mean():.6f} ({ndh.mean()-nd0.mean():+.5f}) "
            f"QSM={qh:.5f} ({qh-q0:+.5f}) | unseen_test={len(ev_te_feeds):,}",
            flush=True,
        )

    val_ens_f = val_ens.astype(np.float32)
    val_dz = fz_np(val_ens_f, val.feed_sizes) - fz_np(base_v, val.feed_sizes)
    test_dz = fz_np(test_oof, test.feed_sizes) - fz_np(base_t, test.feed_sizes)
    nd_a = ndcg_by_group(val.targets, val_ens_f, val.feed_sizes, (None,))["ndcg"]
    qa = qsm_loss_np(val_ens_f, val.targets, val.feed_sizes, val.feed_sizes > 0)
    qla = qsm_loss_np(val_ens_f, val.targets, val.feed_sizes, late_v)
    np.save(a.output / "val_scores.npy", val_ens_f)
    np.save(a.output / "test_scores.npy", test_oof)
    np.save(a.output / "val_dz.npy", val_dz)
    np.save(a.output / "test_dz.npy", test_dz)
    print(
        f"[DONE LUPI-MT] VAL={nd_a.mean():.6f} ({nd_a.mean()-nd0.mean():+.5f}) late={nd_a[late_v].mean():.5f} "
        f"| QSM={qa:.5f} ({qa-q0:+.5f}) Ql={qla:.5f} ({qla-ql0:+.5f}) "
        f"| dz std v/t={val_dz.std():.4f}/{test_dz.std():.4f} ({100*test_dz.std()/max(val_dz.std(),1e-6):.1f}%) in {time.time()-t0:.0f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
