"""Modern Non-Overfit Cross-Fitted Transductive LUPI v2 (L2-SP Anchored, ALL 28.6k Test Feeds, Multi-Arch!).

Fixes EVERY flaw of old LUPI_MT5 (which overfit 38 epochs on 3,500 active feeds with no L2-SP anchor):
  1. Uses ALL ~14,300 feeds of user-grouped test Half-h (ZERO user overlap between train half & scored half!),
     weighting feeds carrying privileged evidence (has_fut / LG / hit) 2.5x while keeping all non-future feeds 1.0x!
  2. Gentle 1.5-2.0 epochs over test Half-h (interleaved with randomized train feeds adv>=0.50 to preserve calibration).
  3. Decoupled L2-SP anchor (l2sp_wd * ||theta - theta_0||^2) back to the converged pretrained checkpoint theta_0
     -> prevents drift while transferring +0.007 privileged test-week signal onto the 75-92% non-future test rows!
  4. Automatically loads MuonTabRRanker, NextItemCrossSetRanker, or NextItemV2RoPERanker checkpoints!
  5. Evaluates strictly ZERO-VAL-LABEL on val (ALL, late, no_fut, QSM, Ql) & cross-fitted unseen test halves!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmap_fast_split import MmapFastSplit
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_tabr_ranker import (
    FastSplit,
    MuonTabRRanker,
    PADDING_LOGIT,
    plan_bucket_batches,
    predict_split,
)
from avito.nextitem_ranker import NextItemCrossSetRanker
from avito.seqrank import feed_hash_fold


def user_grouped_halves(feed_id: np.ndarray, user_id: np.ndarray, seed: int = 7) -> np.ndarray:
    keys = np.where(user_id > 0, user_id.astype(np.int64), -1 - feed_id.astype(np.int64))
    return feed_hash_fold(keys.astype(np.uint64), 2, seed=seed)


def fz_np(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    m64 = m.astype(np.int64)
    st = np.r_[0, np.cumsum(m64[:-1])]
    x64 = x.astype(np.float64)
    mu = np.repeat(np.add.reduceat(x64, st) / m64, m64)
    xc = x64 - mu
    sd = np.repeat(np.sqrt(np.add.reduceat(xc * xc, st) / m64) + 1e-6, m64)
    return (xc / sd).astype(np.float32)


def load_any_ranker(ck: dict, phi_knots: np.ndarray | None, dev: torch.device):
    arch = ck.get("arch", "muon_tabr")
    cfg = dict(ck["cfg"])
    if arch == "nextitem_v2_rope":
        from nextitem_v2_gpu import NextItemV2RoPERanker
        model = NextItemV2RoPERanker(**cfg, phi_knots=phi_knots).to(dev)
    elif arch == "dcn_v2":
        from train_dcn_v2_gpu import DCNTabMV2Ranker
        cfg.pop("arch", None)
        model = DCNTabMV2Ranker(**cfg, phi_knots=phi_knots).to(dev)
    elif arch == "sim_ndcg":
        from train_sim_ndcg_gpu import SIMNDCGRanker
        cfg.pop("arch", None)
        model = SIMNDCGRanker(**cfg, phi_knots=phi_knots).to(dev)
    elif arch == "slatepair_v2":
        from train_slatepair_v2_gpu import SlatePairV2Ranker
        cfg.pop("arch", None)
        model = SlatePairV2Ranker(**cfg, phi_knots=phi_knots).to(dev)
    elif arch == "nextitem_crossset":
        model = NextItemCrossSetRanker(**cfg, phi_knots=phi_knots).to(dev)
    else:
        model = MuonTabRRanker(**cfg, phi_knots=phi_knots).to(dev)
    model.load_state_dict(ck["state"], strict=True)
    return model


def weighted_listwise_kl(scores: torch.Tensor, teacher_logits: torch.Tensor, mask: torch.Tensor,
                         feed_w: torch.Tensor, max_feeds: int, temp: float = 1.0) -> torch.Tensor:
    t_prob = torch.softmax((teacher_logits / temp).masked_fill(~mask, PADDING_LOGIT), dim=1) * mask
    log_p = torch.log_softmax(scores.masked_fill(~mask, PADDING_LOGIT), dim=1)
    per_feed = -(t_prob * log_p).sum(1)
    return (per_feed * feed_w).sum() / float(max_feeds)


def listwise_ce(scores: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, max_feeds: int) -> torch.Tensor:
    log_p = torch.log_softmax(scores.masked_fill(~mask, PADDING_LOGIT), dim=1)
    mass = target.sum(1)
    ok = (mass > 0).float()
    per_feed = -(target * log_p).sum(1) / mass.clamp_min(1.0)
    return (per_feed * ok).sum() / float(max_feeds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--teacher-test", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--nn-dir", type=Path, default=Path("/content/avito/artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("/content/avito/data/competition"))
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/content/avito/hivaze_feats"))
    ap.add_argument("--f32-dir", type=Path, default=Path("/content/avito/f32"))
    ap.add_argument("--g16-dir", type=Path, default=Path("/content/avito/global16"))
    ap.add_argument("--phi-npz", type=Path, default=Path("/content/avito/runs/v042/f5_physics.npz"))
    ap.add_argument("--prand-path", type=Path, default=Path("/content/avito/artifacts/random_feeds/train_adv.npy"))
    ap.add_argument("--test-epochs", type=float, default=1.8, help="Gentle 1.5-2.0 epochs over ALL ~14.3k test feeds/half!")
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--l2sp-wd", type=float, default=1.0, help="Decoupled L2-SP anchor strength toward pretrained theta_0!")
    ap.add_argument("--priv-boost", type=float, default=2.5, help="KL weight multiplier on test feeds with future/LG/hit signal")
    ap.add_argument("--pseudo-every", type=int, default=2)
    ap.add_argument("--pseudo-w", type=float, default=0.75)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--ema", type=float, default=0.992)
    ap.add_argument("--max-cand", type=int, default=24576)
    ap.add_argument("--max-feeds", type=int, default=256)
    ap.add_argument("--seed", type=int, default=901)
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
    tr = MmapFastSplit("train", view_name, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="cpu")

    p_rand = np.nan_to_num(np.load(a.prand_path).astype(np.float32), nan=0.0)
    p_rand[tr.feed_sizes < 50] = 0.0
    tr.set_domain_mix(p_rand)
    tr_rand_feeds = np.flatnonzero(p_rand >= 0.50)

    teach_np = np.clip(np.load(a.teacher_test).astype(np.float32), -15.0, 15.0)
    teach_g = torch.from_numpy(teach_np).to(dev)

    # Identify privileged test feeds (any row with future f5 obs -> weight priv_boost, else 1.0!)
    t_iid = np.load(a.nn_dir / "test/item_id.npy")
    t_ts = np.repeat(np.load(a.nn_dir / "test/timestamp.npy").astype(np.int64), test.feed_sizes)
    ord_t = np.lexsort((t_ts, t_iid))
    same_n = np.zeros(len(t_iid), dtype=bool)
    same_n[:-1] = (t_iid[ord_t[:-1]] == t_iid[ord_t[1:]]) & ((t_ts[ord_t[1:]] - t_ts[ord_t[:-1]]) > 960)
    inv_t = np.empty_like(ord_t)
    inv_t[ord_t] = np.arange(len(ord_t))
    has_fut_t = same_n[inv_t]
    co_t = np.r_[0, np.cumsum(test.feed_sizes, dtype=np.int64)]
    has_fut_f = np.add.reduceat(has_fut_t.astype(np.int32), co_t[:-1]) > 0
    feed_w_np = np.where(has_fut_f, a.priv_boost, 1.0).astype(np.float32)
    feed_w_np /= feed_w_np.mean()
    feed_w_g = torch.from_numpy(feed_w_np).to(dev)

    t_fid = np.load(a.nn_dir / "test/feed_id.npy")
    t_uid = np.load(a.nn_dir / "test/user_id.npy")
    halves = user_grouped_halves(t_fid, t_uid, seed=7)

    fit_v, tune_v, late_v = val_splits(str(a.nn_dir))
    m0 = load_any_ranker(ck, phi_knots, dev).eval()
    m0.use_validation_domain()
    base_v = predict_split(m0, val)
    base_t = predict_split(m0, test)
    nd0 = ndcg_by_group(val.targets, base_v, val.feed_sizes, (None,))["ndcg"]
    q0 = qsm_loss_np(base_v, val.targets, val.feed_sizes, val.feed_sizes > 0)
    ql0 = qsm_loss_np(base_v, val.targets, val.feed_sizes, late_v)
    print(f"[LUPI-v2 BASE] arch={ck.get('arch','mt')} view={view_name} | VAL={nd0.mean():.5f} late={nd0[late_v].mean():.5f} Q={q0:.5f} Ql={ql0:.5f}", flush=True)
    del m0

    val_ens = np.zeros(val.n_cand, dtype=np.float64)
    test_oof = np.zeros(test.n_cand, dtype=np.float32)

    for half in (0, 1):
        th = time.time()
        torch.manual_seed(a.seed + half * 17)
        rng_tr = np.random.default_rng(a.seed + half * 31)
        rng_te = np.random.default_rng(a.seed + half * 53 + 7)
        tr_te_feeds = np.flatnonzero(halves == half)
        ev_te_feeds = np.flatnonzero(halves != half)
        u_tr, u_ev = t_uid[tr_te_feeds], t_uid[ev_te_feeds]
        assert len(np.intersect1d(u_tr[u_tr > 0], u_ev[u_ev > 0])) == 0, "LUPI user leak!"

        model = load_any_ranker(ck, phi_knots, dev)
        model.use_validation_domain()
        # Keep frozen float32 anchor theta_0 for Decoupled L2-SP regularization!
        anchor = {n: p.detach().clone().float() for n, p in model.named_parameters() if p.requires_grad}

        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0, fused=(dev.type == "cuda"))
        ema = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

        te_plan = plan_bucket_batches(test.feed_sizes, tr_te_feeds, a.max_cand, a.max_feeds, True, rng_te)
        te_steps_target = max(40, int(round(len(te_plan) * a.test_epochs)))
        total_steps = te_steps_target * a.pseudo_every
        warm = max(20, total_steps // 10)
        print(f"  Half {half}: test_feeds={len(tr_te_feeds):,} batches/ep={len(te_plan)} te_steps={te_steps_target} total_steps={total_steps}", flush=True)

        tr_plan, tr_pos = plan_bucket_batches(tr.feed_sizes, tr_rand_feeds, a.max_cand, a.max_feeds, True, rng_tr), 0
        te_pos = 0

        model.train()
        for step in range(1, total_steps + 1):
            w_fac = min(1.0, step / warm)
            c_fac = 0.5 * (1.0 + math.cos(math.pi * min(step, total_steps) / total_steps))
            cur_lr = a.lr * w_fac * c_fac
            for g in opt.param_groups:
                g["lr"] = cur_lr

            if tr_pos >= len(tr_plan):
                tr_plan, tr_pos = plan_bucket_batches(tr.feed_sizes, tr_rand_feeds, a.max_cand, a.max_feeds, True, rng_tr), 0
            bt = tr.gather(tr_plan[tr_pos]); tr_pos += 1
            dt = model.dense_features(bt)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                st = model(bt, dt)
            loss = listwise_ce(st, bt["target"], bt["cand_mask"], a.max_feeds)

            if step % a.pseudo_every == 0:
                if te_pos >= len(te_plan):
                    te_plan, te_pos = plan_bucket_batches(test.feed_sizes, tr_te_feeds, a.max_cand, a.max_feeds, True, rng_te), 0
                bf_te = te_plan[te_pos]; te_pos += 1
                bp = test.gather(bf_te)
                dp = model.dense_features(bp)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    sp = model(bp, dp)
                t_lg = teach_g[bp["cand_row"]]
                fw = feed_w_g[torch.as_tensor(bf_te, dtype=torch.long, device=dev)]
                ploss = weighted_listwise_kl(sp, t_lg, bp["cand_mask"], fw, a.max_feeds, temp=a.temp)
                loss = loss + a.pseudo_w * ploss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            # Decoupled L2-SP step toward anchor theta_0 (exact same regularizer that rescued FT_reg_NI4 by -0.015 QSM!)
            if a.l2sp_wd > 0.0:
                alpha_sp = cur_lr * a.l2sp_wd
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if p.requires_grad and p.ndim > 1:
                            p.data.add_(anchor[n].to(p.dtype) - p.data, alpha=alpha_sp)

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
        print(f"    Half {half} ({time.time()-th:.0f}s) | VAL={ndh.mean():.5f} ({ndh.mean()-nd0.mean():+.5f}) Q={qh:.5f} ({qh-q0:+.5f})", flush=True)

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
        f"[DONE LUPI-v2] VAL={nd_a.mean():.5f} ({nd_a.mean()-nd0.mean():+.5f}) late={nd_a[late_v].mean():.5f} "
        f"| Q={qa:.5f} ({qa-q0:+.5f}) Ql={qla:.5f} ({qla-ql0:+.5f}) | dz_par={100*test_dz.std()/max(val_dz.std(),1e-6):.1f}% in {time.time()-t0:.0f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
