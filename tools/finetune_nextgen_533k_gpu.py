"""Pure-Randomized 533k Fine-Tuning + Cross-Fitted Privileged Test LUPI for Next-Gen Architectures (MegaRankerV2 & DeepInteractRanker)!
Supports:
  --mode ft533 : 1,600-step gentle pure-randomized fine-tune on ALL 533,841 adv>=0.50 feeds (ZERO val labels, fixed-step EMA!)
  --mode lupi  : Cross-Fitted Privileged Test Pseudo-Labeling (user-grouped half-0 / half-1, soft=False, ZERO val labels in teacher!)
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from avito.deep_interact_ranker import DeepInteractRanker, predict_dir, run_dir
from avito.hiercat_ranker import HierCatRanker, predict_hc, run_hc
from avito.megaranker import MegaSplit, mega_loader, to_device
from avito.megaranker_v2 import MegaRankerV2, predict_v2, qsm_loss_np, run_model, val_splits
from avito.metrics import ndcg_by_group
from avito.seqrank import feed_hash_fold, loss_fn, make_batches, masked_mean


def user_grouped_halves(feed_id, user_id, seed=7):
    keys = np.where(user_id > 0, user_id.astype(np.int64), -1 - feed_id.astype(np.int64))
    return feed_hash_fold(keys.astype(np.uint64), 2, seed=seed)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=("mega", "dir", "hc"), required=True)
    ap.add_argument("--mode", choices=("ft533", "lupi"), required=True)
    ap.add_argument("--base-ckpt", type=Path, required=True)
    ap.add_argument("--teacher-test", type=Path, help="Required for --mode lupi")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--f32-dir", default="/workspace/avito/f32")
    ap.add_argument("--g16-dir", default="/workspace/avito/global16")
    ap.add_argument("--phi-npz", default="runs/v042/f5_physics.npz")
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--budget", type=int, default=10000)
    ap.add_argument("--listwise", type=float, default=0.25)
    ap.add_argument("--feed-bal", type=float, default=0.45)
    ap.add_argument("--pseudo-every", type=int, default=4)
    ap.add_argument("--pseudo-w", type=float, default=0.70)
    ap.add_argument("--st-drop", type=float, default=0.0)
    ap.add_argument("--g-drop", type=float, default=0.0)
    ap.add_argument("--ema", type=float, default=0.9985)
    ap.add_argument("--eval-every", type=int, default=800)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=501)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    a.output.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ck = torch.load(a.base_ckpt, weights_only=False, map_location="cpu")
    phi_knots = np.load(a.phi_npz)["phi_knots"].astype(np.float32) if Path(a.phi_npz).exists() else None
    use_g16 = bool(ck["cfg"].get("use_g16", False))
    g16_dir = a.g16_dir if use_g16 else None

    val = MegaSplit("artifacts/nn", "data/competition", "val", a.f32_dir, g16_dir, mmap=False)
    te = MegaSplit("artifacts/nn", "data/competition", "test", a.f32_dir, g16_dir, mmap=False)
    tr = MegaSplit("artifacts/nn", "data/competition", "train", a.f32_dir, g16_dir, mmap=True)
    adv = np.load("artifacts/random_feeds/train_adv.npy")
    tr_feeds = np.flatnonzero(adv >= 0.50)

    fit_v, tune_v, late_v = val_splits("artifacts/nn")
    llong_v = late_v & (val.m > 150)

    m0, run_fn, pred_fn = load_arch(a.arch, ck, phi_knots, dev)
    vsc0 = pred_fn(m0, val, np.arange(len(val)), a.budget * 2, a.workers, 256)
    nd0 = ndcg_by_group(val.target, vsc0, val.m, (None,))["ndcg"]
    q0 = qsm_loss_np(vsc0, val.target, val.m, val.m > 0)
    ql0 = qsm_loss_np(vsc0, val.target, val.m, late_v)
    print(f"[{a.mode.upper()} {a.arch}] base={a.base_ckpt} | STEP0 all={nd0.mean():.6f} late={nd0[late_v].mean():.6f} ll={nd0[llong_v].mean():.5f} QSM={q0:.5f}/{ql0:.5f}", flush=True)
    del m0

    if a.mode == "ft533":
        torch.manual_seed(a.seed)
        rng = np.random.default_rng(a.seed)
        model, run_fn, pred_fn = load_arch(a.arch, ck, phi_knots, dev)
        model.st_drop = a.st_drop
        if hasattr(model, "g_drop"):
            model.g_drop = a.g_drop
        decay = [p for p in model.parameters() if p.ndim > 1]
        rest = [p for p in model.parameters() if p.ndim <= 1]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": rest, "weight_decay": 0.0}], lr=a.lr, fused=True)
        warm = max(80, a.steps // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1.0 + math.cos(math.pi * min(s, a.steps) / a.steps)))
        ema = [p.detach().clone() for p in model.parameters()]

        def swap():
            for x, e in zip(model.parameters(), ema):
                tmp = x.data.clone(); x.data.copy_(e); e.copy_(tmp)

        step = 0
        while step < a.steps:
            batches = make_batches(tr.m, tr_feeds, a.budget, rng, shuffle=True)
            model.train()
            for b in mega_loader(tr, batches, 256, a.workers):
                b.pop("feeds")
                b = to_device(b, dev)
                logits, cpad = run_fn(model, b, with_pad=True)
                loss = loss_fn(logits, b["y"], cpad, 1.0, a.listwise, feed_bal=a.feed_bal, soft=False)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                step += 1
                d_ema = min(a.ema, (1.0 + step) / (10.0 + step))
                with torch.no_grad():
                    torch._foreach_lerp_(ema, [x.data for x in model.parameters()], 1.0 - d_ema)
                if step % a.eval_every == 0 or step == a.steps:
                    swap()
                    vsc = pred_fn(model, val, np.arange(len(val)), a.budget * 2, a.workers, 256)
                    nd = ndcg_by_group(val.target, vsc, val.m, (None,))["ndcg"]
                    qa = qsm_loss_np(vsc, val.target, val.m, val.m > 0)
                    ql = qsm_loss_np(vsc, val.target, val.m, late_v)
                    print(
                        f"  [step {step}/{a.steps} | {time.time()-t0:.0f}s] all={nd.mean():.6f}({nd.mean()-nd0.mean():+.5f}) "
                        f"late={nd[late_v].mean()-nd0[late_v].mean():+.5f} ll={nd[llong_v].mean()-nd0[llong_v].mean():+.5f} | dQSM={qa-q0:+.5f}/{ql-ql0:+.5f}",
                        flush=True,
                    )
                    swap()
                    model.train()
                if step >= a.steps:
                    break
        swap()
        vsc = pred_fn(model, val, np.arange(len(val)), a.budget * 2, a.workers, 256)
        tsc = pred_fn(model, te, np.arange(len(te)), a.budget * 2, a.workers, 256)
        np.save(a.output / "val_scores.npy", vsc)
        np.save(a.output / "test_scores.npy", tsc)
        torch.save({"cfg": model.cfg, "state": {k: v.cpu() for k, v in model.state_dict().items()}, "steps": a.steps}, a.output / "final_ema.pt")
        print(f"DONE FT533 in {time.time()-t0:.0f}s | std v/t={vsc.std():.4f}/{tsc.std():.4f}", flush=True)
    else:
        assert a.teacher_test is not None
        teach_t = np.clip(np.load(a.teacher_test).astype(np.float32), -12.0, 8.0)
        assert len(teach_t) == int(te.co[-1])
        uid_t = np.load("artifacts/nn/test/user_id.npy")
        halves = user_grouped_halves(te.feed_id, uid_t, seed=7)
        val_ens = np.zeros(int(val.co[-1]), dtype=np.float64)
        test_oof = np.zeros(int(te.co[-1]), dtype=np.float32)

        for half in (0, 1):
            th = time.time()
            torch.manual_seed(a.seed + half * 17)
            rng_tr = np.random.default_rng(a.seed + half * 31)
            rng_te = np.random.default_rng(a.seed + half * 53 + 7)
            tr_te_feeds = np.flatnonzero(halves == half)
            ev_te_feeds = np.flatnonzero(halves != half)

            model, run_fn, pred_fn = load_arch(a.arch, ck, phi_knots, dev)
            model.st_drop = a.st_drop
            if hasattr(model, "g_drop"):
                model.g_drop = a.g_drop
            decay = [p for p in model.parameters() if p.ndim > 1]
            rest = [p for p in model.parameters() if p.ndim <= 1]
            opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": rest, "weight_decay": 0.0}], lr=a.lr, fused=True)
            warm = max(50, a.steps // 10)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1.0 + math.cos(math.pi * min(s, a.steps) / a.steps)))
            ema = [p.detach().clone() for p in model.parameters()]

            def p_gen():
                while True:
                    for pb in mega_loader(te, make_batches(te.m, tr_te_feeds, a.budget, rng_te, shuffle=True), 256, 2):
                        yield pb

            def t_gen():
                while True:
                    for tb in mega_loader(tr, make_batches(tr.m, tr_feeds, a.budget, rng_tr, shuffle=True), 256, a.workers):
                        tb.pop("feeds")
                        yield tb

            pi, ti = p_gen(), t_gen()
            model.train()
            for step in range(1, a.steps + 1):
                b = to_device(next(ti), dev)
                logits, cpad = run_fn(model, b, with_pad=True)
                loss = loss_fn(logits, b["y"], cpad, 1.0, a.listwise, feed_bal=a.feed_bal, soft=False)
                if step % a.pseudo_every == 0:
                    pb = next(pi)
                    fb = pb.pop("feeds").numpy()
                    B_p, M_p = pb["cf"].shape[:2]
                    ct = np.zeros((B_p, M_p), np.float32)
                    for r_i, fi in enumerate(fb):
                        ml = int(te.m[fi])
                        ct[r_i, :ml] = teach_t[te.co[fi] : te.co[fi + 1]]
                    pb = to_device(pb, dev)
                    t_lg = torch.from_numpy(ct).to(dev, non_blocking=True)
                    plog, ppad = run_fn(model, pb, with_pad=True)
                    soft = torch.sigmoid(t_lg)
                    ploss = masked_mean(F.binary_cross_entropy_with_logits(plog, soft, reduction="none"), ~ppad)
                    tp = t_lg.masked_fill(ppad, -1e4).softmax(-1)
                    ploss = ploss + a.listwise * (-(tp * plog.masked_fill(ppad, -1e4).log_softmax(-1)).sum(-1)).mean()
                    loss = loss + a.pseudo_w * ploss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                d_ema = min(a.ema, (1.0 + step) / (10.0 + step))
                with torch.no_grad():
                    torch._foreach_lerp_(ema, [x.data for x in model.parameters()], 1.0 - d_ema)

            for x, e in zip(model.parameters(), ema):
                x.data.copy_(e)
            vsc = pred_fn(model, val, np.arange(len(val)), a.budget * 2, a.workers, 256)
            ndh = ndcg_by_group(val.target, vsc, val.m, (None,))["ndcg"]
            qh = qsm_loss_np(vsc, val.target, val.m, val.m > 0)
            val_ens += vsc / 2.0
            tsc = pred_fn(model, te, ev_te_feeds, a.budget * 2, a.workers, 256)
            for fi in ev_te_feeds:
                sl = slice(te.co[fi], te.co[fi + 1])
                test_oof[sl] = tsc[sl]
            print(f"  Half {half} ({time.time()-th:.0f}s) | all={ndh.mean():.6f}({ndh.mean()-nd0.mean():+.5f}) late={ndh[late_v].mean()-nd0[late_v].mean():+.5f} QSM={qh:.5f}({qh-q0:+.5f})", flush=True)

        nd_all = ndcg_by_group(val.target, val_ens.astype(np.float32), val.m, (None,))["ndcg"]
        qa = qsm_loss_np(val_ens, val.target, val.m, val.m > 0)
        ql = qsm_loss_np(val_ens, val.target, val.m, late_v)
        np.save(a.output / "val_scores.npy", val_ens.astype(np.float32))
        np.save(a.output / "test_scores.npy", test_oof.astype(np.float32))
        print(f"FINAL LUPI {a.arch} all={nd_all.mean():.6f}({nd_all.mean()-nd0.mean():+.5f}) late={nd_all[late_v].mean()-nd0[late_v].mean():+.5f} QSM={qa:.5f}/{ql:.5f} in {time.time()-t0:.0f}s!", flush=True)


if __name__ == "__main__":
    main()
