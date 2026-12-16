"""Cross-Fitted Privileged Test Pseudo-Labeling (LUPI, User-Grouped Half-0 / Half-1) on L40S GPU!
Trains converged SeqRanker (L1 / M4 / L3) gently on a 3:1 mix of:
  - Pure randomized train feeds (adv >= 0.50, real unbiased labels y!)
  - Cross-fitted half-0 (or half-1) UNLABELED test feeds with Privileged Teacher logits (carrying 45% future f5 Counter-Physics +
    later_feed exact hits + 292k Graph Rankers + TopSetGraft on the exact Sep 21-24 test domain & fresh st_ic==0 items!)
Each test feed is scored STRICTLY by the student that NEVER saw that feed or its user_id!
Takes ~5 min total for BOTH halves of one backbone on L40S!
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from avito.seqrank import SeqRanker, Split, evaluate, feed_hash_fold, loader, loss_fn, make_batches, masked_mean, predict, run_model


def user_grouped_halves(feed_id, user_id, seed=7):
    keys = np.where(user_id > 0, user_id.astype(np.int64), -1 - feed_id.astype(np.int64))
    return feed_hash_fold(keys.astype(np.uint64), 2, seed=seed)


def to_dev(b, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in b.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", type=Path, required=True)
    ap.add_argument("--teacher-test", type=Path, required=True, help="Calibrated privileged teacher logits on test (len=2,904,806)")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--budget", type=int, default=10000)
    ap.add_argument("--pseudo-every", type=int, default=3, help="1 privileged test batch every N train steps")
    ap.add_argument("--pseudo-w", type=float, default=0.80)
    ap.add_argument("--listwise", type=float, default=0.12)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--ema", type=float, default=0.998)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    a.output.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ck = torch.load(a.base_ckpt, weights_only=True, map_location="cpu")
    val = Split("artifacts/nn", "data/competition", "val")
    test = Split("artifacts/nn", "data/competition", "test")
    tr = Split("artifacts/nn", "data/competition", "train", mmap=True)
    adv = np.load("artifacts/random_feeds/train_adv.npy")
    if ck["cfg"].get("domain", False):
        tr.dom = adv
    tr_feeds = np.flatnonzero(adv >= 0.50)

    teach_t = np.clip(np.load(a.teacher_test).astype(np.float32), -12.0, 8.0)
    assert len(teach_t) == int(test.co[-1])
    test.teach = teach_t
    uid_t = np.load("artifacts/nn/test/user_id.npy")
    halves = user_grouped_halves(test.feed_id, uid_t, seed=7)

    # Step 0 check on val (BOTH NDCG and high-SNR QuerySoftMax loss!)
    def qsm_val(sc):
        st = np.r_[0, np.cumsum(val.m)[:-1]]
        pos = np.add.reduceat(val.target, st)
        ok = pos > 0
        rm = np.repeat(ok, val.m)
        sf = sc[rm].astype(np.float64); yf = val.target[rm].astype(np.float64); mf = val.m[ok]
        stf = np.r_[0, np.cumsum(mf)[:-1]]
        pf = np.repeat(pos[ok], mf)
        mx = np.repeat(np.maximum.reduceat(sf, stf), mf)
        sm = np.repeat(np.add.reduceat(np.exp(sf - mx), stf), mf)
        return float(-np.sum((yf / pf) * ((sf - mx) - np.log(sm))) / len(mf))

    m0 = SeqRanker(**ck["cfg"]).to(dev).eval()
    m0.load_state_dict(ck["state"], strict=True)
    v0 = predict(m0, val, np.arange(len(val)), a.budget * 2, a.workers, 256)
    nd0 = evaluate(val, v0, np.arange(len(val)))
    q0 = qsm_val(v0)
    print(f"LUPI base={a.base_ckpt} | [STEP 0] VAL={nd0:.6f} QSM={q0:.5f} | teacher std={teach_t.std():.3f} mean={teach_t.mean():.3f}", flush=True)
    del m0

    val_ens = np.zeros(int(val.co[-1]), dtype=np.float64)
    test_oof = np.zeros(int(test.co[-1]), dtype=np.float32)

    for half in (0, 1):
        th = time.time()
        torch.manual_seed(a.seed + half * 17)
        rng_tr = np.random.default_rng(a.seed + half * 31)
        rng_te = np.random.default_rng(a.seed + half * 53 + 7)
        tr_te_feeds = np.flatnonzero(halves == half)
        ev_te_feeds = np.flatnonzero(halves != half)

        model = SeqRanker(**ck["cfg"]).to(dev)
        model.load_state_dict(ck["state"], strict=True)
        decay = [p for p in model.parameters() if p.ndim > 1]
        nodecay = [p for p in model.parameters() if p.ndim <= 1]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": nodecay, "weight_decay": 0.0}], lr=a.lr)
        warm = max(50, a.steps // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1.0 + math.cos(math.pi * min(s, a.steps) / a.steps)))
        ema = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

        def p_gen():
            while True:
                for pb in loader(test, make_batches(test.m, tr_te_feeds, a.budget, rng_te, shuffle=True), 256, 2):
                    pb.pop("feeds")
                    yield pb

        def t_gen():
            while True:
                for tb in loader(tr, make_batches(tr.m, tr_feeds, a.budget, rng_tr, shuffle=True), 256, a.workers):
                    tb.pop("feeds")
                    yield tb

        pi, ti = p_gen(), t_gen()
        model.train()
        for step in range(1, a.steps + 1):
            b = to_dev(next(ti), dev)
            logits, cpad = run_model(model, b, with_pad=True)
            loss = loss_fn(logits, b["y"], cpad, 1.0, a.listwise, soft=False)
            if step % a.pseudo_every == 0:
                pb = to_dev(next(pi), dev)
                plog, ppad = run_model(model, pb, with_pad=True)
                t_lg = pb["ct"] / a.temp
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
                for k, v in model.state_dict().items():
                    if v.is_floating_point():
                        ema[k].mul_(d_ema).add_(v.detach().float(), alpha=1.0 - d_ema)
                    else:
                        ema[k].copy_(v)

        # Load EMA & score val + STRICTLY UNSEEN opposite test half!
        model.load_state_dict({k: v.to(model.state_dict()[k].dtype) for k, v in ema.items()})
        vsc = predict(model, val, np.arange(len(val)), a.budget * 2, a.workers, 256)
        ndh = evaluate(val, vsc, np.arange(len(val)))
        qh = qsm_val(vsc)
        val_ens += vsc / 2.0

        tsc = predict(model, test, ev_te_feeds, a.budget * 2, a.workers, 256)
        for f in ev_te_feeds:
            sl = slice(test.co[f], test.co[f + 1])
            test_oof[sl] = tsc[sl]
        print(f"  Half {half} done ({time.time()-th:.0f}s) | VAL={ndh:.6f} ({ndh-nd0:+.6f}) QSM={qh:.5f} ({qh-q0:+.5f}) | scored {len(ev_te_feeds):,} unseen test feeds!", flush=True)

    nd_all = evaluate(val, val_ens.astype(np.float32), np.arange(len(val)))
    q_all = qsm_val(val_ens)
    np.save(a.output / "val_scores.npy", val_ens.astype(np.float32))
    np.save(a.output / "test_scores.npy", test_oof.astype(np.float32))
    print(f"FINAL CROSS-FITTED LUPI VAL={nd_all:.6f} ({nd_all-nd0:+.6f}) QSM={q_all:.5f} ({q_all-q0:+.5f}) | std v/t={val_ens.std():.4f}/{test_oof.std():.4f} in {time.time()-t0:.0f}s!", flush=True)


if __name__ == "__main__":
    main()
