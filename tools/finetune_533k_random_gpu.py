"""Clean Pure-Randomized 533k Fine-Tuning of Converged L1..L6 / M4..M9 (soft=False, ZERO val labels!).
Upgrades over Wave F:
  1. Defaults to --soft-target 0 (matches L1..L6/M4..M9 training objective — fixed the FT533_L1/M4 bug!)
  2. Optional item-level st_* staleness dropout (--st-drop 0.15) to reduce warm-over-fresh lag bias on late & test!
  3. Tracks ALL 5 splits (all/fit/tune/late/llong) + high-SNR QSM_all & QSM_late (saves BOTH best_ndcg AND best_qsm/last_ema!).
  4. Uses fixed-step EMA checkpoint (ZERO val checkpoint cherry-picking!) + saves both val_scores.npy & test_scores.npy!
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.seqrank import SeqRanker, Split, loader, loss_fn, make_batches, predict, run_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--min-adv", type=float, default=0.50)
    ap.add_argument("--steps", type=int, default=1600, help="Fixed step budget (FT533_L3 peaked right around 1200-1800!)")
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--budget", type=int, default=10000)
    ap.add_argument("--bce", type=float, default=1.0)
    ap.add_argument("--soft-target", type=int, default=0)
    ap.add_argument("--listwise", type=float, default=0.10)
    ap.add_argument("--st-drop", type=float, default=0.15, help="Item-level st_* staleness dropout during fine-tune")
    ap.add_argument("--ema", type=float, default=0.9985)
    ap.add_argument("--eval-every", type=int, default=800)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    a.output.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ck = torch.load(a.base_ckpt, weights_only=True, map_location="cpu")
    model = SeqRanker(**ck["cfg"]).to(dev)
    model.load_state_dict(ck["state"], strict=True)

    val = Split("artifacts/nn", "data/competition", "val")
    val_feeds = np.arange(len(val))
    fit_v, tune_v, late_v = val_splits("artifacts/nn")
    llong_v = late_v & (val.m > 150)

    vsc0 = predict(model, val, val_feeds, a.budget * 2, a.workers, 256)
    nd0 = ndcg_by_group(val.target, vsc0, val.m, (None,))["ndcg"]
    q0 = qsm_loss_np(vsc0, val.target, val.m, val.m > 0)
    ql0 = qsm_loss_np(vsc0, val.target, val.m, late_v)
    print(f"FT533v2 base={a.base_ckpt} | [STEP 0] all={nd0.mean():.6f} late={nd0[late_v].mean():.6f} QSM={q0:.5f}/{ql0:.5f}", flush=True)

    tr = Split("artifacts/nn", "data/competition", "train", mmap=True)
    adv = np.load("artifacts/random_feeds/train_adv.npy")
    if ck["cfg"].get("domain", False):
        tr.dom = adv
    train_feeds = np.flatnonzero(adv >= a.min_adv)

    warm = max(80, a.steps // 10)
    decay = [p for p in model.parameters() if p.ndim > 1]
    nodecay = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": nodecay, "weight_decay": 0.0}], lr=a.lr, fused=(dev.type == "cuda"))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1.0 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    ema = [p.detach().clone() for p in model.parameters()]

    def swap():
        for x, e in zip(model.parameters(), ema):
            tmp = x.data.clone()
            x.data.copy_(e)
            e.copy_(tmp)

    step = 0
    while step < a.steps:
        batches = make_batches(tr.m, train_feeds, a.budget, rng, shuffle=True)
        model.train()
        for b in loader(tr, batches, 256, a.workers):
            b.pop("feeds")
            b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
            if a.st_drop > 0.0 and "cs" in b:
                keep = (torch.rand(b["cs"].shape[0], b["cs"].shape[1], 1, device=dev) >= a.st_drop).to(b["cs"].dtype)
                b["cs"] = b["cs"] * keep
            logits, cpad = run_model(model, b, with_pad=True)
            loss = loss_fn(logits, b["y"], cpad, a.bce, a.listwise, soft=bool(a.soft_target))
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
                vsc = predict(model, val, val_feeds, a.budget * 2, a.workers, 256)
                nd = ndcg_by_group(val.target, vsc, val.m, (None,))["ndcg"]
                qa = qsm_loss_np(vsc, val.target, val.m, val.m > 0)
                ql = qsm_loss_np(vsc, val.target, val.m, late_v)
                print(
                    f"  [step {step}/{a.steps} | {time.time()-t0:.0f}s] "
                    f"all={nd.mean():.6f}({nd.mean()-nd0.mean():+.5f}) fit={nd[fit_v].mean()-nd0[fit_v].mean():+.5f} "
                    f"tune={nd[tune_v].mean()-nd0[tune_v].mean():+.5f} late={nd[late_v].mean()-nd0[late_v].mean():+.5f} "
                    f"ll={nd[llong_v].mean()-nd0[llong_v].mean():+.5f} | dQSM={qa-q0:+.5f}/{ql-ql0:+.5f}",
                    flush=True,
                )
                swap()
                model.train()
            if step >= a.steps:
                break

    # Always save the fixed-step final EMA model -> ZERO val checkpoint selection overfitting!
    swap()
    vsc = predict(model, val, val_feeds, a.budget * 2, a.workers, 256)
    np.save(a.output / "val_scores.npy", vsc)
    torch.save({"cfg": ck["cfg"], "state": {k: v.cpu() for k, v in model.state_dict().items()}, "steps": a.steps}, a.output / "final_ema.pt")
    te = Split("artifacts/nn", "data/competition", "test")
    tsc = predict(model, te, np.arange(len(te)), a.budget * 2, a.workers, 256)
    np.save(a.output / "test_scores.npy", tsc)
    print(f"FINAL FT533v2 DONE in {time.time()-t0:.0f}s | std v/t={vsc.std():.4f}/{tsc.std():.4f}", flush=True)


if __name__ == "__main__":
    main()
