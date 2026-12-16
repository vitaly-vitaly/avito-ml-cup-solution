"""Matched pilot: separate the production/display-bias head from the serving head.

Only early val feeds are used for training. Late val is evaluated at the fixed
end of training, not used to pick checkpoints. The old initialization was
previously selected on all val, so these are development comparisons.
"""

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from avito.seqrank import (
    SeqRanker,
    Split,
    evaluate,
    loader,
    loss_fn,
    make_batches,
    run_model,
    to_device,
)


def position_features(position, pad, sizes):
    """Privileged features used by the production head only, never inference."""
    ranks = position.masked_fill(pad, 1e9).argsort(-1).argsort(-1).float()
    denominator = (sizes.float() - 1).clamp(min=1)[:, None]
    raw = position.clamp(0, 1000)
    return torch.stack([ranks / denominator, torch.log1p(ranks) / 5,
                        torch.log1p(raw) / 5, torch.log1p((denominator - ranks).clamp(min=0)) / 5,
                        sizes.float().log()[:, None].expand_as(ranks) / 5], -1)


class ProductionHead(nn.Module):
    def __init__(self, serving_head, width):
        super().__init__()
        self.head = copy.deepcopy(serving_head)
        self.position = nn.Sequential(nn.Linear(5, width), nn.GELU(), nn.Linear(width, width))
        nn.init.zeros_(self.position[-1].weight)
        nn.init.zeros_(self.position[-1].bias)

    def forward(self, hidden, position, pad, sizes):
        return self.head(hidden.float() + self.position(position_features(position, pad, sizes))).squeeze(-1)


def repeating_batches(split, feeds, budget, workers, seed, max_hist, max_feeds):
    rng = np.random.default_rng(seed)
    while True:
        for batch in loader(split, make_batches(split.m, feeds, budget, rng, max_feeds=max_feeds), max_hist, workers):
            batch.pop("feeds")
            yield batch


@torch.inference_mode()
def bounded_predict(model, split, feeds, budget, workers, max_hist, max_feeds):
    model.eval()
    scores = np.zeros(int(split.co[-1]), np.float32)
    batches = make_batches(split.m, feeds, budget, None, shuffle=False, max_feeds=max_feeds)
    dev = next(model.parameters()).device
    for batch in loader(split, batches, max_hist, workers):
        ids = batch.pop("feeds").numpy()
        logits = run_model(model, to_device(batch, dev)).float().cpu().numpy()
        for row, feed in enumerate(ids):
            scores[split.co[feed]:split.co[feed + 1]] = logits[row, :split.m[feed]]
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--mode", choices=["single", "dual", "random-only"], required=True)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--budget", type=int, default=6000)
    p.add_argument("--eval-budget", type=int, default=2000)
    p.add_argument("--max-feeds", type=int, default=32, help="Bound history memory as well as candidate tokens")
    p.add_argument("--cuda-fraction", type=float, default=0.015, help="Allocator limit for a small pilot beside existing jobs")
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--predict-test", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.steps < 1 or args.max_feeds < 1:
        p.error("Positive steps and max-feeds required")
    args.output.mkdir(parents=True, exist_ok=True)
    source_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = torch.device(args.device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    if dev.type == "cuda":
        free, total = torch.cuda.mem_get_info(dev)
        if free < 1024 ** 3:
            raise RuntimeError("Less than 1 GiB GPU headroom; refusing to compete with existing jobs")
        torch.cuda.set_per_process_memory_fraction(args.cuda_fraction, dev)
        print(json.dumps({"gpu_free_mib": free // 1024 ** 2, "allocator_cap_mib": int(total * args.cuda_fraction / 1024 ** 2)}), flush=True)
    checkpoint = torch.load(args.init, weights_only=True, map_location="cpu")
    model = SeqRanker(**checkpoint["cfg"])
    model.load_state_dict(checkpoint["state"])
    if model.pos_mlp is not None or model.pal is not None:
        raise ValueError("Pilot requires a serving model without position inputs")
    last_block = f"set_blocks.{len(model.set_blocks) - 1}."
    for name, value in model.named_parameters():
        value.requires_grad_(name.startswith((last_block, "head.")))
    production = ProductionHead(model.head, model.cfg["d"]).to(dev)
    model.to(dev)
    captured = {}

    def capture(_module, inputs):
        captured["hidden"] = inputs[0]

    hook = model.head.register_forward_pre_hook(capture)
    train = Split("artifacts/nn", "data/competition", "train", mmap=True)
    val = Split("artifacts/nn", "data/competition", "val")
    late = np.asarray(val.timestamp) >= np.quantile(val.timestamp, 0.7)
    early_feeds, late_feeds = np.flatnonzero(~late), np.flatnonzero(late)
    splits = np.load("artifacts/random_feeds/splits.npz")
    random_feeds = np.concatenate([splits["S1"], splits["S2"]])
    domain = np.load("artifacts/random_feeds/train_adv.npy", mmap_mode="r")
    candidates = np.flatnonzero(domain < 0.1)
    prod_feeds = np.sort(rng.choice(candidates, min(120000, len(candidates)), replace=False))
    max_hist = 256
    if args.smoke:
        random_feeds, prod_feeds = random_feeds[:32], prod_feeds[:32]
        early_feeds, late_feeds = early_feeds[:32], late_feeds[:32]
        args.steps, args.budget, max_hist = 6, 1000, 32
    sources = [repeating_batches(s, feeds, args.budget, args.workers, args.seed + i, max_hist, args.max_feeds)
               for i, (s, feeds) in enumerate([(train, prod_feeds), (train, random_feeds), (val, early_feeds)])]
    params = [v for v in model.parameters() if v.requires_grad] + list(production.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, fused=dev.type == "cuda")
    initial_scores = bounded_predict(model, val, late_feeds, args.eval_budget, args.workers, max_hist, args.max_feeds)
    np.save(args.output / "initial_late_scores.npy", initial_scores)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    initial_ndcg = evaluate(val, initial_scores, late_feeds)
    log = [{"step": 0, "ndcg": initial_ndcg}]
    started = time.time()
    model.train()
    production.train()
    for step in range(args.steps):
        # Every six steps: 3 production batches, 1 random-train, 2 early-val.
        source = 0 if step % 2 == 0 else (1 if step % 6 == 1 else 2)
        batch = to_device(next(sources[source]), dev)
        logits, pad = run_model(model, batch, with_pad=True)
        hidden = captured.pop("hidden")
        if source == 0 and args.mode == "dual":
            logits = production(hidden, batch["cpos"], pad, batch["m"])
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(logits, batch["y"], pad, 1.0, 0.02)
        if not (source == 0 and args.mode == "random-only"):
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            for group in optimizer.param_groups:
                group["lr"] = args.lr * 0.5 * (1 + math.cos(math.pi * step / args.steps))
            optimizer.step()
        if (step + 1) % 100 == 0:
            print(json.dumps({"step": step + 1, "loss": float(loss.detach()), "minutes": (time.time() - started) / 60}), flush=True)
    hook.remove()
    del batch, logits, hidden, loss, optimizer, sources
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    scores = bounded_predict(model, val, np.arange(len(val)) if not args.smoke else late_feeds,
                             args.eval_budget, args.workers, max_hist, args.max_feeds)
    final_ndcg = evaluate(val, scores, late_feeds)
    np.save(args.output / "val_scores.npy", scores)
    log.append({"step": args.steps, "ndcg": final_ndcg, "minutes": (time.time() - started) / 60})
    report = {"args": {k: str(v) for k, v in vars(args).items()}, "log": log,
              "late_delta": final_ndcg - initial_ndcg, "late_feeds": len(late_feeds),
              "val_scores_caveat": "Early val labels were used for training; evaluate late feeds only. Not OOF.",
              "selection": "fixed step count; no checkpoint selection on late val",
              "torch_version": torch.__version__, "source_sha256": source_sha256}
    (args.output / "log.json").write_text(json.dumps(report, indent=2) + "\n")
    torch.save({"cfg": model.cfg, "state": model.state_dict(), "step": args.steps, "ndcg": final_ndcg,
                "production_state": production.state_dict()}, args.output / "model.pt")
    if args.predict_test and not args.smoke:
        test = Split("artifacts/nn", "data/competition", "test")
        np.save(args.output / "test_scores.npy", bounded_predict(model, test, np.arange(len(test)), args.eval_budget,
                                                               args.workers, 256, args.max_feeds))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
