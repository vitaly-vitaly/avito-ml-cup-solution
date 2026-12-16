"""Small, fixed-budget next-event history pretraining and matched controls.

Histories are newest first. Each target is predicted only from strictly older
events; the current feed's labels never enter the self-supervised phase.
Only early val labels enter the common adaptation phase. Late val is evaluated
at its fixed endpoint, and is not used to choose a checkpoint.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from avito.dual_head_pilot import bounded_predict, repeating_batches
from avito.seqrank import N_SRC, N_TYPE, SeqRanker, Split, evaluate, loss_fn, run_model, to_device

HISTORY_PREFIXES = ("hist_blocks.", "htype.", "hsrc.", "hpos.")


def transition_indices(items, target_rank, context_length):
    """Predict the earliest event of the next item burst from strictly older runs."""
    distinct = np.flatnonzero(np.r_[True, items[1:] != items[:-1]])
    if target_rank < 0 or target_rank + 2 >= len(distinct):
        raise ValueError("Target needs at least two older distinct events")
    target = distinct[target_rank + 1] - 1
    return target, distinct[target_rank + 1:target_rank + 1 + context_length]


class HistorySampler:
    def __init__(self, split, items, seed, batch_size=32, context_length=64):
        self.split, self.items = split, items
        self.rng = np.random.default_rng(seed)
        self.feeds = np.flatnonzero(split.h >= 4)
        self.batch_size, self.context_length = batch_size, context_length
        self.seen = set()

    def batch(self):
        split, length, rows = self.split, self.context_length, []
        for _ in range(self.batch_size * 500):
            feed = int(self.rng.choice(self.feeds))
            lo = int(split.ho[feed])
            ids = self.items[lo:lo + min(int(split.h[feed]), 256)]
            distinct = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
            if len(distinct) < 4:
                continue
            rank = int(self.rng.integers(min(len(distinct) - 2, 32)))
            target, older = transition_indices(ids, rank, length)
            target += lo
            older = older + lo
            target_index = int(split.heidx[target])
            if target_index < 0:
                continue
            signature = np.r_[self.items[target], self.items[older[:12]]].astype(np.int32).tobytes()
            signature = hashlib.blake2b(signature, digest_size=16).digest()
            if signature in self.seen:
                continue
            self.seen.add(signature)
            rows.append((target, older, target_index))
            if len(rows) == self.batch_size:
                break
        if len(rows) != self.batch_size:
            raise RuntimeError("Unable to sample enough distinct history transitions")
        batch = {"he": np.zeros((len(rows), length, 128), np.int8),
                 "hcat": np.zeros((len(rows), length), np.int64),
                 "htype": np.zeros((len(rows), length), np.int64),
                 "hsrc": np.zeros((len(rows), length), np.int64),
                 "hmiss": np.zeros((len(rows), length), np.float32),
                 "h": np.empty(len(rows), np.int64), "target_emb": np.empty((len(rows), 128), np.int8),
                 "target_item": np.empty(len(rows), np.int64), "target_type": np.empty(len(rows), np.int64),
                 "target_source": np.empty(len(rows), np.int64)}
        for i, (target, older, target_index) in enumerate(rows):
            idx = np.asarray(split.heidx[older])
            n = len(older)
            batch["h"][i] = n
            emb = np.array(split.emb[np.maximum(idx, 0)], copy=True)
            emb[idx < 0] = 0
            batch["he"][i, :n] = emb
            batch["hmiss"][i, :n] = idx < 0
            for key in ("hcat", "htype", "hsrc"):
                batch[key][i, :n] = getattr(split, key)[older]
            batch["target_emb"][i] = split.emb[target_index]
            batch["target_item"][i] = self.items[target]
            batch["target_type"][i] = split.htype[target]
            batch["target_source"][i] = split.hsrc[target]
        return {k: torch.from_numpy(v) for k, v in batch.items()}


def encode_history(model, batch):
    he = F.normalize(batch["he"].float(), dim=-1)
    length = he.shape[1]
    pad = torch.arange(length, device=he.device)[None] >= batch["h"][:, None]
    hidden = (model.item(he) + model.hcat(batch["hcat"]) + model.htype(batch["htype"])
              + model.hsrc(batch["hsrc"]) + model.hpos(torch.arange(length, device=he.device))[None]
              + batch["hmiss"][..., None] * model.hmiss)
    for block in model.hist_blocks:
        hidden = block(hidden, pad)
    return hidden[:, 0]


def contrastive_loss(prediction, target, item_ids):
    prediction, target = F.normalize(prediction.float(), dim=-1), F.normalize(target.float(), dim=-1)
    logits = prediction @ target.T / 0.07
    diagonal = torch.eye(len(target), dtype=torch.bool, device=target.device)
    duplicate = ((item_ids[:, None] == item_ids[None]) | (target @ target.T > 0.999)) & ~diagonal
    return F.cross_entropy(logits.masked_fill(duplicate, -1e4), torch.arange(len(target), device=target.device))


class NextEventHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128))
        self.kind = nn.Linear(width, N_TYPE)
        self.source = nn.Linear(width, N_SRC)

    def forward(self, hidden, batch):
        return (contrastive_loss(self.project(hidden), batch["target_emb"], batch["target_item"])
                + 0.1 * F.cross_entropy(self.kind(hidden).float(), batch["target_type"])
                + 0.1 * F.cross_entropy(self.source(hidden).float(), batch["target_source"]))


def adapt_parameters(model, serving=False):
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(HISTORY_PREFIXES) or (serving and name.startswith("head.")))
    return [p for p in model.parameters() if p.requires_grad]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--mode", choices=["none", "next-event", "supervised"], required=True)
    p.add_argument("--warmup-steps", type=int, default=2000)
    p.add_argument("--adapt-steps", type=int, default=1200)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--context-length", type=int, default=64)
    p.add_argument("--budget", type=int, default=700)
    p.add_argument("--max-feeds", type=int, default=8)
    p.add_argument("--cuda-fraction", type=float, default=0.015)
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=83)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if min(args.warmup_steps, args.adapt_steps, args.batch_size, args.max_feeds) < 1:
        p.error("Positive steps/batches required")
    if not 2 <= args.context_length <= 256:
        p.error("Context length must be 2..256")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    if dev.type == "cuda":
        dev = torch.device("cuda", torch.cuda.current_device() if dev.index is None else dev.index)
        free, total = torch.cuda.mem_get_info(dev)
        if free < 1024 ** 3:
            raise RuntimeError("Less than 1 GiB GPU headroom")
        torch.cuda.set_per_process_memory_fraction(args.cuda_fraction, dev)
        print(json.dumps({"free_mib": free // 1024 ** 2, "allocator_cap_mib": int(total * args.cuda_fraction / 1024 ** 2)}), flush=True)
    ck = torch.load(args.init, weights_only=True, map_location="cpu")
    model = SeqRanker(**ck["cfg"])
    model.load_state_dict(ck["state"])
    if not model.hist_blocks or model.pos_mlp is not None or model.pal is not None:
        raise ValueError("Requires an existing history encoder and no serving position inputs")
    model.to(dev)
    train, val = Split("artifacts/nn", "data/competition", "train", mmap=True), Split("artifacts/nn", "data/competition", "val")
    late = np.asarray(val.timestamp) >= np.quantile(val.timestamp, 0.7)
    early, heldout = np.flatnonzero(~late), np.flatnonzero(late)
    split = np.load("artifacts/random_feeds/splits.npz")
    random_feeds = np.r_[split["S1"], split["S2"]]
    random_feeds = random_feeds[train.m[random_feeds] <= 256]
    early = early[val.m[early] <= 256]
    rank_max_hist = 128
    if args.smoke:
        # Keep production batch/context dimensions so this also checks memory.
        args.warmup_steps, args.adapt_steps = 8, 6
        random_feeds, early, heldout = random_feeds[:16], early[:16], heldout[:16]
    initial = bounded_predict(model, val, heldout, args.budget, args.workers, 256, args.max_feeds)
    np.save(args.output / "initial_late_scores.npy", initial)
    initial_ndcg = evaluate(val, initial, heldout)
    started, log = time.time(), []
    core = adapt_parameters(model)
    model.train()
    if args.mode == "next-event":
        head = NextEventHead(model.cfg["d"]).to(dev)
        params = core + list(head.parameters())
        optimizer = torch.optim.AdamW([{"params": core, "lr": args.lr},
                                      {"params": head.parameters(), "lr": args.lr * 10}], weight_decay=0.0)
        sampler = HistorySampler(train, np.load("artifacts/nn/train/history__item_id.npy", mmap_mode="r"),
                                 args.seed, args.batch_size, args.context_length)
        for step in range(args.warmup_steps):
            batch = to_device(sampler.batch(), dev)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss = head(encode_history(model, batch), batch)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            if (step + 1) % 100 == 0:
                row = {"phase": "next-event", "step": step + 1, "loss": float(loss.detach()), "unique_transitions": len(sampler.seen)}
                log.append(row)
                print(json.dumps(row), flush=True)
        del optimizer, params, head, sampler, batch, loss
    elif args.mode == "supervised":
        domain = np.load("artifacts/random_feeds/train_adv.npy", mmap_mode="r")
        pool = np.flatnonzero((domain < 0.1) & (train.m <= 256))
        feeds = np.random.default_rng(args.seed).choice(pool, min(120000, len(pool)), replace=False)
        source = repeating_batches(train, feeds, args.budget, args.workers, args.seed, rank_max_hist, args.max_feeds)
        optimizer = torch.optim.AdamW(core, lr=args.lr, weight_decay=0.0)
        for step in range(args.warmup_steps):
            batch = to_device(next(source), dev)
            optimizer.zero_grad(set_to_none=True)
            logits, pad = run_model(model, batch, with_pad=True)
            loss = loss_fn(logits, batch["y"], pad, 1.0, 0.02)
            loss.backward()
            nn.utils.clip_grad_norm_(core, 1.0)
            optimizer.step()
            if (step + 1) % 100 == 0:
                row = {"phase": "supervised", "step": step + 1, "loss": float(loss.detach())}
                log.append(row)
                print(json.dumps(row), flush=True)
        del optimizer, source, batch, logits, pad, loss
    for parameter in model.parameters():
        parameter.grad = None
    model.pos_out = None
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    # Reset both data and dropout randomness for the identical common adaptation.
    torch.manual_seed(args.seed + 1000)
    params = adapt_parameters(model, serving=True)
    sources = [repeating_batches(s, f, args.budget, args.workers, args.seed + 2000 + i, rank_max_hist, args.max_feeds)
               for i, (s, f) in enumerate([(train, random_feeds), (val, early)])]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    model.train()
    for step in range(args.adapt_steps):
        batch = to_device(next(sources[step % 2]), dev)
        optimizer.zero_grad(set_to_none=True)
        logits, pad = run_model(model, batch, with_pad=True)
        loss = loss_fn(logits, batch["y"], pad, 1.0, 0.02)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        for group in optimizer.param_groups:
            group["lr"] = args.lr * 0.5 * (1 + math.cos(math.pi * step / args.adapt_steps))
        optimizer.step()
        if (step + 1) % 100 == 0:
            row = {"phase": "adapt", "step": step + 1, "loss": float(loss.detach())}
            log.append(row)
            print(json.dumps(row), flush=True)
    del optimizer, sources, batch, logits, pad, loss
    for parameter in model.parameters():
        parameter.grad = None
    model.pos_out = None
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    scores = bounded_predict(model, val, heldout if args.smoke else np.arange(len(val)),
                             args.budget, args.workers, 256, args.max_feeds)
    final_ndcg = evaluate(val, scores, heldout)
    np.save(args.output / "val_scores.npy", scores)
    report = {"args": {k: str(v) for k, v in vars(args).items()}, "initial_late_ndcg": initial_ndcg,
              "final_late_ndcg": final_ndcg, "late_delta": final_ndcg - initial_ndcg,
              "late_feeds": len(heldout), "minutes": (time.time() - started) / 60, "log": log,
              "selection": "fixed endpoint; no late-val checkpoint selection",
              "caveat": "Early val is in-sample. Initialization previously selected on full val. Do not use all val_scores as OOF.",
              "torch_version": torch.__version__, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "init_sha256": hashlib.sha256(args.init.read_bytes()).hexdigest()}
    if dev.type == "cuda":
        report["cuda_peak_allocated_mib"] = torch.cuda.max_memory_allocated(dev) / 1024 ** 2
    torch.save({"cfg": model.cfg, "state": model.state_dict(), "ndcg": final_ndcg}, args.output / "model.pt")
    (args.output / "log.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
