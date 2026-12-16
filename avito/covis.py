"""Item-item co-visitation from all users' histories, restricted to val/test candidate items."""

import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

D = "data/competition/"
OUT = Path("artifacts/covis")
WINDOW = 5


def histories():
    """One history per known user (the latest feed); val users are dropped from test to keep val CV honest."""
    frames = []
    for split in ("train", "val", "test"):
        f = pl.scan_parquet(D + f"{split}/impressions/*.parquet").select(
            "feed_id", "user_id", "timestamp", "history__item_id", "history__event_type"
        ).collect()
        frames.append(f.with_columns(split=pl.lit(split)))
        print(split, f.height, flush=True)
    val_users = frames[1].filter(pl.col("user_id") != 0)["user_id"].unique()
    frames[2] = frames[2].filter(~pl.col("user_id").is_in(val_users.implode()))
    allf = pl.concat(frames)
    known = allf.filter(pl.col("user_id") != 0)
    # val/test feeds keep their own history; a train user keeps only the latest train history
    tr = known.filter(pl.col("split") == "train").sort("timestamp").group_by("user_id", maintain_order=True).last()
    rest = known.filter(pl.col("split") != "train").sort("timestamp").group_by("user_id", maintain_order=True).first()
    # a train user who reappears in val/test: the later history supersedes the overlapping part; keep both, accept overlap
    return pl.concat([tr.select(allf.columns), rest.select(allf.columns), allf.filter(pl.col("user_id") == 0)])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    h = histories()
    lens = h["history__item_id"].list.len().to_numpy()
    items = h["history__item_id"].explode(empty_as_null=False).to_numpy()
    types = h["history__event_type"].explode(empty_as_null=False).to_numpy()
    row = np.repeat(np.arange(len(lens), dtype=np.int32), lens)
    del h
    print("events", len(items), time.time() - started, flush=True)
    cands = np.unique(np.concatenate([np.load(f"artifacts/nn/{s}/item_id.npy") for s in ("val", "test")]))
    is_cand = np.zeros(int(max(items.max(), cands.max())) + 1, bool)
    is_cand[cands] = True
    # popularity over de-duplicated histories
    pop = pl.DataFrame({"item_id": items, "t": types}).filter(pl.Series(is_cand[items])).group_by("item_id").agg(
        pl.len().alias("pop_n"), (pl.col("t") == 1).sum().alias("pop_t1"), (pl.col("t") > 1).sum().alias("pop_tx")
    )
    pop.write_parquet(OUT / "pop.parquet")
    parts = []
    for k in range(1, WINDOW + 1):
        same = row[k:] == row[:-k]
        newer, older = items[:-k], items[k:]  # history is newest-first
        for cand, ctx, direction in ((newer, older, 0), (older, newer, 1)):
            keep = same & is_cand[cand] & (cand != ctx)
            parts.append(
                pl.DataFrame({"c": cand[keep], "a": ctx[keep]}).group_by("c", "a").agg(pl.len().alias("n")).with_columns(
                    k=pl.lit(k, pl.Int8), d=pl.lit(direction, pl.Int8)
                )
            )
            print(k, direction, parts[-1].height, time.time() - started, flush=True)
    t = pl.concat(parts)
    # c: candidate, a: context item. fwd = candidate visited AFTER the context item (the predictive direction).
    t = t.group_by("c", "a").agg(
        (pl.col("n") * (pl.col("d") == 0)).sum().alias("fwd"),
        (pl.col("n") * (pl.col("d") == 1)).sum().alias("bwd"),
        (pl.col("n") * (pl.col("d") == 0) / pl.col("k")).sum().alias("fwd_w"),
        (pl.col("n") * (pl.col("k") == 1) * (pl.col("d") == 0)).sum().alias("next"),
    )
    t.write_parquet(OUT / "pairs.parquet")
    print("pairs", t.height, time.time() - started, flush=True)


if __name__ == "__main__":
    sys.exit(main())
