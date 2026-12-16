"""Blend stack runs (raw scores), report OOF NDCG, apply the later-feed override, write a validated submission.

usage: make_sub.py <out.parquet> <weight>:<stack run dir> ...
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

from avito import later_feed as L
from avito.metrics import ranking_metrics
from avito.submission import validate_submission

out, parts = sys.argv[1], [(float(a.split(":")[0]), a.split(":")[1]) for a in sys.argv[2:]]
K = ["feed_id", "item_id"]


def blend(name, col):
    base = None
    for w, run in parts:
        f = pl.read_parquet(f"{run}/{name}.parquet")
        if base is None:
            base = f.select([c for c in f.columns if c in (*K, "target")]).with_columns(s=pl.lit(0.0))
        assert (base["feed_id"] == f["feed_id"]).all() and (base["item_id"] == f["item_id"]).all()
        base = base.with_columns(s=pl.col("s") + w * f[col].cast(pl.Float64))
    return base


def with_hits(frame, split, later=()):
    d = L.load("artifacts/nn", split)
    mask, aligned = L.hits(d, later)
    flat = pl.DataFrame({"feed_id": np.repeat(np.load(f"artifacts/nn/{split}/feed_id.npy"), d["m"]), "item_id": d["item"], "hit": mask})
    flat = flat.group_by(K).agg(pl.col("hit").max()).with_columns(pl.col("feed_id").cast(frame["feed_id"].dtype), pl.col("item_id").cast(frame["item_id"].dtype))
    return frame.join(flat, on=K, how="left", maintain_order="left"), aligned


oof = blend("oof", "score")
sizes = oof.group_by("feed_id", maintain_order=True).len()["len"].to_numpy()
y = oof["target"].to_numpy()
print("OOF blend", round(ranking_metrics(y, oof["s"].to_numpy(), sizes)["ndcg"], 5))
o2, al = with_hits(oof, "val")
print("OOF + later-feed (val only,", al, "feeds)", round(ranking_metrics(y, o2["s"].to_numpy() + 1e6 * o2["hit"].to_numpy(), sizes)["ndcg"], 5))
t, al = with_hits(blend("test_raw", "raw"), "test")
assert t["hit"].null_count() == 0
sub = t.with_columns(
    score=(pl.col("s").rank("ordinal").over("feed_id") / pl.len().over("feed_id") + pl.col("hit").cast(pl.Float64)).cast(pl.Float32)
).select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), "score")
print("test later-feed feeds", al, "hits", int(t["hit"].sum()), validate_submission(sub, Path("data/competition/sample_submission.parquet")))
sub.write_parquet(out, compression="zstd")
print("written", out)
