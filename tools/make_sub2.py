"""Blend stack runs and raw network scores (per-feed z-scores), report OOF NDCG, apply later-feed, write a submission.

usage: make_sub2.py <out.parquet> <w>:<stack run dir> ... <w>:net:<runs/seq/NAME> ...
Network scores come from models trained on train only, so mixing them with stack OOF predictions leaks nothing.
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

from avito import later_feed as L
from avito.metrics import ranking_metrics
from avito.submission import validate_submission

out = sys.argv[1]
stacks, nets = [], []
for a in sys.argv[2:]:
    p = a.split(":")
    (nets if p[1] == "net" else stacks).append((float(p[0]), p[-1]))
K = ["feed_id", "item_id"]


def frame(split, name, col):
    base = pl.read_parquet(f"{stacks[0][1]}/{name}.parquet")
    base = base.select([c for c in base.columns if c in (*K, "target")])
    cols = []
    for i, (w, run) in enumerate(stacks):
        f = pl.read_parquet(f"{run}/{name}.parquet")
        assert (base["feed_id"] == f["feed_id"]).all() and (base["item_id"] == f["item_id"]).all()
        base = base.with_columns(f[col].cast(pl.Float64).alias(f"s{i}"))
        cols.append((w, f"s{i}"))
    d = L.load("artifacts/nn", split)
    flat = {"feed_id": np.repeat(np.load(f"artifacts/nn/{split}/feed_id.npy"), d["m"]), "item_id": d["item"]}
    for i, (w, run) in enumerate(nets):
        flat[f"n{i}"] = np.load(f"{run}/{split}_scores.npy").astype(np.float64)
        cols.append((w, f"n{i}"))
    flat = pl.DataFrame(flat).group_by(K).agg(pl.all().mean())
    flat = flat.with_columns(pl.col("feed_id").cast(base["feed_id"].dtype), pl.col("item_id").cast(base["item_id"].dtype))
    base = base.join(flat, on=K, how="left", maintain_order="left")
    z = lambda c: (pl.col(c) - pl.col(c).mean().over("feed_id")) / (pl.col(c).std().over("feed_id").fill_null(0.0) + 1e-9)  # noqa: E731
    base = base.with_columns(s=sum(w * z(c) for w, c in cols))
    assert base["s"].null_count() == 0
    return base.select([c for c in base.columns if c in (*K, "target", "s")])


def with_hits(fr, split, later=()):
    d = L.load("artifacts/nn", split)
    mask, aligned = L.hits(d, later)
    flat = pl.DataFrame({"feed_id": np.repeat(np.load(f"artifacts/nn/{split}/feed_id.npy"), d["m"]), "item_id": d["item"], "hit": mask})
    flat = flat.group_by(K).agg(pl.col("hit").max()).with_columns(pl.col("feed_id").cast(fr["feed_id"].dtype), pl.col("item_id").cast(fr["item_id"].dtype))
    return fr.join(flat, on=K, how="left", maintain_order="left"), aligned


oof = frame("val", "oof", "score")
sizes = oof.group_by("feed_id", maintain_order=True).len()["len"].to_numpy()
y = oof["target"].to_numpy()
print("OOF blend", round(ranking_metrics(y, oof["s"].to_numpy(), sizes)["ndcg"], 5))
o2, al = with_hits(oof, "val")
print("OOF + later-feed (val only,", al, "feeds)", round(ranking_metrics(y, o2["s"].to_numpy() + 1e6 * o2["hit"].to_numpy(), sizes)["ndcg"], 5))
t, al = with_hits(frame("test", "test_raw", "raw"), "test")
assert t["hit"].null_count() == 0
sub = t.with_columns(
    score=(pl.col("s").rank("ordinal").over("feed_id") / pl.len().over("feed_id") + pl.col("hit").cast(pl.Float64)).cast(pl.Float32)
).select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), "score")
print("test later-feed feeds", al, "hits", int(t["hit"].sum()), validate_submission(sub, Path("data/competition/sample_submission.parquet")))
sub.write_parquet(out, compression="zstd")
print("written", out)
