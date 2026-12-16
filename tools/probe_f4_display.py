"""Probe: is f4 (item age) computed at display time rather than feed time?

If yes, the per-row residual of implied age vs. feed timestamp reveals display order.
Step 1: load train rows, estimate local slope d f4 / d ts per f4 bin from consecutive
observations of the same item.
"""
import glob
import sys

import numpy as np
import polars as pl

N = int(sys.argv[1]) if len(sys.argv) > 1 else 48
files = sorted(glob.glob("data/competition/train/impressions/*.parquet"))[:N]
cols = ["feed_id", "timestamp", "item_id", "f4", "pos", "target"]
df = pl.concat([pl.read_parquet(f, columns=cols) for f in files])
df = df.explode(["item_id", "f4", "pos", "target"])
print("rows", df.height, flush=True)
df.write_parquet("/tmp/f4_rows.parquet")

d = df.sort(["item_id", "timestamp"]).with_columns(
    pl.col("timestamp").diff().over("item_id").alias("dts"),
    pl.col("f4").diff().over("item_id").alias("df4"),
    pl.col("f4").shift(1).over("item_id").alias("f4p"),
)
d = d.filter(pl.col("dts") > 600)
d = d.filter((pl.col("dts") < 6 * 3600))
d = d.with_columns((pl.col("df4") / pl.col("dts") * 3600).alias("slope"))
d = d.with_columns(((pl.col("f4") + pl.col("f4p")) / 2 * 1000).floor().alias("b"))
g = d.group_by("b").agg(pl.col("slope").median().alias("med"), pl.len().alias("n")).sort("b")
pl.Config.set_tbl_rows(1100)
print(g.with_columns((1 / pl.col("med") / 63).alias("w_h_if63")))
