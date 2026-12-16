import glob

import numpy as np
import polars as pl

files = sorted(glob.glob("data/competition/train/impressions/*.parquet"))[:48]
df = pl.concat([pl.read_parquet(f, columns=["feed_id", "timestamp", "item_id", "f5", "target"]) for f in files])
df = df.explode(["item_id", "f5", "target"])
df.write_parquet("/tmp/f5_rows.parquet")
d = df.sort(["item_id", "timestamp"]).with_columns(
    pl.col("timestamp").diff().over("item_id").alias("dts"),
    pl.col("f5").diff().over("item_id").alias("df5"),
    pl.col("f5").shift(1).over("item_id").alias("f5p"),
    pl.col("timestamp").shift(1).over("item_id").alias("tsp"),
)
d = d.filter(pl.col("dts").is_not_null())
# fraction unchanged by time gap
for lo, hi in ((0, 60), (60, 300), (300, 900), (900, 1800), (1800, 3600), (3600, 7200), (7200, 86400)):
    s = d.filter((pl.col("dts") >= lo) & (pl.col("dts") < hi))
    print(lo, hi, s.height, "same", (s["df5"] == 0).mean(), "up", (s["df5"] > 0).mean(), "down", (s["df5"] < 0).mean())
# are changes aligned to clock (e.g. hourly batches)? For pairs with change and short gap, look at minute-of-hour of the interval
s = d.filter((pl.col("dts") < 600) & (pl.col("df5") != 0))
mins_p = (s["tsp"].to_numpy() % 3600) / 60
mins = (s["timestamp"].to_numpy() % 3600) / 60
# check whether interval [tsp, ts] contains a specific minute boundary more often
cnt = np.zeros(60)
for m in range(60):
    a = mins_p
    b = mins
    contains = np.where(b >= a, (m >= a) & (m < b), (m >= a) | (m < b))
    cnt[m] = contains.mean()
print("frac of short changed intervals containing minute m:", np.round(cnt, 3))
s0 = d.filter((pl.col("dts") < 600) & (pl.col("df5") == 0))
cnt0 = np.zeros(60)
for m in range(60):
    a = (s0["tsp"].to_numpy() % 3600) / 60
    b = (s0["timestamp"].to_numpy() % 3600) / 60
    contains = np.where(b >= a, (m >= a) & (m < b), (m >= a) | (m < b))
    cnt0[m] = contains.mean()
print("unchanged:", np.round(cnt0, 3))
