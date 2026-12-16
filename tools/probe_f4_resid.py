import numpy as np
import polars as pl

df = pl.read_parquet("/tmp/f4_rows.parquet")
df = df.with_columns((pl.col("f4") * 64).floor().cast(pl.Int32).alias("s"))
d = df.sort(["item_id", "timestamp"]).with_columns(
    pl.col("timestamp").diff().over("item_id").alias("dts"),
    pl.col("f4").diff().over("item_id").alias("df4"),
    pl.col("s").shift(1).over("item_id").alias("sp"),
)
e = d.filter((pl.col("dts") > 6 * 3600) & (pl.col("s") == pl.col("sp")))
e = e.with_columns((pl.col("df4").cast(pl.Float64) / pl.col("dts")).alias("slope"))
beta = e.group_by("s").agg(pl.col("slope").median().alias("beta"), pl.len().alias("n")).sort("s")
print(beta.with_columns((1 / 64 / pl.col("beta") / 3600).alias("width_h")))
beta.write_parquet("/tmp/f4_beta.parquet")

x = df.join(beta.select("s", "beta"), on="s").filter((pl.col("s") >= 1) & (pl.col("s") <= 62))
x = x.with_columns(((pl.col("f4").cast(pl.Float64) - pl.col("s") / 64) / pl.col("beta") - pl.col("timestamp")).alias("r"))
x = x.with_columns((pl.col("r") - pl.col("r").median().over(["item_id", "s"])).alias("rd"),
                   pl.len().over(["item_id", "s"]).alias("cnt"))
x = x.filter(pl.col("cnt") >= 3)
print("rows with >=3 obs", x.height)
q = x.select([pl.col("rd").abs().quantile(q).alias(f"q{q}") for q in (0.25, 0.5, 0.75, 0.9, 0.99)])
print("abs residual seconds quantiles", q)
for lo, hi in ((1, 20), (20, 40), (40, 62)):
    xs = x.filter((pl.col("s") >= lo) & (pl.col("s") < hi))
    print(lo, hi, xs.select([pl.col("rd").abs().quantile(q).alias(f"q{q}") for q in (0.5, 0.9)]),
          "corr(rd,pos)", np.corrcoef(xs["rd"].to_numpy(), xs["pos"].to_numpy().astype(float))[0, 1])
x.select("feed_id", "item_id", "pos", "target", "s", "rd", "timestamp").write_parquet("/tmp/f4_resid.parquet")
