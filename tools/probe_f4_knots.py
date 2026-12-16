import numpy as np
import polars as pl

df = pl.read_parquet("/tmp/f4_rows.parquet")
d = df.sort(["item_id", "timestamp"]).with_columns(
    pl.col("timestamp").diff().over("item_id").alias("dts"),
    pl.col("f4").diff().over("item_id").alias("df4"),
    pl.col("f4").shift(1).over("item_id").alias("f4p"),
)
d = d.filter((pl.col("dts") > 1800) & (pl.col("dts") < 3 * 86400))
for K in (63, 64):
    e = d.with_columns((pl.col("f4") * K).floor().alias("s"), (pl.col("f4p") * K).floor().alias("sp"),
                       ((pl.col("f4") * K) % 1.0).alias("frac"))
    e = e.filter(pl.col("s") == pl.col("sp")).with_columns((pl.col("df4") / pl.col("dts") * 3600).alias("slope"))
    e = e.with_columns((pl.col("frac") * 4).floor().alias("q"))
    g = e.group_by(["s", "q"]).agg(pl.col("slope").median()).pivot(on="q", index="s", values="slope").sort("s")
    print(K)
    with pl.Config(tbl_rows=70):
        print(g)
