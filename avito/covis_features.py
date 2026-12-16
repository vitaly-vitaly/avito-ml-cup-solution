"""Per-candidate co-visitation features against the feed's own history."""

import sys
import time

import numpy as np
import polars as pl

R = "artifacts/nn/"


def build(split, pairs, pop):
    d = R + split + "/"
    m, h = np.load(d + "m.npy"), np.load(d + "h.npy")
    feed = np.arange(len(m), dtype=np.int32)
    co, ho = np.r_[0, np.cumsum(m)[:-1]], np.r_[0, np.cumsum(h)[:-1]]
    cand = pl.DataFrame({"feed": np.repeat(feed, m), "c": np.load(d + "item_id.npy"),
                         "row": np.arange(m.sum(), dtype=np.int32)})  # fmt: skip
    hist = pl.DataFrame({"feed": np.repeat(feed, h), "a": np.load(d + "history__item_id.npy"),
                         "j": (np.arange(h.sum()) - np.repeat(ho, h)).astype(np.int32),
                         "t": np.load(d + "history__event_type.npy")})  # fmt: skip
    # each distinct history item once: most recent position, number of events
    hist = hist.group_by("feed", "a").agg(pl.col("j").min(), pl.len().alias("rep"), (pl.col("t") > 1).sum().alias("strong"))
    apop = pop.select(pl.col("item_id").alias("a"), pl.col("ctx_n"))
    j = (
        cand.lazy().join(pairs.lazy(), on="c").join(hist.lazy(), on=["feed", "a"]).join(apop.lazy(), on="a", how="left")
        .with_columns(
            rec=1.0 / (1.0 + pl.col("j") / 8.0),
            lift=pl.col("fwd") / (pl.col("ctx_n").fill_null(1) + 5.0),
            both=pl.col("fwd") + pl.col("bwd"),
        )
        .group_by("row").agg(
            cv_cnt=pl.len(),
            cv_fwd=pl.col("fwd").sum(), cv_bwd=pl.col("bwd").sum(), cv_fwdw=pl.col("fwd_w").sum(), cv_next=pl.col("next").sum(),
            cv_fwd_rec=(pl.col("fwd") * pl.col("rec")).sum(), cv_both_rec=(pl.col("both") * pl.col("rec")).sum(),
            cv_lift=pl.col("lift").sum(), cv_lift_rec=(pl.col("lift") * pl.col("rec")).sum(), cv_lift_max=pl.col("lift").max(),
            cv_max=pl.col("both").max(), cv_minj=pl.col("j").min(),
            cv_fwd8=(pl.col("fwd") * (pl.col("j") < 8)).sum(), cv_fwd32=(pl.col("fwd") * (pl.col("j") < 32)).sum(),
            cv_strong=(pl.col("both") * (pl.col("strong") > 0)).sum(), cv_rep=(pl.col("both") * pl.col("rep")).sum(),
            cv_log=(pl.col("both").log1p() * pl.col("rec")).sum(),
        ).collect()
    )  # fmt: skip
    out = cand.join(j, on="row", how="left").join(
        pop.select(pl.col("item_id").alias("c"), "pop_n", "pop_t1", "pop_tx"), on="c", how="left"
    ).sort("row")
    feats = [c for c in out.columns if c.startswith(("cv_", "pop_"))]
    out = out.with_columns([pl.col(c).fill_null(-1 if c == "cv_minj" else 0).cast(pl.Float32) for c in feats])
    out = out.with_columns(cv_minj=pl.when(pl.col("cv_minj") < 0).then(300).otherwise(pl.col("cv_minj")).cast(pl.Float32))
    # feed-relative versions
    rel = ["cv_fwd_rec", "cv_lift_rec", "cv_both_rec", "cv_log", "pop_n"]
    out = out.with_columns(
        [(pl.col(c) / (pl.col(c).sum().over("feed") + 1e-6)).alias(c + "_share") for c in rel]
        + [(pl.col(c).rank(descending=True).over("feed") / pl.len().over("feed")).cast(pl.Float32).alias(c + "_rk") for c in rel]
    )
    return out.drop("feed", "c")


def main():
    started = time.time()
    pairs = pl.read_parquet("artifacts/covis/pairs.parquet")
    pop = pl.read_parquet("artifacts/covis/pop.parquet")
    ctx = pairs.group_by("a").agg(pl.col("bwd").sum().alias("ctx_n")).rename({"a": "item_id"})
    pop = pop.join(ctx, on="item_id", how="full", coalesce=True).fill_null(0)
    for split in sys.argv[1:]:
        out = build(split, pairs, pop)
        out.write_parquet(f"artifacts/covis/{split}.parquet")
        print(split, out.shape, time.time() - started, flush=True)


if __name__ == "__main__":
    main()
