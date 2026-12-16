"""Describe temporal/candidate-size shifts and standardize validation to Public features."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avito.metrics import ndcg_by_group
from avito.train import group_sizes


def feed_table(split):
    return (
        pl.scan_parquet(sorted((Path("data/competition") / split / "impressions").glob("*.parquet")))
        .select(
            "feed_id",
            "timestamp",
            "user_id",
            pl.col("item_id").list.len().alias("size"),
            pl.col("history__item_id").list.len().alias("history_size"),
            pl.col("category_id").list.n_unique().alias("categories"),
            *([pl.col("target").list.sum().alias("positives")] if split == "val" else []),
        )
        .collect()
    )


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--baseline", type=Path, default=Path("runs/strong-baseline/oof_predictions.parquet"))
args = parser.parse_args()
val, test = feed_table("val"), feed_table("test")
times, counts = np.unique(test["timestamp"].to_numpy(), return_counts=True)
index = np.argmin(np.abs(np.cumsum(counts) - 0.3 * len(test)))
public = test.filter(pl.col("timestamp") <= int(times[index]))
private = test.filter(pl.col("timestamp") > int(times[index]))
pred = pl.read_parquet(args.baseline).sort(["feed_id", "item_id"])
sizes = group_sizes(pred)
starts = np.r_[0, np.cumsum(sizes)[:-1]]
values = ndcg_by_group(pred["target"].to_numpy(), pred["score"].to_numpy(), sizes)["ndcg"]
val = val.join(
    pl.DataFrame({"feed_id": pred["feed_id"].to_numpy()[starts], "ndcg": values}),
    on="feed_id",
    validate="1:1",
)
bins = np.array([0, 10, 20, 40, 60, 80, 100, 150, 200, 301])


def summary(frame):
    return {
        "feeds": len(frame),
        "size_mean": frame["size"].mean(),
        "size_quantiles": np.quantile(frame["size"].to_numpy(), [0.1, 0.5, 0.9]).tolist(),
        "history_mean": frame["history_size"].mean(),
        "unknown_user_fraction": float((frame["user_id"] == 0).mean()),
        "single_category_fraction": float((frame["categories"] == 1).mean()),
    }


report = {
    "val": summary(val),
    "public_approx": summary(public),
    "private_approx": summary(private),
    "public_cutoff": int(times[index]),
    "size_bins": [],
}
transfer = 0.0
random_transfer = 0.0
feed_weights = []
discounts = 1 / np.log2(np.arange(302) + 2.0)
cum = np.r_[0, np.cumsum(discounts)]
for lo, hi in zip(bins[:-1], bins[1:]):
    a = val.filter((pl.col("size") > lo) & (pl.col("size") <= hi))
    b = public.filter((pl.col("size") > lo) & (pl.col("size") <= hi))
    if not len(a):
        continue
    n = a["size"].to_numpy()
    p = a["positives"].to_numpy()
    factor = np.mean(p / cum[p])
    random = float(np.mean(p / n * cum[n] / cum[p]))
    transfer += len(b) / len(public) * a["ndcg"].mean()
    feed_weights.append(
        a.select("feed_id").with_columns(pl.lit((len(b) / len(public)) / (len(a) / len(val))).alias("weight"))
    )
    if len(b):
        random_transfer += (
            len(b) / len(public) * np.mean(cum[b["size"].to_numpy()] / b["size"].to_numpy()) * factor
        )
    report["size_bins"].append(
        {
            "min_exclusive": int(lo),
            "max": int(hi),
            "val_feeds": len(a),
            "public_feeds": len(b),
            "val_ndcg": a["ndcg"].mean(),
            "random_ndcg": random,
        }
    )
report["val_ndcg_reweighted_to_public_sizes"] = transfer
report["public_random_estimate_using_val_positive_counts"] = float(random_transfer)
report["assumption"] = (
    "Public approximation uses timestamp first 30%; positive-count distribution transferred within size bins."
)
Path("docs/shift_audit.json").write_text(json.dumps(report, indent=2) + "\n")
pl.concat(feed_weights).sort("feed_id").write_parquet("artifacts/public_size_val_weights.parquet")
print(json.dumps(report, indent=2))
