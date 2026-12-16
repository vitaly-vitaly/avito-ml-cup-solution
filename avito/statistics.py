"""Strictly past-only item and user-category target statistics from the FULL train."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import polars as pl


def accumulate(array, stages, ids, mask=None):
    if mask is not None:
        stages, ids = stages[mask], ids[mask]
    keys = stages.astype(np.int64) * array.shape[1] + ids.astype(np.int64)
    unique, counts = np.unique(keys, return_counts=True)
    flat = array.reshape(-1)
    flat[unique] += counts.astype(np.uint32)


def build(data, output):
    if (output / "metadata.json").exists():
        return json.loads((output / "metadata.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    paths = sorted((data / "train/impressions").glob("*.parquet"))
    profile = (
        pl.scan_parquet(paths)
        .select(
            pl.col("item_id").list.max().max().alias("max_item"),
            pl.col("user_id").max().alias("max_user"),
            pl.col("timestamp").min().alias("start"),
            pl.col("timestamp").max().alias("end"),
        )
        .collect()
        .row(0, named=True)
    )
    cutoffs = [int(profile["start"] + 5 * 86400), int(profile["start"] + 10 * 86400)]
    dimensions = {
        "item": profile["max_item"] + 1,
        "user": profile["max_user"] + 1,
        "user_category": (profile["max_user"] + 1) * 54,
    }
    arrays = {}
    for name, size in dimensions.items():
        for suffix in ["count", "positive"]:
            arrays[f"{name}_{suffix}"] = np.lib.format.open_memmap(
                output / f"{name}_{suffix}.npy", mode="w+", dtype=np.uint32, shape=(4, size)
            )
    started = time.monotonic()
    rows = 0
    positives = 0
    for i, path in enumerate(paths, 1):
        frame = pl.read_parquet(
            path, columns=["timestamp", "user_id", "item_id", "category_id", "target"]
        ).explode("item_id", "category_id", "target", empty_as_null=False)
        stage = np.searchsorted(cutoffs, frame["timestamp"].to_numpy(), side="right") + 1
        item = frame["item_id"].to_numpy()
        user = frame["user_id"].to_numpy()
        category = frame["category_id"].to_numpy()
        positive = frame["target"].to_numpy() == 1
        uc = user.astype(np.int64) * 54 + category
        accumulate(arrays["item_count"], stage, item, item > 0)
        accumulate(arrays["item_positive"], stage, item, positive & (item > 0))
        accumulate(arrays["user_count"], stage, user, user > 0)
        accumulate(arrays["user_positive"], stage, user, positive & (user > 0))
        accumulate(arrays["user_category_count"], stage, uc, user > 0)
        accumulate(arrays["user_category_positive"], stage, uc, positive & (user > 0))
        rows += len(frame)
        positives += positive.sum()
        if i % 32 == 0:
            print(
                f"Statistics: {i}/{len(paths)} shards, {rows:,} candidates, {time.monotonic() - started:.1f}s",
                flush=True,
            )
    for array in arrays.values():
        for i in range(1, 4):
            array[i] += array[i - 1]
        array.flush()
    source = [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    metadata = {
        "profile": profile,
        "cutoffs": cutoffs,
        "dimensions": dimensions,
        "rows": rows,
        "positives": int(positives),
        "source_fingerprint": hashlib.sha256(json.dumps(source).encode()).hexdigest(),
        "seconds": time.monotonic() - started,
        "rule": "Train uses cumulative counts strictly before its 5-day block; val/test use all train; user 0 excluded.",
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2), flush=True)
    return metadata


def load(directory):
    meta = json.loads((directory / "metadata.json").read_text())
    arrays = {p.stem: np.load(p, mmap_mode="r") for p in directory.glob("*.npy")}
    return meta, arrays


def features(row, split, meta, arrays):
    m = len(row["item_id"])
    stage = int(np.searchsorted(meta["cutoffs"], row["timestamp"], side="right")) if split == "train" else 3
    item = np.asarray(row["item_id"], dtype=np.int64)
    user = int(row["user_id"])
    category = np.asarray(row["category_id"], dtype=np.int64)
    result = {}
    for name, ids in [("item", item), ("user", np.full(m, user)), ("user_category", user * 54 + category)]:
        valid = (ids > 0) & (ids < meta["dimensions"][name])
        if name.startswith("user"):
            valid &= user > 0
        safe = np.where(valid, ids, 0)
        count = np.where(valid, arrays[f"{name}_count"][stage, safe], 0).astype(np.float32)
        pos = np.where(valid, arrays[f"{name}_positive"][stage, safe], 0).astype(np.float32)
        result[f"stat_{name}_log_count"] = np.log1p(count)
        result[f"stat_{name}_log_positive"] = np.log1p(pos)
        for alpha in [5.0, 50.0, 500.0]:
            result[f"stat_{name}_ctr_{int(alpha)}"] = (pos + alpha * 0.02) / (count + alpha)
    user_pos = np.expm1(result["stat_user_log_positive"])
    user_cat_pos = np.expm1(result["stat_user_category_log_positive"])
    result["stat_user_positive_category_fraction"] = user_cat_pos / (user_pos + 1.0)
    for name in ["stat_item_log_count", "stat_item_ctr_5", "stat_item_ctr_50", "stat_user_category_ctr_5"]:
        values = result[name]
        result[name + "_centered"] = values - values.mean()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/competition"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/statistics"))
    args = parser.parse_args()
    build(args.data, args.output)
