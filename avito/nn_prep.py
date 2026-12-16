"""Flatten raw impressions into compact NumPy arrays for the sequence model."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

CAND = {
    "f1": np.float16, "f2": np.float16, "f3": np.float16, "f4": np.float16, "f5": np.float16,
    "category_id": np.int8, "item_id__embedding_idx": np.int32, "item_id": np.int32,
    "target": np.int8, "pos": np.int16,
}
HIST = {
    "history__item_id__embedding_idx": np.int32, "history__category_id": np.int8,
    "history__event_type": np.int8, "history__event_source": np.int8, "history__item_id": np.int32,
}


def read_one(path):
    frame = pl.read_parquet(path)
    out = {
        "feed_id": frame["feed_id"].to_numpy(),
        "timestamp": frame["timestamp"].to_numpy(),
        "user_id": frame["user_id"].to_numpy(),
        "m": frame["item_id"].list.len().to_numpy().astype(np.int32),
        "h": frame["history__item_id"].list.len().to_numpy().astype(np.int32),
        "user_embedding": np.asarray(frame["user_embedding"].to_list(), dtype=np.int8).reshape(len(frame), 128),
    }
    for name, dtype in {**CAND, **HIST}.items():
        if name in frame.columns:
            out[name] = frame[name].explode(empty_as_null=False).to_numpy().astype(dtype)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/competition"))
    parser.add_argument("--split", required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/nn"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    out = args.output / args.split
    out.mkdir(parents=True, exist_ok=True)
    files = sorted((args.data / args.split / "impressions").glob("*.parquet"))
    started = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        parts = list(pool.map(read_one, files, chunksize=4))
    for name in parts[0]:
        if args.split == "train" and name in ("item_id", "history__item_id"):
            continue
        array = np.concatenate([p[name] for p in parts])
        np.save(out / f"{name}.npy", array)
        print(name, array.shape, array.dtype, flush=True)
        for p in parts:
            p[name] = None
    (out / "done.json").write_text(json.dumps({"files": len(files), "seconds": time.time() - started}))


if __name__ == "__main__":
    main()
