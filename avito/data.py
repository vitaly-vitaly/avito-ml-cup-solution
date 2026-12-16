"""Read complete feeds and split-specific int8 embedding matrices."""

import json
from pathlib import Path

import numpy as np
import polars as pl

CANDIDATE_COLUMNS = ["item_id", "category_id", "f1", "f2", "f3", "f4", "f5", "item_id__embedding_idx"]
HISTORY_COLUMNS = [
    f"history__{x}"
    for x in ("item_id", "category_id", "event_type", "event_source", "item_id__embedding_idx")
]


def embedding_table(split):
    directory = Path(split) / "item_embeddings"
    meta = json.loads((directory / "data.meta").read_text())
    table = np.memmap(
        directory / "data.memmap",
        mode="r",
        dtype=meta["dtype"],
        shape=tuple(meta["shape"]),
        order=meta["order"],
    )
    if table.dtype != np.int8 or table.shape[1] != 128:
        raise ValueError(f"Unexpected embedding metadata: {meta}")
    return table


def lookup(table, indices):
    indices = np.asarray(indices, dtype=np.int64)
    if np.any(indices < -1) or np.any(indices >= len(table)):
        raise ValueError("Embedding index outside the split's own table")
    result = np.zeros((len(indices), table.shape[1]), dtype=np.float32)
    present = indices >= 0
    result[present] = table[indices[present]]
    return result


def sample_mask(feed_ids, fraction, seed):
    """Stable SplitMix64 sampling; independent of ordering and Python hash seeds."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    x = np.asarray(feed_ids, dtype=np.uint64) + np.uint64(seed)
    with np.errstate(over="ignore"):
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return (x >> np.uint64(11)).astype(np.float64) / (2.0**53) < fraction


def read_feeds(path, fraction=1.0, seed=42, feed_ids=None):
    frame = pl.read_parquet(path)
    if fraction < 1:
        frame = frame.filter(pl.Series(sample_mask(frame["feed_id"].to_numpy(), fraction, seed)))
    if feed_ids is not None:
        frame = frame.filter(pl.Series(np.isin(frame["feed_id"].to_numpy(), np.load(feed_ids))))
    return frame
