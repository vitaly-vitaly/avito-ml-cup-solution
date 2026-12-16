"""Weighted average of per-feed z-scored network scores + later-feed hits (user_id and history links); val NDCG and a test submission.

usage: make_sub3.py <out.parquet|-> <w>:<run dir> ...   (each run dir holds val_scores.npy and test_scores.npy)
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

from avito import later_feed as L
from avito.metrics import ndcg_by_group
from avito.submission import validate_submission


def zscore(x, m):
    starts = np.r_[0, np.cumsum(m)[:-1]]
    x = x.astype(np.float64)
    mu = np.repeat(np.add.reduceat(x, starts) / m, m)
    sd = np.repeat(np.sqrt(np.add.reduceat((x - mu) ** 2, starts) / m), m) + 1e-9
    return (x - mu) / sd


def scores(split, run):
    """Net run: {split}_scores.npy in flat order. Val stack run (avito.valstack): oof.parquet / test_raw.parquet joined on keys."""
    if not Path(f"{run}/oof.parquet").exists():
        return np.load(f"{run}/{split}_scores.npy")
    name, col = ("oof", "score") if split == "val" else ("test_raw", "raw")
    f = pl.read_parquet(f"{run}/{name}.parquet").group_by(["feed_id", "item_id"]).agg(pl.col(col).mean())
    m = np.load(f"artifacts/nn/{split}/m.npy")
    flat = pl.DataFrame({"feed_id": np.repeat(np.load(f"artifacts/nn/{split}/feed_id.npy"), m).astype(np.int32),
                         "item_id": np.load(f"artifacts/nn/{split}/item_id.npy").astype(np.int32)})  # fmt: skip
    s = flat.join(f.with_columns(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32)), on=["feed_id", "item_id"],
                  how="left", maintain_order="left")[col].to_numpy().astype(np.float64)  # fmt: skip
    assert not np.isnan(s).any(), run
    return s


def blend(split, runs):
    m = np.load(f"artifacts/nn/{split}/m.npy")
    return sum(w * zscore(scores(split, r), m) for w, r in runs) / sum(w for w, _ in runs), m


def hits(split):
    d = L.load("artifacts/nn", split)
    a, na = L.hits(d)
    b, nb = L.hits_by_history(d)
    return a | b, na, nb


def main():
    out = sys.argv[1]
    runs = [(float(a.split(":", 1)[0]), a.split(":", 1)[1]) for a in sys.argv[2:]]
    s, m = blend("val", runs)
    y = np.load("artifacts/nn/val/target.npy")
    nd = lambda x: float(ndcg_by_group(y, x, m, cutoffs=(None,))["ndcg"].mean())  # noqa: E731
    hv, na, nb = hits("val")
    print(f"val blend {nd(s):.5f}  + later-feed {nd(s + 1e6 * hv):.5f}  (uid-linked {na}, history-linked {nb})", flush=True)
    if out == "-":
        return
    t, mt = blend("test", runs)
    ht, na, nb = hits("test")
    print(f"test later-feed: uid-linked {na}, history-linked {nb}, hit candidates {int(ht.sum())}", flush=True)
    feed = np.repeat(np.load("artifacts/nn/test/feed_id.npy"), mt)
    item = np.load("artifacts/nn/test/item_id.npy")
    fr = pl.DataFrame({"feed_id": feed, "item_id": item, "s": t + 1e3 * ht})
    fr = fr.group_by(["feed_id", "item_id"], maintain_order=True).agg(pl.col("s").max())  # duplicate keys, if any, keep the best
    sub = fr.with_columns(score=(pl.col("s").rank("ordinal").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32)).select(
        pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), "score"
    )
    print(validate_submission(sub, Path("data/competition/sample_submission.parquet")), flush=True)
    sub.write_parquet(out, compression="zstd")
    print("written", out)


if __name__ == "__main__":
    main()
