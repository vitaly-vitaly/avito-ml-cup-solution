"""Merge two pseudo-label runs trained on opposite test halves into one run directory.

Run A used --pseudo-half 0 (saw test half 0), run B --pseudo-half 1. Each test feed is scored by the run that never saw it;
val feeds are split by the same hash so the merged val score is also a single-model score per feed.
usage: combine_halves.py <runA (half 0)> <runB (half 1)> <out dir>
"""
import sys
from pathlib import Path

import numpy as np

from avito.seqrank import feed_hash_fold

a, b, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
for split in ("val", "test"):
    m = np.load(f"artifacts/nn/{split}/m.npy")
    half = np.repeat(feed_hash_fold(np.load(f"artifacts/nn/{split}/feed_id.npy"), 2, seed=7), m)
    sa, sb = np.load(a / f"{split}_scores.npy"), np.load(b / f"{split}_scores.npy")
    np.save(out / f"{split}_scores.npy", np.where(half == 0, sb, sa).astype(np.float32))  # half 0 from B (unseen by B)
print("merged into", out)
