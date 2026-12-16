"""Official binary NDCG: full lists, pessimistic ties, equal feed weights."""

import numpy as np


def ndcg_by_group(target, scores, group_sizes, cutoffs=(None, 10, 30)):
    target = np.asarray(target)
    scores = np.asarray(scores, dtype=np.float64)
    sizes = np.asarray(group_sizes, dtype=np.int64)
    if sizes.ndim != 1 or not len(sizes) or np.any(sizes <= 0) or sizes.sum() != len(target):
        raise ValueError("Positive group sizes must partition all rows")
    if scores.shape != target.shape or target.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Scores must be a finite vector matching the labels")
    if not np.isin(target, (0, 1)).all():
        raise ValueError("Targets must be binary")
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    groups = np.repeat(np.arange(len(sizes)), sizes)
    order = np.lexsort((target, -scores, groups))
    ranked = target[order]
    rank = np.arange(len(target)) - np.repeat(starts, sizes)
    discount = 1.0 / np.log2(np.arange(int(sizes.max())) + 2.0)
    positives = np.add.reduceat(target, starts).astype(np.int64)
    cumulative_discount = np.r_[0.0, np.cumsum(discount)]
    result = {}
    for k in cutoffs:
        numerator = ranked * discount[rank]
        if k is not None:
            numerator = numerator * (rank < k)
        dcg = np.add.reduceat(numerator, starts)
        ideal = cumulative_discount[positives if k is None else np.minimum(positives, k)]
        values = np.divide(dcg, ideal, out=np.ones(len(sizes)), where=ideal > 0)
        result["ndcg" if k is None else f"ndcg_at_{k}"] = values
    return result


def ranking_metrics(target, scores, group_sizes):
    return {name: float(values.mean()) for name, values in ndcg_by_group(target, scores, group_sizes).items()}
