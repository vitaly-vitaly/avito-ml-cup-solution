"""Pointwise labels for a counter residual trained for equal-feed NDCG."""

import numpy as np


def ndcg_training_data(y, sizes):
    """Return y/IDCG(K) labels and row weights with equal mass per feed.

    Targets are used only during training. Inference requires neither K nor
    labels. Mean-one weights preserve the scale of tree regularization.
    """
    y, sizes = np.asarray(y), np.asarray(sizes, dtype=np.int64)
    if sizes.ndim != 1 or not len(sizes) or (sizes <= 0).any() or sizes.sum() != len(y):
        raise ValueError("Group sizes must partition the training labels")
    if y.ndim != 1 or not np.isin(y, (0, 1)).all():
        raise ValueError("Expected binary training labels")
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    positives = np.add.reduceat(y, starts).astype(np.int64)
    discounts = np.r_[0.0, np.cumsum(1 / np.log2(np.arange(2, int(positives.max()) + 2)))]
    denominator = np.maximum(discounts[positives], 1.0)
    labels = y / np.repeat(denominator, sizes)
    weights = np.repeat(len(y) / (len(sizes) * sizes), sizes)
    return labels, weights
