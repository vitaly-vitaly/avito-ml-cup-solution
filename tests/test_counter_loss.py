import numpy as np
import pytest

from avito.counter_loss import ndcg_training_data
from avito.metrics import ndcg_by_group


def test_feed_weights_and_zero_positive_case():
    labels, weights = ndcg_training_data(np.array([1, 1, 0, 0, 0, 0, 0]), np.array([2, 5]))
    np.testing.assert_allclose(weights[:2].sum(), weights[2:].sum())
    assert weights.mean() == pytest.approx(1)
    np.testing.assert_allclose(labels[:2], 1 / (1 + 1 / np.log2(3)))
    assert (labels[2:] == 0).all()
    with pytest.raises(ValueError):
        ndcg_training_data(np.array([1, 0]), np.array([3]))


def test_soft_target_order_matches_expected_ndcg_when_marginals_do_not():
    # A occurs with many other positives; B occurs alone, making B more valuable
    # per normalized feed even though A is clicked in more of these scenarios.
    scenarios = np.array([[1, 0, 1, 1], [1, 0, 1, 1], [0, 1, 0, 0]])
    labels, _ = ndcg_training_data(scenarios.ravel(), np.full(3, 4))
    binary = scenarios.mean(axis=0)
    soft = labels.reshape(3, 4).mean(axis=0)
    assert binary[0] > binary[1]
    assert soft[1] > soft[0]
    a_first = np.array([4, 3, 2, 1])
    b_first = np.array([3, 4, 2, 1])
    a_metric = ndcg_by_group(scenarios.ravel(), np.tile(a_first, 3), np.full(3, 4))["ndcg"].mean()
    b_metric = ndcg_by_group(scenarios.ravel(), np.tile(b_first, 3), np.full(3, 4))["ndcg"].mean()
    assert b_metric > a_metric
