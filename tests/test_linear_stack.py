import numpy as np
import polars as pl
import pytest

from avito.fusion import ordinal_scores
from avito.linear_stack import CONTEXT, design, objective, pairwise_objective
from avito.metrics import ranking_metrics


def test_query_softmax_gradient_with_multiple_positives():
    rng = np.random.default_rng(1)
    matrix = rng.normal(size=(7, 4))
    matrix[:, 3] = [1, 1, 1, 2, 2, 2, 2]
    target = np.array([1.0, 0, 0, 1, 0, 1, 0])
    sizes = np.array([3, 4])
    w = rng.normal(size=4) * 0.1
    prior = np.zeros(4)
    value, gradient = objective(w, matrix, target, sizes, prior, 2.0)
    numerical = []
    for i in range(4):
        delta = np.zeros(4)
        delta[i] = 1e-5
        numerical.append(
            (
                objective(w + delta, matrix, target, sizes, prior, 2.0)[0]
                - objective(w - delta, matrix, target, sizes, prior, 2.0)[0]
            )
            / 2e-5
        )
    np.testing.assert_allclose(gradient, numerical, rtol=1e-6, atol=1e-7)
    assert np.isfinite(value)
    # A feature constant inside each feed cannot affect the ranking loss.
    assert abs(objective(w, matrix, target, sizes, prior, 0.0)[1][3]) < 1e-12


def test_ndcg_weighted_pairwise_gradient():
    rng = np.random.default_rng(5)
    differences = rng.normal(size=(8, 4))
    weights = rng.normal(size=4) * 0.2
    prior = np.zeros(4)
    importance = rng.random(8)
    importance /= importance.sum()
    value, gradient = pairwise_objective(weights, differences, importance, prior, 2.0)
    numerical = []
    for i in range(4):
        delta = np.zeros(4)
        delta[i] = 1e-5
        numerical.append(
            (
                pairwise_objective(weights + delta, differences, importance, prior, 2.0)[0]
                - pairwise_objective(weights - delta, differences, importance, prior, 2.0)[0]
            )
            / 2e-5
        )
    assert np.isfinite(value)
    np.testing.assert_allclose(gradient, numerical, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("rank_features", [False, True])
def test_linear_design_is_equivariant_to_candidate_permutations(rank_features):
    rng = np.random.default_rng(2)
    frame = pl.DataFrame(
        {"category_id": [1, 2, 1, 3, 2, 3], **{name: rng.normal(size=6) for name in CONTEXT}}
    )
    scores = [rng.normal(size=6), rng.normal(size=6)]
    sizes = np.array([3, 3])
    matrix, names = design(frame, scores, sizes, rank_features=rank_features)
    order = np.array([2, 0, 1, 5, 3, 4])
    changed, changed_names = design(
        frame[order], [s[order] for s in scores], sizes, rank_features=rank_features
    )
    assert names == changed_names
    np.testing.assert_allclose(changed, matrix[order], atol=1e-12)


def test_ordinal_tie_resolution_preserves_strict_order_and_never_lowers_ndcg():
    scores = np.array([1, 1, 0, 0], dtype=np.float32)
    ids = np.array([20, 10, 40, 30])
    resolved = ordinal_scores(scores, [4], ids)
    assert len(np.unique(resolved)) == 4
    assert resolved[:2].min() > resolved[2:].max()
    for mask in range(16):
        labels = np.array([(mask >> i) & 1 for i in range(4)])
        old = ranking_metrics(labels, scores, [4])["ndcg"]
        new = ranking_metrics(labels, resolved, [4])["ndcg"]
        assert new >= old - 1e-12
    with pytest.raises(ValueError, match="finite"):
        ordinal_scores([np.nan], [1], [1])
