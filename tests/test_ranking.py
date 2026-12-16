import copy

import numpy as np
import polars as pl
import pytest
from catboost.utils import eval_metric

from avito.blend import group_zscore
from avito.data import lookup, sample_mask
from avito.features import feed_features
from avito.intent import intent_features
from avito.metrics import ranking_metrics
from avito.submission import validate_submission
from avito.train import make_evaluator


def feed():
    return {
        "feed_id": 42,
        "user_id": 7,
        "timestamp": 1790000000,
        "item_id": [10, 20, 30, 40, 50],
        "category_id": [1, 2, 1, 3, 2],
        "f1": [1, 1, 2, 0, 3],
        "f2": [2, 3, 4, 5, 6],
        "f3": [0] * 5,
        "f4": [1] * 5,
        "f5": [2] * 5,
        "item_id__embedding_idx": [0, -1, 2, 3, 1],
        "user_embedding": [127] * 128,
        "history__item_id": [60, 70, 80],
        "history__category_id": [1, 2, 1],
        "history__event_type": [1, 2, 3],
        "history__event_source": [2, 1, 2],
        "history__item_id__embedding_idx": [2, 3, -1],
        "target": [0, 1, 0, 0, 1],
    }


def test_metrics_match_official_with_ties_and_empty_positive_group():
    rng = np.random.default_rng(42)
    sizes = np.array([5, 301, 12, 40, 8])
    target = rng.integers(0, 2, sizes.sum())
    target[:5] = 0
    scores = rng.integers(-3, 4, sizes.sum()).astype(float)
    groups = np.repeat(np.arange(len(sizes)), sizes)
    result = ranking_metrics(target, scores, sizes)
    for name, metric in [
        ("ndcg", "NDCG:type=Base"),
        ("ndcg_at_10", "NDCG:top=10;type=Base"),
        ("ndcg_at_30", "NDCG:top=30;type=Base"),
    ]:
        expected = eval_metric(target.tolist(), scores.tolist(), metric, group_id=groups.tolist())[0]
        assert result[name] == pytest.approx(expected, abs=1e-12)
    assert make_evaluator(target, sizes)(scores, None)[1] == pytest.approx(result["ndcg"], abs=1e-12)


def test_ties_are_pessimistic():
    result = ranking_metrics([1, 0, 0], [0, 0, 0], [3])
    assert result["ndcg"] == 0.5


def test_blend_normalizes_each_feed_and_handles_constant_scores():
    values = np.array([3.0, 3.0, 3.0, 1.0, 5.0])
    result = group_zscore(values, np.array([3, 2]))
    np.testing.assert_allclose(result, [0.0, 0.0, 0.0, -1.0, 1.0])
    np.testing.assert_allclose(result, group_zscore(values * 10 + 7, np.array([3, 2])))


def test_embedding_missing_and_int8_overflow():
    table = np.full((4, 128), 127, dtype=np.int8)
    values = lookup(table, [-1, 0])
    assert np.all(values[0] == 0)
    assert values.dtype == np.float32
    result = feed_features(feed(), table)
    assert result["embedding_dot"][0] == 128 * 127**2
    assert result["embedding_cosine"][0] == pytest.approx(1)
    assert result["embedding_dot"][1] == 0
    with pytest.raises(ValueError, match="index"):
        lookup(table, [4])


def test_features_follow_candidate_permutation_and_ignore_labels_position_ids():
    table = np.random.default_rng(1).integers(-100, 101, (4, 128), dtype=np.int8)
    row = feed()
    original = feed_features(row, table)
    order = np.array([4, 1, 3, 0, 2])
    changed = copy.deepcopy(row)
    for key in ["item_id", "category_id", "item_id__embedding_idx", "f1", "f2", "f3", "f4", "f5"]:
        changed[key] = np.asarray(row[key])[order].tolist()
    changed["target"] = [1] * 5
    changed["pos"] = [0] * 5
    changed["feed_id"] = 999
    changed["user_id"] = 999
    permuted = feed_features(changed, table)
    assert list(original) == list(permuted)
    for name in original:
        np.testing.assert_allclose(permuted[name], original[name][order], atol=2e-4, rtol=1e-5, err_msg=name)


def test_empty_history_and_zero_vectors_are_finite():
    row = feed()
    for name in list(row):
        if name.startswith("history__"):
            row[name] = []
    features = feed_features(row, np.zeros((4, 128), dtype=np.int8))
    assert all(v.shape == (5,) and np.isfinite(v).all() for v in features.values())
    assert np.all(features["history_category_recency"] == 256)


def test_intent_features_ignore_candidate_order_and_are_rotation_invariant():
    rng = np.random.default_rng(9)
    table = rng.normal(size=(4, 128)).astype(np.float32)
    row = feed()
    row["user_embedding"] = rng.normal(size=128).tolist()
    original = intent_features(row, table)
    order = [4, 1, 3, 0, 2]
    changed = copy.deepcopy(row)
    for name in ["item_id", "category_id", "item_id__embedding_idx", "f1", "f2", "f3", "f4", "f5"]:
        changed[name] = np.asarray(row[name])[order].tolist()
    changed["pos"], changed["target"] = [0] * 5, [1] * 5
    permuted = intent_features(changed, table)
    rotation, _ = np.linalg.qr(rng.normal(size=(128, 128)))
    rotated_row = copy.deepcopy(row)
    rotated_row["user_embedding"] = (np.asarray(row["user_embedding"]) @ rotation).tolist()
    rotated = intent_features(rotated_row, table @ rotation)
    for name in original:
        np.testing.assert_allclose(permuted[name], original[name][order], atol=3e-5, err_msg=name)
        np.testing.assert_allclose(rotated[name], original[name], atol=3e-5, err_msg=name)
    for name in list(row):
        if name.startswith("history__"):
            row[name] = []
    empty = intent_features(row, np.zeros_like(table))
    assert empty.keys() == original.keys()
    assert all(np.isfinite(v).all() for v in empty.values())


def test_public_size_evaluator_applies_feed_weights_only_to_metric():
    labels = np.array([1, 0, 1, 0, 0])
    scores = np.array([1, 0, 0, 1, 2])
    result = make_evaluator(labels, np.array([2, 3]), np.array([1.0, 3.0]))(scores, None)
    assert result[0][0] == "public_size_ndcg"
    assert result[0][1] == pytest.approx((1 + 3 * 0.5) / 4)
    assert result[1][1] == pytest.approx(0.75)


def test_sampling_is_order_independent_and_keeps_whole_feeds():
    ids = np.arange(10000)
    mask = sample_mask(ids, 1 / 16, 42)
    np.testing.assert_array_equal(mask[::-1], sample_mask(ids[::-1], 1 / 16, 42))
    assert 500 < mask.sum() < 750


def test_submission_rejects_invalid_keys_and_nonfinite_scores():
    frame = pl.DataFrame(
        {"feed_id": [1, 1, 2], "item_id": [10, 20, 30], "score": [0.1, 0.2, 0.3]},
        schema={"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32},
    )
    assert validate_submission(frame.reverse(), frame)["status"] == "passed"
    with pytest.raises(ValueError, match="keys"):
        validate_submission(frame.with_columns(pl.lit(7, dtype=pl.Int32).alias("item_id")), frame)
    with pytest.raises(ValueError, match="finite"):
        validate_submission(frame.with_columns(pl.lit(float("nan"), dtype=pl.Float32).alias("score")), frame)
