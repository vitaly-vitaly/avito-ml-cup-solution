import json

import numpy as np
import polars as pl

from avito.mlp import NumpyMLPModel, forward, initialize, loss_grad, train
from avito.scoring import feature_names, load_tree, tree_scores
from avito.train import observed_prefix_mask


def test_neural_query_loss_gradient_and_permutation():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(7, 3))
    labels = np.array([1.0, 0, 0, 1, 0, 1, 0])
    sizes = np.array([3, 4])
    params = {k: v.astype(np.float64) for k, v in initialize(3, (4, 3), 19).items()}
    loss, grad = loss_grad(x, labels, sizes, params)
    assert np.isfinite(loss)
    for name in params:
        numerical = np.zeros_like(params[name])
        for index in np.ndindex(params[name].shape):
            params[name][index] += 1e-6
            high = loss_grad(x, labels, sizes, params)[0]
            params[name][index] -= 2e-6
            low = loss_grad(x, labels, sizes, params)[0]
            params[name][index] += 1e-6
            numerical[index] = (high - low) / 2e-6
        np.testing.assert_allclose(grad[name], numerical, atol=1e-8, rtol=1e-4)
    order = [2, 0, 1, 6, 5, 3, 4]
    changed_loss, changed_grad = loss_grad(x[order], labels[order], sizes, params)
    np.testing.assert_allclose(changed_loss, loss, atol=1e-12)
    for name in grad:
        np.testing.assert_allclose(changed_grad[name], grad[name], atol=1e-12)
    np.testing.assert_allclose(forward(x[order], params)[0], forward(x, params)[0][order])


def test_observed_prefix_uses_positions_and_preserves_complete_groups():
    labels = [0, 1, 0, 1, 0, 0, 1, 1]
    positions = [3, 1, 0, 2, 0, 1, 1, 0]
    sizes = [4, 2, 2]
    # First feed keeps positions 0..2. No-click and all-positive feeds are dropped.
    expected = [False, True, True, True, False, False, False, False]
    np.testing.assert_array_equal(observed_prefix_mask(labels, positions, sizes), expected)


def test_neural_saved_model_scaling_categories_and_scoring_round_trip(tmp_path):
    params = initialize(4, (4, 3), 3)
    mean, scale = np.array([10], dtype=np.float32), np.array([2], dtype=np.float32)
    np.savez(tmp_path / "model.npz", **params, mean=mean, scale=scale)
    schema = {
        "features": ["numeric", "category_id"],
        "numeric": ["numeric"],
        "categorical": ["category_id"],
        "cards": [3],
    }
    (tmp_path / "model.json").write_text(json.dumps(schema))
    frame = pl.DataFrame({"numeric": [12.0, 6.0, 100.0], "category_id": [1, -1, 99]})
    matrix = np.array([[1, 0, 1, 0], [-2, 1, 0, 0], [6, 1, 0, 0]], dtype=np.float32)
    model = load_tree(tmp_path / "model.npz")
    assert feature_names(model) == schema["features"]
    np.testing.assert_allclose(tree_scores(model, frame), forward(matrix, params)[0], atol=1e-8)


def test_neural_finetuning_preserves_parent_scaler_and_saved_predictions(tmp_path):
    for split, feeds in [("train", range(4)), ("val", range(10, 12))]:
        directory = tmp_path / split
        directory.mkdir()
        frame = pl.DataFrame(
            {
                "feed_id": np.repeat(list(feeds), 3),
                "item_id": np.tile([10, 20, 30], len(feeds)),
                "timestamp": np.repeat(list(feeds), 3),
                "target": np.tile([0, 1, 0], len(feeds)),
                "x": np.tile([1.0, 4.0, 10.0], len(feeds)),
                "category_id": np.tile([0, 1, 2], len(feeds)),
            }
        )
        frame.write_parquet(directory / "part.parquet")
        (directory / "manifest.json").write_text(
            json.dumps(
                {
                    "features": ["x", "category_id"],
                    "fingerprint": split,
                    "config": {"split": split, "fraction": 1.0},
                }
            )
        )
    parent, child = tmp_path / "parent", tmp_path / "child"
    train(tmp_path / "train", tmp_path / "val", parent, epochs=1, hidden=(4, 3), dropout=0)
    original = (parent / "model.npz").read_bytes()
    train(
        tmp_path / "train",
        tmp_path / "val",
        child,
        epochs=1,
        hidden=(4, 3),
        dropout=0,
        seed=9,
        initial_model=parent / "model.npz",
    )
    a, b = NumpyMLPModel(parent / "model.npz"), NumpyMLPModel(child / "model.npz")
    np.testing.assert_array_equal(a.mean, b.mean)
    np.testing.assert_array_equal(a.scale, b.scale)
    assert (parent / "model.npz").read_bytes() == original
    raw = pl.read_parquet(tmp_path / "val/part.parquet")
    saved = pl.read_parquet(child / "val_predictions.parquet")
    np.testing.assert_allclose(b.predict_frame(raw), saved["score"].to_numpy(), atol=1e-7)
