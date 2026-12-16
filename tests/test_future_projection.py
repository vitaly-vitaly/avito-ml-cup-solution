import json
from types import SimpleNamespace

import numpy as np

from tools.future_counter_experiment import project


def test_projection_preserves_rows_and_legacy_features(tmp_path):
    source, target = tmp_path / "source", tmp_path / "projected"
    source.mkdir()
    names = ["f5", "m", "past_delta", "trajectory_1h_delta", "trajectory_1h_detrended"]
    (source / "manifest.json").write_text(json.dumps({"columns": names, "baseline_columns": 2}))
    original = np.arange(15, dtype=np.float32).reshape(3, 5)
    np.save(source / "train_x.npy", original)
    np.save(source / "train_y.npy", np.array([1, 0, 1], np.int8))
    args = SimpleNamespace(source_cache=source, cache=target)
    project(args)
    np.testing.assert_array_equal(np.load(target / "train_x.npy"), original[:, [0, 1, 3]])
    np.testing.assert_array_equal(np.load(source / "train_x.npy"), original)
    np.testing.assert_array_equal(np.load(target / "train_y.npy"), [1, 0, 1])
    assert json.loads((target / "manifest.json").read_text())["columns"] == ["f5", "m", "trajectory_1h_delta"]
    project(args)  # A repeat must preserve the selected columns and labels.
    np.testing.assert_array_equal(np.load(target / "train_x.npy"), original[:, [0, 1, 3]])
