import numpy as np

from avito.future_counter import trajectory_features


def test_strict_time_and_window_boundaries():
    query = {"item": np.array([7, 7]), "win": np.array([0, 2]), "ts": np.array([3600, 3600]), "f5": np.array([0.2, 0.2])}
    observers = {"item": np.array([7, 7, 7, 7, 7]), "win": np.array([0, 0, 0, 0, 1]),
                 "ts": np.array([0, 3600, 5400, 7200, 5400]), "f5": np.array([0.1, 0.99, 0.3, 0.4, 0.99])}
    matrix, names = trajectory_features(query, observers)
    values = dict(zip(names, matrix.T, strict=True))
    np.testing.assert_allclose(values["past_delta"][0], 0.1)
    np.testing.assert_allclose(values["trajectory_0h_delta"][0], 0.1)
    assert values["trajectory_1h_count"][0] == 2
    assert np.isnan(values["trajectory_0h_delta"][1])
    assert values["trajectory_1h_count"][1] == 0
    order = np.array([4, 1, 3, 0, 2])
    shuffled, other = trajectory_features(query, {k: v[order] for k, v in observers.items()})
    assert names == other
    np.testing.assert_allclose(matrix, shuffled, equal_nan=True)


def test_empty_observers_have_zero_counts_and_no_fabricated_changes():
    query = {"item": np.array([7]), "win": np.array([0]), "ts": np.array([3600]), "f5": np.array([0.2])}
    empty = {k: v[:0] for k, v in query.items()}
    matrix, names = trajectory_features(query, empty)
    for i, name in enumerate(names):
        assert matrix[0, i] == 0 if name.endswith("_count") else np.isnan(matrix[0, i])
