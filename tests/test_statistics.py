import numpy as np

from avito.statistics import features


def test_statistics_use_only_preceding_time_blocks_and_ignore_unknown_users():
    meta = {"cutoffs": [100, 200], "dimensions": {"item": 5, "user": 3, "user_category": 162}}
    arrays = {}
    for name, size in meta["dimensions"].items():
        for suffix in ["count", "positive"]:
            arrays[f"{name}_{suffix}"] = np.zeros((4, size), dtype=np.uint32)
    arrays["item_count"][:, 2] = [0, 5, 10, 20]
    arrays["item_positive"][:, 2] = [0, 1, 3, 4]
    arrays["user_count"][:, 0] = 999
    arrays["user_category_count"][:, 1] = 999
    row = {"item_id": [2, 99], "user_id": 0, "category_id": [1, 1], "timestamp": 99}
    for timestamp, expected in [(99, 0), (100, 5), (199, 5), (200, 10)]:
        row["timestamp"] = timestamp
        f = features(row, "train", meta, arrays)
        np.testing.assert_allclose(f["stat_item_log_count"], [np.log1p(expected), 0])
        assert np.all(f["stat_user_log_count"] == 0)
        assert np.all(f["stat_user_category_log_count"] == 0)
    f = features(row, "val", meta, arrays)
    np.testing.assert_allclose(f["stat_item_log_count"], [np.log1p(20), 0])
