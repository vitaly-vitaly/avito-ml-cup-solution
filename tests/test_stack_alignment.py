import numpy as np
import polars as pl
import pytest

from tools.probe_gpu_stack import nn_row_mapping


def test_tree_keys_can_be_in_different_feed_and_candidate_order():
    nn = pl.DataFrame({"feed_id": [9, 9, 3, 3], "item_id": [10, 11, 20, 21]})
    tree = pl.DataFrame({"feed_id": [3, 3, 9, 9], "item_id": [21, 20, 10, 11]})
    row = nn_row_mapping(tree, nn)
    np.testing.assert_array_equal(row, [3, 2, 0, 1])
    np.testing.assert_array_equal(np.array([0.1, 0.2, 0.3, 0.4])[row], [0.4, 0.3, 0.1, 0.2])


def test_mismatched_or_duplicate_keys_fail_instead_of_silently_misaligning_scores():
    nn = pl.DataFrame({"feed_id": [9, 9], "item_id": [10, 11]})
    with pytest.raises(ValueError, match="keys differ"):
        nn_row_mapping(nn.with_columns(pl.Series("item_id", [10, 12])), nn)
    with pytest.raises(ValueError, match="unique"):
        nn_row_mapping(pl.concat([nn.head(1), nn.head(1)]), nn)
