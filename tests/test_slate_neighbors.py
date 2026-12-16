import numpy as np
from scipy.sparse import csr_matrix

from tools import slate_neighbors as sn
from tools.latent_attributes import compiled, solve


def test_regularized_sparse_rows_match_dense_solution(tmp_path):
    rng = np.random.default_rng(263)
    data = rng.normal(size=(12, 25)).astype(np.float32)
    data[rng.random(data.shape) > 0.25] = 0
    data[1] = 0
    graph = csr_matrix(data)
    factors = rng.normal(size=(25, 5)).astype(np.float32)
    got = solve(compiled(tmp_path), graph, factors, 0.02, 1.8, 2)
    expected = []
    for row in graph:
        design = factors[row.indices].astype(np.float64)
        target = row.data - design[:, 0]
        design[:, 0] = 1.0
        expected.append(np.linalg.solve(design.T @ design + np.diag([0.02] + [1.8] * 4), design.T @ target))
    np.testing.assert_allclose(got, expected, atol=1e-6, rtol=1e-6)


def test_slate_matches_exclude_the_query_item_and_known_user(tmp_path, monkeypatch):
    monkeypatch.setattr(sn, "OUT", tmp_path)
    kernel = sn.kernel()
    p = sn.ptr
    m = np.array([3, 2, 3, 2], np.int32)
    items = np.array([1, 2, 3, 1, 4, 1, 2, 5, 1, 2], np.int32)
    user = np.array([11, 22, 33, 44], np.int32)
    targets = np.array([1, 0, 0, 0, 1, 0, 1, 0, 1, 0], np.int8)
    pos = np.array([0, 1, 2, 0, 1, 0, 1, 2, 0, 1], np.int16)
    randomized = np.zeros(len(m), np.uint8)
    iptr = sn.offsets(np.bincount(items))
    buf = np.empty_like(items)
    totals = np.zeros(64)
    kernel.index_slates(
        4,
        p(sn.offsets(m)),
        p(items),
        p(pos),
        p(targets),
        p(randomized),
        p(iptr[:-1].copy()),
        p(buf),
        p(totals),
    )
    np.testing.assert_equal(totals[:32].sum(), len(items))
    prior = (totals[32:] + 1) / (totals[:32] + 2)
    q = np.array([1, 2, 3, 7], np.int32)
    feat = np.zeros((len(q), 19), np.float32)
    donors = np.full(4, -1, np.int32)
    affinity = np.zeros(4, np.float32)
    kernel.neighbors(
        1,
        4,
        p(sn.offsets(np.array([4], np.int32))),
        p(q),
        p(np.array([44], np.int32)),
        p(user),
        p(m),
        p(iptr),
        len(iptr) - 1,
        p(buf),
        p(prior),
        p(feat),
        p(donors),
        p(affinity),
        4,
        2,
        p(np.ones(4, np.uint8)),
        None,
        4,
    )
    assert list(donors) == [0, 2, -1, -1]
    np.testing.assert_allclose(np.expm1(feat[:, 0]), [3, 2, 1, 0], atol=1e-6)
    np.testing.assert_allclose(np.expm1(feat[:, 3]), [2, 2, 1, 0], atol=1e-6)
    np.testing.assert_allclose(np.expm1(feat[:, 6]), [1, 1, 1, 0], atol=1e-6)
