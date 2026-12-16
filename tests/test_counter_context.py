import numpy as np

from avito.counter_context import context_features


def test_context_excludes_self_anchor_and_other_windows():
    q = dict(item=np.array([7, 7, 9]), win=np.array([0, 1, 0]), ts=np.array([3600, 3600, 3600]),
             probability=np.array([0.2, 0.4, 0.3]), observed=np.array([True, False, False]))
    o = dict(item=np.array([7, 7, 7, 7, 7]), win=np.array([0, 0, 0, 0, 2]),
             ts=np.array([0, 3600, 3600, 5400, 4500]), probability=np.array([0.1, 0.2, 0.3, 0.4, 0.9]))
    x, names = context_features(q, o)
    d = dict(zip(names, x.T, strict=True))
    np.testing.assert_allclose(d["context_same_mass"], [0.3, 0, 0])
    np.testing.assert_allclose(d["context_same_count"], [1, 0, 0])
    np.testing.assert_allclose(d["context_2h_past_mass"], [0.1, 0, 0])
    np.testing.assert_allclose(d["context_0.5h_future_mass"], [0.4, 0, 0])
    np.testing.assert_allclose(d["context_anchor_0h_other_mass"][0], 0.4)
    assert np.isnan(d["context_anchor_0h_share"][1:]).all()
    order = np.array([4, 0, 3, 2, 1])
    shuffled, other = context_features(q, {k: v[order] for k, v in o.items()})
    assert names == other
    np.testing.assert_allclose(x, shuffled, equal_nan=True)


def test_context_matches_direct_interval_sums():
    rng = np.random.default_rng(91)
    q = dict(item=rng.integers(0, 3, 200), win=rng.integers(0, 2, 200),
             ts=rng.integers(0, 30, 200) * 300, probability=rng.random(200) * 0.2,
             observed=rng.random(200) < 0.6)
    o = {k: v[q["observed"]] for k, v in q.items() if k != "observed"}
    x, names = context_features(q, o)
    d = dict(zip(names, x.T, strict=True))
    for i in range(len(q["ts"])):
        same_group = (o["item"] == q["item"][i]) & (o["win"] == q["win"][i])
        delta = o["ts"] - q["ts"][i]
        for hours in (0.5, 2.0, 6.0):
            for label, selected in (("past", (delta < 0) & (delta >= -hours * 3600)),
                                    ("future", (delta > 0) & (delta <= hours * 3600))):
                selected &= same_group
                np.testing.assert_allclose(d[f"context_{hours:g}h_{label}_mass"][i], o["probability"][selected].sum(), atol=1e-6)
                assert d[f"context_{hours:g}h_{label}_count"][i] == selected.sum()
        for hours in (0.0, 0.5, 2.0):
            later = o["ts"][same_group & (delta > hours * 3600)]
            name = f"context_anchor_{hours:g}h_other_mass"
            if not len(later):
                assert np.isnan(d[name][i])
                continue
            selected = same_group & (delta >= -3600) & (o["ts"] < later.min())
            expected = o["probability"][selected].sum() - q["probability"][i] * q["observed"][i]
            np.testing.assert_allclose(d[name][i], expected, atol=1e-6)


def test_empty_observers_do_not_invent_context():
    q = dict(item=np.array([1]), win=np.array([0]), ts=np.array([0]),
             probability=np.array([0.2]), observed=np.array([False]))
    o = {k: v[:0] for k, v in q.items() if k != "observed"}
    x, names = context_features(q, o)
    d = dict(zip(names, x.T, strict=True))
    assert d["context_same_mass"][0] == 0
    assert d["context_6h_future_count"][0] == 0
    assert np.isnan(d["context_anchor_0h_other_mass"][0])
