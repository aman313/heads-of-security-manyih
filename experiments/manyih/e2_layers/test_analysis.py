"""Statistical invariants for the layer screen."""

import numpy as np

from .analysis import exact, pearson, weights


def test_cluster_weights():
    cases = [{"cohort": group} for group in ["a", "a", "b", "b", "b"]]
    w = weights(cases)
    assert w.shape == (10000, 5) and (w[:, :2].sum(1) == 2).all() and (w[:, 2:].sum(1) == 3).all()
    assert np.array_equal(w, weights(cases))


def test_pearson():
    y = np.array([0.0, 0.0, 1.0, 1.0, 1.0])
    x = np.array([[3, 4], [5, 1], [0, 9], [2, 1], [0, 2.0]])
    m = np.column_stack([np.ones(len(y)), y, x, x * x, x * y[:, None]])
    np.testing.assert_allclose(pearson(m.sum(0)), np.corrcoef(np.column_stack((y, x)).T)[0, 1:])
    assert np.isnan(pearson(m[2:].sum(0))).all()


def test_sign():
    assert exact(0, 0) == exact(1, 1) == 1
    assert exact(0, 6) == exact(6, 0) == 0.03125
    assert exact(1, 7) == 18 / 256
