"""Checks for count-preserving replacement and repeat partitions."""
import numpy as np
from review import permuted_orders, repartition


def test_within_class_permutation():
    labels = np.array([[0,1,1,1,2], [1,1,2,2,0]])
    order = np.array([[1,4,0,3,2],[2,1,3,0,4]])
    rng = np.random.default_rng(42)
    draws = [permuted_orders(labels, order, rng) for _ in range(600)]
    for chosen in draws:
        np.testing.assert_array_equal(np.sort(chosen, axis=1), np.sort(order, axis=1))
        np.testing.assert_array_equal(np.take_along_axis(labels, chosen, 1),
                                      np.take_along_axis(labels, order, 1))
    first = np.bincount(np.stack(draws)[:,0,0], minlength=5)
    assert np.all(abs(first[1:4] - 200) < 40)


def test_repartition():
    y = np.repeat(np.arange(42), 22)
    test = np.tile(np.arange(22) < 11, 42)
    groups = list(repartition(y, test, 0, 0))
    assert len(groups) == 2
    for ix, target, lookup in groups:
        assert ix.shape == (8,120) and not test[ix].any()
        assert test[target].all() and len(np.unique(target)) == 200
        assert np.all(np.bincount(lookup[y[target]]) == 10)
        assert all(len(set(rows)) == 120 for rows in ix)
        assert np.all(lookup[y[ix]] >= 0)
    assert not set(y[groups[0][1]]) & set(y[groups[1][1]])
    assert not np.array_equal(groups[0][0], next(repartition(y, test, 0, 1))[0])
