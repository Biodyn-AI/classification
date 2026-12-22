"""Small independent checks for feature-overlap sensitivity analyses."""
import numpy as np
from overlap import draw_maxima, mutual_counts, omit_cifar


def test_draw_maxima():
    rng = np.random.default_rng(59)
    x = rng.normal(size=(11, 6))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    target = np.arange(4)
    draws = np.array([[10, 4, 6], [4, 8, 9], [6, 8, 5]])
    expected = [(x[target] @ x[draw].T).max() for draw in draws]
    np.testing.assert_allclose(draw_maxima(x, target, draws), expected)


def test_mutual_counts():
    # The last row ties the first across blocks. Only the first is reciprocal.
    a = np.eye(4)[[0, 1, 2, 0]]
    b = np.eye(4)
    b[2] = [0, 0, .8, .6]
    ay, by = np.array([4, 4, 5, 6]), np.array([2, 2, 7, 8])
    for block in (1, 3, 10):
        counts = mutual_counts(a, ay, b, by, [.8, .81, 1.], block)
        np.testing.assert_array_equal(counts, [[3, 2], [2, 1], [2, 1]])


def test_omit_cifar():
    # Exclude component heads and select the best control on the two-domain mean.
    names = ['mix', 'graph', 'pairs', 'ref', 'eol']
    values = {'cifarfs': np.array([.8, .9, .8, .4, .8]),
              'fc100': np.array([.6, .9, .7, .6, .3]),
              'mini': np.array([.7, .9, .7, .6, .5])}
    rows = {r['omitted']: r for r in omit_cifar(values, names)}
    assert rows['cifarfs']['control'] == 'ref'
    assert rows['fc100']['control'] == 'eol'
    np.testing.assert_allclose([rows[d]['gain'] for d in ('cifarfs', 'fc100')], [.05, .1])
