import numpy as np
from review_analysis import break_down


def test_permutation_decomposition():
    # 1 group, 2 pools, 5 assignments and 2 classifiers
    variants = np.array([[[[.7,.6]]+[[.6,.5]]*4, [[.5,.4]]+[[.5,.5]]*4]])
    random = np.array([[[.4,.4],[.4,.3]]])
    values = break_down(variants, random)
    np.testing.assert_allclose(values[0,0,:,3], [.1,.1])
    np.testing.assert_allclose(values[0,1,:,3], [0.,-.1])
    np.testing.assert_allclose(values[...,3]+values[...,4], values[...,5])
    np.testing.assert_allclose(values[0,1,:,5], [.1,.1])


def test_replay_discrepancies_do_not_cancel():
    from review_analysis import replay_errors

    signed = [np.array([[[.005, 0.], [-.005, 0.]]]), np.zeros((1, 2, 2))]
    domain, worst, mean = replay_errors(signed)
    np.testing.assert_allclose(domain, [0., 0.])
    np.testing.assert_allclose(worst, [.005, 0.])
    np.testing.assert_allclose(mean, [.0025, 0.])
