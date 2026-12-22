import numpy as np
from evidence import contrast, budget_terms


def test_identical_groups():
    a=np.array([[[1.,2.],[1.,2.]],[[2.,2.],[2.,2.]]])
    mean,lo,hi=contrast([a,a])
    np.testing.assert_allclose(mean,[1.5,2])
    assert lo[0]<mean[0]<hi[0] and lo[1]==hi[1]==mean[1]


def test_naming_floor():
    trials=np.array([[.2,0],[.5,3],[.6,1]])
    acc,floor,remaining=budget_terms(trials,5).T
    np.testing.assert_allclose(floor,[0,.4,0])
    np.testing.assert_allclose(acc+floor+remaining,1.)
