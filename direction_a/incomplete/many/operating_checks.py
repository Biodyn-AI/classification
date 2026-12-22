import numpy as np
from operating import frontier


def test_frontier():
    margin=np.array([4.,1.,3.,1.,0.])
    unseen=np.array([1,1,0,0,0],bool)
    correct=np.array([0.,0.,1.,0.,1.])
    best,recall=frontier(margin,unseen,correct,2,.5)
    assert best==.5
    np.testing.assert_allclose(recall,.75)
