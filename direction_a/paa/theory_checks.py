from itertools import product,combinations
import numpy as np
from budgets import missing_risk,bounds,finite_risk


def loss(draw,k):
    return max(0,k-1-len(set(draw)))/k


def test_replacement():
    for k in range(2,7):
        a=missing_risk(k,250)
        for b in range(6):
            exact=np.mean([loss(seq,k) for seq in product(range(k),repeat=b)])
            np.testing.assert_allclose(a[b],exact,atol=1.e-12)
        if k>=3:
            low,high=bounds(k,250)
            assert np.all(low<=a+1.e-12) and np.all(a<=high+1.e-12)


def test_finite():
    for counts in [[0,0,2,4],[1,1,1],[2,2,2,2],[5,1,3]]:
        labels=np.repeat(np.arange(len(counts)),counts)
        risk=finite_risk(counts)
        for b in range(len(labels)+1):
            exact=np.mean([loss(seq,len(counts)) for seq in combinations(labels,b)])
            np.testing.assert_allclose(risk[b],exact,atol=1.e-12)


def test_finite_bounds():
    from budgets import finite_bounds
    for counts in [[0,0,1,7],[1,1,1],[2,4,0],[1,2,3,4,5]]:
        for b,exact in enumerate(finite_risk(counts)):
            lo,hi=finite_bounds(counts,b)
            assert hi/2-1.e-14<=lo<=exact+1.e-14 and exact<=hi+1.e-14


def test_transition_examples():
    from scipy.optimize import brentq
    lam=brentq(lambda z:z-1+np.exp(-z)-1,0,2)
    for k,exact,estimate in [(20,46,47.7),(100,397,399.5),(500,2799,2802.0)]:
        risk=missing_risk(k,exact)
        assert risk[-1]<=1/k<risk[-2]
        assert round(k*np.log(k/lam),1)==estimate
