from pathlib import Path
import numpy as np
import pytest
import torch
from torch.nn.functional import normalize,one_hot
from networks import Graph,PairNet
from predict import fit,decide


def test_matches_six_direct_evaluations():
    rng=np.random.default_rng(116)
    pool=rng.normal(size=(120,48)).astype('float32')
    queries=rng.normal(size=(8,48)).astype('float32')
    labels=rng.integers(20,size=20)
    forecast=fit(pool,np.arange(20),labels,classes=20)
    x=normalize(torch.from_numpy(pool)[None],dim=-1)
    z=normalize(torch.from_numpy(queries)[None],dim=-1)
    center=x.mean(1,keepdim=True)
    x,z=normalize(x-center,dim=-1),normalize(z-center,dim=-1)
    m=torch.zeros(1,120,20)
    m[0,:20]=one_hot(torch.from_numpy(labels),20)
    with torch.inference_mode():
        scores=[]
        for key,arch in [('graph',Graph),('pairs',PairNet)]:
            for seed in (149,157,167):
                net=arch()
                file=Path(__file__).with_name(f'many_wide_{key}_{seed}.pt')
                net.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
                scores.append(net.eval()(x@x.mT,z@x.mT,m)[0])
        expected=(torch.stack(scores).mean(0)+.1*(m.sum(1)==0)).softmax(-1)
        np.testing.assert_allclose(forecast(queries),expected.numpy(),atol=2.e-6)


@pytest.mark.parametrize('k,n',[(5,60),(20,120),(50,120)])
def test_missing_names_and_independent_queries(k,n):
    rng=np.random.default_rng(k)
    x,z=rng.normal(size=(n,40)),rng.normal(size=(131,40))
    ids=rng.choice(n,k,replace=False)
    y=rng.integers(k-2,size=k)
    f=fit(x,ids,y,classes=k)
    p=f(z)
    assert p.shape==(len(z),k)
    np.testing.assert_allclose(p.sum(1),1.,atol=1.e-6)
    np.testing.assert_array_equal(p[:,-1],p[:,-2])
    np.testing.assert_allclose(p[127:129],f(z[127:129]),atol=3.e-6)
    assert (p[:,-1]>=f(z,missing_offset=0)[:,-1]).all()
    g=fit(x[::-1].copy(),n-1-ids,k-1-y,classes=k)
    np.testing.assert_allclose(p[:3],g(z[:3])[:,::-1],atol=8.e-6)


def test_complete_support_and_checks():
    x=np.random.default_rng(60).normal(size=(20,40))
    f=fit(x,range(20),range(20),classes=20)
    np.testing.assert_array_equal(f(x[:2]),f(x[:2],missing_offset=3.0))
    for ids,y,k in [([1,1],[1,1],20),([-1],[1],20),([1],[20],20),([2,4],[1],20),([1],[1],2.5)]:
        with pytest.raises(ValueError):
            fit(x,ids,y,classes=k)
    with pytest.raises(ValueError):
        f(x[:,:30])
    with pytest.raises(ValueError):
        f(x,missing_offset=np.nan)
    p=np.tile([0.,.5,.5],(1000,1))
    choices=decide(p,np.random.default_rng(42))
    assert set(choices)=={1,2} and abs(choices.mean()-1.5)<.05


def test_selection():
    from predict import choose
    rng=np.random.default_rng(108)
    pool=rng.normal(size=(120,48)).astype('float32')
    ids=choose(pool,25)
    assert np.array_equal(ids[:20],choose(pool,20))
    x=pool/np.linalg.norm(pool,axis=1,keepdims=True)
    x-=x.mean(0)
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    kernel=np.exp((x@x.T-1)/.25)
    chosen=[]
    for j in ids:
        options=[(kernel[chosen+[i]].max(0).sum(),i) for i in range(len(x)) if i not in chosen]
        assert max(options)[1]==j
        chosen.append(j)
    for budget in (0,-1,len(pool)+1,1.3):
        with pytest.raises(ValueError):
            choose(pool,budget)
