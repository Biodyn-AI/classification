import numpy as np
import torch
from evaluate import groups,episodes,measure,tie


def test_disjoint():
    x=np.arange(39*2).reshape(39,2)
    for hard in (True,False):
        split=np.stack(list(groups(x,10,hard)))
        assert split.shape==(3,10) and len(np.unique(split))==30


def test_sampling():
    rng=np.random.default_rng(99)
    y=np.repeat(np.arange(20),40)
    x=rng.normal(size=(len(y),8))
    test=np.tile(np.arange(40)>=25,20)
    for cid,ix,t,lookup in episodes(x,y,test,'mini',20,False,4):
        assert len(t)==200 and test[t].all() and len(set(t))==200
        assert np.all(np.bincount(lookup[y[t]])==10)
        for key,b in [('random',20),('double',40),('one_pool',20),('five_pool',100)]:
            queue=ix[key]
            assert queue.shape==(4,120) and not test[queue].any()
            assert all(len(set(row))==120 for row in queue)
            if key.endswith('_pool'):
                assert np.array_equal(ix[key[:-5]],queue[:,:b])
                assert all(np.all(np.bincount(y[row[:b]])==b//20) for row in queue)
        assert np.array_equal(ix['random'],ix['double'])


def test_ties():
    missing=torch.tensor([[False,True,True,False]])
    logits=torch.tensor([[[1.,0.,0.,0.],[0.,1.,3.,1.],[2.,1.,3.,0.],[0.,0.,0.,3.]]])
    scores=tie(logits,missing)
    actual=measure(torch.stack([scores]),missing,torch.arange(4))
    torch.testing.assert_close(actual,torch.tensor([[[17/24,5/6,5/12,0.,1.]]]))
