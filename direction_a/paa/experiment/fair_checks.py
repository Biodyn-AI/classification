import torch
import numpy as np
from fair import sample_standard,transductive,pack
from networks import PairNet,Graph,Residual


def test_standard():
    y=np.repeat(np.arange(20),100)
    ix,iz,t=sample_standard(y,np.random.default_rng(42),10)
    assert ix.shape==(10,5,5) and iz.shape==(10,150)
    for ids,q,truth in zip(ix,iz,t):
        assert len(set(ids.flat)|set(q))==175
        assert np.all(np.bincount(truth)==15)
        assert np.all(y[ids]==y[ids[:,:1]])
        assert np.all(y[q][truth<5]==y[ids[:,0]][truth[truth<5]])
        assert not set(y[q][truth>=5])&set(y[ids.flat])


def test_transductive():
    torch.manual_seed(200)
    x=torch.nn.functional.normalize(torch.randn(2,30,64),dim=-1)
    m=pack(2,5,1,25,'cpu')
    nets={'graph':[Graph()],'pairs':[PairNet()],'ref':[Residual()]}
    p=torch.randperm(25)
    for name,pred in transductive(x,m,5,nets).items():
        assert pred.shape==(2,25,10) and torch.isfinite(pred).all()
        alternate=transductive(torch.cat((x[:,:5],x[:,5:][:,p]),1),m,5,nets)[name]
        torch.testing.assert_close(pred[:,p],alternate,atol=2.e-5,rtol=3.e-5)
        torch.testing.assert_close(pred[:,:,5],pred[:,:,9])
