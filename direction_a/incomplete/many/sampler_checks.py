import torch
from torch.nn.functional import normalize


def test_shapes():
    from train_many import sample
    rows=normalize(torch.randn(54,48,32),dim=-1)
    for k,n,budget in [(5,60,5),(10,120,20),(20,120,40),(30,120,30)]:
        x,z,m,t,y=sample((rows,[15,39]),4,k,n,budget,shots=2,noise=False)
        assert x.shape==(4,n,32) and z.shape==(4,2*k,32)
        assert m.shape==(4,n,k) and (m.sum((1,2))==budget).all()
        assert torch.equal(m[:,:budget].argmax(2),y[:,:budget])
        assert (torch.bincount(t)==2).all() and (z@x.mT).max()<.99999
