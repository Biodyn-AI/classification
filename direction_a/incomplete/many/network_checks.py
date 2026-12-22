import torch
from torch.nn.functional import normalize,one_hot


def sample(k,n=32):
    torch.manual_seed(k)
    x=normalize(torch.randn(2,n,32),dim=-1)
    z=normalize(torch.randn(2,7,32),dim=-1)
    m=one_hot(torch.randint(0,k-2,(2,n)),k).float()
    m[:,k:]=0
    return x@x.mT,z@x.mT,m


def test_variable_symmetry():
    from networks import Graph,PairNet,Residual
    for net in (Graph(),PairNet(),Residual()):
        for k in (3,7,10,20,31,50):
            g,c,m=sample(k,60)
            out=net(g,c,m)
            assert out.shape==(2,7,k) and torch.isfinite(out).all()
            torch.testing.assert_close(out[:,:,-1],out[:,:,-2])
            p=torch.randperm(60)
            torch.testing.assert_close(out[:,:1],net(g[:,p][:,:,p],c[:,:1,p],m[:,p].flip(2)).flip(2),atol=2.e-5,rtol=3.e-5)
        out.mean().backward()
        assert all(torch.isfinite(t.grad).all() for t in net.parameters())


def test_prior_preserved():
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).resolve().parent.parent/'advance'))
    from networks import Graph,PairNet
    import pairs,challenger
    for old,new in ((pairs.PairNet(),PairNet(False)),(challenger.Challenger(),Graph(False))):
        new.load_state_dict(old.state_dict())
        x=sample(5,60)
        torch.testing.assert_close(old(*x),new(*x),atol=1.e-6,rtol=1.e-6)
