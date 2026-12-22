import torch


def test_cut_exact():
    from controls import cut
    s=torch.tensor([1.,1.,3.,5.,4.,5.])
    reward=torch.tensor([.1,-.8,-1.,.5,.4,.5])
    v=cut(s,reward)
    assert reward[s>v].sum()==max(reward[s>t].sum() for t in torch.arange(-1.,7.,.5))


def test_ridge_reference():
    from controls import ridge
    from torch.nn.functional import normalize,one_hot
    x=normalize(torch.randn(3,60,24),dim=2)
    z=normalize(torch.randn(3,13,24),dim=2)
    m=one_hot(torch.randint(10,(3,14)),10).float()
    a=x[:,:14]
    b=torch.linalg.solve(a.mT@a+.25*torch.eye(24),a.mT@m)
    expected=z@b
    actual=ridge(a@a.mT,z@a.mT,m,.25)
    torch.testing.assert_close(actual,expected,atol=2.e-6,rtol=1.e-5)


def test_all_controls_are_inductive():
    from controls import detectors
    from torch.nn.functional import normalize,one_hot
    x=normalize(torch.randn(3,32,24),dim=2)
    z=normalize(torch.randn(3,11,24),dim=2)
    m=one_hot(torch.randint(7,(3,32)),10).float()
    m[:,10:]=0
    a=detectors(x,z,m,10)
    b=detectors(x,z[:,:1],m,10)
    for k,(logits,score) in a.items():
        assert torch.isfinite(logits).all() and torch.isfinite(score).all()
        torch.testing.assert_close(logits[:,:1],b[k][0],atol=1.e-5,rtol=2.e-5)
        torch.testing.assert_close(score[:,:1],b[k][1],atol=1.e-5,rtol=2.e-5)
