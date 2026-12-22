import torch
from acquisition_net import targets,policy,Acquisition


def test_targets():
    torch.manual_seed(48)
    b,n,k=3,7,3
    c=torch.randn(b,9,n)
    t=torch.arange(k).repeat(3)
    y=torch.randint(0,k,(b,n))
    for paid in (0,1,4):
        selected=torch.arange(n)[None,:].expand(b,n)<paid
        gain,novel=targets(c,t,y,selected,k)
        for i in range(b):
            def acc(ids):
                if not ids:
                    return 0.
                return (y[i,ids][c[i,:,ids].argmax(1)]==t).float().mean()
            ids=list(range(paid))
            for j in range(paid,n):
                assert bool(novel[i,j])==(y[i,j] not in y[i,ids])
                torch.testing.assert_close(gain[i,j],(acc(ids+[j])-acc(ids))*k)


def test_policy():
    torch.manual_seed(11)
    x=torch.nn.functional.normalize(torch.randn(4,20,7),dim=-1)
    model=Acquisition().eval()
    ids=policy(x,8,[model])
    p=torch.randperm(20)
    assert ids.shape==(4,8) and all(len(set(a.tolist()))==8 for a in ids)
    assert torch.equal(ids,p[policy(x[:,p],8,[model])])
