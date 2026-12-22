import torch
from purchase import reveal,decision


def test_reveal():
    ids=torch.tensor([[3,2],[0,2]])
    y=torch.tensor([[2,1,2,0],[1,1,2,3]])
    m=reveal(y,ids,4)
    assert m.shape==(2,4,4)
    assert torch.equal(m.sum(-1),torch.tensor([[0,0,1,1],[1,0,1,0]]))
    assert m[0,3,0]==1 and m[1,2,2]==1
    alt=y.clone()
    alt[m.sum(-1)==0]=0
    assert torch.equal(m,reveal(alt,ids,4))


def test_unconditional():
    m=torch.eye(3)[None].repeat(2,1,1)
    m[1,1:]=0
    logits=3*torch.eye(3)[None].repeat(2,1,1)
    values=decision(logits,m,torch.arange(3))
    torch.testing.assert_close(values,torch.tensor([[1.,0.],[2/3,2.]]))
