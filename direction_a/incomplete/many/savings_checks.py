import torch
from savings import reorder


def test_reorder():
    ids=torch.tensor([[3,2],[0,2]])
    x=torch.eye(4)[None].repeat(2,1,1)
    y=torch.tensor([[2,1,2,0],[1,1,2,3]])
    pool,m=reorder(x,y,ids,4)
    torch.testing.assert_close(pool.argmax(-1),torch.tensor([[3,2,0,1],[0,2,1,3]]))
    assert m[:,2:].sum()==0
    assert torch.equal(m[:,:2].argmax(2),y.gather(1,ids))
