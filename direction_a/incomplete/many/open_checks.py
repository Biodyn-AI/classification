import torch
from open_test import metrics


def test_oscr():
    # The first two inputs are from supported IDs. Only the first is recognized.
    known=torch.tensor([[[3.,1.],[2.,1.],[2.,1.],[1.,2.]]])
    t=torch.tensor([[0,1,2,3]])
    novelty=torch.tensor([[0.,2.,0.,1.]])
    actual=metrics(known,novelty,t)
    torch.testing.assert_close(actual,torch.tensor([[.50,.375,.375]]))
    torch.testing.assert_close(metrics(known,novelty*0,t),torch.tensor([[.50,.5,.25]]))
