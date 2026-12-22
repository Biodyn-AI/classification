import torch
from fair import pack
from stability import decisions


def test_nested():
    torch.manual_seed(7)
    m=pack(4,5,1,25,'cpu')
    logits={key:torch.randn(3,4,50,10) for key in ('graph','pairs','ref')}
    scores=decisions(logits,m)
    assert len(scores)==9
    assert (scores['masked'][:,:,5:]<-100).all()
    assert torch.allclose(scores['mix'],sum(scores[f'mix_{i}'] for i in range(3))/3,atol=2.e-6)
    assert torch.equal(scores['mix'][:,:,6],scores['mix'][:,:,9])
