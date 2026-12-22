"""Variable-way classification from frozen embeddings and an incomplete label set."""
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize
from networks import Graph,PairNet


@torch.inference_mode()
def fit(pool,indices,labels,*,classes):
    """Build a CPU predictor. Class IDs run from 0 to classes-1, including missing IDs."""
    if not isinstance(classes,(int,np.integer)) or classes<2:
        raise ValueError('Specify the total number of classes as an integer of at least two.')
    k=int(classes)
    x=torch.as_tensor(pool,dtype=torch.float32,device='cpu')
    ids,y=np.asarray(indices),np.asarray(labels)
    if x.ndim!=2 or len(x)<2 or not x.shape[1] or not torch.isfinite(x).all():
        raise ValueError('Use at least two rows of finite features from the same encoder.')
    if ids.ndim!=1 or ids.shape!=y.shape or not len(ids) or len(np.unique(ids))!=len(ids):
        raise ValueError('Supply one label for each unique paid index.')
    if ids.dtype.kind not in 'iu' or ids.min()<0 or ids.max()>=len(x):
        raise ValueError('Each index must be an integer in the pool.')
    if y.dtype.kind not in 'iu' or y.min()<0 or y.max()>=k:
        raise ValueError('Labels must be integer IDs from 0 through classes-1.')

    families=[]
    for key,arch in [('graph',Graph),('pairs',PairNet)]:
        nets=[]
        for seed in (149,157,167):
            path=Path(__file__).with_name(f'many_wide_{key}_{seed}.pt')
            net=arch()
            net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
            nets.append(net.eval())
        families.append(nets)
    m=x.new_zeros(1,len(x),k)
    m[0,ids.astype('int64'),y.astype('int64')]=1.
    missing=m.sum(1)==0
    x=normalize(x,dim=1)
    center=x.mean(0)
    x=normalize(x-center,dim=1)
    g=(x@x.T)[None]

    @torch.inference_mode()
    def forecast(queries,*,missing_offset=.1):
        """Return softmax decision weights. A larger offset favors missing class IDs."""
        z=torch.as_tensor(queries,dtype=torch.float32,device='cpu')
        if z.ndim!=2 or z.shape[1]!=x.shape[1] or not torch.isfinite(z).all():
            raise ValueError('Provide a matrix of finite query features from the pool encoder.')
        if not isinstance(missing_offset,(float,int)) or not np.isfinite(missing_offset):
            raise ValueError('The offset must be a finite number.')
        chunks=[]
        for block in z.split(128):
            c=(normalize(normalize(block,dim=1)-center,dim=1)@x.T)[None]
            # Match evaluation order. Tie missing IDs before averaging the two families.
            scores=[]
            for nets in families:
                logits=sum(net(g,c,m)[0] for net in nets)/len(nets)
                value=(logits*missing).sum(1,keepdim=True)/missing.sum().clamp_min(1)
                scores.append(torch.where(missing,value,logits))
            chunks.append((sum(scores)/2+missing*missing_offset).softmax(-1))
        return torch.cat(chunks).numpy()
    return forecast


def decide(scores,rng):
    """Break ties uniformly among the highest scores using a NumPy random generator."""
    values=np.asarray(scores)
    return np.where(values==values.max(1,keepdims=True),rng.random(values.shape),-1.).argmax(1)


@torch.inference_mode()
def choose(pool,budget):
    """Choose one batch before acquiring labels, using Gaussian MaxHerding."""
    from acquisition_controls import greedy
    x=torch.as_tensor(pool,dtype=torch.float32,device='cpu')
    if x.ndim!=2 or len(x)<2 or not x.shape[1] or not torch.isfinite(x).all():
        raise ValueError('Use at least two rows of finite features from the same encoder.')
    if not isinstance(budget,(int,np.integer)) or not 1<=budget<=len(x):
        raise ValueError('Budget must be a positive integer no larger than the pool.')
    x=normalize(x,dim=1)
    x=normalize(x-x.mean(0),dim=1)
    kernel=((x@x.T-1)/.25).exp()
    return greedy(kernel[None],int(budget),True)[0].numpy()
