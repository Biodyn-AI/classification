"""Exploratory label placement on the same candidate pools, keeping all draws."""
import sys
import time
import numpy as np
import torch
from evaluate import DINO,NEW,episodes,prepare,load_models,tie,measure,one_hot
from acquisition_net import policy,load_policy
from acquisition_controls import select,greedy


def reveal(y,ids,k):
    assert (ids.sort(1).values.diff(dim=1)>0).all()
    m=torch.zeros(*y.shape,k,device=y.device)
    m.scatter_(1,ids[:,:,None].expand(-1,-1,k),one_hot(y.gather(1,ids),k).float())
    return m


def decision(logits,m,t):
    missing=m.sum(1)==0
    score=tie(logits,missing)+.1*missing[:,None,:]
    acc=measure(score[None],missing,t)[:,0,0]
    return torch.stack([acc,missing.sum(1)],-1)


def acquisitions(x,k,b,nets):
    picks=select(x,b)
    for sigma in (1.,.5,.25):
        kernel=((x@x.mT-1)/sigma**2).exp()
        picks[f'maxherding{sigma}']=greedy(kernel,b,True)
    picks['gain_only']=policy(x,b,nets,k,bonus=0.)
    picks['gain_coverage']=policy(x,b,nets,k)
    return picks


def compare(x,z,m,nets,t):
    g,c=x@x.mT,z@x.mT
    def mean(key):
        models=nets['wide_'+key]
        return sum(net(g,c,m) for net in models)/len(models)
    scores=(mean('graph')+mean('pairs'))/2
    return {'mix':decision(scores,m,t),'six':decision(mean('ref'),m,t)}


@torch.inference_mode()
def run(stage):
    start=time.monotonic()
    k=int(stage[4:])
    domains=DINO if stage=='dino20' else NEW
    draws=96 if stage=='dino20' else 32
    nets=load_models('cuda')
    learned=load_policy('cuda')
    torch.manual_seed(87631)
    budgets=(20,40) if k==20 else (k,)
    archive={'domains':domains,'budgets':budgets}
    for d in domains:
        with np.load(d+'.npz') as raw:
            x,y,test=raw['x'],raw['y'],raw['test']
        records=[]
        for cid,ix,target,lookup in episodes(x,y,test,d,k,stage=='hard20',draws):
            t=torch.tensor(lookup[y[target]],device='cuda')
            parts=[]
            for queue in np.split(ix['random'],draws//32):
                pool,z,_=prepare(x,y,queue,target,lookup,k,0,'cuda')
                cells=[]
                for b in budgets:
                    picks=acquisitions(pool,k,b,learned)
                    scores={}
                    labels=torch.tensor(lookup[y[queue]],device='cuda')
                    for key,ids in picks.items():
                        m=reveal(labels,ids,k)
                        for head,metrics in compare(pool,z,m,nets,t).items():
                            scores[head+'_'+key]=metrics
                    cells.append(torch.stack(list(scores.values()),1))
                    assert archive.setdefault('names',tuple(scores))==tuple(scores)
                parts.append(torch.stack(cells,1))
            records.append(torch.cat(parts))
            if cid%10==0:
                print(stage,d,cid,round(time.monotonic()-start,1),flush=True)
        archive[d]=torch.stack(records).cpu().numpy()
        assert np.isfinite(archive[d]).all()
    np.savez_compressed('buy_'+stage+'.npz',**archive)
    print(stage,'done',round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    run(sys.argv[1])
