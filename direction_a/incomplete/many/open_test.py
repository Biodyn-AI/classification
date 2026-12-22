"""Exploratory open-set comparison on full query batches from the three DINOv2 test splits."""
import time
import numpy as np
import torch
from evaluate import DINO,normalize,one_hot,load_models
from oslo import open_scores,centers
from rivals import eol


def metrics(known,novelty,t):
    # Every task has the same number of known and unknown query examples.
    # Compare every known with every unknown. Count ties with probability 1/2.
    pos=t>=known.size(-1)
    neg=~pos
    winners=known==known.amax(-1,keepdim=True)
    truth=t.masked_fill(pos,0)
    right=winners.gather(-1,truth[:,:,None]).squeeze(-1)/winners.sum(-1)
    right=right[neg].view(len(t),-1)
    margin=novelty[pos].view(len(t),1,-1)-novelty[neg].view(len(t),-1,1)
    credit=(margin>0)+.5*(margin==0)
    return torch.stack([right.mean(1),credit.mean((1,2)),(right*credit.mean(-1)).mean(1)],1)


def tasks(y,test,rng,batch):
    candidates=[np.flatnonzero((~test)&(y==j)) for j in range(20)]
    queries=[np.flatnonzero(test&(y==j)) for j in range(20)]
    support=[]
    targets=[]
    truth=[]
    for _ in range(batch):
        classes=rng.permutation(20)
        support.append([rng.choice(candidates[j],5,replace=False) for j in classes[:10]])
        # Shuffle before splitting into folds. No true labels determine fold memberships.
        order=rng.permutation(100)
        targets.append(np.concatenate([rng.choice(queries[j],5,replace=False) for j in classes])[order])
        truth.append(order//5)
    return np.stack(support),np.stack(targets),np.stack(truth)


def supervised(batch,shots,n,device):
    ids=torch.arange(10,device=device).repeat_interleave(shots)
    m=one_hot(ids,20).float().expand(batch,-1,-1)
    return torch.nn.functional.pad(m,(0,0,0,n))


def full_batch(support,queries,shots):
    x=torch.cat([support,queries],1)
    x=normalize(x-x.mean(1,keepdim=True),dim=-1)
    z=x[:,support.size(1):]
    m=supervised(len(x),shots,100,x.device)[:,:,:10]
    g,c=x@x.mT,z@x.mT
    scores=open_scores(g,c,m)
    scores['eol']=eol(x,z,m,m.sum(1,keepdim=True)>0,1-m.sum(2,keepdim=True))
    proto=c@centers(g,m)[0]
    scores['centroid']=proto,-proto.amax(-1)
    scores['knn3']=proto,(2-2*c[:,:,:support.size(1)].topk(3,-1).values).clamp_min(0).sqrt().mean(-1)
    return scores


def folded(support,queries,shots,nets):
    m=supervised(len(support),shots,80,support.device)
    folds={'wide_mix':[],'wide_six':[]}
    for start in range(0,100,20):
        x=torch.cat([support,queries[:,:start],queries[:,start+20:]],1)
        center=x.mean(1,keepdim=True)
        x=normalize(x-center,dim=-1)
        z=normalize(queries[:,start:start+20]-center,dim=-1)
        g,c=x@x.mT,z@x.mT
        def mean(key):
            models=nets['wide_'+key]
            return sum(net(g,c,m) for net in models)/len(models)
        folds['wide_mix'].append((mean('graph')+mean('pairs'))/2)
        folds['wide_six'].append(mean('ref'))
    scores={}
    for name,pieces in folds.items():
        logits=torch.cat(pieces,1)
        known=logits[:,:,:10]
        # Score the event of any unsupported class rather than a particular ID.
        scores[name]=known,logits[:,:,10:].logsumexp(-1)-known.logsumexp(-1)
    return scores


@torch.inference_mode()
def run():
    start=time.monotonic()
    nets=load_models('cuda')
    rng=np.random.default_rng(108723)
    archive={'domains':DINO,'shots':[1,5],'metrics':['known_accuracy','auc','oscr']}
    for d in DINO:
        with np.load(d+'.npz') as raw:
            x,y,test=raw['x'],raw['y'],raw['test']
        records=[]
        for i in range(20):
            ix,iz,t=tasks(y,test,rng,32)
            t=torch.tensor(t,device='cuda')
            queries=normalize(torch.tensor(x[iz],device='cuda',dtype=torch.float32),dim=-1)
            cells=[]
            for shots in (1,5):
                support=normalize(torch.tensor(x[ix[:,:,:shots]],device='cuda',dtype=torch.float32).flatten(1,2),dim=-1)
                scores=full_batch(support,queries,shots)
                scores.update(folded(support,queries,shots,nets))
                assert archive.setdefault('names',tuple(scores))==tuple(scores)
                cells.append(torch.stack([metrics(*v,t) for v in scores.values()],1))
            records.append(torch.stack(cells,1))
        archive[d]=torch.cat(records).cpu().numpy()
        assert np.isfinite(archive[d]).all()
        print(d,round(time.monotonic()-start,1),flush=True)
    np.savez_compressed('open.npz',**archive)


if __name__=='__main__':
    run()
