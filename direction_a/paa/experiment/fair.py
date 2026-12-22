"""Equal information open-set comparisons and two supplementary fixed-ID controls."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize,one_hot
from evaluate import DINO,NEW,episodes,prepare,measure
from controls import open_scores,centers,apply,bucket,cut
from train_many import SEEDS,MODELS,bank,sample
from rivals import eol
from open_test import metrics,tasks
from recent import recent


def load(device):
    nets={}
    for key,arch in MODELS.items():
        nets[key]=[]
        seeds=SEEDS+(173,179,181) if key=='ref' else SEEDS
        for seed in seeds:
            model=arch()
            model.load_state_dict(torch.load(f'many_wide_{key}_{seed}.pt',map_location='cpu',weights_only=True))
            nets[key].append(model.eval().to(device))
    return nets


def sample_standard(y,rng,batch):
    by_class=[np.flatnonzero(y==k) for k in range(20)]
    support,query,truth=[],[],[]
    for _ in range(batch):
        classes=rng.permutation(20)[:10]
        rows=np.stack([rng.choice(by_class[k],20,replace=False) for k in classes])
        order=rng.permutation(150)
        support.append(rows[:5,:5])
        query.append(rows[:,5:].ravel()[order])
        truth.append(order//15)
    return np.stack(support),np.stack(query),np.stack(truth)


def pack(batch,known,shots,unpaid,device):
    ids=torch.arange(known,device=device).repeat_interleave(shots)
    m=one_hot(ids,2*known).float().expand(batch,-1,-1)
    return torch.nn.functional.pad(m,(0,0,0,unpaid))


def pool_score(model,g,m,b):
    # The frozen classifiers normally return the independent query states only.
    # Capture the same last hidden layer for unpaid rows, with diagonal masked.
    n=g.size(1)
    cache={}
    def capture(name):
        def remember(module,inputs,out):
            cache[name]=out[:,:n]
        return remember
    layers={'state':model.rounds[-1]} if hasattr(model,'rounds') else {'state':model.local,'links':model.edge}
    handles=[layer.register_forward_hook(capture(key)) for key,layer in layers.items()]
    try:
        model(g,torch.zeros_like(g[:,:1]),m)
    finally:
        for handle in handles:
            handle.remove()
    state=cache['state']
    h=state[:,b:]
    if 'links' not in cache:
        return model.score(h).squeeze(-1)
    # Mirror PairNet.finish on the unpaid pool rows, not their duplicate copies.
    edge,weight=cache['links'].unbind(-1)
    diag=torch.eye(n,device=g.device)
    off=g-diag
    scale=(off.square().mean((1,2),keepdim=True)+.001).sqrt()
    p=edge.sigmoid().masked_fill(diag.bool(),0.)
    focus=weight.masked_fill(diag.bool(),-torch.inf).softmax(-1)
    parts=[h,h.mean(2,keepdim=True).expand_as(h),h.amax(2,keepdim=True).expand_as(h)]
    for kernel in (p/(n/m.size(-1)),focus,off/(scale*(n+4)**.5)):
        parts.append((kernel[:,b:]@state.flatten(2)).reshape_as(h))
    return model.finish(torch.cat(parts,-1)).squeeze(-1)


def transductive(x,m,b,nets):
    g=x@x.mT
    scores={}
    for key,models in nets.items():
        if key=='ref':
            cross=(g-torch.eye(g.size(-1),device=x.device))[:,b:]
            parts=[model(g,cross,m) for model in models]
        else:
            parts=[pool_score(model,g,m,b) for model in models]
        scores[key]=sum(parts)/len(parts)
    scores['mix']=(scores['graph']+scores['pairs'])/2
    return scores


def controls(x,z,m,k,b):
    valid=m[:,:,:k]
    g,c=x@x.mT,z@x.mT
    scores=open_scores(g,c,valid)
    scores['eol']=eol(x,z,valid,valid.sum(1,keepdim=True)>0,1-valid.sum(2,keepdim=True))
    proto=c@centers(g,valid)[0]
    scores['centroid']=proto,-proto.amax(-1)
    scores['knn3']=proto,(2-2*c[:,:,:b].topk(3,-1).values).clamp_min(0).sqrt().mean(-1)
    scores.update(recent(x,z,valid))
    return scores


def joined(scores,logits,k):
    for name,value in logits.items():
        supported=value[:,:,:k]
        scores[name]=supported,value[:,:,k:].logsumexp(-1)-supported.logsumexp(-1)
    return scores


def compare(support,q,shots,nets,full):
    b=support.size(1)
    k=b//shots
    m=pack(len(q),k,shots,q.size(1) if full else 80,q.device)
    if full:
        x=torch.cat([support,q],1)
        x=normalize(x-x.mean(1,keepdim=True),dim=-1)
        return joined(controls(x,x[:,b:],m,k,b),transductive(x,m,b,nets),k)
    folds={}
    for start in range(0,100,20):
        x=torch.cat([support,q[:,:start],q[:,start+20:]],1)
        center=x.mean(1,keepdim=True)
        x=normalize(x-center,dim=-1)
        z=normalize(q[:,start:start+20]-center,dim=-1)
        g,c=x@x.mT,z@x.mT
        logits={key:sum(net(g,c,m) for net in group)/len(group) for key,group in nets.items()}
        logits['mix']=(logits['graph']+logits['pairs'])/2
        for key,pair in joined(controls(x,z,m,k,b),logits,k).items():
            folds.setdefault(key,[]).append(pair)
    return {key:tuple(torch.cat(parts,1) for parts in zip(*seq)) for key,seq in folds.items()}


@torch.no_grad()
def open_run(full):
    start=time.monotonic()
    nets=load('cuda')
    rng=np.random.default_rng(433819 if full else 108723)
    batch=20 if full else 16
    archive={'domains':DINO,'shots':[1,5],'metrics':['known_accuracy','auc','oscr']}
    for d in DINO:
        with np.load(d+'.npz') as raw:
            x,y,test=raw['x'],raw['y'],raw['test']
        records=[]
        for i in range(30 if full else 40):
            ix,iz,t=sample_standard(y,rng,batch) if full else tasks(y,test,rng,batch)
            t=torch.tensor(t,device='cuda')
            q=normalize(torch.tensor(x[iz],device='cuda',dtype=torch.float32),dim=-1)
            cells=[]
            for shots in (1,5):
                s=normalize(torch.tensor(x[ix[:,:,:shots]],device='cuda',dtype=torch.float32).flatten(1,2),dim=-1)
                scores=compare(s,q,shots,nets,full)
                assert archive.setdefault('names',tuple(scores))==tuple(scores)
                cells.append(torch.stack([metrics(*v,t) for v in scores.values()],1))
            records.append(torch.stack(cells,1))
            if i%5==0:
                assert torch.isfinite(records[-1]).all()
                print(d,i,round(time.monotonic()-start,1),flush=True)
        archive[d]=torch.cat(records).cpu().numpy()
        assert np.isfinite(archive[d]).all()
    np.savez_compressed('standard.npz' if full else 'fold.npz',**archive)


@torch.no_grad()
def calibrate():
    torch.manual_seed(28193)
    source=bank('wide')
    parts={}
    for i in range(15):
        x,z,m,t,_=sample(source,48,20,120,20,shots=4,noise=False)
        for pool,q,paid in zip(x.chunk(3),z.chunk(3),m.chunk(3)):
            miss=paid.sum(1)==0
            r=miss.sum(1,keepdim=True)
            for key,(scores,novel) in recent(pool,q,paid).items():
                logits=scores.masked_fill(miss[:,None,:],-torch.inf)
                top=logits==logits.amax(-1,True)
                credit=top.gather(2,t[None,:,None].expand(len(pool),-1,-1)).squeeze(2)/top.sum(-1)
                gain=miss[:,t].float()/r.clamp_min(1)-credit
                parts.setdefault(key,[]).append(torch.stack([novel,gain,r.expand_as(novel)],2).reshape(-1,3))
    table={}
    for key,values in parts.items():
        rows=torch.cat(values)
        rows=rows[rows[:,2]>0]
        bins=bucket(rows[:,2])
        table[key]=[]
        for j in range(6):
            dist=(bins-j).abs()
            cell=rows[dist<=dist.kthvalue(400).values]
            table[key].append(cut(cell[:,0],cell[:,1]))
    Path('recent_cuts.json').write_text(json.dumps(table,indent=2)+'\n')


@torch.no_grad()
def fixed():
    cuts={key:torch.tensor(value,device='cuda') for key,value in json.loads(Path('recent_cuts.json').read_text()).items()}
    archive={'domains':NEW}
    for d in NEW:
        with np.load(d+'.npz') as raw:
            x,y,test=raw['x'],raw['y'],raw['test']
        groups=[]
        for _,ix,target,lookup in episodes(x,y,test,d,20,False,32):
            t=torch.tensor(lookup[y[target]],device='cuda')
            parts=[]
            for queue in np.split(ix['random'],2):
                pool,z,m=prepare(x,y,queue,target,lookup,20,20,'cuda')
                scores=recent(pool,z,m)
                assert archive.setdefault('names',tuple(scores))==tuple(scores)
                predictions=torch.stack([apply(logits,novelty,m,cuts[key]) for key,(logits,novelty) in scores.items()])
                parts.append(measure(predictions,m.sum(1)==0,t))
            groups.append(torch.cat(parts))
        archive[d]=torch.stack(groups).cpu().numpy()
        assert np.isfinite(archive[d]).all()
        print(d,flush=True)
    np.savez_compressed('recent_fixed.npz',**archive)


if __name__=='__main__':
    {'calibrate':calibrate,'fixed':fixed,'standard':lambda:open_run(True),'fold':lambda:open_run(False)}[sys.argv[1]]()
