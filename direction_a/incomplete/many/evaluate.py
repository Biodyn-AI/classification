"""Variable-way fixed-ID evaluation. No test feature enters a candidate graph."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize,one_hot
from controls import detectors,apply
from train_many import SEEDS,MODELS

HERE=Path(__file__).resolve().parent
NEW=('adversarial','tiny','nabirds','patents','products')
DINO=('cifarfs','fc100','mini')
PRIOR=('berlin','places','ledgar','dbpedia')
METRICS=('accuracy','detection','correct_name','false_alarm','known_accuracy')
OFFSETS=(-.3,0.,.1,.3,.6)


def groups(means,k,hard):
    rng=np.random.default_rng(921711)
    left=rng.permutation(len(means))
    while len(left)>=k:
        if hard:
            # Keep the random anchor. Group the closest remaining class means to it.
            scores=means[left[1:]]@means[left[0]]
            left=np.r_[left[0],left[1:][np.argsort(-scores,kind='stable')]]
            yield rng.permutation(left[:k])
        else:
            yield left[:k]
        left=left[k:]


def episodes(x,y,test,name,k,hard,draws):
    assert not set(map(bytes,x[~test])).intersection(map(bytes,x[test]))
    n=60 if k==5 else 120
    by_class=[np.flatnonzero((~test)&(y==j)) for j in range(y.max()+1)]
    means=np.stack([x[ix].astype(float).mean(0) for ix in by_class])
    means/=np.maximum(np.linalg.norm(means,axis=1,keepdims=True),1.e-10)
    domain=(NEW+DINO+PRIOR).index(name)
    for cid,classes in enumerate(groups(means,k,hard)):
        rng=np.random.default_rng([39117111,domain,k,int(hard),cid])
        lookup=np.full(len(means),-1)
        lookup[classes]=np.arange(k)
        target=np.concatenate([rng.choice(np.flatnonzero(test&(y==j)),10,replace=False) for j in classes])
        pool=np.flatnonzero((~test)&(lookup[y]>=0))
        assert len(pool)>=n
        queue=np.stack([rng.permutation(pool)[:n] for _ in range(draws)])
        ix={'random':queue,'double':queue}
        if name in DINO:
            for tag,shots in [('one',1),('five',5)]:
                rows=[]
                for _ in range(draws):
                    paid=rng.permutation(np.concatenate([rng.choice(by_class[j],shots,replace=False) for j in classes]))
                    other=rng.choice(np.setdiff1d(pool,paid),n-len(paid),replace=False)
                    rows.append(np.r_[paid,other])
                ix[tag+'_pool']=np.stack(rows)
                ix[tag]=ix[tag+'_pool'][:,:k*shots]
        yield cid,ix,target,lookup


def measure(logits,missing,t):
    # The query set contains exactly ten rows per class. Integrate over tied decisions.
    winner=logits==logits.amax(-1,keepdim=True)
    probability=winner/winner.sum(-1,keepdim=True)
    correct=probability.gather(-1,t[None,None,:,None].expand(*logits.shape[:-1],1)).squeeze(-1)
    novel=(probability*missing[:,None,:]).sum(-1)
    pos=missing[:,t]
    neg=~pos
    def conditional(value,mask):
        return (value*mask).sum(-1)/mask.sum(-1).clamp_min(1)
    return torch.stack([correct.mean(-1),conditional(novel,pos),conditional(correct,pos),
                        conditional(novel,neg),conditional(correct,neg)],-1).transpose(0,1)


def tie(logits,missing):
    absent=missing[:,None,:]
    value=(logits*absent).sum(-1,keepdim=True)/absent.sum(-1,keepdim=True).clamp_min(1)
    return torch.where(absent,value,logits)


def load_models(device):
    nets={}
    for size in ('short','wide','lift'):
        for arch,cls in MODELS.items():
            if size=='lift' and arch=='ref':
                continue
            key=f'{size}_{arch}'
            seeds=SEEDS+(173,179,181) if key=='wide_ref' else SEEDS
            nets[key]=[]
            for seed in seeds:
                if size=='lift':
                    net=cls(False)
                    file=HERE/f'short_{arch}_{seed}.pt'
                    if not file.exists():
                        file=HERE.parent/'advance'/file.name
                else:
                    net=cls()
                    file=HERE/f'many_{key}_{seed}.pt'
                net.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
                nets[key].append(net.to(device).eval())
    return nets


def learned(x,z,m,nets):
    g,c=x@x.mT,z@x.mT
    missing=m.sum(1)==0
    predictions={}
    for name,models in nets.items():
        scores=[net(g,c,m) for net in models]
        predictions[name]=tie(sum(scores[:3])/3,missing)
        if name=='wide_ref':
            predictions['wide_six']=tie(sum(scores)/6,missing)
    for size in ('short','wide','lift'):
        combined=(predictions[size+'_graph']+predictions[size+'_pairs'])/2
        if size=='lift':
            del predictions['lift_graph'],predictions['lift_pairs']
            predictions['lift']=combined
        else:
            predictions[size+'_mix']=combined
    return predictions


def forecasts(x,z,m,b,nets,cuts):
    missing=m.sum(1,keepdim=True)==0
    learned_scores=learned(x,z,m,nets)
    for key,score in learned_scores.items():
        offsets=(.1,) if key.endswith(('graph','pairs')) else OFFSETS
        for offset in offsets:
            yield key+f'{offset:+.1f}',score+missing*offset
    for name,(logits,score) in detectors(x,z,m,b).items():
        if cuts:
            yield name,apply(logits,score,m,cuts[name])
            yield name+'_swap',apply(learned_scores['wide_six'],score,m,cuts[name])
        else:
            yield name,logits
            yield name+'_swap',learned_scores['wide_six']


def prepare(x,y,queue,target,lookup,k,b,device):
    raw=normalize(torch.tensor(x[queue],device=device,dtype=torch.float32),dim=-1)
    center=raw.mean(1,keepdim=True)
    pool=normalize(raw-center,dim=-1)
    z=normalize(torch.tensor(x[target],device=device,dtype=torch.float32),dim=-1)
    labels=torch.tensor(lookup[y[queue[:,:b]]],device=device)
    m=torch.nn.functional.pad(one_hot(labels,k).float(),(0,0,0,queue.shape[1]-b))
    return pool,normalize(z-center,dim=-1),m


@torch.inference_mode()
def run(stage):
    start=time.monotonic()
    k=int(stage[4:] if stage.startswith('main') else '20')
    domains={'dino20':DINO,'prior20':PRIOR,'hard20':NEW}.get(stage,NEW)
    draws=96 if stage=='dino20' else 32
    batch=16 if k>=30 else 32
    nets=load_models('cuda')
    thresholds=json.loads((HERE/'cuts.json').read_text())[str(k)]
    table={int(b):{key:torch.tensor(v,device='cuda') for key,v in row.items()} for b,row in thresholds.items()}
    budgets={'random':k,'double':2*k,'one':k,'five':5*k,'one_pool':k,'five_pool':5*k}
    archive={'domains':domains,'metrics':METRICS}
    for domain in domains:
        with np.load(domain+'.npz') as raw:
            x,y,test=raw['x'],raw['y'],raw['test']
        records=[]
        absences=[]
        for cid,queues,target,lookup in episodes(x,y,test,domain,k,stage=='hard20',draws):
            t=torch.tensor(lookup[y[target]],device='cuda')
            cells=[]
            counts=[]
            for tag,ix in queues.items():
                scores=[]
                missing=[]
                b=budgets[tag]
                for queue in np.split(ix,draws//batch):
                    pool,z,m=prepare(x,y,queue,target,lookup,k,b,'cuda')
                    mask=m.sum(1)==0
                    missing.append(mask.sum(-1))
                    cuts=table[b] if tag in ('random','double') else None
                    names,values=zip(*forecasts(pool,z,m,b,nets,cuts))
                    scores.append(measure(torch.stack(values),mask,t))
                    assert archive.setdefault('names',names)==names
                cells.append(torch.cat(scores))
                counts.append(torch.cat(missing))
            assert archive.setdefault('configs',tuple(queues))==tuple(queues)
            records.append(torch.stack(cells,1))
            absences.append(torch.stack(counts,1))
            if cid%10==0:
                print(stage,domain,cid,round(time.monotonic()-start,1),flush=True)
        archive[domain]=torch.stack(records).cpu().numpy()
        archive[domain+'_missing']=torch.stack(absences).cpu().numpy()
        assert np.isfinite(archive[domain]).all()
    np.savez_compressed(stage+'.npz',**archive)
    print(stage,'done',round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    run(sys.argv[1])
