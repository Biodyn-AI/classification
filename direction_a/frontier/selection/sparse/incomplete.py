"""Readout comparison with passive labels, including an independently fitted rejection rule."""
import sys
import json
import numpy as np
import torch
from torch.nn.functional import normalize,one_hot
from design import groups,draw,BUDGETS
from evaluate import load,balanced
from readout import Readout,credit
from replication import conventional
from train import source,sample


def signature(g,cross,m):
    counts=m.sum(1,keepdim=True)
    observed=counts>0
    missing=(~observed).sum(2,keepdim=True)
    norm=((g@m)*m).sum(1,keepdim=True).clamp_min(1.e-8).sqrt()
    score=((cross@m)/norm).masked_fill(~observed,-1.)
    top,index=score.topk(2,-1)
    best=top[:,:,:1]
    margin=best-top[:,:,1:]
    scale=((g-torch.eye(g.shape[1],device=g.device)).square().mean((1,2),keepdim=True)+.001).sqrt()
    near=cross.masked_fill(m.sum(2)[:,None,:]==0,-1).amax(2,keepdim=True)
    size=counts.gather(2,index[:,:,:1].transpose(1,2)).transpose(1,2)
    features=[torch.ones_like(best),best,near,margin,best/scale,near/scale,
              margin/scale,scale,missing.float(),size,counts.sum(2,keepdim=True)]
    return torch.cat(torch.broadcast_tensors(*features),-1),missing


def fit_reject(net):
    # Learn log odds of 'a missing class' versus 'the best represented name is right'.
    # Other errors earn zero either way. Train on old CIFAR tasks only.
    torch.manual_seed(5572)
    bank=source()
    vectors,events=[],[]
    with torch.inference_mode():
        for j in range(24):
            g,cross,y,t=sample(bank,64)
            m=one_hot(y,5).float()
            m[:,BUDGETS[j%3]:]=0
            seen=m.sum(1)>0
            best=net(g,cross,m).masked_fill(~seen[:,None,:],-torch.inf).argmax(2)
            f,n=signature(g,cross,m)
            absent=~seen[:,t]
            keep=(n[:,:,0]>0)&(absent|(best==t))
            vectors.append(f[keep])
            events.append(absent[keep])
        x=torch.cat(vectors).double()
        y=torch.cat(events).double()
        w=torch.zeros(x.shape[1],device=x.device,dtype=x.dtype)
        for _ in range(20):
            p=(x@w).sigmoid()
            h=x.T@(x*(p*(1-p))[:,None])+torch.eye(len(w),device=x.device)
            w-=torch.linalg.solve(h,x.T@(p-y)+w)
        assert torch.isfinite(w).all()
        with open('reject.json','w') as stream:
            json.dump(w.tolist(),stream)


def open_rule(g,cross,m,seen_logits,w):
    f,n=signature(g,cross,m)
    # Under symmetry each missing name gets 1/n of the estimated missing probability.
    odds=f@w-n.clamp_min(1.).log().squeeze(-1)
    known=seen_logits-seen_logits.amax(2,keepdim=True)
    return torch.where(m.sum(1,keepdim=True)>0,known,odds[:,:,None])


@torch.inference_mode()
def run(net):
    from acquire import Pool,purchased_set
    import csv
    w=torch.tensor(json.load(open('reject.json')),device='cuda')
    records={}
    queues={}
    audits=[]
    for j,d in enumerate(('cars','land','relations')):
        x,y,test=load(d)
        raw_test=np.load(d+'.npz')['test']
        assert np.array_equal(np.unique(y),np.arange(y.max()+1))
        for index,classes in enumerate(groups(y.max()+1)):
            tag=f'{d}_{index}'
            seeds=np.arange(48)+j*100000+index*100+720030
            ix=np.stack([draw(y,raw_test,classes,int(s)) for s in seeds])
            lookup=np.zeros(y.max()+1,int)
            lookup[classes]=np.arange(5)
            a=lookup[y[ix]]
            # The first positions in a uniform permutation are a random purchased prefix.
            passive=np.tile(np.arange(15),(len(ix),1))
            active=np.array([purchased_set(Pool(x[ids].astype(float)),lab,'weighted',15,int(s))
                             for ids,lab,s in zip(ix,a,seeds)])
            queues[tag]=active.astype('int8')
            labels=torch.tensor(a,device='cuda')
            pool=normalize(torch.tensor(x[ix],device='cuda',dtype=torch.float32),dim=-1)
            center=pool.mean(1,keepdim=True)
            pool=normalize(pool-center,dim=-1)
            g=pool@pool.mT
            rows=np.flatnonzero(test & np.isin(y,classes))
            z=normalize(torch.tensor(x[rows],device='cuda',dtype=torch.float32),dim=-1)
            cross=normalize(z-center,dim=-1)@pool.mT
            truth=torch.tensor(lookup[y[rows]],device='cuda')
            assert len(truth.unique())==5
            values=[]
            for plan in [passive,active]:
                for b in BUDGETS:
                    ids=torch.tensor(plan[:,:b],device='cuda')
                    m=torch.zeros_like(labels,dtype=torch.float).scatter_(1,ids,1.)[:,:,None]*one_hot(labels,5)
                    assert bool((m.sum((1,2))==b).all())
                    seen=m.sum(1,keepdim=True)>0
                    heads=conventional(g,cross,m)
                    full=net(g,cross,m)
                    heads['seen']=full.masked_fill(~seen,-torch.inf)
                    heads['reject']=open_rule(g,cross,m,heads['seen'],w)
                    # Also allow the same missing-class detector to keep a soft k-means decision.
                    soft=heads['soft10_3']
                    heads['soft_reject']=open_rule(g,cross,m,soft,w)
                    heads['full']=full
                    metrics=[balanced(credit(v,truth),truth) for v in heads.values()]
                    metrics.append(5-seen.sum(2)[:,0])
                    values.append(torch.stack(metrics,1))
                    if index==0 and b==5 and plan is passive:
                        from predict import fit
                        predict=fit(x[ix[0]].astype(float),plan[0,:5],a[0,:5])
                        cpu=predict(x[rows].astype(float))
                        delta=np.abs(cpu-full[0].softmax(1).cpu().numpy()).max()
                        assert delta<1.e-4
                        audits.append([d,len(rows),delta])
            records[tag]=torch.stack(values,1).cpu().numpy()
            if index%10==0:
                print(tag,flush=True)
    np.savez_compressed('inherited.npz',heads=list(heads)+['missing'],**records)
    np.savez_compressed('active_orders.npz',**queues)
    with open('audit.csv','w') as f:
        csv.writer(f).writerows([['dataset','queries','max_difference']]+audits)


if __name__=='__main__':
    net=Readout()
    net.load_state_dict(torch.load('readout.pt',weights_only=True))
    net.eval().cuda()
    if sys.argv[1:]==['fit']:
        fit_reject(net)
    else:
        run(net)
