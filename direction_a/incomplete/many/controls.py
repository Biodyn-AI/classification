"""Known-class competitors with source-calibrated decisions about absent IDs."""
import json
import sys
from pathlib import Path
import torch

sys.path.append(str(Path(__file__).resolve().parent.parent))
from oslo import open_scores,centers
from rivals import rivals


def ridge(g,c,m,alpha):
    return c@torch.linalg.solve(g+alpha*torch.eye(g.size(-1),device=g.device),m)


def logistic(g,c,m,missing):
    # L2-regularized multinomial logistic regression in the support span.
    step=1/(.5*g.abs().sum(2).amax(1)[:,None,None]+.1)
    w=torch.zeros_like(m)
    momentum=w
    for i in range(40):
        prob=(g@momentum).masked_fill(missing,-torch.inf).softmax(-1)
        updated=momentum-step*(prob-m+.1*momentum)
        momentum=updated+(updated-w)*(i/(i+3))
        w=updated
    return c@w


def detectors(x,z,m,b):
    g,c=x@x.mT,z@x.mT
    missing=m.sum(1,keepdim=True)==0
    proto=c@centers(g,m)[0]
    scores=open_scores(g,c,m)
    scores.update(rivals(g,c,m,x,z))
    def add(key,known):
        scores[key]=known,-known.masked_fill(missing,-torch.inf).amax(-1)
    add('simpleshot',proto)
    support=c[:,:,:b]
    nearest=support.topk(min(3,b),-1).values
    scores['knn1']=proto,-nearest[:,:,0]
    scores['knn3']=proto,(2-2*nearest).clamp_min(0).sqrt().mean(-1)
    train=g[:,:b,:b]
    add('ridge',ridge(train,support,m[:,:b],.25))
    add('rbf',ridge(((train-1)*3).exp(),((support-1)*3).exp(),m[:,:b],.1))
    add('logistic',logistic(train,support,m[:,:b],missing))
    weights=m
    for _ in range(5):
        votes=(10*g@centers(g,weights)[0]).masked_fill(missing,-torch.inf).softmax(-1)
        weights=m+(1-m.sum(-1,keepdim=True))*votes
    add('soft_kmeans',c@centers(g,weights)[0])
    return scores


def cut(score,gain):
    values,order=score.sort(descending=True)
    endings=torch.cat([values[1:]!=values[:-1],torch.ones_like(values[-1:],dtype=torch.bool)])
    cumulative=gain[order].double().cumsum(0).masked_fill(~endings,-torch.inf)
    ix=cumulative.argmax().item()
    if cumulative[ix]<=0:
        return values[0].item()+1.e-5
    if ix==len(gain)-1:
        return values[-1].item()-1.e-5
    return (values[ix].item()+values[ix+1].item())/2


def bucket(r):
    # One absent ID is qualitatively different. Pool sparse larger counts by doubling.
    return torch.ceil(torch.log2(r.float().clamp_min(1))).long()


def apply(logits,score,m,cuts):
    missing=m.sum(1,keepdim=True)==0
    threshold=cuts[bucket(missing.sum(-1))]
    peak=logits.masked_fill(missing,-torch.inf).amax(-1,keepdim=True)
    return torch.where(missing,(score-threshold).unsqueeze(-1),logits-peak)


@torch.inference_mode()
def calibrate():
    from train_many import sample,bank
    torch.manual_seed(28193)
    source=bank('wide')
    table={}
    for k in (5,10,20,30,50):
        n=60 if k==5 else 120
        buckets=(k-1).bit_length()+1
        table[k]={}
        for paid in (k,2*k):
            rows={}
            for _ in range(15):
                x,z,m,t,y=sample(source,48,k,n,paid,shots=max(2,80//k),noise=False)
                missing=m.sum(1)==0
                r=missing.sum(-1,keepdim=True)
                for name,(logits,score) in detectors(x,z,m,paid).items():
                    known=logits.masked_fill(missing[:,None,:],-torch.inf)
                    tied=known==known.amax(-1,keepdim=True)
                    truth=t[None,:,None].expand(len(x),-1,-1)
                    credit=tied.gather(2,truth).squeeze(2)/tied.sum(-1)
                    gain=missing[:,t].float()/r.clamp_min(1)-credit
                    rows.setdefault(name,[]).append(torch.stack([score,gain,r.expand_as(score)],2).reshape(-1,3))
            entry={}
            for key,parts in rows.items():
                a=torch.cat(parts)
                a=a[a[:,2]>0]
                bins=bucket(a[:,2])
                cuts=[]
                for j in range(buckets):
                    # Back off to the nearest occupied bin when very few source draws qualify.
                    distance=(bins-j).abs()
                    cell=a[distance<=distance.kthvalue(min(len(a),400)).values]
                    cuts.append(cut(cell[:,0],cell[:,1]))
                entry[key]=cuts
            table[k][paid]=entry
            print(k,paid,'done',flush=True)
    Path('cuts.json').write_text(json.dumps(table,indent=2)+'\n')


if __name__=='__main__':
    calibrate()
