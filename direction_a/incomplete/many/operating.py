"""Sensitivity of novelty decisions to the false alarm allowance. Uses answers for diagnostics only."""
import numpy as np
import torch
from evaluate import NEW,episodes,prepare,learned,load_models,detectors
from analyze import save


def frontier(margin,unseen,correct,r,fpr):
    order=np.argsort(-margin,kind='stable')
    end=np.r_[np.diff(margin[order])!=0,True]
    def cumulative(values):
        return np.r_[0.,np.cumsum(values[order],dtype=float)[end]]
    gain=cumulative(unseen/r-correct)
    oracle=(correct.sum()+gain.max())/len(order)
    pos,neg=cumulative(unseen),cumulative(~unseen)
    recall=np.interp(fpr,neg/neg[-1],pos/pos[-1])
    return oracle,recall


def auc(score,pos):
    # All queries have equal weight within a draw. Give ties half credit.
    values,order=score.sort(1)
    left=torch.searchsorted(values,score.contiguous())
    right=torch.searchsorted(values,score.contiguous(),right=True)
    total=torch.nn.functional.pad((~pos).gather(1,order).cumsum(1),(1,0))
    credit=.5*(total.gather(1,left)+total.gather(1,right))
    return (pos*credit).sum(1)/(pos.sum(1)*(~pos).sum(1)).clamp_min(1)


def scores(x,z,m,k,nets):
    mask=m.sum(1,keepdim=True)==0
    for name,value in learned(x,z,m,nets).items():
        if name not in ('wide_mix','wide_six','lift'):
            continue
        known=value.masked_fill(mask,-torch.inf)
        unknown=value.masked_fill(~mask,-torch.inf)
        margin=unknown.amax(-1)-known.amax(-1)
        odds=unknown.logsumexp(-1)-known.logsumexp(-1)
        yield name,known,margin,odds
    for key,(value,score) in detectors(x,z,m,k).items():
        yield key,value.masked_fill(mask,-torch.inf),score,score


@torch.inference_mode()
def run():
    nets=load_models('cuda')
    rows=[]
    for k in (20,50):
        for d in NEW:
            with np.load(d+'.npz') as raw:
                x,y,test=raw['x'],raw['y'],raw['test']
            chunks={}
            for _,ix,target,lookup in episodes(x,y,test,d,k,False,32):
                t=torch.tensor(lookup[y[target]],device='cuda')
                pool,z,m=prepare(x,y,ix['random'],target,lookup,k,k,'cuda')
                missing=m.sum(1)==0
                pos=missing[:,t]
                count=missing.sum(-1,keepdim=True)
                for name,known,margin,odds in scores(pool,z,m,k,nets):
                    best=known==known.amax(-1,keepdim=True)
                    correct=best.gather(-1,t[None,:,None].expand(*pos.shape,1)).squeeze(-1)/best.sum(-1)
                    area=auc(odds,pos)
                    chunks.setdefault(name,[]).append(torch.stack(torch.broadcast_tensors(
                        margin,pos,correct,count,area[:,None],odds),-1).reshape(-1,6).cpu().numpy())
            combined={name:np.vstack(values) for name,values in chunks.items()}
            for r in range(1,k):
                select=combined['wide_mix'][:,3]==r
                if not select.any():
                    continue
                margin,unseen,correct,_,_,odds=combined['wide_mix'][select].T
                pos=unseen.astype(bool)
                hit=margin>-.1
                fpr=hit[~pos].mean()
                for name,values in combined.items():
                    v,_,known,_,area,_=values[select].T
                    oracle,equal=frontier(v,pos,known,r,fpr)
                    rows.append(dict(k=k,domain=d,absent=r,draws=len(v)//(10*k),method=name,
                        fixed_accuracy=np.where(hit,unseen/r,correct).mean(),oracle_accuracy=oracle,
                        fixed_recall=hit[pos].mean(),matched_recall=equal,false_alarm=fpr,auc=area.mean(),
                        flag_recall=(odds[pos]>0).mean(),flag_false_alarm=(odds[~pos]>0).mean()))
            print(k,d,flush=True)
    save('operating.csv',rows)


if __name__=='__main__':
    run()
