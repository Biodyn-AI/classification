"""MaxHerding on fixed pools. All classifiers see the same purchased answers."""
import json
import numpy as np
import torch
from evaluate import DINO,NEW,PRIOR,episodes,prepare,load_models,forecasts,measure,one_hot
from acquisition_controls import greedy
from purchase import compare


def reorder(x,y,ids,k):
    unpaid=torch.ones(x.shape[:2],dtype=torch.bool,device=x.device)
    unpaid.scatter_(1,ids,False)
    rest=unpaid.nonzero()[:,1].view(len(x),-1)
    order=torch.cat([ids,rest],1)
    pool=x.gather(1,order[:,:,None].expand_as(x))
    m=one_hot(y.gather(1,ids),k).float()
    return pool,torch.nn.functional.pad(m,(0,0,0,rest.size(1)))


@torch.inference_mode()
def run():
    nets=load_models('cuda')
    thresholds=json.load(open('cuts.json'))['20']['20']
    cuts={key:torch.tensor(v,device='cuda') for key,v in thresholds.items()}
    for stage,domains in [('prior20',PRIOR),('main20',NEW),('hard20',NEW),('dino20',DINO)]:
        archive={'domains':domains}
        draws=96 if stage=='dino20' else 32
        for d in domains:
            with np.load(d+'.npz') as raw:
                x,y,test=raw['x'],raw['y'],raw['test']
            records=[]
            for _,ix,target,lookup in episodes(x,y,test,d,20,stage=='hard20',draws):
                t=torch.tensor(lookup[y[target]],device='cuda')
                parts=[]
                for queue in np.split(ix['random'],draws//32):
                    pool,z,_=prepare(x,y,queue,target,lookup,20,0,'cuda')
                    order=greedy(((pool@pool.mT-1)/.25).exp(),30,True)
                    labels=torch.tensor(lookup[y[queue]],device='cuda')
                    paid,m=reorder(pool,labels,order[:,:20],20)
                    names,predictions=zip(*forecasts(paid,z,m,20,nets,cuts))
                    mask=m.sum(1)==0
                    acc=measure(torch.stack(predictions),mask,t)[:,:,0]
                    vals=[torch.stack([acc,mask.sum(1,keepdim=True).expand_as(acc)],2)]
                    for b in (25,30):
                        paid,m=reorder(pool,labels,order[:,:b],20)
                        scores=compare(paid,z,m,nets,t)
                        vals.append(torch.stack(list(scores.values()),1))
                        names+=tuple(f'{key}_{b}' for key in scores)
                    assert archive.setdefault('names',names)==names
                    parts.append(torch.cat(vals,1))
                records.append(torch.cat(parts))
            archive[d]=torch.stack(records).cpu().numpy()
            print(stage,d,flush=True)
        np.savez_compressed('save_'+stage+'.npz',**archive)


if __name__=='__main__':
    run()
