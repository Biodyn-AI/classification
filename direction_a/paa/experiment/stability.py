"""Recompute the original 20-way tasks with one seed at a time and with ID masking."""
import numpy as np
import torch
from fair import load,episodes,NEW,measure,prepare
from evaluate import tie


def decisions(logits,m):
    missing=m.sum(1)==0
    def adjust(score):
        return tie(score,missing)+.1*missing[:,None,:]
    mix=(logits['graph']+logits['pairs'])/2
    scores={}
    for i in range(3):
        scores[f'mix_{i}']=adjust(mix[i])
        scores[f'ref_{i}']=adjust(logits['ref'][i])
    scores['mix']=adjust(mix.mean(0))
    scores['ref']=adjust(logits['ref'].mean(0))
    scores['masked']=scores['mix'].masked_fill(missing[:,None,:],-torch.inf)
    return scores


@torch.inference_mode()
def run():
    archive={'domains':NEW}
    nets=load('cuda')
    for d in NEW:
        with np.load(d+'.npz') as raw:
            x,y,test=raw['x'],raw['y'],raw['test']
        groups=[]
        for _,ix,target,lookup in episodes(x,y,test,d,20,False,32):
            t=torch.tensor(lookup[y[target]],device='cuda')
            pool,z,m=prepare(x,y,ix['random'],target,lookup,20,20,'cuda')
            g,c=pool@pool.mT,z@pool.mT
            scores=decisions({key:torch.stack([net(g,c,m) for net in models[:3]]) for key,models in nets.items()},m)
            assert archive.setdefault('names',tuple(scores))==tuple(scores)
            groups.append(measure(torch.stack(list(scores.values())),m.sum(1)==0,t))
        archive[d]=torch.stack(groups).cpu().numpy()
        print(d,flush=True)
    np.savez_compressed('stability.npz',**archive)


if __name__=='__main__':
    run()
