"""Generate the actual CPU package's label selections, then score those choices on GPU."""
import sys
from pathlib import Path
import numpy as np
import torch
from evaluate import NEW,episodes,prepare,load_models


def choose_all():
    from predict import choose
    records={}
    for d in NEW:
        with np.load(Path.home()/'.cache/devinterp/many'/(d+'.npz')) as a:
            x,y,t=a['x'],a['y'],a['test']
        records[d]=np.array([[choose(x[q],30) for q in ix['random']]
                              for _,ix,_,_ in episodes(x,y,t,d,20,False,32)],dtype=np.uint8)
    np.savez_compressed('cpu_ids.npz',**records)


@torch.inference_mode()
def score():
    from purchase import compare,reveal
    nets=load_models('cuda')
    records={}
    with np.load('cpu_ids.npz') as ids:
        for d in NEW:
            with np.load(d+'.npz') as raw:
                x,y,test=raw['x'],raw['y'],raw['test']
            rows=[]
            for cid,ix,target,lookup in episodes(x,y,test,d,20,False,32):
                queue=ix['random']
                pool,z,_=prepare(x,y,queue,target,lookup,20,0,'cuda')
                picks=torch.tensor(ids[d][cid],device='cuda',dtype=torch.long)
                labels=torch.tensor(lookup[y[queue]],device='cuda')
                t=torch.tensor(lookup[y[target]],device='cuda')
                values=[]
                for b in (20,25,30):
                    m=reveal(labels,picks[:,:b],20)
                    values.append(compare(pool,z,m,nets,t)['mix'])
                rows.append(torch.stack(values,1))
            records[d]=torch.stack(rows).cpu().numpy()
    np.savez_compressed('cpu_replay.npz',**records)


def report():
    from purchases import summarize,save
    arrays=[]
    for d in NEW:
        with np.load('cpu_replay.npz') as rerun,np.load('save_main20.npz') as ref,np.load('main20.npz') as old:
            columns=[list(ref['names']).index(s) for s in ('wide_mix+0.1','mix_25','mix_30')]
            base=ref[d][:,:,columns]
            random=np.stack([old[d][:,:,1,list(old['names']).index('wide_mix+0.1'),0],old[d+'_missing'][:,:,1]],2)
            arrays.append(np.concatenate([base,rerun[d],random[:,:,None,:]],2))
    names=['gpu20','gpu25','gpu30','cpu20','cpu25','cpu30','random40']
    save('cpu_replay.csv',list(summarize(arrays,names,'random40').values()))


if __name__=='__main__':
    {'select':choose_all,'score':score,'report':report}[sys.argv[1]]()
