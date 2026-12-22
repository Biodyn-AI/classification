"""Save GPU orderings separately, to isolate selector roundoff from network replay."""
import numpy as np
from evaluate import DINO,NEW,PRIOR,episodes,prepare
from acquisition_controls import greedy


def orders():
    by_group={}
    for stage,domains in [('prior20',PRIOR),('main20',NEW),('hard20',NEW),('dino20',DINO)]:
        draws=96 if stage=='dino20' else 32
        for d in domains:
            with np.load(d+'.npz') as raw:
                x,y,test=raw['x'],raw['y'],raw['test']
            records=[]
            for _,ix,target,lookup in episodes(x,y,test,d,20,stage=='hard20',draws):
                parts=[]
                for queue in np.split(ix['random'],draws//32):
                    pool,_,_=prepare(x,y,queue,target,lookup,20,0,'cuda')
                    order=greedy(((pool@pool.mT-1)/.25).exp(),30,True)
                    parts.append(order.cpu().numpy().astype(np.uint8))
                records.append(np.vstack(parts))
            by_group[stage+'_'+d]=np.stack(records)
    np.savez_compressed('orders.npz',**by_group)


if __name__=='__main__':
    orders()
