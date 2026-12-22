"""Anonymous pool counts suffice to recompute the finite-sample prediction."""
import sys
import numpy as np
from pathlib import Path
from budgets import finite_risk,finite_bounds
from evidence import contrast,save,MANY


def extract():
    from evaluate import episodes,NEW
    cache=Path.home()/'.cache/devinterp/many'
    counts={}
    for d in NEW:
        with np.load(cache/(d+'.npz')) as raw:
            x,y,test=raw['x'],raw['y'],raw['test']
        by_group=[]
        for _,ix,target,lookup in episodes(x,y,test,d,20,False,32):
            by_group.append([np.bincount(lookup[y[q]],minlength=20) for q in ix['random']])
        counts[d]=np.array(by_group,dtype=np.uint8)
    np.savez_compressed('pool_counts.npz',**counts)


def compare():
    rows=[]
    with np.load('pool_counts.npz') as grouped,np.load(MANY/'main20.npz') as base:
        blocks={}
        for d in grouped.files:
            x=grouped[d].astype(int)
            assert x.shape[:2]==base[d].shape[:2] and (x.sum(-1)==120).all()
            predicted=[]
            for row in x.reshape(-1,20):
                counts=row.tolist()
                risk=finite_risk(counts)
                cells=[]
                for b in (20,40):
                    lo,hi=finite_bounds(counts,b)
                    assert hi/2-1.e-12<=lo<=risk[b]+1.e-12 and risk[b]<=hi+1.e-12
                    cells.append([lo,risk[b],hi])
                predicted.append(cells)
            predicted=np.array(predicted).reshape(*x.shape[:2],2,3)
            observed=np.maximum(base[d+'_missing']-1,0)/20
            blocks[d]=np.concatenate([predicted,observed[...,None],
                         (observed-predicted[...,1])[...,None]],-1)
        for key in [*blocks,'pooled']:
            for j,b in enumerate((20,40)):
                values=[v[:,:,j] for d,v in blocks.items() if key in (d,'pooled')]
                mean,lo,hi=contrast(values)
                rows.append(dict(domain=key,b=b,lower=mean[0],exact=mean[1],upper=mean[2],
                    observed=mean[3],residual=mean[4],residual_low=lo[4],residual_high=hi[4]))
    save('pool_risk.csv',rows)


if __name__=='__main__':
    if '--extract' in sys.argv:
        extract()
    compare()
