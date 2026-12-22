"""Reproduce the 7,200 training rows. Optionally add more classes from the same ten sources."""
from pathlib import Path
import numpy as np

SOURCES=('aircraft','banking','clinc_bert','dtd_vit','pets','food','land','relations','news','caltech')


def select(names,folders):
    small=[]
    big=[]
    counts=[]
    rng=np.random.default_rng(55122)
    extra=np.random.default_rng(922812)
    for name in names:
        with np.load(next(p/(name+'.npz') for p in folders if (p/(name+'.npz')).exists())) as f:
            x,y,t=f['x'],f['y'],f['test']
        classes=rng.permutation(np.flatnonzero(np.bincount(y[~t])>=48))
        rows=np.stack([(rng if j<15 else extra).permutation(np.flatnonzero((y==k)&~t))[:48]
                       for j,k in enumerate(classes)])
        assert not t[rows].any() and len(classes)>=15
        small.append(x[rows[:15]])
        big.append(x[rows])
        counts.append(len(rows))
    return np.stack(small),np.vstack(big),counts


if __name__=='__main__':
    base=Path.home()/'.cache/devinterp'
    small,big,counts=select(SOURCES,[Path('.'),base/'frontier',base/'practical'])
    print(counts,small.shape,big.shape)
    np.savez('short.npz',x=small.reshape((-1,48,small.shape[-1])),counts=[15]*len(counts))
    np.savez('wide.npz',x=big,counts=counts)
