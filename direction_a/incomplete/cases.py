"""Label order is uniformly shuffled before the classifier can read the prefix."""
import numpy as np

ARCHIVE=('massive','aircraft','caltech','pets','clinc_bert','dtd_vit','flowers_vit','banking',
         'signs','birds','food','glyphs','news','cars','land','relations')
FRESH=('rendition','letters','sketch','forum','papers')
TRANSFER=('ink','country','reddit')
SMALL=('CIFAR10','FashionMNIST','KMNIST')
STAGES={'archive':ARCHIVE,'fresh':FRESH,'transfer':TRANSFER,'repeat':FRESH,'small':SMALL}
BUDGETS=(5,10,15)


def groups(n):
    perm=np.random.default_rng(921711).permutation(n)
    return perm[:n//5*5].reshape(-1,5)


def split(x,y,test,name):
    known={row.tobytes() for row in x[~test]}
    valid=test.copy()
    valid[test]=[a.tobytes() not in known for a in x[test]]
    print(name,len(x),int(test.sum()-valid.sum()),'matches',flush=True)
    for k,c in enumerate(groups(int(y.max())+1)):
        target=np.flatnonzero(valid & np.isin(y,c))
        if len(np.unique(y[target]))<5:
            # Exact duplicates can leave a class without a scoreable query.
            assert (name=='massive' and 37 in c) or name=='ink'
            print(name,'ineligible group',k,'empty',np.setdiff1d(c,y[target]),flush=True)
            continue
        pool=np.flatnonzero(~test & np.isin(y,c))
        assert len(pool)>=60
        base=7418500+(ARCHIVE+FRESH+TRANSFER+SMALL).index(name)*100000+k*100
        repeats=16 if name in ARCHIVE else 48
        queue=np.stack([np.random.default_rng(base+s).permutation(pool)[:60] for s in range(repeats)])
        lookup=np.zeros(y.max()+1,int)
        lookup[c]=np.arange(5)
        yield k,queue,target,lookup
