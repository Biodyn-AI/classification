"""One common pool per draw. No balancing, no retry when a class is absent."""
import numpy as np

FRESH=('massive','aircraft','caltech','pets')
OLD=('clinc_bert','dtd_vit','flowers_vit','banking','signs')
BUDGETS=(5,10,15)


def groups(n):
    perm=np.random.default_rng(921711).permutation(n)
    return perm[:n//5*5].reshape(-1,5)


def draw(y,test,classes,seed):
    return np.random.default_rng(seed).permutation(np.flatnonzero(~test & np.isin(y,classes)))[:60]


def tasks(names):
    for name in names:
        with np.load(name+'.npz') as f:
            y,test=f['y'],f['test']
        assert np.array_equal(np.unique(y),np.arange(y.max()+1))
        for i,classes in enumerate(groups(y.max()+1)):
            base=311044+100000*(FRESH+OLD).index(name)+1000*i
            seeds=list(range(base,base+(48 if name in FRESH else 24)))
            indices=np.stack([draw(y,test,classes,s) for s in seeds])
            assert indices.shape==(len(seeds),60)
            if not all((test & (y==k)).any() for k in classes):
                # Class 37 has no test utterance in the MASSIVE en-US cache.
                assert name=='massive' and 37 in classes
                continue
            yield name,i,classes,seeds,indices
