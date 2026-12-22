"""Verify the frozen files and compare the public CPU predictor with archived GPU scores."""
import hashlib
from pathlib import Path
import numpy as np
from evaluate import DINO,NEW,PRIOR,episodes
from predict import fit

HERE=Path(__file__).resolve().parent
CACHE=Path.home()/'.cache/devinterp'
FOLDERS=(HERE,HERE.parent/'advance',HERE.parent,CACHE/'many',CACHE/'advance')


def verify(manifest):
    paths={}
    for line in (HERE/manifest).read_text().splitlines():
        expected,name=line.split()
        path=next((folder/name for folder in FOLDERS if (folder/name).is_file()),None)
        if path is None:
            raise FileNotFoundError(name)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError(f'Checksum failed for {path}')
        paths[name]=path
    print(manifest,len(paths),'verified')
    return paths


def overlaps(paths):
    train=set()
    for bank in ('short','wide'):
        with np.load(paths[bank+'.npz']) as features:
            x=features['x']
        rows=x.reshape(-1,x.shape[-1])
        keys=set(map(bytes,rows))
        print(bank,len(rows)-len(keys),'duplicate training rows')
        train.update(keys)
    for domain in NEW+DINO+PRIOR:
        with np.load(paths[domain+'.npz']) as features:
            x,t=features['x'],features['test']
        assert len(set(map(bytes,x)))==len(x)
        assert not train.intersection(map(bytes,x[t]))
        matches=train.intersection(map(bytes,x[~t]))
        if matches:
            print(domain,len(matches),'candidate embeddings in training')
            assert domain in PRIOR


def replay(paths):
    with np.load(HERE/'main20.npz') as archive:
        i=archive['names'].tolist().index('wide_mix+0.1')
        j=archive['configs'].tolist().index('random')
        for domain in NEW:
            with np.load(paths[domain+'.npz']) as features:
                x,y,t=features['x'],features['y'],features['test']
            _,pools,target,lookup=next(episodes(x,y,t,domain,20,False,32))
            pool=pools['random'][0]
            assert t[target].all() and not t[pool].any()
            truth=lookup[y[target]]
            assert np.all(np.bincount(truth,minlength=20)==10)
            labels=lookup[y[pool[:20]]]
            scores=fit(x[pool],np.arange(20),labels,classes=20)(x[target])
            # Recompute the five metrics independently with fractional tie credit.
            absent=np.bincount(labels,minlength=20)==0
            assert absent.sum()==archive[domain+'_missing'][0,0,j]
            winners=scores==scores.max(1,keepdims=True)
            votes=winners/winners.sum(1,keepdims=True)
            correct=votes[np.arange(len(truth)),truth]
            flagged=votes[:,absent].sum(1)
            pos=absent[truth]
            metrics=[correct.mean(),flagged[pos].mean(),correct[pos].mean(),
                     flagged[~pos].mean(),correct[~pos].mean()]
            np.testing.assert_allclose(metrics,archive[domain][0,0,j,i],rtol=0,atol=1.e-6)
            print(domain,len(truth),'queries verified')


def selection_replay(paths):
    from predict import choose
    with np.load(HERE/'save_main20.npz') as archive,np.load(HERE/'orders.npz') as orders:
        for domain in NEW:
            with np.load(paths[domain+'.npz']) as features:
                x,y,t=features['x'],features['y'],features['test']
            _,pools,target,lookup=next(episodes(x,y,t,domain,20,False,32))
            pool=pools['random'][0]
            ids=orders['main20_'+domain][0,0].astype(int)
            cpu=choose(x[pool],30)
            truth=lookup[y[target]]
            for b,key in [(20,'wide_mix+0.1'),(25,'mix_25'),(30,'mix_30')]:
                picks=ids[:b]
                labels=lookup[y[pool[picks]]]
                scores=fit(x[pool],picks,labels,classes=20)(x[target])
                winners=scores==scores.max(1,keepdims=True)
                acc=np.mean(winners[np.arange(len(truth)),truth]/winners.sum(1))
                saved=archive[domain][0,0,archive['names'].tolist().index(key)]
                np.testing.assert_allclose([acc,20-len(set(labels))],saved,atol=1.e-6)
                print(domain,b,'verified. Different CPU picks',len(set(cpu[:b])-set(picks)))


if __name__=='__main__':
    verify('protocol.sha256')
    verify('outcomes.sha256')
    files=verify('caches.sha256')
    overlaps(files)
    replay(files)
    selection_replay(files)
    for manifest in ('open','purchase','purchases','savings','diagnostics','cpu'):
        verify(manifest+'.sha256')
