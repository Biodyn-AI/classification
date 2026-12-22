"""CPU checks for cold-start acquisition. Compare to direct feature-space computations."""
import torch
from torch.nn.functional import normalize
from acquisition_controls import select,cluster


def test_greedy():
    torch.manual_seed(261)
    x=normalize(torch.randn(4,17,8,dtype=torch.float64),dim=2)
    choices=select(x,8)
    for row,pool in enumerate(x):
        for key in ('kcenter','facility'):
            picked=[]
            for chosen in choices[key][row].tolist():
                if key=='kcenter':
                    if not picked:
                        assert chosen==0
                        picked.append(0)
                        continue
                    score=torch.cdist(pool,pool[picked]).amin(1)
                else:
                    score=torch.stack([(pool@pool[picked+[i]].T).amax(1).sum() for i in range(len(pool))])
                score[picked]=-torch.inf
                torch.testing.assert_close(score[chosen],score.max())
                picked.append(chosen)


def test_cluster_representatives():
    # Tight, disjoint components with independently computable representatives.
    torch.manual_seed(822)
    x=normalize(torch.eye(4,dtype=torch.float64).repeat_interleave(30,0)+.03*torch.randn(120,4),dim=1)
    choices=select(x[None],4)
    for j,pool in enumerate(x.split(30)):
        center=pool.mean(0)
        medoid=(pool-center).norm(dim=1).argmin().item()
        distance=torch.cdist(pool,pool)
        density=distance.fill_diagonal_(torch.inf).topk(20,largest=False).values.mean(1)
        assert j*30+medoid in choices['kmeans'][0]
        assert j*30+density.argmin().item() in choices['typiclust'][0]


def test_lloyd_matches_feature_space():
    torch.manual_seed(5411)
    x=normalize(torch.randn(3,60,8,dtype=torch.float64),dim=2)
    membership=cluster(x@x.mT,7)
    for pool,mask in zip(x,membership):
        centers=torch.stack([pool[a].mean(0) for a in mask])
        assert torch.equal(torch.cdist(pool,centers).argmin(1),mask.long().argmax(0))


def test_unique_and_repeatable():
    for x,b in [(normalize(torch.randn(3,120,12),dim=2),40),(torch.zeros(2,7,5),7),(torch.ones(2,1,1),1)]:
        torch.manual_seed(2055)
        first=select(x,b)
        torch.manual_seed(2055)
        second=select(x,b)
        assert set(first)=={'random','kcenter','facility','kmeans','typiclust'}
        assert torch.equal(first['random'],torch.arange(b).expand(len(x),-1))
        for name,ids in first.items():
            assert torch.equal(ids,second[name])
            assert ids.shape==(len(x),b) and ids.dtype==torch.long and ids.device==x.device
            assert ids.min()>=0 and ids.max()<x.size(1)
            assert all(len(torch.unique(row))==b for row in ids)
