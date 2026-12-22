"""One-batch label acquisition from a shuffled, normalized pool. See acquisition.md."""
import torch
from torch.nn.functional import one_hot


def greedy(g,b,facility):
    batch,n,_=g.shape
    used=torch.zeros(batch,n,device=g.device,dtype=torch.bool)
    covered=g.new_full((batch,n),-1.)
    picks=[]
    for _ in range(b):
        # Shifting all cosines by one gives nonnegative facility weights.
        # Farthest-first minimizes the best cosine, with row zero as the seed.
        score=(g-covered[:,None,:]).clamp_min(0).sum(-1) if facility else -covered
        index=score.masked_fill(used,-torch.inf).argmax(1,keepdim=True)
        picks.append(index)
        used.scatter_(1,index,True)
        covered=covered.maximum(g.gather(1,index[:,:,None].expand(-1,-1,n))[:,0])
    return torch.cat(picks,1)


def distances(g):
    diag=g.diagonal(dim1=1,dim2=2)
    return (diag[:,:,None]+diag[:,None,:]-2*g).clamp_min(0)


def cluster(g,b,restarts=8):
    """Return one Boolean membership matrix per pool for the lowest-inertia run."""
    batch,n,_=g.shape
    g=g.repeat_interleave(restarts,0)
    squared=distances(g)
    nearest=g.new_ones((len(g),n))
    used=torch.zeros_like(nearest,dtype=torch.bool)
    draws=g.new_empty((b,len(g),n)).exponential_()
    centers=[]
    for noise in draws:
        # Argmax of weight / iid Exp(1) samples in proportion to weight.
        # The first seed is uniform, then weight is squared distance to the set.
        seed=(nearest/noise).masked_fill(used,-torch.inf).argmax(1,keepdim=True)
        used.scatter_(1,seed,True)
        d=squared.gather(1,seed[:,:,None].expand(-1,-1,n))
        nearest=d[:,0] if not centers else nearest.minimum(d[:,0])
        centers.append(d)

    assignment=torch.cat(centers,1).argmin(1)
    clusters=torch.arange(b,device=g.device)[:,None]
    for step in range(21):
        member=assignment[:,None,:]==clusters
        count=member.sum(-1,keepdim=True)
        weights=member.to(g.dtype)/count.clamp_min(1)
        # Express squared distances to cluster means via the Gram matrix.
        dot=weights@g
        distance=g.diagonal(dim1=1,dim2=2)[:,None,:]-2*dot+(weights*dot).sum(-1,keepdim=True)
        if step<20:
            assignment=distance.masked_fill(count==0,torch.inf).argmin(1)
    inertia=(distance*member).sum((1,2))
    best=inertia.view(batch,restarts).argmin(1)
    return member[best+torch.arange(batch,device=g.device)*restarts]


def representatives(member,cost):
    picks=cost.masked_fill(~member,torch.inf).argmin(2)
    valid=member.any(2)
    # Exact duplicates or ties can leave empty clusters. Fill those positions
    # from the earliest rows that have not already been selected.
    occupied=(one_hot(picks,member.size(2)).bool()&valid[:,:,None]).any(1)
    unused=occupied.int().argsort(dim=1,stable=True)
    backup=unused.gather(1,(~valid).long().cumsum(1).clamp_min(1)-1)
    return torch.where(valid,picks,backup)


@torch.inference_mode()
def select(x,b):
    """Select b distinct rows for each method and pool. x has shape [batch,n,d]."""
    batch,n,_=x.shape
    if not 1<=b<=n:
        raise ValueError('Budget must be between one and the pool size.')
    g=x@x.mT
    member=cluster(g,b)
    squared=distances(g)
    # The sum of squared distances to all members has the same minimizer
    # within each cluster as squared distance to the centroid.
    weights=member.to(g.dtype)
    medoid=representatives(member,weights@squared)
    same=(weights.mT@weights)>0
    same.diagonal(dim1=1,dim2=2).fill_(False)
    nearest=squared.masked_fill(~same,torch.inf).topk(min(20,n),largest=False).values
    # Every point in a cluster has the same neighbor count. Minimize the sum.
    density=nearest.masked_fill(nearest.isinf(),0).sqrt().sum(-1)
    typical=representatives(member,density[:,None,:])
    return {'random':torch.arange(b,device=x.device).expand(batch,-1),
            'kcenter':greedy(g,b,False),'facility':greedy(g,b,True),
            'kmeans':medoid,'typiclust':typical}
