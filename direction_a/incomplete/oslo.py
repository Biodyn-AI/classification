"""Inductive adaptations of OSLO and OSTIM. See literature.md for protocol differences.

Only the candidate pool can move centroids. A larger novelty value favors a
missing class. The caller calibrates thresholds and masks unsupported names.
"""
import torch


def centers(g,w):
    """Coefficients of unit-length class centers in the original feature space."""
    norm=(w*(g@w)).sum(1,keepdim=True).clamp_min(1.e-8).sqrt()
    return w/norm,norm


def oslo(g,cross,m,valid,unpaid):
    # Track each query's assignments but exclude it from both centroid updates.
    points=torch.cat([g,cross],1)
    w=m
    assignments=valid.float()/valid.sum(-1,keepdim=True)
    for _ in range(2):
        coeff,_=centers(g,w)
        cosine=points@coeff
        inlier=(assignments*cosine).sum(2,keepdim=True)/.05
        s=inlier.sigmoid()
        assignments=(s*cosine/.1).masked_fill(~valid,-torch.inf).softmax(-1)
        w=m+unpaid*(s*assignments)[:,:g.size(1)]
    coeff,_=centers(g,w)
    return cross@coeff,-inlier[:,g.size(1):,0]


def ostim(g,cross,m,valid,unpaid):
    n=valid.sum(-1,keepdim=True)
    support=(1-unpaid).sum(1,keepdim=True).clamp_min(1)
    weight=unpaid/unpaid.sum(1,keepdim=True).clamp_min(1)
    w=m/m.sum(1,keepdim=True).clamp_min(1)

    def joint(cosine):
        reject=-(cosine*valid).sum(-1,keepdim=True)/n
        return 10*torch.cat([cosine.masked_fill(~valid,-torch.inf),reject],-1)

    # Gradient descent on the original prototypes, expressed in the pool basis.
    # This avoids reconstructing coordinates for rotation-dependent Adam steps.
    for _ in range(50):
        coeff,norm=centers(g,w)
        cosine=g@coeff
        p=joint(cosine).softmax(-1)
        marginal=(p*weight).sum(1,keepdim=True)
        # Negative marginal entropy plus 0.1 times mean conditional entropy.
        u=marginal.clamp_min(1.e-20).log()-.1*p.clamp_min(1.e-20).log()
        grad=weight*p*(u-(p*u).sum(-1,keepdim=True))
        # Add labeled cross entropy and differentiate the implicit reject logit.
        grad=grad+p*((1-unpaid)/support)
        delta=10*((grad[:,:,:-1]-grad[:,:,-1:]/n)*valid-m/support)
        # Project onto the tangent plane of each normalized prototype.
        w=w-.01*(delta-coeff*(delta*cosine).sum(1,keepdim=True))/norm
    coeff,_=centers(g,w)
    logits=joint(cross@coeff)
    known=logits[:,:,:-1]
    return known.masked_fill(~valid,0.),logits[:,:,-1]-known.logsumexp(-1)


@torch.no_grad()
def open_scores(g,cross,m):
    """Return known logits [batch, query, 5] and novelty [batch, query]."""
    seen=m.sum(1,keepdim=True)>0
    empty=~seen.any(2,keepdim=True)
    valid=seen|empty
    unpaid=1-m.sum(2,keepdim=True)
    out={}
    for name,method in [('oslo',oslo),('ostim',ostim)]:
        logits,score=method(g,cross,m,valid,unpaid)
        out[name]=(logits.masked_fill(empty,0.),score.masked_fill(empty[:,:,0],0.))
    return out
