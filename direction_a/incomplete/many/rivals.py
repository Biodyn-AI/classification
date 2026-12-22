"""EOL and LaplacianShot adapted with the unlabeled pool. See rivals.md."""
import torch
from torch.nn.functional import normalize


def entropy_slope(p):
    """Derivative of p log(p + eps)."""
    return (p+1.e-12).log()+p/(p+1.e-12)


def eol(x,z,m,valid,unpaid):
    # Batch over tasks, masking unused IDs. The balancing parameter is 1/2.
    k=valid.sum(-1,keepdim=True).to(x.dtype)
    support=m.sum((1,2),keepdim=True).clamp_min(1.)
    q_weight=unpaid/unpaid.sum(1,keepdim=True).clamp_min(1.)
    balance=2*(support/k).floor()
    reject=(2*k).log()
    center=(m.mT@x)/m.sum(1).unsqueeze(-1).clamp_min(1.)
    eta=torch.zeros_like(center[:,:,:1])
    shift=torch.zeros_like(eta)
    params=(center,eta,shift)
    first=[torch.zeros_like(p) for p in params]
    second=[torch.zeros_like(p) for p in params]

    def logits(cosine):
        return (10*(eta.mT.exp()*cosine+shift.mT)).masked_fill(~valid,-torch.inf)

    def probabilities(raw):
        # Equivalent to the inlier sigmoid multiplied by the inlier-only softmax.
        return torch.cat((raw,reject.expand(-1,x.size(1),-1)),2).softmax(-1)

    for step in range(1,51):
        norm=center.norm(dim=2,keepdim=True).clamp_min(1.e-12)
        unit=center/norm
        cosine=x@unit.mT
        joint=probabilities(logits(cosine))
        p=joint[:,:,:-1]
        a=balance*(p*q_weight).sum(1,keepdim=True)
        b=2*(joint[:,:,-1:]*q_weight).sum(1,keepdim=True)

        # The outlier marginal equals 2*(1-sum(inlier probabilities)).
        # Differentiate w.r.t. inlier probabilities, then through their softmax.
        grad=(balance*entropy_slope(a)-entropy_slope(p))/k-2*entropy_slope(b)
        grad=grad*q_weight-m/((p+1.e-12)*support)
        grad=10*p*(grad-(grad*p).sum(-1,keepdim=True))
        scaled=grad*eta.mT.exp()
        d_eta=(scaled*cosine).sum(1).unsqueeze(-1)
        d_center=(scaled.mT@x-unit*d_eta)/norm
        d_shift=grad.sum(1).unsqueeze(-1)
        # Coordinate-wise Adam, with no autograd graph inside inference_mode.
        for value,s,v,d in zip(params,first,second,(d_center,d_eta,d_shift)):
            s.lerp_(d,.1)
            v.mul_(.999).addcmul_(d,d,value=.001)
            den=v.sqrt()/(1-.999**step)**.5+1.e-8
            value.addcdiv_(s,den,value=-.01/(1-.9**step))

    # Score novelty before the final pooling, exactly as in the released EOL.
    unit=normalize(center,dim=-1)
    novelty=reject[:,:,0]-logits(z@unit.mT).logsumexp(-1)
    weights=probabilities(logits(x@unit.mT))[:,:,:-1]
    refined=normalize(weights.mT@x,dim=-1)
    return logits(z@refined.mT).masked_fill(~valid,0.),novelty


def neighbors(scores,eligible):
    # Share any remaining votes equally among neighbors tied at the cutoff.
    n=min(3,scores.size(-1))
    bound=scores.masked_fill(~eligible,-torch.inf).topk(n,dim=-1).values[:,:,-1:]
    above=(scores>bound)&eligible
    tied=(scores==bound)&eligible
    votes=(n-above.sum(-1,keepdim=True)).to(scores.dtype)
    return above+tied*(votes/tied.sum(-1,keepdim=True).clamp_min(1))


def laplacian(g,c,m,valid,unpaid):
    pool=unpaid.mT.bool()
    diagonal=torch.eye(g.shape[1],device=g.device,dtype=torch.bool)
    graph=neighbors(g,pool&~diagonal)
    links=neighbors(c,pool)
    w=m/((g@m)*m).sum(1,keepdim=True).clamp_min(1.e-12).sqrt()
    unary=(2*(g@w)-2).masked_fill(~valid,-torch.inf)
    votes=unary.softmax(-1)
    for _ in range(20):
        votes=(unary+.7*(graph@votes)).softmax(-1)
    # Each query can receive votes from the unpaid pool but cannot send votes.
    raw=(2*(c@w)-2+.7*(links@votes)).masked_fill(~valid,-torch.inf)
    return raw.masked_fill(~valid,0.),-raw.amax(-1)


@torch.no_grad()
def rivals(g,c,m,x,z):
    """Unit features x,z, their products g=x@x.mT and c=z@x.mT, paid labels m."""
    seen=m.sum(1,keepdim=True)>0
    empty=~seen.any(-1,keepdim=True)
    valid=seen|empty
    unpaid=1-m.sum(-1,keepdim=True)
    out={'eol':eol(x,z,m,valid,unpaid),'laplacian':laplacian(g,c,m,valid,unpaid)}
    return {name:(scores.masked_fill(empty,0.),novel.masked_fill(empty[:,:,0],0.))
            for name,(scores,novel) in out.items()}
