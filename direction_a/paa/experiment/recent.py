"""Fixed-embedding adaptations of ROLE and the class-level MIV head. See recent.md."""
import math
import torch
from torch.nn.functional import normalize,cross_entropy


@torch.no_grad()
def role(x,z,m):
    """Use paid labels and unpaid pool rows for refinement. Keep z out of both steps."""
    missing=m.sum(1,keepdim=True)==0
    count=(~missing).sum(2)
    unpaid=1-m.sum(-1,True)
    prior=m.mT@x
    mu=normalize(prior,dim=-1)
    w=unpaid
    for _ in range(3):
        logits=15*(x@mu.mT)
        p=logits.masked_fill(missing,-torch.inf).softmax(-1)
        assignment=(w*logits).masked_fill(missing,-torch.inf).softmax(-1)
        w=unpaid*((assignment*(p+1.e-12).log()).sum(-1,True)/.2).sigmoid()
        mu=normalize(prior+(assignment*w).mT@x,dim=-1)

    center=x.mean(1,True)
    x=normalize(x-center,dim=-1)
    mu=normalize(mu-center,dim=-1)
    w=unpaid*w.clamp(1.e-6,1-1.e-6)
    w=w/(w.sum(1,True)+1.e-12)
    support=m.sum((1,2),keepdim=True)

    def slope(p):
        return (p+1.e-12).log()+p/(p+1.e-12)

    # Exact coordinate Adam on the conditional and marginal entropy objective.
    first=torch.zeros_like(mu)
    second=torch.zeros_like(mu)
    for step in (1,2,3):
        norm=mu.norm(dim=-1,keepdim=True).clamp_min(1.e-12)
        unit=mu/norm
        p=(15*(x@unit.mT)).masked_fill(missing,-torch.inf).softmax(-1)
        grad=w*(slope((w*p).sum(1,True))-.1*slope(p))
        delta=p*(grad-(grad*p).sum(2,True))+(p*(1-unpaid)-m)/support
        d=15*(delta.mT@x)
        d=(d-unit*(d*unit).sum(-1,True))/norm
        first.lerp_(d,.1)
        second.mul_(.999).addcmul_(d,d,value=.001)
        mu.addcdiv_(first,second.sqrt()/(1-.999**step)**.5+1.e-8,value=-.001/(1-.9**step))
        mu=normalize(mu,dim=-1)
    logits=15*(normalize(z-center,dim=-1)@normalize(mu,dim=-1).mT)
    score=(2*count.to(x.dtype)).log()-logits.masked_fill(missing,-torch.inf).logsumexp(-1)
    return logits.masked_fill(missing,0.),score


def initial(x):
    """One deterministic PyTorch linear-layer initialization shared across episodes."""
    d=x.size(-1)
    generator=torch.Generator().manual_seed(461)
    def uniform(*shape):
        values=torch.empty(*shape,dtype=x.dtype).uniform_(-d**-.5,d**-.5,generator=generator)
        return values.to(x.device).repeat(len(x),1,1)
    values=[x.new_ones(len(x),1,d),x.new_zeros(len(x),1,d),uniform(d,3*d),uniform(1,3*d)]
    return [p.requires_grad_() for p in values]


def cap_scores(x,z,m,params):
    """Multi-head cross-attention to each class bag, pooling ragged shots in parallel."""
    batch,n,d=x.shape
    scale,offset,weight,bias=params
    def project(rows):
        normalized=torch.nn.functional.layer_norm(rows,(d,))*scale+offset
        return (normalized@weight+bias).chunk(3,-1)
    q,v,e=project(z)
    k,u,_=project(x)
    gate=e.sigmoid()
    query=q+v*gate
    dist=(k[:,:,None]-q[:,None]).view(batch,n,z.size(1),-1,64).abs().sum(-1)
    # The per-head additive constant in the distance logits cancels in softmax.
    attention=(-.1*dist/math.sqrt(.72676*64)).exp()
    values=k[:,:,None]+u[:,:,None]*gate[:,None]
    weighted=attention[...,None]*values.view(*attention.shape,64)
    num=m.mT@weighted.flatten(2)
    den=m.mT@attention.flatten(2)
    bags=(num.view(*den.shape,64)/den.clamp_min(1.e-12)[...,None]).reshape(batch,m.size(2),z.size(1),d)
    missing=m.sum(1)==0
    center=bags.sum(1,True)/(~missing).sum(1)[:,None,None,None]
    cosine=(normalize(bags-center,dim=-1)*normalize(query[:,None]-center,dim=-1)).sum(-1)
    return (10*cosine.transpose(1,2)).masked_fill(missing[:,None,:],-torch.inf)


@torch.inference_mode(False)
@torch.enable_grad()
def cap(x,z,m,steps=40):
    """Single-block MIV class pooling. Global features preclude patch pooling and image augmentation."""
    batch=len(x)
    paid=m.sum(-1)>0
    # The batch shares one support budget, with arbitrary per-class counts.
    x=x[paid].reshape(batch,-1,x.size(-1)).detach()
    m=m[paid].reshape(batch,-1,m.size(-1)).detach()
    labels=m.argmax(-1).flatten()
    params=initial(x)
    opt=torch.optim.SGD(params,lr=.3,momentum=.9)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits=cap_scores(x,x,m,params)
        # Each episode has its own parameters, so sum the per-episode mean losses.
        loss=cross_entropy(logits.flatten(0,1),labels,reduction='sum')/m.size(1)
        loss.backward()
        opt.step()
    with torch.no_grad():
        scores=torch.cat([cap_scores(x,block,m,params) for block in z.split(32,1)],1)
        return scores.masked_fill(m.sum(1,True)==0,0.),-scores.amax(-1)


def recent(x,z,m):
    """Positive paid budget, equal across the batch. All features are unit vectors."""
    return {'role':role(x,z,m),'cap':cap(x,z,m)}
