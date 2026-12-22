"""Direct per-episode references for the two batched adaptations."""
import math
import torch
from torch.nn.functional import normalize,one_hot,cross_entropy
from recent import recent,role,cap,cap_scores,initial


def sample(d=64):
    torch.manual_seed(174)
    x=normalize(torch.randn(2,14,d,dtype=torch.double),dim=-1)
    z=normalize(torch.randn(2,5,d,dtype=torch.double),dim=-1)
    m=x.new_zeros(2,14,7)
    m[:,:6]=one_hot(torch.tensor([[0,2,2,0,4,0],[1,1,1,5,0,4]]),7)
    return x,z,m


def role_one(x,z,m):
    seen=m.sum(0)>0
    paid=m.sum(-1)>0
    y=m[paid][:,seen].argmax(1)
    support=m[:,seen].T@x
    mu=normalize(support)
    w=1.
    for _ in range(3):
        logits=15*x[~paid]@mu.T
        assign=(w*logits).softmax(-1)
        w=((assign*(logits.softmax(-1)+1.e-12).log()).sum(-1,True)/.2).sigmoid()
        mu=normalize(support+(assign*w).T@x[~paid])
    center=x.mean(0)
    v=normalize(x-center)
    param=normalize(mu-center).requires_grad_()
    opt=torch.optim.Adam([param],lr=.001)
    w=w.clamp(1.e-6,1-1.e-6)
    w=w/(w.sum()+1.e-12)
    def h(p):
        return -(p*(p+1.e-12).log()).sum(-1)
    for _ in range(3):
        logits=15*v@normalize(param).T
        p=logits[~paid].softmax(-1)
        loss=cross_entropy(logits[paid],y)+.1*(w.flatten()*h(p)).sum()-h((w*p).sum(0))
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            param.copy_(normalize(param))
    out=15*normalize(z-center)@normalize(param.detach()).T
    return out,math.log(2*len(support))-out.logsumexp(-1)


def test_role():
    x,z,m=sample()
    logits,novelty=role(x,z,m)
    for i in range(len(x)):
        ref,score=role_one(x[i],z[i],m[i])
        torch.testing.assert_close(logits[i,:,m[i].sum(0)>0],ref)
        torch.testing.assert_close(novelty[i],score)


def cap_one(x,z,m,args):
    scale,offset,weight,bias=args
    def project(points):
        normalized=torch.nn.functional.layer_norm(points,(points.shape[-1],),scale[0],offset[0])
        return (normalized@weight+bias).chunk(3,-1)
    q,v,e=project(z)
    k,u,_=project(x)
    query=q+v*e.sigmoid()
    prototypes=[]
    for j in m.sum(0).nonzero().flatten():
        sj=m[:,j].bool()
        d=(q[:,None]-k[sj]).view(len(q),-1,x.shape[-1]//64,64).abs().sum(3)
        w=((64*1.12838-d)*.1/math.sqrt(.72676*64)).softmax(1)
        values=k[sj]+u[sj]*e.sigmoid()[:,None]
        prototypes.append((w[:,:,:,None]*values.reshape(*w.shape,64)).sum(1).flatten(1))
    bags=torch.stack(prototypes,1)
    center=bags.mean(1,True)
    return 10*(normalize(query[:,None]-center,dim=-1)*normalize(bags-center,dim=-1)).sum(-1)


def test_cap_scores_and_grad():
    x,z,m=sample(128)
    x,m=x[:,:6],m[:,:6]
    params=initial(x)
    seen=m.sum(1)>0
    actual=cap_scores(x,z,m,params)
    refs=[]
    for i in range(len(x)):
        expected=cap_one(x[i],z[i],m[i],[p[i] for p in params])
        torch.testing.assert_close(actual[i,:,seen[i]],expected)
        refs.append(expected.sum())
    grads=torch.autograd.grad(actual.masked_fill(~seen[:,None],0.).sum(),params)
    ref_grads=torch.autograd.grad(sum(refs),params)
    for grad,target in zip(grads,ref_grads):
        torch.testing.assert_close(grad,target)


def test_cap_fits_independently():
    x,z,m=sample()
    logits,score=cap(x,z,m,steps=3)
    for i in range(len(x)):
        paid=m[i].sum(1)>0
        seen=m[i].sum(0)>0
        y=m[i,paid][:,seen].argmax(1)
        params=[p[0].detach().requires_grad_() for p in initial(x)]
        opt=torch.optim.SGD(params,lr=.3,momentum=.9)
        for _ in range(3):
            opt.zero_grad()
            loss=cross_entropy(cap_one(x[i,paid],x[i,paid],m[i,paid],params),y)
            loss.backward()
            opt.step()
        ref=cap_one(x[i,paid],z[i],m[i,paid],params)
        torch.testing.assert_close(logits[i,:,seen],ref.detach())
        torch.testing.assert_close(score[i],-ref.detach().amax(-1))


def test_permutations_and_independent_queries():
    x,z,m=sample()
    order=torch.randperm(x.size(1))
    with torch.inference_mode():
        direct=recent(x,z,m)
        perm=recent(x[:,order],z[:,:2],m[:,order].flip(2))
    assert set(direct)=={'role','cap'}
    for key,(a,b) in direct.items():
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        scores,novel=perm[key]
        torch.testing.assert_close(a[:,:2],scores.flip(2))
        torch.testing.assert_close(b[:,:2],novel)
