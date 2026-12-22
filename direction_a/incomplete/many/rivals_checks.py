"""Small direct autograd and per-task references for both batched comparisons."""
import torch
from torch.nn.functional import normalize,one_hot


def episode(k=7,dtype=torch.float64):
    rng=torch.Generator().manual_seed(519)
    x=normalize(torch.randn(2,31,20,generator=rng,dtype=dtype),dim=-1)
    z=normalize(torch.randn(2,9,20,generator=rng,dtype=dtype),dim=-1)
    m=one_hot(torch.arange(31).repeat(2,1)%k,k).to(dtype)
    m[0,2*k:]=0
    m[1,k-2:]=0
    m[0,:,1]+=m[0,:,0]
    m[0,:,0]=0
    return x,z,m


def direct_eol(x,z,m):
    """Use a single unpadded episode, automatic differentiation and torch Adam."""
    m=m[:,m.sum(0)>0]
    paid=m.sum(1)>0
    k=m.size(1)
    shot=int(paid.sum())//k
    w=(m.T@x/m.sum(0)[:,None]).requires_grad_()
    eta=torch.zeros(k,dtype=x.dtype,requires_grad=True)
    shift=torch.zeros_like(eta,requires_grad=True)
    optimizer=torch.optim.Adam([w,eta,shift],lr=.01)

    def scores(a,centers):
        raw=10*((a@normalize(centers).T)*eta.exp()+shift)
        outside=x.new_tensor(2*k).log()-raw.logsumexp(1)
        return raw,outside,raw.softmax(1)*(-outside[:,None]).sigmoid()

    for _ in range(50):
        _,_,p=scores(x,w)
        q=p[~paid]
        ce=-(m[paid]*(p[paid]+1.e-12).log()).sum(1).mean()
        cond=-(q*(q+1.e-12).log()).mean()
        a=2*shot*q.mean(0)
        b=2*(1-q.sum(1)).mean()
        loss=ce+cond+(a*(a+1.e-12).log()).mean()+b*(b+1.e-12).log()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    _,_,p=scores(x,w)
    return scores(z,p.T@x)[0].detach(),scores(z,w)[1].detach()


def direct_laplacian(x,z,m):
    m=m[:,m.sum(0)>0]
    centers=normalize(m.T@x)
    u=x[m.sum(1)==0]
    initial=-torch.cdist(u,centers).square()
    p=initial.softmax(1)
    neighbors=torch.cdist(u,u).topk(4,largest=False).indices[:,1:]
    for _ in range(20):
        p=(initial+.7*p[neighbors].sum(1)).softmax(1)
    near=torch.cdist(z,u).topk(3,largest=False).indices
    out=-torch.cdist(z,centers).square()+.7*p[near].sum(1)
    return out,-out.amax(1)


def test_reference_agreement():
    from rivals import rivals
    x,z,m=episode()
    with torch.inference_mode():
        actual=rivals(x@x.mT,z@x.mT,m,x,z)
    for name,reference in [('eol',direct_eol),('laplacian',direct_laplacian)]:
        for i in range(len(x)):
            logit,score=reference(x[i],z[i],m[i])
            labels=m[i].sum(0)>0
            torch.testing.assert_close(actual[name][0][i,:,labels],logit,atol=2.e-8,rtol=2.e-8)
            torch.testing.assert_close(actual[name][1][i],score,atol=2.e-8,rtol=2.e-8)


def test_equivariance_and_query_isolation():
    from rivals import rivals
    x,z,m=episode(k=10)
    def predict(x,z,m):
        return rivals(x@x.mT,z@x.mT,m,x,z)
    original=predict(x,z,m)
    permuted=predict(x.flip(1),z[:,:2],m.flip((1,2)))
    for name,(logit,score) in original.items():
        torch.testing.assert_close(logit[:,:2],permuted[name][0].flip(2))
        torch.testing.assert_close(score[:,:2],permuted[name][1])


def test_finite_at_coverage_extremes():
    from rivals import rivals
    x,z,m=episode(k=30,dtype=torch.float32)
    m[0]=0
    m[1,:,2]=1
    m[1,:,:2]=0
    m[1,:,3:]=0
    for logit,score in rivals(x@x.mT,z@x.mT,m,x,z).values():
        assert torch.isfinite(logit).all() and torch.isfinite(score).all()
        assert not logit[0].any() and not score[0].any()
