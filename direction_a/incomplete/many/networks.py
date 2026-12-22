"""Variable-way extensions of the previous graph and pair classifiers.

With aware=False, reuse the five-way weights after changing only shape-dependent
operations. The native versions also condition on the task size.
"""
import math
import torch
from torch import nn
from torch.nn.functional import cross_entropy,binary_cross_entropy_with_logits


def geometry(g,c,m):
    """Treat every row as a receiver. Only pool columns can send messages."""
    n=g.size(1)
    eye=torch.eye(n,device=g.device,dtype=g.dtype)
    off=torch.cat((g-eye,c),1)
    mask=torch.nn.functional.pad(eye.bool(),(0,0,0,c.size(1)))
    row=(off.square().mean(-1,keepdim=True)+.001).sqrt()
    scale=row[:,:n].square().mean(1,keepdim=True).sqrt()
    local=off/row
    shared=(local@local[:,:n].mT)/n
    # Regularized projection away from the support centroids. This solve
    # has dimension equal to the class count, independent of the embedding size.
    norm=((g@m)*m).sum(1,keepdim=True).clamp_min(1.e-7).sqrt()
    w=m/norm
    h=g@w
    sim=torch.cat((h,c@w),1)
    coeff=torch.linalg.solve(w.mT@h+.20*torch.eye(m.size(-1),device=g.device,dtype=g.dtype),sim.mT).mT
    rem=(off-coeff@h.mT).masked_fill(mask,0.)
    leverage=(coeff*sim).sum(-1,keepdim=True)
    density=row[:,:n].mT
    edge=[off*5,off/scale,local,off/density,row*5,density*5,shared*2,rem/scale]
    return torch.stack(torch.broadcast_tensors(*edge),-1),mask,off,scale,sim,norm,leverage


class Propagation(nn.Module):
    """Refine class evidence with neighbor votes and episode-level class totals."""
    def __init__(self):
        super().__init__()
        self.send=nn.Linear(24,8)
        self.update=nn.Sequential(nn.Linear(66,48),nn.SiLU(),nn.Linear(48,24))
        self.norm=nn.LayerNorm(24)

    def forward(self,state,links,m):
        n=m.size(1)
        z=self.send(state)
        p=z[:,:n,:,-1].softmax(-1)
        votes=m+(1-m.sum(-1,keepdim=True))*p
        # The final channel of each outgoing message is a clamped vote.
        msg=torch.cat((z[:,:n,:,:7],(5*votes).unsqueeze(-1)),-1)
        incoming=[(a@msg.flatten(2)).reshape_as(z) for a in links]
        context=[z.mean(2,keepdim=True).expand_as(z),z.amax(2,keepdim=True).expand_as(z)]
        mass=votes.mean(1,keepdim=True).expand_as(z[...,0])
        own=z[...,-1].softmax(-1)
        summary=torch.stack((5*mass,5*own),-1)
        return self.norm(state+self.update(torch.cat([state,*incoming,*context,summary],-1)))


def task_features(m):
    n,k=m.shape[1:]
    total=m.sum((1,2),keepdim=True)
    return [torch.full_like(total,math.log(k/5)),torch.full_like(total,math.log(n/(12*k))),
            total/k]


class Graph(nn.Module):
    def __init__(self,aware=True):
        super().__init__()
        self.aware=aware
        self.edges=nn.Sequential(nn.Linear(8,16),nn.SiLU(),nn.Linear(16,2))
        self.encode=nn.Sequential(nn.Linear(23 if aware else 20,48),nn.SiLU(),nn.Linear(48,24),nn.LayerNorm(24))
        self.rounds=nn.ModuleList(Propagation() for _ in range(3))
        self.score=nn.Sequential(nn.Linear(24,32),nn.SiLU(),nn.Linear(32,1))

    def forward(self,g,c,m):
        n=g.size(1)
        edge,mask,off,scale,sim,norm,leverage=geometry(g,c,m)
        raw,remaining=self.edges(edge).unbind(-1)
        direct=(raw+1.6*edge[...,2]).masked_fill(mask,-torch.inf).softmax(-1)
        residual=(remaining+1.6*edge[...,7]).masked_fill(mask,-torch.inf).softmax(-1)
        contrast=off/(scale*n**.5)
        counts=m.sum(1,keepdim=True)
        seen=counts>0
        known=torch.nn.functional.pad(m,(0,0,0,c.size(1)))
        top=sim.masked_fill(~seen,-1.).amax(-1,keepdim=True)
        near=torch.stack([off.masked_fill(m[:,None,:,j]==0,-1).amax(2) for j in range(m.size(-1))],2)
        features=[known,known.sum(-1,keepdim=True),counts/4,seen.float(),seen.float().mean(-1,keepdim=True),
                  scale*5,norm/counts.clamp_min(1),leverage,sim*5,sim/scale,top/scale,near/scale,
                  (sim/scale).softmax(-1),direct@m*5,residual@m*5,
                  direct.amax(-1,keepdim=True),residual.amax(-1,keepdim=True),
                  (direct*edge[...,2]).sum(-1,keepdim=True),(residual*edge[...,7]).sum(-1,keepdim=True),
                  edge[...,4].mean(-1,keepdim=True)]
        if self.aware:
            features.extend(task_features(m))
        state=self.encode(torch.stack(torch.broadcast_tensors(*features),-1))
        for layer in self.rounds:
            state=layer(state,(direct,residual,contrast),m)
        return self.score(state[:,n:]).squeeze(-1)


def triangles(z):
    # For every receiver and candidate, compare their evidence about third points.
    n=z.shape[2]
    h=z.permute(0,3,1,2)
    return (h@h[:,:,:n].mT/n).permute(0,2,3,1)


class PairNet(nn.Module):
    def __init__(self,aware=True):
        super().__init__()
        self.aware=aware
        self.first=nn.Sequential(nn.Linear(8,16),nn.SiLU(),nn.Linear(16,6))
        self.second=nn.Sequential(nn.Linear(20,24),nn.SiLU(),nn.Linear(24,5))
        self.edge=nn.Sequential(nn.Linear(18,16),nn.SiLU(),nn.Linear(16,2))
        self.local=nn.Sequential(nn.Linear(27 if aware else 24,48),nn.SiLU(),nn.Linear(48,24))
        self.finish=nn.Sequential(nn.Linear(144,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))

    def predict(self,g,c,m):
        n=m.size(1)
        expected=n/m.size(-1)
        edge,mask,off,scale,sim,norm,leverage=geometry(g,c,m)
        a=self.first(edge).masked_fill(mask[...,None],0)
        b=self.second(torch.cat([edge,a,triangles(a)],-1)).masked_fill(mask[...,None],0)
        logit,weight=self.edge(torch.cat([edge,b,triangles(b)],-1)).unbind(-1)
        p=logit.sigmoid().masked_fill(mask,0.)
        focus=weight.masked_fill(mask,-torch.inf).softmax(-1)
        counts=m.sum(1,keepdim=True)
        seen=counts>0
        # A query may read all pool rows. The pool never receives query messages.
        labels=torch.nn.functional.pad(m,(0,0,0,c.size(1)))
        near=torch.stack([p.masked_fill(m[:,None,:,j]==0,0.).amax(2) for j in range(m.size(-1))],-1)
        mass=p@m
        raw=[counts/4,seen.float(),seen.float().mean(2,keepdim=True),labels,labels.sum(2,keepdim=True),
             norm/counts.clamp_min(1),leverage,sim/scale,sim.masked_fill(~seen,-1.).amax(-1,keepdim=True)/scale,
             scale*5,near,mass/counts.clamp_min(1),mass,(p@m).sum(-1,keepdim=True),
             (logit.clamp(-10,10)@m)/counts.clamp_min(1)/4,focus@m*5,
             p.sum(-1,keepdim=True)/expected,p.square().sum(-1,keepdim=True)/expected,p.amax(-1,keepdim=True),
             (focus*p).sum(-1,keepdim=True),focus.amax(-1,keepdim=True),
             (p@p[:,:n]@m)/expected,(focus@p[:,:n])@m,(off@p[:,:n]@m)/(n*scale)]
        if self.aware:
            raw.extend(task_features(m))
        z=self.local(torch.stack(torch.broadcast_tensors(*raw),-1))
        source=z[:,:n].flatten(2)
        q=z[:,n:]
        context=[q,q.mean(2,keepdim=True).expand_as(q),q.amax(2,keepdim=True).expand_as(q)]
        for kernel in (p/expected,focus,off/(scale*(n+4)**.5)):
            context.append((kernel[:,n:]@source).reshape_as(q))
        return self.finish(torch.cat(context,-1)).squeeze(-1),logit[:,n:]

    def forward(self,g,c,m):
        return self.predict(g,c,m)[0]

    def training_loss(self,g,c,m,t,y):
        scores,link=self.predict(g,c,m)
        same=(t[None,:,None]==y[:,None,:]).float()
        names=cross_entropy(scores.flatten(0,1),t.repeat(len(g)))
        return names+.6*binary_cross_entropy_with_logits(link,same)


class Residual(nn.Module):
    """Matched head with a residual neighborhood, without learned graph updates."""
    def __init__(self):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(24,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU())
        self.mix=nn.Sequential(nn.Linear(192,64),nn.SiLU(),nn.Linear(64,1))

    def forward(self,g,c,m):
        n=m.size(1)
        edge,mask,off,scale,sim,norm,leverage=geometry(g,c,m)
        sim,leverage=sim[:,n:],leverage[:,n:]
        count=m.sum(1,keepdim=True)
        seen=count>0
        direct=(edge[:,n:,:,2]*1.6).softmax(-1)
        rem=(edge[:,n:,:,7]*1.6).softmax(-1)
        top=sim.masked_fill(~seen,-1.).amax(-1,keepdim=True)
        near=torch.stack([c.masked_fill(m[:,None,:,j]==0,-1).amax(2) for j in range(m.size(-1))],2)
        proto=g@(m/norm)
        votes=(proto/(scale*.65)).softmax(-1)
        raw=[count/4,seen.float(),seen.float().mean(2,keepdim=True),scale*5,norm/count.clamp_min(1),
             sim*5,sim/scale,top/scale,near/scale,(sim/scale).softmax(-1),leverage,direct@m*5,
             rem@m*5,direct@votes*5,rem@votes*5,direct@proto/scale,rem@proto/scale,
             votes.mean(1,keepdim=True)*5,direct.amax(-1,keepdim=True),rem.amax(-1,keepdim=True),
             (direct*c).sum(-1,keepdim=True)/scale,*task_features(m)]
        h=self.encode(torch.stack(torch.broadcast_tensors(*raw),-1))
        return self.mix(torch.cat([h,h.mean(2,keepdim=True).expand_as(h),
                                   h.amax(2,keepdim=True).expand_as(h)],-1)).squeeze(-1)
