"""Learn affinities on the candidate graph and enforce exchangeable missing names."""
import torch
from torch import nn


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
    # is only five-dimensional, even when original embeddings are large.
    norm=((g@m)*m).sum(1,keepdim=True).clamp_min(1.e-7).sqrt()
    w=m/norm
    h=g@w
    sim=torch.cat((h,c@w),1)
    coeff=torch.linalg.solve(w.mT@h+.20*torch.eye(5,device=g.device,dtype=g.dtype),sim.mT).mT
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


class Challenger(nn.Module):
    def __init__(self):
        super().__init__()
        self.edges=nn.Sequential(nn.Linear(8,16),nn.SiLU(),nn.Linear(16,2))
        self.encode=nn.Sequential(nn.Linear(20,48),nn.SiLU(),nn.Linear(48,24),nn.LayerNorm(24))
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
        near=torch.stack([off.masked_fill(m[:,None,:,j]==0,-1).amax(2) for j in range(5)],2)
        features=[known,known.sum(-1,keepdim=True),counts/4,seen.float(),seen.sum(-1,keepdim=True)/5,
                  scale*5,norm/counts.clamp_min(1),leverage,sim*5,sim/scale,top/scale,near/scale,
                  (sim/scale).softmax(-1),direct@m*5,residual@m*5,
                  direct.amax(-1,keepdim=True),residual.amax(-1,keepdim=True),
                  (direct*edge[...,2]).sum(-1,keepdim=True),(residual*edge[...,7]).sum(-1,keepdim=True),
                  edge[...,4].mean(-1,keepdim=True)]
        state=self.encode(torch.stack(torch.broadcast_tensors(*features),-1))
        for layer in self.rounds:
            state=layer(state,(direct,residual,contrast),m)
        return self.score(state[:,n:]).squeeze(-1)
