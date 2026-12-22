"""Estimate same-class relations through shared neighbors, then attach known IDs."""
import torch
from torch import nn
from torch.nn.functional import cross_entropy,binary_cross_entropy_with_logits
from challenger import geometry


def triangles(z):
    # For every receiver and candidate, compare their evidence about third points.
    n=z.shape[2]
    h=z.permute(0,3,1,2)
    return (h@h[:,:,:n].mT/n).permute(0,2,3,1)


class PairNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.first=nn.Sequential(nn.Linear(8,16),nn.SiLU(),nn.Linear(16,6))
        self.second=nn.Sequential(nn.Linear(20,24),nn.SiLU(),nn.Linear(24,5))
        self.edge=nn.Sequential(nn.Linear(18,16),nn.SiLU(),nn.Linear(16,2))
        self.local=nn.Sequential(nn.Linear(24,48),nn.SiLU(),nn.Linear(48,24))
        self.finish=nn.Sequential(nn.Linear(144,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))

    def predict(self,g,c,m):
        n=m.size(1)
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
        near=torch.stack([p.masked_fill(m[:,None,:,j]==0,0.).amax(2) for j in range(5)],-1)
        mass=p@m
        raw=[counts/4,seen.float(),seen.sum(2,keepdim=True)/5,labels,labels.sum(2,keepdim=True),
             norm/counts.clamp_min(1),leverage,sim/scale,sim.masked_fill(~seen,-1.).amax(-1,keepdim=True)/scale,
             scale*5,near,mass/counts.clamp_min(1),mass,(p@m).sum(-1,keepdim=True),
             (logit.clamp(-10,10)@m)/counts.clamp_min(1)/4,focus@m*5,
             p.sum(-1,keepdim=True)/12,p.square().sum(-1,keepdim=True)/12,p.amax(-1,keepdim=True),
             (focus*p).sum(-1,keepdim=True),focus.amax(-1,keepdim=True),
             (p@p[:,:n]@m)/12,(focus@p[:,:n])@m,(off@p[:,:n]@m)/(60*scale)]
        z=self.local(torch.stack(torch.broadcast_tensors(*raw),-1))
        source=z[:,:n].flatten(2)
        q=z[:,n:]
        context=[q,q.mean(2,keepdim=True).expand_as(q),q.amax(2,keepdim=True).expand_as(q)]
        for kernel in (p/12,focus,off/(scale*8)):
            context.append((kernel[:,n:]@source).reshape_as(q))
        return self.finish(torch.cat(context,-1)).squeeze(-1),logit[:,n:]

    def forward(self,g,c,m):
        return self.predict(g,c,m)[0]

    def training_loss(self,g,c,m,t,y):
        scores,link=self.predict(g,c,m)
        same=(t[None,:,None]==y[:,None,:]).float()
        names=cross_entropy(scores.flatten(0,1),t.repeat(len(g)))
        return names+.6*binary_cross_entropy_with_logits(link,same)
