"""Choose a batch of labels before observing any answers, from the candidate pool alone."""
import random
import time
from pathlib import Path
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits as bce
from networks import triangles
from train_many import bank,sample

SEEDS=(311,313,317)


def targets(c,t,y,selected,k):
    # For every possible next purchase, replay one-nearest-neighbor predictions
    # on disjoint source queries. A purchase can also make a correct answer wrong.
    best,idx=c.masked_fill(~selected[:,None,:],-torch.inf).max(-1)
    right=(y.gather(1,idx)==t)&selected.any(1,keepdim=True)
    after=(t[None,:,None]==y[:,None,:])
    gain=((c>best[:,:,None])*(after.float()-right[:,:,None].float())).mean(1)*k
    novel=~((y[:,:,None]==y[:,None,:])&selected[:,None,:]).any(-1)
    return gain,novel


class Acquisition(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(6,16),nn.SiLU(),nn.Linear(16,6))
        self.link=nn.Sequential(nn.Linear(18,24),nn.SiLU(),nn.Linear(24,2))
        self.head=nn.Sequential(nn.Linear(14,32),nn.SiLU(),nn.Linear(32,16))
        self.score=nn.Sequential(nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2))

    def edges(self,x,k):
        n=x.size(1)
        diag=torch.eye(n,device=x.device,dtype=torch.bool)
        off=(x@x.mT).masked_fill(diag,0.)
        scale=(off.square().mean(2,keepdim=True)+.001).sqrt()
        local=off/scale
        shared=local@local.mT/n
        raw=torch.stack(torch.broadcast_tensors(off*5,local,local.mT,scale*5,scale.mT*5,shared*2),-1)
        z=self.encode(raw).masked_fill(diag[...,None],0.)
        link,weight=self.link(torch.cat([raw,z,triangles(z)],-1)).unbind(-1)
        focus=(weight+1.6*local).masked_fill(diag,-torch.inf).softmax(-1)
        p=link.sigmoid().masked_fill(diag,0.)
        mass=p*k/n
        base=[scale.squeeze(-1)*5,local.amax(-1),focus.amax(-1),focus.sum(1),
              mass.sum(2),mass.sum(1),p.amax(-1),(p*focus).sum(-1)]
        return link,local,focus,mass,p,base

    def forward(self,edges,selected,k):
        link,local,focus,mass,p,base=edges
        s=selected.float()
        top=local.masked_fill(~selected[:,None,:],-10.).amax(-1).clamp_min(0.)
        features=[*base,s,s.sum(-1,keepdim=True)/k,top,(focus*s[:,None,:]).sum(-1),
                  (p*s[:,None,:]).sum(-1),(p*s[:,None,:]).amax(-1)]
        h=self.head(torch.stack(torch.broadcast_tensors(*features),-1))
        context=h.mean(1,keepdim=True).expand_as(h)
        return self.score(torch.cat([h,focus@h,mass@h,context],-1)).unbind(-1)


@torch.inference_mode()
def policy(x,b,models,k=20,bonus=.25):
    # The bonus rewards coverage even if 1-NN would not benefit immediately.
    edges=[net.edges(x,k) for net in models]
    selected=torch.zeros(x.shape[:2],dtype=torch.bool,device=x.device)
    order=[]
    for _ in range(b):
        score=0.
        for net,features in zip(models,edges):
            gain,logit=net(features,selected,k)
            score=score+gain+bonus*logit.sigmoid()
        choice=score.masked_fill(selected,-torch.inf).argmax(1,keepdim=True)
        selected.scatter_(1,choice,True)
        order.append(choice)
    return torch.cat(order,1)


def fit(seed,steps=3000):
    rng=random.Random(seed)
    torch.manual_seed(seed)
    source=bank('wide')
    net=Acquisition().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0025)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0001)
    total=torch.zeros(3,device='cuda')
    start=time.monotonic()
    for i in range(steps):
        k=rng.choice([10,15,20,20,20,25,30])
        n=120
        count=rng.randint(0,2*k-1)
        x,z,_,t,y=sample(source,32,k,n,count,shots=5)
        selected=torch.arange(n,device=x.device).expand(len(x),n)<count
        # Mix prefix trajectories with trajectories of the current policy.
        if i>400 and rng.random()<.25 and count:
            ids=policy(x,count,[net],k)
            selected=torch.zeros_like(selected).scatter_(1,ids,True)
        gain,novel=targets(z@x.mT,t,y,selected,k)
        edges=net.edges(x,k)
        pred,logit=net(edges,selected,k)
        same=(y[:,:,None]==y[:,None,:]).float()
        mask=(~selected).float()
        gain_loss=((pred-gain).square()*mask).mean()
        coverage=(bce(logit,novel.float(),reduction='none')*mask).mean()
        links=bce(edges[0],same)
        losses=torch.stack((gain_loss,.2*coverage,.5*links))
        opt.zero_grad(set_to_none=True)
        losses.sum().backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        sched.step()
        total+=losses.detach()
        if (i+1)%300==0:
            print(seed,i+1,(total/300).tolist(),round(time.monotonic()-start,1),flush=True)
            assert torch.isfinite(total).all()
            total.zero_()
    torch.save(net.cpu().state_dict(),f'acquire_{seed}.pt')


def load_policy(device):
    nets=[]
    for seed in SEEDS:
        net=Acquisition()
        path=Path(__file__).with_name(f'acquire_{seed}.pt')
        net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        nets.append(net.to(device).eval())
    return nets


if __name__=='__main__':
    for s in SEEDS:
        fit(s)
