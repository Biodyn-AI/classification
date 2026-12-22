"""Variable number of classes, labels and unlabeled examples in each source task."""
import random
import sys
import time
import numpy as np
import torch
from torch.nn.functional import normalize,one_hot,cross_entropy
from networks import Graph,PairNet,Residual

SEEDS=(149,157,167)
MODELS={'graph':Graph,'pairs':PairNet,'ref':Residual}


def bank(name):
    with np.load(name+'.npz') as raw:
        x=torch.tensor(raw['x'],dtype=torch.float32,device='cuda')
        counts=raw['counts'].tolist()
    return normalize(x,dim=-1),counts


def sample(source,b,k,n,paid,shots=4,noise=True):
    rows,counts=source
    device=rows.device
    allowed=[j for j,v in enumerate(counts) if v>=k]
    assert allowed and paid<=n and n<=(48-shots)*k
    domain=torch.tensor(allowed,device=device)[torch.randint(len(allowed),(b,1),device=device)]
    sizes=torch.tensor(counts,device=device)
    starts=sizes.cumsum(0)-sizes
    rand=torch.rand(b,max(counts),device=device)
    present=torch.arange(max(counts),device=device)<sizes[domain]
    classes=rand.masked_fill(~present,-1).topk(k).indices+starts[domain]
    order=torch.rand(b,k,48,device=device).argsort(2)
    span=48-shots
    bias=torch.randn(b,k,1,device=device)*.075*torch.rand(b,1,1,device=device).square()
    indices=(torch.rand(b,k,span,device=device).log()-bias).flatten(1).topk(n).indices
    indices=indices.gather(1,torch.rand(b,n,device=device).argsort(1))
    y=indices//span
    x=rows[classes.gather(1,y),order[:,:,:span].flatten(1).gather(1,indices)]
    z=rows[classes[:,:,None],order[:,:,span:]].flatten(1,2)
    center=x.mean(1,keepdim=True)
    x,z=normalize(x-center,dim=-1),normalize(z-center,dim=-1)
    if noise:
        v=torch.randn(b,n+k*shots,64,device=device)
        v=normalize(v-v[:,:n].mean(1,keepdim=True),dim=-1)
        a=.28*torch.rand(b,1,1,device=device).pow(3)
        x=torch.cat([x*(1-a).sqrt(),v[:,:n]*a.sqrt()],-1)
        z=torch.cat([z*(1-a).sqrt(),v[:,n:]*a.sqrt()],-1)
    m=one_hot(y,k).float()*(torch.arange(n,device=device)<paid).unsqueeze(-1)
    return x,z,m,torch.arange(k,device=device).repeat_interleave(shots),y


def fit(size,seed,steps=2600):
    source=bank(size)
    rng=random.Random(seed)
    torch.manual_seed(seed)
    nets={key:cls().cuda() for key,cls in MODELS.items()}
    params=[p for net in nets.values() for p in net.parameters()]
    opt=torch.optim.AdamW(params,lr=.0022)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00008)
    loss_sum=torch.zeros(len(nets),device='cuda')
    start=time.monotonic()
    for i in range(steps):
        k=rng.choice([5,8,10,12,15] if size=='short' else [5,8,10,12,15,20,25,30])
        n=rng.choice([60,90,120] if k<=15 else [90,120])
        paid=min(n,round(k*rng.choice([.5,1,1,1,1.5,2,2,3])))
        shots=max(2,60//k)
        b=max(8,min(56,42000//((n+shots*k)*k)))
        x,z,m,t,y=sample(source,b,k,n,paid,shots)
        g,c=x@x.mT,z@x.mT
        losses=[]
        for key,net in nets.items():
            if key=='pairs':
                loss=net.training_loss(g,c,m,t,y)
            else:
                loss=cross_entropy(net(g,c,m).flatten(0,1),t.repeat(b))
            losses.append(loss)
        opt.zero_grad(set_to_none=True)
        loss=torch.stack(losses)
        loss.sum().backward()
        for net in nets.values():
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        sched.step()
        loss_sum+=loss.detach()
        if (i+1)%200==0:
            print(size,seed,i+1,(loss_sum/200).tolist(),round(time.monotonic()-start,1),flush=True)
            assert torch.isfinite(loss_sum).all()
            loss_sum.zero_()
    for key,net in nets.items():
        torch.save(net.cpu().state_dict(),f'many_{size}_{key}_{seed}.pt')


if __name__=='__main__':
    for s in SEEDS:
        fit(sys.argv[1],s)
