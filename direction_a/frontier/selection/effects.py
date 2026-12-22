"""Recompute paired effects using held-out group outcomes, without features or a GPU."""
import csv
from pathlib import Path
import numpy as np
from scipy.stats import t
from design import FRESH, OLD, BUDGETS


def allocate(priority):
    # A decision sees one priority per task, only for the current number purchased.
    groups,draws,_=priority.shape
    cols=np.arange(draws)
    ids=np.zeros((groups,draws),int)
    for _ in range(groups*5):
        live=np.take_along_axis(priority,ids[:,:,None],axis=-1)[:,:,0]
        live[ids==10]=-np.inf
        ids[live.argmax(0),cols]+=1
    return ids+5


def estimate(arrays,point,jack):
    n=np.array(list(map(len,arrays)))
    v=np.array([a.var(ddof=1) for a in arrays])
    parts=v*((n-1)**2/n if jack else 1/n)/len(n)**2
    if parts.sum()<1.e-25:
        return point,point
    df=parts.sum()**2/np.sum(parts**2/(n-1))
    half=float(t.ppf(.975,df)*np.sqrt(parts.sum()))
    return point-half,point+half


def contrast(a,b,sets,jack=False):
    first=np.mean([a[d][0] for d in sets])
    second=np.mean([b[d][0] for d in sets])
    diff=first-second
    arrays=[a[d][1]-b[d][1] for d in sets]
    low,high=estimate(arrays,diff,jack)
    return dict(score=first,reference=second,gain=diff,low=low,high=high,
                domains=sum(a[d][0]>b[d][0] for d in sets),groups=sum(map(len,arrays)))


def plans(rank,direct):
    # Dimensions: groups x draws x budget (5..15) x metric.
    equal=np.full(rank.shape[:2],10)
    r=allocate(rank[:,:,:,4])
    return {'adaptive':(rank,r),'equal':(rank,equal),'shift':(rank,np.roll(r,1,axis=1)),
            'direct':(direct,allocate(direct[:,:,:,4])),
            'fewest':(rank,allocate(-rank[:,:,:,3]-np.arange(11)/20)),
            'direct_equal':(direct,equal)}


def pooled_cost(rank,direct):
    scores={}
    for i in range(-1,len(rank)):
        keep=np.arange(len(rank))!=i
        for method,(table,ids) in plans(rank[keep],direct[keep]).items():
            assert np.all(ids.sum(0)==10*len(ids))
            for j,metric in enumerate(['proto','posterior']):
                acc=np.take_along_axis(table[:,:,:,j],ids[:,:,None]-5,axis=2).mean()
                scores.setdefault((method,metric),[]).append(acc)
    return {k:(v[0],np.array(v[1:])) for k,v in scores.items()}


def save(rows,path):
    with open(path,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        for row in rows:
            writer.writerow({k:f'{v:.9f}' if isinstance(v,(float,np.floating)) else v for k,v in row.items()})


def main():
    by_rule={}
    collected={}
    with np.load(Path(__file__).with_name('outcomes.npz')) as data:
        metrics=list(data['metrics'])
        cols=list(data['cols'])
        for d in FRESH+OLD:
            a=np.stack([data[k] for k in data if k.rsplit('_',1)[0]==d]).astype(float)
            assert np.isfinite(a).all() and metrics[3:5]==['classes','gain']
            for j,col in enumerate(cols):
                name,b=col.split(':')
                for i,head in enumerate(metrics):
                    stats=a[:,:,j,i].mean(1)
                    by_rule.setdefault((name,int(b),head),{})[d]=stats.mean(),stats
            def table(rule):
                return a[:,:,[cols.index(f'{rule}:{b}') for b in range(5,16)]]
            collected[d]=pooled_cost(table('rank'),table('direct'))
    fixed,batch=[],[]
    for label,domains in [('fresh',FRESH),('earlier',OLD)]+[(s,[s]) for s in FRESH+OLD]:
        for (rule,b,head),ref in by_rule.items():
            if b not in BUDGETS or head in ['p_new','gain']:
                continue
            def add(size,metric,base=ref):
                fixed.append(dict(dataset=label,budget=size,head=metric,control=rule,
                    cost=b,readout=head,**contrast(by_rule['rank',size,metric],base,domains)))
            add(b,head)
            if head=='proto' and b==10:
                add(9,'proto')
            if head=='proto' and b==15 and rule=='random':
                add(10,'proto')
            if head in ['proto','seen']:
                add(b,'posterior')
        for method,head in collected[domains[0]]:
            def collate(k):
                return {d:collected[d][k,head] for d in domains}
            batch.append(dict(dataset=label,head=head,control=method,
                              **contrast(collate('adaptive'),collate(method),domains,True)))
    save(fixed,'comparisons.csv')
    save(batch,'shared.csv')


if __name__=='__main__':
    main()
