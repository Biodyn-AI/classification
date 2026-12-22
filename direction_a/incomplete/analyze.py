"""Paired comparisons. One cluster per disjoint set of five classes."""
import sys
import csv
from pathlib import Path
import numpy as np
from scipy.stats import t
from cases import STAGES,BUDGETS


def estimates(scores,mask):
    # Ratio estimate for conditional cells, retaining groups with zero draws.
    number=int(mask.sum())
    if not number:
        return None
    denominator=mask.mean(1,keepdims=True)
    numerator=(scores*mask[:,:,None]).mean(1)
    mean=numerator.mean(0)/denominator.mean()
    influence=(numerator-denominator*mean)/denominator.mean()
    return number,mean,influence


def effect(records,a,b):
    means=np.array([v[1] for v in records])
    diff=means[:,a]-means[:,b]
    n=np.array([len(v[2]) for v in records])
    variances=np.array([(v[2][:,a]-v[2][:,b]).var(ddof=1) for v in records])/n/len(records)**2
    se=np.sqrt(variances.sum())
    if se<1.e-12:
        half=0.
    else:
        degrees=se**4/np.sum(variances**2/(n-1))
        half=t.ppf(.975,degrees)*se
    return dict(model=means[:,a].mean(),control=means[:,b].mean(),gain=diff.mean(),
                low=diff.mean()-half,high=diff.mean()+half,wins=int((diff>0).sum()),
                domains=len(records),groups=n.sum(),draws=sum(v[0] for v in records))


def save(file,rows):
    with open(file,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow({k:f'{v:.9f}' if isinstance(v,(float,np.floating)) else v for k,v in row.items()})


def analyze(stage):
    domains=STAGES[stage]
    scores,missing={},{}
    with np.load(Path(__file__).with_name(stage+'.npz')) as file:
        methods=list(file['names'])
        for d in domains:
            keys=[k for k in file.files if k.rsplit('_',1)[0]==d]
            scores[d]=np.stack([file[k] for k in keys]).astype(float)
            missing[d]=np.stack([file['absent_'+k] for k in keys])
            assert len(keys)>=2 and np.isfinite(scores[d]).all()
    primary=methods.index('residual' if 'residual' in methods else 'message')
    rows,diagnostics=[],[]
    for j,b in enumerate(BUDGETS):
        for label in ('all','incomplete','one','several','complete'):
            stats={}
            for d in domains:
                r=missing[d][:,:,j]
                mask={'all':r>=0,'incomplete':r>0,'one':r==1,'several':r>1,'complete':r==0}[label]
                values=scores[d][:,:,j]
                ans=estimates(values[:,:,:,0],mask)
                if ans is None:
                    continue
                stats[d]=ans
                if label=='incomplete':
                    for k,m in enumerate(methods):
                        hit=values[:,:,k,1][mask].mean()
                        false=values[:,:,k,2][mask].mean()
                        diagnostics.append(dict(domain=d,budget=b,method=m,draws=ans[0],
                            rate=mask.mean(),missing_hit=hit,seen_hit=ans[1][k]-hit,
                            unseen_recall=(5*values[:,:,k,1][mask]).mean(),
                            false_rate=(5*values[:,:,k,2][mask]/(5-r[mask])).mean()))
            # Avoid silently changing the aggregate if a rare stratum disappears.
            sets=[(d,[v]) for d,v in stats.items()]
            if len(stats)==len(domains):
                sets.insert(0,('pooled',list(stats.values())))
            for domain,records in sets:
                for k,method in enumerate(methods):
                    if k==primary:
                        continue
                    rows.append(dict(domain=domain,budget=b,subset=label,versus=method,
                                     **effect(records,primary,k)))
    save(stage+'_effects.csv',rows)
    save(stage+'_errors.csv',diagnostics)
    for row in rows:
        if row['domain']=='pooled' and row['budget']==5 and row['subset']=='incomplete':
            print(row['versus'],*[round(100*row[k],3) for k in ('model','control','gain','low','high')],row['wins'])


if __name__=='__main__':
    analyze(sys.argv[1])
