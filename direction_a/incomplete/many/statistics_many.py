"""Fixed-domain estimates and paired class-group intervals for variable-way tasks."""
from pathlib import Path
import re
import sys
import numpy as np
from scipy.stats import t

sys.path.append(str(Path(__file__).resolve().parent.parent))
from analyze import estimates,save

PRIMARY='wide_mix+0.1'
METRICS=('accuracy','detection','correct_name','false_alarm','known_accuracy')
ABLATIONS=('short_graph','wide_graph','short_pairs','wide_pairs','short_mix','wide_mix')


def summarize(scores,r,k,complete):
    # Accuracy decomposes into seen and missing ID recall. Exchangeable
    # missing IDs imply detection = r times missing ID recall on each draw.
    assert np.isfinite(scores).all() and ((0<=r)&(r<k)).all()
    count=r[...,None]
    np.testing.assert_allclose(scores[...,0],((k-count)*scores[...,4]+count*scores[...,2])/k,atol=3.e-6)
    np.testing.assert_allclose(scores[...,1],count*scores[...,2],atol=3.e-6)
    if complete:
        assert (r==0).all()
    mask=r==0 if complete else r>0
    if not mask.any():
        return None
    draws,mean,influence=estimates(scores.reshape(*r.shape,-1).astype(float),mask)
    shape=scores.shape[2:]
    return draws,mean.reshape(shape),influence.reshape(-1,*shape),r[mask].mean()


def intervals(records,primary):
    mean=np.mean([v[1] for v in records],axis=0)
    gap=mean[[primary]]-mean
    groups=np.array([len(v[2]) for v in records])[:,None,None]
    if groups.min()==1:
        return mean,gap,None
    # Pair within the same class group before calculating the variance.
    # Divide by D² for D equally weighted, independent, fixed domains.
    variances=np.stack([(a[:,[primary]]-a).var(0,ddof=1) for _,_,a,_ in records])
    v=variances/groups/len(records)**2
    total=v.sum(0)
    df=total**2/np.maximum((v**2/(groups-1)).sum(0),1.e-40)
    return mean,gap,t.ppf(.975,np.maximum(df,1))*np.sqrt(total)


def rows_for(path):
    stage=Path(path).stem
    k=int(re.search(r'\d+$',stage).group())
    with np.load(path) as archive:
        methods=archive['names'].tolist()
        assert len(set(methods))==len(methods)
        primary=methods.index(PRIMARY)
        configs=archive['configs'].tolist()
        cells={d:(archive[d],archive[d+'_missing']) for d in archive['domains'].tolist()}
    for scores,r in cells.values():
        assert scores.shape==(*r.shape,len(methods),len(METRICS)) and r.shape[2]==len(configs)
    subsets={d:[d] for d in cells}
    subsets['pooled']=list(cells)
    if stage.startswith('main'):
        subsets['sensitivity']=[d for d in cells if d not in ('adversarial','tiny')]
    for j,config in enumerate(configs):
        complete=config not in ('random','double')
        budget=k*{'double':2,'five':5,'five_pool':5}.get(config,1)
        stats={d:summarize(x[:,:,j],r[:,:,j],k,complete) for d,(x,r) in cells.items()}
        for domain,domains in subsets.items():
            # Never silently change which domains contribute to a pooled estimate.
            if not domains or any(stats[d] is None for d in domains):
                continue
            records=[stats[d] for d in domains]
            mean,gap,half=intervals(records,primary)
            mean_r=np.mean([v[3] for v in records])
            for i,method in enumerate(methods):
                row=dict(stage=stage,k=k,config=config,budget=budget,domain=domain,method=method,
                         comparator=int(not method.startswith(ABLATIONS)),
                         groups=sum(len(v[2]) for v in records),draws=sum(v[0] for v in records),
                         mean_r=mean_r,ceiling=1-max(mean_r-1,0)/k)
                for h,metric in enumerate(METRICS):
                    defined=not (complete and metric in ('detection','correct_name'))
                    ci=defined and half is not None
                    row[metric]=mean[i,h] if defined else ''
                    row['gain_'+metric]=gap[i,h] if defined else ''
                    row['low_'+metric]=gap[i,h]-half[i,h] if ci else ''
                    row['high_'+metric]=gap[i,h]+half[i,h] if ci else ''
                yield row


if __name__=='__main__':
    for filename in sys.argv[1:]:
        path=Path(filename)
        save(path.with_name(path.stem+'_report.csv'),list(rows_for(path)))
