"""Paired changes on the full sample, with no exclusions after acquisition."""
import sys
from pathlib import Path
import numpy as np
from statistics_many import estimates,intervals,save


def summarize(arrays,names,primary):
    records=[]
    for a in arrays:
        assert np.isfinite(a).all() and (a[...,0]>=0).all() and (a[...,0]<=1).all()
        shape=a.shape[:2]
        draws,mean,influence=estimates(a.reshape(*shape,-1).astype(float),np.ones(shape,bool))
        records.append((draws,mean.reshape(-1,2),influence.reshape(len(a),-1,2),None))
    mean,gap,half=intervals(records,names.index(primary))
    rows={}
    for i,name in enumerate(names):
        row=dict(method=name,primary=primary,groups=sum(len(a) for a in arrays),draws=sum(r[0] for r in records))
        for j,key in enumerate(('accuracy','missing')):
            row[key]=mean[i,j]
            row['gain_'+key]=gap[i,j]
            row['low_'+key]='' if half is None else gap[i,j]-half[i,j]
            row['high_'+key]='' if half is None else gap[i,j]+half[i,j]
        rows[name]=row
    return rows


def rows_for(path):
    stage=path.stem.removeprefix('buy_')
    with np.load(path) as a,np.load(path.with_name(stage+'.npz')) as orig:
        methods=list(a['names'])
        domains=list(a['domains'])
        cells={d:a[d] for d in domains}
        for j,b in enumerate(a['budgets']):
            for d,cell in cells.items():
                # Same unconditioned sample and query weighting as the inherited-label run.
                for method,old in [('mix_random','wide_mix+0.1'),('six_random','wide_six+0.1')]:
                    actual=cell[:,:,j,methods.index(method)]
                    np.testing.assert_array_equal(actual[...,1],orig[d+'_missing'][:,:,j])
                    old_score=orig[d][:,:,j,list(orig['names']).index(old),0]
                    np.testing.assert_allclose(actual[...,0],old_score,atol=1.e-5)
                for i in range(0,len(methods),2):
                    np.testing.assert_array_equal(cell[:,:,j,i,1],cell[:,:,j,i+1,1])
            for domain in [*domains,'pooled']:
                subset=domains if domain=='pooled' else [domain]
                for head in ('mix','six'):
                    ix=[i for i,name in enumerate(methods) if name.startswith(head+'_')]
                    arrays=[cells[d][:,:,j,ix,:] for d in subset]
                    rows=summarize(arrays,[methods[i] for i in ix],head+'_gain_coverage')
                    for row in rows.values():
                        yield dict(stage=stage,budget=b,domain=domain,**row)


if __name__=='__main__':
    save('purchases.csv',[row for f in sys.argv[1:] for row in rows_for(Path(f))])
