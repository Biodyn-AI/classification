"""Recalculate the paper's additional statistics from episode archives."""
import sys
from pathlib import Path
import numpy as np
from scipy.stats import t
HERE=Path(__file__).resolve().parent
MANY=HERE.parent/'incomplete'/'many'
sys.path.insert(0,str(MANY))
from statistics_many import estimates,save,PRIMARY,ABLATIONS


def contrast(arrays,eligible=None,mult=1):
    """Mean over fixed domains. Studentize the group-level ratio influences."""
    if eligible is None:
        eligible=[np.ones(a.shape[:2],bool) for a in arrays]
    records=[estimates(a.reshape(*mask.shape,-1).astype(float),mask) for a,mask in zip(arrays,eligible)]
    n=np.array([len(r[2]) for r in records])[:,None]
    means=np.mean([r[1] for r in records],0)
    if n.min()==1:
        return means,None,None
    v=np.stack([r[2].var(0,ddof=1) for r in records])/n/len(records)**2
    total=v.sum(0)
    df=total**2/np.maximum((v**2/(n-1)).sum(0),1.e-50)
    half=t.ppf(1-.025/mult,np.maximum(df,1))*np.sqrt(total)
    return means,means-half,means+half


def columns(names,stats):
    mean,lo,hi=stats
    row={}
    for i,name in enumerate(names):
        row[name]=mean[i]
        row[name+'_low']='' if lo is None else lo[i]
        row[name+'_high']='' if hi is None else hi[i]
    return row


def decompose():
    rows=[]
    for k in (5,10,20,30,50):
        with np.load(MANY/f'main{k}.npz') as raw:
            j,l=[list(raw['names']).index(v) for v in (PRIMARY,'wide_six+0.1')]
            for config,b in enumerate((k,2*k)):
                effects=[]
                masks=[]
                for domain in raw['domains']:
                    scores=raw[domain][:,:,config].astype(float)
                    count=raw[domain+'_missing'][:,:,config]
                    gap=scores[:,:,j]-scores[:,:,l]
                    new=gap[...,1]/k
                    known=(1-count/k)*gap[...,4]
                    np.testing.assert_allclose(new+known,gap[...,0],atol=2.e-6)
                    effects.append(np.stack([gap[...,0],known,new,gap[...,1]],-1))
                    masks.append(count>0)
                values=columns(['total','represented','missing','detection'],contrast(effects,masks))
                rows.append(dict(k=k,b=b,share=values['missing']/values['total'],**values))
    save('components.csv',rows)


def budget_terms(trials,k):
    acc=trials[...,0]
    floor=(trials[...,1]-1).clip(min=0)/k
    assert np.min(1-acc-floor)>-1.e-5
    return np.stack((acc,floor,1-acc-floor),-1)


def allocation():
    rows=[]
    for stage in ('main20','hard20','prior20','dino20'):
        with np.load(MANY/f'save_{stage}.npz') as saved,np.load(MANY/f'{stage}.npz') as raw:
            for tag,b in [(PRIMARY,20),('mix_25',25),('mix_30',30)]:
                for j,random_b in enumerate((20,40)):
                    values=[]
                    for d in raw['domains']:
                        a=saved[d][:,:,list(saved['names']).index(tag)].astype(float)
                        acc=raw[d][:,:,j,list(raw['names']).index(PRIMARY),0]
                        uniform=np.stack((acc,raw[d+'_missing'][:,:,j]),-1)
                        selected=budget_terms(a,20)
                        reference=budget_terms(uniform,20)
                        delta=(reference-selected)*[-1,1,1]
                        np.testing.assert_allclose(delta[:,:,0],delta[:,:,1:].sum(-1),atol=1.e-7)
                        values.append(np.concatenate([delta,selected,reference],-1))
                    fields=['gain','floor_reduction','residual_reduction','selected','selected_floor',
                            'selected_residual','uniform','uniform_floor','uniform_residual']
                    rows.append(dict(stage=stage,b=b,random_b=random_b,**columns(fields,contrast(values))))
    save('allocation.csv',rows)


def open_set(tag):
    rows=[]
    with np.load('experiment/'+tag+'.npz') as raw:
        cells={d:raw[d].astype(float) for d in raw['domains']}
        names=list(raw['names'])
        for d in [*cells,'pooled']:
            values=np.concatenate(list(cells.values()),axis=0) if d=='pooled' else cells[d]
            assert ((values>=0)&(values<=1)).all()
            assert np.all(values[...,2]<=values[...,:2].min(-1)+1.e-6)
            for i,shots in enumerate(raw['shots']):
                for j,name in enumerate(names):
                    row=dict(domain=d,shots=shots,method=name,episodes=len(values))
                    for m,metric in enumerate(raw['metrics']):
                        row[metric]=values[:,i,j,m].mean()
                        # MC uncertainty of paired draws conditional on these test classes.
                        diffs=[v[:,i,names.index('mix'),m]-v[:,i,j,m] for v in
                               (cells.values() if d=='pooled' else [values])]
                        se=sum(np.var(delta,ddof=1)/len(delta) for delta in diffs)**.5/len(diffs)
                        row['gain_'+metric]=np.mean(diffs)
                        row['mc_se_'+metric]=se
                    rows.append(row)
        if tag=='fold':
            with np.load(MANY/'open.npz') as prev:
                for d in cells:
                    for current,past in [('mix','wide_mix'),('ref','wide_six')]:
                        a=cells[d][:,:,names.index(current)]
                        b=prev[d][:,:,list(prev['names']).index(past)]
                        assert np.max(np.abs(a.mean(0)-b.mean(0)))<.0002
    save(tag+'.csv',rows)


def controls():
    rows=[]
    with np.load(MANY/'main20.npz') as main,np.load('experiment/stability.npz') as stability,\
            np.load('experiment/recent_fixed.npz') as recent:
        original=list(main['names'])
        labels=original+list(stability['names'])+list(recent['names'])
        controls=[s for s in original if not s.startswith(ABLATIONS)]
        assert len(controls)==42
        masks=[main[d+'_missing'][:,:,0]>0 for d in main['domains']]
        all_scores=[]
        for d,mask in zip(main['domains'],masks):
            a=main[d][:,:,0]
            s=stability[d]
            # The average is accumulated in a different order in the seed replay.
            assert abs(a[:,:,original.index(PRIMARY),0].mean()-s[:,:,list(stability['names']).index('mix'),0].mean())<.0001
            all_scores.append(np.concatenate([a,s,recent[d]],2).astype(float))
        j=labels.index(PRIMARY)
        deltas=[a[:,:,j:j+1]-a for a in all_scores]
        bonf=contrast([v[...,0] for v in deltas],masks,42)
        for i,name in enumerate(labels):
            scores=[s[:,:,i] for s in all_scores]
            mean=contrast(scores,masks)[0]
            gap=columns(['accuracy_gain','detection_gain','naming_gain','false_alarm_gain','known_gain'],
                        contrast([v[:,:,i] for v in deltas],masks))
            rows.append(dict(method=name,accuracy=mean[0],detection=mean[1],naming=mean[2],
                             false_alarm=mean[3],known=mean[4],**gap,
                             simultaneous_low=bonf[1][i] if name in controls else ''))
        for i,seed in enumerate((149,157,167)):
            j,l=labels.index('mix_'+str(i)),labels.index('ref_'+str(i))
            gap=columns(['accuracy_gain','detection_gain','naming_gain','false_alarm_gain','known_gain'],
                        contrast([s[:,:,j]-s[:,:,l] for s in all_scores],masks))
            rows.append({**dict.fromkeys(rows[0],''),'method':f'paired_seed_{seed}',**gap})
    save('extended.csv',rows)


if __name__=='__main__':
    decompose()
    allocation()
    for tag in ('standard','fold'):
        open_set(tag)
    controls()
