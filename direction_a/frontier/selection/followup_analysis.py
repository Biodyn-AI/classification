"""Reported paired differences from archived scores. No GPU or new test access."""
from pathlib import Path
import numpy as np
from effects import contrast,save
from design import BUDGETS

DOMAINS=('birds','food','glyphs','news')
SELECTORS=('weighted','reduced','kmeans','random','rank')


def summarize(table,heads,column):
    assert table.ndim==4 and table.shape[2:]==(15,len(heads))
    groups=table[:,:,column,:].mean(1)
    out={name:(values.mean(),values) for name,values in zip(heads,groups.T)}
    # This oracle chooses one head per dataset and budget, not per group or draw.
    out['best_standard']=max((out[h] for h in heads if h not in ('seen','full')),key=lambda v:v[0])
    return out


def main():
    with np.load(Path(__file__).with_name('followup.npz')) as archive:
        heads=list(archive['heads'])
        by_domain={d:np.stack([archive[k] for k in archive if k.startswith(d+'_')]).astype(float)
                   for d in DOMAINS}
    assert [len(by_domain[d]) for d in DOMAINS]==[40,20,131,4]
    rows=[]
    for j,selector in enumerate(SELECTORS):
        for i,b in enumerate(BUDGETS):
            effects={d:summarize(table,heads,j*3+i) for d,table in by_domain.items()}
            for label,domains in [('all',DOMAINS)]+[(s,[s]) for s in DOMAINS]:
                for head in heads+['best_standard']:
                    if head=='full':
                        continue
                    a={d:effects[d]['full'] for d in domains}
                    ref={d:effects[d][head] for d in domains}
                    diff=contrast(a,ref,domains)
                    if head=='best_standard':
                        # The same data chose this reference. Avoid a fixed-method interval.
                        diff['low']=diff['high']=''
                    rows.append(dict(dataset=label,selector=selector,budget=b,control=head,**diff))
    save(rows,'readout_effects.csv')


if __name__=='__main__':
    main()
