"""Descriptive open-set scores. The same 20 classes recur in every episode."""
import numpy as np
from statistics_many import save

rows=[]
with np.load('open.npz') as a:
    metric_names=a['metrics']
    cells={d:a[d].astype(float) for d in a['domains']}
    for x in cells.values():
        assert x.shape==(640,2,7,3)
        assert np.all((0<=x)&(x<=1)) and (x[:,:,:,2]<=x[:,:,:,:2].min(-1)+1.e-6).all()
    means={d:x.mean(0) for d,x in cells.items()}
    means['pooled']=np.mean(list(means.values()),0)
    for d,cell in means.items():
        for shot,values in zip(a['shots'],cell):
            for name,metrics in zip(a['names'],values):
                rows.append(dict(domain=d,shots=shot,method=name,**dict(zip(metric_names,metrics))))
save('open_summary.csv',rows)
