"""Accuracy on common selected prefixes and across labeling budgets."""
from pathlib import Path
import sys
import numpy as np
from statistics_many import ABLATIONS,PRIMARY,save
from purchases import summarize


def rows_for(path):
    stage=path.stem.removeprefix('save_')
    with np.load(path) as a,np.load(path.with_name(stage+'.npz')) as orig:
        methods=list(a['names'])
        assert methods[:-4]==list(orig['names'])
        domains=list(a['domains'])
        cells={}
        for d in domains:
            random=orig[d][:,:,:,list(orig['names']).index(PRIMARY),0]
            vals=a[d]
            assert vals.shape[:2]==random.shape[:2]
            cells[d]=np.concatenate([vals,np.stack((random,orig[d+'_missing']),-1)],2)
        methods+=['random_20','random_40']
    subsets={d:[cells[d]] for d in domains}
    subsets['pooled']=list(cells.values())
    if stage=='prior20':
        # The matched DBpedia candidate is in group 3. Exclude the whole group.
        subsets['clean']=[np.delete(cells[d],3,0) if d=='dbpedia' else cells[d] for d in domains]
    for domain,arrays in subsets.items():
        for ref in [PRIMARY,'random_40']:
            for method,row in summarize(arrays,methods,ref).items():
                is_control=method in methods[:-6] and not method.startswith(ABLATIONS)
                yield dict(stage=stage,domain=domain,control20=int(is_control),**row)


if __name__=='__main__':
    save('savings.csv',[row for f in sys.argv[1:] for row in rows_for(Path(f))])
