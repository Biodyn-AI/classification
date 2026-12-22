"""Four independent evaluations with the same frozen encoders. Stage with embed.py."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
from pathlib import Path
import sys
import time

import numpy as np


SOURCES={
    'dbpedia':('DeveloperOats/DBPedia_Classes','4d0aa96069f24063697e4df63b95be78d3f7fb7d',{
        'DBPEDIA_train.csv':'7de9a39d091339d24ba0104c5c9701fae9808002b68882d2e5a7d28072ce9ff8',
        'DBPEDIA_test.csv':'8e26d4c21c691bf1d485215915d1f1a73fb9555ab944df79829d01d2887ed2c6'}),
    'ledgar':('coastalcph/lex_glue','c23fdff1a6bf74e0e1a71cb86f1e781d37da888c',{
        'ledgar/train-00000-of-00001.parquet':'e2901d9e019f5652dadda839d488155c681e50b90bd33f00574949418827867d',
        'ledgar/test-00000-of-00001.parquet':'af9ed0ec09545d39449ffddca3996a1a7774e2bd0a9d6fc09d4e9dd067892a7a'}),
    'berlin':('sdiaeyu6n/tu-berlin','e7c6c0dedcf2aa4ca060878893bca8d77ef699f4',{
        'data/train-00000-of-00001.parquet':'20b4639c7e919e32868c013f69330a92fd7d3fe1c63625741cedef8927075eb3',
        'data/validation-00000-of-00001.parquet':'0b68fc1264e2cf7b5eea0b462d66e4b84e3ff09a195c0c7ec9ee1a146284c83b',
        'data/test-00000-of-00001.parquet':'fe67e17825bc65838dfe3ca435a8954a763765d98f70d1adb43ea0ae4c587f6d'}),
    'places':('dpdl-benchmark/Places365-Validation','f11b9b3c7ddd678ba92fd6862296b0d42c8723bb',{
        'data/val-00000-of-00005.parquet':'d42e989798fa52d6b8de1b1e658d9815494553d68aefcda754bb404fec263ee1',
        'data/val-00001-of-00005.parquet':'e8e2926ffd9f475b5ff87249d80ba5fe3c097c35b905f801fd6d2c007bf29004',
        'data/val-00002-of-00005.parquet':'b84457f203f1e95bbeec89c14e6b8e9f2f36d704a7edca34e147cebc28041dd7',
        'data/val-00003-of-00005.parquet':'d15b1392ed5833477ec8d1c4806ff1d78db994969237fb3191dfef1b691d4979',
        'data/val-00004-of-00005.parquet':'baec146abb4b309eba080ca999f7d5b83b94d3eb89d14db0f67855a2831cc263'})}


def fetch(name,filename):
    import requests
    repo,revision,files=SOURCES[name]
    dest=Path('data')/name/Path(filename).name
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        with dest.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()==files[filename]:
                return dest
    url=f'https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}'
    partial=dest.with_suffix('.partial')
    for attempt in range(4):
        try:
            sha=hashlib.sha256()
            with requests.get(url,stream=True,timeout=90) as response:
                response.raise_for_status()
                with partial.open('wb') as out:
                    for block in response.iter_content(2**20):
                        out.write(block)
                        sha.update(block)
            if sha.hexdigest()!=files[filename]:
                raise IOError(f'Checksum failed for {dest}')
            partial.replace(dest)
            print('verified',dest,flush=True)
            return dest
        except OSError:
            if attempt==3:
                raise
            time.sleep(2**attempt)


def select(keys,labels,test):
    """Exclude conflicting or cross-split duplicates. Keep at most one copy otherwise."""
    labels=np.asarray(labels)
    if test is not None:
        test=np.asarray(test,dtype=bool)
    by_key={}
    for i,key in enumerate(keys):
        first=by_key.setdefault(key,i)
        if labels[first]!=labels[i] or (test is not None and test[first]!=test[i]):
            by_key[key]=-1
    groups=defaultdict(list)
    for i in by_key.values():
        if i>=0:
            groups[labels[i]].append(i)
    rng=np.random.default_rng(535711)
    rows,classes,held=[],[],[]
    for k in sorted(groups):
        indices=rng.permutation(groups[k])
        if test is None:
            pivot=round(.6*len(indices))
            pool,target=indices[:pivot],indices[pivot:]
        else:
            pool,target=indices[~test[indices]][:100],indices[test[indices]][:60]
        if len(pool)<30 or len(target)<15:
            continue
        rows.extend([*pool,*target])
        classes.extend([classes[-1]+1 if classes else 0]*(len(pool)+len(target)))
        held.extend([False]*len(pool)+[True]*len(target))
    return np.array(rows,dtype=int),np.array(classes,dtype=int),np.array(held,dtype=bool)


def text(paths):
    import pyarrow.parquet as pq
    import torch
    from transformers import BertModel,BertTokenizerFast
    texts,labels,test=[],[],[]
    for path in paths:
        if path.suffix=='.csv':
            with path.open(encoding='utf-8',newline='') as stream:
                pairs=[(row['text'],row['l3']) for row in csv.DictReader(stream)]
        else:
            raw=pq.read_table(path)
            pairs=zip(raw['text'].to_pylist(),raw['label'].to_pylist())
        for s,k in pairs:
            s=' '.join(s.casefold().split())
            if s and k is not None and k!='':
                texts.append(s)
                labels.append(k)
                test.append('test' in path.name)
    indices,y,held=select(texts,labels,test)
    tok=BertTokenizerFast.from_pretrained('data/bert',local_files_only=True)
    net=BertModel.from_pretrained('data/bert',local_files_only=True).cuda().eval()
    values=[]
    with torch.inference_mode():
        for i in range(0,len(indices),128):
            rows=[texts[j] for j in indices[i:i+128]]
            batch=tok(rows,padding='max_length',max_length=64,truncation=True,return_tensors='pt').to('cuda')
            z=net(**batch).last_hidden_state
            mask=batch.attention_mask.float().unsqueeze(2)
            values.append(((z*mask).sum(1)/mask.sum(1)).cpu().numpy())
    return np.vstack(values),y,held,'86b5e0934494bd15c9632b12f734a8a67f723594'


def rgb(image):
    if 'A' in image.getbands() or 'transparency' in image.info:
        from PIL import Image
        ink=image.convert('RGBA')
        return Image.alpha_composite(Image.new('RGBA',image.size,'white'),ink).convert('RGB')
    return image.convert('RGB')


def vision(paths):
    import pyarrow.parquet as pq
    from PIL import Image
    import torch
    from torchvision import models
    weights=models.ViT_B_16_Weights.IMAGENET1K_V1
    net=models.vit_b_16(weights=weights,progress=False).cuda().eval()
    net.heads=torch.nn.Identity()
    transform=weights.transforms()
    values,labels=[],[]
    class Shard:
        def __init__(self,path):
            self.table=pq.read_table(path)
        def __len__(self):
            return len(self.table)
        def __getitem__(self,i):
            raw=self.table['image'][i].as_py()['bytes']
            with Image.open(io.BytesIO(raw)) as image:
                return transform(rgb(image)),self.table['label'][i].as_py()
    with torch.inference_mode():
        for path in paths:
            batches=torch.utils.data.DataLoader(Shard(path),batch_size=128,num_workers=4)
            for x,y in batches:
                values.append(net(x.cuda()).cpu().numpy())
                labels.extend(y.tolist())
    return np.vstack(values),labels,None,str(weights)


def run(names):
    import torch
    from embed import save
    torch.backends.cuda.matmul.allow_tf32=True
    with ThreadPoolExecutor(4) as executor:
        downloads={d:[executor.submit(fetch,d,path) for path in SOURCES[d][2]] for d in names}
        for d in names:
            files=[job.result() for job in downloads[d]]
            x,y,test,model=(text if d in ('dbpedia','ledgar') else vision)(files)
            ids,labels,held=select((row.tobytes() for row in x.astype('float16')),y,test)
            assert len(np.unique(labels))>=50
            print(d,'retained',len(ids),'of',len(y),flush=True)
            save(d,x[ids],labels,held,model)


if __name__=='__main__':
    run(sys.argv[1:] or list(SOURCES))
