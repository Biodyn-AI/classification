"""Public image benchmarks. Freeze ViT-B/16 and split before building any episodes."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
from pathlib import Path
import sys
import time

import numpy as np


SOURCES={
    'nabirds':('zguo0525/nabirds-dataset','dd327d26e3c45b7de7bbd2930df425ef7e7b1eac',{
        'data/train-00000-of-00010.parquet':'67121905a8fe63c9e5dedf7a8fcb9c0fa2db98153b58f4a946aee5817a9e833c',
        'data/train-00001-of-00010.parquet':'e5aa1c42c95be05d73c254eb76c56f6400dfe1337920bd40b35c73159a0e83d0',
        'data/train-00002-of-00010.parquet':'deedcec8b19e644e4069d0e44a942e36c3143f414c107843a0741f116bea96b0',
        'data/train-00003-of-00010.parquet':'1c6dded8417d1275fb3cd7a877c74ca6df886a5221bc377f813906754b062b7a',
        'data/train-00004-of-00010.parquet':'1980b1bcba8fbe3ab27835edaa55c46d71df344007aa412da77e517b4977236d',
        'data/train-00005-of-00010.parquet':'38c57069f0abcf374ad2e20e5527242d52c6a7a5b4e783d23c95e96a0ea86f65',
        'data/train-00006-of-00010.parquet':'e3874725cc191c380280e93316e0ec08b89b6723cf037619e88751839bf06ce5',
        'data/train-00007-of-00010.parquet':'9bf0696c2be174626cd577e99284e3a5142bfa3674d01726a5f0786015fce814',
        'data/train-00008-of-00010.parquet':'194bd63e51c71547dc0ddd0bffe05f1e4cd6bac65a9f37dc2dc8b38f12e9f8f5',
        'data/train-00009-of-00010.parquet':'e655f12bbf5f351ebe2de5141c6ad3f33bf74b81c1573d4654c206f745a71b17',
        'data/test-00000-of-00011.parquet':'021a03b4111e051020d727d27d2e572127b75a63370d51699a2704b704a4837b',
        'data/test-00001-of-00011.parquet':'2812188ea6d315e9da8a636617c5e7f51e46b84edc79dafc165c99f11f9f7b39',
        'data/test-00002-of-00011.parquet':'7cca2fe18ad356f8e4c412d72b634b589ae190658084653c24ecd389a1e33011',
        'data/test-00003-of-00011.parquet':'6770da5be0f9e1f41c5af3c84f46e69a49b990c2bf768d99406873a0bffb5957'}),
    'tiny':('zh-plus/tiny-imagenet','5a77092c28e51558c5586e9c5eb71a7e17a5e43f',{
        'data/train-00000-of-00001-1359597a978bc4fa.parquet':'220fde5ae5e6ad267b513b5cb1442aa97d69bf535da8f4d16910c59a70388cd3',
        'data/valid-00000-of-00001-70d52db3c749a935.parquet':'fc85b521b6ee9506df978a65ba46cf869133ae27a3f63e029ffabd78ce268640'}),
    'adversarial':('Tsomaros/imagenet-a','a7d714c031f4fe9b7bcb546020a9269628990e59',{
        'data/train-00000-of-00002.parquet':'0736727ffcf595cdbfa5e4246ee5ba9041d9e5113666bb9598be5bf8f4732f39',
        'data/train-00001-of-00002.parquet':'44d55504036fe98b19401d6c720a02b5ef4ca59cf216c3f0c069174d071f6b6c'})
}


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


def subset(labels,count):
    rng=np.random.default_rng(353977)
    return np.sort(np.concatenate([rng.permutation(np.flatnonzero(labels==k))[:count]
                                   for k in np.unique(labels)]))


def partition(name,x,labels,test):
    """Deduplicate stored features first. Discard split or class conflicts entirely."""
    first={}
    for i,row in enumerate(x):
        key=row.tobytes()
        j=first.setdefault(key,i)
        if j>=0 and (labels[i]!=labels[j] or (test is not None and test[i]!=test[j])):
            first[key]=-1
    unique=np.array([i for i in first.values() if i>=0],dtype=int)
    rng=np.random.default_rng(734719)
    ids,y,held=[],[],[]
    for k in np.unique(labels):
        rows=rng.permutation(unique[labels[unique]==k])
        if test is None:
            pivot=round(.6*len(rows))
            pool,target=rows[:pivot],rows[pivot:]
        else:
            pool,target=rows[~test[rows]],rows[test[rows]]
        if len(pool)<(15 if name=='adversarial' else 20) or len(target)<10:
            continue
        ids.extend([*pool,*target])
        y.extend([y[-1]+1 if y else 0]*len(rows))
        held.extend([False]*len(pool)+[True]*len(target))
    return np.array(ids,dtype=int),np.array(y,dtype=int),np.array(held,dtype=bool)


class Images:
    def __init__(self,path,name,transform):
        import pyarrow.parquet as pq
        self.table=pq.read_table(path,columns=['image','label'])
        self.test=path.name.startswith(('valid-','test-'))
        self.transform=transform
        y=self.table['label'].to_numpy()
        self.ids=subset(y,40 if self.test else 80) if name=='tiny' else np.arange(len(y))
        self.labels=y[self.ids]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self,i):
        from PIL import Image
        raw=self.table['image'][int(self.ids[i])].as_py()['bytes']
        with Image.open(io.BytesIO(raw)) as image:
            return self.transform(image.convert('RGB'))


def run(names):
    import torch
    from torchvision import models
    from embed import save
    torch.backends.cuda.matmul.allow_tf32=True
    weights=models.ViT_B_16_Weights.IMAGENET1K_V1
    model=models.vit_b_16(weights=weights,progress=False).cuda().eval()
    model.heads=torch.nn.Identity()
    with ThreadPoolExecutor(4) as executor,torch.inference_mode():
        downloads={d:[executor.submit(fetch,d,path) for path in SOURCES[d][2]] for d in names}
        for d in names:
            values,labels,test=[],[],[]
            for job in downloads[d]:
                path=job.result()
                shard=Images(path,d,weights.transforms())
                print(d,path.name,len(shard),flush=True)
                batches=torch.utils.data.DataLoader(shard,batch_size=128,num_workers=4)
                for x in batches:
                    values.append(model(x.cuda()).cpu().numpy())
                labels.extend(shard.labels)
                test.extend([shard.test]*len(shard))
            x=np.vstack(values).astype('float16')
            split=None if d=='adversarial' else np.asarray(test)
            ids,y,held=partition(d,x,np.asarray(labels),split)
            print(d,'retained',len(ids),'of',len(x),'classes',len(np.unique(y)),flush=True)
            assert len(np.unique(y))>=100
            save(d,x[ids],y,held,str(weights))


if __name__=='__main__':
    run(sys.argv[1:] or ['adversarial','tiny','nabirds'])
