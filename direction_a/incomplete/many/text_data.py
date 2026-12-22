"""Two text benchmarks. Stage beside new_domains.py and embed.py on the GPU."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import numpy as np

if not Path(__file__).with_name('new_domains.py').exists():
    sys.path.append(str(Path(__file__).resolve().parents[1]/'advance'))
import new_domains

SOURCES={
    'patents':('late-interacters/hupd-2007','db0ed8dda38f2db4e1f296076402e9cfdf2ac42a',{
        'data/train-00000-of-00021.parquet':'45e16b86705ff2436b703839c4f901976dc1928a6f9d87bafb3b593117fca860',
        'data/train-00001-of-00021.parquet':'73707ee926755f38f821922a32e8b7ac2ce002c5e9e53e76d23c6031f39765ba',
        'data/train-00002-of-00021.parquet':'4cd06a97f01c4c50cc2650e4fbec03743ac93621a0c91aba5bc419372b6541b8',
        'data/train-00003-of-00021.parquet':'83dbb2c9487caaf496c02af91c5ee09363717e31f815b42eca1de6aa184b792c',
        'data/train-00004-of-00021.parquet':'83e0da32b27c2b796dd3d81a7478328d10fea7605c96834d476dc60162640a7d',
        'data/test-00000-of-00003.parquet':'a09db90cce8cbe7de3d99b3e99cd2cf3808ef1d766edaaa70f67e43584116972',
        'data/test-00001-of-00003.parquet':'3619e707970eb788a0766dd03fb8eb77e98ac857eed938e8e644b19e4da5566e',
        'data/test-00002-of-00003.parquet':'3d949fb7482bbd463cf77265324ccb6f38623983a6f6bc0a365019df9dd49aca'}),
    'products':('pietrolesci/amazoncat-13k','f2d0bab7f097b87d5df524a839939c3d6055900a',{
        'data/train-00000-of-00007-cc1e50d411227c9d.parquet':'07257e20a6baa2ef744b41af6e49e10af37f802b5f26fd22ac671318589dbaaa',
        'data/train-00001-of-00007-f5d948dab69d6399.parquet':'76fdc9ce4ac1760010ec5c6966f14a980efcd6b11f26c2619c005bc580fa7839',
        'data/test-00000-of-00002-95052f8a784c053b.parquet':'97c2c02d60cca0ed2e2c245715a59b653324166456cc3d11cc05f4f37d46b5c8'})}


def label(name,value):
    if not value:
        return None
    if name=='products':
        return tuple(sorted(set(value)))
    return value


def examples(name,paths):
    import pyarrow.parquet as pq
    columns=['abstract','ipcr_label_subclass'] if name=='patents' else ['title','target_ind']
    for path in paths:
        held=path.name.startswith('test-')
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8192,columns=columns):
            for text,value in zip(batch.column(0).to_pylist(),batch.column(1).to_pylist()):
                yield text,label(name,value),held


def sample(rows):
    texts,labels,test=[],[],[]
    codes={}
    for s,k,held in rows:
        s=' '.join((s or '').casefold().split())
        if s and k is not None:
            texts.append(s)
            labels.append(codes.setdefault(k,len(codes)))
            test.append(held)
    # Discard contradictory labels and train/test collisions before sampling.
    idx,y,t=new_domains.select(texts,labels,test)
    keep=[]
    classes=np.random.default_rng(81471).permutation(np.unique(y))[:250]
    for k in classes:
        keep.extend(np.flatnonzero((y==k)&~t)[:60])
        keep.extend(np.flatnonzero((y==k)&t)[:40])
    return [texts[idx[i]] for i in keep],y[keep],t[keep]


def run(names):
    import torch
    from transformers import BertModel,BertTokenizerFast
    from embed import save
    torch.backends.cuda.matmul.allow_tf32=True
    tok=BertTokenizerFast.from_pretrained('data/bert',local_files_only=True)
    net=BertModel.from_pretrained('data/bert',local_files_only=True).cuda().eval()
    # Register the two source manifests for the shared checksum-verifying downloader.
    new_domains.SOURCES.update(SOURCES)
    with ThreadPoolExecutor(4) as executor,torch.inference_mode():
        downloads={n:[executor.submit(new_domains.fetch,n,path) for path in SOURCES[n][2]] for n in names}
        for name in names:
            paths=[job.result() for job in downloads[name]]
            texts,y,test=sample(examples(name,paths))
            print(name,len(texts),'texts',len(np.unique(y)),'categories before feature checks',flush=True)
            values=[]
            for i in range(0,len(texts),128):
                batch=tok(texts[i:i+128],padding='max_length',max_length=64,truncation=True,return_tensors='pt').to('cuda')
                z=net(**batch).last_hidden_state
                mask=batch.attention_mask.float().unsqueeze(2)
                values.append(((z*mask).sum(1)/mask.sum(1)).cpu().numpy())
            x=np.vstack(values).astype('float16')
            ids,classes,held=new_domains.select((row.tobytes() for row in x),y,test)
            assert len(np.unique(classes))>=100
            save(name,x[ids],classes,held,'86b5e0934494bd15c9632b12f734a8a67f723594')


if __name__=='__main__':
    run(sys.argv[1:] or list(SOURCES))
