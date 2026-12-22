"""New evaluation domains. Reuse the earlier frozen ViT-B/16 and BERT pipelines."""
import numpy as np


def text_pairs(train,test):
    seen = {t.strip().casefold() for t,_ in train}
    rows = train+[(t,c) for t,c in test if t.strip().casefold() not in seen]
    return rows,np.arange(len(rows))>=len(train)


def split_by_class(y):
    test = np.zeros(len(y),bool)
    rng = np.random.default_rng(94275)
    for k in np.unique(y):
        ids = rng.permutation(np.flatnonzero(y==k))
        test[ids[:round(.30*len(ids))]] = True
    return test


def massive():
    import pyarrow.parquet as pq
    import torch
    from transformers import BertModel, BertTokenizerFast
    from embed import ROOT,save
    import urllib.request
    rev = 'ed58ac423a2f4121720918bf5301577edce4ffd3'
    bert = '86b5e0934494bd15c9632b12f734a8a67f723594'
    parts = []
    for split in ['train','test']:
        f=ROOT/(split+'.parquet')
        if not f.exists():
            urllib.request.urlretrieve(f'https://huggingface.co/datasets/AmazonScience/massive/resolve/{rev}/en-US/{split}/0000.parquet',f)
        a=pq.read_table(f)
        parts.append(list(zip(a['utt'].to_pylist(),a['intent'].to_pylist())))
    rows, test = text_pairs(*parts)
    folder=ROOT/'bert'
    folder.mkdir(exist_ok=True)
    for file in ('config.json','vocab.txt','tokenizer_config.json','tokenizer.json','model.safetensors'):
        if not (folder/file).exists():
            urllib.request.urlretrieve(f'https://huggingface.co/google-bert/bert-base-uncased/resolve/{bert}/{file}',folder/file)
    tok=BertTokenizerFast.from_pretrained(folder,local_files_only=True)
    model=BertModel.from_pretrained(folder,local_files_only=True).eval().cuda()
    features=[]
    with torch.inference_mode():
        for i in range(0,len(rows),128):
            batch=tok([t for t,c in rows[i:i+128]],padding='max_length',max_length=32,
                      truncation=True,return_tensors='pt').to('cuda')
            h=model(**batch).last_hidden_state
            mask=batch.attention_mask.float().unsqueeze(-1)
            features.append(((h*mask).sum(1)/mask.sum(1)).cpu().numpy())
    save('massive',np.vstack(features),[c for t,c in rows],test,bert)


def rgb(image):
    return image.convert('RGB')


def images(names):
    import torch
    from torchvision import models,datasets,transforms
    from embed import ROOT,save
    w=models.ViT_B_16_Weights.IMAGENET1K_V1
    model=models.vit_b_16(weights=w,progress=False).eval().cuda()
    model.heads=torch.nn.Identity()
    transform=transforms.Compose([rgb,w.transforms()])
    for name in names:
        if name=='caltech':
            parts=[datasets.Caltech101(ROOT,transform=transform,download=True)]
        else:
            cls={'pets':datasets.OxfordIIITPet,'aircraft':datasets.FGVCAircraft}[name]
            parts=[cls(ROOT,split=k,download=True,transform=transform) for k in ('trainval','test')]
        x,y=[],[]
        with torch.inference_mode():
            for subset in parts:
                for batch,labels in torch.utils.data.DataLoader(subset,batch_size=128,num_workers=4):
                    x.append(model(batch.cuda()).cpu().numpy())
                    y.extend(labels.tolist())
        test=split_by_class(np.array(y)) if name=='caltech' else np.arange(len(y))>=len(parts[0])
        save(name,np.vstack(x),y,test,str(w))


if __name__=='__main__':
    import sys,torch
    torch.backends.cuda.matmul.allow_tf32=True
    if 'massive' in sys.argv:
        massive()
    others = [v for v in sys.argv[1:] if v!='massive']
    if others:
        images(others)
