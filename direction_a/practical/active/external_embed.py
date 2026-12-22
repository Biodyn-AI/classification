"""Frozen encoders for replication on unstratified training pools."""
import csv
from pathlib import Path
import urllib.request
import numpy as np
import torch
from torchvision import datasets, models
from torch.utils.data import DataLoader, Subset
from embed import ROOT, save


@torch.inference_mode()
def banking():
    from transformers import BertModel, BertTokenizerFast
    version = '57ec275d8078af65b7731c2a98be812d844a6d6b'
    pieces = []
    for split in ('train','test'):
        path = ROOT/(split+'.csv')
        if not path.exists():
            urllib.request.urlretrieve(f'https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/{version}/banking_data/{path.name}',path)
        with path.open(newline='') as stream:
            pieces.append([(r['text'],r['category']) for r in csv.DictReader(stream)])
    train, test = pieces
    seen = {t.strip().casefold() for t,_ in train}
    rows = train+[(t,c) for t,c in test if t.strip().casefold() not in seen]
    names = sorted({c for t,c in train})
    tokenizer = BertTokenizerFast.from_pretrained(ROOT/'bert',local_files_only=True)
    model = BertModel.from_pretrained(ROOT/'bert',local_files_only=True).eval().cuda()
    features = []
    for i in range(0,len(rows),128):
        inputs = tokenizer([t for t,_ in rows[i:i+128]],padding='max_length',max_length=32,
                           truncation=True,return_tensors='pt').to('cuda')
        h = model(**inputs).last_hidden_state
        mask = inputs.attention_mask.float().unsqueeze(-1)
        features.append(((h*mask).sum(1)/mask.sum(1)).cpu().numpy())
    save('banking',np.vstack(features),[names.index(c) for _,c in rows],
         np.arange(len(rows))>=len(train),'86b5e0934494bd15c9632b12f734a8a67f723594')


@torch.inference_mode()
def signs():
    weights = models.ViT_B_16_Weights.IMAGENET1K_V1
    net = models.vit_b_16(weights=weights).eval().cuda()
    net.heads = torch.nn.Identity()
    train, test = [datasets.GTSRB(ROOT,split=s,download=True,transform=weights.transforms())
                   for s in ('train','test')]
    tracks = {}
    for i,(path,label) in enumerate(train._samples):
        tracks.setdefault((label,Path(path).stem.split('_')[0]),[]).append(i)
    rng = np.random.default_rng(20261222)
    chosen = [rng.choice(v) for v in tracks.values()]
    print('training tracks',len(chosen),min(map(len,tracks.values())),max(map(len,tracks.values())))
    features, labels = [], []
    for split in (Subset(train,chosen),test):
        for x,y in DataLoader(split,batch_size=160,shuffle=False,num_workers=4):
            features.append(net(x.cuda()).cpu().numpy())
            labels.extend(y.tolist())
    save('signs',np.vstack(features),labels,np.arange(len(labels))>=len(chosen),str(weights))


if __name__ == '__main__':
    torch.backends.cuda.matmul.allow_tf32 = True
    banking()
    signs()
