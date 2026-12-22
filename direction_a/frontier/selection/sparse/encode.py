"""Last holdout. Use natural five-way candidate pools, frozen encoders."""
import json
from pathlib import Path
import numpy as np

ROOT=Path('data/last')


def split_text(corpus,ntrain,ntest):
    used=set()
    train,test=[],[]
    rng=np.random.default_rng(81725)
    for i,c in enumerate(sorted(corpus)):
        candidates=[]
        for row in corpus[c]:
            text=' '.join(row['tokens']).strip()
            key=text.casefold()
            if key and key not in used:
                candidates.append((text,i))
                used.add(key)
        assert len(candidates)>=ntrain+ntest
        rng.shuffle(candidates)
        train+=candidates[:ntrain]
        test+=candidates[ntrain:ntrain+ntest]
    return train,test


def text():
    import torch
    from transformers import BertModel,BertTokenizerFast
    from embed import save
    train,test=split_text(json.loads((ROOT/'fewrel.json').read_text()),160,120)
    samples=train+test
    net=BertModel.from_pretrained('data/bert',local_files_only=True).cuda().eval()
    tok=BertTokenizerFast.from_pretrained('data/bert',local_files_only=True)
    features=[]
    with torch.inference_mode():
        for i in range(0,len(samples),128):
            a=tok([s for s,c in samples[i:i+128]],padding='max_length',max_length=64,
                  truncation=True,return_tensors='pt').to('cuda')
            h=net(**a).last_hidden_state
            mask=a.attention_mask.float().unsqueeze(2)
            features.append(((h*mask).sum(1)/mask.sum(1)).cpu().numpy())
    save('relations',np.vstack(features),[k for t,k in samples],np.arange(len(samples))>=len(train),
         '86b5e0934494bd15c9632b12f734a8a67f723594')


def images():
    from io import BytesIO
    from PIL import Image
    import pyarrow.parquet as pq
    import torch
    from torchvision import models
    from embed import save
    w=models.ViT_B_16_Weights.IMAGENET1K_V1
    transform=w.transforms()
    net=models.vit_b_16(weights=w,progress=False).cuda().eval()
    net.heads=torch.nn.Identity()
    class Rows:
        def __init__(self,path):
            self.table=pq.read_table(path,columns=['image','label'])
        def __len__(self):
            return len(self.table)
        def __getitem__(self,i):
            raw=self.table['image'][i].as_py()['bytes']
            return transform(Image.open(BytesIO(raw)).convert('RGB')),self.table['label'][i].as_py()
    with torch.inference_mode():
        for d in ['land','cars']:
            x,y,test=[],[],[]
            for part in ('train','test'):
                for path in sorted(ROOT.glob(d+'-'+part+'-*.parquet')):
                    for batch,labels in torch.utils.data.DataLoader(Rows(path),batch_size=128,num_workers=4):
                        x.append(net(batch.cuda()).cpu().numpy())
                        y.extend(labels.tolist())
                        test.extend([part=='test']*len(labels))
            save(d,np.vstack(x),y,test,str(w))


if __name__=='__main__':
    import torch
    torch.backends.cuda.matmul.allow_tf32=True
    images()
    text()
