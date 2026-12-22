"""Fresh readout evaluation domains using the previous frozen encoder weights."""
import numpy as np
from pathlib import Path


def index_mask(y,limit,seed):
    rng=np.random.default_rng(seed)
    keep=np.zeros(len(y),bool)
    for k in np.unique(y):
        ids=rng.permutation(np.flatnonzero(y==k))
        keep[ids[:limit]]=True
    return keep


def news():
    from sklearn.datasets import fetch_20newsgroups
    from transformers import BertModel,BertTokenizerFast
    import torch
    from fresh import text_pairs
    from embed import ROOT,save
    split=[]
    for part in ('train','test'):
        a=fetch_20newsgroups(subset=part,remove=('headers','footers','quotes'))
        split.append([(s.strip(),int(c)) for s,c in zip(a.data,a.target) if s.strip()])
    rows,test=text_pairs(*split)
    model=BertModel.from_pretrained(ROOT/'bert',local_files_only=True).cuda().eval()
    tok=BertTokenizerFast.from_pretrained(ROOT/'bert',local_files_only=True)
    features=[]
    with torch.inference_mode():
        for i in range(0,len(rows),128):
            a=tok([s for s,c in rows[i:i+128]],padding='max_length',max_length=64,
                  truncation=True,return_tensors='pt').to('cuda')
            h=model(**a).last_hidden_state
            mask=a.attention_mask.float().unsqueeze(2)
            features.append(((h*mask).sum(1)/mask.sum(1)).cpu().numpy())
    save('news',np.vstack(features),[c for s,c in rows],test,'86b5e0934494bd15c9632b12f734a8a67f723594')


def image_data(names):
    import torch
    from torchvision import models,datasets,transforms
    from fresh import rgb
    from embed import ROOT,save
    weights=models.ViT_B_16_Weights.IMAGENET1K_V1
    model=models.vit_b_16(weights=weights,progress=False).eval().cuda()
    model.heads=torch.nn.Identity()
    transform=transforms.Compose([rgb,weights.transforms()])
    for name in names:
        if name=='birds':
            base=ROOT/'CUB_200_2011'
            def mapping(file):
                return dict(t.split(maxsplit=1) for t in (base/file).read_text().splitlines())
            paths=mapping('images.txt')
            train=mapping('train_test_split.txt')
            dataset=datasets.ImageFolder(base/'images',transform=transform)
            testmap={v:train[k]=='0' for k,v in paths.items()}
            test=[testmap[str(Path(p).relative_to(base/'images'))] for p,c in dataset.samples]
            assert len(test)==11788
            subsets=[dataset]
        elif name=='glyphs':
            dataset=datasets.Omniglot(ROOT,background=False,transform=transform,download=True)
            test=~index_mask(np.array([c for path,c in dataset._flat_character_images]),16,86431)
            subsets=[dataset]
        elif name=='food':
            subsets=[]
            for k,lim in [('train',120),('test',80)]:
                dataset=datasets.Food101(ROOT,split=k,transform=transform,download=True)
                ids=np.flatnonzero(index_mask(np.asarray(dataset._labels),lim,6804+lim))
                subsets.append(torch.utils.data.Subset(dataset,ids))
            test=np.arange(sum(map(len,subsets)))>=len(subsets[0])
        else:
            raise ValueError(name)
        features,labels=[],[]
        with torch.inference_mode():
            for subset in subsets:
                for x,y in torch.utils.data.DataLoader(subset,batch_size=128,num_workers=4):
                    features.append(model(x.cuda()).cpu().numpy())
                    labels.extend(y.tolist())
        save(name,np.vstack(features),labels,test,str(weights))


if __name__=='__main__':
    import sys,torch
    torch.backends.cuda.matmul.allow_tf32=True
    if 'news' in sys.argv:
        news()
    other=[s for s in sys.argv[1:] if s!='news']
    if other:
        image_data(other)
